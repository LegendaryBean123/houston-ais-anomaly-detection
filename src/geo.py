"""Geometry helpers: distance, anchorage boundaries, point-in-polygon.

Two deliberate simplifications, both stated in the README:

**No projection, ever.** Everything stays in WGS84 decimal degrees and
distances come from :func:`haversine`. Over a 60 km bay the haversine
great-circle error is on the order of centimetres -- far below AIS positional
noise, which is metres at best. Introducing a projected CRS would add a GDAL /
PROJ dependency and a whole class of coordinate bugs to buy accuracy the data
does not have.

**NAD83 is treated as WGS84.** The NOAA anchorage dataset is published in
EPSG:4269 (NAD83) while AIS positions are WGS84. Within the continental US the
two differ by one to two metres -- again below AIS noise, and an order of
magnitude below the 500 m anchorage buffer it would perturb.

The anchorage file is a GeoPackage, which is a SQLite database whose geometry
blobs are a small binary header followed by standard WKB. That means stdlib
``sqlite3`` plus shapely reads it directly -- no GeoPandas, no GDAL, no PROJ,
and no CRS stack to install on Windows.
"""

from __future__ import annotations

import sqlite3
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely import wkb
from shapely.affinity import scale
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.prepared import prep

from .config import BASELINE, Config, DATA_BOUNDARIES

EARTH_RADIUS_M = 6_371_008.8  # IUGG mean radius
M_PER_DEG_LAT = 111_320.0     # close enough anywhere; latitude scale barely varies
KN_PER_MS = 1.94384


# --------------------------------------------------------------------------
# Distance
# --------------------------------------------------------------------------

def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres between two arrays of WGS84 points.

    Vectorised over numpy arrays or pandas Series. A Python loop over 13 M rows
    takes minutes; this takes well under a second, which is the only reason the
    trajectory build is interactive.
    """
    lat1 = np.radians(np.asarray(lat1, dtype="float64"))
    lon1 = np.radians(np.asarray(lon1, dtype="float64"))
    lat2 = np.radians(np.asarray(lat2, dtype="float64"))
    lon2 = np.radians(np.asarray(lon2, dtype="float64"))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def m_per_deg_lon(lat: float) -> float:
    """Metres per degree of longitude at a given latitude."""
    return M_PER_DEG_LAT * float(np.cos(np.radians(lat)))


def deg_lat(metres: float) -> float:
    return metres / M_PER_DEG_LAT


def deg_lon(metres: float, lat: float) -> float:
    return metres / m_per_deg_lon(lat)


# --------------------------------------------------------------------------
# GeoPackage reading
# --------------------------------------------------------------------------

# Envelope byte counts by the GeoPackage flags envelope indicator (bits 1-3).
_ENVELOPE_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}


def _gpkg_blob_to_geometry(blob: bytes) -> BaseGeometry:
    """Decode one GeoPackage geometry blob to a shapely geometry.

    Blob layout (GeoPackage spec, clause 2.1.3): magic ``GP``, version byte,
    flags byte, 4-byte SRS id, optional envelope, then plain WKB.
    """
    if blob[:2] != b"GP":
        raise ValueError("not a GeoPackage geometry blob")
    flags = blob[3]
    envelope_indicator = (flags >> 1) & 0x07
    try:
        env_bytes = _ENVELOPE_BYTES[envelope_indicator]
    except KeyError as exc:
        raise ValueError(f"invalid envelope indicator {envelope_indicator}") from exc
    return wkb.loads(blob[8 + env_bytes:])


def read_gpkg(path: Path, table: str, geom_column: str = "spatial",
              columns: list[str] | None = None) -> list[dict]:
    """Read a GeoPackage feature table into dicts with a shapely ``geometry`` key."""
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(f'SELECT * FROM "{table}"').fetchall()
    finally:
        con.close()

    out = []
    for row in rows:
        rec = {k: row[k] for k in row.keys() if k != geom_column}
        if columns is not None:
            rec = {k: v for k, v in rec.items() if k in columns}
        rec["geometry"] = _gpkg_blob_to_geometry(row[geom_column])
        out.append(rec)
    return out


# --------------------------------------------------------------------------
# Anchorages
# --------------------------------------------------------------------------

ANCHORAGE_GPKG = DATA_BOUNDARIES / "Anchorage" / "Anchorage.gpkg"


def study_rectangle(cfg: Config = BASELINE) -> Polygon:
    return box(cfg.lon_min, cfg.lat_min, cfg.lon_max, cfg.lat_max)


def load_anchorages(cfg: Config = BASELINE, clip: bool = True) -> list[dict]:
    """Anchorage features, optionally clipped to the study rectangle.

    The national file carries 679 features; only a handful are in Galveston
    Bay. Clipping keeps the map legible and the point-in-polygon test fast.
    """
    if not ANCHORAGE_GPKG.exists():
        raise FileNotFoundError(
            f"{ANCHORAGE_GPKG} not found. Download it with:\n"
            f"    python -m src.acquire --anchorages"
        )

    feats = read_gpkg(ANCHORAGE_GPKG, "Anchorage")
    if not clip:
        return feats

    rect = study_rectangle(cfg)
    return [f for f in feats if f["geometry"].intersects(rect)]


def buffer_metres(geom: BaseGeometry, metres: float, lat: float) -> BaseGeometry:
    """Buffer a lon/lat geometry by an approximately uniform distance in metres.

    Buffering degrees directly would be anisotropic: at 29.5 N a degree of
    longitude is only ~87% of a degree of latitude, so a "500 m" buffer would
    actually reach 500 m north-south and 574 m east-west. Instead the geometry
    is scaled into a locally isotropic frame, buffered there, and scaled back.
    """
    if metres == 0:
        return geom
    k = m_per_deg_lon(lat) / M_PER_DEG_LAT      # < 1
    flat = scale(geom, xfact=k, yfact=1.0, origin=(0, 0))
    buffered = flat.buffer(deg_lat(metres))
    return scale(buffered, xfact=1.0 / k, yfact=1.0, origin=(0, 0))


@lru_cache(maxsize=8)
def anchorage_union(buffer_m: float, cfg: Config = BASELINE) -> BaseGeometry:
    """All study-area anchorages unioned and buffered outward by ``buffer_m``."""
    feats = load_anchorages(cfg)
    if not feats:
        raise RuntimeError("no anchorage polygons intersect the study area")
    merged = unary_union([f["geometry"] for f in feats])
    mid_lat = (cfg.lat_min + cfg.lat_max) / 2.0
    return buffer_metres(merged, buffer_m, mid_lat)


def points_within(geom: BaseGeometry, lons, lats) -> np.ndarray:
    """Boolean mask of which (lon, lat) points fall inside ``geom``.

    Uses shapely's vectorised ``intersects_xy``, which prepares the geometry
    internally and tests the whole array in one call. The obvious alternative --
    a Python loop building a ``Point`` per row -- costs seconds per call at the
    tens of thousands of points the loitering rule tests, which the sensitivity
    sweep then pays for once per threshold.

    ``intersects_xy`` rather than ``contains_xy`` so a vessel sitting exactly on
    an anchorage boundary counts as inside it.
    """
    import shapely

    lons = np.asarray(lons, dtype="float64")
    lats = np.asarray(lats, dtype="float64")
    if lons.size == 0:
        return np.zeros(0, dtype=bool)

    return np.asarray(shapely.intersects_xy(geom, lons, lats), dtype=bool)


def distance_to_bbox_edge(lat, lon, cfg: Config = BASELINE):
    """Metres from each point to the nearest edge of the study rectangle.

    Rule A uses this to exclude vessels that merely left and re-entered the
    rectangle, which is otherwise that rule's most common false positive.
    """
    lat = np.asarray(lat, dtype="float64")
    lon = np.asarray(lon, dtype="float64")

    d_lat = np.minimum(lat - cfg.lat_min, cfg.lat_max - lat) * M_PER_DEG_LAT
    scale_lon = M_PER_DEG_LAT * np.cos(np.radians(lat))
    d_lon = np.minimum(lon - cfg.lon_min, cfg.lon_max - lon) * scale_lon
    return np.minimum(d_lat, d_lon)
