"""Single source of truth for the study area, the data window, and every threshold.

Two rules govern this file:

1. **No threshold is ever hardcoded anywhere else.** Every rule module takes a
   ``Config`` and reads its numbers from it. This is not tidiness for its own
   sake: the sensitivity analysis works by constructing variant configs and
   re-running the pipeline, which is only possible if nothing is inline.

2. **Every threshold is labelled ``physical`` or ``heuristic``.** A physical
   threshold follows from vessel dynamics, regulation, or a documented property
   of the data source. A heuristic one is a defensible choice that could have
   been made differently. Blurring that distinction would remove the point of
   the project, so the label lives at the point of definition and is carried
   into the README threshold table by :func:`threshold_table`.

Sensitivity usage::

    from dataclasses import replace
    strict = replace(BASELINE, gap_min_s=3600, loiter_min_minutes=120)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace, fields, asdict
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_DAILY = DATA_INTERIM / "daily"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_BOUNDARIES = ROOT / "data" / "boundaries"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
DOCS = ROOT / "docs"

AIS_PARQUET = DATA_INTERIM / "ais_raw.parquet"
CLEAN_PARQUET = DATA_INTERIM / "ais_clean.parquet"
TRACKS_PARQUET = DATA_INTERIM / "tracks.parquet"
DETECTIONS_CSV = DATA_PROCESSED / "detections.csv"


# --------------------------------------------------------------------------
# Data source
# --------------------------------------------------------------------------
#
# NOAA Marine Cadastre publishes two access paths to the same archive:
#
#   AccessAIS      - a map-driven custom extract. Requires a human at a web
#                    form and returns an emailed link that expires after 14
#                    days or 5 accesses. Small downloads, but not scriptable
#                    and therefore not reproducible by a stranger.
#   Bulk archive   - one zipped nationwide CSV per day over plain HTTP. Large
#                    (~320 MB/day), but a reviewer re-acquires the data with
#                    one command instead of a form-filling recipe.
#
# This project uses the bulk archive, and clips each day to the study
# rectangle on the way in so only the bay is ever kept on disk.

BULK_URL = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/{year}/AIS_{year}_{month:02d}_{day:02d}.zip"
ANCHORAGE_URL = "https://marinecadastre.gov/downloads/data/mc/Anchorage.zip"

# The AIS data dictionary documents 17 columns. Nine are loaded. Heading is
# skipped because the motion rules use COG; IMO, CallSign, Length, Width,
# Draft and Cargo are not used by any rule.
AIS_COLUMNS = [
    "MMSI",             # vessel identity (9 digits)
    "BaseDateTime",     # timestamp, UTC
    "LAT",              # decimal degrees, WGS84
    "LON",              # decimal degrees, WGS84
    "SOG",              # speed over ground, knots
    "COG",              # course over ground, degrees
    "VesselName",
    "VesselType",       # ITU type code
    "Status",           # navigation status code
    "TransceiverClass",  # "A" or "B"
]

# Read as text and coerced after the sentinel checks in clean.py, so that a
# malformed field becomes a counted drop rather than a parser exception.
AIS_DTYPES = {
    "MMSI": "string",
    "LAT": "float64",
    "LON": "float64",
    "SOG": "float64",
    "COG": "float64",
    "VesselName": "string",
    "VesselType": "float64",
    "Status": "float64",
    "TransceiverClass": "string",
}


@dataclass(frozen=True)
class Config:
    """Study area, window, and thresholds. Frozen so a variant is an explicit copy."""

    # ---------------- study area ----------------
    # Rectangle covering Galveston Bay, the Ship Channel from Bolivar Roads to
    # the Houston Turning Basin, and the offshore anchorage approach.
    lat_min: float = 29.15
    lat_max: float = 29.80
    lon_min: float = -95.35
    lon_max: float = -94.55

    # ---------------- window ----------------
    # January 2023. The bulk archive serves 2023 in full; 2024 is partial and
    # 2025 is not published, so this is the most recent complete month
    # available by the scriptable path.
    year: int = 2023
    month: int = 1

    # Class A only. Class B is small-craft, transmits irregularly by design,
    # and would dominate gap detections with behaviour that is not anomalous.
    transceiver_class: str = "A"

    # ---------------- cleaning ----------------
    # AIS "not available" sentinels from the ITU message spec. Both are
    # verified empirically in the notebook before being relied on -- if the
    # archive does not contain them, the cleaning plan changes.
    sog_sentinel: float = 102.3     # physical: spec value for "speed unavailable"
    cog_sentinel: float = 360.0     # physical: spec value for "course unavailable"
    mmsi_mid_min: int = 201         # physical: ITU Maritime Identification Digits range
    mmsi_mid_max: int = 775         # physical: ITU MID range

    # ---------------- Rule A: transmission gaps ----------------
    gap_min_s: float = 1800.0          # physical: 30x the documented 1-min sampling
    gap_max_s: float = 86_400.0        # heuristic: beyond 24 h the vessel has left
                                       #   the region or been laid up -- a different
                                       #   phenomenon from going dark while under way
    gap_min_sog_kn: float = 2.0        # heuristic: "under way" -- a moored ship going
                                       #   quiet is a switched-off radio, not a gap
    gap_edge_margin_m: float = 2000.0  # heuristic: excludes vessels that merely left
                                       #   and re-entered the study rectangle
    gap_max_transit_kn: float = 40.0   # physical: above this the displacement across
                                       #   the gap is a position error, not a transit

    # ---------------- Rule B: loitering ----------------
    loiter_max_sog_kn: float = 0.5     # heuristic: below typical drift
    loiter_min_minutes: float = 60.0   # heuristic: excludes waiting for a bridge,
                                       #   a lock, or channel traffic
    loiter_max_hours: float = 48.0     # heuristic: a vessel stationary for days is
                                       #   berthed or laid up, not loitering -- this
                                       #   catches single-user berths that the
                                       #   distinct-MMSI mask cannot see
    loiter_radius_m: float = 500.0     # heuristic: anchor swing + GPS scatter, while
                                       #   still meaning "in one place"
    anchorage_buffer_m: float = 500.0  # heuristic: a ship 50 m outside a charted line
                                       #   is anchored, not loitering
    berth_grid_m: float = 200.0        # heuristic: berth-mask cell size
    berth_min_distinct_mmsi: int = 5   # heuristic: a cell where 5+ different vessels
                                       #   each sat still is a berth, not an anomaly

    # ---------------- Rule C: implausible motion ----------------
    speed_ceiling_kn: float = 40.0     # physical: no commercial vessel in a confined
                                       #   bay exceeds this
    speed_ceiling_pct: float = 99.9    # empirical: per-VesselType ceiling percentile
    speed_mismatch_kn: float = 15.0    # heuristic: position-implied vs reported speed
    motion_max_dt_s: float = 600.0     # physical: over longer intervals an averaged
                                       #   implied speed hides the real motion
    motion_min_dt_s: float = 10.0      # physical: below this the implied speed is
                                       #   dominated by timestamp quantisation, and
                                       #   two vessels sharing an MMSI produce
                                       #   arbitrarily large apparent speeds
    turn_rate_deg_s: float = 20.0      # heuristic AND sampling-limited -- see C3
    turn_max_dt_s: float = 120.0       # heuristic
    turn_min_sog_kn: float = 5.0       # heuristic: course is ill-defined at low speed
    motion_cluster_dt_s: float = 600.0  # heuristic: a single bad fix produces two
                                        #   consecutive violations (out, then back),
                                        #   so adjacent ones merge into one event

    # ---------------- reproducibility ----------------
    random_seed: int = 20230101

    # ------------------------------------------------------------------
    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """(lon_min, lat_min, lon_max, lat_max) -- x/y order, as shapely expects."""
        return (self.lon_min, self.lat_min, self.lon_max, self.lat_max)

    @property
    def config_hash(self) -> str:
        """Short stable hash of the threshold set.

        Stamped onto every detection row so a result can always be tied back to
        the exact settings that produced it. This is what makes the sensitivity
        analysis coherent rather than a pile of unlabelled reruns.
        """
        payload = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:6]

    def variant(self, **overrides) -> "Config":
        """Return a copy with the given thresholds replaced."""
        return replace(self, **overrides)


BASELINE = Config()

# Threshold sets for the Day 9 sensitivity sweep. Defined here rather than in
# the notebook so that the swept values are version-controlled alongside the
# baseline they are being compared against.
SENSITIVITY_SETS = {
    "strict": BASELINE.variant(
        gap_min_s=3600.0,
        loiter_min_minutes=120.0,
        anchorage_buffer_m=1000.0,
        speed_ceiling_kn=45.0,
    ),
    "baseline": BASELINE,
    "permissive": BASELINE.variant(
        gap_min_s=900.0,
        loiter_min_minutes=30.0,
        anchorage_buffer_m=0.0,
        speed_ceiling_kn=35.0,
    ),
}


# --------------------------------------------------------------------------
# Threshold provenance
# --------------------------------------------------------------------------
# Parallel to the dataclass fields, this table records WHY each number is what
# it is and whether it was derived or chosen. It is rendered directly into the
# README threshold table, so the two can never drift apart.

Kind = str  # "physical" | "empirical" | "heuristic"

THRESHOLD_BASIS: dict[str, tuple[Kind, str]] = {
    "gap_min_s": (
        "physical",
        "30x the documented 1 point/vessel/minute archive sampling rate. Well "
        "beyond anything NOAA's decimation can explain.",
    ),
    "gap_max_s": (
        "heuristic",
        "Upper bound on what counts as a transmission gap. Beyond 24 hours a "
        "vessel has left the region or been laid up -- a different phenomenon "
        "from going dark while under way, and one this rule is not about. "
        "Added after hand-verification surfaced a 473-hour 'gap'.",
    ),
    "gap_min_sog_kn": (
        "heuristic",
        "Distinguishes 'under way' from alongside. Without it, port-side "
        "false positives swamp the rule.",
    ),
    "gap_edge_margin_m": (
        "heuristic",
        "Excludes vessels that merely left and re-entered the study rectangle "
        "-- the rule's most common false positive.",
    ),
    "gap_max_transit_kn": (
        "physical",
        "Above this, the displacement across the gap is a position error "
        "rather than a transit. Recorded as evidence either way.",
    ),
    "loiter_max_sog_kn": (
        "heuristic",
        "Below typical drift; a vessel making way is not loitering.",
    ),
    "loiter_min_minutes": (
        "heuristic",
        "Long enough to exclude waiting for a bridge, a lock, or traffic.",
    ),
    "loiter_max_hours": (
        "heuristic",
        "Upper bound on loitering. A vessel stationary for days is berthed or "
        "laid up. This catches single-user berths, which the distinct-MMSI "
        "mask cannot detect because only one vessel ever occupies them. Added "
        "after hand-verification surfaced a 246-hour 'loitering' event.",
    ),
    "loiter_radius_m": (
        "heuristic",
        "Allows for anchor swing and GPS scatter while still meaning "
        "'in one place'.",
    ),
    "anchorage_buffer_m": (
        "heuristic",
        "A vessel 50 m outside a charted anchorage line is anchored, not "
        "loitering. Swept at 0 / 500 / 1000 m in the sensitivity analysis.",
    ),
    "berth_grid_m": (
        "heuristic",
        "Cell size for the empirical berth mask. Roughly one ship length.",
    ),
    "berth_min_distinct_mmsi": (
        "heuristic",
        "A cell where this many DIFFERENT vessels each sat still over the "
        "month is a berth, not an anomaly. Data-derived, needs no external "
        "file.",
    ),
    "speed_ceiling_kn": (
        "physical",
        "No commercial vessel in a confined bay exceeds this. Above it, the "
        "position pair is a data error.",
    ),
    "speed_ceiling_pct": (
        "empirical",
        "Per-VesselType ceiling taken at this percentile of that type's own "
        "observed SOG. More defensible than a single hardcoded number.",
    ),
    "speed_mismatch_kn": (
        "heuristic",
        "Catches position jumps that the absolute ceiling misses because the "
        "reported SOG looks normal.",
    ),
    "motion_max_dt_s": (
        "physical",
        "Over longer intervals an averaged implied speed hides the real "
        "motion, making the estimate meaningless.",
    ),
    "motion_min_dt_s": (
        "physical",
        "Below this the implied speed is dominated by timestamp quantisation: "
        "a 1-second interval turns any position error into thousands of "
        "knots. It is also where MMSI collisions -- two vessels transmitting "
        "the same identifier -- produce apparent teleports. Added after "
        "hand-verification surfaced a 42,890 kn detection at dt = 1 s.",
    ),
    "turn_rate_deg_s": (
        "heuristic",
        "SAMPLING-LIMITED. The archive is decimated to one point per minute, "
        "so real turn rate is unobservable; this measures average course "
        "change across a ~60 s window. A heuristic assumption, not a "
        "vessel-dynamics result.",
    ),
    "turn_max_dt_s": (
        "heuristic",
        "Beyond two sampling intervals, a course delta cannot be attributed "
        "to a single manoeuvre.",
    ),
    "turn_min_sog_kn": (
        "heuristic",
        "Course over ground is ill-defined for a nearly stationary vessel.",
    ),
    "motion_cluster_dt_s": (
        "heuristic",
        "A single bad GPS fix produces two consecutive violations -- one "
        "jumping out, one jumping back. Adjacent violations merge into one "
        "event.",
    ),
    "sog_sentinel": (
        "physical",
        "ITU message spec value for 'speed over ground not available'. "
        "Verified empirically against the archive before use.",
    ),
    "cog_sentinel": (
        "physical",
        "ITU message spec value for 'course over ground not available'. "
        "Verified empirically against the archive before use.",
    ),
    "mmsi_mid_min": (
        "physical",
        "Lower bound of the ITU Maritime Identification Digits range. Outside "
        "it, the transponder is misconfigured.",
    ),
    "mmsi_mid_max": (
        "physical",
        "Upper bound of the ITU Maritime Identification Digits range.",
    ),
}


def threshold_table(cfg: Config = BASELINE) -> list[dict]:
    """Thresholds with their value, kind, and rationale -- for the README table."""
    rows = []
    for f in fields(cfg):
        if f.name not in THRESHOLD_BASIS:
            continue
        kind, why = THRESHOLD_BASIS[f.name]
        rows.append(
            {
                "constant": f.name,
                "value": getattr(cfg, f.name),
                "kind": kind,
                "basis": why,
            }
        )
    return rows


# Navigation status codes used by name rather than by magic number.
STATUS_MOORED = 5
STATUS_AT_ANCHOR = 1

# ITU vessel type code ranges, for readable labels on detections.
VESSEL_TYPE_LABELS = {
    (0, 0): "Not available",
    (1, 19): "Reserved",
    (20, 29): "Wing in ground",
    (30, 30): "Fishing",
    (31, 32): "Towing",
    (33, 35): "Dredging / military",
    (36, 37): "Sailing / pleasure",
    (38, 39): "Reserved",
    (40, 49): "High-speed craft",
    (50, 50): "Pilot",
    (51, 51): "Search and rescue",
    (52, 52): "Tug",
    (53, 53): "Port tender",
    (54, 54): "Anti-pollution",
    (55, 55): "Law enforcement",
    (56, 57): "Local vessel",
    (58, 58): "Medical transport",
    (59, 59): "Non-combatant",
    (60, 69): "Passenger",
    (70, 79): "Cargo",
    (80, 89): "Tanker",
    (90, 99): "Other",
}


def vessel_type_label(code) -> str:
    """Plain-English label for an ITU vessel type code."""
    try:
        c = int(code)
    except (TypeError, ValueError):
        return "Unknown"
    for (lo, hi), label in VESSEL_TYPE_LABELS.items():
        if lo <= c <= hi:
            return label
    return "Unknown"
