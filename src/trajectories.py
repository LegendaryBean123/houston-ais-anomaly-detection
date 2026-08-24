"""Reconstruct per-vessel trajectories and derive the motion columns.

This is the computational spine: every rule reads columns produced here.

A **track** is a maximal run of consecutive pings from one MMSI whose gaps stay
below the gap threshold. A gap therefore *splits* a track into two segments --
which is precisely what Rule A detects, so the segmentation and the detection
are the same operation viewed from two sides.

MMSI is used as the vessel identity key. It is imperfect: it can be reassigned
between vessels, misconfigured, or duplicated by two vessels transmitting the
same number. That is recorded as a limitation rather than worked around,
because nothing in the data can resolve it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BASELINE, Config
from .geo import KN_PER_MS, haversine

# Columns produced here, in the order they are added.
DERIVED_COLUMNS = [
    "dt_s", "dist_m", "v_implied", "dcog", "is_gap", "seg_id",
]


def signed_course_delta(cog: pd.Series, prev_cog: pd.Series) -> pd.Series:
    """Signed change in course, wrapped to (-180, +180].

    The wraparound is the single line in this project most likely to be
    silently wrong. A course change from 350 deg to 010 deg is **+20**, not
    -340. Tested explicitly in ``tests/test_geo.py``.
    """
    return ((cog - prev_cog + 180.0) % 360.0) - 180.0


def build(df: pd.DataFrame, cfg: Config = BASELINE) -> pd.DataFrame:
    """Sort by (MMSI, time) and add the derived motion columns.

    All downstream logic depends on this ordering, so it is done exactly once
    here and every later operation uses ``.shift()`` within group rather than
    re-sorting.
    """
    out = df.sort_values(["MMSI", "BaseDateTime"], kind="mergesort").reset_index(drop=True)
    grp = out.groupby("MMSI", sort=False)

    # Time between consecutive pings from the same vessel.
    out["dt_s"] = grp["BaseDateTime"].diff().dt.total_seconds()

    # Great-circle distance from the previous ping.
    prev_lat = grp["LAT"].shift()
    prev_lon = grp["LON"].shift()
    out["dist_m"] = haversine(prev_lat, prev_lon, out["LAT"], out["LON"])
    out.loc[out["dt_s"].isna(), "dist_m"] = np.nan

    # Speed the positions imply, independent of the vessel's own SOG report.
    # Divergence between the two is what Rule C2 looks for.
    with np.errstate(divide="ignore", invalid="ignore"):
        out["v_implied"] = np.where(
            out["dt_s"].to_numpy() > 0,
            out["dist_m"].to_numpy() / out["dt_s"].to_numpy() * KN_PER_MS,
            np.nan,
        )

    out["dcog"] = signed_course_delta(out["COG"], grp["COG"].shift())

    # A gap splits the track. seg_id increments at each gap within a vessel, so
    # (MMSI, seg_id) identifies one continuous segment.
    out["is_gap"] = out["dt_s"] > cfg.gap_min_s
    out["seg_id"] = out.groupby("MMSI", sort=False)["is_gap"].cumsum().astype("int32")

    return out


def profile(tracks: pd.DataFrame) -> dict:
    """Summary statistics used to confirm the documented sampling rate."""
    dt = tracks["dt_s"].dropna()
    intervals = dt[dt > 0]
    return {
        "rows": len(tracks),
        "distinct_mmsi": tracks["MMSI"].nunique(),
        "distinct_vessel_types": tracks["VesselType"].nunique(dropna=True),
        "t_min": tracks["BaseDateTime"].min(),
        "t_max": tracks["BaseDateTime"].max(),
        "vessel_days": int(
            tracks.assign(_d=tracks["BaseDateTime"].dt.date)
            .drop_duplicates(["MMSI", "_d"])
            .shape[0]
        ),
        "dt_median_s": float(intervals.median()) if len(intervals) else float("nan"),
        "dt_p10_s": float(intervals.quantile(0.10)) if len(intervals) else float("nan"),
        "dt_p90_s": float(intervals.quantile(0.90)) if len(intervals) else float("nan"),
        "segments": int(tracks.groupby(["MMSI", "seg_id"], sort=False).ngroups),
        "gaps": int(tracks["is_gap"].sum()),
    }


def stationary_runs(tracks: pd.DataFrame, cfg: Config = BASELINE) -> pd.DataFrame:
    """Group consecutive low-speed pings into candidate stationary runs.

    Used by Rule B. A run is a maximal sequence of pings from one vessel, all
    below the loitering speed threshold, with no transmission gap in the
    middle -- a run interrupted by a gap is two runs, since nothing is known
    about the vessel's position in between.

    The returned frame is one row per run with its extent in time and space;
    the containment-radius and duration tests are applied by the rule itself.
    """
    slow = tracks["SOG"] < cfg.loiter_max_sog_kn
    df = tracks.loc[slow, [
        "MMSI", "BaseDateTime", "LAT", "LON", "SOG", "Status",
        "VesselName", "VesselType", "dt_s", "seg_id",
    ]].copy()
    if df.empty:
        return pd.DataFrame(columns=["MMSI", "run_id"])

    # A new run starts at a vessel change, a segment change (i.e. after a
    # transmission gap), or a break in the run of slow pings.
    idx = df.index.to_numpy()
    new_vessel = df["MMSI"].to_numpy() != np.roll(df["MMSI"].to_numpy(), 1)
    new_vessel[0] = True
    new_segment = df["seg_id"].to_numpy() != np.roll(df["seg_id"].to_numpy(), 1)
    new_segment[0] = True
    not_consecutive = np.diff(idx, prepend=idx[0] - 1) != 1

    df["run_id"] = np.cumsum(new_vessel | new_segment | not_consecutive) - 1
    return df


def summarise_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Collapse stationary runs to one row each, with duration and extent."""
    if runs.empty:
        return pd.DataFrame()

    grouped = runs.groupby("run_id", sort=False)
    out = grouped.agg(
        mmsi=("MMSI", "first"),
        vessel_name=("VesselName", "first"),
        vessel_type=("VesselType", "first"),
        t_start=("BaseDateTime", "min"),
        t_end=("BaseDateTime", "max"),
        n_pings=("BaseDateTime", "size"),
        lat=("LAT", "mean"),
        lon=("LON", "mean"),
        lat_min=("LAT", "min"),
        lat_max=("LAT", "max"),
        lon_min=("LON", "min"),
        lon_max=("LON", "max"),
        max_sog=("SOG", "max"),
        status_moored_frac=("Status", lambda s: float((s == 5).mean())),
    ).reset_index()

    out["duration_s"] = (out["t_end"] - out["t_start"]).dt.total_seconds()

    # Containment radius: the greatest distance from the run's centroid to any
    # of its pings would need the full point set, so the diagonal of the
    # bounding box is used as a conservative (over-)estimate of extent.
    out["extent_m"] = haversine(
        out["lat_min"], out["lon_min"], out["lat_max"], out["lon_max"]
    )
    return out
