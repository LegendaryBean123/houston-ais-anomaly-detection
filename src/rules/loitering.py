"""Rule B -- sustained loitering outside designated anchorages.

A candidate is a vessel that stays effectively stationary for a sustained
period at a place that is neither a designated anchorage nor an identifiable
berth.

======================  ==============  ==================================
Condition               Threshold       Rationale
======================  ==============  ==================================
Speed                   SOG < 0.5 kn    below typical drift
Duration                >= 60 min       excludes waiting for a bridge
Containment radius      <= 500 m        anchor swing + GPS scatter
Outside anchorages      +500 m buffer   50 m outside a line is anchored
Not moored              Status != 5     excludes self-reported dockside
Not at a berth          empirical mask  see below
======================  ==============  ==================================

**This is the highest-severity risk in the project.** The Houston Ship Channel
is lined with terminals. Moored ships sit still, for hours, outside anchorage
polygons. Without exclusion they produce hundreds of meaningless detections and
the rule becomes worthless. Two defences, both required:

1. *Status filter.* Drop vessels self-reporting "moored". Cheap, but
   self-reported and therefore unreliable -- a vessel that never updates its
   status slips straight through.

2. *Empirical berth mask.* Grid the study area into ~200 m cells and count how
   many **distinct vessels** were stationary in each cell across the month. A
   place where thirty different ships each sat still is a berth, not an
   anomaly. This is derived from the data itself, needs no external file, and
   catches exactly the cases the status filter misses.

Counts are recorded before and after each exclusion. That comparison is itself
one of the stronger results in the repository, because it quantifies how much
of the raw signal was infrastructure rather than behaviour.

Other benign explanations, which the rule cannot separate and does not claim
to: vessels awaiting a pilot, weather holds, dredging and construction spreads
legitimately holding station, and tug fleets idling at a station. VesselType is
recorded on every detection so a reviewer can recognise these.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import BASELINE, Config, STATUS_MOORED
from ..geo import (
    M_PER_DEG_LAT,
    anchorage_union,
    haversine,
    m_per_deg_lon,
    points_within,
)
from ..schema import assemble, empty, make_detection
from ..trajectories import stationary_runs, summarise_runs


def berth_mask(tracks: pd.DataFrame, cfg: Config = BASELINE) -> pd.DataFrame:
    """Cells where enough distinct vessels sat still to indicate infrastructure.

    Returns one row per masked cell with the distinct-vessel count that earned
    it the mask, so the mask itself is inspectable and can be plotted against
    the shoreline as a sanity check.
    """
    slow = tracks[tracks["SOG"] < cfg.loiter_max_sog_kn]
    if slow.empty:
        return pd.DataFrame(columns=["cell_lat", "cell_lon", "n_distinct_mmsi"])

    mid_lat = (cfg.lat_min + cfg.lat_max) / 2.0
    dlat = cfg.berth_grid_m / M_PER_DEG_LAT
    dlon = cfg.berth_grid_m / m_per_deg_lon(mid_lat)

    cells = pd.DataFrame({
        "cell_lat": np.floor(slow["LAT"].to_numpy() / dlat).astype("int64"),
        "cell_lon": np.floor(slow["LON"].to_numpy() / dlon).astype("int64"),
        "MMSI": slow["MMSI"].to_numpy(),
    })

    counts = (
        cells.groupby(["cell_lat", "cell_lon"])["MMSI"]
        .nunique()
        .reset_index(name="n_distinct_mmsi")
    )
    return counts[counts["n_distinct_mmsi"] >= cfg.berth_min_distinct_mmsi]


def _cell_index(lat, lon, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    mid_lat = (cfg.lat_min + cfg.lat_max) / 2.0
    dlat = cfg.berth_grid_m / M_PER_DEG_LAT
    dlon = cfg.berth_grid_m / m_per_deg_lon(mid_lat)
    return (
        np.floor(np.asarray(lat, dtype="float64") / dlat).astype("int64"),
        np.floor(np.asarray(lon, dtype="float64") / dlon).astype("int64"),
    )


def prepare(tracks: pd.DataFrame, cfg: Config = BASELINE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the stationary-run summary and the berth mask.

    Split out from :func:`detect` because neither depends on the duration,
    radius, or anchorage-buffer thresholds -- only on the low-speed cutoff and
    the grid settings. The sensitivity sweep varies the former and can reuse
    these, which is the difference between a sweep that takes minutes and one
    that takes an hour.
    """
    runs = stationary_runs(tracks, cfg)
    summary = summarise_runs(runs) if not runs.empty else pd.DataFrame()
    mask = berth_mask(tracks, cfg)
    return summary, mask


def detect(tracks: pd.DataFrame, cfg: Config = BASELINE,
           report: dict | None = None,
           prepared: tuple[pd.DataFrame, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Find candidate loitering events.

    ``report`` is filled with the before/after counts at each exclusion stage
    if a dict is supplied -- these go into the README.

    ``prepared`` optionally supplies the (run summary, berth mask) pair from
    :func:`prepare`, to avoid recomputing them across a threshold sweep.
    """
    counts: dict[str, int] = {}

    if prepared is not None:
        summary, precomputed_mask = prepared
    else:
        summary, precomputed_mask = prepare(tracks, cfg)

    if summary.empty:
        if report is not None:
            report.update({"stationary_runs": 0})
        return empty()

    counts["stationary_runs"] = len(summary)

    # Sustained, genuinely in one place, and bounded above. A vessel that holds
    # station for days is berthed or laid up rather than loitering -- and this
    # is the case the distinct-MMSI berth mask structurally cannot catch, since
    # a single-user berth is occupied by exactly one vessel.
    sustained = summary[
        (summary["duration_s"] >= cfg.loiter_min_minutes * 60.0)
        & (summary["duration_s"] <= cfg.loiter_max_hours * 3600.0)
        & (summary["extent_m"] <= cfg.loiter_radius_m)
    ].copy()
    counts["after_duration_and_radius"] = len(sustained)
    counts["excluded_as_berthed_long_stay"] = int(
        (summary["duration_s"] > cfg.loiter_max_hours * 3600.0).sum()
    )
    if sustained.empty:
        if report is not None:
            report.update(counts)
        return empty()

    # Defence 1: self-reported moored status.
    moored = sustained["status_moored_frac"] > 0.5
    sustained = sustained[~moored]
    counts["after_status_filter"] = len(sustained)
    if sustained.empty:
        if report is not None:
            report.update(counts)
        return empty()

    # Designated anchorages, buffered outward.
    anchorages = anchorage_union(cfg.anchorage_buffer_m, cfg)
    in_anchorage = points_within(anchorages, sustained["lon"], sustained["lat"])
    sustained = sustained[~in_anchorage]
    counts["after_anchorage_exclusion"] = len(sustained)
    if sustained.empty:
        if report is not None:
            report.update(counts)
        return empty()

    # Defence 2: the empirical berth mask.
    mask = precomputed_mask
    masked_cells = set(zip(mask["cell_lat"], mask["cell_lon"])) if not mask.empty else set()
    cl, cn = _cell_index(sustained["lat"], sustained["lon"], cfg)
    at_berth = np.array([(a, b) in masked_cells for a, b in zip(cl, cn)])
    sustained = sustained[~at_berth]
    counts["after_berth_mask"] = len(sustained)

    # For context on the survivors: how close is the nearest anchorage edge?
    near_anchorage_geom = anchorage_union(cfg.anchorage_buffer_m + 1000.0, cfg)
    near_anchorage = points_within(
        near_anchorage_geom, sustained["lon"], sustained["lat"]
    ) if len(sustained) else np.zeros(0, dtype=bool)

    if report is not None:
        report.update(counts)
        report["berth_mask_cells"] = len(mask)

    rows = []
    for (_, r), near in zip(sustained.iterrows(), near_anchorage):
        flags = ["adjacent_anchorage"] if near else []
        hours = float(r["duration_s"]) / 3600.0
        rows.append(
            make_detection(
                rule="B",
                mmsi=r["mmsi"],
                t_start=r["t_start"],
                t_end=r["t_end"],
                duration_s=float(r["duration_s"]),
                lat=r["lat"],
                lon=r["lon"],
                vessel_name=r["vessel_name"],
                vessel_type=r["vessel_type"],
                benign_flags=flags,
                evidence={
                    "duration_s": r["duration_s"],
                    "duration_h": round(hours, 2),
                    "extent_m": r["extent_m"],
                    "max_sog_kn": r["max_sog"],
                    "n_pings": r["n_pings"],
                    "anchorage_buffer_m": cfg.anchorage_buffer_m,
                    "radius_threshold_m": cfg.loiter_radius_m,
                },
                explanation=(
                    f"Vessel remained within {float(r['extent_m']):,.0f} m for "
                    f"{hours:,.1f} h at a location outside all designated "
                    f"anchorages (buffered {cfg.anchorage_buffer_m:,.0f} m), "
                    f"not reporting moored status, and not in a grid cell used "
                    f"by other stationary vessels."
                ),
                cfg=cfg,
            )
        )

    return assemble(rows) if rows else empty()
