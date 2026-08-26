"""Rule A -- AIS transmission gaps.

A candidate gap is a break in transmission by a vessel that was **under way
inside the study area** and later **reappeared inside the study area**.

All of the following must hold:

===  ==========================================================  ==============
 a   interval between consecutive pings                          > 1800 s
 b   last point before the gap is inside the study area          --
 c   first point after the gap is inside the study area          --
 d   SOG at the last point before the gap                        > 2.0 kn
 e   implied transit speed across the gap                        < 40 kn
 f   last point is not within the study-rectangle edge margin     > 2000 m
===  ==========================================================  ==============

Condition (d) is the one that makes the rule work at all. A moored ship going
quiet is a switched-off radio, not a vessel that stopped reporting while
under way; without this test, port-side false positives swamp everything else.

Condition (f) removes the rule's most common false positive: a vessel that
simply left the study rectangle and came back. That is geography, not
behaviour, and the rectangle is an artefact of this analysis rather than
anything real.

**What this rule cannot distinguish.** A shore-station outage looks exactly
like a vessel going dark, and nothing in the data separates them. The
signature is that many vessels go quiet in the same place at the same time --
so :func:`receiver_outage_clusters` looks for exactly that, and affected
detections are flagged rather than deleted. A suspected receiver outage is a
real and interesting finding about the dataset, and it is reported as one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import BASELINE, Config
from ..geo import distance_to_bbox_edge
from ..schema import assemble, empty, make_detection


def _gap_frame(tracks: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Rows where a gap ends, carrying the state on both sides of the gap.

    The gap-flagged row is the *first ping after* the gap; the preceding row of
    the same vessel is the last ping before it.

    The gap test is recomputed here from ``cfg`` rather than reusing the
    ``is_gap`` column that :func:`trajectories.build` produced. That column
    exists to split segments and was computed under whatever config built the
    frame; reusing it would silently pin this rule to that threshold, and the
    sensitivity analysis would report an unchanging count no matter what
    ``gap_min_s`` it swept.
    """
    grp = tracks.groupby("MMSI", sort=False)
    df = tracks.copy()
    df["prev_lat"] = grp["LAT"].shift()
    df["prev_lon"] = grp["LON"].shift()
    df["prev_sog"] = grp["SOG"].shift()
    df["prev_time"] = grp["BaseDateTime"].shift()

    is_gap = (df["dt_s"] > cfg.gap_min_s).fillna(False)
    return df[is_gap]


def receiver_outage_clusters(
    gaps: pd.DataFrame, cfg: Config = BASELINE,
    min_vessels: int = 5, window_minutes: int = 30,
) -> pd.DataFrame:
    """Find times when many vessels stopped transmitting together.

    Simultaneous loss of many vessels is a shore-receiver problem, not vessel
    behaviour. This cannot be proven from AIS alone, so the result is reported
    as a candidate explanation and used to flag affected detections -- never to
    silently drop them.
    """
    if gaps.empty:
        return pd.DataFrame(columns=["window", "n_vessels"])

    binned = gaps.assign(
        window=gaps["prev_time"].dt.floor(f"{window_minutes}min")
    )
    counts = (
        binned.groupby("window")["MMSI"].nunique()
        .reset_index(name="n_vessels")
        .query("n_vessels >= @min_vessels")
        .sort_values("n_vessels", ascending=False)
    )
    return counts


def detect(tracks: pd.DataFrame, cfg: Config = BASELINE,
           report: dict | None = None) -> pd.DataFrame:
    """Find candidate transmission gaps.

    ``report`` is filled with the count surviving each condition if a dict is
    supplied, so the exclusion funnel can be reported rather than assumed.
    """
    gaps = _gap_frame(tracks, cfg)
    if gaps.empty:
        return empty()

    # (a) bounded above as well as below. Beyond the upper bound the vessel has
    # left the region or been laid up for weeks, which is a different
    # phenomenon from going dark while under way and is not what this rule is
    # about. Without the bound the largest "gaps" in the month are 400+ hours.
    bounded = gaps["dt_s"] <= cfg.gap_max_s

    # (d) under way before the gap. A vessel with no SOG report cannot be shown
    # to have been under way, so it does not qualify.
    under_way = gaps["prev_sog"] > cfg.gap_min_sog_kn

    # (b, c) both endpoints inside the study area. Acquisition already clipped
    # to the rectangle, so this is a guard against a future unclipped input
    # rather than a filter that removes rows today.
    inside = (
        gaps["LAT"].between(cfg.lat_min, cfg.lat_max)
        & gaps["LON"].between(cfg.lon_min, cfg.lon_max)
        & gaps["prev_lat"].between(cfg.lat_min, cfg.lat_max)
        & gaps["prev_lon"].between(cfg.lon_min, cfg.lon_max)
    )

    # (f) the vessel did not simply leave and re-enter the rectangle.
    edge_before = distance_to_bbox_edge(gaps["prev_lat"], gaps["prev_lon"], cfg)
    edge_after = distance_to_bbox_edge(gaps["LAT"], gaps["LON"], cfg)
    away_from_edge = (
        (edge_before > cfg.gap_edge_margin_m) & (edge_after > cfg.gap_edge_margin_m)
    )

    keep = bounded & under_way & inside & away_from_edge
    if report is not None:
        report.update({
            "gaps_over_threshold": int(len(gaps)),
            "after_upper_bound": int(bounded.sum()),
            "after_under_way_filter": int((bounded & under_way).sum()),
            "after_edge_margin": int(keep.sum()),
            "excluded_as_laid_up": int((~bounded).sum()),
        })

    hits = gaps[keep].copy()
    if hits.empty:
        return empty()

    hits["_edge_before_m"] = edge_before[keep.to_numpy()]
    hits["_edge_after_m"] = edge_after[keep.to_numpy()]

    outages = receiver_outage_clusters(gaps, cfg)
    outage_windows = set(outages["window"]) if not outages.empty else set()

    rows = []
    for _, r in hits.iterrows():
        transit_kn = float(r["v_implied"]) if pd.notna(r["v_implied"]) else np.nan

        flags = []
        # (e) is recorded as evidence either way, and demotes rather than
        # excludes: an implausible transit means the position pair is suspect,
        # not that the gap did not happen.
        plausible_transit = pd.notna(transit_kn) and transit_kn < cfg.gap_max_transit_kn
        if min(float(r["_edge_before_m"]), float(r["_edge_after_m"])) < 2 * cfg.gap_edge_margin_m:
            flags.append("near_bbox_edge")
        if pd.notna(r["prev_time"]) and r["prev_time"].floor("30min") in outage_windows:
            flags.append("receiver_outage_cluster")

        hours = float(r["dt_s"]) / 3600.0
        rows.append(
            make_detection(
                rule="A",
                mmsi=r["MMSI"],
                t_start=r["prev_time"],
                t_end=r["BaseDateTime"],
                duration_s=float(r["dt_s"]),
                lat=r["prev_lat"],
                lon=r["prev_lon"],
                lat_end=r["LAT"],
                lon_end=r["LON"],
                vessel_name=r["VesselName"],
                vessel_type=r["VesselType"],
                benign_flags=flags,
                evidence={
                    "gap_s": r["dt_s"],
                    "displacement_m": r["dist_m"],
                    "sog_before_kn": r["prev_sog"],
                    "implied_transit_kn": transit_kn,
                    "transit_plausible": bool(plausible_transit),
                    "edge_distance_before_m": r["_edge_before_m"],
                    "edge_distance_after_m": r["_edge_after_m"],
                },
                explanation=(
                    f"Vessel was under way at {float(r['prev_sog']):,.1f} kn and "
                    f"stopped transmitting for {hours:,.1f} h, reappearing "
                    f"{float(r['dist_m']) / 1000:,.1f} km away. Implied transit "
                    f"speed of {transit_kn:,.1f} kn is "
                    f"{'plausible' if plausible_transit else 'not plausible'} "
                    f"for the interval."
                ),
                cfg=cfg,
            )
        )

    return assemble(rows)
