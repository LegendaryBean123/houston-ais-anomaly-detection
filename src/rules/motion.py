"""Rule C -- physically implausible motion between consecutive reports.

Three sub-rules, all comparing what the positions imply against what physics
and the vessel's own report allow:

**C1 -- implied speed over a physical ceiling.** Two tiers: an absolute 40 kn
ceiling, above which the position pair is a data error for any commercial
vessel in a confined bay, and a per-vessel-type empirical ceiling at the 99.9th
percentile of that type's own observed SOG. The second is data-derived and
considerably more defensible than one hardcoded number.

**C2 -- implied speed contradicts reported speed.** Catches position jumps that
C1 misses because the reported SOG looks normal. This is the closest the
project comes to a spoofing-like signature, which is exactly why it is never
called one: a transponder fault, a receiver error, and two vessels sharing an
MMSI all produce the same pattern.

**C3 -- implausible turn rate.** First on the cut list, and the data says so
more sharply than the plan anticipated.

A course change is bounded at +/-180 degrees, so the largest turn rate this
archive can *represent* over an interval of dt seconds is 180/dt deg/s -- see
:func:`max_observable_turn_rate`. At the documented one-point-per-minute
sampling that ceiling is **3 deg/s**. The configured 20 deg/s threshold is
therefore not merely conservative, it is **arithmetically unreachable** for any
interval longer than 9 seconds, and 9 seconds is far below the sampling rate.

C3 consequently detects nothing on this dataset, and cannot. That is a real
result about the interaction between a threshold and a data source, not a bug
and not an empty rule: the only way to make C3 fire is to admit sub-second
intervals, which are duplicate or MMSI-collision artefacts rather than
manoeuvres. The rule is kept, implemented and reported at zero, because a rule
that provably cannot fire is more informative than a rule quietly deleted.

A note on clustering: a single bad GPS fix produces **two** consecutive
violations -- one jumping out to the bad position, one jumping back. Counting
those as two events would inflate every number in the results table, so
adjacent violations from the same vessel are merged into one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import BASELINE, Config
from ..schema import assemble, empty, make_detection


def max_observable_turn_rate(dt_s: float) -> float:
    """Largest turn rate this archive can represent over an interval of ``dt_s``.

    A signed course delta is bounded at +/-180 degrees, so no sampling interval
    can express a rate above 180/dt. This is a property of the data, not of any
    vessel: at the nominal 60 s sampling the ceiling is 3 deg/s.
    """
    return 180.0 / dt_s if dt_s > 0 else float("inf")


def c3_is_satisfiable(cfg: Config = BASELINE) -> tuple[bool, float, float]:
    """Whether C3's threshold is reachable at all, given the Δt guards.

    Returns (satisfiable, best-case observable rate, configured threshold).
    The best case is at the shortest interval C3 will consider.
    """
    best = max_observable_turn_rate(cfg.motion_min_dt_s)
    return best > cfg.turn_rate_deg_s, best, cfg.turn_rate_deg_s


def empirical_speed_ceilings(tracks: pd.DataFrame, cfg: Config = BASELINE) -> pd.Series:
    """Per-VesselType speed ceiling at the configured percentile of observed SOG.

    Data-derived rather than assumed: a tug's plausible maximum is not a
    container ship's. Types with too little data to support a percentile fall
    back to the absolute ceiling.
    """
    sog = tracks.loc[tracks["SOG"].notna(), ["VesselType", "SOG"]]
    if sog.empty:
        return pd.Series(dtype="float64")

    counts = sog.groupby("VesselType").size()
    ceilings = sog.groupby("VesselType")["SOG"].quantile(cfg.speed_ceiling_pct / 100.0)

    # A percentile from a handful of samples is noise, not a ceiling.
    ceilings = ceilings[counts >= 1000]
    return ceilings.clip(upper=cfg.speed_ceiling_kn)


def _cluster(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Merge violations from the same vessel that are adjacent in time."""
    if df.empty:
        return df
    df = df.sort_values(["MMSI", "BaseDateTime"], kind="mergesort")
    new_vessel = df["MMSI"].to_numpy() != np.roll(df["MMSI"].to_numpy(), 1)
    new_vessel[0] = True
    elapsed = df.groupby("MMSI", sort=False)["BaseDateTime"].diff().dt.total_seconds()
    far_apart = (elapsed > cfg.motion_cluster_dt_s).fillna(True).to_numpy()
    df = df.copy()
    df["cluster_id"] = np.cumsum(new_vessel | far_apart) - 1
    return df


def _collapse(cluster: pd.DataFrame) -> pd.Series:
    """Pick the most extreme ping in a cluster to represent the event."""
    return cluster.loc[cluster["_severity"].idxmax()]


def detect(tracks: pd.DataFrame, cfg: Config = BASELINE) -> pd.DataFrame:
    """Run C1, C2 and C3 over the trajectory frame."""
    rows: list[dict] = []
    ceilings = empirical_speed_ceilings(tracks, cfg)

    # Only consecutive pings whose interval makes an averaged speed meaningful.
    # Too long and the average hides the real motion; too short and timestamp
    # quantisation dominates -- a 1-second interval turns a position error into
    # tens of thousands of knots, and is also the signature of two vessels
    # sharing an MMSI.
    usable = tracks[
        tracks["dt_s"].notna()
        & (tracks["dt_s"] >= cfg.motion_min_dt_s)
        & (tracks["dt_s"] <= cfg.motion_max_dt_s)
        & tracks["v_implied"].notna()
    ]

    rows += _detect_c1(usable, ceilings, cfg)
    rows += _detect_c2(usable, cfg)
    rows += _detect_c3(usable, cfg)

    return assemble(rows) if rows else empty()


# --------------------------------------------------------------------------
# C1 -- implied speed over ceiling
# --------------------------------------------------------------------------

def _detect_c1(usable: pd.DataFrame, ceilings: pd.Series, cfg: Config) -> list[dict]:
    applicable = usable["VesselType"].map(ceilings)
    ceiling = applicable.fillna(cfg.speed_ceiling_kn).clip(upper=cfg.speed_ceiling_kn)

    hits = usable[usable["v_implied"] > ceiling].copy()
    if hits.empty:
        return []

    hits["_ceiling"] = ceiling.loc[hits.index]
    hits["_severity"] = hits["v_implied"] - hits["_ceiling"]

    out = []
    for _, ev in _cluster(hits, cfg).groupby("cluster_id", sort=False):
        r = _collapse(ev)
        used_empirical = bool(r["_ceiling"] < cfg.speed_ceiling_kn)
        out.append(
            make_detection(
                rule="C1",
                mmsi=r["MMSI"],
                t_start=r["BaseDateTime"] - pd.Timedelta(seconds=float(r["dt_s"])),
                t_end=r["BaseDateTime"],
                lat=r["LAT"],
                lon=r["LON"],
                vessel_name=r["VesselName"],
                vessel_type=r["VesselType"],
                evidence={
                    "dt_s": r["dt_s"],
                    "distance_m": r["dist_m"],
                    "implied_speed_kn": r["v_implied"],
                    "reported_sog_kn": r["SOG"],
                    "ceiling_kn": r["_ceiling"],
                    "exceeds_ceiling_by_kn": r["_severity"],
                    "n_pings_in_cluster": len(ev),
                },
                explanation=(
                    f"Consecutive positions {float(r['dist_m']):,.0f} m apart "
                    f"{float(r['dt_s']):,.0f} s apart imply "
                    f"{float(r['v_implied']):,.1f} kn, above the "
                    f"{float(r['_ceiling']):,.1f} kn "
                    f"{'empirical ceiling for this vessel type' if used_empirical else 'absolute ceiling'}."
                ),
                cfg=cfg,
            )
        )
    return out


# --------------------------------------------------------------------------
# C2 -- implied speed contradicts reported speed
# --------------------------------------------------------------------------

def _detect_c2(usable: pd.DataFrame, cfg: Config) -> list[dict]:
    have_sog = usable[usable["SOG"].notna()].copy()
    if have_sog.empty:
        return []

    have_sog["_mismatch"] = (have_sog["v_implied"] - have_sog["SOG"]).abs()
    hits = have_sog[have_sog["_mismatch"] > cfg.speed_mismatch_kn].copy()
    if hits.empty:
        return []
    hits["_severity"] = hits["_mismatch"]

    out = []
    for _, ev in _cluster(hits, cfg).groupby("cluster_id", sort=False):
        r = _collapse(ev)
        out.append(
            make_detection(
                rule="C2",
                mmsi=r["MMSI"],
                t_start=r["BaseDateTime"] - pd.Timedelta(seconds=float(r["dt_s"])),
                t_end=r["BaseDateTime"],
                lat=r["LAT"],
                lon=r["LON"],
                vessel_name=r["VesselName"],
                vessel_type=r["VesselType"],
                evidence={
                    "dt_s": r["dt_s"],
                    "distance_m": r["dist_m"],
                    "implied_speed_kn": r["v_implied"],
                    "reported_sog_kn": r["SOG"],
                    "difference_kn": r["_mismatch"],
                    "threshold_kn": cfg.speed_mismatch_kn,
                    "n_pings_in_cluster": len(ev),
                },
                explanation=(
                    f"Positions imply {float(r['v_implied']):,.1f} kn while the "
                    f"vessel reported {float(r['SOG']):,.1f} kn, a difference of "
                    f"{float(r['_mismatch']):,.1f} kn over {float(r['dt_s']):,.0f} s."
                ),
                cfg=cfg,
            )
        )
    return out


# --------------------------------------------------------------------------
# C3 -- implausible turn rate (sampling-limited)
# --------------------------------------------------------------------------

def _detect_c3(usable: pd.DataFrame, cfg: Config) -> list[dict]:
    """Turn rate over a ~60 s sampling window.

    See the module docstring: at one point per minute the real turn rate cannot
    be observed, so every detection here is a statement about *average* course
    change, and the threshold is a heuristic. Each row carries a
    ``long_sampling_gap`` benign flag when the interval spans more than two
    nominal sampling periods, because the smearing is worse there.
    """
    satisfiable, best_rate, threshold = c3_is_satisfiable(cfg)
    if not satisfiable:
        print(
            f"    C3: threshold {threshold:g} deg/s is unreachable -- the "
            f"largest rate representable at the {cfg.motion_min_dt_s:g} s "
            f"minimum interval is {best_rate:g} deg/s (180 deg / dt). "
            f"Reporting zero candidates by construction."
        )
        return []

    turning = usable[
        usable["dcog"].notna()
        & (usable["dt_s"] <= cfg.turn_max_dt_s)
        & (usable["SOG"] > cfg.turn_min_sog_kn)
    ].copy()
    if turning.empty:
        return []

    turning["_rate"] = turning["dcog"].abs() / turning["dt_s"]
    hits = turning[turning["_rate"] > cfg.turn_rate_deg_s].copy()
    if hits.empty:
        return []
    hits["_severity"] = hits["_rate"]

    out = []
    for _, ev in _cluster(hits, cfg).groupby("cluster_id", sort=False):
        r = _collapse(ev)
        flags = ["long_sampling_gap"] if float(r["dt_s"]) > 120 else []
        out.append(
            make_detection(
                rule="C3",
                mmsi=r["MMSI"],
                t_start=r["BaseDateTime"] - pd.Timedelta(seconds=float(r["dt_s"])),
                t_end=r["BaseDateTime"],
                lat=r["LAT"],
                lon=r["LON"],
                vessel_name=r["VesselName"],
                vessel_type=r["VesselType"],
                benign_flags=flags,
                evidence={
                    "dt_s": r["dt_s"],
                    "course_change_deg": r["dcog"],
                    "turn_rate_deg_s": r["_rate"],
                    "threshold_deg_s": cfg.turn_rate_deg_s,
                    "reported_sog_kn": r["SOG"],
                    "n_pings_in_cluster": len(ev),
                },
                explanation=(
                    f"Course changed {float(r['dcog']):+,.0f} deg over "
                    f"{float(r['dt_s']):,.0f} s, an average of "
                    f"{float(r['_rate']):,.1f} deg/s. Note the archive is sampled "
                    f"at about one point per minute, so this is an average across "
                    f"the interval and not a measured turn rate."
                ),
                cfg=cfg,
            )
        )
    return out
