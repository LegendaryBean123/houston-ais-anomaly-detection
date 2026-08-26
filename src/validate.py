"""Validation: sensitivity, synthetic injection, and review sampling.

The dataset has no ground-truth labels, so there is no accuracy figure to
report and no false-positive rate to compute. What *can* be established is
narrower, and this module produces exactly those three things:

**Threshold sensitivity** (:func:`sweep`, :func:`threshold_sets`)
    How much do candidate counts move across a defensible range of thresholds?
    Establishes that the headline numbers are not an artefact of
    threshold-fishing. It does *not* identify which setting is correct --
    there is no criterion for correct.

**Synthetic injection** (:func:`inject_and_recover`)
    Fabricate known events in otherwise untouched tracks, re-run detection, and
    measure what fraction comes back. This is the only genuine performance
    number the project can produce. It says nothing about naturally-occurring
    anomalies -- only about ones shaped like the injections.

**Review sampling** (:func:`review_sample`)
    Draw a reproducible stratified sample for a human to inspect. The verdicts
    are written by the author, not generated here.

Every random choice uses ``cfg.random_seed``. An unreproducible validation
number is not a validation number.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from . import clean as clean_mod
from . import ingest, priority, schema, trajectories
from .config import BASELINE, Config, FIGURES, REPORTS, SENSITIVITY_SETS
from .geo import KN_PER_MS, haversine
from .rules import gaps, loitering, motion

RULE_MODULES = {"A": gaps, "B": loitering, "C": motion}


def build_tracks(cfg: Config = BASELINE, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Clean and reconstruct once, so sweeps do not repeat the expensive part."""
    if df is None:
        df = ingest.load(cfg)
    clean_df, _ = clean_mod.clean(df, cfg)
    return trajectories.build(clean_df, cfg)


def _detect_all(tracks: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    frames = [
        gaps.detect(tracks, cfg),
        loitering.detect(tracks, cfg),
        motion.detect(tracks, cfg),
    ]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return schema.empty()
    out = schema.assemble(pd.concat(frames, ignore_index=True).to_dict("records"))
    return priority.assign(out, cfg)


# --------------------------------------------------------------------------
# 1. Threshold sensitivity
# --------------------------------------------------------------------------

def threshold_sets(tracks: pd.DataFrame, cfg: Config = BASELINE) -> pd.DataFrame:
    """Run the full rule set at strict / baseline / permissive settings.

    Reported as counts per rule. The point is not to choose between them -- it
    is to show how much the headline numbers depend on the choice.
    """
    rows = []
    for name, variant in SENSITIVITY_SETS.items():
        det = _detect_all(tracks, variant)
        counts = det["rule"].value_counts().to_dict() if not det.empty else {}
        rows.append({
            "threshold_set": name,
            "config_hash": variant.config_hash,
            "gap_min_s": variant.gap_min_s,
            "loiter_min_minutes": variant.loiter_min_minutes,
            "anchorage_buffer_m": variant.anchorage_buffer_m,
            "speed_ceiling_kn": variant.speed_ceiling_kn,
            **{f"rule_{r}": counts.get(r, 0) for r in ["A", "B", "C1", "C2", "C3"]},
            "total": int(len(det)),
        })
    return pd.DataFrame(rows)


# Which threshold drives which rule, and the defensible range to sweep it over.
SWEEPS = {
    "A": ("gap_min_s", [900, 1800, 2700, 3600, 5400, 7200], "gap threshold (s)"),
    "B": ("loiter_min_minutes", [30, 45, 60, 90, 120, 180], "minimum duration (min)"),
    "B_buffer": ("anchorage_buffer_m", [0, 250, 500, 1000, 2000], "anchorage buffer (m)"),
    "C1": ("speed_ceiling_kn", [30, 35, 40, 45, 50, 60], "speed ceiling (kn)"),
    "C2": ("speed_mismatch_kn", [5, 10, 15, 20, 30, 40], "speed mismatch (kn)"),
}


def sweep(tracks: pd.DataFrame, cfg: Config = BASELINE,
          which: list[str] | None = None) -> pd.DataFrame:
    """Vary one threshold at a time and count what each rule produces.

    Only the affected rule is re-run at each point: sweeping the gap threshold
    cannot change the loitering count, and re-running everything would multiply
    the runtime for no information.
    """
    # Rule B's stationary runs and berth mask do not depend on any threshold
    # swept here, so they are computed once and reused across all its points.
    prepared_b = loitering.prepare(tracks, cfg)

    out = []
    for key in (which or SWEEPS):
        param, values, label = SWEEPS[key]
        rule = key.split("_")[0]
        module = RULE_MODULES[rule[0]]

        for value in values:
            variant = replace(cfg, **{param: float(value)})
            if rule == "B":
                det = loitering.detect(tracks, variant, prepared=prepared_b)
            else:
                det = module.detect(tracks, variant)
            if not det.empty and rule.startswith("C"):
                det = det[det["rule"] == rule]
            n = int(len(det))
            out.append({
                "sweep": key, "parameter": param, "label": label,
                "value": value, "candidates": n,
                "is_baseline": getattr(cfg, param) == value,
            })
            print(f"  {key:<10} {param}={value:<8} -> {n:,} candidates")
    return pd.DataFrame(out)


def plot_sweep(sweeps: pd.DataFrame, path=None):
    """Candidate count against threshold, one panel per swept parameter.

    The shape of these lines *is* the finding. A rule whose count is flat
    across the plausible range is robust; one that swings by an order of
    magnitude is fragile, and saying so is worth more than hiding it.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = path or (FIGURES / "sensitivity.png")
    path.parent.mkdir(parents=True, exist_ok=True)

    keys = list(sweeps["sweep"].unique())
    colours = {"A": "#2E7DA8", "B": "#C41E7F", "B_buffer": "#7B1FA2",
               "C1": "#C77A0A", "C2": "#8A5A00"}

    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.8))
    if len(keys) == 1:
        axes = [axes]

    for ax, key in zip(axes, keys):
        sub = sweeps[sweeps["sweep"] == key].sort_values("value")
        ax.plot(sub["value"], sub["candidates"], "o-",
                color=colours.get(key, "#333"), lw=1.8, ms=5)

        base = sub[sub["is_baseline"]]
        if not base.empty:
            ax.axvline(base["value"].iloc[0], color="#5B7583", ls="--", lw=1,
                       zorder=0)
            ax.annotate("baseline", (base["value"].iloc[0], ax.get_ylim()[1]),
                        fontsize=8, color="#5B7583", ha="center", va="top")

        lo, hi = sub["candidates"].min(), sub["candidates"].max()
        spread = f"{hi / max(lo, 1):.1f}x" if lo else "n/a"
        ax.set_title(f"Rule {key}\n{spread} across the swept range", fontsize=10)
        ax.set_xlabel(sub["label"].iloc[0], fontsize=9)
        ax.set_ylabel("candidate events", fontsize=9)
        ax.grid(alpha=0.25)

    fig.suptitle(
        "Threshold sensitivity: how much each rule's count depends on its threshold",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    return path


# --------------------------------------------------------------------------
# 2. Synthetic injection
# --------------------------------------------------------------------------

def _eligible_vessels(tracks: pd.DataFrame, detections: pd.DataFrame,
                      min_pings: int = 400) -> list[str]:
    """Vessels with a decent history and no detections of their own.

    Injecting into an already-flagged vessel would make recovery ambiguous:
    a detection at that time might be the injection or might be the original.
    """
    flagged = set(detections["mmsi"]) if not detections.empty else set()
    counts = tracks.groupby("MMSI", sort=False).size()
    return [m for m, n in counts.items() if n >= min_pings and m not in flagged]


def inject_gaps(tracks: pd.DataFrame, vessels: list[str], n: int,
                rng: np.random.Generator, cfg: Config) -> tuple[pd.DataFrame, list[dict]]:
    """Delete spans of pings from under-way vessels to fabricate transmission gaps."""
    out = tracks
    drop_idx: list = []
    truth = []

    for mmsi in rng.permutation(vessels)[: n * 4]:
        if len(truth) >= n:
            break
        v = out[out["MMSI"] == mmsi]
        # Need a stretch where the vessel is genuinely under way, well inside
        # the study area, so the injected gap satisfies the rule's own
        # preconditions rather than testing them.
        moving = v[(v["SOG"] > cfg.gap_min_sog_kn + 1.0)]
        if len(moving) < 120:
            continue

        start_pos = int(rng.integers(30, len(moving) - 90))
        anchor = moving.iloc[start_pos]

        gap_minutes = float(rng.uniform(40, 240))
        t0 = anchor["BaseDateTime"]
        t1 = t0 + pd.Timedelta(minutes=gap_minutes)

        span = v[(v["BaseDateTime"] > t0) & (v["BaseDateTime"] < t1)]
        if len(span) < 5:
            continue
        after = v[v["BaseDateTime"] >= t1]
        if after.empty:
            continue

        drop_idx.extend(span.index.tolist())
        truth.append({
            "rule": "A", "mmsi": mmsi,
            "t_start": t0, "t_end": after.iloc[0]["BaseDateTime"],
            "injected_gap_s": (after.iloc[0]["BaseDateTime"] - t0).total_seconds(),
            "pings_removed": len(span),
        })

    return out.drop(index=drop_idx), truth


def inject_loitering(tracks: pd.DataFrame, vessels: list[str], n: int,
                     rng: np.random.Generator, cfg: Config) -> tuple[pd.DataFrame, list[dict]]:
    """Freeze a moving vessel in place to fabricate a sustained stationary period."""
    out = tracks.copy()
    truth = []

    from .geo import anchorage_union, points_within
    anchorages = anchorage_union(cfg.anchorage_buffer_m, cfg)
    berth = loitering.berth_mask(tracks, cfg)
    masked = set(zip(berth["cell_lat"], berth["cell_lon"])) if not berth.empty else set()

    for mmsi in rng.permutation(vessels)[: n * 5]:
        if len(truth) >= n:
            break
        v = out[out["MMSI"] == mmsi]
        moving = v[v["SOG"] > 3.0]
        if len(moving) < 120:
            continue

        anchor = moving.iloc[int(rng.integers(20, len(moving) - 100))]
        lat, lon = float(anchor["LAT"]), float(anchor["LON"])

        # The injected location must be somewhere the rule could legitimately
        # fire: outside anchorages and outside the berth mask. Otherwise a miss
        # would mean "correctly excluded", not "failed to detect".
        if points_within(anchorages, [lon], [lat])[0]:
            continue
        cl, cn = loitering._cell_index([lat], [lon], cfg)
        if (cl[0], cn[0]) in masked:
            continue

        hold_minutes = float(rng.uniform(75, 300))
        t0 = anchor["BaseDateTime"]
        t1 = t0 + pd.Timedelta(minutes=hold_minutes)
        span = v[(v["BaseDateTime"] >= t0) & (v["BaseDateTime"] <= t1)]
        if len(span) < 40:
            continue

        out.loc[span.index, "LAT"] = lat
        out.loc[span.index, "LON"] = lon
        out.loc[span.index, "SOG"] = 0.0
        out.loc[span.index, "Status"] = 0.0  # not "moored"

        truth.append({
            "rule": "B", "mmsi": mmsi, "t_start": t0, "t_end": t1,
            "injected_duration_s": (t1 - t0).total_seconds(),
            "pings_frozen": len(span),
        })

    return out, truth


def inject_motion(tracks: pd.DataFrame, vessels: list[str], n: int,
                  rng: np.random.Generator, cfg: Config) -> tuple[pd.DataFrame, list[dict]]:
    """Displace single positions to fabricate physically implausible motion."""
    out = tracks.copy()
    truth = []

    for mmsi in rng.permutation(vessels)[: n * 4]:
        if len(truth) >= n:
            break
        v = out[out["MMSI"] == mmsi]
        usable = v[(v["dt_s"] >= cfg.motion_min_dt_s) & (v["dt_s"] <= 120)]
        if len(usable) < 50:
            continue

        target = usable.iloc[int(rng.integers(10, len(usable) - 10))]
        dt = float(target["dt_s"])

        # Displace far enough that the implied speed clears the ceiling with
        # margin, in a random direction.
        want_kn = float(rng.uniform(60, 150))
        dist_m = want_kn / KN_PER_MS * dt
        bearing = float(rng.uniform(0, 2 * np.pi))
        dlat = (dist_m * np.cos(bearing)) / 111_320.0
        dlon = (dist_m * np.sin(bearing)) / (111_320.0 * np.cos(np.radians(float(target["LAT"]))))

        new_lat = float(target["LAT"]) + dlat
        new_lon = float(target["LON"]) + dlon
        if not (cfg.lat_min < new_lat < cfg.lat_max and cfg.lon_min < new_lon < cfg.lon_max):
            continue

        out.loc[target.name, "LAT"] = new_lat
        out.loc[target.name, "LON"] = new_lon

        truth.append({
            "rule": "C1", "mmsi": mmsi,
            "t_start": target["BaseDateTime"] - pd.Timedelta(seconds=dt),
            "t_end": target["BaseDateTime"],
            "injected_implied_kn": want_kn,
            "displacement_m": dist_m,
        })

    return out, truth


def _recovered(truth_row: dict, det: pd.DataFrame, tolerance_s: float = 600.0) -> bool:
    """Was an injected event detected?

    Matched on vessel, rule, and time overlap. Position is not required to
    match: for a gap the detection anchors at the last ping before it, which is
    the injection's start by construction.
    """
    if det.empty:
        return False
    rule = truth_row["rule"]
    family = ["C1", "C2"] if rule == "C1" else [rule]
    cand = det[(det["mmsi"] == truth_row["mmsi"]) & (det["rule"].isin(family))]
    if cand.empty:
        return False

    t0 = pd.Timestamp(truth_row["t_start"]) - pd.Timedelta(seconds=tolerance_s)
    t1 = pd.Timestamp(truth_row["t_end"]) + pd.Timedelta(seconds=tolerance_s)
    overlap = (cand["t_start"] <= t1) & (cand["t_end"] >= t0)
    return bool(overlap.any())


def inject_and_recover(tracks: pd.DataFrame, detections: pd.DataFrame,
                       cfg: Config = BASELINE, n_per_rule: int = 50) -> dict:
    """Inject known events, re-detect, and measure the recovery rate per rule.

    Each rule is injected into a **separate copy** of the data. Injecting all
    three at once would let one injection interfere with another -- a frozen
    vessel changes the berth mask, a deleted span changes the trajectory around
    it -- and the recovery rate would no longer be attributable to one rule.
    """
    rng = np.random.default_rng(cfg.random_seed)
    vessels = _eligible_vessels(tracks, detections)
    print(f"{len(vessels):,} vessels eligible for injection "
          f"(sufficient history, no detections of their own)")

    results = {}
    for rule, injector, module in [
        ("A", inject_gaps, gaps),
        ("B", inject_loitering, loitering),
        ("C1", inject_motion, motion),
    ]:
        print(f"\ninjecting {n_per_rule} rule-{rule} events...")
        modified, truth = injector(tracks, vessels, n_per_rule, rng, cfg)
        if not truth:
            print(f"  could not construct any rule-{rule} injections")
            continue

        # Trajectories must be rebuilt: deleting or moving pings changes every
        # derived column around the edit.
        rebuilt = trajectories.build(modified, cfg)
        det = module.detect(rebuilt, cfg)

        for row in truth:
            row["recovered"] = _recovered(row, det)

        frame = pd.DataFrame(truth)
        if rule == "B":
            frame = _diagnose_loiter_misses(frame, tracks, rebuilt, cfg)

        n_rec = int(frame["recovered"].sum())
        print(f"  injected {len(frame)}, recovered {n_rec} "
              f"({100.0 * n_rec / len(frame):.0f}%)")
        results[rule] = frame

    return results


def _diagnose_loiter_misses(frame: pd.DataFrame, original: pd.DataFrame,
                            rebuilt: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Explain each rule-B injection outcome instead of just scoring it.

    Two mechanisms account for the misses, and they are different in kind:

    *Run merging.* The containment radius is measured over the whole contiguous
    low-speed run, not over a sliding window. If the frozen span abuts pings
    where the vessel was already below the speed cutoff at other positions, the
    run's bounding box balloons past the radius and the event is excluded. This
    is a genuine property of the rule -- a real pause inside a longer slow drift
    is invisible to it -- not merely an artefact of how the injection was built.

    *Mask self-exclusion.* Freezing a vessel adds a stationary MMSI to its grid
    cell. A cell already holding four distinct stationary vessels crosses the
    berth threshold because of the injection itself. This quantifies the
    false-exclusion cost of the 94% that the berth mask removes.
    """
    runs = trajectories.stationary_runs(rebuilt, cfg)
    summary = trajectories.summarise_runs(runs) if not runs.empty else pd.DataFrame()

    cells_before = _mask_cells(original, cfg)
    cells_after = _mask_cells(rebuilt, cfg)

    extents, merged, self_masked = [], [], []
    for _, r in frame.iterrows():
        cand = summary[
            (summary["mmsi"] == r["mmsi"])
            & (summary["t_end"] >= r["t_start"])
            & (summary["t_start"] <= r["t_end"])
        ] if not summary.empty else pd.DataFrame()

        extent = float(cand["extent_m"].max()) if not cand.empty else float("nan")
        extents.append(extent)
        merged.append(bool(extent > cfg.loiter_radius_m) if extent == extent else False)

        span = rebuilt[
            (rebuilt["MMSI"] == r["mmsi"])
            & (rebuilt["BaseDateTime"] >= r["t_start"])
            & (rebuilt["BaseDateTime"] <= r["t_end"])
        ]
        if span.empty:
            self_masked.append(False)
            continue
        cell = _cell_index_for(span, cfg)
        self_masked.append(cell in cells_after and cell not in cells_before)

    frame = frame.copy()
    frame["run_extent_m"] = extents
    frame["miss_run_merged"] = merged
    frame["miss_mask_self_exclusion"] = self_masked
    return frame


def _mask_cells(tracks: pd.DataFrame, cfg: Config) -> set:
    mask = loitering.berth_mask(tracks, cfg)
    return set(zip(mask["cell_lat"], mask["cell_lon"])) if not mask.empty else set()


def _cell_index_for(span: pd.DataFrame, cfg: Config) -> tuple[int, int]:
    cl, cn = loitering._cell_index(
        [float(span["LAT"].iloc[0])], [float(span["LON"].iloc[0])], cfg
    )
    return int(cl[0]), int(cn[0])


def characterise_misses(results: dict, cfg: Config = BASELINE) -> pd.DataFrame:
    """Why the missed injections were missed -- characterised, not just counted."""
    rows = []
    for rule, frame in results.items():
        missed = frame[~frame["recovered"]]
        row = {
            "rule": rule,
            "injected": len(frame),
            "recovered": int(frame["recovered"].sum()),
            "missed": len(missed),
            "recovery_rate": round(100.0 * frame["recovered"].mean(), 1),
        }
        if rule == "A" and len(missed):
            row["miss_note"] = (
                f"missed gaps span {missed['injected_gap_s'].min() / 60:.0f}-"
                f"{missed['injected_gap_s'].max() / 60:.0f} min"
            )
        elif rule == "B" and len(missed):
            merged = int(missed.get("miss_run_merged", pd.Series(dtype=bool)).sum())
            selfmask = int(missed.get("miss_mask_self_exclusion", pd.Series(dtype=bool)).sum())
            row["miss_note"] = (
                f"{merged}/{len(missed)} absorbed into a longer low-speed run "
                f"(extent > {cfg.loiter_radius_m:.0f} m); "
                f"{selfmask}/{len(missed)} self-excluded by the berth mask"
            )
        elif rule == "C1" and len(missed):
            row["miss_note"] = (
                f"missed displacements imply "
                f"{missed['injected_implied_kn'].min():.0f}-"
                f"{missed['injected_implied_kn'].max():.0f} kn"
            )
        else:
            row["miss_note"] = "none missed"
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 3. Review sampling
# --------------------------------------------------------------------------

def review_sample(detections: pd.DataFrame, cfg: Config = BASELINE,
                  n: int = 20) -> pd.DataFrame:
    """A reproducible stratified sample for manual inspection.

    Stratified across rules so no rule escapes review, and seeded so the sample
    can be regenerated. The ``verdict`` and ``reason`` columns are left blank:
    they are the author's judgment, and generating them here would defeat the
    entire purpose of a manual review.
    """
    if detections.empty:
        return pd.DataFrame()

    rules = detections["rule"].unique()
    per_rule = max(1, n // len(rules))

    parts = []
    for rule in rules:
        sub = detections[detections["rule"] == rule]
        parts.append(sub.sample(min(per_rule, len(sub)),
                                random_state=cfg.random_seed))
    sample = pd.concat(parts).head(n)

    out = sample[[
        "anomaly_id", "rule", "mmsi", "vessel_name", "vessel_type_lbl",
        "t_start", "t_end", "lat", "lon", "priority", "violation_margin",
        "explanation",
    ]].copy()
    out["benign_flags"] = sample["benign_flags"].apply(
        lambda f: "|".join(f) if isinstance(f, list) else f
    )
    out["evidence"] = sample["evidence"].apply(
        lambda e: " ".join(f"{k}={v}" for k, v in e.items())
        if isinstance(e, dict) else ""
    )
    # To be filled in by hand, on the map, one line each.
    out["verdict"] = ""       # plausible | probably_benign | unclear
    out["reason"] = ""
    return out.reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    from . import pipeline

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--skip-injection", action="store_true")
    p.add_argument("--n-inject", type=int, default=50)
    args = p.parse_args(argv)

    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=== building tracks ===")
    result = pipeline.run(cfg=BASELINE, verbose=True)
    tracks, det = result.tracks, result.detections

    print("\n=== threshold sets ===")
    sets = threshold_sets(tracks, BASELINE)
    sets.to_csv(REPORTS / "sensitivity_sets.csv", index=False)
    print(sets.to_string(index=False))

    print("\n=== per-threshold sweeps ===")
    sweeps = sweep(tracks, BASELINE)
    sweeps.to_csv(REPORTS / "sensitivity_sweep.csv", index=False)
    plot_sweep(sweeps)

    if not args.skip_injection:
        print("\n=== synthetic injection ===")
        results = inject_and_recover(tracks, det, BASELINE, args.n_inject)
        summary = characterise_misses(results)
        summary.to_csv(REPORTS / "injection_recovery.csv", index=False)
        print("\n" + summary.to_string(index=False))

    print("\n=== review sample ===")
    sample = review_sample(det, BASELINE, 20)
    out = REPORTS / "manual_review.csv"
    if out.exists():
        print(f"{out} already exists -- not overwriting your verdicts")
    else:
        sample.to_csv(out, index=False)
        print(f"wrote {out} ({len(sample)} rows, verdict column blank)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
