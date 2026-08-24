"""End-to-end pipeline: Parquet in, detections table out.

One function runs every stage in order, so the notebook, the sensitivity sweep,
and the synthetic-injection validation all exercise exactly the same code path.
Nothing is done by hand in between.

Every number the README quotes comes from the :class:`Result` this returns.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field

import pandas as pd

from . import clean as clean_mod
from . import ingest, priority, schema, trajectories
from .config import BASELINE, Config, DETECTIONS_CSV
from .rules import gaps, loitering, motion


@dataclass
class Result:
    """Everything one pipeline run produced, including its accounting."""

    detections: pd.DataFrame
    drop_report: clean_mod.DropReport
    track_profile: dict
    # The reconstructed trajectory frame. Kept on the result so diagnostics
    # (the berth-mask plot, the map's track layer) do not have to rebuild it.
    tracks: pd.DataFrame = field(default_factory=pd.DataFrame)
    gap_report: dict = field(default_factory=dict)
    loiter_report: dict = field(default_factory=dict)
    outage_clusters: pd.DataFrame = field(default_factory=pd.DataFrame)
    sentinels: pd.DataFrame = field(default_factory=pd.DataFrame)
    config_hash: str = ""
    elapsed_s: float = 0.0

    def counts(self) -> pd.DataFrame:
        return priority.summary(self.detections)


def run(df: pd.DataFrame | None = None, cfg: Config = BASELINE,
        verbose: bool = True) -> Result:
    """Clean, reconstruct trajectories, run all three rules, assign priorities."""
    t0 = time.time()

    def say(msg: str) -> None:
        if verbose:
            print(msg)

    if df is None:
        say("loading interim Parquet...")
        df = ingest.load(cfg)

    sentinels = clean_mod.sentinel_report(df, cfg)

    say(f"cleaning {len(df):,} rows...")
    clean_df, rep = clean_mod.clean(df, cfg)
    if verbose:
        print(rep.summary())

    say("reconstructing trajectories...")
    tracks = trajectories.build(clean_df, cfg)
    prof = trajectories.profile(tracks)
    say(f"  {prof['distinct_mmsi']:,} vessels, {prof['segments']:,} segments, "
        f"median ping interval {prof['dt_median_s']:.0f} s")

    say("rule A (transmission gaps)...")
    gap_report: dict = {}
    det_a = gaps.detect(tracks, cfg, report=gap_report)
    outages = gaps.receiver_outage_clusters(gaps._gap_frame(tracks, cfg), cfg)
    say(f"  {len(det_a):,} candidates  (funnel: {gap_report})")

    say("rule B (loitering outside anchorages)...")
    loiter_report: dict = {}
    det_b = loitering.detect(tracks, cfg, report=loiter_report)
    say(f"  {len(det_b):,} candidates  (funnel: {loiter_report})")

    say("rule C (implausible motion)...")
    det_c = motion.detect(tracks, cfg)
    say(f"  {len(det_c):,} candidates")

    frames = [d for d in (det_a, det_b, det_c) if not d.empty]
    detections = (
        pd.concat(frames, ignore_index=True) if frames else schema.empty()
    )
    if not detections.empty:
        detections = schema.assemble(detections.to_dict("records"))
        detections = priority.assign(detections, cfg)

    elapsed = time.time() - t0
    say(f"\n{len(detections):,} candidate events in {elapsed:.0f}s "
        f"(config {cfg.config_hash})")

    return Result(
        detections=detections,
        drop_report=rep,
        track_profile=prof,
        tracks=tracks,
        gap_report=gap_report,
        loiter_report=loiter_report,
        outage_clusters=outages,
        sentinels=sentinels,
        config_hash=cfg.config_hash,
        elapsed_s=elapsed,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=str(DETECTIONS_CSV),
                   help="where to write the detections CSV")
    args = p.parse_args(argv)

    from pathlib import Path

    result = run(cfg=BASELINE)

    if result.detections.empty:
        print("\nno candidate events -- nothing written")
        return 1

    schema.to_csv(result.detections, Path(args.out))
    print(f"\nwrote {args.out}")
    print("\n--- counts per rule ---")
    print(result.counts().to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
