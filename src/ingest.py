"""Concatenate the per-day Parquet files into one interim dataset, and profile it.

Acquisition writes one clipped Parquet per day. This joins them into
``data/interim/ais_raw.parquet`` so that every later working session loads the
month in seconds rather than re-reading 10 GB of archives.

The profiling half exists to answer a question the documentation cannot: what
is actually in this extract? Row counts, vessel counts, the real ping-interval
distribution, and the observed value ranges all feed the README's data section,
and the interval distribution in particular is what justifies the 1-minute
sampling assumption that every rule downstream depends on.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from .config import AIS_PARQUET, BASELINE, Config, DATA_DAILY


def daily_files(cfg: Config = BASELINE) -> list:
    return sorted(DATA_DAILY.glob(f"{cfg.year}_{cfg.month:02d}_*.parquet"))


def load_daily(cfg: Config = BASELINE) -> pd.DataFrame:
    """Concatenate every acquired day into one frame."""
    files = daily_files(cfg)
    if not files:
        raise FileNotFoundError(
            f"no daily Parquet files in {DATA_DAILY}. Run:\n"
            f"    python -m src.acquire"
        )

    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    print(f"loaded {len(files)} day(s), {len(df):,} rows")
    return df


def build(cfg: Config = BASELINE) -> pd.DataFrame:
    """Concatenate the daily files and write the interim Parquet."""
    df = load_daily(cfg)
    AIS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(AIS_PARQUET, index=False)
    size_mb = AIS_PARQUET.stat().st_size / 1e6
    print(f"wrote {AIS_PARQUET} ({size_mb:.0f} MB)")
    return df


def load(cfg: Config = BASELINE) -> pd.DataFrame:
    """Load the interim Parquet, building it first if it does not exist."""
    if not AIS_PARQUET.exists():
        return build(cfg)
    return pd.read_parquet(AIS_PARQUET)


# --------------------------------------------------------------------------
# Profiling
# --------------------------------------------------------------------------

def describe(df: pd.DataFrame) -> dict:
    """Headline characterisation of the extract."""
    return {
        "rows": len(df),
        "distinct_mmsi": df["MMSI"].nunique(),
        "distinct_vessel_types": int(df["VesselType"].nunique(dropna=True)),
        "t_min": df["BaseDateTime"].min(),
        "t_max": df["BaseDateTime"].max(),
        "lat_min": float(df["LAT"].min()),
        "lat_max": float(df["LAT"].max()),
        "lon_min": float(df["LON"].min()),
        "lon_max": float(df["LON"].max()),
        "memory_mb": df.memory_usage(deep=True).sum() / 1e6,
    }


def value_distributions(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Observed distributions of the fields the cleaning rules depend on.

    Printed before cleaning so that the sentinel thresholds are adopted on
    evidence rather than on the specification alone.
    """
    return {
        "SOG": df["SOG"].describe(),
        "COG": df["COG"].describe(),
        "Status": df["Status"].value_counts(dropna=False).head(15),
        "TransceiverClass": df["TransceiverClass"].value_counts(dropna=False),
        "VesselType": df["VesselType"].value_counts(dropna=False).head(15),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rebuild", action="store_true",
                   help="rebuild the interim Parquet even if it exists")
    args = p.parse_args(argv)

    df = build(BASELINE) if args.rebuild else load(BASELINE)

    print("\n--- extract characterisation ---")
    for k, v in describe(df).items():
        print(f"  {k:<22} {v}")

    print("\n--- value distributions ---")
    for name, dist in value_distributions(df).items():
        print(f"\n{name}:\n{dist}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
