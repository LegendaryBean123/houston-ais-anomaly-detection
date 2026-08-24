"""Cleaning filters, applied in a fixed order with a named counter at each step.

Nothing is dropped silently. Every filter increments a counter, and
:func:`clean` asserts that retained rows plus all drops equal the input row
count exactly -- an off-by-anything in the funnel fails loudly here rather than
quietly changing a headline number later.

The resulting drop-reason table goes straight into the README. It is one of the
most convincing artefacts in the repository, because it shows the data was
looked at rather than trusted.

Two of the eight steps are **coercions, not drops**: the AIS "not available"
sentinels for SOG and COG set a value to NaN while keeping the row. They are
counted separately so the sum identity still holds.

Note on order: acquisition (``acquire.py``) already clipped to the study
rectangle and to Class A on the way in, because carrying a nationwide day
through this module would be pointless. Steps 3 and 4 are still applied and
still counted -- they should drop approximately zero, and that they do is a
check that the acquisition clip worked.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import BASELINE, Config


@dataclass
class DropReport:
    """Row accounting for one cleaning run."""

    rows_in: int = 0
    rows_out: int = 0
    drops: dict[str, int] = field(default_factory=dict)
    coercions: dict[str, int] = field(default_factory=dict)

    def record(self, reason: str, n: int) -> None:
        self.drops[reason] = self.drops.get(reason, 0) + int(n)

    def coerce(self, reason: str, n: int) -> None:
        self.coercions[reason] = self.coercions.get(reason, 0) + int(n)

    @property
    def total_dropped(self) -> int:
        return sum(self.drops.values())

    def check(self) -> None:
        """Assert the funnel balances. A mismatch means a filter double-counted."""
        expected = self.rows_in - self.total_dropped
        if expected != self.rows_out:
            raise AssertionError(
                f"drop accounting does not balance: {self.rows_in:,} in "
                f"- {self.total_dropped:,} dropped = {expected:,}, "
                f"but {self.rows_out:,} retained"
            )

    def to_frame(self) -> pd.DataFrame:
        """The drop-reason table, in application order, with percentages."""
        rows = [
            {"step": i, "reason": reason, "rows_dropped": n,
             "pct_of_input": 100.0 * n / self.rows_in if self.rows_in else 0.0}
            for i, (reason, n) in enumerate(self.drops.items(), start=1)
        ]
        rows.append({
            "step": len(rows) + 1,
            "reason": "RETAINED",
            "rows_dropped": self.rows_out,
            "pct_of_input": 100.0 * self.rows_out / self.rows_in if self.rows_in else 0.0,
        })
        return pd.DataFrame(rows)

    def coercion_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"field": k, "values_set_to_nan": v} for k, v in self.coercions.items()]
        )

    def summary(self) -> str:
        lines = [f"Cleaning: {self.rows_in:,} rows in"]
        for i, (reason, n) in enumerate(self.drops.items(), start=1):
            pct = 100.0 * n / self.rows_in if self.rows_in else 0.0
            lines.append(f"  {i}. -{n:>10,}  ({pct:5.2f}%)  {reason}")
        lines.append(f"  = {self.rows_out:,} rows retained "
                     f"({100.0 * self.rows_out / max(self.rows_in, 1):.2f}%)")
        if self.coercions:
            lines.append("  coercions (value -> NaN, row kept):")
            for k, v in self.coercions.items():
                lines.append(f"      {k}: {v:,}")
        return "\n".join(lines)


def sentinel_report(df: pd.DataFrame, cfg: Config = BASELINE) -> pd.DataFrame:
    """Evidence for the sentinel thresholds, rather than an assumption about them.

    The plan takes SOG >= 102.3 and COG >= 360 from the ITU message spec. This
    reports what the archive actually contains near those values, so the
    cleaning step is justified by observation. If the sentinels are absent, the
    cleaning plan changes -- and that shows up here.
    """
    rows = []
    for col, sentinel in (("SOG", cfg.sog_sentinel), ("COG", cfg.cog_sentinel)):
        s = df[col].dropna()
        rows.append({
            "field": col,
            "sentinel": sentinel,
            "n_at_or_above_sentinel": int((s >= sentinel).sum()),
            "n_exactly_sentinel": int((s == sentinel).sum()),
            "max_below_sentinel": float(s[s < sentinel].max()) if (s < sentinel).any() else np.nan,
            "observed_max": float(s.max()) if len(s) else np.nan,
        })
    return pd.DataFrame(rows)


def clean(df: pd.DataFrame, cfg: Config = BASELINE) -> tuple[pd.DataFrame, DropReport]:
    """Apply the eight ordered filters, returning the clean frame and its accounting."""
    rep = DropReport(rows_in=len(df))
    out = df

    # 1. Unusable rows: any of the four essential fields missing.
    essential = ["MMSI", "BaseDateTime", "LAT", "LON"]
    bad = out[essential].isna().any(axis=1)
    rep.record("null MMSI / BaseDateTime / LAT / LON", bad.sum())
    out = out[~bad]

    # 2. Physically impossible coordinates -- corrupt records.
    bad = ~(out["LAT"].between(-90, 90) & out["LON"].between(-180, 180))
    rep.record("LAT outside +/-90 or LON outside +/-180", bad.sum())
    out = out[~bad]

    # 3. Outside the study rectangle. Should be ~0: acquisition already clipped.
    bad = ~(
        out["LAT"].between(cfg.lat_min, cfg.lat_max)
        & out["LON"].between(cfg.lon_min, cfg.lon_max)
    )
    rep.record("outside study rectangle", bad.sum())
    out = out[~bad]

    # 4. Class B is small-craft, transmits irregularly by design, and would
    #    dominate gap detections with behaviour that is not anomalous.
    bad = out["TransceiverClass"] != cfg.transceiver_class
    rep.record(f"TransceiverClass != {cfg.transceiver_class!r}", bad.sum())
    out = out[~bad]

    # 5. Misconfigured transponders: MMSI must be exactly 9 digits and its
    #    first three (the Maritime Identification Digits) must be a real
    #    country code.
    mmsi = out["MMSI"].astype("string").str.strip()
    well_formed = mmsi.str.fullmatch(r"\d{9}").fillna(False)
    mid = pd.to_numeric(mmsi.str[:3], errors="coerce")
    valid_mid = mid.between(cfg.mmsi_mid_min, cfg.mmsi_mid_max).fillna(False)
    bad = ~(well_formed & valid_mid)
    rep.record(
        f"MMSI not 9 digits or MID outside {cfg.mmsi_mid_min}-{cfg.mmsi_mid_max}",
        bad.sum(),
    )
    out = out[~bad].copy()
    out["MMSI"] = mmsi[~bad]

    # 6 & 7. Sentinel coercions. The row is kept; only the unavailable value is
    #        blanked, so a vessel with no speed report still contributes its
    #        position to the trajectory.
    n = int((out["SOG"] >= cfg.sog_sentinel).sum())
    out.loc[out["SOG"] >= cfg.sog_sentinel, "SOG"] = np.nan
    rep.coerce(f"SOG >= {cfg.sog_sentinel} (not available)", n)

    n = int((out["COG"] >= cfg.cog_sentinel).sum())
    out.loc[out["COG"] >= cfg.cog_sentinel, "COG"] = np.nan
    rep.coerce(f"COG >= {cfg.cog_sentinel} (not available)", n)

    # 8. Multi-receiver overlap: the same transmission picked up twice.
    bad = out.duplicated(subset=["MMSI", "BaseDateTime"], keep="first")
    rep.record("duplicate (MMSI, BaseDateTime)", bad.sum())
    out = out[~bad]

    out = out.reset_index(drop=True)
    rep.rows_out = len(out)
    rep.check()
    return out, rep
