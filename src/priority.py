"""Review priority -- three ordered categories, deliberately not a score.

**This is not a risk score, and the distinction matters.** Risk requires knowing
consequences, and nothing in AIS speaks to consequences. What can be ranked is
how strongly an event violates the stated rule and how worth a look it is.
Those are different claims and the project keeps them apart.

**Why categories and not a number.** A score of 0.87 implies a calibration that
does not exist here. There is no labelled data against which 0.87 could ever
have been fitted, so the number would be false precision dressed as rigour.
Three ordered categories say exactly as much as the evidence supports.

The assignment rules are printed by :func:`rules_table` and reproduced in the
README, so a reader can disagree with a specific call and see exactly what
produced it.

The inputs are:

* **violation margin** -- how far past its threshold the event is, expressed as
  a ratio so it is comparable across rules with different units
* **benign flags** -- each one demotes, because each is a known ordinary
  explanation the data cannot rule out
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BASELINE, Config

REVIEW_FIRST = "review_first"
REVIEW = "review"
LOW = "low"

PRIORITY_ORDER = [REVIEW_FIRST, REVIEW, LOW]

# A violation this many times its threshold counts as large rather than
# marginal. Heuristic, like every other cut point here, and swept alongside the
# detection thresholds in the sensitivity analysis.
STRONG_MARGIN = 3.0
MARGINAL_MARGIN = 1.5


def violation_margin(row: pd.Series, cfg: Config = BASELINE) -> float:
    """How far past its threshold this event is, as a ratio (1.0 = exactly at it).

    Expressed as a ratio so a 6-hour gap and a 75-knot implied speed can be
    compared on one scale without pretending they measure the same thing.
    """
    ev = row["evidence"] if isinstance(row["evidence"], dict) else {}
    rule = row["rule"]

    try:
        if rule == "A":
            return float(ev["gap_s"]) / cfg.gap_min_s
        if rule == "B":
            return float(ev["duration_s"]) / (cfg.loiter_min_minutes * 60.0)
        if rule == "C1":
            return float(ev["implied_speed_kn"]) / float(ev["ceiling_kn"])
        if rule == "C2":
            return float(ev["difference_kn"]) / cfg.speed_mismatch_kn
        if rule == "C3":
            return float(ev["turn_rate_deg_s"]) / cfg.turn_rate_deg_s
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return np.nan
    return np.nan


def _n_flags(flags) -> int:
    if not isinstance(flags, list):
        return 0
    return len([f for f in flags if f and f != "none"])


def assign_one(row: pd.Series, cfg: Config = BASELINE) -> str:
    margin = violation_margin(row, cfg)
    n = _n_flags(row.get("benign_flags"))

    # Two or more ordinary explanations the data cannot exclude: demote
    # regardless of how large the violation looks.
    if n >= 2:
        return LOW
    if np.isnan(margin):
        return LOW
    if margin >= STRONG_MARGIN and n == 0:
        return REVIEW_FIRST
    if margin < MARGINAL_MARGIN:
        return LOW
    return REVIEW


def assign(detections: pd.DataFrame, cfg: Config = BASELINE) -> pd.DataFrame:
    """Add ``priority`` and ``violation_margin`` columns to a detections table."""
    if detections.empty:
        return detections

    out = detections.copy()
    out["violation_margin"] = out.apply(lambda r: violation_margin(r, cfg), axis=1)
    out["priority"] = out.apply(lambda r: assign_one(r, cfg), axis=1)
    return out


def rules_table() -> pd.DataFrame:
    """The assignment rules, for the README."""
    return pd.DataFrame([
        {
            "priority": REVIEW_FIRST,
            "assigned when": (
                f"violation is at least {STRONG_MARGIN:g}x its threshold, "
                f"and carries no benign flags"
            ),
        },
        {
            "priority": REVIEW,
            "assigned when": (
                f"clear violation between {MARGINAL_MARGIN:g}x and "
                f"{STRONG_MARGIN:g}x its threshold, or a large violation with "
                f"one benign flag"
            ),
        },
        {
            "priority": LOW,
            "assigned when": (
                f"marginal violation (under {MARGINAL_MARGIN:g}x threshold), "
                f"or two or more benign flags"
            ),
        },
    ])


def summary(detections: pd.DataFrame) -> pd.DataFrame:
    """Counts per rule and priority -- the headline results table."""
    if detections.empty:
        return pd.DataFrame()

    table = (
        detections.pivot_table(
            index="rule", columns="priority", values="anomaly_id",
            aggfunc="count", fill_value=0,
        )
        .reindex(columns=PRIORITY_ORDER, fill_value=0)
    )
    table["candidates"] = table.sum(axis=1)
    table["distinct_mmsi"] = detections.groupby("rule")["mmsi"].nunique()
    return table.reset_index()
