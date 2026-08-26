"""The one row shape every rule emits.

Identical across all three rules, so the map, the counts, and the sensitivity
analysis need no per-rule special-casing.

Three fields carry most of the project's weight:

``evidence``
    Makes a detection **checkable**. Every number a rule used to decide is
    recorded, so a reader can recompute the decision by hand from the row
    alone. It is always numeric -- never a description of a number.

``explanation``
    Makes a detection **readable**. A plain-English sentence that renders
    straight into the map popup, so the map explains itself without a legend
    lookup.

``config_hash``
    Makes a detection **reproducible**. Ties the row to the exact threshold set
    that produced it, which is what makes the sensitivity analysis coherent
    rather than a pile of unlabelled reruns.

Language discipline is enforced here rather than left to the README:
:func:`check_language` fails on the vocabulary the project has committed to
avoiding, so an overclaiming explanation string cannot reach the output.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from .config import Config, vessel_type_label

DETECTION_COLUMNS = [
    "anomaly_id",
    "rule",
    "anomaly_type",
    "mmsi",
    "vessel_name",
    "vessel_type",
    "vessel_type_lbl",
    "t_start",
    "t_end",
    "duration_s",
    "lat",
    "lon",
    "lat_end",
    "lon_end",
    "evidence",
    "explanation",
    "benign_flags",
    "priority",
    "config_hash",
]

RULE_TYPES = {
    "A": "ais_gap",
    "B": "loitering_outside_anchorage",
    "C1": "implied_speed_over_ceiling",
    "C2": "implied_speed_contradicts_reported",
    "C3": "implausible_turn_rate",
}

BENIGN_FLAGS = [
    "near_bbox_edge",
    "near_berth",
    "adjacent_anchorage",
    "long_sampling_gap",
    "receiver_outage_cluster",
    "single_ping_segment",
]

# Vocabulary this project does not use about its own output. Every detection is
# a candidate event satisfying a stated rule -- nothing here can establish that
# a behaviour was actually anomalous, let alone intentional.
# Suffixes matter: a bare word-boundary match on "suspicious" silently lets
# "suspiciously" through, which is exactly the sentence someone would actually
# write. Every stem here is permissive on the tail for that reason.
FORBIDDEN_LANGUAGE = re.compile(
    r"\b(suspicious\w*|dark ship\w*|dark vessel\w*|smuggl\w*|sanction\w*|"
    r"evasion|evading|spoof\w*|illegal\w*|criminal\w*|anomalous \w+|"
    r"threat\w*|nefarious\w*|malicious\w*)\b",
    re.IGNORECASE,
)


def check_language(text: str) -> str:
    """Reject explanation strings that claim more than the evidence supports."""
    hit = FORBIDDEN_LANGUAGE.search(text or "")
    if hit:
        raise ValueError(
            f"explanation uses forbidden term {hit.group(0)!r}: {text!r}\n"
            "Detections are candidate events satisfying a stated rule. They are "
            "not evidence of intent or wrongdoing."
        )
    return text


def make_detection(
    *,
    rule: str,
    mmsi: str,
    t_start,
    t_end,
    lat: float,
    lon: float,
    evidence: dict,
    explanation: str,
    cfg: Config,
    vessel_name=None,
    vessel_type=None,
    lat_end=None,
    lon_end=None,
    benign_flags: list[str] | None = None,
    duration_s: float | None = None,
) -> dict:
    """Build one detection row. Rules call this rather than assembling dicts."""
    if rule not in RULE_TYPES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {list(RULE_TYPES)}")

    flags = list(benign_flags or [])
    unknown = set(flags) - set(BENIGN_FLAGS)
    if unknown:
        raise ValueError(f"unknown benign flags {unknown}; expected {BENIGN_FLAGS}")

    if duration_s is None and t_start is not None and t_end is not None:
        duration_s = float(pd.Timestamp(t_end).timestamp()
                           - pd.Timestamp(t_start).timestamp())

    return {
        "anomaly_id": None,  # assigned by assemble(), which sees the full set
        "rule": rule,
        "anomaly_type": RULE_TYPES[rule],
        "mmsi": str(mmsi),
        "vessel_name": None if pd.isna(vessel_name) else vessel_name,
        "vessel_type": vessel_type,
        "vessel_type_lbl": vessel_type_label(vessel_type),
        "t_start": t_start,
        "t_end": t_end,
        "duration_s": duration_s,
        "lat": float(lat),
        "lon": float(lon),
        "lat_end": None if lat_end is None else float(lat_end),
        "lon_end": None if lon_end is None else float(lon_end),
        "evidence": {k: _plain(v) for k, v in evidence.items()},
        "explanation": check_language(explanation),
        "benign_flags": flags or ["none"],
        "priority": None,  # assigned by priority.assign()
        "config_hash": cfg.config_hash,
    }


def _plain(value):
    """Coerce numpy scalars to plain Python so the evidence serialises cleanly."""
    if value is None:
        return None
    if isinstance(value, (bool, str)):
        return value
    try:
        f = float(value)
    except (TypeError, ValueError):
        return value
    if pd.isna(f):
        return None
    return round(f, 4) if f != int(f) else int(f)


def empty() -> pd.DataFrame:
    """An empty frame with the right columns, for rules that detect nothing."""
    return pd.DataFrame({c: pd.Series(dtype="object") for c in DETECTION_COLUMNS})


def assemble(rows: list[dict]) -> pd.DataFrame:
    """Turn detection dicts into the unified table, assigning stable ids.

    Ids are ``<rule letter>-<zero-padded sequence>`` and are assigned after
    sorting by rule then time, so the same input always produces the same ids.
    """
    if not rows:
        return empty()

    df = pd.DataFrame(rows)
    df = df.sort_values(["rule", "t_start", "mmsi"], kind="mergesort").reset_index(drop=True)
    df["anomaly_id"] = [
        f"{r}-{i:06d}"
        for r, i in zip(df["rule"], df.groupby("rule").cumcount() + 1)
    ]
    return df[DETECTION_COLUMNS]


def to_csv(df: pd.DataFrame, path) -> None:
    """Serialise detections, JSON-encoding the nested evidence and flag fields."""
    out = df.copy()
    out["evidence"] = out["evidence"].apply(
        lambda d: json.dumps(d, sort_keys=True) if isinstance(d, dict) else d
    )
    out["benign_flags"] = out["benign_flags"].apply(
        lambda v: "|".join(v) if isinstance(v, list) else v
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def read_csv(path) -> pd.DataFrame:
    """Inverse of :func:`to_csv`."""
    df = pd.read_csv(path, parse_dates=["t_start", "t_end"])
    df["evidence"] = df["evidence"].apply(
        lambda s: json.loads(s) if isinstance(s, str) else {}
    )
    df["benign_flags"] = df["benign_flags"].apply(
        lambda s: s.split("|") if isinstance(s, str) else ["none"]
    )
    return df
