"""Tests for the detection rules and the detection schema.

These use small hand-built trajectories where the right answer is known by
construction, so a rule that stops working fails here rather than silently
changing a headline number.

The bounds added after hand-verification get particular attention: each one was
added because a real detection in the January 2023 output was nonsense, and a
test is the only thing that stops that regressing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import schema, trajectories
from src.config import BASELINE
from src.rules import gaps, motion


def _track(mmsi="367000001", n=30, start="2023-01-05T00:00:00Z",
           interval_s=60, lat=29.50, lon=-94.95, sog=8.0, cog=90.0,
           status=0.0, vtype=70.0):
    """A regular, well-behaved trajectory in open water inside the study area."""
    t0 = pd.Timestamp(start)
    return pd.DataFrame({
        "MMSI": [mmsi] * n,
        "BaseDateTime": [t0 + pd.Timedelta(seconds=interval_s * i) for i in range(n)],
        "LAT": [lat + i * 0.0005 for i in range(n)],
        "LON": [lon] * n,
        "SOG": [sog] * n,
        "COG": [cog] * n,
        "VesselName": ["TEST"] * n,
        "VesselType": [vtype] * n,
        "Status": [status] * n,
        "TransceiverClass": ["A"] * n,
    })


# --------------------------------------------------------------------------
# Rule A -- gaps
# --------------------------------------------------------------------------

def _with_gap(gap_s, sog_before=8.0, lat=29.50, lon=-94.95):
    """A trajectory split by a gap of the given length."""
    a = _track(n=15, sog=sog_before, lat=lat, lon=lon)
    last = a["BaseDateTime"].iloc[-1]
    b = _track(n=15, start=(last + pd.Timedelta(seconds=gap_s)).isoformat(),
               sog=sog_before, lat=lat + 0.02, lon=lon)
    return trajectories.build(pd.concat([a, b], ignore_index=True), BASELINE)


def test_gap_detected_above_threshold():
    det = gaps.detect(_with_gap(3600), BASELINE)
    assert len(det) == 1
    assert det.iloc[0]["rule"] == "A"


def test_gap_not_detected_below_threshold():
    """A 20-minute break is under the 30-minute threshold."""
    assert gaps.detect(_with_gap(1200), BASELINE).empty


def test_gap_requires_vessel_under_way():
    """Condition (d): a moored vessel going quiet is a switched-off radio.

    This is the filter that stops port-side false positives swamping the rule.
    """
    assert gaps.detect(_with_gap(3600, sog_before=0.1), BASELINE).empty


def test_gap_upper_bound_excludes_laid_up_vessel():
    """A multi-week silence is a laid-up vessel, not a transmission gap.

    Added after hand-verification surfaced a 473-hour 'gap' in the real output.
    """
    within = gaps.detect(_with_gap(BASELINE.gap_max_s - 3600), BASELINE)
    beyond = gaps.detect(_with_gap(BASELINE.gap_max_s + 3600), BASELINE)
    assert len(within) == 1
    assert beyond.empty


def test_gap_excluded_near_bbox_edge():
    """Condition (f): a vessel that merely left and re-entered the rectangle."""
    edge_lat = BASELINE.lat_min + 0.002   # ~220 m inside the southern edge
    assert gaps.detect(_with_gap(3600, lat=edge_lat), BASELINE).empty


def test_gap_evidence_is_complete():
    row = gaps.detect(_with_gap(3600), BASELINE).iloc[0]
    for key in ("gap_s", "displacement_m", "sog_before_kn", "implied_transit_kn"):
        assert key in row["evidence"], f"missing evidence field {key}"
    assert row["evidence"]["gap_s"] == pytest.approx(3600, abs=1)


def test_gap_report_funnel_accounts_for_every_gap():
    report: dict = {}
    gaps.detect(_with_gap(3600), BASELINE, report=report)
    assert report["gaps_over_threshold"] >= report["after_upper_bound"]
    assert report["after_upper_bound"] >= report["after_under_way_filter"]
    assert report["after_under_way_filter"] >= report["after_edge_margin"]


# --------------------------------------------------------------------------
# Rule C -- motion
# --------------------------------------------------------------------------

def _with_jump(dt_s=60, jump_deg=0.30, sog=8.0):
    """A trajectory with one displaced position."""
    df = _track(n=20, interval_s=dt_s, sog=sog)
    df.loc[10, "LAT"] = df.loc[10, "LAT"] + jump_deg
    return trajectories.build(df, BASELINE)


def test_c1_detects_implausible_speed():
    det = motion.detect(_with_jump(), BASELINE)
    assert "C1" in set(det["rule"])


def test_c1_clusters_the_out_and_back_pair():
    """One bad fix produces two violations; they must count as one event.

    Without clustering, every position error would double the C1 count.
    """
    det = motion.detect(_with_jump(), BASELINE)
    assert len(det[det["rule"] == "C1"]) == 1


def test_motion_ignores_sub_threshold_intervals():
    """A 1-second interval turns any position error into thousands of knots.

    Added after hand-verification surfaced a 42,890 kn detection at dt = 1 s,
    which is an MMSI collision rather than a manoeuvre.
    """
    assert motion.detect(_with_jump(dt_s=1), BASELINE).empty


def test_motion_ignores_long_intervals():
    """Beyond the upper bound an averaged speed hides the real motion."""
    too_long = int(BASELINE.motion_max_dt_s) + 60
    assert motion.detect(_with_jump(dt_s=too_long), BASELINE).empty


def test_c2_detects_contradiction_with_reported_speed():
    det = motion.detect(_with_jump(sog=8.0), BASELINE)
    assert "C2" in set(det["rule"])


def test_normal_track_produces_no_motion_detections():
    """The most important negative case: ordinary sailing is not flagged."""
    assert motion.detect(trajectories.build(_track(n=50), BASELINE), BASELINE).empty


def test_max_observable_turn_rate_is_bounded_by_180():
    assert motion.max_observable_turn_rate(60) == pytest.approx(3.0)
    assert motion.max_observable_turn_rate(10) == pytest.approx(18.0)


def test_c3_threshold_is_unsatisfiable_at_this_sampling():
    """C3 cannot fire, and the code knows it rather than just returning empty."""
    satisfiable, best, threshold = motion.c3_is_satisfiable(BASELINE)
    assert not satisfiable
    assert best < threshold


def test_empirical_ceilings_never_exceed_the_absolute_ceiling():
    tracks = trajectories.build(_track(n=2000, sog=12.0), BASELINE)
    ceilings = motion.empirical_speed_ceilings(tracks, BASELINE)
    assert (ceilings <= BASELINE.speed_ceiling_kn).all()


# --------------------------------------------------------------------------
# Schema and language discipline
# --------------------------------------------------------------------------

def test_detection_carries_config_hash():
    row = gaps.detect(_with_gap(3600), BASELINE).iloc[0]
    assert row["config_hash"] == BASELINE.config_hash


def test_config_hash_changes_when_a_threshold_changes():
    """Otherwise the sensitivity analysis could not tell its own runs apart."""
    assert BASELINE.variant(gap_min_s=3600.0).config_hash != BASELINE.config_hash


def test_config_hash_is_stable_for_identical_settings():
    assert BASELINE.variant(gap_min_s=BASELINE.gap_min_s).config_hash == BASELINE.config_hash


@pytest.mark.parametrize("banned", [
    "Vessel behaved suspiciously during the gap.",
    "Detected a dark ship in the channel.",
    "Evidence of smuggling activity.",
    "This anomalous vessel was spoofing its position.",
])
def test_forbidden_language_is_rejected(banned):
    """Overclaiming vocabulary cannot reach the output at all.

    The language discipline is enforced at construction time rather than left
    to a README convention, because a convention is not a guarantee.
    """
    with pytest.raises(ValueError, match="forbidden term"):
        schema.check_language(banned)


def test_ordinary_explanation_is_accepted():
    text = ("Vessel was under way at 9.4 kn and stopped transmitting for 2.5 h, "
            "reappearing 16.9 km away.")
    assert schema.check_language(text) == text


def test_make_detection_rejects_unknown_rule():
    with pytest.raises(ValueError, match="unknown rule"):
        schema.make_detection(
            rule="Z", mmsi="367000001", t_start=pd.Timestamp("2023-01-01T00:00:00Z"),
            t_end=pd.Timestamp("2023-01-01T01:00:00Z"), lat=29.5, lon=-95.0,
            evidence={}, explanation="x", cfg=BASELINE,
        )


def test_make_detection_rejects_unknown_benign_flag():
    with pytest.raises(ValueError, match="unknown benign flags"):
        schema.make_detection(
            rule="A", mmsi="367000001", t_start=pd.Timestamp("2023-01-01T00:00:00Z"),
            t_end=pd.Timestamp("2023-01-01T01:00:00Z"), lat=29.5, lon=-95.0,
            evidence={}, explanation="x", cfg=BASELINE,
            benign_flags=["definitely_a_smuggler"],
        )


def test_assemble_assigns_stable_ids():
    """Same input, same ids -- otherwise results are not comparable across runs."""
    tracks = _with_gap(3600)
    first = gaps.detect(tracks, BASELINE)["anomaly_id"].tolist()
    second = gaps.detect(tracks, BASELINE)["anomaly_id"].tolist()
    assert first == second


def test_csv_roundtrip_preserves_evidence_and_flags(tmp_path):
    det = gaps.detect(_with_gap(3600), BASELINE)
    path = tmp_path / "detections.csv"
    schema.to_csv(det, path)
    back = schema.read_csv(path)

    assert isinstance(back.iloc[0]["evidence"], dict)
    assert isinstance(back.iloc[0]["benign_flags"], list)
    assert back.iloc[0]["evidence"]["gap_s"] == det.iloc[0]["evidence"]["gap_s"]


def test_gap_rule_respects_its_own_threshold_not_the_frame_it_was_built_with():
    """Sweeping gap_min_s must actually change the result.

    trajectories.build() stamps an `is_gap` column using whatever config built
    the frame. If the rule read that column instead of recomputing from the
    config it is handed, every sensitivity run would report an identical count
    and the analysis would be measuring nothing. That bug existed and this is
    the test that catches it coming back.
    """
    tracks = _with_gap(2400)  # 40 minutes

    strict = gaps.detect(tracks, BASELINE.variant(gap_min_s=3600.0))
    baseline = gaps.detect(tracks, BASELINE)              # 1800 s
    permissive = gaps.detect(tracks, BASELINE.variant(gap_min_s=900.0))

    assert strict.empty, "40 min gap must not survive a 60 min threshold"
    assert len(baseline) == 1
    assert len(permissive) == 1


def test_gap_counts_are_monotonic_in_the_threshold():
    """A stricter threshold can never yield more candidates than a looser one."""
    frames = [_with_gap(g) for g in (1200, 2400, 4800, 9600)]
    tracks = trajectories.build(
        pd.concat(
            [f.assign(MMSI=f"36700000{i}") for i, f in enumerate(frames)],
            ignore_index=True,
        ),
        BASELINE,
    )
    counts = [
        len(gaps.detect(tracks, BASELINE.variant(gap_min_s=float(t))))
        for t in (900, 1800, 3600, 7200)
    ]
    assert counts == sorted(counts, reverse=True), counts
