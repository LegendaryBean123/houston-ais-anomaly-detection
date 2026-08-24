"""Tests for the geometry and trajectory primitives.

Two of these matter more than the rest:

* haversine against independently-known distances -- every rule in the project
  is a statement about distance, so a scale error here would silently corrupt
  all of them.
* the signed course-delta wraparound -- 350 deg to 010 deg must be +20, not
  -340. It is the single line most likely to be wrong without anything
  visibly breaking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import trajectories
from src.config import BASELINE
from src.geo import (
    buffer_metres,
    deg_lat,
    distance_to_bbox_edge,
    haversine,
    m_per_deg_lon,
)


# --------------------------------------------------------------------------
# Haversine
# --------------------------------------------------------------------------

def test_haversine_zero_distance():
    assert haversine(29.5, -95.0, 29.5, -95.0) == pytest.approx(0.0, abs=1e-9)


def test_haversine_one_degree_latitude():
    """One degree of latitude is ~111.2 km anywhere on the globe."""
    d = haversine(29.0, -95.0, 30.0, -95.0)
    assert d == pytest.approx(111_195.0, rel=1e-3)


def test_haversine_matches_independent_equirectangular_estimate():
    """Cross-check against a formula derived by a different route.

    Over tens of kilometres an equirectangular approximation -- flat-earth
    Pythagoras with the longitude axis scaled by cos(latitude) -- agrees with
    the great-circle distance to well under 1%. It shares no code with
    :func:`haversine`, so agreement rules out unit errors, a wrong Earth
    radius, and missing radian conversion.

    Houston (29.7604 N, 95.3698 W) to Galveston (29.3013 N, 94.7977 W)
    is ~75.3 km by this method.
    """
    houston = (29.7604, -95.3698)
    galveston = (29.3013, -94.7977)

    mean_lat = np.radians((houston[0] + galveston[0]) / 2)
    dy = (galveston[0] - houston[0]) * 111_195.0
    dx = (galveston[1] - houston[1]) * 111_195.0 * np.cos(mean_lat)
    independent = np.hypot(dx, dy)

    assert independent == pytest.approx(75_300.0, rel=0.01)
    assert haversine(*houston, *galveston) == pytest.approx(independent, rel=0.005)


def test_haversine_argument_order_is_lat_lon():
    """Swapping lat/lon must change the answer -- guards the classic bug."""
    correct = haversine(29.0, -95.0, 29.5, -95.0)
    swapped = haversine(-95.0, 29.0, -95.0, 29.5)
    assert not np.isclose(correct, swapped)


def test_haversine_is_symmetric():
    a = haversine(29.15, -95.35, 29.80, -94.55)
    b = haversine(29.80, -94.55, 29.15, -95.35)
    assert a == pytest.approx(b)


def test_haversine_vectorised_matches_scalar():
    lats1 = np.array([29.1, 29.5, 29.8])
    lons1 = np.array([-95.3, -95.0, -94.6])
    lats2 = np.array([29.2, 29.6, 29.7])
    lons2 = np.array([-95.2, -94.9, -94.7])

    vec = haversine(lats1, lons1, lats2, lons2)
    for i in range(3):
        assert vec[i] == pytest.approx(
            haversine(lats1[i], lons1[i], lats2[i], lons2[i])
        )


# --------------------------------------------------------------------------
# Course-delta wraparound -- the flagged high-risk line
# --------------------------------------------------------------------------

def _dcog(current, previous):
    return float(
        trajectories.signed_course_delta(
            pd.Series([current], dtype="float64"),
            pd.Series([previous], dtype="float64"),
        ).iloc[0]
    )


def test_dcog_wraparound_forward_over_north():
    """350 -> 010 is a 20 degree turn to starboard, not a 340 degree turn to port."""
    assert _dcog(10.0, 350.0) == pytest.approx(20.0)


def test_dcog_wraparound_backward_over_north():
    """010 -> 350 is 20 degrees to port."""
    assert _dcog(350.0, 10.0) == pytest.approx(-20.0)


def test_dcog_no_wrap_needed():
    assert _dcog(100.0, 80.0) == pytest.approx(20.0)
    assert _dcog(80.0, 100.0) == pytest.approx(-20.0)


def test_dcog_stays_within_180():
    rng = np.random.default_rng(BASELINE.random_seed)
    a = rng.uniform(0, 360, 5000)
    b = rng.uniform(0, 360, 5000)
    d = trajectories.signed_course_delta(pd.Series(a), pd.Series(b)).to_numpy()
    assert np.all(d > -180.0001) and np.all(d <= 180.0001)


def test_dcog_zero_for_identical_course():
    assert _dcog(123.4, 123.4) == pytest.approx(0.0)


# --------------------------------------------------------------------------
# Degree / metre conversion
# --------------------------------------------------------------------------

def test_lon_degree_is_shorter_than_lat_degree_at_study_latitude():
    """At 29.5 N a degree of longitude is ~87% of a degree of latitude."""
    ratio = m_per_deg_lon(29.5) / 111_320.0
    assert ratio == pytest.approx(np.cos(np.radians(29.5)), rel=1e-6)
    assert 0.85 < ratio < 0.88


def test_buffer_metres_is_isotropic():
    """A 500 m buffer must reach ~500 m in every direction, not 574 m east-west.

    This is the whole reason ``buffer_metres`` exists rather than a plain
    ``geom.buffer(deg)`` call.
    """
    from shapely.geometry import Point

    lat = 29.5
    origin = Point(-95.0, lat)
    buffered = buffer_metres(origin, 500.0, lat)

    minx, miny, maxx, maxy = buffered.bounds
    north = haversine(lat, -95.0, maxy, -95.0)
    east = haversine(lat, -95.0, lat, maxx)

    assert north == pytest.approx(500.0, rel=0.02)
    assert east == pytest.approx(500.0, rel=0.02)


def test_deg_lat_roundtrip():
    assert deg_lat(111_320.0) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Study-rectangle edge distance
# --------------------------------------------------------------------------

def test_distance_to_bbox_edge_centre_is_far():
    mid_lat = (BASELINE.lat_min + BASELINE.lat_max) / 2
    mid_lon = (BASELINE.lon_min + BASELINE.lon_max) / 2
    d = distance_to_bbox_edge(np.array([mid_lat]), np.array([mid_lon]))
    assert d[0] > 30_000


def test_distance_to_bbox_edge_corner_is_zero():
    d = distance_to_bbox_edge(
        np.array([BASELINE.lat_min]), np.array([BASELINE.lon_min])
    )
    assert d[0] == pytest.approx(0.0, abs=1.0)


def test_distance_to_bbox_edge_flags_margin():
    """A point 1 km inside the southern edge is below the 2 km margin."""
    lat = BASELINE.lat_min + deg_lat(1000.0)
    mid_lon = (BASELINE.lon_min + BASELINE.lon_max) / 2
    d = distance_to_bbox_edge(np.array([lat]), np.array([mid_lon]))
    assert d[0] == pytest.approx(1000.0, rel=0.05)
    assert d[0] < BASELINE.gap_edge_margin_m


# --------------------------------------------------------------------------
# Trajectory construction
# --------------------------------------------------------------------------

def _toy_tracks() -> pd.DataFrame:
    """Two vessels, one with a deliberate 1-hour transmission gap."""
    t0 = pd.Timestamp("2023-01-01T00:00:00Z")
    rows = []
    # Vessel A: 5 pings a minute apart, moving steadily north.
    for i in range(5):
        rows.append(("111111111", t0 + pd.Timedelta(minutes=i), 29.50 + i * 0.001,
                     -95.00, 10.0, 0.0, "A", 70.0, 0.0, "A"))
    # Vessel B: 3 pings, then a 1-hour gap, then 2 more.
    for i in range(3):
        rows.append(("222222222", t0 + pd.Timedelta(minutes=i), 29.60,
                     -94.90, 8.0, 90.0, "B", 80.0, 0.0, "A"))
    for i in range(2):
        rows.append(("222222222", t0 + pd.Timedelta(minutes=63 + i), 29.62,
                     -94.88, 8.0, 90.0, "B", 80.0, 0.0, "A"))

    return pd.DataFrame(rows, columns=[
        "MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG",
        "VesselName", "VesselType", "Status", "TransceiverClass",
    ])


def test_build_adds_all_derived_columns():
    out = trajectories.build(_toy_tracks())
    for col in trajectories.DERIVED_COLUMNS:
        assert col in out.columns


def test_build_first_ping_per_vessel_has_no_delta():
    out = trajectories.build(_toy_tracks())
    firsts = out.groupby("MMSI").head(1)
    assert firsts["dt_s"].isna().all()
    assert firsts["dist_m"].isna().all()


def test_build_dt_is_sixty_seconds_for_regular_pings():
    out = trajectories.build(_toy_tracks())
    vessel_a = out[out["MMSI"] == "111111111"]
    assert vessel_a["dt_s"].dropna().eq(60.0).all()


def test_build_gap_splits_segment():
    """The 1-hour gap must increment seg_id, and only for that vessel."""
    out = trajectories.build(_toy_tracks())
    vessel_b = out[out["MMSI"] == "222222222"]
    assert vessel_b["is_gap"].sum() == 1
    assert vessel_b["seg_id"].nunique() == 2

    vessel_a = out[out["MMSI"] == "111111111"]
    assert vessel_a["is_gap"].sum() == 0
    assert vessel_a["seg_id"].nunique() == 1


def test_build_implied_speed_is_consistent_with_distance():
    from src.geo import KN_PER_MS

    out = trajectories.build(_toy_tracks())
    row = out[out["dt_s"].notna()].iloc[0]
    expected = row["dist_m"] / row["dt_s"] * KN_PER_MS
    assert row["v_implied"] == pytest.approx(expected)


def test_build_does_not_mix_vessels():
    """Deltas must never be computed across an MMSI boundary."""
    df = _toy_tracks()
    out = trajectories.build(df)
    # Vessel A ends at 29.504 N, vessel B starts at 29.60 N -- roughly 10 km.
    # If grouping leaked, some dist_m would show that jump.
    assert out["dist_m"].max() < 5_000
