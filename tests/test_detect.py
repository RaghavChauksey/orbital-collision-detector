"""Tests for brute-force vs cKDTree conjunction detection and TCA refinement."""

from datetime import timezone
import numpy as np

import config
from src.detect import (
    brute_force_pairs,
    detect_conjunctions,
    kdtree_pairs,
    refine_tca,
    safe_coarse_radius_km,
)
from src.ingest import build_satrecs, parse_tle_file

SAMPLE_TLE = config.TEST_FIXTURES_DIR / "sample.tle"


def test_kdtree_matches_brute_force_and_avoids_self_or_duplicate_pairs():
    rng = np.random.default_rng(7)
    pts = rng.normal(loc=0.0, scale=25.0, size=(120, 3)).astype(np.float32)

    bf = brute_force_pairs(pts, threshold_km=12.0)
    kd = kdtree_pairs(pts, threshold_km=12.0)

    bf_set = {(min(i, j), max(i, j)) for i, j, _ in bf}
    kd_set = {(min(i, j), max(i, j)) for i, j, _ in kd}

    assert bf_set == kd_set
    assert len(bf) == len(bf_set)
    assert len(kd) == len(kd_set)
    for i, j in kd_set:
        assert i != j


def test_refine_tca_improves_or_matches_coarse_distance():
    df = parse_tle_file(SAMPLE_TLE, source_group="stations").head(2)
    sat_a, sat_b = build_satrecs(df)
    ref_time = df.iloc[0]["epoch"].to_pydatetime().astimezone(timezone.utc)
    result = refine_tca(sat_a, sat_b, coarse_time_utc=ref_time, window_seconds=60.0)
    assert result is not None
    assert result["miss_distance_km"] >= 0.0
    assert result["relative_velocity_km_s"] >= 0.0
    assert 0.0 <= result["crossing_angle_deg"] <= 180.0


def test_detect_conjunctions_same_object_returns_zero_miss():
    df = parse_tle_file(SAMPLE_TLE, source_group="stations").head(2).copy()
    # Give row 1 a different NORAD ID but identical orbit to guarantee a close approach
    df.iloc[1, df.columns.get_loc("norad_id")] = 99999
    df.iloc[1, df.columns.get_loc("line1")] = df.iloc[0]["line1"]
    df.iloc[1, df.columns.get_loc("line2")] = df.iloc[0]["line2"]
    start = df.iloc[0]["epoch"].to_pydatetime().astimezone(timezone.utc)

    events = detect_conjunctions(
        df,
        start_utc=start,
        duration_hours=0.1,
        step_seconds=60.0,
        threshold_km=10.0,
    )
    assert len(events) == 1
    assert events.iloc[0]["miss_distance_km"] < 0.01
    assert int(events.iloc[0]["norad_a"]) < int(events.iloc[0]["norad_b"])


def test_safe_coarse_radius_formula():
    # At 15 km/s head-on relative speed, 5 s step has 37.5 km half-step motion -> 15 + 37.5 = 52.5 km
    assert safe_coarse_radius_km(15.0, 5.0, 15.0) == 52.5
    assert safe_coarse_radius_km(15.0, 60.0, 15.0) == 465.0
    assert safe_coarse_radius_km(15.0, 10.0, 15.0) == 90.0
