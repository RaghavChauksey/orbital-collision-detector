"""Tests for material list builder and custom object collision probability estimator."""

import config
from src.ingest import parse_tle_file
from src.materials import (
    build_materials_list,
    circular_speed_km_s,
    describe_orbit_path,
    estimate_custom_object_risk,
    risk_level_from_prob,
)
import pandas as pd

SAMPLE_TLE = config.TEST_FIXTURES_DIR / "sample.tle"


def test_circular_speed_leo_is_realistic():
    speed = circular_speed_km_s(420.0)
    assert 7.5 < speed < 7.8


def test_describe_orbit_path_plain_english():
    assert "Polar" in describe_orbit_path(97.6, 550.0)
    assert "Equatorial" in describe_orbit_path(5.0, 35786.0)
    assert "GEO" in describe_orbit_path(5.0, 35786.0)
    assert "LEO" in describe_orbit_path(51.6, 420.0)


def test_risk_level_classification():
    assert risk_level_from_prob(5e-4, 1.0) == "High"
    assert risk_level_from_prob(1e-7, 0.4) == "High"
    assert risk_level_from_prob(5e-6, 3.0) == "Watch"
    assert risk_level_from_prob(5e-7, 2.5) == "Watch"
    assert risk_level_from_prob(1e-9, 80.0) == "Safe"


def test_estimate_custom_object_risk_and_list():
    cat = parse_tle_file(SAMPLE_TLE, source_group="stations")
    item = estimate_custom_object_risk(
        name="Test CubeSat",
        object_type="custom",
        height_km=float(cat.iloc[0]["altitude_km"]),
        speed_km_s=7.66,
        inclination_deg=float(cat.iloc[0]["inclination_deg"]),
        radius_m=5.0,
        catalog_df=cat,
    )
    assert item["is_custom"] is True
    assert 0.0 <= item["collision_prob"] <= 1.0
    assert item["risk_level"] in {"High", "Watch", "Safe"}
    assert item["neighbors_in_shell"] >= 1

    listed = build_materials_list(cat, pd.DataFrame(), custom_objects=[item], limit=10)
    assert listed[0]["name"] == "Test CubeSat"
    assert listed[0]["is_custom"] is True
