"""Tests for TEME-to-ECEF rotation and readable Earth region lookup."""

from datetime import datetime, timezone
import math

from src.geo import (
    describe_ground_point,
    format_lat_lon,
    region_name_from_lat_lon,
    teme_to_ecef,
    teme_to_lat_lon,
)


def test_teme_to_ecef_preserves_radius():
    dt = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    xe, ye, ze = teme_to_ecef(4000.0, 3000.0, 4500.0, dt)
    r_before = math.sqrt(4000.0 ** 2 + 3000.0 ** 2 + 4500.0 ** 2)
    r_after = math.sqrt(float(xe) ** 2 + float(ye) ** 2 + float(ze) ** 2)
    assert abs(r_before - r_after) < 1e-6


def test_region_name_from_lat_lon():
    assert region_name_from_lat_lon(22.5, 78.9) == "India"
    assert region_name_from_lat_lon(38.0, -95.0) == "United States"
    assert "Pacific" in region_name_from_lat_lon(-18.0, -142.0)
    assert "Atlantic" in region_name_from_lat_lon(35.0, -40.0)
    assert "Antarctica" in region_name_from_lat_lon(-75.0, 10.0)


def test_describe_ground_point_and_formatting():
    info = describe_ground_point(5000.0, 2000.0, 4000.0, "2026-12-20T12:00:00Z")
    assert -90.0 <= info["lat_deg"] <= 90.0
    assert -180.0 <= info["lon_deg"] <= 180.0
    assert info["region"] in info["label"]
    assert "°" in format_lat_lon(22.5, -78.9)
    assert "N" in format_lat_lon(22.5, -78.9)
    assert "W" in format_lat_lon(22.5, -78.9)
