"""Tests for TLE parsing, caching, and catalog utilities."""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import config
from src.ingest import (
    _infer_object_type,
    compute_tle_age_days,
    download_tle_group,
    parse_tle_file,
    parse_tle_text,
)

SAMPLE_TLE = config.TEST_FIXTURES_DIR / "sample.tle"


def test_parse_sample_tle_fixture():
    df = parse_tle_file(SAMPLE_TLE, source_group="stations")
    assert len(df) >= 5
    expected_cols = {
        "norad_id",
        "name",
        "epoch",
        "inclination_deg",
        "eccentricity",
        "mean_motion_rev_day",
        "altitude_km",
        "object_type",
        "line1",
        "line2",
    }
    assert expected_cols.issubset(df.columns)
    assert df["norad_id"].notna().all()
    assert df["eccentricity"].between(0.0, 1.0).all()
    assert df["inclination_deg"].between(0.0, 180.0).all()


def test_parse_2line_tle_without_name():
    df_full = parse_tle_file(SAMPLE_TLE, source_group="stations")
    row = df_full.iloc[0]
    raw_2line = f"{row['line1']}\n{row['line2']}\n"
    df_2 = parse_tle_text(raw_2line, source_group="stations")
    assert len(df_2) == 1
    assert int(df_2.iloc[0]["norad_id"]) == int(row["norad_id"])
    assert df_2.iloc[0]["name"].startswith("NORAD ")


def test_infer_object_type():
    assert _infer_object_type("COSMOS 2251 DEB", "cosmos-2251-debris") == "debris"
    assert _infer_object_type("SL-16 R/B", "active") == "rocket_body"
    assert _infer_object_type("ISS (ZARYA)", "stations") == "station"
    assert _infer_object_type("STARLINK-1234", "active") == "payload"


def test_download_uses_fresh_cache(tmp_path: Path):
    cached = tmp_path / "stations.tle"
    cached.write_text(SAMPLE_TLE.read_text(encoding="utf-8"), encoding="utf-8")

    with patch("src.ingest.requests.get") as mock_get:
        out = download_tle_group("stations", cache_dir=tmp_path, max_age_hours=24.0)
        assert out == cached
        mock_get.assert_not_called()


def test_download_refetches_when_forced(tmp_path: Path):
    sample_text = SAMPLE_TLE.read_text(encoding="utf-8")
    mock_resp = MagicMock()
    mock_resp.text = sample_text
    mock_resp.raise_for_status.return_value = None

    with patch("src.ingest.requests.get", return_value=mock_resp) as mock_get:
        out = download_tle_group("stations", cache_dir=tmp_path, force=True)
        assert out.exists()
        assert mock_get.call_count == 1


def test_compute_tle_age_days():
    df = parse_tle_file(SAMPLE_TLE, source_group="stations")
    ref = df["epoch"].iloc[0].to_pydatetime()
    ages = compute_tle_age_days(df["epoch"].iloc[[0]], ref)
    assert abs(float(ages.iloc[0])) < 1e-6
