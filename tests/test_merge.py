"""Unit tests for multi-source normalization and optional portal connector statuses."""

from pathlib import Path
import pandas as pd

from src.merge_catalogs import _clean_numeric_series, _normalize_gcat_type, _normalize_satcat_type
from src.sources.esa_discos import fetch_discos_objects
from src.sources.esa_sdup import load_sdup_exports
from src.sources.space_track import fetch_spacetrack_gp


def test_type_normalizers():
    assert _normalize_satcat_type("DEB") == "debris"
    assert _normalize_satcat_type("R/B") == "rocket_body"
    assert _normalize_satcat_type("PAY") == "payload"
    assert _normalize_gcat_type("P") == "payload"
    assert _normalize_gcat_type("R2") == "rocket_body"
    assert _normalize_gcat_type("D") == "debris"


def test_clean_numeric_series_handles_sentinels():
    s = pd.Series(["12.5", "-", "", "-3.0", "500"])
    cleaned = _clean_numeric_series(s, min_val=0.0, max_val=200.0)
    assert cleaned.iloc[0] == 12.5
    assert pd.isna(cleaned.iloc[1])
    assert pd.isna(cleaned.iloc[2])
    assert pd.isna(cleaned.iloc[3])
    assert pd.isna(cleaned.iloc[4])


def test_gated_sources_report_honest_status_without_credentials(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("DISCOS_API_TOKEN", raising=False)
    monkeypatch.delenv("SPACETRACK_USER", raising=False)
    monkeypatch.delenv("SPACETRACK_PASSWORD", raising=False)

    df_d, stat_d = fetch_discos_objects()
    assert df_d.empty and stat_d["status"] == "needs_token"

    df_s, stat_s = fetch_spacetrack_gp()
    assert df_s.empty and stat_s["status"] == "needs_credentials"

    df_u, stat_u = load_sdup_exports(tmp_path / "empty_sdup")
    assert df_u.empty and stat_u["status"] == "awaiting_export"
