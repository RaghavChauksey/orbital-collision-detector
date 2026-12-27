"""Phase 0 scaffold smoke tests."""

from pathlib import Path
import config


def test_project_directories_exist():
    # Check tracked directories only (`data/` is gitignored on fresh clones and CI)
    expected = [
        config.BASE_DIR / "app_data",
        config.BASE_DIR / "src",
        config.BASE_DIR / "api",
        config.BASE_DIR / "dashboard",
        config.BASE_DIR / "notebooks",
        config.BASE_DIR / "tests",
        config.DOCS_DIR,
    ]
    for path in expected:
        assert Path(path).is_dir(), f"Missing directory: {path}"


def test_config_constants_sane():
    assert config.EARTH_RADIUS_KM == 6371.0
    assert config.CACHE_MAX_AGE_HOURS == 24.0
    assert config.DISTANCE_THRESHOLD_KM > config.HIGH_RISK_THRESHOLD_KM > 0
