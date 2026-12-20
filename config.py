"""Central configuration for the Orbital Collision Risk Detector."""

from pathlib import Path
import os

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"
TEST_FIXTURES_DIR = BASE_DIR / "tests" / "fixtures"

# CelesTrak TLE data sources
CELESTRAK_BASE_URL = "https://celestrak.org/NORAD/elements/gp.php"
TLE_GROUPS = {
    "stations": "stations",
    "active": "active",
    "cosmos-2251-debris": "cosmos-2251-debris",
    "iridium-33-debris": "iridium-33-debris",
    "fengyun-1c-debris": "fengyun-1c-debris",
}
DEFAULT_TLE_GROUPS = (
    "stations",
    "active",
    "fengyun-1c-debris",
    "cosmos-2251-debris",
    "iridium-33-debris",
    "cosmos-1408-debris",
    "analyst",
    "visual",
)
# Additional CelesTrak GP queries (no login required) for near-full public catalog coverage
DEFAULT_TLE_NAME_QUERIES = ("DEB", "R/B")
DEFAULT_TLE_SPECIAL_QUERIES = ("gpz-plus",)
CACHE_MAX_AGE_HOURS = 24.0

# Propagation defaults (TEME frame, km and km/s)
EARTH_RADIUS_KM = 6371.0
PROPAGATION_STEP_SECONDS = 60.0
PROPAGATION_CHUNK_MINUTES = 60
DEFAULT_WINDOW_HOURS = 6.0

# Conjunction detection defaults
DISTANCE_THRESHOLD_KM = 15.0
HIGH_RISK_THRESHOLD_KM = 5.0
TCA_REFINE_WINDOW_SECONDS = 60.0

# Generated artifacts
EVENTS_PARQUET_PATH = DATA_DIR / "events.parquet"
CATALOG_PARQUET_PATH = DATA_DIR / "catalog.parquet"
CUSTOM_OBJECTS_JSON_PATH = DATA_DIR / "custom_objects.json"
ESA_KELVINS_DIR = DATA_DIR / "esa_kelvins"
ESA_KELVINS_ZIP_PATH = DATA_DIR / "esa_kelvins.zip"
MODEL_ARTIFACT_PATH = MODELS_DIR / "risk_model.pkl"
MODEL_METRICS_PATH = MODELS_DIR / "metrics.json"
CDM_MODEL_ARTIFACT_PATH = MODELS_DIR / "cdm_lineup.pkl"
CDM_METRICS_PATH = DOCS_DIR / "cdm_model_metrics.json"
CDM_CALIBRATION_PATH = DOCS_DIR / "cdm_calibration.json"
BENCHMARK_CHART_PATH = DOCS_DIR / "benchmark.png"
DEMO_GIF_PATH = DOCS_DIR / "demo.gif"

# API / Dashboard networking
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
DEFAULT_PAGE_LIMIT = 100
MAX_PAGE_LIMIT = 500
