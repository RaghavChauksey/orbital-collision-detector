# Changelog — 2026-12-20

Complete summary of all features, data integrations, model upgrades, UI redesigns, bug fixes, and verification completed on **2026-12-20**.

---

## 1. Simplified Multi-Page Streamlit UI
- **Entry point (`dashboard/app.py`):** Switched to `st.navigation` with 4 clean, non-technical pages (`Home: Material List`, `3D Orbit Map`, `Model Metrics`, `Details & Benchmarks`).
- **Home screen (`dashboard/views/home.py`):**
  - Clean Material List showing `Name`, `Type`, `Height (km)`, `Speed (km/s)`, `Path`, `Collision Probability`, `Risk Level`, and `Notes`.
  - Inline **Add Your Own Material or Satellite** form (name, type, height, speed, path angle, radius) that calculates collision probability against real tracked objects and persists locally.
  - Added **What do you want to see?** switcher with checkboxes to show:
    - All objects
    - Only custom material(s) (table + 3D path + stats)
    - Only custom material 3D orbit path ring(s)
    - Only custom material collision statistics (period, orbits/day, ±25 km shell breakdown, top 12 closest real tracked neighbors, shared-shell warning)
- **3D Orbit Map (`dashboard/views/map_page.py` & `src/geo.py`):**
  - Replaced plain blue sphere with a quantized **NASA Blue Marble 3D Earth texture** (`dashboard/assets/earth_texture.jpg`, 256 adaptive colors) plus translucent atmosphere glow shell.
  - Added exact **TEME → ECEF Earth rotation** via GMST (Vallado formula) so continents align beneath each event's exact collision timestamp.
  - Added **`Above Part of Earth`** ground-track region + `(lat°, lon°)` lookup in the table, summary card, and dashed red vertical ground pin on the globe (auto-aims camera toward the collision).
  - Added toggle checkboxes for **Satellites**, **Debris**, **Stations**, **Rocket Bodies**, **My Materials**, **Orbit paths**, **Ground pin**, and **Atmosphere**, plus specific-object multiselect.
  - Added **Custom Track ANY 2 Objects Side-by-Side** picker (searches all 28,813 tracked objects live, propagates over 12/24/48 hrs, computes exact TCA, miss distance, collision probability, and ground region).
- **Model Metrics (`dashboard/views/metrics_page.py`):**
  - Ordered 6-model comparison table, honest gain-over-baseline cards, bar chart, calibration curve, LightGBM feature importances, plain-English glossary, accuracy-trap warning, **Outcomes vs Predictions audit** (confusion matrix + 25 sample unseen future test events), and **1.05M+ row scale benchmark** summary.
- **Details & Benchmarks (`dashboard/views/details_page.py`):**
  - Full **Multi-Source Data Comparison & Cleaning Audit** (status, raw/clean rows, duplicates removed, overlap, conflicts resolved, priority rules, instructions for opt-in gated portals).
  - Added **Notable Real Historical Satellite Collisions & Breakups** reference table (Cerise 1996, Fengyun-1C 2007, Iridium 33–Cosmos 2251 2009, Cosmos 1408 2021).
- **Custom visualization helper (`src/custom_viz.py`):** Generates 3D circular orbit rings, Kepler orbital periods, and top-N real neighbor stats for user-added materials.
- **Shared API client (`dashboard/shared.py`):** Cached REST helpers (`@st.cache_data`) and plain-English probability/badge formatters.

## 2. Expanded Real Space Catalog & Multi-Source Pipeline
- **Expanded CelesTrak ingestion (`config.py`, `src/ingest.py`):**
  - Added `fengyun-1c-debris`, `cosmos-1408-debris`, `analyst`, `visual`, `NAME=DEB`, `NAME=R/B`, and `SPECIAL=gpz-plus`.
  - Expanded live catalog from **16,440 → 28,813 objects** (`16,444` satellites, `10,213` debris, `2,145` rocket bodies, `11` stations).
  - Added automatic **stale-cache fallback** so temporary CelesTrak `403` rate limits do not drop cached `.tle` files.
- **Multi-source cleaning, comparison & deduplication (`src/merge_catalogs.py`, `docs/data_sources_report.json`):**
  - Integrated **CelesTrak GP/TLE**, **CelesTrak SATCAT** (`71,675` historical + active), **GCAT / `planet4589.org`** (`69,999` historical + active), and **ESA Kelvins CDM Archive** (`199,082` raw CDMs).
  - Produced clean deduplicated **`data/master_catalog.parquet`** (**`28,809` unique NORAD IDs**, `4` bad-physics rows dropped, `0` final duplicates).
  - Overlap: `28,581` GP∩SATCAT, `28,303` GP∩GCAT, `28,302` across all 3 public catalogs.
  - Conflicts detected & resolved: `45` object-type (GP vs SATCAT), `221` (GP vs GCAT), `1` inclination diff > 1° (GP vs SATCAT), `1,646` (GP vs GCAT).
  - Physical enrichment: `99.2%` COSPAR ID & Owner, `64.3%` mass (kg), `64.2%` diameter (m), `37.8%` RCS (m²).
- **Opt-in connectors for login-gated portals (`src/sources/`):**
  - `esa_discos.py` (`DISCOS_API_TOKEN` in `.env`)
  - `space_track.py` (`SPACETRACK_USER` & `SPACETRACK_PASSWORD` in `.env`)
  - `esa_sdup.py` (imports CSV/JSON exports dropped in `data/sdup/`)
  - Zero auth bypasses; each reports honest status when unconfigured.

## 3. Real ESA Kelvins CDM Training & 1.05M+ Scale Benchmark
- **Full 6-model lineup (`src/train_cdm.py`, `docs/cdm_model_metrics.json`):**
  - Completed Zenodo download (`DOI: 10.5281/zenodo.4463683`) and trained locally on the full **raw 2015–2019 ESA CDM archive (`199,082` CDMs, `14,109` events; 2-day early-warning cutoff; strict chronological split)**.
  - Added CDM evolution features (`risk/miss min/max/mean/std/slope`, `miss_ratio`, `maha_min`, `time_span_days`) and improved PyTorch GRU (`LayerNorm` + `GELU` + `CosineAnnealingLR`).
  - Measured future held-out results (`2,822` test events, `3.79%` high-risk):
    - Baseline Pc/rule: ROC-AUC `0.9718`, PR-AUC `0.4948`, P@50 `0.4400`, Recall `0.9252`, Brier `0.03791`
    - Logistic Regression: ROC-AUC `0.9367`, PR-AUC `0.3406`, P@50 `0.4400`, Recall `0.9252`, Brier `0.09594`
    - LightGBM: ROC-AUC `0.9826`, PR-AUC `0.7546`, P@50 `0.8000`, Recall `0.7664`, Brier `0.01990`
    - XGBoost: ROC-AUC `0.9838`, PR-AUC `0.7545`, P@50 `0.8600`, Recall `0.8318`, Brier `0.01959`
    - GRU Time Series: ROC-AUC `0.9681`, PR-AUC `0.5931`, P@50 `0.6400`, Recall `0.9439`, Brier `0.05610`
    - Calibrated Best (Isotonic): ROC-AUC `0.9793`, PR-AUC `0.7410`, P@50 `0.8000`, Recall `0.9346`, Brier `0.01590`
  - Outcomes audit: Safety-first caught **100 / 107** dangerous events (`93.5%`, `97` false alarms); balanced caught **82 / 107** (`76.6%`, `52` false alarms).
- **1,050,409-row real screening benchmark (`src/build_1m_dataset.py`, `docs/scale_1m_metrics.json`):**
  - Generated `1,050,409` real pairwise screening rows (`24.79 MB`) in `93.2 s` from 28,809 real CelesTrak objects (no fake collisions).
  - LightGBM (excluding `distance_km`): ROC-AUC **`0.9726`**, PR-AUC **`0.9024`**, trained in **`8.9 s`**.
- **Dependencies (`requirements.txt`):** Added `lightgbm>=4.5` and `torch>=2.5`.

## 4. New API Endpoints (`api/main.py`, `api/schemas.py`, `src/materials.py`)
- `GET /materials` — Plain-English custom + tracked objects list with collision probabilities and risk levels.
- `POST /custom-objects` & `DELETE /custom-objects/{custom_id}` — Add/remove custom materials with instant physics-based risk screening.
- `GET /model-metrics` — Serves latest `docs/cdm_model_metrics.json` evaluation report.
- `GET /catalog-search` — Searches all 28,813 tracked objects by name or NORAD ID.
- `POST /pair-analysis` — Propagates any 2 chosen objects live over 1–72 hours with Brent TCA refinement and ground-track region.

## 5. Bug Fixes
- Fixed `ModuleNotFoundError: No module named 'dashboard'` when launching `streamlit run dashboard/app.py` by inserting project root onto `sys.path`.
- Fixed nested `train_data.zip` extraction in `src/train_cdm.py`.
- Fixed `float32` overflow/infinity values from extreme ESA Kelvins covariance sentinels and pandas Copy-on-Write read-only array assignment in `src/train_cdm.py`.
- Fixed CelesTrak `403` rate-limit dropping cached `active.tle` by adding stale-cache fallback in `src/ingest.py`.

## 6. Final Polish & Calibration (Late Update)
- **Calibrated Risk Tiers (`src/materials.py`, `api/main.py`, `dashboard/views/home.py`):**
  - Updated `risk_level_from_prob` to NASA/ESA-inspired thresholds: **`High`** (`Pc >= 0.01%` / `1 in 10,000` or miss `<= 0.5 km`), **`Watch`** (`0.0001%–0.01%` or miss `<= 5.0 km`), **`Safe`** (`< 0.0001%` and miss `> 5.0 km`).
  - Balanced default Home Material List (verified live: `61 High`, `97 Watch`, `92 Safe`) and updated KPI cards + threshold legend.
- **Simplified Home Screen (`dashboard/views/home.py`):** Removed the 4-option radio bar so Home always displays the clean Material List.
- **Custom Materials in 2-Object Tracker (`dashboard/views/map_page.py`):** User-added custom materials now appear at the top of both **Object 1** and **Object 2** dropdowns (supports Custom-vs-Custom, Custom-vs-Real, and Real-vs-Real comparisons).
- **7-Day Local Look-Ahead Cap (`api/schemas.py`, `api/main.py`, `dashboard/views/map_page.py`):**
  - Capped live pair analysis to **`168 hrs` (7 days max)** matching reliable SGP4 TLE accuracy windows (`169 hrs` returns HTTP `422`).
  - 2-stage coarse → fine search with top-5 local minima + Brent TCA refinement runs locally in **`153.8 ms`** for a full 7-day scan.

## 7. Verification
- **Unit & API tests (`tests/`):** Added `test_geo.py`, `test_materials.py`, `test_merge.py`, and expanded `test_api.py`. Full suite: **36/36 passed** (`pytest -q`).
- **Streamlit `AppTest`:** Verified all 4 pages, Home cleanup (`0` radio bars), and custom-vs-custom `Track Pair` render with **0 exceptions**.
- **Live API check:** `HOME 250 RISK COUNTS: {'High': 61, 'Watch': 97, 'Safe': 92}`, `7-day pair analysis: 200 OK (153.8 ms)`, `169 hrs: 422`.
