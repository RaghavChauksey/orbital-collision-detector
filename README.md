# Orbital Collision Risk Detector

[![CI](https://github.com/RaghavChauksey/orbital-collision-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/RaghavChauksey/orbital-collision-detector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end orbital conjunction detection and collision-risk ranking platform built on **multi-source public space catalogs** (**28,809** clean, deduplicated live objects across CelesTrak GP/TLE, CelesTrak SATCAT, and GCAT), trained on the **official ESA Kelvins 2015–2019 CDM archive** (**199,082** real Conjunction Data Messages with covariances), served via **FastAPI**, and visualized in a **simple, non-technical 4-page Streamlit + realistic 3D Blue Marble Plotly** web app.

> **Live Demo:** [FILL: add deployed Render or Hugging Face Spaces URL]
> **Latest Changes:** See [docs/CHANGELOG_2026-12-20.md](docs/CHANGELOG_2026-12-20.md)

![Orbital Collision Risk Detector Demo](docs/demo.gif)

## Problem
Low Earth Orbit (LEO) contains tens of thousands of satellites, rocket bodies, and debris fragments moving at ~7–8 km/s. Naive all-pairs screening scales as `O(n²)` per timestep and misses closest approaches between discrete grid points. Meanwhile, naive physics thresholds trigger heavy false-alarm fatigue on rare real collisions. This project combines fast `cKDTree` + sub-second TCA refinement, multi-source catalog cleaning/reconciliation, and calibrated ML risk ranking trained on real ESA operational CDMs.

## Architecture

```mermaid
flowchart LR
    A1["CelesTrak GP/TLE<br/>(28,813 live objects)"] --> M["src/merge_catalogs.py<br/>Clean, reconcile, dedupe"]
    A2["CelesTrak SATCAT<br/>(71,675 rows, RCS/Owner)"] --> M
    A3["GCAT planet4589.org<br/>(69,999 rows, mass/size)"] --> M
    A4["Opt-in: ESA DISCOS /<br/>Space-Track / SDUP"] -.-> M
    M --> C["data/master_catalog.parquet<br/>(28,809 clean unique objects)"]
    C --> P["src/propagate.py + detect.py<br/>SGP4 float32 + cKDTree + Brent TCA"]
    P --> E["data/events.parquet &<br/>encounters_1m.parquet (1.05M rows)"]
    K["ESA Kelvins 2015-2019 CDMs<br/>(199,082 real CDMs)"] --> T["src/train_cdm.py<br/>6-model lineup + calibration"]
    T --> MD["models/cdm_lineup.pkl &<br/>docs/cdm_model_metrics.json"]
    C --> H["api/main.py (FastAPI)"]
    E --> H
    MD --> H
    H --> UI["dashboard/app.py<br/>4-page Streamlit + 3D Earth"]
```

## Key Features
- **Multi-source data cleaning & mindful join (`src/merge_catalogs.py`):** Joins CelesTrak GP/TLE, CelesTrak SATCAT, and GCAT into **28,809 unique clean objects** (`4` bad-physics rows dropped, `0` final duplicates; `99.2%` COSPAR/Owner, `64.3%` real mass, `64.2%` real diameter, `37.8%` RCS). Logs exact overlap and conflict counts in [docs/data_sources_report.json](docs/data_sources_report.json).
- **Opt-in connectors for login-gated portals (`src/sources/`):** Ready-to-enable connectors for **ESA DISCOS** (`DISCOS_API_TOKEN`), **Space-Track** (`SPACETRACK_USER`/`SPACETRACK_PASSWORD`), and **ESA SDUP** (`data/sdup/` exports). Zero auth bypasses.
- **Fast conjunction screening (`src/propagate.py`, `src/detect.py`):** Chunked `float32` `SatrecArray` propagation (TEME frame, ISS validated at `428.6 km` / `7.658 km/s`), per-timestep `cKDTree.query_pairs`, and bounded Brent optimization for sub-second TCA refinement.
- **Real ESA Kelvins CDM 6-model lineup (`src/train_cdm.py`):** Compares Baseline Pc/rule → Logistic Regression → LightGBM → XGBoost → PyTorch GRU time series → Isotonic calibration on a **strict chronological future split** (never random), with **Outcomes vs Predictions audit** and calibration curves.
- **Simple, non-technical 4-page web app (`dashboard/`):**
  - **🏠 Home — Material List:** Plain-English list showing a balanced mix of **🔴 High** (`≥ 0.01%` or miss `≤ 0.5 km`), **🟡 Watch** (`0.0001%–0.01%` or miss `≤ 5 km`), and **🟢 Safe** objects with collision probabilities, plus an inline **Add Your Own Material** form.
  - **🌍 3D Orbit Map:** Quantized **NASA Blue Marble 3D Earth** with atmosphere glow, exact **TEME → ECEF** rotation showing **what part of Earth** each collision happens above (with dashed ground pin), category checkboxes (incl. custom materials), and **Custom Track ANY 2 Objects Side-by-Side** (supports custom + real objects, up to **7 days / `168 hrs`** local scan in **~0.15 s**).
  - **📊 Model Metrics:** Full 6-model comparison, calibration curve, LightGBM feature importances, outcomes vs. predictions table, accuracy-trap warning, and 1.05M+ scale benchmark.
  - **🔬 Details & Benchmarks:** Multi-source cleaning audit, confirmed historical collisions table, `cKDTree` benchmark chart, and honest limitations.
- **REST API (`api/`):** `/health`, `/conjunctions`, `/risk-ranking`, `/object/{norad_id}`, `/materials`, `POST/DELETE /custom-objects`, `/model-metrics`, `/catalog-search`, `/pair-analysis`.
- **Tests, Docker & CI:** **36/36 passing `pytest` tests** (offline fixture `tests/fixtures/sample.tle`), `Dockerfile`, `docker-compose.yml`, and GitHub Actions CI.

## Real ESA Kelvins CDM Results (199,082 CDMs, 2015–2019)
Evaluated strictly on **2,822 unseen future events** (`3.79%` high-risk rate, 2-day early-warning cutoff; target: final `log10(Pc) >= -6.0`).

| # | Model | ROC-AUC | PR-AUC | Precision@50 | Recall (High-Risk) | Brier Score (↓ better) |
| :-: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | Baseline: Pc / rule ranking | 0.9718 | 0.4948 | 0.4400 | 0.9252 | 0.03791 |
| 2 | Logistic Regression | 0.9367 | 0.3406 | 0.4400 | 0.9252 | 0.09594 |
| 3 | **LightGBM (main)** | 0.9826 | **0.7546** | 0.8000 | 0.7664 | 0.01990 |
| 4 | **XGBoost (comparison)** | **0.9838** | **0.7545** | **0.8600** | 0.8318 | 0.01959 |
| 5 | GRU Time Series (PyTorch) | 0.9681 | 0.5931 | 0.6400 | **0.9439** | 0.05610 |
| 6 | **Calibrated Best (Isotonic)** | 0.9793 | 0.7410 | 0.8000 | 0.9346 | **0.01590** |

- **Outcomes vs. Predictions (2,822 unseen events, 107 truly dangerous):**
  - Safety-first calibrated cutoff: caught **100 / 107** dangerous events (**93.5%**), missed `7`, cleared **2,618 / 2,715** safe events (`97` false alarms).
  - Balanced cutoff (`0.50`): caught **82 / 107** dangerous events (`76.6%`), `52` false alarms.
- **Why Accuracy is NOT used:** A dummy model that always predicts `"Safe"` scores **96.21%** accuracy on this test set while catching **0%** of real collisions.

*(Full metrics: [docs/cdm_model_metrics.json](docs/cdm_model_metrics.json) · Multi-source audit: [docs/data_sources_report.json](docs/data_sources_report.json) · Design log: [docs/decisions.md](docs/decisions.md))*

## Speed & Scale Benchmarks

### Per-Timestep Screening: Brute Force vs. `cKDTree` (15 km threshold, 100% identical pair counts)
| Tracked Objects | Brute Force `O(n²)` | `cKDTree` | Pairs Found | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 7.84 ms | 0.34 ms | 28 | **22.8×** |
| 2,000 | 86.12 ms | 1.26 ms | 33 | **68.3×** |
| 10,000 | 2,144.82 ms | 8.81 ms | 52 | **243.4×** |

![Conjunction Screening Benchmark](docs/benchmark.png)

### 1M+ Row Screening Scale Check (`src/build_1m_dataset.py`)
- Built **1,050,409 real pairwise screening encounters** (`24.79 MB`) in `93.2 s` by propagating all **28,809** real CelesTrak objects (predicting near-miss `≤ 10 km` from geometry alone, excluding `distance_km`).
- LightGBM trained in **8.9 s**: ROC-AUC **`0.9726`**, PR-AUC **`0.9024`**. *(Full report: [docs/scale_1m_metrics.json](docs/scale_1m_metrics.json).)*

## How to Run

### 1. Install
```bash
git clone https://github.com/RaghavChauksey/orbital-collision-detector.git
cd orbital-collision-detector
pip install -r requirements.txt
```

### 2. Build Data & Train Models
```bash
python -m src.build_dataset     # Downloads/caches CelesTrak TLEs & builds events.parquet
python -m src.merge_catalogs    # Joins & deduplicates CelesTrak GP + SATCAT + GCAT
python -m src.train_cdm         # Trains 6-model lineup on ESA Kelvins CDMs
python -m src.build_1m_dataset  # Optional: generates 1.05M+ screening pairs & benchmark
python -m src.benchmark         # Regenerates docs/benchmark.png
```

### 3. Start API & Dashboard (2 terminals)
```bash
# Terminal 1 — FastAPI backend
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — 4-page Streamlit dashboard
streamlit run dashboard/app.py
```
- Dashboard: `http://localhost:8501`
- Interactive API docs: `http://127.0.0.1:8000/docs`

### 4. Docker Compose & Tests
```bash
docker compose up --build
pytest -v --cov=src --cov=api --cov-report=term-missing
```

## Limitations
- **TLE accuracy is km-level:** Public TLEs carry ~1–3+ km position error that grows with epoch age. This is an **educational/portfolio screening tool**, never for operational collision avoidance or spacecraft maneuvers.
- **Real confirmed collisions are extremely rare:** No public dataset of 1,000,000 real satellite collisions exists; the `1.05M+` dataset represents real propagated pairwise screening encounters (`near_miss <= 10 km` vs safe).
- **Anonymized ESA CDMs:** Official ESA Kelvins `event_id`s are anonymized and cannot be directly joined by NORAD ID to CelesTrak's live 3D map.
- **Custom material risk is an approximation:** Uses altitude-shell density and isotropic Gaussian screening without covariance ellipsoids.

## License
MIT License — see [LICENSE](LICENSE).
