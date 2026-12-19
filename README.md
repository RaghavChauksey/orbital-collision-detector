# Orbital Collision Risk Detector

[![CI](https://github.com/RaghavChauksey/orbital-collision-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/RaghavChauksey/orbital-collision-detector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end orbital conjunction detection and collision-risk ranking system built on real **CelesTrak TLE** catalogs (`sgp4` + `cKDTree`), ranked by a **leak-free ML risk model** (XGBoost vs. Logistic Regression vs. rule-based baseline), served via **FastAPI**, and visualized on an interactive **3D Streamlit + Plotly** globe.

> **Live Demo:** [FILL: add deployed Render or Hugging Face Spaces URL]

![Orbital Collision Risk Detector Demo](docs/demo.gif)

## Problem
Low Earth Orbit (LEO) contains tens of thousands of active satellites, stations, rocket bodies, and debris fragments traveling at ~7–8 km/s. Naive all-pairs screening scales as `O(n²)` per timestep and misses true closest approaches between discrete grid points. This project builds a fast, memory-bounded conjunction screening pipeline, refines sub-second Time of Closest Approach (TCA), and ranks candidate alerts using machine learning evaluated on future time windows.

## Architecture

```mermaid
flowchart LR
    A["CelesTrak TLE Feeds<br/>(24h local cache)"] --> B["src/ingest.py<br/>Parse & tag catalog"]
    B --> C["src/propagate.py<br/>SatrecArray (TEME, float32, chunked)"]
    C --> D["src/detect.py<br/>cKDTree + Brent TCA refinement"]
    D --> E["data/events.parquet<br/>(gitignored)"]
    E --> F["src/features.py & src/model.py<br/>Time-split XGBoost vs baselines"]
    F --> G["models/risk_model.pkl<br/>(gitignored)"]
    E --> H["api/main.py<br/>FastAPI (lifespan load)"]
    G --> H
    H --> I["dashboard/app.py<br/>Streamlit + 3D Plotly Globe"]
```

## Key Features
- **TLE ingestion & caching:** Downloads `stations`, `active`, `cosmos-2251-debris`, and `iridium-33-debris` from CelesTrak with a 24-hour local cache and automatic object classification (`station`, `payload`, `rocket_body`, `debris`).
- **Validated SGP4 propagation:** Propagates in the **TEME** frame (km, km/s) with single-object ISS validation (`428.6 km` altitude, `7.658 km/s` speed on latest run) and chunked `float32` `SatrecArray` batching.
- **Fast conjunction screening:** Per-timestep `scipy.spatial.cKDTree.query_pairs` (eliminates self-pairs and `(A, B)`/`(B, A)` duplicates), followed by bounded Brent scalar optimization (`scipy.optimize.minimize_scalar`) for sub-second TCA refinement, miss distance, relative velocity, and crossing angle.
- **Leak-free ML risk ranking:** Predicts whether a coarse screening alert refines to a high-risk encounter (`≤ 5 km`) using pre-refinement observables and orbital geometry only (excluding refined `miss_distance_km` and `pc_proxy`), evaluated with a **strict chronological future time split**.
- **REST API:** FastAPI service with Pydantic v2 schemas, startup loading, filtering, pagination, and propagated orbit tracks (`/health`, `/conjunctions`, `/risk-ranking`, `/object/{norad_id}`).
- **Interactive 3D dashboard:** Streamlit + Plotly globe colored by ML risk score, sidebar filters, sortable table with row-click orbit highlighting, and event detail panel.
- **Tests, Docker & CI:** 23 passing `pytest` tests backed by an offline committed fixture (`tests/fixtures/sample.tle`), `Dockerfile` + `docker-compose.yml`, and GitHub Actions CI.

## Benchmark Results (Brute Force vs. `cKDTree`)
Measured per timestep on the real CelesTrak catalog (**16,440 objects**, 15 km screening threshold, 3 repeats; **100% identical pair counts** between brute force and `cKDTree`):

| Tracked Objects | Brute Force `O(n²)` | `cKDTree` | Pairs Found | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 7.84 ms | 0.34 ms | 28 | **22.8×** |
| 2,000 | 86.12 ms | 1.26 ms | 33 | **68.3×** |
| 10,000 | 2,144.82 ms | 8.81 ms | 52 | **243.4×** |

![Conjunction Screening Benchmark](docs/benchmark.png)

## ML Risk Model Results (Time-Based Split)
Trained on **2,400** earlier events (`30.9%` high-risk) and evaluated on **800** future held-out events (`30.1%` high-risk) across **8 consecutive 1.5-hour windows** (3,200 total refined encounters generated in 21.7 s).

| Model | ROC-AUC | PR-AUC | Precision@20 | Precision@50 | Recall (High-Risk) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Rule-based baseline (`1 / (1 + coarse_miss)`) | 0.8980 | 0.8793 | 1.0000 | 1.0000 | 0.6432 |
| Logistic Regression (balanced weights) | 0.9535 | 0.9156 | 1.0000 | 1.0000 | 0.8465 |
| **XGBoost (selected, `scale_pos_weight`)** | **0.9655** | **0.9384** | **1.0000** | **1.0000** | **0.8755** |

Top XGBoost features by importance: `alt_diff_km` (0.412), `coarse_miss_km` (0.141), `type_a_enc` (0.050), `relative_velocity_km_s` (0.042), `crossing_angle_deg` (0.040), `is_debris_pair` (0.039).

*(Full metrics saved in [docs/model_metrics.json](docs/model_metrics.json); design decisions documented in [docs/decisions.md](docs/decisions.md).)*

## How to Run

### 1. Local Setup
```bash
git clone https://github.com/RaghavChauksey/orbital-collision-detector.git
cd orbital-collision-detector
pip install -r requirements.txt
```

### 2. Build Real Data, Benchmark & Train Model
```bash
python -m src.build_dataset   # Downloads/caches CelesTrak TLEs & builds data/events.parquet
python -m src.benchmark       # Regenerates docs/benchmark.png & docs/benchmark_results.json
python -m src.model           # Trains & evaluates models, saves models/risk_model.pkl
python -m src.make_demo_gif   # Regenerates docs/demo.gif
```

### 3. Start API & Dashboard
```bash
# Terminal 1 — FastAPI backend
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Streamlit 3D dashboard
streamlit run dashboard/app.py
```
- API docs: `http://127.0.0.1:8000/docs`
- Dashboard: `http://127.0.0.1:8501`

### 4. Run with Docker Compose
```bash
docker compose up --build
```

### 5. Run Tests (Offline)
```bash
pytest -v --cov=src --cov=api --cov-report=term-missing
```

## API Endpoints
- `GET /health` — Service status, loaded model name, catalog and event counts
- `GET /conjunctions` — Filterable, paginated events (`min_risk`, `max_distance_km`, `start_time`, `end_time`, `object_type`, `limit`, `offset`)
- `GET /risk-ranking?top_k=20` — Top-k highest-risk conjunctions
- `GET /object/{norad_id}?include_orbit=true` — Catalog metadata, conjunction history, and propagated TEME orbit track

## Limitations
- **TLE accuracy is km-level:** Public Two-Line Elements carry ~1–3+ km position error that grows rapidly with epoch age; this tool is **not** suitable for operational collision avoidance or maneuver planning.
- **No covariance data:** Public TLE catalogs omit position/velocity covariance matrices required for NASA/ESA operational `Pc`. The reported `pc_proxy` is an isotropic Gaussian sphere approximation for educational ranking only.
- **Discrete screening grid:** Fast-crossing encounters could be missed between 60-second coarse timesteps if the screening threshold is set too tight.
- **Catalog scope:** Default ingestion tracks `stations`, `active`, `cosmos-2251-debris`, and `iridium-33-debris` (16,440 objects) rather than the full classified/SSN catalog.

## License
MIT License — see [LICENSE](LICENSE).
