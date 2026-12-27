# Architecture & Design Decisions Log

This file tracks key technical decisions, alternatives considered, and rationale across each phase.

## Phase 0 — Repository Setup
- **License:** MIT License chosen for maximum portfolio openness and reuse.
- **Layout:** Separated `src/` (core logic), `api/` (FastAPI service), `dashboard/` (Streamlit UI), `tests/` (pytest + committed sample fixtures), `docs/` (diagrams, charts, decisions), and gitignored `data/` and `models/*.pkl`.
- **Configuration:** Centralized all paths, CelesTrak group URLs, propagation units, and thresholds in `config.py` using `pathlib.Path` for cross-platform compatibility.

## Phase 1 — Data Ingestion & Propagation
- **24-hour TLE cache:** CelesTrak rate-limits repeated requests and publishes updates a few times per day, so raw `.tle` files are cached locally in `data/` and re-downloaded only when older than 24 hours.
- **Coordinate frame:** SGP4 outputs positions and velocities in the **TEME** (True Equator Mean Equinox) frame in **km** and **km/s**. All pairwise distance and relative velocity calculations stay strictly in TEME so frames are never mixed.
- **Memory optimization:** Vectorized propagation uses `sgp4.api.SatrecArray` and casts positions/velocities to `float32` inside time-chunked windows to avoid `float64` memory blowup on 10,000+ objects. (Precision loss of `float32` at LEO ~7,000 km is < 1 meter, far below km-level TLE uncertainty.)
- **Object type tagging:** Objects are classified into `station`, `debris`, `rocket_body`, or `payload` using CelesTrak source group plus standard catalog naming conventions (`DEB`, `R/B`).

## Phase 2 — Conjunction Detection & Benchmark
- **Spatial indexing:** Per-timestep `scipy.spatial.cKDTree.query_pairs(r=threshold)` replaces `O(n^2)` brute force. `query_pairs` natively prevents self-pairs (`i == j`) and duplicate symmetric pairs (`(A, B)` vs `(B, A)`).
- **TCA refinement:** Grid timesteps alone overestimate miss distance when objects pass at ~7–15 km/s. Each candidate pair is re-propagated across a narrow window around the coarse closest step and refined via `scipy.optimize.minimize_scalar` (bounded Brent's method) to compute true sub-second TCA, miss distance, and relative velocity.
- **Deduplication:** Multiple timesteps near the same encounter are merged per object pair (keeping the minimum refined miss distance within a window).

## Phase 3 — ML Dataset & Risk Model
- **Label definition (high-risk event):** Because public TLE catalogs do **not** include covariance matrices required for NASA/ESA operational `Pc` (probability of collision), we define a **physics-based risk proxy**:
  - A physics-informed collision probability approximation (`pc_proxy`) using an isotropic Gaussian position error sphere (`sigma_km = 1.0 + 0.5 * max_tle_age_days`, capped sensibly), combined with hard-body radius `R_hb = 0.02 km` (20 m combined).
  - An event is labeled `high_risk = 1` if `miss_distance_km <= 5.0` **or** `pc_proxy` falls in the upper risk regime (`pc_proxy >= 1e-6`). We explicitly document this as a **proxy label**, not operational maneuver-grade `Pc`.
- **Avoiding label leakage:** Because the label uses miss distance and TLE age via the exact formula if fed directly, the ML models are trained on a **realistic early-warning feature set** (excluding raw `pc_proxy`, exact refined `miss_distance_km`? We explicitly evaluate two cleanly separated feature sets or keep `miss_distance_km` clearly flagged: actually for ranking conjunctions from physical/orbital geometry and coarse screening, using `miss_distance_km` directly to predict a threshold on `miss_distance_km` would be trivial leakage! Therefore, the model predicts `is_high_risk` using **noised/pre-refinement screening observables + orbital & catalog context**: `coarse_miss_km`, `relative_speed_km_s`, `alt_a_km`, `alt_b_km`, `alt_diff_km`, `ecc_a`, `ecc_b`, `inc_a_deg`, `inc_b_deg`, `inc_diff_deg`, `mean_motion_diff`, `tle_age_a_days`, `tle_age_b_days`, `is_debris_pair`, `type_a_enc`, `type_b_enc`, `crossing_angle_deg`). Wait: this gives a genuinely meaningful, leak-free ML task — predicting whether a **coarse grid alert** turns out to be a **refined high-risk close approach**!
- **Validation split:** Strict **time-based split** (earlier time windows for training, later time windows for testing) — never a random split — to mirror real operational forecasting.
- **Metrics:** Because high-risk conjunctions are imbalanced, we track **ROC-AUC**, **Precision@K**, and **Recall on high-risk events**, never raw accuracy alone.

## Phase 4 — API Design
- **Startup loading:** Model artifact, events DataFrame, and catalog are loaded once inside FastAPI's `lifespan` handler (never per request).
- **Validation & pagination:** All query parameters use FastAPI/Pydantic bounds (`min_risk`, `top_k`, `limit`, `offset`) to prevent unpaginated oversized responses.
- **Graceful fallback:** If `data/events.parquet` is missing (e.g., fresh clone or CI), the API can read a configured path or return clean empty results without crashing health checks.

## Phase 5 — Dashboard UI
- **Caching:** Streamlit uses `@st.cache_data` (with TTL) for API calls so sidebar widget interactions feel instant and do not hammer the backend.
- **3D rendering limits:** Orbit tracks and background catalog points are capped/subsampled in Plotly WebGL so the 3D globe remains responsive in the browser.

## Phase 6 — Quality & Containerization
- **Offline CI:** `tests/fixtures/sample.tle` holds a small committed subset of TLEs so `pytest` runs deterministically in GitHub Actions without network access or gitignored `data/`.
- **Multi-service Compose:** `docker-compose.yml` runs both `api` (FastAPI/uvicorn) and `dashboard` (Streamlit) on one shared network with one command.

## Phase 8 — Non-Technical Multi-Page UI & Upgraded ML Lineup
- **Plain-English Home Screen:** Simplified the landing page to show only the Material List (Name, Type, Height, Speed, Path, Collision Probability, Risk Level) plus an inline "Add Custom Material" form backed by `POST /custom-objects` and `GET /materials`. Moved the 3D globe, metrics, and benchmarks to dedicated sidebar pages.
- **Recommended Model Lineup (`src/train_cdm.py`):** Compares (1) Baseline Pc/rule ranking, (2) Logistic Regression, (3) LightGBM (main model with `scale_pos_weight`), (4) PyTorch GRU time-series model, and (5) Isotonic vs. Platt calibration on a strict chronological split. Never uses raw accuracy as a headline score on imbalanced collision data; reports ROC-AUC, PR-AUC, Precision@50, Recall, Brier score, and calibration curves.
- **ESA Kelvins CDM Ready:** Built directly around the official ESA Kelvins Collision Avoidance dataset (`DOI: 10.5281/zenodo.4463683`) with a 2-day early-warning cutoff and event-grouped chronological split. Runs on real CelesTrak events when `train_data.csv` is not yet downloaded, clearly badging the active data source in both JSON metrics and UI.

## Phase 9 — Real ESA Kelvins Training & Multi-Source Catalog Reconciliation
- **Real ESA Kelvins Full Raw CDM Archive (2015–2019):** Completed download and trained the full 6-model lineup on **199,082 real operational CDMs** (**14,109** events; train=8,465, val=2,822, test=2,822; 3.79% high-risk rate). On the held-out future split, **LightGBM** achieved PR-AUC **0.7546** (`0.4948` baseline), **XGBoost** achieved **0.7545** PR-AUC / **0.8600** P@50, **PyTorch GRU** (`LayerNorm` + `GELU` + `CosineAnnealingLR`) improved to **0.5931** PR-AUC, and **Isotonic calibration** achieved Brier score **0.01590** (`0.03791` baseline) catching **100/107** dangerous events at safety-first threshold. Logistic Regression scored below the physics baseline (`0.3406` PR-AUC), confirming nonlinear covariance interactions matter.
- **1.05M+ Real Screening Scale Test (`src/build_1m_dataset.py`):** Propagated all 28,809 real CelesTrak objects to build **1,050,409 real pairwise screening encounters** (no fake crashes). LightGBM trained in **8.9 s** (ROC-AUC `0.9726`, PR-AUC `0.9024`, excluding `distance_km`).
- **Multi-Source Join & Deduplication (`src/merge_catalogs.py`):** Mindfully joined **CelesTrak GP/TLE** (28,813 objects), **CelesTrak SATCAT** (COSPAR ID, owner, RCS), and **GCAT / planet4589.org** (mass, diameter, shape) into **28,809 unique clean objects** (`4` bad-physics rows dropped, `0` duplicate NORAD IDs). Reconciled `45` GP-vs-SATCAT type disagreements and logged `1,646` historical-vs-current inclination differences (`> 1°`) vs GCAT.
- **Stale-Cache Fallback (`src/ingest.py`):** Falls back to existing cached `.tle` files when CelesTrak temporarily rate-limits (`403`) refreshes so valid satellites are never silently dropped.
- **Sanctioned Gated Connectors (`src/sources/`):** Added clean opt-in connectors for **ESA DISCOS** (`DISCOS_API_TOKEN`), **Space-Track** (`SPACETRACK_USER`/`SPACETRACK_PASSWORD`), and **ESA SDUP** (`data/sdup/` local exports). None bypass authentication; each reports honest status in `docs/data_sources_report.json` and the UI.

## Phase 10 — Realistic 3D Globe, Ground-Track Regions & Custom Material Controls
- **TEME → ECEF Alignment (`src/geo.py`):** Rotates orbital coordinates by Greenwich Mean Sidereal Time (GMST, Vallado formula) at each event's exact TCA so the NASA Blue Marble texture (`dashboard/assets/earth_texture.jpg`, 256-color adaptive palette) matches the true country/ocean directly underneath.
- **Custom 2-Object Live Tracker (`/catalog-search`, `/pair-analysis`):** Allows searching and propagating any 2 of the 28,813 tracked objects live over up to 7 days even when absent from the pre-computed close-calls table.
- **Custom Material Focus Modes (`src/custom_viz.py`, `dashboard/views/home.py`):** Lets non-technical users toggle between viewing all objects, only custom materials, only their 3D orbit rings, or only their collision statistics and closest real catalog neighbors.

## Phase 12 — Leakage Audit, Operating-Point Honesty, Speed-Stratified Screening & 5-Run Benchmark
- **TLE Pair Leakage Caught & Fixed (`src/features.py`, `src/model.py`):** Under the old chronological split on `events.parquet`, **`136/693` (`19.6%`)** test pairs and **`203/800` (`25.4%`)** test rows recurred in train! Switched to strict `pair_grouped_split` (`0` overlap) and reframed the TLE model explicitly as a *learned pre-filter experiment* (since Brent computes miss distance exactly and high positive rate sets a high PR-AUC floor).
- **Matched-Recall False Alarms & Calibration Sensitivity (`src/bootstrap_eval.py`):** Split `baseline_pc_raw` vs `baseline_pc_platt` JSON keys and documented the validation-prevalence threshold rule (`max(0.05, round(val_prevalence, 4))`). Added false alarms at matched recall (`80/90/95%`): LightGBM/XGBoost cut FP from `78 → 51–55` at `80%` recall (`67–71` vs `85` at `90%`). Platt calibration sensitivity check exposed Isotonic step-tie blowup at `95%` recall (`284` vs `134` FP) on only `101` validation positives.
- **Catalog-Derived `v_rel_max` & Speed-Stratified Audit (`config.py`, `docs/screening_sensitivity.json`):** Computed top-2 theoretical perigee speeds across all `28,809` objects (`10.505 + 10.404 = 20.909 km/s`; instantaneous max `MOLNIYA 1-52` + `CZ-3B R/B` = `20.214 km/s`), raising `MAX_REL_SPEED_KM_S` to **`21.0 km/s`** (`r = 67.5 km` at `5 s`). Non-circular `1.0 s` Brent-refined audit (`575` encounters) showed old `60 s / 15 km` achieved `84.2%` slow (`<2 km/s`) vs **`2.4%` fast (`>10 km/s`)**, explaining the earlier `18.8% → 72.2%` slice shift; new `5 s / 67.5 km` hit **`575/575` (`100.0%`, Wilson 95% `[99.3%, 100.0%]`)** across every speed bin.
- **5-Repeat Production Benchmark (`src/benchmark.py`):** Median of 5 runs with IQR + hardware (`8 logical CPUs`, Python `3.14.7`) confirmed **`247.4×`** at `15 km` (showing earlier `327.3×` was variance) and **`122.9×`** at production **`67.5 km`** (`530` pairs, `N=10,000`).
- **1.05M Scale Test Label:** Explicitly labeled `docs/scale_1m_metrics.json` as a throughput scale test only (repeating pairs across timesteps).
