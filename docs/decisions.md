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
