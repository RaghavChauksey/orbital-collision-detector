# Orbital Collision Risk Detector

[![CI](https://github.com/RaghavChauksey/orbital-collision-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/RaghavChauksey/orbital-collision-detector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![Tests](https://img.shields.io/badge/pytest-36%20passed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

> **Live Demo:** `[FILL: deploy with render.yaml or Hugging Face Spaces]` · [Deploy on Render →](#deploy-free) · [Full Technical Log →](docs/CHANGELOG_2026-12-20.md)

![Orbital Collision Risk Detector Demo](docs/demo.gif)

---

### **28,809** clean live objects &nbsp;|&nbsp; **243.4×** faster with `cKDTree` &nbsp;|&nbsp; **0.75 vs 0.49** PR-AUC (**93.5%** dangerous events caught)

---

## Problem
Over 28,000 tracked satellites, rocket bodies, and debris fragments orbit Earth at ~7–8 km/s. Checking every pair with `O(n²)` brute force is too slow for operational screening, while simple physics thresholds generate heavy false-alarm fatigue on rare high-risk encounters. This system screens multi-source public catalogs using `cKDTree` + sub-second TCA refinement, ranks risk with calibrated ML trained on **199,082 real ESA Conjunction Data Messages (CDMs)**, and visualizes live close approaches on a realistic **3D Blue Marble Earth** web app.

## Architecture

```mermaid
flowchart LR
    A["CelesTrak GP/TLE<br/>SATCAT · GCAT"] --> B["merge_catalogs.py<br/>28,809 clean unique objects"]
    B --> C["sgp4 float32 + cKDTree<br/>+ Brent TCA refinement"]
    K["ESA Kelvins 2015-2019<br/>199,082 real CDMs"] --> M["train_cdm.py<br/>LightGBM · XGBoost · GRU · Calibration"]
    C --> API["FastAPI Backend"]
    M --> API
    API --> UI["4-Page Streamlit +<br/>3D Blue Marble Plotly UI"]
```

## Resume / CV Bullets (All Measured)
- Screened **28,809** deduplicated live orbital objects (joined across CelesTrak GP, SATCAT, and GCAT); replaced `O(n²)` pairwise checks with `cKDTree`, achieving a **243.4× speedup** (`2,145 ms → 8.8 ms` at 10,000 objects) with identical pair counts.
- Trained and calibrated LightGBM/XGBoost/GRU models on **199,082 real ESA 2015–2019 CDMs** using a strict chronological split, boosting **PR-AUC from 0.49 → 0.75** and **Precision@50 from 0.44 → 0.86**, catching **100/107 (93.5%)** dangerous events on unseen future data (Brier `0.0379 → 0.0159`).
- Shipped a tested FastAPI + 4-page Streamlit/Plotly 3D Earth application (**36/36 offline `pytest` tests**, Docker Compose, GitHub Actions CI on Python 3.11) with live 7-day pair analysis (**153.8 ms**) and ground-track collision region mapping.

## Key Results

### ESA Kelvins Real CDM Archive (`199,082` CDMs, `14,109` events, future test split `n=2,822`, `3.79%` high-risk)
| Model | ROC-AUC | PR-AUC | P@50 | Recall | Brier (↓) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. Baseline: Physics `Pc` rule | 0.9718 | 0.4948 | 0.4400 | 0.9252 | 0.03791 |
| 2. Logistic Regression | 0.9367 | 0.3406 | 0.4400 | 0.9252 | 0.09594 |
| 3. **LightGBM (main)** | 0.9826 | **0.7546** | 0.8000 | 0.7664 | 0.01990 |
| 4. **XGBoost (comparison)** | **0.9838** | **0.7545** | **0.8600** | 0.8318 | 0.01959 |
| 5. GRU Time Series (PyTorch) | 0.9681 | 0.5931 | 0.6400 | **0.9439** | 0.05610 |
| 6. **Calibrated Best (Isotonic)** | 0.9793 | 0.7410 | 0.8000 | 0.9346 | **0.01590** |

*Why not Accuracy? Always predicting `"Safe"` scores **96.21%** accuracy while catching **0%** of dangerous events.*

### Speed Benchmark (`cKDTree` vs. Brute Force, 15 km threshold)
| Objects | Brute Force | `cKDTree` | Speedup |
| ---: | ---: | ---: | ---: |
| 500 | 7.84 ms | 0.34 ms | **22.8×** |
| 2,000 | 86.12 ms | 1.26 ms | **68.3×** |
| 10,000 | 2,144.82 ms | 8.81 ms | **243.4×** |

![Conjunction Screening Benchmark](docs/benchmark.png)

*(Scale check: also generated **1,050,409** real CelesTrak pairwise screening encounters — LightGBM trained in **8.9 s**, ROC-AUC `0.9726`, PR-AUC `0.9024`.)*

## Design Decisions & Interview Notes
- **Why two models?** Public CelesTrak TLEs omit covariance matrices, so the **live 3D map** uses a *TLE screening XGBoost* (predicts whether a coarse pass refines to `≤ 5 km` — **screening accuracy**, not collision prediction), while **Model Metrics** evaluates *collision-probability models* on real anonymized **ESA Kelvins CDMs** (with covariances).
- **Precision vs. Recall trade-off:** The physics `Pc` baseline achieves high recall (`0.925`), but only `0.44` Precision@50 (heavy false-alarm fatigue). Choosing a calibrated safety-first cutoff keeps **`0.935` recall** (`100/107` caught) while doubling alert precision (**`0.80–0.86` P@50**) and cutting Brier error by 2.4×.
- **Why GRU underperformed trees:** On `8,465` training events (~`265` positives), regularized gradient-boosted trees naturally beat sequence neural nets (`0.593` vs `0.755` PR-AUC). GRU is retained as an honest benchmark comparison.
- **Multi-source data integrity:** Joined CelesTrak GP/TLE (`28,809`), SATCAT (`71,675` raw), and GCAT (`69,999` raw); logged `45` type conflicts and `1,646` inclination diffs (`>1°`) in [data_sources_report.json](docs/data_sources_report.json). Optional opt-in connectors exist for ESA DISCOS, Space-Track, and ESA SDUP (`src/sources/`).

## Quickstart
```bash
git clone https://github.com/RaghavChauksey/orbital-collision-detector.git
cd orbital-collision-detector
pip install -r requirements.txt

# Terminal 1 — FastAPI backend
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — 4-page Streamlit dashboard (http://localhost:8501)
streamlit run dashboard/app.py
```
- **Docker:** `docker compose up --build`
- **Tests:** `pytest -v --cov=src --cov=api`
- **Rebuild data & models:** `python -m src.build_dataset && python -m src.merge_catalogs && python -m src.train_cdm`

## Deploy Free
- **Render (Blueprint ready):** Connect this repo on [render.com](https://render.com) → **New Blueprint** → uses [render.yaml](render.yaml) to deploy both FastAPI and Streamlit.
- **Hugging Face Spaces:** Create a Docker Space using [Dockerfile](Dockerfile) (set `API_BASE_URL` if split across two services).
- *(Once live, replace `[FILL: ...]` at the top of this README.)*

## Limitations
- Public TLE accuracy is **km-level** and degrades past ~7–14 days (live pair analysis is intentionally capped at **7 days / 168 hrs**, completing in `153.8 ms`).
- Not for operational collision avoidance or maneuver planning.

## Documentation & License
- [docs/CHANGELOG_2026-12-20.md](docs/CHANGELOG_2026-12-20.md) · [docs/decisions.md](docs/decisions.md) · [docs/cdm_model_metrics.json](docs/cdm_model_metrics.json) · [docs/data_sources_report.json](docs/data_sources_report.json) · [docs/scale_1m_metrics.json](docs/scale_1m_metrics.json)
- **MIT License** — see [LICENSE](LICENSE).
