# Orbital Collision Risk Detector

[![CI](https://github.com/RaghavChauksey/orbital-collision-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/RaghavChauksey/orbital-collision-detector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![Tests](https://img.shields.io/badge/pytest-37%20passed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

> **Live Demo:** [https://orbital-risk-app.onrender.com](https://orbital-risk-app.onrender.com) *(Render free tier — first load may take ~30–60 s to wake up)* · [Quickstart & Deploy →](#quickstart--deploy-free)

![Orbital Collision Risk Detector Demo](docs/demo.gif)

---

### **28,809** clean live objects &nbsp;|&nbsp; **123×** faster per-timestep query (`67.5 km` prod) &nbsp;|&nbsp; **~30% fewer false alarms** at 80% recall (`55 vs 78`, paired CI `[-46, -7]`)

---

## Problem
Over 28,000 tracked satellites, rocket bodies, and debris fragments orbit Earth at ~7–10 km/s. Naive `O(n²)` pairwise screening is too slow, and coarse snapshots miss fast crossings between timesteps. This system screens multi-source public catalogs using a velocity-aware `cKDTree` + sub-second Brent TCA refinement, ranks risk with calibrated ML trained on **199,082 real ESA Conjunction Data Messages (CDMs)**, and visualizes live close approaches on a realistic **3D Blue Marble Earth** web app.

## Architecture

```mermaid
flowchart LR
    A["CelesTrak GP/TLE<br/>SATCAT · GCAT"] --> B["merge_catalogs.py<br/>28,809 clean unique objects"]
    B --> C["sgp4 float32 + cKDTree<br/>5s / 67.5km + Brent TCA"]
    K["ESA Kelvins 2015-2019<br/>199,082 real CDMs"] --> M["train_cdm.py<br/>LightGBM · XGBoost · GRU · Platt"]
    C --> API["FastAPI Backend"]
    M --> API
    API --> UI["4-Page Streamlit +<br/>3D Blue Marble Plotly UI"]
```

## Resume / CV Bullets (All Measured, Statistically Audited)
- Screened **28,809** deduplicated live orbital objects (CelesTrak GP, SATCAT, GCAT) using `cKDTree` with a catalog-derived velocity-aware radius (`5 s / 67.5 km`, `v_rel_max = 21.0 km/s`); achieved **123× faster per-timestep query** at production `67.5 km` (**247×** at `15 km`, median of 5 runs, `N=10,000`) and lifted **fast-crossing (`>10 km/s`) recall from `2.4%` to `100%`** (no misses in `575` encounters vs. independent `1.0 s` Brent-refined truth; 95% Wilson lower bound `99.3%`).
- Trained and Platt-calibrated LightGBM/XGBoost/GRU models on **199,082 real ESA 2015–2019 CDMs** (strict chronological split, `n=2,822` future test events), boosting **PR-AUC from `0.49` → `0.75`** (`+0.249`, 95% CI `[+0.148, +0.344]`), **P@50 from `0.44` → `0.80–0.86`**, and cutting **false alarms by ~30% at 80% recall (`55 vs 78`, paired CI `[-46, -7]`)** — indistinguishable from baseline at `90%+` recall (Platt Brier `0.0245 → 0.0163`).
- Shipped a single-container FastAPI + 4-page Streamlit/Plotly 3D Earth app (`3.23 MB` tracked `app_data/` bundle with portable JSON XGBoost, fail-loud `/health`, **37/37 offline `pytest` tests**, Docker smoke check in GitHub Actions CI on Python 3.11) with live 7-day pair analysis (`10 s` step, **261.1 ms**).

## Key Results

### ESA Kelvins Real CDM Archive (`199,082` CDMs, `14,109` events, future test `n=2,822`, `107` positives = `3.79%`)
| Model | ROC-AUC | PR-AUC | P@50 | Recall (thr) · Wilson 95% CI | Brier (↓) |
| :--- | ---: | ---: | ---: | :---: | ---: |
| `baseline_pc_raw` (`10**risk ≥ 1e-6`) | 0.9718 | 0.4948 | 0.4400 | `99/107` `92.5%` `[85.9%, 96.2%]` | *0.03791 (scale bug)* |
| `baseline_pc_platt` (fair 1D Platt) | 0.9718 | 0.4948 | 0.4400 | `105/107` `98.1%` (`0.05`) `[93.4%, 99.5%]` | 0.02454 |
| Logistic Regression | 0.9367 | 0.3406 | 0.4400 | `99/107` `92.5%` (`0.50`) `[85.9%, 96.2%]` | 0.09594 |
| **LightGBM** | 0.9826 | **0.7546** | 0.8000 | `82/107` `76.6%` (`0.50`) `[67.8%, 83.6%]` | 0.01990 |
| **XGBoost** | **0.9838** | **0.7545** | **0.8600** | `89/107` `83.2%` (`0.50`) `[75.0%, 89.1%]` | 0.01959 |
| GRU (PyTorch) | 0.9681 | 0.5931 | 0.6400 | `101/107` `94.4%` (`0.50`) `[88.3%, 97.4%]` | 0.05610 |
| **Calibrated LightGBM (Platt — headline)** | 0.9826 | **0.7546** | 0.8000 | `100/107` `93.5%` (`0.05`) `[87.1%, 96.8%]` | **0.01630** |
| Calibrated LightGBM (Isotonic — check) | 0.9793 | 0.7410 | 0.8000 | `100/107` `93.5%` (`0.05`) `[87.1%, 96.8%]` | 0.01590 |

*Headline calibrator picked strictly on **validation data** (`n_val_pos=101`, no test peeking):* Isotonic collapses `2,810` unique validation scores into just **`17` flat step levels** (creating ranking ties), while **Platt** preserves **`2,190` smooth strictly monotonic values** with virtually identical validation Brier (`0.01352` vs `0.01267`). Threshold `0.05` comes from validation rule `max(0.05, round(val_prevalence, 4))`.

### False Alarms at Matched Recall (`1,000×` Paired Bootstrap 95% CI, `n=2,715` safe events)
| Model | FP @ 80% Recall | ΔFP vs Baseline @ 80% | FP @ 90% (ΔFP) | FP @ 95% (ΔFP) |
| :--- | :---: | :---: | :---: | :---: |
| `baseline_pc_raw` | `78` | — | `85` (—) | `139` (—) |
| **LightGBM / Platt-cal.** | **`55`** | **`-23` `[-46, -7]` ✅** | `71` (`-14` `[-40, +9]` n.s.) | `134` (`-5` `[-281, +206]` n.s.) |
| **XGBoost** | **`51`** | **`-27` `[-44, -8]` ✅** | `67` (`-18` `[-46, +24]` n.s.) | `117` (`-22` `[-291, +319]` n.s.) |
| Isotonic-cal. | `55` | `-23` `[-37, -3]` ✅ | `81` (`-4` `[-34, +139]` n.s.) | `284` (`+145` `[-221, +342]` n.s.) |

**Bottom line:** About **30% fewer false alarms at 80% recall** (`55 vs 78`, significant under paired bootstrap), and **statistically indistinguishable at `90%+` recall**. At the raw `1e-6` cutoff, baseline catches `99/107` (`87` FP) vs Platt LightGBM `100/107` (`99` FP) — the real ML advantage is **ranking (`P@50`, PR-AUC, FP@80%) and calibration (Brier)**.

### Speed-Stratified Non-Circular Screening Audit (`1.0 s` Brent-refined GT, `575` encounters)
Derived `v_rel_max = 21.0 km/s` directly from the `28,809`-object catalog (top-2 theoretical perigee speeds sum to `20.909 km/s`; instantaneous max = `MOLNIYA 1-52` + `CZ-3B R/B` = `20.214 km/s`).

| Step | Radius | Candidates | Found / 575 | Wilson 95% CI | Slow `<2 km/s` | Mod `2–10` | Fast `>10 km/s` |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `60 s` *(old)* | `15.0 km` | 74 | `74 / 575` (`12.9%`) | `[10.4%, 15.9%]` | `84.2%` | `7.5%` | **`2.4%`** |
| `60 s` *(old)* | `20.0 km` | 112 | `86 / 575` (`15.0%`) | `[12.3%, 18.1%]` | `86.0%` | `10.2%` | **`4.0%`** |
| `15 s` | `60.0 km` | 4,127 | `473 / 575` (`82.3%`) | `[78.9%, 85.2%]` | `100.0%` | `95.8%` | `64.0%` |
| **`5 s` *(default)*** | **`67.5 km`** | **7,144** | **`575 / 575` (no misses)** | **`[99.3%, 100.0%]`** | **`100.0%`** | **`100.0%`** | **`100.0%`** |

### Per-Timestep Query Benchmark (Median of 5 Runs, `8 logical CPUs`, Python `3.14.7`)
| Radius | `N` | Brute Force Med (IQR) | `cKDTree` Med (IQR) | Pairs | Speedup |
| :--- | ---: | :---: | :---: | ---: | ---: |
| **`67.5 km` (prod)** | 500 | `8.44 ms` (`8.3–8.6`) | `0.40 ms` (`0.4–0.4`) | 33 | **21×** |
| **`67.5 km` (prod)** | 2,000 | `97.74 ms` (`94.0–139.2`) | `2.28 ms` (`2.0–2.5`) | 78 | **43×** |
| **`67.5 km` (prod)** | 10,000 | `3,165.50 ms` (`3,051–3,261`) | `25.77 ms` (`19.5–25.8`) | 530 | **123×** |
| `15.0 km` (ref.) | 10,000 | `2,389.47 ms` (`2,368–3,006`) | `9.66 ms` (`9.4–9.8`) | 52 | **247×** |

![Conjunction Screening Benchmark](docs/benchmark.png)

*(Scale test only: `src/build_1m_dataset.py` generated `1,050,409` repeating-pair rows in `93.2 s`; LightGBM trained in `8.9 s` — throughput test only, not a generalization benchmark.)*

## Design Decisions
- **Two-model separation:** Public TLEs lack covariances, so the **live 3D map** displays physics `pc_proxy` plus a *learned pre-filter experiment* (`TLE Screening XGBoost`, strict **pair-grouped split**, `0` overlap — fixed after auditing `203/800` / `25.4%` leaked rows under a chronological split). **Model Metrics** evaluates real anonymized **ESA Kelvins CDMs**.
- **Runtime bundle (`app_data/`, `3.23 MB`):** Generated by `scripts/make_app_bundle.py` with runtime-only `catalog.parquet`, `events.parquet`, portable **JSON XGBoost** (`risk_model.json`, no pickle), and `snapshot_meta.json`. The UI shows the snapshot date and warns when TLE age exceeds `7 days`.
- **Multi-source integrity:** Joined CelesTrak GP/TLE (`28,809`), SATCAT (`71,675` raw), and GCAT (`69,999` raw). Opt-in connectors exist for ESA DISCOS, Space-Track, and ESA SDUP (`src/sources/`, `.env.example`, `data/sdup/`).

## Quickstart & Deploy Free
```bash
git clone https://github.com/RaghavChauksey/orbital-collision-detector.git
cd orbital-collision-detector
pip install -r requirements-deploy.txt

# Single-container local run (serves UI on http://localhost:7860)
docker build -t orbital-risk-app .
docker run -p 7860:7860 orbital-risk-app
```
- **Local dev (2 terminals):** `DATA_DIR=app_data uvicorn api.main:app --port 8000` and `streamlit run dashboard/app.py` (`http://localhost:8501`).
- **Tests:** `pytest -v` (**37/37 passed**).
- **Live host (Render free tier):** Deployed as a single Docker service via [render.yaml](render.yaml) (probing Streamlit's `/_stcore/health` publicly while `start.sh` checks FastAPI's `/health` internally on `127.0.0.1:8000`). Sleeps after 15 min idle (~30–60 s cold start).
- **Alternative:** Hugging Face Docker Spaces also works with the same `Dockerfile` (requires HF PRO, $9/mo).

## Limitations & License
- Public TLE accuracy is **km-level** and degrades past ~7–14 days (`pair-analysis` capped at **7 days / 168 hrs**, `261.1 ms` at `10 s` step). Not for operational maneuver planning.
- **MIT License** — see [LICENSE](LICENSE).
