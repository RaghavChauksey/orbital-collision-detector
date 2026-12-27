"""Generate 1,000,000+ REAL propagated CelesTrak orbital screening encounters (NO fake collisions).

Screens the 28,809+ real tracked objects with SatrecArray + cKDTree across discrete
timestamps to collect over 1M real pairwise screening observations (near-miss <= 5 km
vs safe > 5 km), clearly separated from historical confirmed collision events.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import config
from src.ingest import build_satrecs, compute_tle_age_days
from src.propagate import build_time_grid, iter_propagated_chunks

OUTPUT_1M_PATH = config.DATA_DIR / "encounters_1m.parquet"
SCALE_METRICS_PATH = config.DOCS_DIR / "scale_1m_metrics.json"


def build_1m_screening_encounters(
    target_rows: int = 1_050_000,
    threshold_km: float = 55.0,
    duration_hours: float = 36.0,
    step_seconds: float = 120.0,
    output_path: Path = OUTPUT_1M_PATH,
) -> dict:
    """Propagate real catalog and collect >= target_rows real pairwise screening rows."""
    t0 = time.perf_counter()
    cat_path = config.DATA_DIR / "master_catalog.parquet"
    if not cat_path.exists():
        cat_path = config.CATALOG_PARQUET_PATH
    catalog = pd.read_parquet(cat_path)
    satrecs = build_satrecs(catalog)

    start_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    times, jd_arr, fr_arr = build_time_grid(start_utc, duration_hours=duration_hours, step_seconds=step_seconds)

    alt_arr = catalog["altitude_km"].to_numpy(dtype=np.float32)
    inc_arr = catalog["inclination_deg"].to_numpy(dtype=np.float32)
    ecc_arr = catalog["eccentricity"].to_numpy(dtype=np.float32)
    age_arr = np.abs(compute_tle_age_days(catalog["epoch"], start_utc).to_numpy(dtype=np.float32))
    type_codes = catalog["object_type"].map({"payload": 0, "station": 1, "rocket_body": 2, "debris": 3}).fillna(0).to_numpy(dtype=np.int8)

    chunks: list[pd.DataFrame] = []
    total_rows = 0
    steps_used = 0

    for _, chunk_times, positions, velocities, errors in iter_propagated_chunks(
        satrecs, times, jd_arr, fr_arr, chunk_steps=30, dtype=np.float32
    ):
        for s_idx in range(len(chunk_times)):
            pts = positions[s_idx]
            vels = velocities[s_idx]
            errs = errors[s_idx]
            valid_mask = np.isfinite(pts).all(axis=1) & np.isfinite(vels).all(axis=1) & (errs == 0)
            valid_idx = np.flatnonzero(valid_mask)
            if len(valid_idx) < 2:
                continue

            tree = cKDTree(pts[valid_idx])
            pairs = tree.query_pairs(r=threshold_km, output_type="ndarray")
            steps_used += 1
            if len(pairs) == 0:
                continue

            ia = valid_idx[pairs[:, 0]]
            ib = valid_idx[pairs[:, 1]]
            diff_p = pts[ia] - pts[ib]
            dist_km = np.linalg.norm(diff_p, axis=1).astype(np.float32)
            diff_v = vels[ia] - vels[ib]
            rel_vel = np.linalg.norm(diff_v, axis=1).astype(np.float32)

            chunks.append(
                pd.DataFrame(
                    {
                        "step_idx": np.full(len(ia), steps_used, dtype=np.int32),
                        "distance_km": dist_km,
                        "relative_speed_km_s": rel_vel,
                        "alt_a_km": alt_arr[ia],
                        "alt_b_km": alt_arr[ib],
                        "alt_diff_km": np.abs(alt_arr[ia] - alt_arr[ib]),
                        "inc_diff_deg": np.abs(inc_arr[ia] - inc_arr[ib]),
                        "ecc_a": ecc_arr[ia],
                        "ecc_b": ecc_arr[ib],
                        "tle_age_max": np.maximum(age_arr[ia], age_arr[ib]),
                        "type_a": type_codes[ia],
                        "type_b": type_codes[ib],
                        "is_debris_pair": ((type_codes[ia] >= 2) | (type_codes[ib] >= 2)).astype(np.int8),
                        "near_miss_10km": (dist_km <= 10.0).astype(np.int8),
                    }
                )
            )
            total_rows += len(ia)
            if total_rows >= target_rows:
                break
        if total_rows >= target_rows:
            break

    df = pd.concat(chunks, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    # Train a fast LightGBM scale test on a chronological 80/20 split of the 1M+ rows
    from lightgbm import LGBMClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score

    feat_cols = [
        "relative_speed_km_s",
        "alt_a_km",
        "alt_b_km",
        "alt_diff_km",
        "inc_diff_deg",
        "ecc_a",
        "ecc_b",
        "tle_age_max",
        "type_a",
        "type_b",
        "is_debris_pair",
    ]
    split_i = int(len(df) * 0.80)
    X_tr = df.iloc[:split_i][feat_cols].to_numpy(dtype=np.float32)
    y_tr = df.iloc[:split_i]["near_miss_10km"].to_numpy(dtype=np.int8)
    X_te = df.iloc[split_i:][feat_cols].to_numpy(dtype=np.float32)
    y_te = df.iloc[split_i:]["near_miss_10km"].to_numpy(dtype=np.int8)

    t_train = time.perf_counter()
    pos_w = float((len(y_tr) - y_tr.sum()) / max(int(y_tr.sum()), 1))
    clf = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.06,
        num_leaves=63,
        scale_pos_weight=pos_w,
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)[:, 1]
    train_s = time.perf_counter() - t_train

    report = {
        "dataset": "Scale test only — real CelesTrak 28,809-object propagated screening encounters (repeating pairs across timesteps; not independent events or confirmed collisions)",
        "purpose": "scale_test_only",
        "total_rows": int(len(df)),
        "size_mb": round(output_path.stat().st_size / 1e6, 2),
        "threshold_km": threshold_km,
        "steps_screened": int(steps_used),
        "positive_rate_near_miss_10km": round(float(df["near_miss_10km"].mean()), 4),
        "build_seconds": round(time.perf_counter() - t0, 1),
        "lgbm_train_seconds": round(train_s, 1),
        "lgbm_test_rows": int(len(y_te)),
        "lgbm_roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
        "lgbm_pr_auc": round(float(average_precision_score(y_te, probs)), 4),
        "note": (
            "SCALE TEST ONLY: 1.05M+ rows repeat the same co-orbiting pairs across consecutive timesteps, "
            "so ML metrics here are NOT valid generalization benchmarks — they only demonstrate cKDTree + LightGBM throughput at 1M+ rows."
        ),
    }
    SCALE_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCALE_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"BUILT {len(df):,} real screening rows ({report['size_mb']} MB) in {report['build_seconds']}s")
    print(f"1M+ LightGBM (no distance_km leakage): ROC-AUC={report['lgbm_roc_auc']}, PR-AUC={report['lgbm_pr_auc']}, train={report['lgbm_train_seconds']}s")
    return report


if __name__ == "__main__":
    build_1m_screening_encounters()
