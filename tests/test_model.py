"""Tests for feature engineering, time-based split, and model evaluation."""

import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS, add_labels, compute_pc_proxy, time_based_split
from src.model import evaluate_scores, precision_at_k, train_and_compare


def _synthetic_events(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    base_ts = pd.Timestamp("2026-12-01T00:00:00Z")
    coarse = rng.uniform(0.5, 20.0, size=n)
    # Refined miss is correlated with coarse miss + noise
    refined = np.clip(coarse + rng.normal(0.0, 1.5, size=n), 0.1, 25.0)
    return pd.DataFrame(
        {
            "event_id": [f"E{i}" for i in range(n)],
            "window_id": [f"W{i // 10}" for i in range(n)],
            "tca_utc": [(base_ts + pd.Timedelta(minutes=15 * i)).isoformat() for i in range(n)],
            "type_a": rng.choice(["payload", "debris", "station"], size=n),
            "type_b": rng.choice(["debris", "rocket_body", "payload"], size=n),
            "coarse_miss_km": coarse,
            "miss_distance_km": refined,
            "relative_velocity_km_s": rng.uniform(1.0, 14.0, size=n),
            "crossing_angle_deg": rng.uniform(5.0, 175.0, size=n),
            "alt_a_km": rng.uniform(400.0, 900.0, size=n),
            "alt_b_km": rng.uniform(400.0, 900.0, size=n),
            "ecc_a": rng.uniform(0.0001, 0.02, size=n),
            "ecc_b": rng.uniform(0.0001, 0.02, size=n),
            "inc_a_deg": rng.uniform(40.0, 99.0, size=n),
            "inc_b_deg": rng.uniform(40.0, 99.0, size=n),
            "mean_motion_a": rng.uniform(13.8, 15.6, size=n),
            "mean_motion_b": rng.uniform(13.8, 15.6, size=n),
            "tle_age_a_days": rng.uniform(0.1, 4.0, size=n),
            "tle_age_b_days": rng.uniform(0.1, 4.0, size=n),
        }
    )


def test_pc_proxy_decreases_with_miss_distance():
    pc_close = compute_pc_proxy(0.5, 1.0, 1.0)
    pc_far = compute_pc_proxy(10.0, 1.0, 1.0)
    assert float(pc_close) > float(pc_far) >= 0.0


def test_time_based_split_is_strictly_chronological():
    df = add_labels(_synthetic_events(40))
    train_df, test_df = time_based_split(df, test_fraction=0.25)
    assert len(train_df) == 30
    assert len(test_df) == 10
    assert pd.to_datetime(train_df["tca_utc"]).max() <= pd.to_datetime(test_df["tca_utc"]).min()


def test_leak_free_feature_columns():
    assert "miss_distance_km" not in FEATURE_COLUMNS
    assert "pc_proxy" not in FEATURE_COLUMNS
    assert "high_risk" not in FEATURE_COLUMNS


def test_precision_at_k_and_evaluate():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_score = np.array([0.9, 0.8, 0.7, 0.2, 0.95, 0.1])
    y_pred = (y_score >= 0.5).astype(int)
    assert precision_at_k(y_true, y_score, k=2) == 1.0
    m = evaluate_scores(y_true, y_score, y_pred, k_values=(2,))
    assert 0.0 <= m["roc_auc"] <= 1.0
    assert m["precision_at_2"] == 1.0


def test_train_and_compare_end_to_end(tmp_path):
    events = add_labels(_synthetic_events(80))
    ev_path = tmp_path / "events.parquet"
    events.to_parquet(ev_path, index=False)
    model_path = tmp_path / "risk_model.pkl"
    metrics_path = tmp_path / "metrics.json"

    report = train_and_compare(
        events_path=ev_path,
        model_path=model_path,
        metrics_path=metrics_path,
        test_fraction=0.25,
    )
    assert model_path.exists()
    assert metrics_path.exists()
    assert report["selected_model"] in {"logistic_regression", "xgboost"}
    assert set(report["models"].keys()) == {"rule_based", "logistic_regression", "xgboost"}
