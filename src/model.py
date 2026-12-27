"""Train and evaluate collision-risk ranking models with a time-based split."""

from __future__ import annotations

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import config
from src.features import FEATURE_COLUMNS, add_features, pair_grouped_split, time_based_split


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 20) -> float:
    """Fraction of true high-risk events among the top-k highest-scored alerts."""
    if len(y_true) == 0:
        return 0.0
    k = min(k, len(y_true))
    top_idx = np.argsort(-y_score)[:k]
    return float(np.mean(y_true[top_idx]))


def evaluate_scores(
    y_true: np.ndarray,
    y_score: np.ndarray,
    y_pred: np.ndarray,
    k_values: tuple[int, ...] = (20, 50),
) -> dict[str, float]:
    """Compute ranking and imbalanced-classification metrics (never raw accuracy alone)."""
    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        roc_auc = 0.5
        pr_auc = float(np.mean(y_true))
    else:
        roc_auc = float(roc_auc_score(y_true, y_score))
        pr_auc = float(average_precision_score(y_true, y_score))

    metrics = {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "recall_high_risk": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
    }
    for k in k_values:
        metrics[f"precision_at_{k}"] = round(precision_at_k(y_true, y_score, k=k), 4)
    return metrics


def _rule_based_scores(
    df: pd.DataFrame,
    high_risk_threshold_km: float = config.HIGH_RISK_THRESHOLD_KM,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple physical heuristic: lower coarse miss distance implies higher risk."""
    coarse = df["coarse_miss_km"].to_numpy(dtype=np.float64)
    scores = 1.0 / (1.0 + np.maximum(coarse, 0.0))
    preds = (coarse <= high_risk_threshold_km).astype(int)
    return scores, preds


def train_and_compare(
    events_path: Path = config.EVENTS_PARQUET_PATH,
    model_path: Path = config.MODEL_ARTIFACT_PATH,
    metrics_path: Path = config.DOCS_DIR / "model_metrics.json",
    test_fraction: float = 0.25,
    high_risk_threshold_km: float = config.HIGH_RISK_THRESHOLD_KM,
) -> dict:
    """Train rule-based, Logistic Regression, and XGBoost models on a chronological split."""
    df = pd.read_parquet(events_path)
    if "high_risk" not in df.columns:
        raise ValueError("Dataset must contain 'high_risk' target column.")

    # Measure pair overlap under naive chronological split, then train on strict pair-grouped split
    chron_tr, chron_te = time_based_split(df, test_fraction=test_fraction, time_col="tca_utc")
    leakage_audit = {}
    if "norad_a" in df.columns and "norad_b" in df.columns:
        tr_p = set(zip(chron_tr["norad_a"], chron_tr["norad_b"]))
        te_p = set(zip(chron_te["norad_a"], chron_te["norad_b"]))
        te_seen = int(sum((a, b) in tr_p for a, b in zip(chron_te["norad_a"], chron_te["norad_b"])))
        leakage_audit = {
            "total_unique_pairs": int(len(tr_p | te_p)),
            "chron_train_pairs": int(len(tr_p)),
            "chron_test_pairs": int(len(te_p)),
            "chron_overlap_pairs": int(len(tr_p & te_p)),
            "chron_test_rows_seen_in_train": te_seen,
            "chron_test_rows_overlap_pct": round(100.0 * te_seen / max(len(chron_te), 1), 1),
        }
        train_df, test_df = pair_grouped_split(df, test_fraction=test_fraction, random_state=42)
        split_name = "pair_grouped"
        leakage_audit["pair_grouped_overlap_pairs"] = int(
            len(set(zip(train_df["norad_a"], train_df["norad_b"])) & set(zip(test_df["norad_a"], test_df["norad_b"])))
        )
    else:
        train_df, test_df = chron_tr, chron_te
        split_name = "time_based"
    X_train = train_df[FEATURE_COLUMNS].fillna(0.0).to_numpy(dtype=np.float32)
    y_train = train_df["high_risk"].to_numpy(dtype=int)
    X_test = test_df[FEATURE_COLUMNS].fillna(0.0).to_numpy(dtype=np.float32)
    y_test = test_df["high_risk"].to_numpy(dtype=int)

    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    scale_pos_weight = float(n_neg / max(n_pos, 1))

    # 1. Rule-based baseline
    rb_scores, rb_preds = _rule_based_scores(test_df, high_risk_threshold_km=high_risk_threshold_km)
    rb_metrics = evaluate_scores(y_test, rb_scores, rb_preds)

    # 2. Logistic Regression (balanced class weights)
    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
    logreg.fit(X_train, y_train)
    lr_scores = logreg.predict_proba(X_test)[:, 1]
    lr_preds = (lr_scores >= 0.5).astype(int)
    lr_metrics = evaluate_scores(y_test, lr_scores, lr_preds)

    # 3. XGBoost (class imbalance weighted)
    xgb = XGBClassifier(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
    )
    xgb.fit(X_train, y_train)
    xgb_scores = xgb.predict_proba(X_test)[:, 1]
    xgb_preds = (xgb_scores >= 0.5).astype(int)
    xgb_metrics = evaluate_scores(y_test, xgb_scores, xgb_preds)

    candidates = {
        "rule_based": (rb_metrics, None),
        "logistic_regression": (lr_metrics, logreg),
        "xgboost": (xgb_metrics, xgb),
    }
    best_name = max(
        ("logistic_regression", "xgboost"),
        key=lambda name: (candidates[name][0]["roc_auc"], candidates[name][0]["pr_auc"]),
    )
    best_model = candidates[best_name][1]

    feature_importance = {}
    if hasattr(xgb, "feature_importances_"):
        feature_importance = {
            col: round(float(val), 4)
            for col, val in sorted(
                zip(FEATURE_COLUMNS, xgb.feature_importances_),
                key=lambda kv: kv[1],
                reverse=True,
            )[:10]
        }

    report = {
        "role": "learned_prefilter_experiment",
        "framing_note": (
            "Predicts whether a coarse screening hit refines to <= 5 km. Because Brent refinement computes "
            "miss distance exactly and prevalence is high (PR-AUC floor equals positive rate), this model "
            "is framed strictly as a learned pre-filter experiment, not collision prediction."
        ),
        "split": split_name,
        "pair_leakage_audit": leakage_audit,
        "test_fraction": test_fraction,
        "high_risk_threshold_km": high_risk_threshold_km,
        "n_total": int(len(df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "train_positive_rate": round(float(np.mean(y_train)), 4),
        "test_positive_rate": round(float(np.mean(y_test)), 4),
        "train_time_range": [
            str(pd.to_datetime(train_df["tca_utc"], utc=True).min()),
            str(pd.to_datetime(train_df["tca_utc"], utc=True).max()),
        ],
        "test_time_range": [
            str(pd.to_datetime(test_df["tca_utc"], utc=True).min()),
            str(pd.to_datetime(test_df["tca_utc"], utc=True).max()),
        ],
        "features": FEATURE_COLUMNS,
        "selected_model": best_name,
        "models": {
            "rule_based": rb_metrics,
            "logistic_regression": lr_metrics,
            "xgboost": xgb_metrics,
        },
        "top_xgb_features": feature_importance,
    }

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_name": best_name,
        "model": best_model,
        "feature_columns": FEATURE_COLUMNS,
        "high_risk_threshold_km": high_risk_threshold_km,
        "metrics": report["models"][best_name],
    }
    joblib.dump(bundle, model_path)

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Also save alongside model artifact (gitignored)
    config.MODEL_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.MODEL_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Model comparison (held-out future time split):")
    for name, m in report["models"].items():
        print(
            f"  {name:20s} | ROC-AUC: {m['roc_auc']:.4f} | PR-AUC: {m['pr_auc']:.4f} | "
            f"P@20: {m['precision_at_20']:.4f} | P@50: {m['precision_at_50']:.4f} | "
            f"Recall: {m['recall_high_risk']:.4f}"
        )
    print(f"Selected model: {best_name} -> saved to {model_path}")
    return report


def load_model_bundle(
    model_path: Path = config.MODEL_ARTIFACT_PATH,
    json_model_path: Path = config.RISK_MODEL_JSON_PATH,
    json_features_path: Path = config.RISK_MODEL_FEATURES_PATH,
) -> dict | None:
    """Load portable XGBoost JSON bundle first (no pickle), falling back to local .pkl."""
    jp = Path(json_model_path)
    fp = Path(json_features_path)
    if jp.exists() and fp.exists():
        meta = json.loads(fp.read_text(encoding="utf-8"))
        clf = XGBClassifier()
        clf.load_model(str(jp))
        return {
            "model_name": meta.get("model_name", "xgboost"),
            "model": clf,
            "feature_columns": meta.get("feature_columns", FEATURE_COLUMNS),
            "high_risk_threshold_km": meta.get("high_risk_threshold_km", config.HIGH_RISK_THRESHOLD_KM),
            "metrics": meta.get("metrics", {}),
            "format": "xgboost_json",
        }

    path = Path(model_path)
    if not path.exists():
        return None
    return joblib.load(path)


def predict_risk_scores(events_df: pd.DataFrame, bundle: dict | None) -> np.ndarray:
    """Score events DataFrame with trained model bundle (or rule-based fallback)."""
    if events_df.empty:
        return np.array([], dtype=np.float64)

    enriched = add_features(events_df)
    if bundle is not None and bundle.get("model") is not None:
        cols = bundle.get("feature_columns", FEATURE_COLUMNS)
        X = enriched[cols].fillna(0.0).to_numpy(dtype=np.float32)
        return np.clip(bundle["model"].predict_proba(X)[:, 1].astype(np.float64), 0.0, 1.0)

    # Heuristic fallback when model artifact is absent (e.g., fresh clone without training)
    scores, _ = _rule_based_scores(enriched)
    return np.clip(scores, 0.0, 1.0)


if __name__ == "__main__":
    train_and_compare()
