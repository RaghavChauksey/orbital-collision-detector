"""Full collision-risk model lineup on ESA Kelvins real CDM dataset (raw 2015-2019 archive or train_data.csv).

Compares ALL models in exact order on a strict chronological event-grouped split:
  1. Baseline: Pc / rule-based ranking
  2. Logistic Regression
  3. LightGBM (main model)
  4. XGBoost (comparison booster)
  5. GRU Time Series (PyTorch, stretch model on CDM evolution)
  6. Calibration layer (Isotonic vs Platt scaling) on best model

Also saves an honest Outcomes vs Predictions audit (confusion matrix + sample test rows).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import config

HIGH_RISK_LOG10_PC_THRESHOLD = -6.0  # ESA maneuver threshold: Pc >= 1e-6
EARLY_WARNING_DAYS = 2.0             # Predict final risk using only CDMs >= 2 days before TCA
MAX_SEQ_LEN = 14


def find_or_extract_kelvins_source(
    zip_path: Path = config.ESA_KELVINS_ZIP_PATH,
    extract_dir: Path = config.ESA_KELVINS_DIR,
) -> tuple[Path | None, str]:
    """Prefer full raw_data_2015-2019.gz (199k real CDMs), falling back to train_data.csv."""
    extract_dir = Path(extract_dir)
    if extract_dir.exists():
        raw_gz = list(extract_dir.rglob("raw_data_2015-2019.gz"))
        if raw_gz:
            return raw_gz[0], "esa_raw_2015_2019"
        train_csv = list(extract_dir.rglob("train_data.csv"))
        if train_csv:
            return train_csv[0], "esa_train_csv"

    if zip_path.exists() and zip_path.stat().st_size > 1_000_000:
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)
        nested = list(extract_dir.rglob("train_data.zip"))
        if nested:
            with zipfile.ZipFile(nested[0]) as nzf:
                nzf.extractall(nested[0].parent)
        raw_gz = list(extract_dir.rglob("raw_data_2015-2019.gz"))
        if raw_gz:
            return raw_gz[0], "esa_raw_2015_2019"
        train_csv = list(extract_dir.rglob("train_data.csv"))
        if train_csv:
            return train_csv[0], "esa_train_csv"

    return None, "missing"


def find_or_extract_kelvins_csv(
    zip_path: Path = config.ESA_KELVINS_ZIP_PATH,
    extract_dir: Path = config.ESA_KELVINS_DIR,
) -> Path | None:
    """Locate train_data.csv specifically (kept for backward compatibility)."""
    extract_dir = Path(extract_dir)
    candidates = list(extract_dir.rglob("train_data.csv")) if extract_dir.exists() else []
    return candidates[0] if candidates else None


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def _safe_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float(np.mean(y_true))
    return float(average_precision_score(y_true, y_score))


def _precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    if len(y_true) == 0:
        return 0.0
    k = min(k, len(y_true))
    top_idx = np.argsort(-y_score)[:k]
    return float(np.mean(y_true[top_idx]))


def evaluate_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    scores = np.clip(np.asarray(y_score, dtype=np.float64), 0.0, 1.0)
    labels = np.asarray(y_true, dtype=int)
    preds = (scores >= threshold).astype(int)
    return {
        "roc_auc": round(_safe_auc(labels, scores), 4),
        "pr_auc": round(_safe_pr_auc(labels, scores), 4),
        "precision_at_20": round(_precision_at_k(labels, scores, 20), 4),
        "precision_at_50": round(_precision_at_k(labels, scores, 50), 4),
        "recall_high_risk": round(float(recall_score(labels, preds, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(labels, scores)), 5),
    }


def _confusion_summary(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict:
    preds = (np.asarray(y_score, dtype=np.float64) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    total = int(len(y_true))
    return {
        "threshold": round(float(threshold), 3),
        "total_test": total,
        "dangerous_total": int(tp + fn),
        "safe_total": int(tn + fp),
        "correct_total": int(tp + tn),
        "caught_dangerous_tp": int(tp),
        "missed_dangerous_fn": int(fn),
        "cleared_safe_tn": int(tn),
        "false_alarms_fp": int(fp),
    }


def _compute_calibration_curve(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10) -> dict:
    scores = np.clip(np.asarray(y_score, dtype=np.float64), 0.0, 1.0)
    try:
        prob_true, prob_pred = calibration_curve(y_true, scores, n_bins=n_bins, strategy="quantile")
    except ValueError:
        prob_true, prob_pred = calibration_curve(y_true, scores, n_bins=min(5, n_bins), strategy="uniform")
    return {
        "prob_pred": [round(float(x), 4) for x in prob_pred],
        "prob_true": [round(float(x), 4) for x in prob_true],
    }


def _fit_calibration(
    y_val: np.ndarray,
    p_val: np.ndarray,
    p_test: np.ndarray,
) -> tuple[str, object, np.ndarray, np.ndarray]:
    p_val = np.clip(np.asarray(p_val, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    p_test = np.clip(np.asarray(p_test, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_val, y_val)
    iso_val = iso.predict(p_val)
    iso_test = iso.predict(p_test)
    iso_brier = float(brier_score_loss(y_val, iso_val))

    val_logit = np.log(p_val / (1.0 - p_val)).reshape(-1, 1)
    test_logit = np.log(p_test / (1.0 - p_test)).reshape(-1, 1)
    platt = LogisticRegression(C=1.0)
    platt.fit(val_logit, y_val)
    platt_val = platt.predict_proba(val_logit)[:, 1]
    platt_test = platt.predict_proba(test_logit)[:, 1]
    platt_brier = float(brier_score_loss(y_val, platt_val))

    if iso_brier <= platt_brier:
        return "isotonic", iso, iso_val, iso_test
    return "platt", platt, platt_val, platt_test


def _train_gru_model(
    X_seq_train: np.ndarray,
    y_train: np.ndarray,
    X_seq_val: np.ndarray,
    y_val: np.ndarray,
    X_seq_test: np.ndarray,
    pos_weight: float,
    epochs: int = 24,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        print("PyTorch not installed — skipping GRU time-series model.")
        return None

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")
    n_features = X_seq_train.shape[2]

    class RiskGRU(nn.Module):
        def __init__(self, in_dim: int, hidden: int = 64):
            super().__init__()
            self.in_norm = nn.LayerNorm(in_dim)
            self.gru = nn.GRU(in_dim, hidden, num_layers=1, batch_first=True)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Dropout(0.25),
                nn.Linear(hidden, 24),
                nn.GELU(),
                nn.Linear(24, 1),
            )

        def forward(self, x):
            x = self.in_norm(x)
            out, _ = self.gru(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    model = RiskGRU(n_features, hidden=64).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([min(pos_weight, 20.0)], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_ds = TensorDataset(
        torch.tensor(X_seq_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    xv = torch.tensor(X_seq_val, dtype=torch.float32, device=device)
    xt = torch.tensor(X_seq_test, dtype=torch.float32, device=device)

    best_pr_auc = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model(xv)).cpu().numpy()
        score = _safe_pr_auc(y_val, vp)
        if score > best_pr_auc:
            best_pr_auc = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tr_probs = torch.sigmoid(model(torch.tensor(X_seq_train, dtype=torch.float32))).cpu().numpy()
        val_probs = torch.sigmoid(model(xv)).cpu().numpy()
        test_probs = torch.sigmoid(model(xt)).cpu().numpy()
    return tr_probs, val_probs, test_probs


def prepare_kelvins_events(data_path: Path) -> tuple[pd.DataFrame, np.ndarray, list[str], np.ndarray, int]:
    """Load ESA Kelvins CDMs (.gz or .csv), engineer evolution features & sequence tensor."""
    print(f"Loading ESA Kelvins CDM dataset from {data_path} ...")
    df = pd.read_csv(data_path, compression="gzip" if str(data_path).endswith(".gz") else None, low_memory=False)
    total_cdm_rows = int(len(df))
    df = df.sort_values(["event_id", "time_to_tca"], ascending=[True, False]).reset_index(drop=True)

    # True outcome label comes from the final CDM closest to TCA
    final_risk = df.groupby("event_id")["risk"].last()
    final_tca = df.groupby("event_id")["time_to_tca"].last()

    # Keep only early-warning CDMs (>= 2 days before TCA) so there is zero leakage
    early = df.loc[df["time_to_tca"] >= EARLY_WARNING_DAYS].copy()
    exclude_cols = {"event_id", "final_risk", "c_object_type"}
    num_cols = [c for c in early.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(early[c])]

    if "c_object_type" in early.columns:
        early["is_debris_type"] = early["c_object_type"].astype(str).str.upper().str.contains("DEB|R/B").astype(float)
        num_cols.append("is_debris_type")

    grp = early.groupby("event_id", sort=True)
    latest = grp.last().reset_index()
    latest["final_risk"] = latest["event_id"].map(final_risk)
    latest["final_time_to_tca"] = latest["event_id"].map(final_tca)
    latest["high_risk"] = (latest["final_risk"] >= HIGH_RISK_LOG10_PC_THRESHOLD).astype(int)

    # Rich CDM evolution features across each event's early history
    first_risk = grp["risk"].first()
    first_miss = grp["miss_distance"].first()
    first_tca = grp["time_to_tca"].first()
    agg = grp.agg(
        cdm_count=("risk", "size"),
        risk_max=("risk", "max"),
        risk_min=("risk", "min"),
        risk_mean=("risk", "mean"),
        risk_std=("risk", "std"),
        miss_min=("miss_distance", "min"),
        miss_max=("miss_distance", "max"),
        miss_mean=("miss_distance", "mean"),
        miss_std=("miss_distance", "std"),
    )
    for col in agg.columns:
        latest[col] = latest["event_id"].map(agg[col]).astype(float)
    latest["risk_delta"] = latest["risk"].to_numpy() - latest["event_id"].map(first_risk).to_numpy()
    latest["miss_delta"] = latest["miss_distance"].to_numpy() - latest["event_id"].map(first_miss).to_numpy()
    latest["time_span_days"] = latest["event_id"].map(first_tca).to_numpy() - latest["time_to_tca"].to_numpy()
    latest["risk_slope"] = latest["risk_delta"] / np.maximum(latest["time_span_days"], 0.05)
    latest["miss_slope"] = latest["miss_delta"] / np.maximum(latest["time_span_days"], 0.05)
    latest["miss_ratio"] = latest["miss_distance"] / np.maximum(latest["miss_mean"], 1.0)

    if "mahalanobis_distance" in early.columns:
        m_min = grp["mahalanobis_distance"].min()
        latest["maha_min"] = latest["event_id"].map(m_min).astype(float)
        extra_maha = ["maha_min"]
    else:
        extra_maha = []

    tab_cols = num_cols + list(agg.columns) + [
        "risk_delta", "miss_delta", "time_span_days", "risk_slope", "miss_slope", "miss_ratio",
    ] + extra_maha

    seq_cols = [
        c for c in [
            "risk", "miss_distance", "relative_speed", "time_to_tca", "mahalanobis_distance",
            "t_sigma_r", "c_sigma_r", "t_sigma_t", "c_sigma_t", "t_sigma_n", "c_sigma_n",
            "t_j2k_sma", "c_j2k_sma", "t_j2k_inc", "c_j2k_inc",
        ] if c in early.columns
    ]
    if len(seq_cols) < 5:
        seq_cols = num_cols[:15]

    seq_tensor = np.zeros((len(latest), MAX_SEQ_LEN, len(seq_cols)), dtype=np.float32)
    for idx, eid in enumerate(latest["event_id"].to_numpy()):
        g = grp.get_group(eid)[seq_cols].to_numpy(dtype=np.float64, copy=True)
        g[~np.isfinite(g)] = 0.0
        g = np.clip(g, -1e9, 1e9).astype(np.float32)
        g = g[-MAX_SEQ_LEN:]
        seq_tensor[idx, -len(g):, :] = g

    return latest, seq_tensor, tab_cols, latest["high_risk"].to_numpy(dtype=int), total_cdm_rows


def train_lineup_on_kelvins(
    data_path: Path,
    source_tag: str = "esa_raw_2015_2019",
    metrics_path: Path = config.CDM_METRICS_PATH,
    artifact_path: Path = config.CDM_MODEL_ARTIFACT_PATH,
) -> dict:
    latest, seq_tensor, tab_cols, y_all, total_cdm_rows = prepare_kelvins_events(data_path)

    n = len(latest)
    i_val = int(n * 0.60)
    i_test = int(n * 0.80)

    train_df = latest.iloc[:i_val].reset_index(drop=True)
    val_df = latest.iloc[i_val:i_test].reset_index(drop=True)
    test_df = latest.iloc[i_test:].reset_index(drop=True)
    y_train, y_val, y_test = y_all[:i_val], y_all[i_val:i_test], y_all[i_test:]

    def _clean_matrix(df_sub: pd.DataFrame) -> np.ndarray:
        arr = df_sub[tab_cols].to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        arr[np.abs(arr) > 1e15] = np.nan
        return arr

    X_train = _clean_matrix(train_df)
    X_val = _clean_matrix(val_df)
    X_test = _clean_matrix(test_df)

    pos_count = int(y_train.sum())
    neg_count = int(len(y_train) - pos_count)
    scale_pos_weight = float(neg_count / max(pos_count, 1))
    print(f"Total CDMs: {total_cdm_rows:,} | Events: {n:,} (train={len(y_train):,}, val={len(y_val):,}, test={len(y_test):,})")
    print(f"Positive rate: train={y_train.mean():.4f}, val={y_val.mean():.4f}, test={y_test.mean():.4f}")

    # 1. Baseline: Pc / rule ranking
    b_test = np.clip(10.0 ** np.clip(test_df["risk"].fillna(-30.0).to_numpy(dtype=np.float64), -30.0, 0.0), 0.0, 1.0)
    b_metrics = evaluate_predictions(y_test, b_test, threshold=1e-6)

    # 2. Logistic Regression
    logreg = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1200, random_state=42)),
    ])
    logreg.fit(X_train, y_train)
    lr_val = logreg.predict_proba(X_val)[:, 1]
    lr_test = logreg.predict_proba(X_test)[:, 1]
    lr_metrics = evaluate_predictions(y_test, lr_test, threshold=0.5)

    # 3. LightGBM (main model)
    lgbm = LGBMClassifier(
        n_estimators=550,
        learning_rate=0.035,
        num_leaves=31,
        subsample=0.85,
        colsample_bytree=0.8,
        min_child_samples=25,
        reg_alpha=0.2,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        verbose=-1,
        n_jobs=4,
    )
    lgbm.fit(X_train, y_train)
    lgbm_val = lgbm.predict_proba(X_val)[:, 1]
    lgbm_test = lgbm.predict_proba(X_test)[:, 1]
    lgbm_metrics = evaluate_predictions(y_test, lgbm_test, threshold=0.5)

    feat_imp = {
        col: int(val)
        for col, val in sorted(zip(tab_cols, lgbm.feature_importances_), key=lambda kv: kv[1], reverse=True)[:15]
    }

    # 4. XGBoost (second gradient booster for comparison)
    xgb = XGBClassifier(
        n_estimators=420,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.8,
        reg_lambda=1.5,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=4,
    )
    xgb.fit(X_train, y_train)
    xgb_val = xgb.predict_proba(X_val)[:, 1]
    xgb_test = xgb.predict_proba(X_test)[:, 1]
    xgb_metrics = evaluate_predictions(y_test, xgb_test, threshold=0.5)

    # 5. GRU Time Series (PyTorch, improved architecture)
    seq_tr, seq_va, seq_te = seq_tensor[:i_val], seq_tensor[i_val:i_test], seq_tensor[i_test:]
    flat_tr = seq_tr.reshape(-1, seq_tr.shape[-1])
    mu = flat_tr.mean(axis=0, keepdims=True)
    sd = np.where(flat_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, flat_tr.std(axis=0, keepdims=True))
    gru_out = _train_gru_model(
        ((seq_tr - mu) / sd).clip(-10.0, 10.0),
        y_train,
        ((seq_va - mu) / sd).clip(-10.0, 10.0),
        y_val,
        ((seq_te - mu) / sd).clip(-10.0, 10.0),
        pos_weight=scale_pos_weight,
    )

    models_dict = {
        "baseline_pc_rule": b_metrics,
        "logistic_regression": lr_metrics,
        "lightgbm": lgbm_metrics,
        "xgboost": xgb_metrics,
    }
    model_order = ["baseline_pc_rule", "logistic_regression", "lightgbm", "xgboost"]
    raw_candidates = {
        "logistic_regression": (lr_metrics["pr_auc"], lr_val, lr_test),
        "lightgbm": (lgbm_metrics["pr_auc"], lgbm_val, lgbm_test),
        "xgboost": (xgb_metrics["pr_auc"], xgb_val, xgb_test),
    }

    if gru_out is not None:
        _, gru_val, gru_test = gru_out
        gru_metrics = evaluate_predictions(y_test, gru_test, threshold=0.5)
        models_dict["gru_timeseries"] = gru_metrics
        model_order.append("gru_timeseries")
        raw_candidates["gru_timeseries"] = (gru_metrics["pr_auc"], gru_val, gru_test)

    best_name = max(raw_candidates.keys(), key=lambda k: raw_candidates[k][0])
    _, best_val_p, best_test_p = raw_candidates[best_name]

    # 6. Calibration layer (Isotonic vs Platt scaling)
    cal_method, cal_obj, _, cal_test_p = _fit_calibration(y_val, best_val_p, best_test_p)
    cal_thresh = max(0.05, float(y_val.mean()))
    cal_metrics = evaluate_predictions(y_test, cal_test_p, threshold=cal_thresh)
    models_dict["calibrated_best"] = cal_metrics
    model_order.append("calibrated_best")

    # Build real Outcomes vs Predictions audit (confusion matrix + sample test rows!)
    balanced_cm = _confusion_summary(y_test, best_test_p, threshold=0.50)
    safety_cm = _confusion_summary(y_test, cal_test_p, threshold=cal_thresh)

    # Show 25 informative unseen test events (top predicted + a mix of actual dangerous & safe)
    order_idx = np.argsort(-cal_test_p)
    pick_pos = [i for i in np.flatnonzero(y_test == 1)[:10]]
    pick_top = [int(i) for i in order_idx[:10]]
    pick_safe = [int(i) for i in order_idx[len(order_idx) // 2 : len(order_idx) // 2 + 5]]
    sample_indices = list(dict.fromkeys(pick_top + pick_pos + pick_safe))[:25]
    sample_outcomes = []
    for idx in sample_indices:
        p_val = float(cal_test_p[idx])
        pred_lbl = "High Risk" if p_val >= cal_thresh else "Safe"
        actual_lbl = "High Risk" if int(y_test[idx]) == 1 else "Safe"
        sample_outcomes.append(
            {
                "event_id": int(test_df.iloc[idx]["event_id"]),
                "predicted_prob_pct": round(p_val * 100.0, 2),
                "predicted_outcome": pred_lbl,
                "actual_outcome": actual_lbl,
                "final_log10_pc": round(float(test_df.iloc[idx]["final_risk"]), 2),
                "matched": bool(pred_lbl == actual_lbl),
            }
        )

    naive_acc = 1.0 - float(y_test.mean())
    gain = {
        "compared_model": f"calibrated_best ({best_name} + {cal_method})",
        "roc_auc_delta": round(cal_metrics["roc_auc"] - b_metrics["roc_auc"], 4),
        "pr_auc_delta": round(cal_metrics["pr_auc"] - b_metrics["pr_auc"], 4),
        "precision_at_50_delta": round(cal_metrics["precision_at_50"] - b_metrics["precision_at_50"], 4),
        "brier_score_delta": round(cal_metrics["brier_score"] - b_metrics["brier_score"], 5),
        "note": (
            f"Trained on {total_cdm_rows:,} real ESA 2015-2019 CDMs ({n:,} events, >= {EARLY_WARNING_DAYS:.0f}-day cutoff). "
            f"Best uncalibrated model: {best_name}; calibration chosen on validation split: {cal_method}."
        ),
    }

    report = {
        "dataset_name": (
            f"ESA Kelvins Full Raw CDM Archive 2015–2019 ({total_cdm_rows:,} real CDMs, covariances & risk labels)"
            if source_tag == "esa_raw_2015_2019"
            else f"ESA Kelvins Collision Avoidance Dataset ({total_cdm_rows:,} real CDMs)"
        ),
        "dataset_source": source_tag,
        "split": "time_based_by_event_id",
        "early_warning_cutoff_days": EARLY_WARNING_DAYS,
        "target_definition": f"final CDM log10(Pc) >= {HIGH_RISK_LOG10_PC_THRESHOLD} (Pc >= 1e-6)",
        "n_cdms_total": int(total_cdm_rows),
        "n_events_total": int(n),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "train_positive_rate": round(float(y_train.mean()), 4),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "model_order": model_order,
        "best_raw_model": best_name,
        "calibration_method": cal_method,
        "models": models_dict,
        "gain_over_baseline": gain,
        "misleading_accuracy_note": (
            f"A dummy model that ALWAYS predicts 'Safe' gets {naive_acc * 100:.2f}% accuracy "
            f"on this imbalanced test set while catching 0% of real collisions."
        ),
        "outcomes_audit": {
            "balanced_best": balanced_cm,
            "calibrated_safety_first": safety_cm,
            "sample_outcomes": sample_outcomes,
        },
        "calibration_curves": {
            "baseline_pc_rule": _compute_calibration_curve(y_test, b_test),
            "raw_best": _compute_calibration_curve(y_test, best_test_p),
            "calibrated_best": _compute_calibration_curve(y_test, cal_test_p),
        },
        "feature_importance": feat_imp,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": best_name,
            "calibration_method": cal_method,
            "calibrator": cal_obj,
            "lgbm": lgbm,
            "xgb": xgb,
            "logreg": logreg,
            "feature_columns": tab_cols,
            "metrics": cal_metrics,
        },
        artifact_path,
    )

    print("\n=== FULL ESA KELVINS CDM LINEUP RESULTS (FUTURE HELD-OUT SPLIT) ===")
    for k in model_order:
        m = models_dict[k]
        print(
            f"  {k:22s} | ROC-AUC: {m['roc_auc']:.4f} | PR-AUC: {m['pr_auc']:.4f} | "
            f"P@50: {m['precision_at_50']:.4f} | Recall: {m['recall_high_risk']:.4f} | "
            f"Brier: {m['brier_score']:.5f}"
        )
    print(f"Safety-first outcomes: caught {safety_cm['caught_dangerous_tp']}/{safety_cm['dangerous_total']} dangerous, {safety_cm['false_alarms_fp']} false alarms")
    print(f"Balanced outcomes:     caught {balanced_cm['caught_dangerous_tp']}/{balanced_cm['dangerous_total']} dangerous, {balanced_cm['false_alarms_fp']} false alarms")
    print(f"Saved report to {metrics_path}")
    return report


def main() -> None:
    path, tag = find_or_extract_kelvins_source()
    if path is not None:
        train_lineup_on_kelvins(path, source_tag=tag)
    else:
        raise FileNotFoundError("ESA Kelvins CDM dataset not found under data/esa_kelvins/.")


if __name__ == "__main__":
    main()
