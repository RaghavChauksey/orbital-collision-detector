"""Build the lean (<30 MB) tracked runtime bundle in app_data/ with JSON XGBoost (no pickle)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config

RUNTIME_CATALOG_COLS = [
    "norad_id",
    "name",
    "epoch",
    "inclination_deg",
    "eccentricity",
    "mean_motion_rev_day",
    "altitude_km",
    "object_type",
    "source_group",
    "line1",
    "line2",
]


def build_bundle(out_dir: Path = ROOT / "app_data") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Runtime-only catalog snapshot
    master_path = ROOT / "data" / "master_catalog.parquet"
    cat_src = master_path if master_path.exists() else (ROOT / "data" / "catalog.parquet")
    if not cat_src.exists():
        raise FileNotFoundError(f"Catalog not found at {cat_src}")

    cat = pd.read_parquet(cat_src)
    keep_cols = [c for c in RUNTIME_CATALOG_COLS if c in cat.columns]
    cat_slim = cat[keep_cols].copy()
    cat_out = out_dir / "catalog.parquet"
    cat_slim.to_parquet(cat_out, index=False, compression="zstd")

    # 2. Refined conjunction events snapshot
    ev_src = ROOT / "data" / "events.parquet"
    if not ev_src.exists():
        raise FileNotFoundError(f"Events not found at {ev_src}")
    ev = pd.read_parquet(ev_src)
    ev_out = out_dir / "events.parquet"
    ev.to_parquet(ev_out, index=False, compression="zstd")

    # 3. Export pair-grouped XGBoost model as portable JSON (NO pickle!)
    pkl_path = ROOT / "models" / "risk_model.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"Model not found at {pkl_path}")
    bundle = joblib.load(pkl_path)
    model = bundle["model"]
    feat_cols = list(bundle["feature_columns"])
    model_name = str(bundle.get("model_name", "xgboost"))

    model_json_path = out_dir / "risk_model.json"
    feat_json_path = out_dir / "risk_model_features.json"
    if hasattr(model, "save_model"):
        model.save_model(str(model_json_path))
    else:
        raise TypeError(f"Expected XGBoost model with save_model(), got {type(model)}")

    feat_json_path.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "format": "xgboost_json",
                "feature_columns": feat_cols,
                "high_risk_threshold_km": float(bundle.get("high_risk_threshold_km", config.HIGH_RISK_THRESHOLD_KM)),
                "metrics": bundle.get("metrics", {}),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 4. Snapshot metadata (used by UI for age warning & /health verification)
    epoch_max = pd.to_datetime(cat_slim["epoch"], utc=True).max()
    snapshot_dt = epoch_max.to_pydatetime() if pd.notna(epoch_max) else datetime.now(timezone.utc)
    meta = {
        "snapshot_date_utc": snapshot_dt.isoformat(),
        "bundle_built_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_count": int(len(cat_slim)),
        "events_count": int(len(ev)),
        "max_recommended_age_days": 7,
        "model_file": "risk_model.json",
        "model_name": model_name,
    }
    meta_path = out_dir / "snapshot_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Report total size
    sizes = {p.name: round(p.stat().st_size / 1e6, 3) for p in sorted(out_dir.iterdir()) if p.is_file()}
    total_mb = round(sum(sizes.values()), 3)
    print(f"Built app_data/ bundle ({total_mb:.2f} MB total):")
    for fname, mb in sizes.items():
        print(f"  {fname:28s} {mb:6.3f} MB")
    if total_mb >= 30.0:
        raise RuntimeError(f"Bundle exceeded 30 MB target: {total_mb:.2f} MB")
    return {"sizes_mb": sizes, "total_mb": total_mb, "meta": meta}


if __name__ == "__main__":
    build_bundle()
