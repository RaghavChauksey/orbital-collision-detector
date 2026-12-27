"""Build multi-window labeled conjunction events dataset and save to data/events.parquet."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import time

import pandas as pd

import config
from src.detect import detect_conjunctions
from src.features import add_labels
from src.ingest import build_satrecs, filter_valid_epochs, load_catalog, save_catalog


def build_events_dataset(
    n_windows: int = 8,
    window_hours: float = 0.25,
    window_stride_hours: float = 1.5,
    step_seconds: float = config.PROPAGATION_STEP_SECONDS,
    threshold_km: float = config.DISTANCE_THRESHOLD_KM,
    high_risk_threshold_km: float = config.HIGH_RISK_THRESHOLD_KM,
    max_catalog_objects: int | None = None,
    max_candidates_per_window: int = 400,
    output_path: Path = config.EVENTS_PARQUET_PATH,
    force_download: bool = False,
) -> pd.DataFrame:
    """Download/load real CelesTrak catalog and run aliasing-safe 5s detection across multiple windows."""
    t0 = time.perf_counter()
    master_path = config.DATA_DIR / "master_catalog.parquet"
    if not force_download and master_path.exists():
        catalog = pd.read_parquet(master_path)
    else:
        catalog = load_catalog(force_download=force_download)
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    catalog = filter_valid_epochs(catalog, reference_time=now_utc, max_age_days=30.0)
    if max_catalog_objects is not None and len(catalog) > max_catalog_objects:
        catalog = catalog.head(max_catalog_objects).reset_index(drop=True)

    save_catalog(catalog, config.CATALOG_PARQUET_PATH)
    satrecs = build_satrecs(catalog)
    print(f"Loaded {len(catalog):,} valid catalog objects.")
    print(catalog["object_type"].value_counts().to_dict())

    window_frames: list[pd.DataFrame] = []
    for w_idx in range(n_windows):
        win_start = now_utc + timedelta(hours=w_idx * window_stride_hours)
        win_id = f"W{w_idx + 1:02d}_{win_start.strftime('%Y%m%dT%H%MZ')}"
        tw = time.perf_counter()
        events_w = detect_conjunctions(
            catalog_df=catalog,
            start_utc=win_start,
            duration_hours=window_hours,
            step_seconds=step_seconds,
            threshold_km=threshold_km,
            chunk_steps=45,
            satrecs=satrecs,
            window_id=win_id,
            max_candidates=max_candidates_per_window,
            use_safe_coarse_radius=True,
        )
        elapsed_w = time.perf_counter() - tw
        print(f"  [{w_idx + 1}/{n_windows}] {win_id}: {len(events_w)} refined events in {elapsed_w:.1f}s")
        if not events_w.empty:
            window_frames.append(events_w)

    if not window_frames:
        raise RuntimeError("No conjunction events detected across any window.")

    raw_events = pd.concat(window_frames, ignore_index=True)
    dataset = add_labels(raw_events, high_risk_threshold_km=high_risk_threshold_km)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(output_path, index=False)

    pos = int(dataset["high_risk"].sum())
    total = len(dataset)
    print(
        f"Saved {total:,} events ({pos:,} high-risk, {100.0 * pos / total:.1f}%) "
        f"to {output_path} in {time.perf_counter() - t0:.1f}s"
    )
    return dataset


if __name__ == "__main__":
    build_events_dataset()
