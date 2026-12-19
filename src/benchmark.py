"""Benchmark brute-force vs cKDTree conjunction screening on 500, 2000, and 10000 objects."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.detect import brute_force_pairs, kdtree_pairs
from src.ingest import build_satrecs, load_catalog, load_saved_catalog
from src.propagate import build_time_grid, propagate_array


def _get_positions_snapshot(n_max: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Load real catalog positions for a single snapshot (padded only if catalog < n_max)."""
    if config.CATALOG_PARQUET_PATH.exists():
        catalog = load_saved_catalog(config.CATALOG_PARQUET_PATH)
    else:
        catalog = load_catalog()

    n_real = len(catalog)
    sample_df = catalog.head(min(n_max, n_real)).reset_index(drop=True)
    satrecs = build_satrecs(sample_df)
    ref_time = datetime.now(timezone.utc)
    _, jd_arr, fr_arr = build_time_grid(ref_time, duration_hours=0.0, step_seconds=60.0)
    pos, _, err = propagate_array(satrecs, jd_arr, fr_arr, dtype=np.float32)
    pts = pos[0]
    codes = err[0]

    source = f"real CelesTrak catalog ({n_real} objects)"
    if len(pts) < n_max:
        rng = np.random.default_rng(42)
        needed = n_max - len(pts)
        # Sample synthetic LEO shell points only as a fallback when catalog is smaller than target N
        theta = rng.uniform(0, 2 * np.pi, needed)
        phi = np.arccos(rng.uniform(-1, 1, needed))
        r = rng.uniform(config.EARTH_RADIUS_KM + 400, config.EARTH_RADIUS_KM + 1200, needed)
        syn = np.column_stack([
            r * np.sin(phi) * np.cos(theta),
            r * np.sin(phi) * np.sin(theta),
            r * np.cos(phi),
        ]).astype(np.float32)
        pts = np.vstack([pts, syn])
        codes = np.concatenate([codes, np.zeros(needed, dtype=np.int8)])
        source = f"real ({n_real}) + synthetic LEO padding"

    return pts, codes, source


def run_benchmark(
    sizes: tuple[int, ...] = (500, 2000, 10000),
    threshold_km: float = config.DISTANCE_THRESHOLD_KM,
    repeats: int = 3,
    chart_path: Path = config.BENCHMARK_CHART_PATH,
    results_path: Path = config.DOCS_DIR / "benchmark_results.json",
) -> dict:
    """Measure median per-timestep runtime for brute-force vs cKDTree and save chart."""
    pts_full, err_full, source = _get_positions_snapshot(max(sizes))
    results: list[dict] = []

    for n in sizes:
        pts = pts_full[:n]
        errs = err_full[:n]

        bf_times = []
        bf_count = 0
        for _ in range(1 if n >= 10000 else repeats):
            t0 = time.perf_counter()
            bf_pairs = brute_force_pairs(pts, threshold_km=threshold_km, error_codes=errs)
            bf_times.append(time.perf_counter() - t0)
            bf_count = len(bf_pairs)

        kd_times = []
        kd_count = 0
        for _ in range(repeats):
            t0 = time.perf_counter()
            kd_pairs = kdtree_pairs(pts, threshold_km=threshold_km, error_codes=errs)
            kd_times.append(time.perf_counter() - t0)
            kd_count = len(kd_pairs)

        bf_ms = float(np.median(bf_times) * 1000.0)
        kd_ms = float(np.median(kd_times) * 1000.0)
        speedup = bf_ms / kd_ms if kd_ms > 0 else float("inf")

        results.append(
            {
                "n_objects": int(n),
                "brute_force_ms": round(bf_ms, 2),
                "kdtree_ms": round(kd_ms, 2),
                "speedup_x": round(speedup, 1),
                "brute_force_pairs": int(bf_count),
                "kdtree_pairs": int(kd_count),
                "pairs_match": bool(bf_count == kd_count),
            }
        )
        print(
            f"N={n:>5d} | Brute-force: {bf_ms:8.2f} ms ({bf_count} pairs) | "
            f"cKDTree: {kd_ms:6.2f} ms ({kd_count} pairs) | Speedup: {speedup:5.1f}x"
        )

    payload = {
        "threshold_km": threshold_km,
        "source": source,
        "repeats": repeats,
        "benchmarks": results,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot benchmark chart
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    xs = np.arange(len(results))
    labels = [f"{r['n_objects']:,}" for r in results]
    bf_vals = [r["brute_force_ms"] for r in results]
    kd_vals = [r["kdtree_ms"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.6)

    width = 0.36
    b1 = ax1.bar(xs - width / 2, bf_vals, width, label="Brute Force O(n²)", color="#f97316")
    b2 = ax1.bar(xs + width / 2, kd_vals, width, label="cKDTree", color="#38bdf8")
    ax1.set_yscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Number of Tracked Objects", color="#e2e8f0")
    ax1.set_ylabel("Runtime per Timestep (ms, log scale)", color="#e2e8f0")
    ax1.set_title("Per-Timestep Screening Runtime", color="#f8fafc", fontweight="bold")
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}" if h < 100 else f"{h:.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#f8fafc",
            )

    speedups = [r["speedup_x"] for r in results]
    bars_sp = ax2.bar(labels, speedups, width=0.45, color="#22c55e")
    ax2.set_ylim(0, max(speedups) * 1.18)
    ax2.set_xlabel("Number of Tracked Objects", color="#e2e8f0")
    ax2.set_ylabel("Speedup Factor (×)", color="#e2e8f0")
    ax2.set_title("cKDTree Speedup over Brute Force", color="#f8fafc", fontweight="bold")
    for bar, sp in zip(bars_sp, speedups):
        ax2.annotate(
            f"{sp:.1f}×",
            xy=(bar.get_x() + bar.get_width() / 2, sp),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#bbf7d0",
        )

    fig.suptitle(
        f"Conjunction Screening Benchmark  |  Threshold: {threshold_km:.0f} km  |  Source: {source}",
        color="#cbd5e1",
        fontsize=10,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(chart_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved benchmark chart to {chart_path}")
    return payload


if __name__ == "__main__":
    run_benchmark()
