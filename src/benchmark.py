"""Benchmark brute-force vs cKDTree (median of 5 repeats, hardware specs, 15 km & production 67.5 km)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import os
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

import config
from src.detect import brute_force_pairs, kdtree_pairs, safe_coarse_radius_km
from src.ingest import build_satrecs, load_catalog, load_saved_catalog
from src.propagate import build_time_grid, propagate_array


def _get_hardware_info() -> dict:
    return {
        "os": f"{platform.system()} {platform.release()}",
        "processor": platform.processor() or "unknown",
        "cpu_count_logical": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def _get_positions_snapshot(n_max: int) -> tuple[np.ndarray, np.ndarray, str]:
    master_path = config.DATA_DIR / "master_catalog.parquet"
    if master_path.exists():
        catalog = load_saved_catalog(master_path)
    elif config.CATALOG_PARQUET_PATH.exists():
        catalog = load_saved_catalog(config.CATALOG_PARQUET_PATH)
    else:
        catalog = load_catalog()

    n_real = len(catalog)
    sample_df = catalog.head(min(n_max, n_real)).reset_index(drop=True)
    satrecs = build_satrecs(sample_df)
    ref_time = datetime.now(timezone.utc)
    _, jd_arr, fr_arr = build_time_grid(ref_time, duration_hours=0.0, step_seconds=60.0)
    pos, _, err = propagate_array(satrecs, jd_arr, fr_arr, dtype=np.float32)
    return pos[0], err[0], f"real CelesTrak catalog ({n_real} objects)"


def _bench_one_radius(
    pts_full: np.ndarray,
    err_full: np.ndarray,
    sizes: tuple[int, ...],
    threshold_km: float,
    repeats: int,
) -> list[dict]:
    results = []
    for n in sizes:
        pts = pts_full[:n]
        errs = err_full[:n]

        # Warm-up pass (not timed) to stabilize cache/allocators
        _ = kdtree_pairs(pts, threshold_km=threshold_km, error_codes=errs)

        bf_times = []
        bf_count = 0
        bf_reps = 3 if n >= 10000 else repeats
        for _ in range(bf_reps):
            t0 = time.perf_counter()
            bf_pairs = brute_force_pairs(pts, threshold_km=threshold_km, error_codes=errs)
            bf_times.append((time.perf_counter() - t0) * 1000.0)
            bf_count = len(bf_pairs)

        kd_times = []
        kd_count = 0
        for _ in range(repeats):
            t0 = time.perf_counter()
            kd_pairs = kdtree_pairs(pts, threshold_km=threshold_km, error_codes=errs)
            kd_times.append((time.perf_counter() - t0) * 1000.0)
            kd_count = len(kd_pairs)

        bf_med = float(np.median(bf_times))
        kd_med = float(np.median(kd_times))
        bf_q1, bf_q3 = np.percentile(bf_times, [25, 75])
        kd_q1, kd_q3 = np.percentile(kd_times, [25, 75])
        speedup = bf_med / kd_med if kd_med > 0 else float("inf")

        results.append(
            {
                "n_objects": int(n),
                "threshold_km": float(threshold_km),
                "bf_repeats": int(bf_reps),
                "kd_repeats": int(repeats),
                "brute_force_ms": round(bf_med, 2),
                "brute_force_iqr_ms": [round(float(bf_q1), 2), round(float(bf_q3), 2)],
                "kdtree_ms": round(kd_med, 2),
                "kdtree_iqr_ms": [round(float(kd_q1), 2), round(float(kd_q3), 2)],
                "speedup_x": round(speedup, 1),
                "brute_force_pairs": int(bf_count),
                "kdtree_pairs": int(kd_count),
                "pairs_match": bool(bf_count == kd_count),
            }
        )
        print(
            f"  [r={threshold_km:4.1f} km] N={n:>5d} | BF med: {bf_med:8.2f} ms (IQR {bf_q1:.1f}-{bf_q3:.1f}) | "
            f"KD med: {kd_med:6.2f} ms (IQR {kd_q1:.1f}-{kd_q3:.1f}) | {speedup:5.1f}x ({kd_count} pairs)"
        )
    return results


def run_benchmark(
    sizes: tuple[int, ...] = (500, 2000, 10000),
    repeats: int = 5,
    chart_path: Path = config.BENCHMARK_CHART_PATH,
    results_path: Path = config.DOCS_DIR / "benchmark_results.json",
) -> dict:
    pts_full, err_full, source = _get_positions_snapshot(max(sizes))
    prod_radius = safe_coarse_radius_km(config.DISTANCE_THRESHOLD_KM, config.PROPAGATION_STEP_SECONDS)
    hw = _get_hardware_info()

    print(f"Benchmarking on {source} | Hardware: {hw['cpu_count_logical']} logical CPUs, Python {hw['python']}")
    print("Production safe coarse radius:", prod_radius, "km")
    res_15 = _bench_one_radius(pts_full, err_full, sizes, threshold_km=15.0, repeats=repeats)
    res_prod = _bench_one_radius(pts_full, err_full, sizes, threshold_km=prod_radius, repeats=repeats)

    payload = {
        "source": source,
        "hardware": hw,
        "repeats_kdtree": repeats,
        "repeats_brute_force_n10k": 3,
        "production_coarse_radius_km": prod_radius,
        "threshold_km": prod_radius,
        "benchmarks_production_radius": res_prod,
        "benchmarks_15km_reference": res_15,
        "benchmarks": res_prod,  # default UI table shows production radius
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot both production coarse radius and 15 km speedup cleanly
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    xs = np.arange(len(sizes))
    labels = [f"{n:,}" for n in sizes]
    bf_vals = [r["brute_force_ms"] for r in res_prod]
    kd_vals = [r["kdtree_ms"] for r in res_prod]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7), dpi=160)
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
    ax1.set_ylabel("Median Runtime / Step (ms, log scale)", color="#e2e8f0")
    ax1.set_title(f"Production Radius ({prod_radius:.1f} km) Runtime", color="#f8fafc", fontweight="bold")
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

    sp_15 = [r["speedup_x"] for r in res_15]
    sp_prod = [r["speedup_x"] for r in res_prod]
    bw = 0.36
    bars_15 = ax2.bar(xs - bw / 2, sp_15, bw, label="15 km reference", color="#38bdf8")
    bars_p = ax2.bar(xs + bw / 2, sp_prod, bw, label=f"{prod_radius:.1f} km prod", color="#22c55e")
    ax2.set_ylim(0, max(sp_15 + sp_prod) * 1.2)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Number of Tracked Objects", color="#e2e8f0")
    ax2.set_ylabel("Median Speedup Factor (×)", color="#e2e8f0")
    ax2.set_title("cKDTree Speedup (Median of 5 Runs)", color="#f8fafc", fontweight="bold")
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    for bars in (bars_15, bars_p):
        for bar in bars:
            sp = bar.get_height()
            ax2.annotate(
                f"{sp:.0f}×",
                xy=(bar.get_x() + bar.get_width() / 2, sp),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#f8fafc",
            )

    fig.suptitle(
        f"Conjunction Screening Benchmark  |  {source}  |  {hw['cpu_count_logical']} CPUs, Python {hw['python']}",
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
