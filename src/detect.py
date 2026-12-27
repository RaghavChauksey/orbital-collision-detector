"""Conjunction detection: brute-force baseline, cKDTree screening, and TCA refinement."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Sequence
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree
from sgp4.api import Satrec, jday

import config
from src.ingest import build_satrecs, compute_tle_age_days
from src.propagate import build_time_grid, iter_propagated_chunks


def _valid_finite_mask(positions_km: np.ndarray, error_codes: np.ndarray | None = None) -> np.ndarray:
    """Return boolean mask of objects with finite positions and zero SGP4 error."""
    finite = np.isfinite(positions_km).all(axis=1)
    if error_codes is not None:
        return finite & (error_codes == 0)
    return finite


def brute_force_pairs(
    positions_km: np.ndarray,
    threshold_km: float = config.DISTANCE_THRESHOLD_KM,
    error_codes: np.ndarray | None = None,
) -> list[tuple[int, int, float]]:
    """O(n^2) pairwise close-approach check on a single timestep (no self/duplicate pairs)."""
    mask = _valid_finite_mask(positions_km, error_codes)
    valid_idx = np.flatnonzero(mask)
    pts = positions_km[valid_idx].astype(np.float64, copy=False)
    n = len(pts)
    if n < 2:
        return []

    thresh_sq = threshold_km * threshold_km
    results: list[tuple[int, int, float]] = []

    # Process in row blocks to keep temporary memory bounded even at n=10000
    block = 256
    for start in range(0, n, block):
        end = min(start + block, n)
        chunk = pts[start:end]
        diff = chunk[:, None, :] - pts[None, :, :]
        dist_sq = np.einsum("ijk,ijk->ij", diff, diff)

        # Keep only upper triangle (j > i)
        for local_r in range(end - start):
            global_r = start + local_r
            row_sq = dist_sq[local_r, global_r + 1 :]
            hits = np.flatnonzero(row_sq <= thresh_sq)
            for h in hits:
                global_c = global_r + 1 + int(h)
                results.append(
                    (int(valid_idx[global_r]), int(valid_idx[global_c]), float(math.sqrt(row_sq[h])))
                )
    return results


def kdtree_pairs(
    positions_km: np.ndarray,
    threshold_km: float = config.DISTANCE_THRESHOLD_KM,
    error_codes: np.ndarray | None = None,
) -> list[tuple[int, int, float]]:
    """Per-timestep cKDTree close-approach screening (no self/duplicate pairs)."""
    mask = _valid_finite_mask(positions_km, error_codes)
    valid_idx = np.flatnonzero(mask)
    pts = positions_km[valid_idx]
    if len(pts) < 2:
        return []

    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=threshold_km, output_type="ndarray")
    if len(pairs) == 0:
        return []

    diffs = pts[pairs[:, 0]].astype(np.float64) - pts[pairs[:, 1]].astype(np.float64)
    dists = np.linalg.norm(diffs, axis=1)
    return [
        (int(valid_idx[p[0]]), int(valid_idx[p[1]]), float(d))
        for p, d in zip(pairs, dists)
    ]


def _sgp4_state(sat: Satrec, dt_utc: datetime) -> tuple[int, np.ndarray, np.ndarray]:
    """Propagate one Satrec in float64 TEME coordinates."""
    sec = dt_utc.second + dt_utc.microsecond / 1_000_000.0
    jd_val, fr_val = jday(dt_utc.year, dt_utc.month, dt_utc.day, dt_utc.hour, dt_utc.minute, sec)
    err, pos, vel = sat.sgp4(jd_val, fr_val)
    return err, np.asarray(pos, dtype=np.float64), np.asarray(vel, dtype=np.float64)


def refine_tca(
    sat_a: Satrec,
    sat_b: Satrec,
    coarse_time_utc: datetime,
    window_seconds: float = config.TCA_REFINE_WINDOW_SECONDS,
) -> dict | None:
    """Refine Time of Closest Approach (TCA) via bounded Brent scalar optimization."""
    if coarse_time_utc.tzinfo is None:
        coarse_time_utc = coarse_time_utc.replace(tzinfo=timezone.utc)

    def separation_km(offset_s: float) -> float:
        t = coarse_time_utc + timedelta(seconds=float(offset_s))
        err_a, pos_a, _ = _sgp4_state(sat_a, t)
        err_b, pos_b, _ = _sgp4_state(sat_b, t)
        if err_a != 0 or err_b != 0:
            return 1e12
        return float(np.linalg.norm(pos_a - pos_b))

    # Coarse sub-grid inside the bracket avoids missing narrow minima
    samples = np.linspace(-window_seconds, window_seconds, 17)
    dists = [separation_km(s) for s in samples]
    best_idx = int(np.argmin(dists))
    if dists[best_idx] >= 1e11:
        return None

    low = float(samples[max(0, best_idx - 1)])
    high = float(samples[min(len(samples) - 1, best_idx + 1)])

    opt = minimize_scalar(
        separation_km,
        bounds=(low, high),
        method="bounded",
        options={"xatol": 1e-2, "maxiter": 60},
    )
    best_offset = float(opt.x) if opt.success else float(samples[best_idx])
    tca_utc = coarse_time_utc + timedelta(seconds=best_offset)

    err_a, pos_a, vel_a = _sgp4_state(sat_a, tca_utc)
    err_b, pos_b, vel_b = _sgp4_state(sat_b, tca_utc)
    if err_a != 0 or err_b != 0:
        return None

    miss_km = float(np.linalg.norm(pos_a - pos_b))
    rel_vel_km_s = float(np.linalg.norm(vel_a - vel_b))
    speed_a = float(np.linalg.norm(vel_a))
    speed_b = float(np.linalg.norm(vel_b))
    if speed_a > 0 and speed_b > 0:
        cos_theta = float(np.clip(np.dot(vel_a, vel_b) / (speed_a * speed_b), -1.0, 1.0))
        crossing_angle_deg = float(math.degrees(math.acos(cos_theta)))
    else:
        crossing_angle_deg = 0.0

    alt_a_km = float(np.linalg.norm(pos_a)) - config.EARTH_RADIUS_KM
    alt_b_km = float(np.linalg.norm(pos_b)) - config.EARTH_RADIUS_KM

    return {
        "tca_utc": tca_utc,
        "miss_distance_km": miss_km,
        "relative_velocity_km_s": rel_vel_km_s,
        "crossing_angle_deg": crossing_angle_deg,
        "alt_a_km": alt_a_km,
        "alt_b_km": alt_b_km,
        "pos_a_x": float(pos_a[0]),
        "pos_a_y": float(pos_a[1]),
        "pos_a_z": float(pos_a[2]),
        "pos_b_x": float(pos_b[0]),
        "pos_b_y": float(pos_b[1]),
        "pos_b_z": float(pos_b[2]),
    }


def safe_coarse_radius_km(
    target_threshold_km: float,
    step_seconds: float,
    max_rel_speed_km_s: float = config.MAX_REL_SPEED_KM_S,
) -> float:
    """Velocity-aware coarse screening bound preventing mid-step head-on misses.

    In step_seconds, two head-on LEO objects at up to max_rel_speed_km_s can close
    by max_rel_speed_km_s * step_seconds; worst-case distance from the nearest grid
    snapshot to true mid-step TCA is half of that displacement.
    """
    return float(target_threshold_km) + 0.5 * float(max_rel_speed_km_s) * float(step_seconds)


def detect_conjunctions(
    catalog_df: pd.DataFrame,
    start_utc: datetime,
    duration_hours: float = config.DEFAULT_WINDOW_HOURS,
    step_seconds: float = config.PROPAGATION_STEP_SECONDS,
    threshold_km: float = config.DISTANCE_THRESHOLD_KM,
    chunk_steps: int = 60,
    satrecs: Sequence[Satrec] | None = None,
    window_id: str | None = None,
    refine_window_seconds: float = config.TCA_REFINE_WINDOW_SECONDS,
    max_candidates: int | None = None,
    use_safe_coarse_radius: bool = True,
) -> pd.DataFrame:
    """Screen a catalog over a time window with velocity-aware cKDTree radius and Brent TCA refinement."""
    if start_utc.tzinfo is None:
        start_utc = start_utc.replace(tzinfo=timezone.utc)
    else:
        start_utc = start_utc.astimezone(timezone.utc)

    if len(catalog_df) < 2:
        return pd.DataFrame()

    if satrecs is None:
        satrecs = build_satrecs(catalog_df)

    coarse_radius_km = (
        safe_coarse_radius_km(threshold_km, step_seconds)
        if use_safe_coarse_radius
        else float(threshold_km)
    )

    times, jd_arr, fr_arr = build_time_grid(
        start_utc=start_utc,
        duration_hours=duration_hours,
        step_seconds=step_seconds,
    )

    # Deduplicate adjacent-timestep hits by keeping the minimum coarse encounter per pair
    best_candidates: dict[tuple[int, int], tuple[float, datetime]] = {}
    for _, chunk_times, positions, _, errors in iter_propagated_chunks(
        satrecs, times, jd_arr, fr_arr, chunk_steps=chunk_steps, dtype=np.float32
    ):
        for step_idx, step_time in enumerate(chunk_times):
            pairs = kdtree_pairs(
                positions[step_idx],
                threshold_km=coarse_radius_km,
                error_codes=errors[step_idx],
            )
            for i, j, dist_km in pairs:
                key = (i, j) if i < j else (j, i)
                prev = best_candidates.get(key)
                if prev is None or dist_km < prev[0]:
                    best_candidates[key] = (dist_km, step_time)

    if not best_candidates:
        return pd.DataFrame()

    candidate_items = sorted(best_candidates.items(), key=lambda kv: kv[1][0])
    if max_candidates is not None:
        candidate_items = candidate_items[:max_candidates]

    tle_ages = compute_tle_age_days(catalog_df["epoch"], start_utc).to_numpy(dtype=np.float64)
    norad_ids = catalog_df["norad_id"].to_numpy()
    names = catalog_df["name"].to_numpy()
    obj_types = catalog_df["object_type"].to_numpy()
    eccs = catalog_df["eccentricity"].to_numpy(dtype=np.float64)
    incs = catalog_df["inclination_deg"].to_numpy(dtype=np.float64)
    mms = catalog_df["mean_motion_rev_day"].to_numpy(dtype=np.float64)

    records: list[dict] = []
    win_tag = window_id or start_utc.strftime("%Y%m%dT%H%MZ")

    for (i, j), (coarse_dist_km, coarse_time) in candidate_items:
        refined = refine_tca(
            satrecs[i],
            satrecs[j],
            coarse_time_utc=coarse_time,
            window_seconds=refine_window_seconds,
        )
        if refined is None:
            continue

        # Canonical order: lower NORAD ID first
        if int(norad_ids[i]) > int(norad_ids[j]):
            a, b = j, i
            pos_a_x, pos_a_y, pos_a_z = refined["pos_b_x"], refined["pos_b_y"], refined["pos_b_z"]
            pos_b_x, pos_b_y, pos_b_z = refined["pos_a_x"], refined["pos_a_y"], refined["pos_a_z"]
            alt_a_km, alt_b_km = refined["alt_b_km"], refined["alt_a_km"]
        else:
            a, b = i, j
            pos_a_x, pos_a_y, pos_a_z = refined["pos_a_x"], refined["pos_a_y"], refined["pos_a_z"]
            pos_b_x, pos_b_y, pos_b_z = refined["pos_b_x"], refined["pos_b_y"], refined["pos_b_z"]
            alt_a_km, alt_b_km = refined["alt_a_km"], refined["alt_b_km"]

        # Skip non-physical sub-surface anomalies from corrupted TLEs
        if alt_a_km < 120.0 or alt_b_km < 120.0:
            continue

        # When using a widened velocity-aware coarse radius, keep only true hits <= threshold_km
        if use_safe_coarse_radius and refined["miss_distance_km"] > threshold_km:
            continue

        records.append(
            {
                "event_id": f"{win_tag}_{int(norad_ids[a])}_{int(norad_ids[b])}",
                "window_id": win_tag,
                "window_start_utc": start_utc.isoformat(),
                "norad_a": int(norad_ids[a]),
                "name_a": str(names[a]),
                "type_a": str(obj_types[a]),
                "norad_b": int(norad_ids[b]),
                "name_b": str(names[b]),
                "type_b": str(obj_types[b]),
                "tca_utc": refined["tca_utc"].isoformat(),
                "coarse_miss_km": round(float(coarse_dist_km), 4),
                "miss_distance_km": round(float(refined["miss_distance_km"]), 4),
                "relative_velocity_km_s": round(float(refined["relative_velocity_km_s"]), 4),
                "crossing_angle_deg": round(float(refined["crossing_angle_deg"]), 2),
                "alt_a_km": round(float(alt_a_km), 2),
                "alt_b_km": round(float(alt_b_km), 2),
                "ecc_a": float(eccs[a]),
                "ecc_b": float(eccs[b]),
                "inc_a_deg": float(incs[a]),
                "inc_b_deg": float(incs[b]),
                "mean_motion_a": float(mms[a]),
                "mean_motion_b": float(mms[b]),
                "tle_age_a_days": round(float(abs(tle_ages[a])), 3),
                "tle_age_b_days": round(float(abs(tle_ages[b])), 3),
                "pos_a_x": round(pos_a_x, 3),
                "pos_a_y": round(pos_a_y, 3),
                "pos_a_z": round(pos_a_z, 3),
                "pos_b_x": round(pos_b_x, 3),
                "pos_b_y": round(pos_b_y, 3),
                "pos_b_z": round(pos_b_z, 3),
            }
        )

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame.from_records(records)
    return df.sort_values("miss_distance_km", ascending=True).reset_index(drop=True)
