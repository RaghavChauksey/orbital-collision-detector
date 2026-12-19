"""Single-object and vectorized SGP4 propagation in the TEME frame (km, km/s)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
from sgp4.api import Satrec, SatrecArray, jday

import config


def build_time_grid(
    start_utc: datetime,
    duration_hours: float = config.DEFAULT_WINDOW_HOURS,
    step_seconds: float = config.PROPAGATION_STEP_SECONDS,
) -> tuple[list[datetime], np.ndarray, np.ndarray]:
    """Build UTC datetimes and matching SGP4 Julian-date arrays (jd, fr)."""
    if start_utc.tzinfo is None:
        start_utc = start_utc.replace(tzinfo=timezone.utc)
    else:
        start_utc = start_utc.astimezone(timezone.utc)

    total_seconds = duration_hours * 3600.0
    n_steps = int(round(total_seconds / step_seconds)) + 1
    times = [start_utc + timedelta(seconds=i * step_seconds) for i in range(n_steps)]

    jd_list = np.empty(n_steps, dtype=np.float64)
    fr_list = np.empty(n_steps, dtype=np.float64)
    for i, dt in enumerate(times):
        sec = dt.second + dt.microsecond / 1_000_000.0
        jd_val, fr_val = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, sec)
        jd_list[i] = jd_val
        fr_list[i] = fr_val

    return times, jd_list, fr_list


def propagate_single(
    satrec: Satrec,
    dt_utc: datetime,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate a single Satrec to dt_utc in TEME frame (position km, velocity km/s)."""
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    else:
        dt_utc = dt_utc.astimezone(timezone.utc)

    sec = dt_utc.second + dt_utc.microsecond / 1_000_000.0
    jd_val, fr_val = jday(dt_utc.year, dt_utc.month, dt_utc.day, dt_utc.hour, dt_utc.minute, sec)
    error_code, position_km, velocity_km_s = satrec.sgp4(jd_val, fr_val)
    if error_code != 0:
        raise RuntimeError(f"SGP4 propagation failed for NORAD {satrec.satnum} (code {error_code}).")

    return np.asarray(position_km, dtype=np.float64), np.asarray(velocity_km_s, dtype=np.float64)


def validate_leo_state(position_km: np.ndarray, velocity_km_s: np.ndarray) -> dict[str, float | bool]:
    """Validate that a propagated LEO satellite (e.g. ISS) has realistic altitude and speed."""
    radius_km = float(np.linalg.norm(position_km))
    altitude_km = radius_km - config.EARTH_RADIUS_KM
    speed_km_s = float(np.linalg.norm(velocity_km_s))
    valid_alt = 300.0 <= altitude_km <= 550.0
    valid_speed = 7.2 <= speed_km_s <= 8.1
    return {
        "radius_km": round(radius_km, 3),
        "altitude_km": round(altitude_km, 3),
        "speed_km_s": round(speed_km_s, 4),
        "is_valid_iss_regime": bool(valid_alt and valid_speed),
    }


def propagate_array(
    satrecs: Sequence[Satrec],
    jd_array: np.ndarray,
    fr_array: np.ndarray,
    dtype: np.dtype = np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized propagation with SatrecArray.

    Returns arrays shaped ``(n_times, n_sats, 3)`` for position (km) and velocity (km/s),
    and ``(n_times, n_sats)`` for integer SGP4 error codes.
    """
    sat_array = SatrecArray(list(satrecs))
    # SatrecArray.sgp4 returns (n_sats, n_times, 3); transpose to (n_times, n_sats, 3)
    errors, positions, velocities = sat_array.sgp4(jd_array, fr_array)
    positions_t = np.transpose(positions, (1, 0, 2)).astype(dtype, copy=False)
    velocities_t = np.transpose(velocities, (1, 0, 2)).astype(dtype, copy=False)
    errors_t = np.transpose(errors, (1, 0)).astype(np.int8, copy=False)
    return positions_t, velocities_t, errors_t


def iter_propagated_chunks(
    satrecs: Sequence[Satrec],
    times: Sequence[datetime],
    jd_array: np.ndarray,
    fr_array: np.ndarray,
    chunk_steps: int = 60,
    dtype: np.dtype = np.float32,
) -> Iterator[tuple[int, list[datetime], np.ndarray, np.ndarray, np.ndarray]]:
    """Yield time-chunked float32 TEME states to keep peak RAM bounded on large catalogs."""
    sat_array = SatrecArray(list(satrecs))
    n_times = len(jd_array)

    for start_idx in range(0, n_times, chunk_steps):
        end_idx = min(start_idx + chunk_steps, n_times)
        errors, positions, velocities = sat_array.sgp4(jd_array[start_idx:end_idx], fr_array[start_idx:end_idx])
        yield (
            start_idx,
            list(times[start_idx:end_idx]),
            np.transpose(positions, (1, 0, 2)).astype(dtype, copy=False),
            np.transpose(velocities, (1, 0, 2)).astype(dtype, copy=False),
            np.transpose(errors, (1, 0)).astype(np.int8, copy=False),
        )


def propagate_object_track(
    satrec: Satrec,
    start_utc: datetime,
    duration_minutes: float = 95.0,
    step_seconds: float = 60.0,
) -> pd.DataFrame:
    """Propagate one object over an orbit window for 3D visualization."""
    times, jd_arr, fr_arr = build_time_grid(
        start_utc=start_utc,
        duration_hours=duration_minutes / 60.0,
        step_seconds=step_seconds,
    )
    pos, vel, err = propagate_array([satrec], jd_arr, fr_arr, dtype=np.float32)
    pos = pos[:, 0, :]
    vel = vel[:, 0, :]
    valid = err[:, 0] == 0
    radii = np.linalg.norm(pos, axis=1)
    speeds = np.linalg.norm(vel, axis=1)

    return pd.DataFrame(
        {
            "timestamp": [t.isoformat() for i, t in enumerate(times) if valid[i]],
            "x_km": pos[valid, 0].astype(float),
            "y_km": pos[valid, 1].astype(float),
            "z_km": pos[valid, 2].astype(float),
            "altitude_km": (radii[valid] - config.EARTH_RADIUS_KM).astype(float),
            "speed_km_s": speeds[valid].astype(float),
        }
    )
