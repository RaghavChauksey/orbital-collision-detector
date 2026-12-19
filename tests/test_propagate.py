"""Tests for single-object and vectorized SGP4 propagation."""

from datetime import timezone
import numpy as np

import config
from src.ingest import build_satrecs, parse_tle_file
from src.propagate import (
    build_time_grid,
    iter_propagated_chunks,
    propagate_array,
    propagate_object_track,
    propagate_single,
    validate_leo_state,
)

SAMPLE_TLE = config.TEST_FIXTURES_DIR / "sample.tle"


def test_iss_single_propagation_is_valid_leo():
    df = parse_tle_file(SAMPLE_TLE, source_group="stations")
    iss = df.loc[df["norad_id"] == 25544]
    if iss.empty:
        iss = df.iloc[[0]]
    sat = build_satrecs(iss)[0]
    epoch_dt = iss.iloc[0]["epoch"].to_pydatetime().astimezone(timezone.utc)
    pos, vel = propagate_single(sat, epoch_dt)
    check = validate_leo_state(pos, vel)
    assert pos.shape == (3,)
    assert vel.shape == (3,)
    assert 300.0 <= check["altitude_km"] <= 550.0
    assert 7.0 <= check["speed_km_s"] <= 8.2


def test_vectorized_propagation_matches_single_and_uses_float32():
    df = parse_tle_file(SAMPLE_TLE, source_group="stations").head(5)
    satrecs = build_satrecs(df)
    start = df.iloc[0]["epoch"].to_pydatetime().astimezone(timezone.utc)
    times, jd_arr, fr_arr = build_time_grid(start, duration_hours=0.1, step_seconds=60.0)

    pos, vel, err = propagate_array(satrecs, jd_arr, fr_arr, dtype=np.float32)
    assert pos.shape == (len(times), len(satrecs), 3)
    assert vel.shape == (len(times), len(satrecs), 3)
    assert pos.dtype == np.float32
    assert vel.dtype == np.float32
    assert (err == 0).all()

    pos_single, vel_single = propagate_single(satrecs[0], times[0])
    assert np.allclose(pos[0, 0], pos_single, atol=1e-2)
    assert np.allclose(vel[0, 0], vel_single, atol=1e-3)


def test_iter_propagated_chunks_covers_all_steps():
    df = parse_tle_file(SAMPLE_TLE, source_group="stations").head(4)
    satrecs = build_satrecs(df)
    start = df.iloc[0]["epoch"].to_pydatetime().astimezone(timezone.utc)
    times, jd_arr, fr_arr = build_time_grid(start, duration_hours=0.2, step_seconds=60.0)

    collected = 0
    for _, chunk_times, pos, _, _ in iter_propagated_chunks(
        satrecs, times, jd_arr, fr_arr, chunk_steps=4, dtype=np.float32
    ):
        assert pos.dtype == np.float32
        collected += len(chunk_times)
    assert collected == len(times)


def test_propagate_object_track():
    df = parse_tle_file(SAMPLE_TLE, source_group="stations").head(1)
    sat = build_satrecs(df)[0]
    start = df.iloc[0]["epoch"].to_pydatetime().astimezone(timezone.utc)
    track = propagate_object_track(sat, start, duration_minutes=20.0, step_seconds=120.0)
    assert len(track) >= 10
    assert {"x_km", "y_km", "z_km", "altitude_km", "speed_km_s"}.issubset(track.columns)
