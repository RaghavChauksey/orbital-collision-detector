"""FastAPI service serving conjunction detections, object details, and ML risk rankings."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from sgp4.api import Satrec

import config
from api.schemas import (
    ConjunctionEvent,
    ConjunctionListResponse,
    HealthResponse,
    ObjectDetailResponse,
    OrbitPoint,
    RiskRankingResponse,
)
from src.features import add_features
from src.ingest import load_saved_catalog
from src.model import load_model_bundle, predict_risk_scores
from src.propagate import propagate_object_track


def _load_app_state(app: FastAPI) -> None:
    """Load trained model, events dataset, and catalog once at startup."""
    bundle = load_model_bundle(config.MODEL_ARTIFACT_PATH)
    app.state.model_bundle = bundle
    app.state.model_name = bundle["model_name"] if bundle else "rule_based_fallback"

    if config.EVENTS_PARQUET_PATH.exists():
        events_df = pd.read_parquet(config.EVENTS_PARQUET_PATH)
        events_df = add_features(events_df)
        events_df["risk_score"] = predict_risk_scores(events_df, bundle)
        events_df["_tca_dt"] = pd.to_datetime(events_df["tca_utc"], utc=True)
        if "high_risk" not in events_df.columns:
            events_df["high_risk"] = (
                events_df["miss_distance_km"] <= config.HIGH_RISK_THRESHOLD_KM
            ).astype(int)
        events_df = events_df.sort_values("risk_score", ascending=False).reset_index(drop=True)
    else:
        events_df = pd.DataFrame()

    app.state.events_df = events_df

    if config.CATALOG_PARQUET_PATH.exists():
        catalog_df = load_saved_catalog(config.CATALOG_PARQUET_PATH)
        catalog_index = {int(row.norad_id): row for row in catalog_df.itertuples(index=False)}
    else:
        catalog_df = pd.DataFrame()
        catalog_index = {}

    app.state.catalog_df = catalog_df
    app.state.catalog_index = catalog_index


def _row_to_event(row: dict) -> ConjunctionEvent:
    return ConjunctionEvent(
        event_id=str(row["event_id"]),
        window_id=str(row["window_id"]),
        norad_a=int(row["norad_a"]),
        name_a=str(row["name_a"]),
        type_a=str(row["type_a"]),
        norad_b=int(row["norad_b"]),
        name_b=str(row["name_b"]),
        type_b=str(row["type_b"]),
        tca_utc=str(row["tca_utc"]),
        coarse_miss_km=float(row["coarse_miss_km"]),
        miss_distance_km=float(row["miss_distance_km"]),
        relative_velocity_km_s=float(row["relative_velocity_km_s"]),
        crossing_angle_deg=float(row["crossing_angle_deg"]),
        alt_a_km=float(row["alt_a_km"]),
        alt_b_km=float(row["alt_b_km"]),
        tle_age_a_days=float(row["tle_age_a_days"]),
        tle_age_b_days=float(row["tle_age_b_days"]),
        pc_proxy=float(row.get("pc_proxy", 0.0)),
        risk_score=float(row.get("risk_score", 0.0)),
        high_risk=int(row.get("high_risk", 0)),
        pos_a_x=float(row["pos_a_x"]),
        pos_a_y=float(row["pos_a_y"]),
        pos_a_z=float(row["pos_a_z"]),
        pos_b_x=float(row["pos_b_x"]),
        pos_b_y=float(row["pos_b_y"]),
        pos_b_z=float(row["pos_b_z"]),
    )


def _df_to_events(df: pd.DataFrame) -> list[ConjunctionEvent]:
    if df.empty:
        return []
    return [_row_to_event(rec) for rec in df.to_dict(orient="records")]


def _parse_iso_utc(raw: str, param_name: str) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(raw)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid ISO-8601 timestamp for '{param_name}': {raw}",
        ) from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_app_state(app)
    yield


app = FastAPI(
    title="Orbital Collision Risk Detector API",
    description=(
        "Serves satellite/debris conjunction events detected with SGP4 + cKDTree "
        "and ranked by an ML risk model. Note: TLE accuracy is km-level without covariance data."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    events_df: pd.DataFrame = app.state.events_df
    catalog_df: pd.DataFrame = app.state.catalog_df
    return HealthResponse(
        status="ok",
        model_loaded=app.state.model_bundle is not None,
        model_name=app.state.model_name,
        events_count=int(len(events_df)),
        catalog_count=int(len(catalog_df)),
    )


@app.get("/conjunctions", response_model=ConjunctionListResponse)
def list_conjunctions(
    min_risk: float = Query(default=0.0, ge=0.0, le=1.0),
    max_distance_km: Optional[float] = Query(default=None, gt=0.0, le=500.0),
    start_time: Optional[str] = Query(default=None, description="ISO-8601 UTC start filter"),
    end_time: Optional[str] = Query(default=None, description="ISO-8601 UTC end filter"),
    object_type: Optional[str] = Query(
        default=None,
        description="Filter events involving this object type (payload, station, rocket_body, debris)",
    ),
    limit: int = Query(default=config.DEFAULT_PAGE_LIMIT, ge=1, le=config.MAX_PAGE_LIMIT),
    offset: int = Query(default=0, ge=0),
) -> ConjunctionListResponse:
    df: pd.DataFrame = app.state.events_df
    if df.empty:
        return ConjunctionListResponse(total=0, offset=offset, limit=limit, items=[])

    filtered = df
    if min_risk > 0.0:
        filtered = filtered.loc[filtered["risk_score"] >= min_risk]
    if max_distance_km is not None:
        filtered = filtered.loc[filtered["miss_distance_km"] <= max_distance_km]
    if start_time:
        ts_start = _parse_iso_utc(start_time, "start_time")
        filtered = filtered.loc[filtered["_tca_dt"] >= ts_start]
    if end_time:
        ts_end = _parse_iso_utc(end_time, "end_time")
        filtered = filtered.loc[filtered["_tca_dt"] <= ts_end]
    if object_type:
        target_type = object_type.strip().lower()
        allowed = {"payload", "station", "rocket_body", "debris"}
        if target_type not in allowed:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid object_type '{object_type}'. Expected one of: {sorted(allowed)}",
            )
        filtered = filtered.loc[
            (filtered["type_a"].str.lower() == target_type)
            | (filtered["type_b"].str.lower() == target_type)
        ]

    total = int(len(filtered))
    page = filtered.iloc[offset : offset + limit]
    return ConjunctionListResponse(
        total=total,
        offset=offset,
        limit=limit,
        items=_df_to_events(page),
    )


@app.get("/risk-ranking", response_model=RiskRankingResponse)
def risk_ranking(
    top_k: int = Query(default=20, ge=1, le=200),
) -> RiskRankingResponse:
    df: pd.DataFrame = app.state.events_df
    if df.empty:
        return RiskRankingResponse(model_name=app.state.model_name, top_k=top_k, items=[])

    top = df.head(top_k)
    return RiskRankingResponse(
        model_name=app.state.model_name,
        top_k=int(len(top)),
        items=_df_to_events(top),
    )


@app.get("/object/{norad_id}", response_model=ObjectDetailResponse)
def get_object(
    norad_id: int,
    include_orbit: bool = Query(default=True),
    orbit_minutes: float = Query(default=95.0, ge=10.0, le=180.0),
    orbit_ref_time: Optional[str] = Query(default=None),
) -> ObjectDetailResponse:
    catalog_index: dict = app.state.catalog_index
    row = catalog_index.get(norad_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"NORAD ID {norad_id} not found in catalog.")

    events_df: pd.DataFrame = app.state.events_df
    if events_df.empty:
        obj_events = pd.DataFrame()
    else:
        obj_events = events_df.loc[
            (events_df["norad_a"] == norad_id) | (events_df["norad_b"] == norad_id)
        ].head(50)

    orbit_points: list[OrbitPoint] = []
    if include_orbit:
        ref_dt = (
            _parse_iso_utc(orbit_ref_time, "orbit_ref_time").to_pydatetime()
            if orbit_ref_time
            else datetime.now(timezone.utc)
        )
        sat = Satrec.twoline2rv(row.line1, row.line2)
        track_df = propagate_object_track(
            sat,
            start_utc=ref_dt,
            duration_minutes=orbit_minutes,
            step_seconds=120.0,
        )
        orbit_points = [OrbitPoint(**rec) for rec in track_df.to_dict(orient="records")]

    return ObjectDetailResponse(
        norad_id=int(row.norad_id),
        name=str(row.name),
        object_type=str(row.object_type),
        epoch=str(row.epoch),
        inclination_deg=float(row.inclination_deg),
        eccentricity=float(row.eccentricity),
        mean_motion_rev_day=float(row.mean_motion_rev_day),
        altitude_km=float(row.altitude_km),
        conjunction_count=int(len(obj_events)),
        conjunctions=_df_to_events(obj_events),
        orbit_track=orbit_points,
    )
