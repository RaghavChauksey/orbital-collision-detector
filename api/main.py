"""FastAPI service serving conjunction detections, object details, and ML risk rankings."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from sgp4.api import Satrec

import config
from api.schemas import (
    CatalogSummaryItem,
    ConjunctionEvent,
    ConjunctionListResponse,
    CustomObjectCreate,
    HealthResponse,
    MaterialItem,
    MaterialListResponse,
    ObjectDetailResponse,
    OrbitPoint,
    PairAnalysisRequest,
    PairAnalysisResponse,
    RiskRankingResponse,
)
from src.detect import refine_tca
from src.features import add_features, compute_pc_proxy
from src.geo import describe_ground_point
from src.ingest import compute_tle_age_days, load_saved_catalog
from src.materials import (
    build_materials_list,
    estimate_custom_object_risk,
    load_custom_objects,
    save_custom_objects,
)
from src.model import load_model_bundle, predict_risk_scores
from src.propagate import build_time_grid, propagate_array, propagate_object_track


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
    app.state.custom_objects = load_custom_objects(config.CUSTOM_OBJECTS_JSON_PATH)

    snapshot_date_utc: str | None = None
    if config.SNAPSHOT_META_PATH.exists():
        try:
            meta = json.loads(config.SNAPSHOT_META_PATH.read_text(encoding="utf-8"))
            snapshot_date_utc = meta.get("snapshot_date_utc")
        except Exception:
            snapshot_date_utc = None
    elif not catalog_df.empty and "epoch" in catalog_df.columns:
        max_ep = pd.to_datetime(catalog_df["epoch"], utc=True).max()
        snapshot_date_utc = max_ep.isoformat() if pd.notna(max_ep) else None
    app.state.snapshot_date_utc = snapshot_date_utc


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
    if catalog_df.empty or len(catalog_df) == 0:
        raise HTTPException(
            status_code=503,
            detail=f"Runtime bundle missing or catalog empty (DATA_DIR={config.DATA_DIR}).",
        )

    snap_str: str | None = getattr(app.state, "snapshot_date_utc", None)
    snap_age_days: float | None = None
    snap_stale = False
    if snap_str:
        snap_dt = pd.Timestamp(snap_str)
        if snap_dt.tzinfo is None:
            snap_dt = snap_dt.tz_localize("UTC")
        snap_age_days = round(
            max(0.0, (pd.Timestamp(datetime.now(timezone.utc)) - snap_dt).total_seconds() / 86400.0),
            2,
        )
        snap_stale = bool(snap_age_days > config.MAX_SNAPSHOT_AGE_DAYS)

    return HealthResponse(
        status="ok",
        model_loaded=app.state.model_bundle is not None,
        model_name=app.state.model_name,
        events_count=int(len(events_df)),
        catalog_count=int(len(catalog_df)),
        snapshot_date_utc=snap_str,
        snapshot_age_days=snap_age_days,
        snapshot_stale=snap_stale,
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


@app.get("/materials", response_model=MaterialListResponse)
def list_materials(
    limit: int = Query(default=200, ge=1, le=500),
    search: Optional[str] = Query(default=None),
    risk_level: Optional[str] = Query(default=None),
    object_type: Optional[str] = Query(default=None),
) -> MaterialListResponse:
    custom_items: list[dict] = getattr(app.state, "custom_objects", [])
    has_filters = bool(search or risk_level or object_type)
    items = build_materials_list(
        catalog_df=app.state.catalog_df,
        events_df=app.state.events_df,
        custom_objects=custom_items,
        limit=500 if has_filters else limit,
    )

    if search:
        q = search.strip().lower()
        items = [it for it in items if q in it["name"].lower() or q in it["path"].lower()]
    if risk_level:
        rl = risk_level.strip().lower()
        items = [it for it in items if it["risk_level"].lower() == rl]
    if object_type:
        ot = object_type.strip().lower()
        items = [it for it in items if it["object_type"].lower() == ot]

    custom_count = sum(1 for it in items if it.get("is_custom"))
    trimmed = items[:limit]
    return MaterialListResponse(
        total=len(items),
        custom_count=custom_count,
        items=[MaterialItem(**it) for it in trimmed],
    )


@app.post("/custom-objects", response_model=MaterialItem, status_code=201)
def create_custom_object(payload: CustomObjectCreate) -> MaterialItem:
    allowed = {"payload", "station", "rocket_body", "debris", "custom"}
    obj_type = payload.object_type.strip().lower()
    if obj_type not in allowed:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid object_type '{payload.object_type}'. Allowed: {sorted(allowed)}",
        )

    item = estimate_custom_object_risk(
        name=payload.name,
        object_type=obj_type,
        height_km=payload.height_km,
        speed_km_s=payload.speed_km_s,
        inclination_deg=payload.inclination_deg,
        radius_m=payload.radius_m,
        catalog_df=app.state.catalog_df,
    )
    custom_items: list[dict] = list(getattr(app.state, "custom_objects", []))
    custom_items.append(item)
    app.state.custom_objects = custom_items
    save_custom_objects(custom_items, config.CUSTOM_OBJECTS_JSON_PATH)
    return MaterialItem(**item)


@app.delete("/custom-objects/{custom_id}")
def delete_custom_object(custom_id: str) -> dict:
    custom_items: list[dict] = list(getattr(app.state, "custom_objects", []))
    remaining = [it for it in custom_items if it.get("id") != custom_id]
    if len(remaining) == len(custom_items):
        raise HTTPException(status_code=404, detail=f"Custom object '{custom_id}' not found.")
    app.state.custom_objects = remaining
    save_custom_objects(remaining, config.CUSTOM_OBJECTS_JSON_PATH)
    return {"deleted": custom_id, "remaining": len(remaining)}


@app.get("/model-metrics")
def get_model_metrics() -> dict:
    if config.CDM_METRICS_PATH.exists():
        return json.loads(config.CDM_METRICS_PATH.read_text(encoding="utf-8"))
    tle_metrics = config.DOCS_DIR / "model_metrics.json"
    if tle_metrics.exists():
        return json.loads(tle_metrics.read_text(encoding="utf-8"))
    return {"error": "No model metrics found yet."}


@app.get("/catalog-search", response_model=list[CatalogSummaryItem])
def catalog_search(
    q: str = Query(default="", max_length=60),
    object_type: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[CatalogSummaryItem]:
    """Search all tracked objects by name or NORAD ID for custom 2-object comparison."""
    df: pd.DataFrame = app.state.catalog_df
    if df.empty:
        return []

    sub = df
    if object_type and object_type.lower() != "all":
        sub = sub.loc[sub["object_type"].str.lower() == object_type.lower()]
    if q.strip():
        needle = q.strip().lower()
        name_match = sub["name"].astype(str).str.lower().str.contains(needle, regex=False)
        id_match = sub["norad_id"].astype(str).str.contains(needle, regex=False)
        sub = sub.loc[name_match | id_match]

    # Put stations first when browsing with no query
    if not q.strip():
        sub = sub.assign(_pri=(sub["object_type"] == "station").astype(int)).sort_values(
            ["_pri", "name"], ascending=[False, True]
        )

    out = []
    for row in sub.head(limit).itertuples(index=False):
        out.append(
            CatalogSummaryItem(
                norad_id=int(row.norad_id),
                name=str(row.name),
                object_type=str(row.object_type),
                altitude_km=round(float(row.altitude_km), 1) if pd.notna(row.altitude_km) else 0.0,
                inclination_deg=round(float(row.inclination_deg), 1) if pd.notna(row.inclination_deg) else 0.0,
            )
        )
    return out


@app.post("/pair-analysis", response_model=PairAnalysisResponse)
def pair_analysis(payload: PairAnalysisRequest) -> PairAnalysisResponse:
    """Propagate ANY two tracked objects over the next N hours and find their closest approach."""
    if payload.norad_a == payload.norad_b:
        raise HTTPException(status_code=422, detail="Please choose two different objects to compare.")

    idx = app.state.catalog_index
    row_a = idx.get(payload.norad_a)
    row_b = idx.get(payload.norad_b)
    if row_a is None:
        raise HTTPException(status_code=404, detail=f"Object NORAD {payload.norad_a} not found.")
    if row_b is None:
        raise HTTPException(status_code=404, detail=f"Object NORAD {payload.norad_b} not found.")

    sat_a = Satrec.twoline2rv(row_a.line1, row_a.line2)
    sat_b = Satrec.twoline2rv(row_b.line1, row_b.line2)

    start_utc = datetime.now(timezone.utc)
    # Fine time steps keep mid-step head-on displacement small (5s -> ~37.5 km half-step at 15 km/s)
    if payload.hours <= 24.0:
        coarse_step = 5.0
    else:  # up to 168 hrs (7 days)
        coarse_step = 10.0

    times, jd_arr, fr_arr = build_time_grid(start_utc, duration_hours=payload.hours, step_seconds=coarse_step)
    pos, _, err = propagate_array([sat_a, sat_b], jd_arr, fr_arr, dtype=np.float64)

    valid = (err[:, 0] == 0) & (err[:, 1] == 0)
    if not np.any(valid):
        raise HTTPException(status_code=422, detail="Could not propagate this object pair (invalid TLE state).")

    diffs = pos[valid, 0, :] - pos[valid, 1, :]
    dists = np.linalg.norm(diffs, axis=1)
    valid_indices = np.flatnonzero(valid)

    # Pick up to 5 well-separated closest local minima for fine refinement
    sorted_order = np.argsort(dists)
    min_sep_steps = max(1, int(5400.0 / coarse_step))  # ~90 min (1 orbit) apart
    candidate_steps: list[int] = []
    for pos_idx in sorted_order:
        step = int(valid_indices[int(pos_idx)])
        if all(abs(step - prev) >= min_sep_steps for prev in candidate_steps):
            candidate_steps.append(step)
            if len(candidate_steps) >= 5:
                break

    refined = None
    best_miss = float("inf")
    refine_win = max(90.0, coarse_step * 1.1)
    for step in candidate_steps:
        cand = refine_tca(sat_a, sat_b, coarse_time_utc=times[step], window_seconds=refine_win)
        if cand is not None and cand["miss_distance_km"] < best_miss:
            best_miss = cand["miss_distance_km"]
            refined = cand

    if refined is None:
        raise HTTPException(status_code=422, detail="TCA refinement failed for this pair.")

    accuracy_warning = None
    if payload.hours > 168.0:  # > 7 days
        days = payload.hours / 24.0
        accuracy_warning = (
            f"Long-range SGP4 estimate ({days:.0f} days ahead): public TLE forecasts lose accuracy "
            f"after ~1–2 weeks because atmospheric drag, solar activity, and maneuvers are not modeled."
        )

    tca_dt = refined["tca_utc"]
    age_a = float(abs(compute_tle_age_days(pd.Series([row_a.epoch]), tca_dt).iloc[0]))
    age_b = float(abs(compute_tle_age_days(pd.Series([row_b.epoch]), tca_dt).iloc[0]))
    pc_val = float(compute_pc_proxy(refined["miss_distance_km"], age_a, age_b))

    mid_x = 0.5 * (refined["pos_a_x"] + refined["pos_b_x"])
    mid_y = 0.5 * (refined["pos_a_y"] + refined["pos_b_y"])
    mid_z = 0.5 * (refined["pos_a_z"] + refined["pos_b_z"])
    geo = describe_ground_point(mid_x, mid_y, mid_z, tca_dt)

    # Full 95-minute orbit rings centered around TCA
    track_a = propagate_object_track(sat_a, tca_dt, duration_minutes=95.0, step_seconds=90.0)
    track_b = propagate_object_track(sat_b, tca_dt, duration_minutes=95.0, step_seconds=90.0)

    return PairAnalysisResponse(
        norad_a=int(row_a.norad_id),
        name_a=str(row_a.name),
        type_a=str(row_a.object_type),
        norad_b=int(row_b.norad_id),
        name_b=str(row_b.name),
        type_b=str(row_b.object_type),
        window_hours=float(payload.hours),
        step_seconds_used=float(coarse_step),
        accuracy_warning=accuracy_warning,
        tca_utc=tca_dt.isoformat(),
        miss_distance_km=round(float(refined["miss_distance_km"]), 3),
        relative_velocity_km_s=round(float(refined["relative_velocity_km_s"]), 3),
        crossing_angle_deg=round(float(refined["crossing_angle_deg"]), 1),
        alt_a_km=round(float(refined["alt_a_km"]), 1),
        alt_b_km=round(float(refined["alt_b_km"]), 1),
        pc_proxy=round(pc_val, 10),
        over_region=geo["region"],
        over_coords=geo["coords_str"],
        over_label=geo["label"],
        lat_deg=geo["lat_deg"],
        lon_deg=geo["lon_deg"],
        pos_a_x=float(refined["pos_a_x"]),
        pos_a_y=float(refined["pos_a_y"]),
        pos_a_z=float(refined["pos_a_z"]),
        pos_b_x=float(refined["pos_b_x"]),
        pos_b_y=float(refined["pos_b_y"]),
        pos_b_z=float(refined["pos_b_z"]),
        orbit_a=[OrbitPoint(**rec) for rec in track_a.to_dict(orient="records")],
        orbit_b=[OrbitPoint(**rec) for rec in track_b.to_dict(orient="records")],
    )
