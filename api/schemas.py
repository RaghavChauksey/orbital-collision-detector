"""Pydantic schemas for the Orbital Collision Risk Detector API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
    model_name: str
    events_count: int
    catalog_count: int


class ConjunctionEvent(BaseModel):
    event_id: str
    window_id: str
    norad_a: int
    name_a: str
    type_a: str
    norad_b: int
    name_b: str
    type_b: str
    tca_utc: str
    coarse_miss_km: float
    miss_distance_km: float
    relative_velocity_km_s: float
    crossing_angle_deg: float
    alt_a_km: float
    alt_b_km: float
    tle_age_a_days: float
    tle_age_b_days: float
    pc_proxy: float = Field(ge=0.0, le=1.0)
    risk_score: float = Field(ge=0.0, le=1.0)
    high_risk: int = Field(ge=0, le=1)
    pos_a_x: float
    pos_a_y: float
    pos_a_z: float
    pos_b_x: float
    pos_b_y: float
    pos_b_z: float


class ConjunctionListResponse(BaseModel):
    total: int
    offset: int
    limit: int
    items: list[ConjunctionEvent]


class OrbitPoint(BaseModel):
    timestamp: str
    x_km: float
    y_km: float
    z_km: float
    altitude_km: float
    speed_km_s: float


class ObjectDetailResponse(BaseModel):
    norad_id: int
    name: str
    object_type: str
    epoch: str
    inclination_deg: float
    eccentricity: float
    mean_motion_rev_day: float
    altitude_km: float
    conjunction_count: int
    conjunctions: list[ConjunctionEvent]
    orbit_track: list[OrbitPoint] = Field(default_factory=list)


class RiskRankingResponse(BaseModel):
    model_name: str
    top_k: int
    items: list[ConjunctionEvent]
