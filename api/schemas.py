"""Pydantic schemas for the Orbital Collision Risk Detector API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
    model_name: str
    events_count: int
    catalog_count: int
    snapshot_date_utc: str | None = None
    snapshot_age_days: float | None = None
    snapshot_stale: bool = False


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


class CustomObjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    object_type: str = Field(default="custom", description="payload, debris, rocket_body, station, or custom")
    height_km: float = Field(ge=120.0, le=50000.0, description="Orbital height above Earth (km)")
    speed_km_s: float = Field(ge=1.0, le=20.0, description="Speed (km/s)")
    inclination_deg: float = Field(ge=0.0, le=180.0, description="Path tilt angle (0=equator, 90=polar)")
    radius_m: float = Field(default=10.0, ge=0.1, le=500.0, description="Approximate object radius (m)")


class MaterialItem(BaseModel):
    id: str
    norad_id: int | None = None
    name: str
    object_type: str
    type_label: str
    height_km: float
    speed_km_s: float
    inclination_deg: float
    path: str
    radius_m: float | None = None
    collision_prob: float = Field(ge=0.0, le=1.0)
    closest_miss_km: float | None = None
    closest_neighbor: str | None = None
    neighbors_in_shell: int | None = None
    risk_level: str
    is_custom: bool
    created_at: str
    note: str


class MaterialListResponse(BaseModel):
    total: int
    custom_count: int
    items: list[MaterialItem]


class CatalogSummaryItem(BaseModel):
    norad_id: int
    name: str
    object_type: str
    altitude_km: float
    inclination_deg: float


class PairAnalysisRequest(BaseModel):
    norad_a: int
    norad_b: int
    hours: float = Field(default=24.0, ge=1.0, le=168.0, description="Look-ahead window up to 168 hrs (7 days)")


class PairAnalysisResponse(BaseModel):
    norad_a: int
    name_a: str
    type_a: str
    norad_b: int
    name_b: str
    type_b: str
    window_hours: float
    step_seconds_used: float = 60.0
    accuracy_warning: str | None = None
    tca_utc: str
    miss_distance_km: float
    relative_velocity_km_s: float
    crossing_angle_deg: float
    alt_a_km: float
    alt_b_km: float
    pc_proxy: float = Field(ge=0.0, le=1.0)
    over_region: str
    over_coords: str
    over_label: str
    lat_deg: float
    lon_deg: float
    pos_a_x: float
    pos_a_y: float
    pos_a_z: float
    pos_b_x: float
    pos_b_y: float
    pos_b_z: float
    orbit_a: list[OrbitPoint]
    orbit_b: list[OrbitPoint]
