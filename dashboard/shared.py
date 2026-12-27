"""Shared API helpers and formatting utilities for the Streamlit multi-page UI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests
import streamlit as st

_raw_api_url = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").strip().rstrip("/")
API_BASE_URL = _raw_api_url if _raw_api_url.startswith(("http://", "https://")) else f"http://{_raw_api_url}"
DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


@st.cache_data(ttl=120, show_spinner=False)
def fetch_health() -> dict[str, Any]:
    resp = requests.get(f"{API_BASE_URL}/health", timeout=10)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_materials(
    limit: int = 200,
    search: str | None = None,
    risk_level: str | None = None,
    object_type: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"limit": limit}
    if search:
        params["search"] = search
    if risk_level and risk_level != "All":
        params["risk_level"] = risk_level
    if object_type and object_type != "All":
        params["object_type"] = object_type
    resp = requests.get(f"{API_BASE_URL}/materials", params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def create_custom_object(payload: dict[str, Any]) -> dict[str, Any]:
    resp = requests.post(f"{API_BASE_URL}/custom-objects", json=payload, timeout=15)
    resp.raise_for_status()
    fetch_materials.clear()
    return resp.json()


def delete_custom_object(custom_id: str) -> dict[str, Any]:
    resp = requests.delete(f"{API_BASE_URL}/custom-objects/{custom_id}", timeout=10)
    resp.raise_for_status()
    fetch_materials.clear()
    return resp.json()


@st.cache_data(ttl=120, show_spinner=False)
def fetch_conjunctions(
    min_risk: float = 0.0,
    max_distance_km: float = 20.0,
    object_type: str | None = None,
    limit: int = 250,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "min_risk": min_risk,
        "max_distance_km": max_distance_km,
        "limit": limit,
        "offset": 0,
    }
    if object_type and object_type != "all":
        params["object_type"] = object_type
    resp = requests.get(f"{API_BASE_URL}/conjunctions", params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_object_detail(norad_id: int, orbit_ref_time: str | None = None) -> dict[str, Any]:
    params: dict[str, Any] = {"include_orbit": True, "orbit_minutes": 95}
    if orbit_ref_time:
        params["orbit_ref_time"] = orbit_ref_time
    resp = requests.get(f"{API_BASE_URL}/object/{norad_id}", params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=120, show_spinner=False)
def fetch_model_metrics() -> dict[str, Any]:
    """Read model metrics from API (falling back to local docs JSON if API is older)."""
    try:
        resp = requests.get(f"{API_BASE_URL}/model-metrics", timeout=10)
        if resp.ok:
            data = resp.json()
            if "models" in data:
                return data
    except Exception:
        pass

    for name in ("cdm_model_metrics.json", "model_metrics.json"):
        p = DOCS_DIR / name
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def format_probability_plain(prob: float) -> str:
    """Format probability so non-technical users can read both large and tiny risks clearly."""
    pct = float(prob) * 100.0
    if pct <= 0.0:
        return "< 0.0001%"
    if pct >= 1.0:
        return f"{pct:.2f}%"
    if pct >= 0.01:
        return f"{pct:.4f}%"
    return f"{pct:.6f}%"


def format_risk_badge(level: str) -> str:
    lvl = str(level).lower()
    if lvl == "high":
        return "🔴 High"
    if lvl == "watch":
        return "🟡 Watch"
    return "🟢 Safe"


def render_snapshot_banner() -> None:
    """Display the TLE snapshot date and warn loudly when TLE age passes 7 days."""
    try:
        health = fetch_health()
    except Exception:
        return
    snap_date = health.get("snapshot_date_utc")
    age_days = health.get("snapshot_age_days")
    if not snap_date:
        return
    short_date = str(snap_date)[:10]
    age_txt = f"{age_days:.1f} days old" if age_days is not None else "age unknown"
    if health.get("snapshot_stale"):
        st.warning(
            f"⚠️ **Stale TLE snapshot (`{short_date}`, {age_txt}):** Public TLE forecasts degrade beyond "
            f"7 days. Refresh locally with `python -m src.build_dataset && python scripts/make_app_bundle.py`."
        )
    else:
        st.caption(f"Catalog snapshot date (UTC): **`{short_date}`** ({age_txt} · {health.get('catalog_count', 0):,} objects)")


@st.cache_data(ttl=120, show_spinner=False)
def search_catalog(query: str = "", object_type: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"q": query, "limit": limit}
    if object_type and object_type != "all":
        params["object_type"] = object_type
    resp = requests.get(f"{API_BASE_URL}/catalog-search", params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def run_pair_analysis(norad_a: int, norad_b: int, hours: float = 24.0) -> dict[str, Any]:
    resp = requests.post(
        f"{API_BASE_URL}/pair-analysis",
        json={"norad_a": int(norad_a), "norad_b": int(norad_b), "hours": float(hours)},
        timeout=90,
    )
    resp.raise_for_status()
    return resp.json()
