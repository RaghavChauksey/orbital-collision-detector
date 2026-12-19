"""Streamlit + 3D Plotly dashboard for the Orbital Collision Risk Detector."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

EARTH_RADIUS_KM = 6371.0
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Orbital Collision Risk Detector",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=120, show_spinner=False)
def fetch_health() -> dict[str, Any]:
    resp = requests.get(f"{API_BASE_URL}/health", timeout=10)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=120, show_spinner=False)
def fetch_conjunctions(
    min_risk: float,
    max_distance_km: float,
    object_type: str | None,
    limit: int = 300,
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


@st.cache_data
def build_earth_mesh(n_lat: int = 28, n_lon: int = 56) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.linspace(0, 2 * np.pi, n_lon)
    v = np.linspace(0, np.pi, n_lat)
    x = EARTH_RADIUS_KM * np.outer(np.cos(u), np.sin(v))
    y = EARTH_RADIUS_KM * np.outer(np.sin(u), np.sin(v))
    z = EARTH_RADIUS_KM * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


def build_3d_globe(
    df: pd.DataFrame,
    selected_row: pd.Series | None = None,
    orbit_a: list[dict] | None = None,
    orbit_b: list[dict] | None = None,
) -> go.Figure:
    fig = go.Figure()

    # Earth sphere
    ex, ey, ez = build_earth_mesh()
    fig.add_trace(
        go.Surface(
            x=ex,
            y=ey,
            z=ez,
            colorscale=[[0, "#0b2545"], [0.5, "#134074"], [1, "#1e6091"]],
            showscale=False,
            opacity=0.88,
            hoverinfo="skip",
            name="Earth",
        )
    )

    if not df.empty:
        # Cap plotted conjunction markers for responsive WebGL performance
        plot_df = df.head(250)
        hover_text = [
            (
                f"<b>{r.name_a}</b> vs <b>{r.name_b}</b><br>"
                f"TCA: {r.tca_utc}<br>"
                f"Miss: {r.miss_distance_km:.2f} km | Rel Vel: {r.relative_velocity_km_s:.2f} km/s<br>"
                f"Risk Score: {r.risk_score:.3f}"
            )
            for r in plot_df.itertuples(index=False)
        ]
        fig.add_trace(
            go.Scatter3d(
                x=plot_df["pos_a_x"],
                y=plot_df["pos_a_y"],
                z=plot_df["pos_a_z"],
                mode="markers",
                name="Conjunctions (colored by ML risk)",
                text=hover_text,
                hoverinfo="text",
                marker=dict(
                    size=4.5,
                    color=plot_df["risk_score"],
                    colorscale="RdYlGn_r",
                    cmin=0.0,
                    cmax=1.0,
                    colorbar=dict(title="ML Risk", len=0.65, x=1.02),
                    opacity=0.9,
                ),
            )
        )

    # Highlight selected pair and full propagated orbits
    if selected_row is not None:
        if orbit_a:
            oa = pd.DataFrame(orbit_a)
            fig.add_trace(
                go.Scatter3d(
                    x=oa["x_km"],
                    y=oa["y_km"],
                    z=oa["z_km"],
                    mode="lines",
                    name=f"Orbit A: {selected_row['name_a']}",
                    line=dict(color="#38bdf8", width=4),
                    hoverinfo="skip",
                )
            )
        if orbit_b:
            ob = pd.DataFrame(orbit_b)
            fig.add_trace(
                go.Scatter3d(
                    x=ob["x_km"],
                    y=ob["y_km"],
                    z=ob["z_km"],
                    mode="lines",
                    name=f"Orbit B: {selected_row['name_b']}",
                    line=dict(color="#f472b6", width=4),
                    hoverinfo="skip",
                )
            )

        fig.add_trace(
            go.Scatter3d(
                x=[selected_row["pos_a_x"], selected_row["pos_b_x"]],
                y=[selected_row["pos_a_y"], selected_row["pos_b_y"]],
                z=[selected_row["pos_a_z"], selected_row["pos_b_z"]],
                mode="markers+lines",
                name="Selected TCA Pair",
                marker=dict(size=[8, 8], color=["#38bdf8", "#f472b6"], symbol="diamond"),
                line=dict(color="#facc15", width=5),
                text=[
                    f"Object A: {selected_row['name_a']} (NORAD {selected_row['norad_a']})",
                    f"Object B: {selected_row['name_b']} (NORAD {selected_row['norad_b']})",
                ],
                hoverinfo="text",
            )
        )

    limit = 9000
    fig.update_layout(
        margin=dict(l=0, r=0, t=20, b=0),
        height=560,
        paper_bgcolor="#0b1120",
        legend=dict(
            x=0.01,
            y=0.99,
            bgcolor="rgba(15, 23, 42, 0.75)",
            font=dict(color="#e2e8f0", size=11),
        ),
        scene=dict(
            bgcolor="#0b1120",
            xaxis=dict(range=[-limit, limit], showgrid=False, zeroline=False, visible=False),
            yaxis=dict(range=[-limit, limit], showgrid=False, zeroline=False, visible=False),
            zaxis=dict(range=[-limit, limit], showgrid=False, zeroline=False, visible=False),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.45, y=1.35, z=0.85)),
        ),
    )
    return fig


def main() -> None:
    st.title("Orbital Collision Risk Detector")
    st.caption(
        "Real CelesTrak TLE conjunction screening (`sgp4` + `cKDTree`) ranked by an ML risk model. "
        "Note: TLE accuracy is km-level without covariance matrices — educational/portfolio screening only."
    )

    try:
        with st.spinner("Connecting to Orbital Risk API..."):
            health = fetch_health()
    except Exception as exc:
        st.error(
            f"Unable to reach FastAPI backend at `{API_BASE_URL}`. "
            f"Start it with `uvicorn api.main:app --port 8000`.\n\nError: {exc}"
        )
        st.stop()

    # Sidebar controls
    st.sidebar.header("Screening Filters")
    object_type = st.sidebar.selectbox(
        "Object Type",
        options=["all", "debris", "payload", "station", "rocket_body"],
        index=0,
    )
    max_distance_km = st.sidebar.slider(
        "Max Miss Distance (km)", min_value=1.0, max_value=25.0, value=20.0, step=0.5
    )
    min_risk = st.sidebar.slider(
        "Minimum ML Risk Score", min_value=0.0, max_value=1.0, value=0.0, step=0.05
    )
    max_rows = st.sidebar.slider(
        "Max Events Loaded", min_value=25, max_value=300, value=200, step=25
    )
    st.sidebar.divider()
    st.sidebar.markdown(
        f"**Model:** `{health['model_name']}`  \n"
        f"**Catalog:** {health['catalog_count']:,} objects  \n"
        f"**Stored Events:** {health['events_count']:,}"
    )

    with st.spinner("Loading conjunction events..."):
        payload = fetch_conjunctions(
            min_risk=min_risk,
            max_distance_km=max_distance_km,
            object_type=object_type,
            limit=max_rows,
        )

    items = payload.get("items", [])
    if not items:
        st.warning("No conjunction events match the current filters. Try loosening the sliders.")
        st.stop()

    df = pd.DataFrame(items)
    df["_tca_dt"] = pd.to_datetime(df["tca_utc"], utc=True)
    min_ts = df["_tca_dt"].min()
    df["hours_from_start"] = (df["_tca_dt"] - min_ts).dt.total_seconds() / 3600.0
    max_hour = float(max(df["hours_from_start"].max(), 1.0))

    time_window = st.sidebar.slider(
        "Time Window (hours from start)",
        min_value=0.0,
        max_value=float(np.ceil(max_hour)),
        value=(0.0, float(np.ceil(max_hour))),
        step=0.5,
    )
    df = df.loc[
        (df["hours_from_start"] >= time_window[0]) & (df["hours_from_start"] <= time_window[1])
    ].reset_index(drop=True)

    if df.empty:
        st.warning("No events fall inside the selected time window.")
        st.stop()

    # KPI bar
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filtered Conjunctions", f"{len(df):,}")
    c2.metric("High-Risk Events (≤ 5 km)", f"{int(df['high_risk'].sum()):,}")
    c3.metric("Closest Approach", f"{df['miss_distance_km'].min():.2f} km")
    c4.metric("Peak Relative Speed", f"{df['relative_velocity_km_s'].max():.2f} km/s")

    # Sortable table with row selection
    st.subheader("Conjunction Alerts (select a row to highlight both orbits)")
    display_cols = [
        "event_id",
        "tca_utc",
        "name_a",
        "type_a",
        "name_b",
        "type_b",
        "miss_distance_km",
        "coarse_miss_km",
        "relative_velocity_km_s",
        "risk_score",
        "high_risk",
    ]
    selection = st.dataframe(
        df[display_cols],
        use_container_width=True,
        height=260,
        on_select="rerun",
        selection_mode="single-row",
        hide_index=True,
    )

    selected_idx = 0
    if selection and selection.selection and selection.selection.rows:
        selected_idx = int(selection.selection.rows[0])
    selected_row = df.iloc[selected_idx]

    orbit_a = None
    orbit_b = None
    with st.spinner("Propagating selected orbits..."):
        try:
            detail_a = fetch_object_detail(int(selected_row["norad_a"]), str(selected_row["tca_utc"]))
            detail_b = fetch_object_detail(int(selected_row["norad_b"]), str(selected_row["tca_utc"]))
            orbit_a = detail_a.get("orbit_track", [])
            orbit_b = detail_b.get("orbit_track", [])
        except Exception:
            orbit_a, orbit_b = None, None

    left, right = st.columns([2.2, 1.0])
    with left:
        st.subheader("3D TEME Orbit & Conjunction View")
        fig = build_3d_globe(df, selected_row=selected_row, orbit_a=orbit_a, orbit_b=orbit_b)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Selected Event Details")
        risk_val = float(selected_row["risk_score"])
        badge = "HIGH RISK" if risk_val >= 0.7 else ("ELEVATED" if risk_val >= 0.4 else "LOW")
        st.markdown(f"**Status:** `{badge}` (ML score: `{risk_val:.3f}`)")
        st.markdown(f"**TCA (UTC):** `{selected_row['tca_utc']}`")
        st.divider()
        st.markdown(
            f"**Object A:** {selected_row['name_a']}  \n"
            f"NORAD `{selected_row['norad_a']}` · `{selected_row['type_a']}` · "
            f"Alt `{selected_row['alt_a_km']:.1f} km` · TLE age `{selected_row['tle_age_a_days']:.2f} d`"
        )
        st.markdown(
            f"**Object B:** {selected_row['name_b']}  \n"
            f"NORAD `{selected_row['norad_b']}` · `{selected_row['type_b']}` · "
            f"Alt `{selected_row['alt_b_km']:.1f} km` · TLE age `{selected_row['tle_age_b_days']:.2f} d`"
        )
        st.divider()
        st.metric("Refined Miss Distance", f"{selected_row['miss_distance_km']:.3f} km")
        st.metric("Coarse Grid Distance", f"{selected_row['coarse_miss_km']:.3f} km")
        st.metric("Relative Velocity", f"{selected_row['relative_velocity_km_s']:.3f} km/s")
        st.metric("Crossing Angle", f"{selected_row['crossing_angle_deg']:.1f}°")
        st.metric("Pc Proxy (approx.)", f"{selected_row['pc_proxy']:.2e}")


if __name__ == "__main__":
    main()
