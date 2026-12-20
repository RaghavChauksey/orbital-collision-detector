"""Simple, non-technical Home Screen: Material List, Custom Material Focus & Collision Stats."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.shared import (
    API_BASE_URL,
    create_custom_object,
    delete_custom_object,
    fetch_materials,
    format_probability_plain,
    format_risk_badge,
)
from dashboard.views.map_page import _build_atmosphere_mesh, _build_textured_earth
from src.custom_viz import add_custom_materials_to_figure, compute_custom_collision_stats


def _render_custom_path_globe(selected_items: list[dict]) -> go.Figure:
    """Clean 3D Blue Marble Earth showing ONLY the selected custom material path(s)."""
    fig = go.Figure()
    ex, ey, ez, surface_color, colorscale = _build_textured_earth()
    surface_kwargs = dict(
        x=ex,
        y=ey,
        z=ez,
        colorscale=colorscale,
        showscale=False,
        hoverinfo="skip",
        name="Earth",
        lighting=dict(ambient=0.84, diffuse=0.55, roughness=0.9, specular=0.12),
    )
    if surface_color is not None:
        surface_kwargs["surfacecolor"] = surface_color
        surface_kwargs["cmin"] = 0
        surface_kwargs["cmax"] = 255
    fig.add_trace(go.Surface(**surface_kwargs))

    ax, ay, az = _build_atmosphere_mesh()
    fig.add_trace(
        go.Surface(
            x=ax,
            y=ay,
            z=az,
            colorscale=[[0, "#60a5fa"], [1, "#93c5fd"]],
            showscale=False,
            opacity=0.09,
            hoverinfo="skip",
            name="Atmosphere",
        )
    )

    add_custom_materials_to_figure(fig, selected_items, show_markers=True)

    max_h = max(float(it["height_km"]) for it in selected_items) if selected_items else 800.0
    limit = max(9000.0, (6371.0 + max_h) * 1.2)
    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        height=500,
        paper_bgcolor="#050b18",
        legend=dict(
            x=0.01,
            y=0.99,
            bgcolor="rgba(15, 23, 42, 0.8)",
            bordercolor="#334155",
            borderwidth=1,
            font=dict(color="#e2e8f0", size=11),
        ),
        scene=dict(
            bgcolor="#050b18",
            xaxis=dict(range=[-limit, limit], showgrid=False, zeroline=False, visible=False),
            yaxis=dict(range=[-limit, limit], showgrid=False, zeroline=False, visible=False),
            zaxis=dict(range=[-limit, limit], showgrid=False, zeroline=False, visible=False),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.55, y=1.45, z=0.85)),
        ),
    )
    return fig


def _render_custom_stats_panel(selected_items: list[dict]) -> None:
    """Dedicated collision statistics panel for selected custom material(s)."""
    if len(selected_items) >= 2:
        a, b = selected_items[0], selected_items[1]
        h_gap = abs(float(a["height_km"]) - float(b["height_km"]))
        ang_gap = abs(float(a["inclination_deg"]) - float(b["inclination_deg"]))
        if h_gap <= 25.0:
            st.warning(
                f"⚠️ **Shared Orbit Shell Detected:** `{a['name']}` ({a['height_km']:.1f} km) and "
                f"`{b['name']}` ({b['height_km']:.1f} km) are only **{h_gap:.1f} km apart in height** "
                f"(path angle difference: **{ang_gap:.1f}°**). Objects sharing the same altitude shell "
                f"can cross paths repeatedly!"
            )

    for item in selected_items:
        stats = compute_custom_collision_stats(item, top_n=12)
        with st.container(border=True):
            st.subheader(f"⭐ {item['name']} — Collision Statistics")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Collision Probability", format_probability_plain(item["collision_prob"]))
            m2.metric("Risk Level", format_risk_badge(item["risk_level"]))
            m3.metric("Height / Speed", f"{item['height_km']:.0f} km · {item['speed_km_s']:.2f} km/s")
            m4.metric("Objects in ±25 km Shell", f"{stats['shell_total']:,}")
            m5.metric("Orbit Period", f"{stats['period_min']:.0f} min")

            st.caption(
                f"**Path:** {item['path']} · **Closest real neighbor:** {item.get('closest_neighbor', 'N/A')} "
                f"(~{item.get('closest_miss_km', 'N/A')} km est.) · **Orbits/day:** {stats['orbits_per_day']:.1f}"
            )
            if stats["shell_breakdown"]:
                parts = [f"**{v:,}** {k}" for k, v in stats["shell_breakdown"].items()]
                st.markdown("Nearby shell breakdown (±25 km): " + " · ".join(parts))

            neighbors = stats.get("neighbors")
            if isinstance(neighbors, pd.DataFrame) and not neighbors.empty:
                st.caption("Top 12 closest real tracked objects in the master catalog (28,809 objects):")
                st.dataframe(neighbors, use_container_width=True, hide_index=True, height=240)


def render_home_page() -> None:
    st.title("Space Objects & Collision Risk")
    st.write(
        "Track real satellites, debris, and your own **custom materials** — view everything together, "
        "or focus on **just your material**, **just its path**, or **just its collision statistics**."
    )

    try:
        with st.spinner("Loading tracked space objects..."):
            base_data = fetch_materials(limit=250)
    except Exception as exc:
        st.error(
            f"Could not connect to the backend API at `{API_BASE_URL}`. "
            f"Start it with `uvicorn api.main:app --host 127.0.0.1 --port 8000`.\n\nDetails: {exc}"
        )
        return

    all_items = base_data.get("items", [])
    high_count = sum(1 for it in all_items if str(it["risk_level"]).lower() == "high")
    custom_items = [it for it in all_items if it.get("is_custom")]

    c1, c2, c3 = st.columns(3)
    c1.metric("Objects Listed", f"{len(all_items):,}")
    c2.metric("High Risk", f"{high_count:,}")
    c3.metric("Your Custom Materials", f"{len(custom_items):,}")

    st.divider()

    # Add Custom Material form
    with st.expander("➕ Add Your Own Material or Satellite", expanded=False):
        st.caption(
            "Enter a custom object's **height**, **speed**, and **path angle** to instantly "
            "estimate its collision probability and plot its orbit path."
        )
        with st.form("add_custom_material_form", clear_on_submit=True):
            fc1, fc2 = st.columns(2)
            with fc1:
                cust_name = st.text_input("Name", placeholder="e.g. My CubeSat-1")
                cust_type = st.selectbox(
                    "Type",
                    options=[
                        ("custom", "Custom Material"),
                        ("payload", "Satellite"),
                        ("debris", "Debris"),
                        ("rocket_body", "Rocket Body"),
                        ("station", "Space Station"),
                    ],
                    format_func=lambda x: x[1],
                )
                cust_radius = st.number_input("Size / Radius (meters)", min_value=0.5, max_value=200.0, value=5.0, step=0.5)
            with fc2:
                cust_height = st.number_input("Height Above Earth (km)", min_value=150.0, max_value=40000.0, value=550.0, step=10.0)
                cust_speed = st.number_input("Speed (km/s)", min_value=1.0, max_value=15.0, value=7.58, step=0.05)
                cust_angle = st.number_input("Path Angle / Inclination (degrees)", min_value=0.0, max_value=180.0, value=53.0, step=1.0)

            submitted = st.form_submit_button("Add & Calculate Collision Risk", type="primary")
            if submitted:
                if not cust_name.strip():
                    st.warning("Please enter a name for your material.")
                else:
                    try:
                        created = create_custom_object(
                            {
                                "name": cust_name.strip(),
                                "object_type": cust_type[0],
                                "height_km": float(cust_height),
                                "speed_km_s": float(cust_speed),
                                "inclination_deg": float(cust_angle),
                                "radius_m": float(cust_radius),
                            }
                        )
                        st.success(
                            f"Added **{created['name']}** — Collision Probability: "
                            f"**{format_probability_plain(created['collision_prob'])}** "
                            f"({format_risk_badge(created['risk_level'])})"
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not add object: {exc}")

    # Dedicated View Mode selector — choose EXACTLY what to see & hide the rest!
    if custom_items:
        st.subheader("What do you want to see?")
        view_mode = st.radio(
            "Display mode",
            options=[
                "Show All Objects",
                "Only My Custom Materials (Table + Path + Stats)",
                "Only Their Path (3D Orbit Rings)",
                "Only Their Collision Statistics",
            ],
            horizontal=True,
            label_visibility="collapsed",
        )

        # Checkboxes to pick exactly which custom material(s) to view
        selected_custom: list[dict] = []
        if view_mode != "Show All Objects":
            st.caption("Select which custom material(s) to show (uncheck to hide):")
            cb_cols = st.columns(min(len(custom_items), 4))
            for idx, item in enumerate(custom_items):
                checked = cb_cols[idx % len(cb_cols)].checkbox(
                    f"⭐ {item['name']} ({item['height_km']:.0f} km)",
                    value=True,
                    key=f"home_sel_{item['id']}",
                )
                if checked:
                    selected_custom.append(item)

            if not selected_custom:
                st.info("Check at least one custom material above to display it.")
                return

            if view_mode == "Only Their Path (3D Orbit Rings)":
                st.plotly_chart(_render_custom_path_globe(selected_custom), use_container_width=True)
                return

            if view_mode == "Only Their Collision Statistics":
                _render_custom_stats_panel(selected_custom)
                return

            # "Only My Custom Materials (Table + Path + Stats)"
            rows = [
                {
                    "Name": f"⭐ {it['name']}",
                    "Type": it["type_label"],
                    "Height (km)": round(float(it["height_km"]), 1),
                    "Speed (km/s)": round(float(it["speed_km_s"]), 2),
                    "Path": it["path"],
                    "Collision Probability": format_probability_plain(it["collision_prob"]),
                    "Risk Level": format_risk_badge(it["risk_level"]),
                }
                for it in selected_custom
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.plotly_chart(_render_custom_path_globe(selected_custom), use_container_width=True)
            _render_custom_stats_panel(selected_custom)
            return

    # Default "Show All Objects" Material List
    f1, f2, f3 = st.columns([2, 1, 1])
    search_q = f1.text_input("Search by name or path", placeholder="e.g. ISS, Starlink, Debris, Polar...")
    risk_filter = f2.selectbox("Risk Level", options=["All", "High", "Watch", "Safe"], index=0)
    type_options = {
        "All": None,
        "Satellite": "payload",
        "Debris": "debris",
        "Space Station": "station",
        "Rocket Body": "rocket_body",
        "Custom Material": "custom",
    }
    type_label = f3.selectbox("Object Type", options=list(type_options.keys()), index=0)

    filtered = all_items
    if search_q.strip():
        q = search_q.strip().lower()
        filtered = [it for it in filtered if q in it["name"].lower() or q in it["path"].lower()]
    if risk_filter != "All":
        filtered = [it for it in filtered if it["risk_level"].lower() == risk_filter.lower()]
    if type_options[type_label] is not None:
        filtered = [it for it in filtered if it["object_type"].lower() == type_options[type_label]]

    st.subheader("Material List")
    if not filtered:
        st.info("No objects match your filter. Clear the search box or change the dropdowns.")
        return

    rows = [
        {
            "Name": f"⭐ {it['name']}" if it.get("is_custom") else it["name"],
            "Type": it["type_label"],
            "Height (km)": round(float(it["height_km"]), 1),
            "Speed (km/s)": round(float(it["speed_km_s"]), 2),
            "Path": it["path"],
            "Collision Probability": format_probability_plain(it["collision_prob"]),
            "Risk Level": format_risk_badge(it["risk_level"]),
            "Notes": it["note"],
        }
        for it in filtered
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=500)

    # Remove custom materials cleanly
    if custom_items:
        st.caption("Remove a custom material you added:")
        cols = st.columns(min(len(custom_items), 4))
        for idx, item in enumerate(custom_items):
            if cols[idx % len(cols)].button(f"Remove {item['name']}", key=f"del_{item['id']}"):
                try:
                    delete_custom_object(item["id"])
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not remove item: {exc}")
