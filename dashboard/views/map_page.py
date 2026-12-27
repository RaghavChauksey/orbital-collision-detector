"""Page 2: Realistic 3D Earth Globe, Ground-Track Location & Object Layer Toggles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
import streamlit as st

from dashboard.shared import (
    API_BASE_URL,
    fetch_conjunctions,
    fetch_materials,
    fetch_object_detail,
    format_probability_plain,
    render_snapshot_banner,
    run_pair_analysis,
    search_catalog,
)
from src.custom_viz import add_custom_materials_to_figure, compute_custom_collision_stats
from src.geo import describe_ground_point, teme_to_ecef

EARTH_RADIUS_KM = 6371.0
EARTH_TEXTURE_PATH = Path(__file__).resolve().parent.parent / "assets" / "earth_texture.jpg"

CATEGORY_META = {
    "payload": ("Satellites", "#38bdf8"),
    "debris": ("Debris", "#f97316"),
    "station": ("Space Stations", "#22c55e"),
    "rocket_body": ("Rocket Bodies", "#c084fc"),
}


@st.cache_data(show_spinner=False)
def _build_textured_earth(
    n_lon: int = 200,
    n_lat: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, list]:
    """Build 3D Earth mesh with quantized true-color NASA Blue Marble texture."""
    # Exact equirectangular mapping matching atan2(y, x) = lon, atan2(z, hypot(x,y)) = lat
    lon_vals = np.linspace(-np.pi, np.pi, n_lon)
    lat_vals = np.linspace(np.pi / 2.0, -np.pi / 2.0, n_lat)
    lon_grid, lat_grid = np.meshgrid(lon_vals, lat_vals)

    x = EARTH_RADIUS_KM * np.cos(lat_grid) * np.cos(lon_grid)
    y = EARTH_RADIUS_KM * np.cos(lat_grid) * np.sin(lon_grid)
    z = EARTH_RADIUS_KM * np.sin(lat_grid)

    if EARTH_TEXTURE_PATH.exists():
        img = Image.open(EARTH_TEXTURE_PATH).convert("RGB")
        # Resize to match (width=n_lon, height=n_lat)
        img = img.resize((n_lon, n_lat), Image.Resampling.LANCZOS)
        # Quantize into 256 adaptive colors so Plotly renders true-color continents natively
        q_img = img.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        surface_color = np.asarray(q_img, dtype=np.uint8)
        raw_palette = q_img.getpalette() or []
        colorscale = []
        n_colors = max(1, min(256, len(raw_palette) // 3))
        for i in range(n_colors):
            r = raw_palette[3 * i]
            g = raw_palette[3 * i + 1]
            b = raw_palette[3 * i + 2]
            frac = i / max(n_colors - 1, 1)
            colorscale.append([frac, f"rgb({r},{g},{b})"])
        return x, y, z, surface_color, colorscale

    # Clean fallback if texture asset is missing
    fallback_scale = [[0.0, "#0b2545"], [0.5, "#134074"], [1.0, "#1e6091"]]
    return x, y, z, None, fallback_scale


@st.cache_data(show_spinner=False)
def _build_atmosphere_mesh(n_lon: int = 56, n_lat: int = 28) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slightly larger translucent shell simulating Earth's upper atmosphere glow."""
    r = EARTH_RADIUS_KM * 1.032
    lon_vals = np.linspace(-np.pi, np.pi, n_lon)
    lat_vals = np.linspace(np.pi / 2.0, -np.pi / 2.0, n_lat)
    lon_grid, lat_grid = np.meshgrid(lon_vals, lat_vals)
    return (
        r * np.cos(lat_grid) * np.cos(lon_grid),
        r * np.cos(lat_grid) * np.sin(lon_grid),
        r * np.sin(lat_grid),
    )


def _lat_lon_to_ecef(lat_deg: float, lon_deg: float, radius_km: float = EARTH_RADIUS_KM) -> tuple[float, float, float]:
    la = np.radians(lat_deg)
    lo = np.radians(lon_deg)
    return (
        float(radius_km * np.cos(la) * np.cos(lo)),
        float(radius_km * np.cos(la) * np.sin(lo)),
        float(radius_km * np.sin(la)),
    )


def _enrich_with_ecef_and_regions(df: pd.DataFrame) -> pd.DataFrame:
    """Attach ECEF coordinates and readable Earth region labels for every conjunction."""
    if df.empty:
        return df

    out = df.copy()
    ex_a, ey_a, ez_a = [], [], []
    ex_b, ey_b, ez_b = [], [], []
    regions, coords_list, lats, lons = [], [], [], []

    for r in out.itertuples(index=False):
        tca_dt = pd.Timestamp(r.tca_utc).to_pydatetime()
        xa, ya, za = teme_to_ecef(r.pos_a_x, r.pos_a_y, r.pos_a_z, tca_dt)
        xb, yb, zb = teme_to_ecef(r.pos_b_x, r.pos_b_y, r.pos_b_z, tca_dt)
        ex_a.append(float(xa))
        ey_a.append(float(ya))
        ez_a.append(float(za))
        ex_b.append(float(xb))
        ey_b.append(float(yb))
        ez_b.append(float(zb))

        mid_x = 0.5 * (float(r.pos_a_x) + float(r.pos_b_x))
        mid_y = 0.5 * (float(r.pos_a_y) + float(r.pos_b_y))
        mid_z = 0.5 * (float(r.pos_a_z) + float(r.pos_b_z))
        geo = describe_ground_point(mid_x, mid_y, mid_z, tca_dt)
        regions.append(geo["region"])
        coords_list.append(geo["coords_str"])
        lats.append(geo["lat_deg"])
        lons.append(geo["lon_deg"])

    out["ecef_a_x"], out["ecef_a_y"], out["ecef_a_z"] = ex_a, ey_a, ez_a
    out["ecef_b_x"], out["ecef_b_y"], out["ecef_b_z"] = ex_b, ey_b, ez_b
    out["over_region"] = regions
    out["over_coords"] = coords_list
    out["over_label"] = [f"{reg} ({co})" for reg, co in zip(regions, coords_list)]
    out["lat_deg"] = lats
    out["lon_deg"] = lons
    return out


def _rotate_orbit_to_ecef(track: list[dict] | None) -> pd.DataFrame | None:
    if not track:
        return None
    df_t = pd.DataFrame(track)
    xs, ys, zs = [], [], []
    for r in df_t.itertuples(index=False):
        dt = pd.Timestamp(r.timestamp).to_pydatetime()
        xe, ye, ze = teme_to_ecef(r.x_km, r.y_km, r.z_km, dt)
        xs.append(float(xe))
        ys.append(float(ye))
        zs.append(float(ze))
    df_t["ex"], df_t["ey"], df_t["ez"] = xs, ys, zs
    return df_t


def _build_realistic_globe(
    df: pd.DataFrame,
    selected_row: pd.Series | None,
    orbit_a: list[dict] | None,
    orbit_b: list[dict] | None,
    enabled_types: set[str],
    show_orbits: bool = True,
    show_ground_pin: bool = True,
    show_atmosphere: bool = True,
    custom_items: list[dict] | None = None,
) -> go.Figure:
    fig = go.Figure()

    # Realistic Blue Marble Earth surface (in ECEF frame)
    ex, ey, ez, surface_color, colorscale = _build_textured_earth()
    surface_kwargs = dict(
        x=ex,
        y=ey,
        z=ez,
        colorscale=colorscale,
        showscale=False,
        hoverinfo="skip",
        name="Earth",
        lighting=dict(ambient=0.82, diffuse=0.55, roughness=0.9, specular=0.12),
    )
    if surface_color is not None:
        surface_kwargs["surfacecolor"] = surface_color
        surface_kwargs["cmin"] = 0
        surface_kwargs["cmax"] = 255
    fig.add_trace(go.Surface(**surface_kwargs))

    # Subtle atmosphere glow shell
    if show_atmosphere:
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

    # Plot conjunction dots grouped by category so legend items can also be toggled directly
    if not df.empty:
        plot_df = df.head(250)
        for cat_key, (label, color) in CATEGORY_META.items():
            if cat_key not in enabled_types:
                continue
            sub = plot_df.loc[
                (plot_df["type_a"].str.lower() == cat_key) | (plot_df["type_b"].str.lower() == cat_key)
            ]
            if sub.empty:
                continue
            hover_text = [
                (
                    f"<b>{r.name_a}</b> vs <b>{r.name_b}</b><br>"
                    f"<b>Above:</b> {r.over_label}<br>"
                    f"Time: {r.tca_utc}<br>"
                    f"Miss Distance: {r.miss_distance_km:.2f} km<br>"
                    f"Collision Prob: {format_probability_plain(r.pc_proxy)}"
                )
                for r in sub.itertuples(index=False)
            ]
            fig.add_trace(
                go.Scatter3d(
                    x=sub["ecef_a_x"],
                    y=sub["ecef_a_y"],
                    z=sub["ecef_a_z"],
                    mode="markers",
                    name=f"{label} ({len(sub)})",
                    text=hover_text,
                    hoverinfo="text",
                    marker=dict(
                        size=5.0 if cat_key == "station" else 4.0,
                        color=color,
                        opacity=0.92,
                        line=dict(color="#0f172a", width=0.6),
                    ),
                )
            )

    # Overlay user-added custom material orbit rings if enabled
    if custom_items:
        add_custom_materials_to_figure(fig, custom_items, show_markers=True)

    # Highlight selected collision pair + true ground-track pin
    if selected_row is not None:
        if show_orbits:
            oa = _rotate_orbit_to_ecef(orbit_a)
            if oa is not None and not oa.empty:
                fig.add_trace(
                    go.Scatter3d(
                        x=oa["ex"],
                        y=oa["ey"],
                        z=oa["ez"],
                        mode="lines",
                        name=f"Orbit A: {selected_row['name_a']}",
                        line=dict(color="#38bdf8", width=4),
                        hoverinfo="skip",
                    )
                )
            ob = _rotate_orbit_to_ecef(orbit_b)
            if ob is not None and not ob.empty:
                fig.add_trace(
                    go.Scatter3d(
                        x=ob["ex"],
                        y=ob["ey"],
                        z=ob["ez"],
                        mode="lines",
                        name=f"Orbit B: {selected_row['name_b']}",
                        line=dict(color="#f472b6", width=4),
                        hoverinfo="skip",
                    )
                )

        mid_x = 0.5 * (float(selected_row["ecef_a_x"]) + float(selected_row["ecef_b_x"]))
        mid_y = 0.5 * (float(selected_row["ecef_a_y"]) + float(selected_row["ecef_b_y"]))
        mid_z = 0.5 * (float(selected_row["ecef_a_z"]) + float(selected_row["ecef_b_z"]))

        fig.add_trace(
            go.Scatter3d(
                x=[selected_row["ecef_a_x"], selected_row["ecef_b_x"]],
                y=[selected_row["ecef_a_y"], selected_row["ecef_b_y"]],
                z=[selected_row["ecef_a_z"], selected_row["ecef_b_z"]],
                mode="markers+lines",
                name="Selected Close Call",
                marker=dict(size=[8, 8], color=["#38bdf8", "#f472b6"], symbol="diamond"),
                line=dict(color="#facc15", width=5),
                text=[
                    f"Object A: {selected_row['name_a']}",
                    f"Object B: {selected_row['name_b']}",
                ],
                hoverinfo="text",
            )
        )

        if show_ground_pin:
            gx, gy, gz = _lat_lon_to_ecef(
                float(selected_row["lat_deg"]),
                float(selected_row["lon_deg"]),
                radius_km=EARTH_RADIUS_KM + 25.0,
            )
            # Vertical line from collision point down to exact Earth surface beneath it
            fig.add_trace(
                go.Scatter3d(
                    x=[mid_x, gx],
                    y=[mid_y, gy],
                    z=[mid_z, gz],
                    mode="lines+markers",
                    name=f"Above: {selected_row['over_region']}",
                    line=dict(color="#ef4444", width=4, dash="dash"),
                    marker=dict(size=[2, 9], color=["#facc15", "#ef4444"], symbol=["circle", "cross"]),
                    text=[
                        f"Collision Point (~{selected_row['alt_a_km']:.0f} km high)",
                        f"Directly Above: {selected_row['over_label']}",
                    ],
                    hoverinfo="text",
                )
            )

        # Rotate camera gently toward the selected collision region on Earth!
        cam_r = 2.05
        norm = max(float(np.sqrt(mid_x ** 2 + mid_y ** 2 + mid_z ** 2)), 1.0)
        camera_eye = dict(
            x=cam_r * (mid_x / norm),
            y=cam_r * (mid_y / norm),
            z=cam_r * (mid_z / norm) + 0.15,
        )
    else:
        camera_eye = dict(x=1.45, y=1.35, z=0.85)

    limit = 9000
    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        height=590,
        paper_bgcolor="#050b18",
        legend=dict(
            x=0.01,
            y=0.99,
            bgcolor="rgba(15, 23, 42, 0.78)",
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
            camera=dict(eye=camera_eye),
        ),
    )
    return fig


def render_map_page() -> None:
    st.title("3D Orbit Map & Close Calls")
    st.write(
        "Real Earth surface view rotated to match the exact **collision time**. "
        "Pick **any 2 objects** to track live (up to 7 days), or toggle debris/satellites in the close-calls table below."
    )
    render_snapshot_banner()
    st.caption(
        "**Model note:** Risk scores on this live map come from our **TLE Screening XGBoost** "
        "(predicts whether a coarse pass refines to ≤ 5 km from public TLEs — *screening accuracy*, not collision prediction). "
        "See **📊 Model Metrics** for collision-probability models trained on real ESA CDMs with covariances."
    )

    # Load user-added custom materials once so they can be picked right inside Track ANY 2 Objects
    all_custom_items: list[dict] = []
    try:
        all_custom_items = [it for it in fetch_materials(limit=250).get("items", []) if it.get("is_custom")]
    except Exception:
        all_custom_items = []

    def _merge_search_with_custom(query: str, real_results: list[dict]) -> list[dict]:
        q = query.strip().lower()
        custom_opts = []
        for it in all_custom_items:
            if not q or q in it["name"].lower() or "custom" in q:
                custom_opts.append(
                    {
                        "id": it["id"],
                        "norad_id": None,
                        "name": it["name"],
                        "object_type": "custom",
                        "altitude_km": float(it["height_km"]),
                        "inclination_deg": float(it["inclination_deg"]),
                        "is_custom": True,
                        "_raw": it,
                    }
                )
        return custom_opts + real_results

    def _fmt_option(x: dict) -> str:
        if x.get("is_custom"):
            return f"⭐ {x['name']} (Custom Material, {x['altitude_km']:.0f} km, {x['inclination_deg']:.1f}°)"
        return f"{x['name']} ({x['object_type']}, {x['altitude_km']:.0f} km) — #{x['norad_id']}"

    def _option_key(x: dict) -> str:
        return str(x["id"]) if x.get("is_custom") else f"norad-{x['norad_id']}"

    # Custom 2-Object Tracker (includes ALL 28,813 real objects + YOUR custom-made materials!)
    with st.expander("🎯 Custom Track ANY 2 Objects Side-by-Side", expanded=True):
        st.caption(
            "Pick **any 2 objects** — including your **⭐ custom materials** or any of the **28,813 real tracked "
            "satellites/debris** — to compare their paths and collision risk on the 3D Earth."
        )
        sc1, sc2, sc3 = st.columns([2, 2, 1])
        q_a = sc1.text_input("Search Object 1", value="", placeholder="e.g. iridium 33, ISS, STARLINK, 25544")
        q_b = sc2.text_input("Search Object 2", value="", placeholder="e.g. cosmos 2251, FENGYUN, TIANGONG")
        horizon_options = [
            (12, "12 hrs"),
            (24, "24 hrs"),
            (48, "48 hrs"),
            (72, "3 days (72 hrs)"),
            (168, "7 days (max)"),
        ]
        pair_hours = sc3.selectbox(
            "Look ahead",
            options=[h for h, _ in horizon_options],
            index=1,
            format_func=lambda h: dict(horizon_options).get(h, f"{h} hrs"),
        )

        raw_a, raw_b = [], []
        try:
            raw_a = search_catalog(q_a, limit=40)
            raw_b = search_catalog(q_b, limit=40)
        except Exception:
            st.caption("Restart the API server to enable live real-object search.")

        opts_a = _merge_search_with_custom(q_a, raw_a)
        opts_b = _merge_search_with_custom(q_b, raw_b)

        pc1, pc2, pc3 = st.columns([2, 2, 1])
        sel_a = pc1.selectbox("Object 1", options=opts_a, format_func=_fmt_option, index=0, key="pair_sel_a") if opts_a else None
        default_b_idx = 1 if len(opts_b) > 1 else 0
        sel_b = pc2.selectbox("Object 2", options=opts_b, format_func=_fmt_option, index=default_b_idx, key="pair_sel_b") if opts_b else None
        compare_clicked = pc3.button("Track Pair", type="primary", width="stretch")

        if compare_clicked and sel_a and sel_b:
            if _option_key(sel_a) == _option_key(sel_b):
                st.warning("Please pick two different objects to compare.")
            elif sel_a.get("is_custom") or sel_b.get("is_custom"):
                # Handle custom-vs-custom OR custom-vs-real cleanly right in the app!
                with st.spinner("Building custom orbit paths & comparing risk..."):
                    custom_list = []
                    real_obj = None
                    real_orbit = None
                    for opt in (sel_a, sel_b):
                        if opt.get("is_custom"):
                            custom_list.append(opt["_raw"])
                        else:
                            real_obj = opt
                            try:
                                detail = fetch_object_detail(int(opt["norad_id"]))
                                real_orbit = detail.get("orbit_track", [])
                            except Exception:
                                real_orbit = []
                    st.session_state["custom_pair_result"] = {
                        "mode": "with_custom",
                        "sel_a": sel_a,
                        "sel_b": sel_b,
                        "custom_items": custom_list,
                        "real_obj": real_obj,
                        "real_orbit": real_orbit,
                    }
            else:
                with st.spinner("Propagating both objects & computing closest approach..."):
                    try:
                        res = run_pair_analysis(sel_a["norad_id"], sel_b["norad_id"], hours=pair_hours)
                        res["mode"] = "real_pair"
                        st.session_state["custom_pair_result"] = res
                    except Exception as exc:
                        st.error(f"Could not analyze pair: {exc}")

        if st.session_state.get("custom_pair_result"):
            if st.button("Clear Custom Pair View (return to all close calls)"):
                st.session_state.pop("custom_pair_result", None)
                st.rerun()

    # If user is actively tracking a custom 2-object pair, render it right on the 3D Earth!
    custom_pair = st.session_state.get("custom_pair_result")
    if custom_pair and custom_pair.get("mode") == "with_custom":
        a_opt, b_opt = custom_pair["sel_a"], custom_pair["sel_b"]
        h_gap = abs(float(a_opt["altitude_km"]) - float(b_opt["altitude_km"]))
        ang_gap = abs(float(a_opt["inclination_deg"]) - float(b_opt["inclination_deg"]))
        fig_c = _build_realistic_globe(
            df=pd.DataFrame(),
            selected_row=None,
            orbit_a=None,
            orbit_b=None,
            enabled_types={"payload", "debris", "station", "rocket_body"},
            show_orbits=False,
            show_ground_pin=False,
            show_atmosphere=True,
            custom_items=custom_pair["custom_items"],
        )
        # Overlay real object orbit ring if one of the two picks is a live catalog object
        if custom_pair.get("real_obj") and custom_pair.get("real_orbit"):
            ro = _rotate_orbit_to_ecef(custom_pair["real_orbit"])
            if ro is not None and not ro.empty:
                fig_c.add_trace(
                    go.Scatter3d(
                        x=ro["ex"],
                        y=ro["ey"],
                        z=ro["ez"],
                        mode="lines",
                        name=f"Orbit: {custom_pair['real_obj']['name']}",
                        line=dict(color="#38bdf8", width=4),
                        hoverinfo="skip",
                    )
                )
        left, right = st.columns([2.25, 1.0])
        with left:
            st.plotly_chart(fig_c, width="stretch")
        with right:
            st.subheader("Custom Pair Comparison")
            if h_gap <= 25.0:
                st.error(f"⚠️ **Shared Orbit Shell!** Only **{h_gap:.1f} km** apart in height.")
            else:
                st.success(f"✅ Separated by **{h_gap:.1f} km** in height.")
            st.markdown(f"**Object 1:** {a_opt['name']} (`{a_opt['altitude_km']:.1f} km`, `{a_opt['inclination_deg']:.1f}°`)")
            st.markdown(f"**Object 2:** {b_opt['name']} (`{b_opt['altitude_km']:.1f} km`, `{b_opt['inclination_deg']:.1f}°`)")
            st.divider()
            st.metric("Height Gap", f"{h_gap:.1f} km")
            st.metric("Path Angle Gap", f"{ang_gap:.1f}°")
            for cit in custom_pair["custom_items"]:
                stats = compute_custom_collision_stats(cit, top_n=5)
                st.markdown(
                    f"**⭐ {cit['name']}:** Prob `{format_probability_plain(cit['collision_prob'])}` · "
                    f"Risk `{cit['risk_level']}` · `{stats['shell_total']:,}` objects in ±25 km shell"
                )
            st.caption(
                "Custom materials show circular orbit paths spaced for visibility (no exact launch epoch). "
                "Pick two real catalog objects for exact sub-second TCA and ground-track pin."
            )
        return

    if custom_pair:
        tca_dt = pd.Timestamp(custom_pair["tca_utc"]).to_pydatetime()
        xa, ya, za = teme_to_ecef(custom_pair["pos_a_x"], custom_pair["pos_a_y"], custom_pair["pos_a_z"], tca_dt)
        xb, yb, zb = teme_to_ecef(custom_pair["pos_b_x"], custom_pair["pos_b_y"], custom_pair["pos_b_z"], tca_dt)
        pair_row = pd.Series(
            {
                "name_a": custom_pair["name_a"],
                "name_b": custom_pair["name_b"],
                "type_a": custom_pair["type_a"],
                "type_b": custom_pair["type_b"],
                "alt_a_km": custom_pair["alt_a_km"],
                "alt_b_km": custom_pair["alt_b_km"],
                "over_region": custom_pair["over_region"],
                "over_coords": custom_pair["over_coords"],
                "over_label": custom_pair["over_label"],
                "lat_deg": custom_pair["lat_deg"],
                "lon_deg": custom_pair["lon_deg"],
                "ecef_a_x": float(xa),
                "ecef_a_y": float(ya),
                "ecef_a_z": float(za),
                "ecef_b_x": float(xb),
                "ecef_b_y": float(yb),
                "ecef_b_z": float(zb),
            }
        )
        left, right = st.columns([2.25, 1.0])
        with left:
            fig_pair = _build_realistic_globe(
                df=pd.DataFrame(),
                selected_row=pair_row,
                orbit_a=custom_pair["orbit_a"],
                orbit_b=custom_pair["orbit_b"],
                enabled_types={"payload", "debris", "station", "rocket_body"},
                show_orbits=True,
                show_ground_pin=True,
                show_atmosphere=True,
            )
            st.plotly_chart(fig_pair, width="stretch")
        with right:
            st.subheader("Custom Pair Result")
            if custom_pair.get("accuracy_warning"):
                st.warning(custom_pair["accuracy_warning"])
            st.error(f"📍 **Closest Pass Above:** {custom_pair['over_region']}  \n`{custom_pair['over_coords']}`")
            st.markdown(f"**Object 1:** {custom_pair['name_a']} (`{custom_pair['type_a']}`, `{custom_pair['alt_a_km']} km`)")
            st.markdown(f"**Object 2:** {custom_pair['name_b']} (`{custom_pair['type_b']}`, `{custom_pair['alt_b_km']} km`)")
            st.markdown(f"**Closest Time (UTC):** `{custom_pair['tca_utc']}`")
            st.divider()
            st.metric("Closest Distance", f"{custom_pair['miss_distance_km']:.2f} km")
            st.metric("Collision Probability", format_probability_plain(custom_pair["pc_proxy"]))
            st.metric("Closing Speed", f"{custom_pair['relative_velocity_km_s']:.2f} km/s")
            st.metric("Crossing Angle", f"{custom_pair['crossing_angle_deg']:.1f}°")
        return

    # Clear checkboxes to select/unselect debris & object types
    st.caption("**Show / hide object types on the map:**")
    tc1, tc2, tc3, tc4, tc5, tc6, tc7, tc8 = st.columns([1.05, 0.85, 1.0, 1.15, 1.05, 0.95, 0.95, 1.0])
    show_sat = tc1.checkbox("🛰️ Satellites", value=True)
    show_deb = tc2.checkbox("🪨 Debris", value=True)
    show_sta = tc3.checkbox("🏠 Stations", value=True)
    show_rb = tc4.checkbox("🚀 Rocket Bodies", value=True)
    show_custom = tc5.checkbox("⭐ My Materials", value=True)
    show_orbits = tc6.checkbox("Orbit paths", value=True)
    show_pin = tc7.checkbox("Ground pin", value=True)
    show_atmo = tc8.checkbox("Atmosphere", value=True)

    custom_to_plot: list[dict] = []
    if show_custom:
        try:
            custom_to_plot = [it for it in fetch_materials(limit=250).get("items", []) if it.get("is_custom")]
        except Exception:
            custom_to_plot = []

    enabled_types: set[str] = set()
    if show_sat:
        enabled_types.add("payload")
    if show_deb:
        enabled_types.add("debris")
    if show_sta:
        enabled_types.add("station")
    if show_rb:
        enabled_types.add("rocket_body")

    f1, f2 = st.columns(2)
    max_dist = f1.slider("Max Miss Distance (km)", 1.0, 25.0, 20.0, 0.5)
    min_risk = f2.slider("Minimum ML Risk Score", 0.0, 1.0, 0.0, 0.05)

    try:
        with st.spinner("Loading close approaches..."):
            payload = fetch_conjunctions(
                min_risk=min_risk,
                max_distance_km=max_dist,
                object_type="all",
                limit=250,
            )
    except Exception as exc:
        st.error(f"Unable to reach API at `{API_BASE_URL}`: {exc}")
        return

    items = payload.get("items", [])
    if not items:
        st.info("No close approaches match these filters.")
        return

    df_all = _enrich_with_ecef_and_regions(pd.DataFrame(items))

    # Filter by selected checkboxes
    if not enabled_types:
        st.warning("All object types are unchecked — check at least one box above (like Satellites or Debris).")
        return

    df = df_all.loc[
        df_all["type_a"].str.lower().isin(enabled_types)
        | df_all["type_b"].str.lower().isin(enabled_types)
    ].reset_index(drop=True)

    if df.empty:
        st.info("No close approaches involve the checked object types under the current sliders.")
        return

    # Optional multiselect to focus on specific named objects
    all_names = sorted(set(df["name_a"].tolist()) | set(df["name_b"].tolist()))
    chosen_names = st.multiselect(
        "Optional: Select specific object(s) or debris to isolate",
        options=all_names,
        default=[],
        placeholder="Showing all checked types (leave empty for all)",
    )
    if chosen_names:
        chosen_set = set(chosen_names)
        df = df.loc[df["name_a"].isin(chosen_set) | df["name_b"].isin(chosen_set)].reset_index(drop=True)

    if df.empty:
        st.info("No close approaches match the selected objects.")
        return

    df["Collision Prob"] = df["pc_proxy"].map(format_probability_plain)
    nice_df = df[
        [
            "name_a",
            "type_a",
            "name_b",
            "type_b",
            "over_label",
            "tca_utc",
            "miss_distance_km",
            "Collision Prob",
        ]
    ].rename(
        columns={
            "name_a": "Object A",
            "type_a": "Type A",
            "name_b": "Object B",
            "type_b": "Type B",
            "over_label": "Above Part of Earth",
            "tca_utc": "Closest Time (UTC)",
            "miss_distance_km": "Miss Distance (km)",
        }
    )

    selection = st.dataframe(
        nice_df,
        width="stretch",
        height=230,
        on_select="rerun",
        selection_mode="single-row",
        hide_index=True,
    )

    selected_idx = 0
    if selection and selection.selection and selection.selection.rows:
        selected_idx = int(selection.selection.rows[0])
    row = df.iloc[selected_idx]

    orbit_a, orbit_b = None, None
    if show_orbits:
        with st.spinner("Drawing orbit paths..."):
            try:
                detail_a = fetch_object_detail(int(row["norad_a"]), str(row["tca_utc"]))
                detail_b = fetch_object_detail(int(row["norad_b"]), str(row["tca_utc"]))
                orbit_a = detail_a.get("orbit_track", [])
                orbit_b = detail_b.get("orbit_track", [])
            except Exception:
                pass

    left, right = st.columns([2.25, 1.0])
    with left:
        fig = _build_realistic_globe(
            df=df,
            selected_row=row,
            orbit_a=orbit_a,
            orbit_b=orbit_b,
            enabled_types=enabled_types,
            show_orbits=show_orbits,
            show_ground_pin=show_pin,
            show_atmosphere=show_atmo,
            custom_items=custom_to_plot if show_custom else None,
        )
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Close Call Summary")
        st.error(f"📍 **Above:** {row['over_region']}  \nCoordinates: `{row['over_coords']}`")
        st.markdown(f"**Object A:** {row['name_a']} (`{row['type_a']}`)")
        st.markdown(f"**Object B:** {row['name_b']} (`{row['type_b']}`)")
        st.markdown(f"**Closest Time (UTC):** `{row['tca_utc']}`")
        st.divider()
        st.metric("Collision Probability", format_probability_plain(row["pc_proxy"]))
        st.metric("Miss Distance", f"{row['miss_distance_km']:.2f} km")
        st.metric("Height Above Earth", f"{row['alt_a_km']:.0f} km")
        st.metric("Closing Speed", f"{row['relative_velocity_km_s']:.2f} km/s")
        st.metric("ML Risk Score", f"{row['risk_score']:.3f}")
        st.caption(
            "Tip: The camera automatically aims at the collision region. "
            "Drag to rotate Earth or click any colored item in the map legend to hide/show it."
        )
