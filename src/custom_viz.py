"""3D orbital path generator and detailed collision stats for user-added custom materials."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

import config

MU_EARTH_KM3_S2 = 398600.4418
CUSTOM_COLORS = ["#00f5d4", "#ff4d6d", "#facc15", "#a78bfa", "#38bdf8", "#fb923c"]


def orbital_period_minutes(height_km: float) -> float:
    """Kepler's third law circular orbital period in minutes."""
    r = config.EARTH_RADIUS_KM + max(float(height_km), 100.0)
    return (2.0 * math.pi * math.sqrt((r ** 3) / MU_EARTH_KM3_S2)) / 60.0


def build_custom_orbit_ring(
    height_km: float,
    inclination_deg: float,
    raan_deg: float = 0.0,
    n_points: int = 180,
) -> pd.DataFrame:
    """Generate a smooth 3D circular orbit path (km) around Earth."""
    r = config.EARTH_RADIUS_KM + max(float(height_km), 120.0)
    inc = math.radians(float(inclination_deg))
    raan = math.radians(float(raan_deg))
    u = np.linspace(0.0, 2.0 * math.pi, n_points)

    # Rotate orbital circle by inclination (x-axis) then RAAN (z-axis)
    cos_u, sin_u = np.cos(u), np.sin(u)
    cos_i, sin_i = math.cos(inc), math.sin(inc)
    cos_o, sin_o = math.cos(raan), math.sin(raan)

    x = r * (cos_o * cos_u - sin_o * sin_u * cos_i)
    y = r * (sin_o * cos_u + cos_o * sin_u * cos_i)
    z = r * (sin_u * sin_i)

    return pd.DataFrame({"x_km": x, "y_km": y, "z_km": z})


def compute_custom_collision_stats(
    item: dict,
    catalog_path: Path | None = None,
    top_n: int = 12,
) -> dict:
    """Compute detailed collision statistics for a custom material against the real master catalog."""
    if catalog_path is None:
        master = config.DATA_DIR / "master_catalog.parquet"
        catalog_path = master if master.exists() else config.CATALOG_PARQUET_PATH

    height_km = float(item["height_km"])
    inc_deg = float(item["inclination_deg"])
    speed_km_s = float(item["speed_km_s"])
    radius_m = float(item.get("radius_m") or 5.0)
    period_min = orbital_period_minutes(height_km)
    orbits_per_day = 1440.0 / period_min

    nominal_speed = math.sqrt(MU_EARTH_KM3_S2 / (config.EARTH_RADIUS_KM + max(height_km, 100.0)))

    if not Path(catalog_path).exists():
        return {
            "period_min": round(period_min, 1),
            "orbits_per_day": round(orbits_per_day, 1),
            "nominal_speed_km_s": round(nominal_speed, 3),
            "speed_diff_km_s": round(speed_km_s - nominal_speed, 3),
            "shell_total": 0,
            "shell_breakdown": {},
            "neighbors": pd.DataFrame(),
        }

    df = pd.read_parquet(catalog_path)
    alt_diff = (df["altitude_km"].astype(float) - height_km).abs()
    shell = df.loc[alt_diff <= 25.0].copy()
    shell["alt_gap_km"] = alt_diff.loc[shell.index].round(2)
    shell["inc_gap_deg"] = (shell["inclination_deg"].astype(float) - inc_deg).abs().round(1)
    shell["proximity_score"] = np.sqrt(shell["alt_gap_km"] ** 2 + (0.08 * shell["inc_gap_deg"]) ** 2)

    breakdown = {str(k): int(v) for k, v in shell["object_type"].value_counts().to_dict().items()}
    top = shell.sort_values("proximity_score", ascending=True).head(top_n)

    cols_keep = ["name", "norad_id", "object_type", "altitude_km", "inclination_deg", "alt_gap_km", "inc_gap_deg"]
    for extra in ("owner", "best_mass_kg", "best_diameter_m"):
        if extra in top.columns:
            cols_keep.append(extra)

    neighbors = top[cols_keep].rename(
        columns={
            "name": "Neighbor Name",
            "norad_id": "NORAD ID",
            "object_type": "Type",
            "altitude_km": "Height (km)",
            "inclination_deg": "Path Angle (°)",
            "alt_gap_km": "Height Gap (km)",
            "inc_gap_deg": "Angle Gap (°)",
            "owner": "Owner",
            "best_mass_kg": "Mass (kg)",
            "best_diameter_m": "Size (m)",
        }
    ).reset_index(drop=True)

    return {
        "period_min": round(period_min, 1),
        "orbits_per_day": round(orbits_per_day, 1),
        "nominal_speed_km_s": round(nominal_speed, 3),
        "speed_diff_km_s": round(speed_km_s - nominal_speed, 3),
        "shell_total": int(len(shell)),
        "shell_breakdown": breakdown,
        "neighbors": neighbors,
        "radius_m": radius_m,
    }


def add_custom_materials_to_figure(
    fig,
    items: Sequence[dict],
    show_markers: bool = True,
) -> None:
    """Overlay selected custom material orbit paths (and current marker) on a Plotly 3D figure."""
    import plotly.graph_objects as go

    for idx, item in enumerate(items):
        color = CUSTOM_COLORS[idx % len(CUSTOM_COLORS)]
        # Spread ascending nodes cleanly so crossing custom orbits visually intersect in 3D
        raan_deg = (idx * 52.0) % 360.0
        ring = build_custom_orbit_ring(
            height_km=float(item["height_km"]),
            inclination_deg=float(item["inclination_deg"]),
            raan_deg=raan_deg,
            n_points=180,
        )
        fig.add_trace(
            go.Scatter3d(
                x=ring["x_km"],
                y=ring["y_km"],
                z=ring["z_km"],
                mode="lines",
                name=f"⭐ Path: {item['name']} ({item['height_km']:.0f} km, {item['inclination_deg']:.1f}°)",
                line=dict(color=color, width=5),
                hoverinfo="text",
                text=[
                    f"<b>{item['name']}</b><br>"
                    f"Height: {item['height_km']:.1f} km<br>"
                    f"Speed: {item['speed_km_s']:.2f} km/s<br>"
                    f"Path: {item['path']}<br>"
                    f"Collision Prob: {item['collision_prob']*100:.4f}%"
                ] * len(ring),
            )
        )
        if show_markers:
            # Place marker along ascending portion of the orbit ring
            pos_idx = (idx * 22 + 18) % len(ring)
            pt = ring.iloc[pos_idx]
            fig.add_trace(
                go.Scatter3d(
                    x=[float(pt["x_km"])],
                    y=[float(pt["y_km"])],
                    z=[float(pt["z_km"])],
                    mode="markers+text",
                    name=f"⭐ {item['name']}",
                    text=[item["name"]],
                    textposition="top center",
                    textfont=dict(color=color, size=12),
                    marker=dict(size=8, color=color, symbol="diamond", line=dict(color="#ffffff", width=1.2)),
                    hoverinfo="text",
                    hovertext=[
                        f"<b>{item['name']}</b><br>"
                        f"Height: {item['height_km']:.1f} km | Speed: {item['speed_km_s']:.2f} km/s<br>"
                        f"Risk Level: {item['risk_level']} | Prob: {item['collision_prob']*100:.4f}%"
                    ],
                )
            )
