"""Generate an animated 3D orbital conjunction demo GIF from real propagated events."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sgp4.api import Satrec

import config
from src.ingest import load_saved_catalog
from src.propagate import propagate_object_track


def generate_demo_gif(
    output_path: Path = config.DEMO_GIF_PATH,
    n_frames: int = 36,
) -> Path:
    """Render a rotating 3D Earth + highlighted real conjunction orbit pair to GIF."""
    events = pd.read_parquet(config.EVENTS_PARQUET_PATH)
    catalog = load_saved_catalog(config.CATALOG_PARQUET_PATH)
    cat_map = {int(r.norad_id): r for r in catalog.itertuples(index=False)}

    # Pick closest real conjunction where both objects exist in catalog
    top = events.sort_values("miss_distance_km", ascending=True).iloc[0]
    row_a = cat_map[int(top["norad_a"])]
    row_b = cat_map[int(top["norad_b"])]
    tca_dt = pd.Timestamp(top["tca_utc"]).to_pydatetime()
    if tca_dt.tzinfo is None:
        tca_dt = tca_dt.replace(tzinfo=timezone.utc)

    track_a = propagate_object_track(Satrec.twoline2rv(row_a.line1, row_a.line2), tca_dt, 95, 90)
    track_b = propagate_object_track(Satrec.twoline2rv(row_b.line1, row_b.line2), tca_dt, 95, 90)

    # Sample up to 180 conjunction markers for background context
    bg = events.head(180)
    u = np.linspace(0, 2 * np.pi, 36)
    v = np.linspace(0, np.pi, 18)
    ex = config.EARTH_RADIUS_KM * np.outer(np.cos(u), np.sin(v))
    ey = config.EARTH_RADIUS_KM * np.outer(np.sin(u), np.sin(v))
    ez = config.EARTH_RADIUS_KM * np.outer(np.ones_like(u), np.cos(v))

    frames: list[Image.Image] = []
    fig = plt.figure(figsize=(8.0, 5.2), dpi=100)
    fig.patch.set_facecolor("#0b1120")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#0b1120")

    for k in range(n_frames):
        ax.cla()
        ax.set_facecolor("#0b1120")
        ax.plot_surface(ex, ey, ez, color="#134074", alpha=0.55, edgecolor="#1e6091", linewidth=0.25)

        sc = ax.scatter(
            bg["pos_a_x"],
            bg["pos_a_y"],
            bg["pos_a_z"],
            c=bg["miss_distance_km"],
            cmap="RdYlGn",
            vmin=0,
            vmax=20,
            s=10,
            alpha=0.75,
        )
        ax.plot(track_a["x_km"], track_a["y_km"], track_a["z_km"], color="#38bdf8", lw=1.8, label=f"A: {top['name_a']}")
        ax.plot(track_b["x_km"], track_b["y_km"], track_b["z_km"], color="#f472b6", lw=1.8, label=f"B: {top['name_b']}")
        ax.scatter(
            [top["pos_a_x"], top["pos_b_x"]],
            [top["pos_a_y"], top["pos_b_y"]],
            [top["pos_a_z"], top["pos_b_z"]],
            color=["#38bdf8", "#f472b6"],
            s=65,
            edgecolors="#facc15",
            linewidths=1.6,
        )

        lim = 8200
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_axis_off()
        ax.view_init(elev=22, azim=k * (360.0 / n_frames))
        ax.set_title(
            f"Orbital Collision Risk Detector — Real CelesTrak Conjunction\n"
            f"{top['name_a']} vs {top['name_b']}  |  Miss: {top['miss_distance_km']:.2f} km  |  "
            f"Rel Vel: {top['relative_velocity_km_s']:.2f} km/s",
            color="#f8fafc",
            fontsize=10.5,
            pad=8,
        )
        ax.legend(loc="lower center", ncol=2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.1)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE))

    plt.close(fig)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=110,
        loop=0,
        optimize=True,
    )
    print(f"Saved animated demo GIF to {output_path} ({len(frames)} frames, {output_path.stat().st_size // 1024} KB)")
    return output_path


if __name__ == "__main__":
    generate_demo_gif()
