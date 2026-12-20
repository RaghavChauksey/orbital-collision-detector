"""Material list builder and physics-based collision risk estimator for custom objects."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import math
import uuid

import numpy as np
import pandas as pd

import config

MU_EARTH_KM3_S2 = 398600.4418

TYPE_DISPLAY_LABELS = {
    "payload": "Satellite",
    "station": "Space Station",
    "rocket_body": "Rocket Body",
    "debris": "Debris",
    "custom": "Custom Material",
}


def circular_speed_km_s(altitude_km: float) -> float:
    """Compute circular orbital speed (km/s) at a given altitude above Earth."""
    radius = config.EARTH_RADIUS_KM + max(float(altitude_km), 100.0)
    return math.sqrt(MU_EARTH_KM3_S2 / radius)


def describe_orbit_path(inclination_deg: float, altitude_km: float) -> str:
    """Return a plain-English description of an object's orbital path."""
    inc = float(inclination_deg)
    alt = float(altitude_km)

    if alt > 30000:
        band = "GEO"
    elif alt > 2000:
        band = "MEO"
    else:
        band = "LEO"

    if inc < 20.0:
        plane = "Equatorial"
    elif inc < 60.0:
        plane = "Mid-Angle"
    elif inc < 82.0:
        plane = "High-Angle"
    elif inc <= 102.0:
        plane = "Polar / Sun-Sync"
    else:
        plane = "Retrograde"

    return f"{plane} {band} ({inc:.1f}°)"


def risk_level_from_prob(prob: float, miss_km: float | None = None) -> str:
    """Map collision probability to operational NASA/ESA-inspired plain-English risk tiers.

    - High  (🔴): Pc >= 1e-4  (>= 0.01%, ~1 in 10,000 — NASA red-alert maneuver threshold)
                  or extremely tight miss <= 0.5 km
    - Watch (🟡): 1e-6 <= Pc < 1e-4 (0.0001% - 0.01% — ESA monitoring threshold)
                  or close pass 0.5 - 5.0 km
    - Safe  (🟢): Pc < 1e-6 and miss > 5.0 km (or no close approach)
    """
    p = float(prob)
    if p >= 1e-4 or (miss_km is not None and miss_km <= 0.5):
        return "High"
    if p >= 1e-6 or (miss_km is not None and miss_km <= 5.0):
        return "Watch"
    return "Safe"


def load_custom_objects(path: Path = config.CUSTOM_OBJECTS_JSON_PATH) -> list[dict]:
    """Load persisted custom materials from local JSON store."""
    path = Path(path)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_custom_objects(items: list[dict], path: Path = config.CUSTOM_OBJECTS_JSON_PATH) -> None:
    """Persist custom materials to local JSON store."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, indent=2), encoding="utf-8")


def estimate_custom_object_risk(
    name: str,
    object_type: str,
    height_km: float,
    speed_km_s: float,
    inclination_deg: float,
    radius_m: float,
    catalog_df: pd.DataFrame,
) -> dict:
    """Estimate collision probability proxy for a user-defined material against the catalog.

    Uses altitude-shell congestion (±15 km), inclination plane separation, speed mismatch,
    and combined hard-body radius in an isotropic Gaussian screening formula.
    """
    alt_arr = catalog_df["altitude_km"].to_numpy(dtype=np.float64) if not catalog_df.empty else np.array([])
    inc_arr = catalog_df["inclination_deg"].to_numpy(dtype=np.float64) if not catalog_df.empty else np.array([])
    names_arr = catalog_df["name"].to_numpy() if not catalog_df.empty else np.array([])
    ids_arr = catalog_df["norad_id"].to_numpy() if not catalog_df.empty else np.array([])

    nominal_speed = circular_speed_km_s(height_km)
    speed_delta = abs(speed_km_s - nominal_speed)

    if len(alt_arr) == 0:
        return {
            "id": f"custom-{uuid.uuid4().hex[:8]}",
            "name": name.strip(),
            "object_type": object_type,
            "type_label": TYPE_DISPLAY_LABELS.get(object_type, "Custom Material"),
            "height_km": round(float(height_km), 1),
            "speed_km_s": round(float(speed_km_s), 3),
            "inclination_deg": round(float(inclination_deg), 1),
            "path": describe_orbit_path(inclination_deg, height_km),
            "radius_m": round(float(radius_m), 1),
            "collision_prob": 0.0,
            "closest_miss_km": None,
            "closest_neighbor": "Catalog unavailable",
            "neighbors_in_shell": 0,
            "risk_level": "Safe",
            "is_custom": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "note": "No catalog loaded for comparison.",
        }

    alt_diff = np.abs(alt_arr - height_km)
    in_shell_mask = alt_diff <= 25.0
    neighbors_in_shell = int(np.sum(in_shell_mask))

    # Rank neighbors by combined altitude + inclination proximity
    inc_diff = np.abs(inc_arr - inclination_deg)
    # Crossing orbits at the same altitude still intersect twice per revolution
    # so altitude gap dominates, with inclination plane alignment adjusting proximity
    effective_dist_km = np.sqrt(alt_diff ** 2 + (0.08 * inc_diff) ** 2)
    best_idx = int(np.argmin(effective_dist_km))
    closest_alt_gap = float(alt_diff[best_idx])
    closest_name = f"{names_arr[best_idx]} (NORAD {int(ids_arr[best_idx])})"

    # Physical screening proxy: higher shell density + larger radius + crossing speed increases risk
    r_hb_km = max(float(radius_m), 0.1) / 1000.0 + 0.01  # object radius + 10 m typical neighbor
    sigma_km = min(1.5 + 0.8 * speed_delta, 10.0)
    # Expected closest miss proxy in 24h scales down with local shell density
    density_factor = max(neighbors_in_shell, 1)
    est_miss_km = max(
        0.15,
        closest_alt_gap + 18.0 / math.sqrt(density_factor),
    )

    # Single-encounter isotropic Gaussian Pc proxy × expected close encounters in shell
    single_pc = (r_hb_km ** 2 / (2.0 * sigma_km ** 2)) * math.exp(-(est_miss_km ** 2) / (2.0 * sigma_km ** 2))
    # Cap encounters scaling reasonably so values stay realistic in [0, 1]
    expected_crossings = 1.0 + 0.02 * density_factor * (1.0 + 0.35 * speed_delta)
    total_pc = float(np.clip(1.0 - (1.0 - min(single_pc, 0.999999)) ** expected_crossings, 0.0, 1.0))

    risk_level = risk_level_from_prob(total_pc, miss_km=est_miss_km)
    note = (
        f"Found {neighbors_in_shell:,} tracked objects within ±25 km height. "
        f"Physics screening estimate (no covariance)."
    )
    if speed_delta > 0.8:
        note += f" Note: {speed_km_s:.2f} km/s differs from circular orbit speed ({nominal_speed:.2f} km/s)."

    return {
        "id": f"custom-{uuid.uuid4().hex[:8]}",
        "name": name.strip(),
        "object_type": object_type,
        "type_label": TYPE_DISPLAY_LABELS.get(object_type, "Custom Material"),
        "height_km": round(float(height_km), 1),
        "speed_km_s": round(float(speed_km_s), 3),
        "inclination_deg": round(float(inclination_deg), 1),
        "path": describe_orbit_path(inclination_deg, height_km),
        "radius_m": round(float(radius_m), 1),
        "collision_prob": round(total_pc, 8),
        "closest_miss_km": round(est_miss_km, 2),
        "closest_neighbor": closest_name,
        "neighbors_in_shell": neighbors_in_shell,
        "risk_level": risk_level,
        "is_custom": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "note": note,
    }


def build_materials_list(
    catalog_df: pd.DataFrame,
    events_df: pd.DataFrame,
    custom_objects: list[dict] | None = None,
    limit: int = 200,
) -> list[dict]:
    """Return a clean, non-technical list of custom + tracked objects sorted by risk."""
    results: list[dict] = []

    if custom_objects:
        for item in reversed(custom_objects):
            results.append(item)

    if catalog_df.empty:
        return results[:limit]

    # Aggregate worst-case conjunction stats per NORAD ID
    stats: dict[int, tuple[float, float, int]] = {}
    if not events_df.empty:
        for side_id, side_miss, side_pc, side_risk in (
            ("norad_a", "miss_distance_km", "pc_proxy", "risk_score"),
            ("norad_b", "miss_distance_km", "pc_proxy", "risk_score"),
        ):
            grp = (
                events_df.groupby(side_id)
                .agg(
                    min_miss=(side_miss, "min"),
                    max_pc=(side_pc, "max"),
                    max_risk=(side_risk, "max"),
                    count=(side_id, "size"),
                )
            )
            for nid, row in grp.iterrows():
                nid_int = int(nid)
                prev = stats.get(nid_int)
                cand_prob = float(max(row["max_pc"], 0.0))
                cand_miss = float(row["min_miss"])
                cand_cnt = int(row["count"])
                if prev is None:
                    stats[nid_int] = (cand_prob, cand_miss, cand_cnt)
                else:
                    stats[nid_int] = (
                        max(prev[0], cand_prob),
                        min(prev[1], cand_miss),
                        prev[2] + cand_cnt,
                    )

    # Prioritize objects with detected close approaches, ensuring High, Watch, and Safe are represented
    cat_records = catalog_df.copy()
    cat_records["_has_event"] = cat_records["norad_id"].map(lambda x: 1 if int(x) in stats else 0)
    cat_records["_pc"] = cat_records["norad_id"].map(lambda x: stats[int(x)][0] if int(x) in stats else 0.0)
    cat_records["_miss"] = cat_records["norad_id"].map(lambda x: stats[int(x)][1] if int(x) in stats else 9999.0)
    cat_records["_risk"] = [
        risk_level_from_prob(p, None if m >= 9000.0 else m)
        for p, m in zip(cat_records["_pc"], cat_records["_miss"])
    ]

    remaining_slots = max(0, limit - len(results))
    high_df = cat_records.loc[cat_records["_risk"] == "High"].sort_values(["_pc", "_miss"], ascending=[False, True])
    watch_df = cat_records.loc[cat_records["_risk"] == "Watch"].sort_values(["_pc", "_miss"], ascending=[False, True])
    safe_df = cat_records.loc[cat_records["_risk"] == "Safe"].sort_values(["_has_event", "_pc", "_miss"], ascending=[False, False, True])

    # Include High items first, then a balanced sample of Watch and Safe so all 3 levels show clearly
    if remaining_slots >= 60:
        n_high = min(len(high_df), max(20, int(remaining_slots * 0.35)))
        n_watch = min(len(watch_df), max(20, int(remaining_slots * 0.40)))
        n_safe = min(len(safe_df), max(0, remaining_slots - n_high - n_watch))
        chosen_parts = [high_df.head(n_high), watch_df.head(n_watch), safe_df.head(n_safe)]
        cat_records = pd.concat(chosen_parts, ignore_index=True)
        # Fill any leftover slots from remaining watch/safe rows
        if len(cat_records) < remaining_slots:
            used_ids = set(cat_records["norad_id"].tolist())
            extra = pd.concat([high_df, watch_df, safe_df], ignore_index=True)
            extra = extra.loc[~extra["norad_id"].isin(used_ids)].head(remaining_slots - len(cat_records))
            cat_records = pd.concat([cat_records, extra], ignore_index=True)
    else:
        cat_records = pd.concat([high_df, watch_df, safe_df], ignore_index=True).head(remaining_slots)

    for row in cat_records.itertuples(index=False):
        nid = int(row.norad_id)
        alt_km = float(row.altitude_km) if pd.notna(row.altitude_km) else 0.0
        inc_deg = float(row.inclination_deg) if pd.notna(row.inclination_deg) else 0.0
        speed_km_s = circular_speed_km_s(alt_km)
        obj_type = str(row.object_type)

        if nid in stats:
            prob, miss_km, cnt = stats[nid]
            miss_out: float | None = round(miss_km, 2)
            note = f"{cnt} close approach(es) detected in 12h window"
        else:
            prob = 0.0
            miss_out = None
            note = "No close approach (<20 km) in current 12h window"

        results.append(
            {
                "id": f"norad-{nid}",
                "norad_id": nid,
                "name": str(row.name),
                "object_type": obj_type,
                "type_label": TYPE_DISPLAY_LABELS.get(obj_type, obj_type.title()),
                "height_km": round(alt_km, 1),
                "speed_km_s": round(speed_km_s, 3),
                "inclination_deg": round(inc_deg, 1),
                "path": describe_orbit_path(inc_deg, alt_km),
                "radius_m": None,
                "collision_prob": round(prob, 8),
                "closest_miss_km": miss_out,
                "closest_neighbor": None,
                "neighbors_in_shell": None,
                "risk_level": risk_level_from_prob(prob, miss_km=miss_out),
                "is_custom": False,
                "created_at": str(row.epoch),
                "note": note,
            }
        )

    return results
