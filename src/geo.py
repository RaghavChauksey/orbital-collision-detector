"""TEME-to-ECEF coordinate conversion and readable Earth ground-track location lookup."""

from __future__ import annotations

from datetime import datetime, timezone
import math

import numpy as np
import pandas as pd
from sgp4.api import jday


def gmst_radians(dt_utc: datetime) -> float:
    """Compute Greenwich Mean Sidereal Time (radians) from a UTC datetime (Vallado)."""
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    else:
        dt_utc = dt_utc.astimezone(timezone.utc)

    sec = dt_utc.second + dt_utc.microsecond / 1_000_000.0
    jd, fr = jday(dt_utc.year, dt_utc.month, dt_utc.day, dt_utc.hour, dt_utc.minute, sec)
    t_ut1 = ((jd - 2451545.0) + fr) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * t_ut1
        + 0.093104 * (t_ut1 ** 2)
        - 6.2e-6 * (t_ut1 ** 3)
    )
    gmst_sec = gmst_sec % 86400.0
    return (gmst_sec / 86400.0) * 2.0 * math.pi


def teme_to_ecef(
    x: float | np.ndarray,
    y: float | np.ndarray,
    z: float | np.ndarray,
    dt_utc: datetime,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate TEME (inertial) coordinates into ECEF (Earth-fixed) coordinates in km."""
    theta = gmst_radians(dt_utc)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    x_ecef = cos_t * x_arr + sin_t * y_arr
    y_ecef = -sin_t * x_arr + cos_t * y_arr
    return x_ecef, y_ecef, z_arr


def teme_to_lat_lon(x_km: float, y_km: float, z_km: float, tca_utc: str | datetime) -> tuple[float, float]:
    """Compute sub-satellite geographic (latitude_deg, longitude_deg) directly beneath a TEME point."""
    dt = pd.Timestamp(tca_utc).to_pydatetime() if isinstance(tca_utc, str) else tca_utc
    xe, ye, ze = teme_to_ecef(x_km, y_km, z_km, dt)
    lon_deg = math.degrees(math.atan2(float(ye), float(xe)))
    lat_deg = math.degrees(math.atan2(float(ze), math.hypot(float(xe), float(ye))))
    return round(lat_deg, 2), round(lon_deg, 2)


def format_lat_lon(lat_deg: float, lon_deg: float) -> str:
    """Format geographic coordinates cleanly for non-technical readers."""
    ns = "N" if lat_deg >= 0 else "S"
    ew = "E" if lon_deg >= 0 else "W"
    return f"{abs(lat_deg):.1f}°{ns}, {abs(lon_deg):.1f}°{ew}"


# Ordered approximate bounding boxes: specific land regions first, then seas, then oceans.
_LAND_BOXES: list[tuple[str, float, float, float, float]] = [
    ("India", 7.0, 35.5, 68.0, 97.5),
    ("Sri Lanka", 5.8, 10.0, 79.5, 82.0),
    ("Japan", 30.0, 46.0, 129.0, 146.0),
    ("United Kingdom & Ireland", 50.0, 59.5, -10.8, 2.0),
    ("Madagascar", -25.8, -12.0, 43.0, 50.6),
    ("New Zealand", -47.5, -34.0, 166.0, 179.0),
    ("Indonesia", -11.0, 6.0, 95.0, 141.0),
    ("Philippines", 5.0, 20.0, 117.0, 127.0),
    ("Greenland", 59.8, 83.6, -73.0, -12.0),
    ("Australia", -44.0, -10.0, 113.0, 154.0),
    ("Middle East", 12.5, 39.0, 34.0, 60.0),
    ("Europe", 36.0, 71.0, -10.0, 40.0),
    ("China & East Asia", 18.0, 53.5, 73.5, 135.0),
    ("Southeast Asia", 1.0, 26.0, 92.0, 110.0),
    ("Central Asia", 36.0, 55.0, 50.0, 88.0),
    ("Russia / Siberia", 50.0, 77.5, 40.0, 180.0),
    ("Russia / Siberia", 50.0, 77.5, -180.0, -169.0),
    ("North Africa", 15.0, 36.0, -17.0, 35.0),
    ("West Africa", 4.0, 15.0, -17.5, 15.0),
    ("East Africa", -12.0, 15.0, 28.0, 51.5),
    ("Central & Southern Africa", -35.0, 4.0, 11.5, 41.0),
    ("United States", 24.5, 49.5, -125.0, -66.5),
    ("Alaska (USA)", 54.0, 71.5, -168.0, -130.0),
    ("Canada", 49.0, 74.0, -141.0, -52.5),
    ("Mexico & Central America", 8.0, 32.5, -118.0, -77.0),
    ("Brazil", -33.5, 5.0, -74.0, -34.5),
    ("South America", -56.0, 12.5, -82.0, -35.0),
]

_SEA_BOXES: list[tuple[str, float, float, float, float]] = [
    ("Mediterranean Sea", 30.0, 46.0, -5.5, 36.5),
    ("Arabian Sea", 5.0, 26.0, 52.0, 77.0),
    ("Bay of Bengal", 5.0, 23.0, 79.0, 99.0),
    ("South China Sea", 0.0, 23.5, 102.0, 122.0),
    ("Gulf of Mexico", 18.0, 30.5, -98.0, -80.5),
    ("Caribbean Sea", 9.0, 22.0, -88.0, -60.0),
    ("Red Sea", 12.5, 30.0, 32.5, 43.5),
]


def region_name_from_lat_lon(lat_deg: float, lon_deg: float) -> str:
    """Return a clean, plain-English Earth region/ocean name for (lat, lon)."""
    if lat_deg >= 66.5:
        for name, la0, la1, lo0, lo1 in _LAND_BOXES:
            if name in ("Greenland", "Canada", "Russia / Siberia", "Alaska (USA)", "Europe"):
                if la0 <= lat_deg <= la1 and lo0 <= lon_deg <= lo1:
                    return f"{name} (Arctic)"
        return "Arctic Ocean"
    if lat_deg <= -60.0:
        return "Antarctica / Southern Ocean" if lat_deg <= -66.0 else "Southern Ocean"

    for name, la0, la1, lo0, lo1 in _SEA_BOXES:
        if la0 <= lat_deg <= la1 and lo0 <= lon_deg <= lo1:
            return name

    for name, la0, la1, lo0, lo1 in _LAND_BOXES:
        if la0 <= lat_deg <= la1 and lo0 <= lon_deg <= lo1:
            return name

    # Ocean basins
    if -70.0 <= lon_deg <= 20.0:
        return "North Atlantic Ocean" if lat_deg >= 0 else "South Atlantic Ocean"
    if 20.0 < lon_deg <= 120.0 and lat_deg < 30.0:
        return "Indian Ocean"
    return "North Pacific Ocean" if lat_deg >= 0 else "South Pacific Ocean"


def describe_ground_point(x_km: float, y_km: float, z_km: float, tca_utc: str | datetime) -> dict:
    """Convert a TEME collision point into ground-track latitude, longitude, and readable region."""
    lat_deg, lon_deg = teme_to_lat_lon(x_km, y_km, z_km, tca_utc)
    region = region_name_from_lat_lon(lat_deg, lon_deg)
    return {
        "lat_deg": lat_deg,
        "lon_deg": lon_deg,
        "coords_str": format_lat_lon(lat_deg, lon_deg),
        "region": region,
        "label": f"{region} ({format_lat_lon(lat_deg, lon_deg)})",
    }
