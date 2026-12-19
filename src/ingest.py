"""TLE ingestion, 24-hour local caching, and catalog parsing."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence
import math
import time

import pandas as pd
import requests
from sgp4.api import Satrec, jday

import config

MU_EARTH_KM3_S2 = 398600.4418
SECONDS_PER_DAY = 86400.0


def _cache_is_fresh(path: Path, max_age_hours: float = config.CACHE_MAX_AGE_HOURS) -> bool:
    """Return True if cached TLE file exists, is non-empty, and is younger than max_age_hours."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    age_seconds = time.time() - path.stat().st_mtime
    return age_seconds < max_age_hours * 3600.0


def download_tle_group(
    group: str,
    cache_dir: Path = config.DATA_DIR,
    max_age_hours: float = config.CACHE_MAX_AGE_HOURS,
    force: bool = False,
    timeout: int = 30,
) -> Path:
    """Download a CelesTrak TLE group and cache locally, skipping if younger than max_age_hours."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{group}.tle"

    if not force and _cache_is_fresh(out_path, max_age_hours=max_age_hours):
        return out_path

    url = f"{config.CELESTRAK_BASE_URL}?GROUP={group}&FORMAT=tle"
    response = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "orbital-collision-detector/1.0"},
    )
    response.raise_for_status()
    text = response.text.strip()
    if not text or not any(line.startswith("1 ") for line in text.splitlines()):
        raise ValueError(f"Unexpected TLE payload received for group '{group}'.")

    out_path.write_text(text + "\n", encoding="utf-8")
    return out_path


def _infer_object_type(name: str, source_group: str) -> str:
    """Classify catalog object into station, debris, rocket_body, or payload."""
    upper_name = name.upper()
    upper_group = source_group.lower()

    if "debris" in upper_group or " DEB" in upper_name or upper_name.endswith("DEB"):
        return "debris"
    if " R/B" in upper_name or upper_name.endswith("R/B"):
        return "rocket_body"
    if "station" in upper_group or "ISS (ZARYA)" in upper_name:
        return "station"
    return "payload"


def _tle_epoch_to_datetime(epoch_year: int, epoch_days: float) -> datetime:
    """Convert SGP4 two-digit epoch year and day-of-year float to timezone-aware UTC datetime."""
    full_year = 2000 + epoch_year if epoch_year < 57 else 1900 + epoch_year
    base = datetime(full_year, 1, 1, tzinfo=timezone.utc)
    # Day 1.0 corresponds to Jan 1 00:00:00 UTC
    return base + pd.Timedelta(days=float(epoch_days) - 1.0)


def _mean_motion_to_altitude_km(mean_motion_rev_day: float) -> float:
    """Estimate mean circular orbital altitude (km) from mean motion (rev/day)."""
    if mean_motion_rev_day <= 0:
        return float("nan")
    n_rad_s = mean_motion_rev_day * 2.0 * math.pi / SECONDS_PER_DAY
    semi_major_axis_km = (MU_EARTH_KM3_S2 / (n_rad_s ** 2)) ** (1.0 / 3.0)
    return semi_major_axis_km - config.EARTH_RADIUS_KM


def parse_tle_text(text: str, source_group: str = "unknown") -> pd.DataFrame:
    """Parse 3-line (or 2-line) TLE text into a structured DataFrame."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    records: list[dict] = []

    i = 0
    while i < len(lines):
        if i + 2 < len(lines) and lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            name = lines[i]
            line1 = lines[i + 1]
            line2 = lines[i + 2]
            i += 3
        elif i + 1 < len(lines) and lines[i].startswith("1 ") and lines[i + 1].startswith("2 "):
            line1 = lines[i]
            line2 = lines[i + 1]
            name = f"NORAD {line1[2:7].strip()}"
            i += 2
        else:
            i += 1
            continue

        try:
            sat = Satrec.twoline2rv(line1, line2)
        except Exception:
            continue

        norad_id = int(sat.satnum)
        epoch_dt = _tle_epoch_to_datetime(int(sat.epochyr), float(sat.epochdays))
        inclination_deg = math.degrees(float(sat.inclo))
        eccentricity = float(sat.ecco)
        # sat.no_kozai is in radians/minute; convert to revolutions/day
        mean_motion_rev_day = float(sat.no_kozai) * 1440.0 / (2.0 * math.pi)
        altitude_km = _mean_motion_to_altitude_km(mean_motion_rev_day)
        obj_type = _infer_object_type(name, source_group)

        records.append(
            {
                "norad_id": norad_id,
                "name": name,
                "epoch": epoch_dt,
                "inclination_deg": round(inclination_deg, 4),
                "eccentricity": round(eccentricity, 7),
                "mean_motion_rev_day": round(mean_motion_rev_day, 6),
                "altitude_km": round(altitude_km, 2),
                "object_type": obj_type,
                "source_group": source_group,
                "line1": line1,
                "line2": line2,
            }
        )

    columns = [
        "norad_id",
        "name",
        "epoch",
        "inclination_deg",
        "eccentricity",
        "mean_motion_rev_day",
        "altitude_km",
        "object_type",
        "source_group",
        "line1",
        "line2",
    ]
    if not records:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame.from_records(records)
    df["epoch"] = pd.to_datetime(df["epoch"], utc=True)
    return df


def parse_tle_file(path: Path, source_group: str | None = None) -> pd.DataFrame:
    """Parse a local TLE file into a catalog DataFrame."""
    path = Path(path)
    group = source_group if source_group is not None else path.stem
    return parse_tle_text(path.read_text(encoding="utf-8"), source_group=group)


def load_catalog(
    groups: Sequence[str] = config.DEFAULT_TLE_GROUPS,
    cache_dir: Path = config.DATA_DIR,
    max_age_hours: float = config.CACHE_MAX_AGE_HOURS,
    force_download: bool = False,
) -> pd.DataFrame:
    """Download (with caching), parse, and deduplicate multiple CelesTrak TLE groups."""
    frames: list[pd.DataFrame] = []
    for group in groups:
        tle_path = download_tle_group(
            group,
            cache_dir=cache_dir,
            max_age_hours=max_age_hours,
            force=force_download,
        )
        frames.append(parse_tle_file(tle_path, source_group=group))

    if not frames:
        return parse_tle_text("")

    catalog = pd.concat(frames, ignore_index=True)
    # Keep most specific classification if an object appears in multiple groups (e.g., stations before active)
    catalog = catalog.drop_duplicates(subset=["norad_id"], keep="first").reset_index(drop=True)
    return catalog


def build_satrecs(catalog_df: pd.DataFrame) -> list[Satrec]:
    """Convert catalog DataFrame rows into SGP4 Satrec objects preserving row order."""
    return [Satrec.twoline2rv(row.line1, row.line2) for row in catalog_df.itertuples(index=False)]


def compute_tle_age_days(epoch_series: pd.Series, reference_time: datetime) -> pd.Series:
    """Compute signed age in days between reference_time and each TLE epoch."""
    ref = pd.Timestamp(reference_time)
    if ref.tzinfo is None:
        ref = ref.tz_localize("UTC")
    else:
        ref = ref.tz_convert("UTC")
    epochs = pd.to_datetime(epoch_series, utc=True)
    return (ref - epochs).dt.total_seconds() / SECONDS_PER_DAY


def datetime_to_jd_fr(dt_utc: datetime) -> tuple[float, float]:
    """Convert a UTC datetime into split Julian date (jd, fr) for SGP4."""
    ts = pd.Timestamp(dt_utc)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    sec = ts.second + ts.microsecond / 1_000_000.0
    return jday(ts.year, ts.month, ts.day, ts.hour, ts.minute, sec)


def save_catalog(catalog_df: pd.DataFrame, path: Path = config.CATALOG_PARQUET_PATH) -> Path:
    """Persist parsed catalog DataFrame to Parquet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    catalog_df.to_parquet(path, index=False)
    return path


def load_saved_catalog(path: Path = config.CATALOG_PARQUET_PATH) -> pd.DataFrame:
    """Load persisted catalog DataFrame from Parquet."""
    return pd.read_parquet(path)


def filter_valid_epochs(
    catalog_df: pd.DataFrame,
    reference_time: datetime,
    max_age_days: float = 30.0,
) -> pd.DataFrame:
    """Filter out severely stale TLEs whose age exceeds max_age_days."""
    ages = compute_tle_age_days(catalog_df["epoch"], reference_time).abs()
    return catalog_df.loc[ages <= max_age_days].reset_index(drop=True)
