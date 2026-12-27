"""Feature engineering, physics-based risk proxy labels, and time-based splitting."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

import config

OBJECT_TYPE_MAP = {
    "payload": 0,
    "station": 1,
    "rocket_body": 2,
    "debris": 3,
}

# Leak-free feature set: uses pre-refinement coarse screening & orbital geometry
# (excludes refined miss_distance_km and pc_proxy which directly determine the label).
FEATURE_COLUMNS = [
    "coarse_miss_km",
    "relative_velocity_km_s",
    "crossing_angle_deg",
    "alt_a_km",
    "alt_b_km",
    "alt_diff_km",
    "ecc_a",
    "ecc_b",
    "inc_a_deg",
    "inc_b_deg",
    "inc_diff_deg",
    "mean_motion_diff",
    "tle_age_a_days",
    "tle_age_b_days",
    "max_tle_age_days",
    "is_debris_pair",
    "type_a_enc",
    "type_b_enc",
]


def compute_pc_proxy(
    miss_distance_km: np.ndarray | pd.Series | float,
    tle_age_a_days: np.ndarray | pd.Series | float,
    tle_age_b_days: np.ndarray | pd.Series | float,
    hard_body_radius_km: float = 0.02,
) -> np.ndarray:
    """Physics-based isotropic Gaussian collision probability approximation (NOT operational Pc).

    Assumes 1-sigma spherical position uncertainty grows with TLE epoch age:
        sigma = min(1.0 + 0.5 * max_tle_age_days, 15.0)  [km]
    and evaluates the 2D cross-section integral proxy:
        Pc_proxy = (R_hb^2 / (2 * sigma^2)) * exp(-d^2 / (2 * sigma^2))
    """
    d = np.asarray(miss_distance_km, dtype=np.float64)
    age_a = np.asarray(tle_age_a_days, dtype=np.float64)
    age_b = np.asarray(tle_age_b_days, dtype=np.float64)
    max_age = np.maximum(np.abs(age_a), np.abs(age_b))
    sigma = np.clip(1.0 + 0.5 * max_age, 1.0, 15.0)
    var = sigma * sigma
    pc = (hard_body_radius_km ** 2 / (2.0 * var)) * np.exp(-(d * d) / (2.0 * var))
    return np.clip(pc, 0.0, 1.0)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach engineered orbital & screening features to an events DataFrame."""
    out = df.copy()
    out["alt_diff_km"] = (out["alt_a_km"] - out["alt_b_km"]).abs()
    out["inc_diff_deg"] = (out["inc_a_deg"] - out["inc_b_deg"]).abs()
    out["mean_motion_diff"] = (out["mean_motion_a"] - out["mean_motion_b"]).abs()
    out["max_tle_age_days"] = np.maximum(out["tle_age_a_days"].abs(), out["tle_age_b_days"].abs())

    type_a = out["type_a"].astype(str).str.lower()
    type_b = out["type_b"].astype(str).str.lower()
    out["type_a_enc"] = type_a.map(OBJECT_TYPE_MAP).fillna(0).astype(int)
    out["type_b_enc"] = type_b.map(OBJECT_TYPE_MAP).fillna(0).astype(int)
    out["is_debris_pair"] = (
        type_a.isin(["debris", "rocket_body"]) | type_b.isin(["debris", "rocket_body"])
    ).astype(int)

    if "miss_distance_km" in out.columns:
        out["pc_proxy"] = compute_pc_proxy(
            out["miss_distance_km"],
            out["tle_age_a_days"],
            out["tle_age_b_days"],
        )
    return out


def add_labels(
    df: pd.DataFrame,
    high_risk_threshold_km: float = config.HIGH_RISK_THRESHOLD_KM,
) -> pd.DataFrame:
    """Create binary high_risk label from refined miss distance threshold."""
    out = add_features(df)
    out["high_risk"] = (out["miss_distance_km"] <= high_risk_threshold_km).astype(int)
    return out


def time_based_split(
    df: pd.DataFrame,
    test_fraction: float = 0.25,
    time_col: str = "tca_utc",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/test split so the model is only evaluated on future windows."""
    if df.empty:
        return df.copy(), df.copy()

    ordered = df.copy()
    ordered["_sort_ts"] = pd.to_datetime(ordered[time_col], utc=True)
    ordered = ordered.sort_values("_sort_ts", ascending=True).reset_index(drop=True)

    split_idx = int(math.floor(len(ordered) * (1.0 - test_fraction)))
    split_idx = max(1, min(split_idx, len(ordered) - 1))

    train_df = ordered.iloc[:split_idx].drop(columns=["_sort_ts"]).reset_index(drop=True)
    test_df = ordered.iloc[split_idx:].drop(columns=["_sort_ts"]).reset_index(drop=True)
    return train_df, test_df


def pair_grouped_split(
    df: pd.DataFrame,
    test_fraction: float = 0.25,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group split by canonical object pair (norad_a, norad_b) so zero pairs leak across splits."""
    if df.empty or "norad_a" not in df.columns or "norad_b" not in df.columns:
        return time_based_split(df, test_fraction=test_fraction)

    from sklearn.model_selection import GroupShuffleSplit

    groups = df["norad_a"].astype(str) + "_" + df["norad_b"].astype(str)
    gss = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=random_state)
    train_idx, test_idx = next(gss.split(df, groups=groups))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
