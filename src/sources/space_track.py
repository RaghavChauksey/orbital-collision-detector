"""Official Space-Track GP connector (requires free SPACETRACK_USER & SPACETRACK_PASSWORD in .env)."""

from __future__ import annotations

import os
import pandas as pd
import requests

LOGIN_URL = "https://www.space-track.org/ajaxauth/login"
GP_QUERY_URL = (
    "https://www.space-track.org/basicspacedata/query/class/gp/"
    "EPOCH/>now-7/DECAY_DATE/null-val/orderby/NORAD_CAT_ID/format/json"
)


def fetch_spacetrack_gp() -> tuple[pd.DataFrame, dict]:
    """Fetch Space-Track GP catalog if credentials are configured in environment/.env.

    Never bypasses authentication; returns empty DataFrame + clear status when unset.
    """
    user = os.getenv("SPACETRACK_USER", "").strip()
    password = os.getenv("SPACETRACK_PASSWORD", "").strip()
    if not user or not password:
        return pd.DataFrame(), {
            "source": "Space-Track",
            "status": "needs_credentials",
            "rows_raw": 0,
            "rows_clean": 0,
            "how_to_enable": (
                "Register a free account at https://www.space-track.org and set "
                "SPACETRACK_USER and SPACETRACK_PASSWORD in .env."
            ),
        }

    try:
        with requests.Session() as sess:
            auth = sess.post(LOGIN_URL, data={"identity": user, "password": password}, timeout=30)
            auth.raise_for_status()
            resp = sess.get(GP_QUERY_URL, timeout=90)
            resp.raise_for_status()
            rows = resp.json()
    except Exception as exc:
        return pd.DataFrame(), {
            "source": "Space-Track",
            "status": "error",
            "rows_raw": 0,
            "rows_clean": 0,
            "error": str(exc),
        }

    df = pd.DataFrame.from_records(rows)
    raw_count = len(df)
    if not df.empty:
        df["norad_id"] = pd.to_numeric(df["NORAD_CAT_ID"], errors="coerce")
        df = df.dropna(subset=["norad_id"]).copy()
        df["norad_id"] = df["norad_id"].astype(int)
        df = df.drop_duplicates(subset=["norad_id"], keep="last").reset_index(drop=True)
    return df, {
        "source": "Space-Track",
        "status": "connected",
        "rows_raw": raw_count,
        "rows_clean": len(df),
        "duplicates_removed": raw_count - len(df),
    }
