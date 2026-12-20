"""Official ESA DISCOS API connector (requires free DISCOS_API_TOKEN in .env)."""

from __future__ import annotations

import os
import pandas as pd
import requests

DISCOS_API_URL = "https://discosweb.esoc.esa.int/api/objects"


def fetch_discos_objects(max_pages: int = 5, page_size: int = 100) -> tuple[pd.DataFrame, dict]:
    """Fetch object physical metadata (mass, diameter, shape) if DISCOS_API_TOKEN is set.

    Never bypasses authentication; returns empty DataFrame + clear status when token is absent.
    """
    token = os.getenv("DISCOS_API_TOKEN", "").strip()
    if not token:
        return pd.DataFrame(), {
            "source": "ESA DISCOS",
            "status": "needs_token",
            "rows_raw": 0,
            "rows_clean": 0,
            "how_to_enable": (
                "Register a free account at https://discosweb.esoc.esa.int, generate an API token, "
                "and add DISCOS_API_TOKEN=<your_token> to .env."
            ),
        }

    headers = {
        "Authorization": f"Bearer {token}",
        "DiscosWeb-Api-Version": "2",
    }
    records: list[dict] = []
    try:
        for page in range(1, max_pages + 1):
            resp = requests.get(
                DISCOS_API_URL,
                headers=headers,
                params={"page[number]": page, "page[size]": page_size},
                timeout=30,
            )
            resp.raise_for_status()
            payload = resp.json()
            for item in payload.get("data", []):
                attrs = item.get("attributes", {})
                satno = attrs.get("satno")
                if satno is None:
                    continue
                records.append(
                    {
                        "norad_id": int(satno),
                        "cospar_id": str(attrs.get("cosparId") or "").strip(),
                        "discos_name": str(attrs.get("name") or "").strip(),
                        "discos_object_class": str(attrs.get("objectClass") or "").strip().lower(),
                        "discos_mass_kg": attrs.get("mass"),
                        "discos_diameter_m": attrs.get("diameter"),
                        "discos_shape": str(attrs.get("shape") or "").strip(),
                    }
                )
            if not payload.get("links", {}).get("next"):
                break
    except Exception as exc:
        return pd.DataFrame(), {
            "source": "ESA DISCOS",
            "status": "error",
            "rows_raw": 0,
            "rows_clean": 0,
            "error": str(exc),
        }

    df = pd.DataFrame.from_records(records)
    raw_count = len(df)
    if not df.empty:
        df = df.drop_duplicates(subset=["norad_id"], keep="first").reset_index(drop=True)
    return df, {
        "source": "ESA DISCOS",
        "status": "connected",
        "rows_raw": raw_count,
        "rows_clean": len(df),
        "duplicates_removed": raw_count - len(df),
    }
