"""Local export importer for ESA Space Debris Software Portal (SDUP: MASTER / DRAMA)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

import config

SDUP_DIR = config.DATA_DIR / "sdup"


def load_sdup_exports(sdup_dir: Path = SDUP_DIR) -> tuple[pd.DataFrame, dict]:
    """Import user-exported CSV/JSON files from ESA SDUP (sdup.esoc.esa.int) if present."""
    sdup_dir = Path(sdup_dir)
    if not sdup_dir.exists():
        return pd.DataFrame(), {
            "source": "ESA SDUP (MASTER/DRAMA)",
            "status": "awaiting_export",
            "rows_raw": 0,
            "rows_clean": 0,
            "how_to_enable": (
                "Download/export debris flux or catalog CSV/JSON files from "
                "https://sdup.esoc.esa.int into data/sdup/ and rerun merge_catalogs."
            ),
        }

    files = list(sdup_dir.glob("*.csv")) + list(sdup_dir.glob("*.json"))
    if not files:
        return pd.DataFrame(), {
            "source": "ESA SDUP (MASTER/DRAMA)",
            "status": "awaiting_export",
            "rows_raw": 0,
            "rows_clean": 0,
            "how_to_enable": "Place exported CSV/JSON files from https://sdup.esoc.esa.int inside data/sdup/.",
        }

    frames: list[pd.DataFrame] = []
    for path in files:
        try:
            frames.append(pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_json(path))
        except Exception:
            continue

    if not frames:
        return pd.DataFrame(), {
            "source": "ESA SDUP (MASTER/DRAMA)",
            "status": "error",
            "rows_raw": 0,
            "rows_clean": 0,
            "error": "No readable CSV/JSON exports found in data/sdup/.",
        }

    combined = pd.concat(frames, ignore_index=True)
    raw_count = len(combined)
    combined = combined.drop_duplicates().reset_index(drop=True)
    return combined, {
        "source": "ESA SDUP (MASTER/DRAMA)",
        "status": "connected",
        "files_loaded": [p.name for p in files],
        "rows_raw": raw_count,
        "rows_clean": len(combined),
        "duplicates_removed": raw_count - len(combined),
    }
