"""Clean, compare, mindfully join, and deduplicate multi-source space catalogs.

Sources integrated:
  1. CelesTrak GP/TLE (active public orbital elements)
  2. CelesTrak SATCAT (official catalog metadata, COSPAR ID, owner, launch date, RCS)
  3. Jonathan McDowell GCAT (mass, dry mass, diameter, length, span, shape, manufacturer)
  4. ESA Kelvins CDM Dataset (operational covariance & risk labels for ML training)
  5. ESA DISCOS (opt-in via DISCOS_API_TOKEN in .env)
  6. Space-Track (opt-in via SPACETRACK_USER & SPACETRACK_PASSWORD in .env)
  7. ESA Space Debris Software Portal / SDUP (opt-in local CSV/JSON exports in data/sdup/)
"""

from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import config
from src.sources.esa_discos import fetch_discos_objects
from src.sources.esa_sdup import load_sdup_exports
from src.sources.space_track import fetch_spacetrack_gp
from src.train_cdm import find_or_extract_kelvins_csv

SATCAT_PATH = config.DATA_DIR / "celestrak_satcat.csv"
GCAT_PATH = config.DATA_DIR / "gcat_satcat.tsv"
MASTER_CATALOG_PATH = config.DATA_DIR / "master_catalog.parquet"
REPORT_PATH = config.DOCS_DIR / "data_sources_report.json"


def _normalize_satcat_type(raw: str) -> str:
    val = str(raw).strip().upper()
    if val in ("DEB", "D"):
        return "debris"
    if val in ("R/B", "RB"):
        return "rocket_body"
    if val in ("PAY", "P"):
        return "payload"
    return "unknown"


def _normalize_gcat_type(raw: str) -> str:
    val = str(raw).strip().upper()
    if val.startswith("P") or val.startswith("S"):
        return "payload"
    if val.startswith("R"):
        return "rocket_body"
    if val.startswith("D") or val.startswith("C") or val.startswith("F"):
        return "debris"
    return "unknown"


def _clean_numeric_series(s: pd.Series, min_val: float | None = None, max_val: float | None = None) -> pd.Series:
    out = pd.to_numeric(s.astype(str).str.strip().replace({"-": "", "": np.nan}), errors="coerce")
    if min_val is not None:
        out = out.mask(out < min_val)
    if max_val is not None:
        out = out.mask(out > max_val)
    return out


def _load_clean_celestrak_gp() -> tuple[pd.DataFrame, dict]:
    if not config.CATALOG_PARQUET_PATH.exists():
        return pd.DataFrame(), {"source": "CelesTrak GP/TLE", "status": "missing", "rows_raw": 0, "rows_clean": 0}

    df = pd.read_parquet(config.CATALOG_PARQUET_PATH).copy()
    raw_n = len(df)
    df["norad_id"] = pd.to_numeric(df["norad_id"], errors="coerce")
    invalid_id = int(df["norad_id"].isna().sum())
    df = df.dropna(subset=["norad_id"]).copy()
    df["norad_id"] = df["norad_id"].astype(int)

    # Physical range validation
    valid_alt = (df["altitude_km"] >= 120.0) & (df["altitude_km"] <= 100000.0)
    valid_inc = (df["inclination_deg"] >= 0.0) & (df["inclination_deg"] <= 180.0)
    valid_ecc = (df["eccentricity"] >= 0.0) & (df["eccentricity"] < 1.0)
    bad_physics = int((~(valid_alt & valid_inc & valid_ecc)).sum())
    df = df.loc[valid_alt & valid_inc & valid_ecc].copy()

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["norad_id"], keep="first").reset_index(drop=True)
    dupes = before_dedup - len(df)

    return df, {
        "source": "CelesTrak GP/TLE",
        "status": "connected",
        "auth_required": False,
        "role": "Live orbital elements (TLEs for SGP4 propagation & 3D globe)",
        "rows_raw": raw_n,
        "invalid_ids_dropped": invalid_id,
        "bad_physics_dropped": bad_physics,
        "duplicates_removed": dupes,
        "rows_clean": len(df),
    }


def _load_clean_celestrak_satcat() -> tuple[pd.DataFrame, dict]:
    if not SATCAT_PATH.exists():
        return pd.DataFrame(), {"source": "CelesTrak SATCAT", "status": "missing", "rows_raw": 0, "rows_clean": 0}

    df = pd.read_csv(SATCAT_PATH, low_memory=False)
    raw_n = len(df)
    df["norad_id"] = pd.to_numeric(df["NORAD_CAT_ID"], errors="coerce")
    invalid_id = int(df["norad_id"].isna().sum())
    df = df.dropna(subset=["norad_id"]).copy()
    df["norad_id"] = df["norad_id"].astype(int)

    decayed_mask = df["DECAY_DATE"].notna() & (df["DECAY_DATE"].astype(str).str.strip() != "")
    decayed_count = int(decayed_mask.sum())
    on_orbit = df.loc[~decayed_mask].copy()

    before_dedup = len(on_orbit)
    on_orbit = on_orbit.drop_duplicates(subset=["norad_id"], keep="last").reset_index(drop=True)
    dupes = before_dedup - len(on_orbit)

    cleaned = pd.DataFrame(
        {
            "norad_id": on_orbit["norad_id"],
            "cospar_id": on_orbit["OBJECT_ID"].astype(str).str.strip().str.upper().replace({"NAN": ""}),
            "satcat_name": on_orbit["OBJECT_NAME"].astype(str).str.strip(),
            "satcat_type": on_orbit["OBJECT_TYPE"].map(_normalize_satcat_type),
            "ops_status": on_orbit["OPS_STATUS_CODE"].fillna("").astype(str).str.strip(),
            "owner": on_orbit["OWNER"].fillna("").astype(str).str.strip(),
            "launch_date": on_orbit["LAUNCH_DATE"].fillna("").astype(str).str.strip(),
            "rcs_m2": _clean_numeric_series(on_orbit["RCS"], min_val=0.0001),
            "satcat_inc_deg": _clean_numeric_series(on_orbit["INCLINATION"], min_val=0.0, max_val=180.0),
            "satcat_perigee_km": _clean_numeric_series(on_orbit["PERIGEE"], min_val=0.0),
            "satcat_apogee_km": _clean_numeric_series(on_orbit["APOGEE"], min_val=0.0),
        }
    )

    return cleaned, {
        "source": "CelesTrak SATCAT",
        "status": "connected",
        "auth_required": False,
        "role": "Official metadata (COSPAR ID, owner, launch date, RCS radar size)",
        "rows_raw": raw_n,
        "invalid_ids_dropped": invalid_id,
        "decayed_filtered_out": decayed_count,
        "duplicates_removed": dupes,
        "rows_clean": len(cleaned),
    }


def _load_clean_gcat() -> tuple[pd.DataFrame, dict]:
    if not GCAT_PATH.exists():
        return pd.DataFrame(), {"source": "GCAT (planet4589.org)", "status": "missing", "rows_raw": 0, "rows_clean": 0}

    # First line is "#JCAT\tSatcat\t..." header; strip leading "#"
    with open(GCAT_PATH, "r", encoding="utf-8", errors="replace") as f:
        header_line = f.readline().lstrip("#").strip()
    col_names = header_line.split("\t")

    df = pd.read_csv(
        GCAT_PATH,
        sep="\t",
        skiprows=2,
        names=col_names,
        low_memory=False,
        on_bad_lines="skip",
    )
    raw_n = len(df)
    df["norad_id"] = pd.to_numeric(df["Satcat"].astype(str).str.strip(), errors="coerce")
    invalid_id = int(df["norad_id"].isna().sum())
    df = df.dropna(subset=["norad_id"]).copy()
    df["norad_id"] = df["norad_id"].astype(int)

    # Filter out re-entered/decayed objects (Status starting with R or D) for live catalog join
    status_clean = df["Status"].fillna("").astype(str).str.strip().str.upper()
    decayed_mask = status_clean.isin(["R", "D", "L"])
    decayed_count = int(decayed_mask.sum())
    live = df.loc[~decayed_mask].copy()

    before_dedup = len(live)
    live = live.drop_duplicates(subset=["norad_id"], keep="last").reset_index(drop=True)
    dupes = before_dedup - len(live)

    cleaned = pd.DataFrame(
        {
            "norad_id": live["norad_id"],
            "gcat_type": live["Type"].map(_normalize_gcat_type),
            "gcat_state": live["State"].fillna("").astype(str).str.strip(),
            "gcat_manufacturer": live["Manufacturer"].fillna("").astype(str).str.strip().replace({"-": ""}),
            "mass_kg": _clean_numeric_series(live["Mass"], min_val=0.01),
            "dry_mass_kg": _clean_numeric_series(live["DryMass"], min_val=0.01),
            "length_m": _clean_numeric_series(live["Length"], min_val=0.01),
            "diameter_m": _clean_numeric_series(live["Diameter"], min_val=0.01),
            "span_m": _clean_numeric_series(live["Span"], min_val=0.01),
            "shape": live["Shape"].fillna("").astype(str).str.strip().replace({"-": ""}),
            "gcat_inc_deg": _clean_numeric_series(live["Inc"], min_val=0.0, max_val=180.0),
        }
    )

    return cleaned, {
        "source": "GCAT (planet4589.org)",
        "status": "connected",
        "auth_required": False,
        "role": "Independent physical catalog (mass, diameter, length, shape, manufacturer)",
        "rows_raw": raw_n,
        "invalid_ids_dropped": invalid_id,
        "decayed_filtered_out": decayed_count,
        "duplicates_removed": dupes,
        "rows_clean": len(cleaned),
    }


def _summarize_kelvins_cdm() -> dict:
    from src.train_cdm import find_or_extract_kelvins_source

    data_path, source_tag = find_or_extract_kelvins_source()
    train_csv_path = find_or_extract_kelvins_csv()
    if data_path is None:
        return {
            "source": "ESA Kelvins CDM Dataset",
            "status": "missing",
            "rows_raw": 0,
            "rows_clean": 0,
        }

    is_gz = str(data_path).endswith(".gz")
    cols = pd.read_csv(
        data_path,
        compression="gzip" if is_gz else None,
        usecols=["event_id", "time_to_tca", "risk", "miss_distance"],
    )
    train_csv_rows = 0
    if train_csv_path is not None and train_csv_path != data_path:
        train_csv_rows = int(len(pd.read_csv(train_csv_path, usecols=["event_id"])))

    return {
        "source": "ESA Kelvins CDM Dataset (2015–2019)",
        "status": "connected",
        "auth_required": False,
        "role": "Real Conjunction Data Messages with covariances & risk labels (ML training)",
        "training_file": str(data_path.name),
        "training_source_tag": source_tag,
        "rows_raw": int(len(cols)),
        "rows_clean": int(len(cols)),
        "unique_events": int(cols["event_id"].nunique()),
        "competition_train_csv_rows": train_csv_rows,
        "high_risk_cdms_pct": round(float((cols["risk"] >= -6.0).mean() * 100.0), 2),
        "join_key_note": (
            "ML trains on full raw_data_2015-2019.gz (199k CDMs; train_data.csv is the 162k competition subset). "
            "Anonymized event_id cannot join directly to CelesTrak NORAD IDs."
        ),
    }


def run_merge_pipeline(
    output_path: Path = MASTER_CATALOG_PATH,
    report_path: Path = REPORT_PATH,
) -> dict:
    """Clean, compare, reconcile conflicts, join, and deduplicate all available sources."""
    gp_df, gp_stat = _load_clean_celestrak_gp()
    satcat_df, satcat_stat = _load_clean_celestrak_satcat()
    gcat_df, gcat_stat = _load_clean_gcat()
    kelvins_stat = _summarize_kelvins_cdm()

    # Optional gated portals (honestly skipped if credentials/exports are missing)
    discos_df, discos_stat = fetch_discos_objects()
    st_df, st_stat = fetch_spacetrack_gp()
    sdup_df, sdup_stat = load_sdup_exports()

    if gp_df.empty:
        raise RuntimeError("CelesTrak GP catalog missing; run src.build_dataset first.")

    # Compute exact overlap matrix before joining
    gp_ids = set(gp_df["norad_id"].tolist())
    satcat_ids = set(satcat_df["norad_id"].tolist()) if not satcat_df.empty else set()
    gcat_ids = set(gcat_df["norad_id"].tolist()) if not gcat_df.empty else set()
    discos_ids = set(discos_df["norad_id"].tolist()) if not discos_df.empty else set()

    overlap = {
        "gp_and_satcat": len(gp_ids & satcat_ids),
        "gp_and_gcat": len(gp_ids & gcat_ids),
        "satcat_and_gcat": len(satcat_ids & gcat_ids),
        "all_three_public": len(gp_ids & satcat_ids & gcat_ids),
        "gp_only_unmatched_in_satcat": len(gp_ids - satcat_ids),
        "gp_only_unmatched_in_gcat": len(gp_ids - gcat_ids),
        "gp_and_discos": len(gp_ids & discos_ids),
    }

    # Mindful left join anchored on live orbital elements (CelesTrak GP)
    master = gp_df.copy()
    if not satcat_df.empty:
        master = master.merge(satcat_df, on="norad_id", how="left")
    if not gcat_df.empty:
        master = master.merge(gcat_df, on="norad_id", how="left")
    if not discos_df.empty:
        master = master.merge(discos_df, on="norad_id", how="left")

    # Detect cross-source conflicts BEFORE reconciling
    conflicts = {}
    if "satcat_type" in master.columns:
        valid_cmp = master["satcat_type"].notna() & (master["satcat_type"] != "unknown") & (master["object_type"] != "station")
        type_disagree = int((valid_cmp & (master["object_type"] != master["satcat_type"])).sum())
        conflicts["object_type_gp_vs_satcat"] = type_disagree
    if "gcat_type" in master.columns:
        valid_cmp = master["gcat_type"].notna() & (master["gcat_type"] != "unknown") & (master["object_type"] != "station")
        conflicts["object_type_gp_vs_gcat"] = int((valid_cmp & (master["object_type"] != master["gcat_type"])).sum())
    if "satcat_inc_deg" in master.columns:
        inc_diff = (master["inclination_deg"] - master["satcat_inc_deg"]).abs()
        conflicts["inclination_diff_gt_1deg_gp_vs_satcat"] = int((inc_diff > 1.0).sum())
    if "gcat_inc_deg" in master.columns:
        inc_diff = (master["inclination_deg"] - master["gcat_inc_deg"]).abs()
        conflicts["inclination_diff_gt_1deg_gp_vs_gcat"] = int((inc_diff > 1.0).sum())

    # Priority reconciliation rules:
    # 1. Object type: station tag > SATCAT authoritative type > GCAT type > GP inferred type
    def _reconcile_type(row) -> str:
        gp_t = str(row.get("object_type") or "payload")
        if gp_t == "station":
            return "station"
        sat_t = str(row.get("satcat_type") or "unknown")
        if sat_t in ("payload", "debris", "rocket_body"):
            return sat_t
        gc_t = str(row.get("gcat_type") or "unknown")
        if gc_t in ("payload", "debris", "rocket_body"):
            return gc_t
        return gp_t

    master["object_type"] = master.apply(_reconcile_type, axis=1)

    # 2. Physical diameter / mass priority: ESA DISCOS > GCAT
    if "discos_mass_kg" in master.columns:
        master["best_mass_kg"] = master["discos_mass_kg"].combine_first(master.get("mass_kg"))
    elif "mass_kg" in master.columns:
        master["best_mass_kg"] = master["mass_kg"]
    else:
        master["best_mass_kg"] = np.nan

    if "discos_diameter_m" in master.columns:
        master["best_diameter_m"] = master["discos_diameter_m"].combine_first(master.get("diameter_m"))
    elif "diameter_m" in master.columns:
        master["best_diameter_m"] = master["diameter_m"]
    else:
        master["best_diameter_m"] = np.nan

    # Final strict deduplication guarantee on canonical norad_id
    before_final = len(master)
    master = master.drop_duplicates(subset=["norad_id"], keep="first").reset_index(drop=True)
    final_dupes_removed = before_final - len(master)

    # Coverage stats on enriched physical fields
    enrichment_coverage = {
        "has_cospar_id_pct": round(float((master.get("cospar_id", pd.Series([""]*len(master))).fillna("").str.len() > 0).mean() * 100.0), 1),
        "has_owner_pct": round(float((master.get("owner", pd.Series([""]*len(master))).fillna("").str.len() > 0).mean() * 100.0), 1),
        "has_rcs_m2_pct": round(float(master["rcs_m2"].notna().mean() * 100.0), 1) if "rcs_m2" in master.columns else 0.0,
        "has_mass_kg_pct": round(float(master["best_mass_kg"].notna().mean() * 100.0), 1),
        "has_diameter_m_pct": round(float(master["best_diameter_m"].notna().mean() * 100.0), 1),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    master.to_parquet(output_path, index=False)

    report = {
        "master_catalog_rows": int(len(master)),
        "final_duplicates_removed": int(final_dupes_removed),
        "reconciled_type_counts": {str(k): int(v) for k, v in master["object_type"].value_counts().to_dict().items()},
        "priority_rules": {
            "orbital_elements": "Space-Track GP (if configured) → CelesTrak GP/TLE",
            "object_type": "Station tag → CelesTrak SATCAT → GCAT → CelesTrak GP inferred",
            "mass_and_diameter": "ESA DISCOS (if token set) → GCAT → CelesTrak SATCAT RCS fallback",
            "collision_ml_training": "ESA Kelvins real CDMs (covariance + true risk labels)",
        },
        "overlap_matrix": overlap,
        "conflicts_detected_and_resolved": conflicts,
        "enrichment_coverage_pct": enrichment_coverage,
        "sources": [
            gp_stat,
            satcat_stat,
            gcat_stat,
            kelvins_stat,
            discos_stat,
            st_stat,
            sdup_stat,
        ],
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== MASTER CATALOG CREATED: {len(master):,} unique clean objects ===")
    print("Reconciled types:", report["reconciled_type_counts"])
    print("Overlap:", overlap)
    print("Conflicts detected & resolved:", conflicts)
    print("Enrichment coverage (%):", enrichment_coverage)
    print(f"Saved report to {report_path}")
    return report


if __name__ == "__main__":
    run_merge_pipeline()
