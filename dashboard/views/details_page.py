"""Page 4: Technical Details, Multi-Source Data Audit, Benchmarks & Limitations."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from dashboard.shared import API_BASE_URL, DOCS_DIR, fetch_health


def render_details_page() -> None:
    st.title("Technical Details & Data Sources")
    st.write(
        "Full transparency on every space database, how sources were cleaned, compared, "
        "deduplicated, and joined — plus speed benchmarks and honest limitations."
    )

    try:
        health = fetch_health()
        c1, c2, c3 = st.columns(3)
        c1.metric("Tracked Catalog Objects", f"{health['catalog_count']:,}")
        c2.metric("Detected Close Calls (12h)", f"{health['events_count']:,}")
        c3.metric("Active API Model", health["model_name"])
    except Exception:
        st.caption(f"Backend API at `{API_BASE_URL}` is currently unreachable.")

    # Multi-source comparison & cleaning audit
    report_path = DOCS_DIR / "data_sources_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        st.divider()
        st.subheader("Multi-Source Data Comparison & Cleaning Audit")

        status_badge = {
            "connected": "✅ Connected",
            "needs_token": "🔑 Needs API Token",
            "needs_credentials": "🔑 Needs Free Login",
            "awaiting_export": "📁 Ready for Export",
            "missing": "⚠️ Missing",
            "error": "❌ Error",
        }
        src_rows = []
        for s in report.get("sources", []):
            src_rows.append(
                {
                    "Source": s.get("source", ""),
                    "Status": status_badge.get(s.get("status", ""), s.get("status", "")),
                    "Raw Rows": s.get("rows_raw", 0),
                    "Clean Rows": s.get("rows_clean", 0),
                    "Dupes Removed": s.get("duplicates_removed", 0),
                    "Role": s.get("role", s.get("how_to_enable", "")),
                }
            )
        st.dataframe(pd.DataFrame(src_rows), use_container_width=True, hide_index=True)

        # Overlap & Enrichment & Conflicts
        ov = report.get("overlap_matrix", {})
        cf = report.get("conflicts_detected_and_resolved", {})
        ec = report.get("enrichment_coverage_pct", {})

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Master Unique Objects", f"{report.get('master_catalog_rows', 0):,}")
        k2.metric("In All 3 Public Catalogs", f"{ov.get('all_three_public', 0):,}")
        k3.metric("With Real Mass (kg)", f"{ec.get('has_mass_kg_pct', 0):.1f}%")
        k4.metric("With Real Diameter (m)", f"{ec.get('has_diameter_m_pct', 0):.1f}%")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Conflicts Detected & Resolved**")
            st.json(cf)
        with col_b:
            st.markdown("**Source Priority Rules (No Guessing)**")
            for field, rule in report.get("priority_rules", {}).items():
                st.markdown(f"- **{field.replace('_', ' ').title()}:** {rule}")

        with st.expander("How to connect optional login-gated portals (ESA DISCOS, Space-Track, SDUP)"):
            for s in report.get("sources", []):
                if s.get("how_to_enable"):
                    st.markdown(f"- **{s['source']}:** {s['how_to_enable']}")

    st.divider()
    st.subheader("Notable Real Historical Satellite Collisions & Breakups")
    st.write(
        "Real confirmed satellite-on-satellite collisions are **very rare** (no real dataset of 1M "
        "actual collisions exists — only ~30k–45k tracked objects exist in orbit). Here are major documented events:"
    )
    history_rows = [
        {"Year": 1996, "Event": "Cerise vs Ariane-1 Rocket Debris", "Type": "Accidental Collision", "Altitude": "~670 km", "Impact": "Stabilizer boom severed"},
        {"Year": 2007, "Event": "Fengyun-1C ASAT Test", "Type": "Fragmentation (ASAT)", "Altitude": "~865 km", "Impact": "3,000+ tracked fragments"},
        {"Year": 2009, "Event": "Iridium 33 vs Cosmos 2251", "Type": "Accidental Collision", "Altitude": "~789 km", "Impact": "2,000+ debris fragments; both destroyed"},
        {"Year": 2021, "Event": "Cosmos 1408 ASAT Test", "Type": "Fragmentation (ASAT)", "Altitude": "~480 km", "Impact": "1,500+ fragments; ISS crew sheltered"},
    ]
    st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Speed Benchmark: Smart Search (`cKDTree`) vs Brute Force")
    st.write(
        "Checking every pair of 10,000 satellites scales poorly (`O(n²)`). "
        "Using `cKDTree` spatial indexing finds the exact same pairs up to **243× faster**."
    )

    chart_path = DOCS_DIR / "benchmark.png"
    if chart_path.exists():
        st.image(str(chart_path), use_container_width=True)

    bench_json = DOCS_DIR / "benchmark_results.json"
    if bench_json.exists():
        bench = json.loads(bench_json.read_text(encoding="utf-8"))
        st.dataframe(bench.get("benchmarks", []), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Honest Limitations")
    st.markdown(
        "- **Educational screening only:** Public TLE accuracy is km-level, and custom material risk scores use an isotropic Gaussian approximation — never use this for real spacecraft maneuvers.\n"
        "- **ESA Kelvins CDMs are anonymized:** Real ESA `event_id`s carry true covariances & collision labels (used to train our ML lineup), so they cannot be directly joined by NORAD ID to CelesTrak's live 3D map.\n"
        "- **Discrete 60-second screening grid:** Very fast head-on crossings could fall between grid steps if the screening threshold is too narrow.\n"
        "- **Interactive API docs:** Open "
        f"[{API_BASE_URL}/docs]({API_BASE_URL}/docs) while the API is running."
    )
