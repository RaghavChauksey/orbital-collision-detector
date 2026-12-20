"""Clean multi-page Streamlit entry point for the Orbital Collision Risk Detector."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from dashboard.views.details_page import render_details_page
from dashboard.views.home import render_home_page
from dashboard.views.map_page import render_map_page
from dashboard.views.metrics_page import render_metrics_page

st.set_page_config(
    page_title="Orbital Collision Risk Detector",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page(render_home_page, title="Home: Material List", icon="🏠", default=True),
    st.Page(render_map_page, title="3D Orbit Map", icon="🌍"),
    st.Page(render_metrics_page, title="Model Metrics", icon="📊"),
    st.Page(render_details_page, title="Details & Benchmarks", icon="🔬"),
]

nav = st.navigation(pages)
nav.run()
