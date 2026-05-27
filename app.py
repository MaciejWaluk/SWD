import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from copy import deepcopy

from views.page_load import render as render_load
from views.page_transforms import render as render_transforms
from views.page_charts import render as render_charts
from views.page_clf import render as render_clf
from views.page_axp import render as render_axp
from views.page_docs import render as render_docs

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataLab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

:root {
    --bg: #0f1117;
    --surface: #1a1d26;
    --border: #2d3147;
    --accent: #6c63ff;
    --accent2: #ff6584;
    --text: #e8eaf0;
    --muted: #8b90a7;
}

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    color: var(--text);
}

.main { background: var(--bg); }

h1, h2, h3 { font-family: 'Syne', sans-serif; font-weight: 800; letter-spacing: -0.5px; }

.stButton > button {
    background: var(--accent) !important;
    color: white !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.82rem !important;
    padding: 0.45rem 1.1rem !important;
    transition: opacity 0.15s;
}
.stButton > button:hover { opacity: 0.82; }

.stDataEditor, .stDataFrame { border: 1px solid var(--border) !important; border-radius: 8px !important; }

div[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}

.section-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 3px;
    color: var(--accent);
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}

.metric-pill {
    display: inline-block;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 4px 14px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--muted);
    margin: 2px;
}

.highlight-min { background: rgba(52, 152, 219, 0.25) !important; color: #74b9ff !important; font-weight: bold; }
.highlight-max { background: rgba(231, 76, 60, 0.25) !important; color: #ff7675 !important; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ─── SESSION STATE ────────────────────────────────────────────────────────────
if "df_original" not in st.session_state:
    st.session_state.df_original = None
if "df" not in st.session_state:
    st.session_state.df = None
if "df_display" not in st.session_state:
    st.session_state.df_display = None   # after transforms, for display
if "header" not in st.session_state:
    st.session_state.header = True
if "text_mappings" not in st.session_state:
    st.session_state.text_mappings = {}   # col -> {label: int}
if "clf_results" not in st.session_state:
    st.session_state.clf_results = {}        # {clf_name: predicted_class}
if "clf_loo_results" not in st.session_state:
    st.session_state.clf_loo_results = {}    # {clf_name: accuracy_float}
if "clf_ran" not in st.session_state:
    st.session_state.clf_ran = False
if "clf_mode_last" not in st.session_state:
    st.session_state.clf_mode_last = None
if "axp_ran" not in st.session_state:
    st.session_state.axp_ran = False
if "axp_hyperplanes" not in st.session_state:
    st.session_state.axp_hyperplanes = []
if "axp_codes" not in st.session_state:
    st.session_state.axp_codes = []
if "axp_X" not in st.session_state:
    st.session_state.axp_X = None
if "axp_y" not in st.session_state:
    st.session_state.axp_y = None

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔬 DataLab")
    st.markdown('<div class="section-title">Nawigacja</div>', unsafe_allow_html=True)
    page = st.radio(
        "",
        ["📂 Wczytaj dane", "🔢 Transformacje", "📊 Wykresy", "🤖 Klasyfikacja", "🔬 Klasyfikator własny", "📋 Dokumentacja"],
        label_visibility="collapsed",
    )

# ─── ROUTING ─────────────────────────────────────────────────────────────────
if page == "📂 Wczytaj dane":
    render_load()
elif page == "🔢 Transformacje":
    render_transforms()
elif page == "📊 Wykresy":
    render_charts()
elif page == "🤖 Klasyfikacja":
    render_clf()
elif page == "🔬 Klasyfikator własny":
    render_axp()
elif page == "📋 Dokumentacja":
    render_docs()
