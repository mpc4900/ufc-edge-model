"""Formatting, stable links, and read-only loaders shared by the website pages."""

from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from ufc_research import runs, sources
from ufc_research.exports import csv_bytes

NAV = {"events": "Event Dashboard", "fight": "Fight Analysis", "results": "Historical Results",
       "run": "Run Analysis", "about": "How It Works", "data": "Data & Downloads"}
EASTERN = ZoneInfo("America/New_York")
MARKET = "Normalized paired indicative history"
SOURCE_URL = "https://github.com/mpc4900/ufc-edge-model"


def design():
    st.html("""
    <style>
    .block-container {max-width: 76rem; padding-top: 2.7rem;}
    [data-testid="stSidebar"] {border-right: 1px solid #e6e0dc;}
    [data-testid="stMetric"] {background: #f7f4f1; border-top: 2px solid #a62227;
         border-radius: 3px; padding: .85rem .9rem; min-height: 5.65rem;}
    [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; font-size: 1.5rem;}
    [data-testid="stMetricLabel"] p {font-size: .9rem;}
    [data-testid="stCaptionContainer"] p {font-size: .875rem; color: #5b5050;}
    a:focus-visible, button:focus-visible, input:focus-visible {outline: 2px solid #a62227 !important;
        outline-offset: 3px;}
    @media (max-width: 700px) {
        .block-container {padding-top: 3.6rem; padding-left: 1rem; padding-right: 1rem;}
        h1 {font-size: 2rem !important;}
        [data-testid="stMetric"] {padding: .65rem;}
    }
    </style>
    """)


def page_heading(title, detail):
    st.title(title)
    st.markdown(detail)


def pct(value, digits=1):
    return f"{value:.{digits}%}" if pd.notna(value) else "—"


def pp(value):
    return f"{value:+.1f} pp" if pd.notna(value) else "—"


def dollars(value):
    return f"${value:,.2f}" if pd.notna(value) else "—"


def eastern(value):
    if not value or pd.isna(value):
        return "—"
    return pd.Timestamp(value).tz_convert(EASTERN).strftime("%b %d, %Y %I:%M %p %Z")


def display_table(frame, **options):
    st.dataframe(frame, hide_index=True, width="stretch", **options)


def download_csv(label, frame, name, key=None):
    st.download_button(label, csv_bytes(frame), name, "text/csv", key=key, on_click="ignore")


@st.cache_data(show_spinner=False, max_entries=5)
def read_run(folder, manifest_hash):
    return runs.load_run(Path(folder), ["bouts", "data", "predictions", "ledger", "scores", "calibration",
                                         "robustness", "thresholds", "dictionary"])


@st.cache_resource(show_spinner=False, max_entries=5)
def read_models(folder, manifest_hash):
    path = Path(folder)
    manifest = runs.verify_artifacts(path)
    return runs.load_models(path, manifest)


@st.cache_data(show_spinner=False, max_entries=5)
def audit_table(folder, manifest_hash):
    return runs.read_table(Path(folder) / runs.TABLES["audit"])


def reference_manifest(folder):
    return sources.file_hash(folder / "manifest.json")


def source_link(run, path):
    commit = run["manifest"]["code_commit"]
    return f"{SOURCE_URL}/blob/{commit or 'codex/ufc-research-website'}/{path}"


def navigate(page, **query):
    st.session_state["_next_page"] = page
    for key, value in query.items():
        st.query_params[key] = str(value)
    st.rerun()


def persisted_choice(key, options, query, *, fallback=0):
    default = st.query_params.get(query, st.session_state.get(f"last_{key}", None))
    return options.index(default) if default in options else fallback


def persist_choice(key, query, value):
    st.session_state[f"last_{key}"] = value
    if st.query_params.get(query) != str(value):
        st.query_params[query] = str(value)
