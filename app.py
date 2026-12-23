"""Customer Grouping - Streamlit GUI.

Machine Learning course project (Helwan National University, Fall 2026/2027).

Loads the artifacts produced by the notebooks in this folder
(scaler.pkl, best_model.pkl, cluster_name_map.json) and assigns a new
customer to a segment from their RFM profile.

Run:  streamlit run app.py
Dependencies: streamlit, scikit-learn, numpy, pandas
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# Project facts (fallbacks used when the exported CSV / JSON files are absent)
# --------------------------------------------------------------------------

TOTAL_CUSTOMERS = 4338

PROFILES_FALLBACK = [
    {
        "Cluster": 0,
        "Customers": 4119,
        "Avg_Recency": 96.28,
        "Avg_Frequency": 3.26,
        "Avg_Monetary": 1067.69,
        "Avg_Order_Value": 342.14,
        "Segment_Name": "Low-Engagement / Occasional Buyers",
    },
    {
        "Cluster": 1,
        "Customers": 219,
        "Avg_Recency": 22.18,
        "Avg_Frequency": 23.37,
        "Avg_Monetary": 20499.59,
        "Avg_Order_Value": 1837.82,
        "Segment_Name": "VIP / High-Spend Regulars",
    },
]

MODELS_FALLBACK = [
    {
        "Model": "DBSCAN",
        "N_Clusters": 2,
        "Silhouette_Score": 0.8574,
        "Davies_Bouldin_Index": 0.1224,
        "Best_Params": "eps=0.8, min_samples=10",
        "Noise_Points": 191,
        "Note": "Score excludes 191 noise customers",
        "Selected": False,
    },
    {
        "Model": "Hierarchical (Agglomerative)",
        "N_Clusters": 2,
        "Silhouette_Score": 0.8194,
        "Davies_Bouldin_Index": 0.3501,
        "Best_Params": "linkage='average', n_clusters=2",
        "Noise_Points": 0,
        "Note": "No .predict() for new customers",
        "Selected": False,
    },
    {
        "Model": "Gaussian Mixture (GMM)",
        "N_Clusters": 2,
        "Silhouette_Score": 0.7942,
        "Davies_Bouldin_Index": 0.4961,
        "Best_Params": "covariance_type='tied', n_components=2",
        "Noise_Points": 0,
        "Note": "Probabilistic soft assignment",
        "Selected": False,
    },
    {
        "Model": "K-Means++",
        "N_Clusters": 2,
        "Silhouette_Score": 0.7438,
        "Davies_Bouldin_Index": 0.6933,
        "Best_Params": "init='k-means++', n_clusters=2, n_init=10",
        "Noise_Points": 0,
        "Note": "Final model: covers every customer",
        "Selected": True,
    },
    {
        "Model": "Bisecting K-Means",
        "N_Clusters": 2,
        "Silhouette_Score": 0.7438,
        "Davies_Bouldin_Index": 0.6933,
        "Best_Params": "bisecting_strategy='biggest_inertia', n_clusters=2, n_init=5",
        "Noise_Points": 0,
        "Note": "Bonus variant, same scores as K-Means++",
        "Selected": False,
    },
    {
        "Model": "HDBSCAN",
        "N_Clusters": 2,
        "Silhouette_Score": 0.8315,
        "Davies_Bouldin_Index": 0.1727,
        "Best_Params": "min_cluster_size=10, min_samples=15, cluster_selection_method='eom'",
        "Noise_Points": 70,
        "Note": "Bonus DBSCAN upgrade: 70 noise (0.7821 on all)",
        "Selected": False,
    },
]

# DBSCAN re-scored over all customers, noise included (notebook 06, section 2)
DBSCAN_FAIR = {"Silhouette_Score": 0.7234, "Davies_Bouldin_Index": 0.8119, "Noise_Points": 191}

SEGMENT_COLOR = {
    "VIP / High-Spend Regulars": "#1F5FA8",
    "Low-Engagement / Occasional Buyers": "#8FA3BC",
}

SEGMENT_BLURB = {
    "VIP / High-Spend Regulars": (
        "Buys recently, often, and spends heavily. Worth retention offers, early access "
        "and a named account manager rather than discounts."
    ),
    "Low-Engagement / Occasional Buyers": (
        "Buys rarely and spends little per order. The volume segment: reactivation "
        "campaigns and a first-repeat-purchase nudge move the numbers here."
    ),
}

FEATURES = ["Recency", "Frequency", "Monetary", "AvgOrderValue"]


# --------------------------------------------------------------------------
# Artifact loading
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load the pickles and the segment name map saved by the notebooks."""
    missing = []
    payload = {}
    for name in ("scaler.pkl", "best_model.pkl", "cluster_name_map.json"):
        if not (APP_DIR / name).exists():
            missing.append(name)
    if missing:
        return None, missing

    with open(APP_DIR / "scaler.pkl", "rb") as fh:
        payload["scaler"] = pickle.load(fh)
    with open(APP_DIR / "best_model.pkl", "rb") as fh:
        payload["model"] = pickle.load(fh)
    with open(APP_DIR / "cluster_name_map.json", "r", encoding="utf-8") as fh:
        payload["name_map"] = json.load(fh)
    return payload, []


@st.cache_data(show_spinner=False)
def load_profiles() -> pd.DataFrame:
    path = APP_DIR / "cluster_profiles.csv"
    if path.exists():
        df = pd.read_csv(path)
        if {"Cluster", "Customers", "Avg_Monetary"}.issubset(df.columns):
            return df
    return pd.DataFrame(PROFILES_FALLBACK)


@st.cache_data(show_spinner=False)
def load_models() -> pd.DataFrame:
    rows = {m["Model"]: dict(m) for m in MODELS_FALLBACK}
    for path in sorted(APP_DIR.glob("results_*.json")):
        try:
            for item in json.loads(path.read_text(encoding="utf-8")):
                name = item.get("Model")
                if name in rows:
                    rows[name]["Silhouette_Score"] = float(item.get("Silhouette_Score", rows[name]["Silhouette_Score"]))
                    rows[name]["Davies_Bouldin_Index"] = float(
                        item.get("Davies_Bouldin_Index", rows[name]["Davies_Bouldin_Index"])
                    )
                    rows[name]["N_Clusters"] = int(item.get("N_Clusters", rows[name]["N_Clusters"]))
                    params = str(item.get("Best_Params", "")).strip("{}")
                    if params:
                        rows[name]["Best_Params"] = params.replace("'", "")
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    df = pd.DataFrame(list(rows.values()))
    return df.sort_values("Silhouette_Score", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------

def stretch(fn, *args, **kwargs):
    """Call a Streamlit element with the current width API, else the older one.

    Keeps the app working on whatever Streamlit the presentation machine has.
    """
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


def money(value: float) -> str:
    return f"£{value:,.2f}"


def num(value: float) -> str:
    return f"{value:,.2f}"


def pct(value: float) -> str:
    return f"{value * 100:,.1f}%"


# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------

PALETTE = {
    "ink": "#101E33",
    "ink2": "#3B4C63",
    "muted": "#7A8798",
    "line": "#E2E7EE",
    "bg": "#F5F7FA",
    "surface": "#FFFFFF",
    "navy": "#0E1B2E",
    "accent": "#1F5FA8",
    "teal": "#0E8F7E",
}

CSS = """
<style>
:root {
  --ink: #101E33;
  --ink2: #3B4C63;
  --muted: #7A8798;
  --line: #E2E7EE;
  --bg: #F5F7FA;
  --surface: #FFFFFF;
  --navy: #0E1B2E;
  --accent: #1F5FA8;
  --teal: #0E8F7E;
}

html, body, [class*="css"] {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  color: var(--ink);
}

.stApp { background: var(--bg); }
[data-testid="stHeader"] { display: none; }
[data-testid="stToolbar"] { display: none; }
#MainMenu, footer { visibility: hidden; }

.block-container {
  max-width: 1180px;
  padding: 2.2rem 2.4rem 4rem 2.4rem;
}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
  background: var(--navy);
  border-right: none;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
[data-testid="stSidebar"] * { color: #C6D2E1; }
.side-brand {
  padding: 0.2rem 0.35rem 1.2rem 0.35rem;
  border-bottom: 1px solid rgba(255,255,255,0.10);
  margin-bottom: 1.1rem;
}
.side-mark {
  display: inline-flex; align-items: center; justify-content: center;
  width: 34px; height: 34px; border-radius: 9px;
  background: #1F5FA8; color: #FFFFFF;
  font: 600 15px/1 -apple-system, "Segoe UI", sans-serif;
  margin-bottom: 0.7rem;
}
.side-name {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.22rem; line-height: 1.25; color: #FFFFFF;
  letter-spacing: -0.01em;
}
.side-sub {
  font-size: 0.74rem; letter-spacing: 0.10em; text-transform: uppercase;
  color: #7F91A8; margin-top: 0.35rem;
}
[data-testid="stSidebar"] [role="radiogroup"] { gap: 0.12rem; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] {
  padding: 0.5rem 0.6rem; border-radius: 8px; width: 100%;
  transition: background 120ms ease, box-shadow 120ms ease;
  cursor: pointer;
}
/* hide the stock radio dot, the row itself shows selection */
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child { display: none; }
[data-testid="stSidebar"] label[data-baseweb="radio"] { padding: 0.5rem 0.6rem; border-radius: 8px; width: 100%; }
[data-testid="stSidebar"] label[data-baseweb="radio"] p { font-size: 0.9rem !important; color: #A9B8CB !important; }
[data-testid="stSidebar"] label[data-baseweb="radio"]:hover { background: rgba(255,255,255,0.055); }
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) { background: rgba(255,255,255,0.085); box-shadow: inset 2px 0 0 #5C9BE0; }
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p { color: #FFFFFF !important; font-weight: 600 !important; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {
  font-size: 0.9rem !important; color: #A9B8CB !important; letter-spacing: 0.01em;
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover { background: rgba(255,255,255,0.055); }
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover p { color: #DCE5F0 !important; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {
  background: rgba(255,255,255,0.085);
  box-shadow: inset 2px 0 0 #5C9BE0;
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p {
  color: #FFFFFF !important; font-weight: 600 !important;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-headerNoPadding"] {
  color: #93A6BC;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-headerNoPadding"]:hover {
  background: rgba(255,255,255,0.08); color: #FFFFFF;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-headerNoPadding"] svg { fill: currentColor; }
.side-foot {
  margin-top: 1.4rem; padding: 0.9rem 0.95rem;
  border: 1px solid rgba(255,255,255,0.10); border-radius: 10px;
  background: rgba(255,255,255,0.03);
  font-size: 0.76rem; line-height: 1.7; color: #8FA2B8;
}
.side-foot b { color: #DCE5F0; font-weight: 600; }
.dot { display:inline-block; width:6px; height:6px; border-radius:50%; background:#28B487; margin-right:6px; }

/* ---------- hero ---------- */
.kicker {
  font-size: 0.72rem; letter-spacing: 0.16em; text-transform: uppercase;
  color: var(--muted); margin-bottom: 0.65rem;
}
.hero-title {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 2.45rem; line-height: 1.1; font-weight: 400;
  color: var(--ink); letter-spacing: -0.02em; margin: 0 0 0.55rem 0;
}
.hero-sub {
  font-size: 1.0rem; line-height: 1.65; color: var(--ink2);
  max-width: 62ch; margin: 0;
}
.hero-rule { height: 3px; width: 46px; background: var(--accent); margin: 1.35rem 0 0 0; }

/* ---------- section headings ---------- */
.sec {
  font-size: 0.73rem; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--muted); font-weight: 600;
  margin: 2.1rem 0 0.75rem 0; padding-bottom: 0.5rem;
  border-bottom: 1px solid var(--line);
}
.sec-note { font-size: 0.85rem; color: var(--muted); margin: -0.35rem 0 0.9rem 0; line-height: 1.6; }

/* ---------- cards ---------- */
.card {
  background: var(--surface); border: 1px solid var(--line);
  border-radius: 12px; padding: 1.15rem 1.3rem;
}
.card-title {
  font-size: 0.95rem; font-weight: 650; color: var(--ink); margin: 0 0 0.15rem 0;
}
.card-sub { font-size: 0.82rem; color: var(--muted); line-height: 1.6; margin: 0; }

.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(168px, 1fr)); gap: 0.8rem; }
.kpi {
  background: var(--surface); border: 1px solid var(--line);
  border-radius: 12px; padding: 0.95rem 1.05rem;
}
.kpi-label {
  font-size: 0.68rem; letter-spacing: 0.11em; text-transform: uppercase;
  color: var(--muted); margin-bottom: 0.45rem;
}
.kpi-value {
  font-size: 1.5rem; font-weight: 600; color: var(--ink);
  font-variant-numeric: tabular-nums; letter-spacing: -0.01em;
}
.kpi-foot { font-size: 0.75rem; color: var(--muted); margin-top: 0.3rem; }

/* ---------- result ---------- */
.result {
  background: var(--surface); border: 1px solid var(--line);
  border-left: 5px solid var(--accent);
  border-radius: 12px; padding: 1.5rem 1.6rem;
}
.result-label {
  font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted);
}
.result-name {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.95rem; line-height: 1.15; color: var(--ink);
  margin: 0.5rem 0 0.55rem 0; letter-spacing: -0.015em;
}
.result-meta { font-size: 0.86rem; color: var(--ink2); line-height: 1.65; }
.chip {
  display: inline-block; padding: 0.16rem 0.55rem; border-radius: 999px;
  font-size: 0.73rem; font-weight: 600; letter-spacing: 0.02em;
  background: #EDF2F8; color: #2C4A70; margin-right: 0.35rem;
}
.chip-grey { background: #EFF2F5; color: #5A6B82; }

.empty {
  border: 1px dashed #CBD5E1; border-radius: 12px;
  padding: 2.6rem 1.6rem; text-align: center; background: rgba(255,255,255,0.6);
}
.empty-title { font-size: 1rem; font-weight: 600; color: var(--ink2); margin-bottom: 0.35rem; }
.empty-sub { font-size: 0.85rem; color: var(--muted); line-height: 1.6; }

/* ---------- tables ---------- */
table.tbl {
  width: 100%; border-collapse: collapse; table-layout: fixed;
  font-size: 0.87rem; background: var(--surface);
  border: 1px solid var(--line); border-radius: 12px; overflow: hidden;
}
table.tbl th {
  text-align: left; font-size: 0.68rem; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--muted); font-weight: 600; padding: 0.7rem 0.9rem;
  background: #FAFBFD; border-bottom: 1px solid var(--line); white-space: normal;
}
table.tbl td {
  padding: 0.72rem 0.9rem; border-bottom: 1px solid #EEF2F6;
  color: var(--ink2); vertical-align: middle; white-space: normal; word-break: break-word;
}
table.tbl tr:last-child td { border-bottom: none; }
table.tbl td.num, table.tbl th.num { text-align: right; font-variant-numeric: tabular-nums; }
table.tbl td.strong { color: var(--ink); font-weight: 600; }
table.tbl tr.win td { background: #F1F7F5; }
table.tbl tr.win td.strong { color: #0B6B5E; }
.mono { font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; font-size: 0.79rem; color: #46586F; }

/* ---------- stacked bar ---------- */
.stack {
  display: flex; height: 46px; border-radius: 9px; overflow: hidden;
  border: 1px solid var(--line); background: var(--surface);
}
.stack-seg {
  display: flex; align-items: center; justify-content: flex-start;
  padding: 0 0.7rem; color: #FFFFFF; font-size: 0.78rem; font-weight: 600;
  white-space: nowrap; overflow: hidden;
}

/* ---------- streamlit widget polish ---------- */
.stButton > button,
button[data-testid="stBaseButton-secondary"],
button[data-testid="stBaseButton-secondaryFormSubmit"] {
  border-radius: 8px; border: 1px solid #CBD5E1; background: var(--surface);
  color: var(--ink); font-weight: 600; font-size: 0.87rem; padding: 0.5rem 1rem;
  transition: all 120ms ease; box-shadow: none;
}
.stButton > button:hover,
button[data-testid="stBaseButton-secondary"]:hover {
  border-color: var(--accent); color: var(--accent); background: #F7FAFD;
}
button[kind="primary"], button[kind="primaryFormSubmit"],
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--accent) !important; border: 1px solid var(--accent) !important;
  color: #FFFFFF !important; border-radius: 8px; font-weight: 600; font-size: 0.88rem;
  box-shadow: none;
}
button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: #1A508F !important; border-color: #1A508F !important; color: #FFFFFF !important;
}
button[kind="primary"] p, button[kind="primaryFormSubmit"] p { color: #FFFFFF !important; }
[data-testid="stForm"] {
  background: var(--surface); border: 1px solid var(--line);
  border-radius: 12px; padding: 1.3rem 1.4rem 1.1rem 1.4rem;
}
[data-testid="stWidgetLabel"] p { font-size: 0.82rem !important; color: var(--ink2) !important; font-weight: 500; }
[data-testid="stNumberInput"] input {
  font-variant-numeric: tabular-nums; font-size: 0.92rem; color: var(--ink);
  background: transparent;
}
[data-testid="stNumberInputContainer"] {
  background: #FFFFFF; border: 1px solid #D8E0EA; border-radius: 8px;
  box-shadow: none; transition: border-color 120ms ease;
}
[data-testid="stNumberInputContainer"]:focus-within { border-color: var(--accent); }
[data-testid="stNumberInputContainer"] button {
  background: #F7F9FC; border-color: transparent; color: #5A6B82;
}
[data-testid="stNumberInputContainer"] button:hover { background: #EDF2F8; color: var(--accent); }
[data-testid="stExpander"] {
  border: 1px solid var(--line); border-radius: 10px; background: var(--surface);
}
[data-testid="stExpander"] summary p { font-size: 0.85rem; font-weight: 600; color: var(--ink2); }
[data-testid="stAlert"] { border-radius: 10px; font-size: 0.86rem; }
hr { border: none; border-top: 1px solid var(--line); margin: 1.6rem 0; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 12px; }

@media (max-width: 900px) {
  .kpis { grid-template-columns: repeat(2, 1fr); }
  .block-container { padding: 1.2rem 1rem 3rem 1rem; }
  .hero-title { font-size: 1.9rem; }
  .result-name { font-size: 1.5rem; }
}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Small HTML blocks
# --------------------------------------------------------------------------

def hero(kicker: str, title: str, sub: str) -> None:
    st.markdown(
        f"""
        <div class="kicker">{kicker}</div>
        <div class="hero-title">{title}</div>
        <p class="hero-sub">{sub}</p>
        <div class="hero-rule"></div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, note: str = "") -> None:
    html = f'<div class="sec">{title}</div>'
    if note:
        html += f'<p class="sec-note">{note}</p>'
    st.markdown(html, unsafe_allow_html=True)


def kpi_strip(items: list[tuple[str, str, str]], cols: int | None = None) -> None:
    cells = "".join(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-foot">{foot}</div></div>'
        for label, value, foot in items
    )
    style = f' style="grid-template-columns:repeat({cols},1fr);"' if cols else ""
    st.markdown(f'<div class="kpis"{style}>{cells}</div>', unsafe_allow_html=True)


def table(
    headers: list[tuple[str, str]],
    rows: list[str],
    win_rows: set[int] | None = None,
    widths: list[int] | None = None,
) -> None:
    """Render a fixed-layout HTML table so it never scrolls sideways.

    headers: (label, css class) pairs; rows: pre-built <td> strings;
    widths: column widths in percent, summing to 100.
    """
    win_rows = win_rows or set()
    head = "".join(f'<th class="{cls}">{label}</th>' for label, cls in headers)
    body = "".join(
        f'<tr class="{"win" if i in win_rows else ""}">{cells}</tr>' for i, cells in enumerate(rows)
    )
    cols = ""
    if widths:
        cols = "<colgroup>" + "".join(f'<col style="width:{w}%">' for w in widths) + "</colgroup>"
    st.markdown(
        f'<table class="tbl">{cols}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>',
        unsafe_allow_html=True,
    )


def chart_style(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(
            grid=False,
            domainColor="#D8DFE8",
            tickColor="#D8DFE8",
            labelColor="#5A6B82",
            labelFontSize=11,
            titleColor="#7A8798",
            titleFontSize=11,
            titleFontWeight="normal",
            labelFont="-apple-system, Segoe UI, sans-serif",
        )
        .configure_axis(labelLimit=240)
        .configure_legend(disable=True)
    )


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

PAGES = ["Assign a customer", "Segment profiles", "Model comparison", "How it works"]


def sidebar(artifacts: dict | None) -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="side-brand">
              <div class="side-mark">ML</div>
              <div class="side-name">Customer Grouping</div>
              <div class="side-sub">Machine Learning · Fall 2026</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio("Navigation", PAGES, label_visibility="collapsed", key="nav")

        model_line = "K-Means++ · k = 2"
        st.markdown(
            f"""
            <div class="side-foot">
              <b>Model</b><br>{model_line}<br>
              Silhouette 0.7438<br>
              <b>Training set</b><br>{TOTAL_CUSTOMERS:,} customers<br>
              <span style="display:block;margin-top:0.7rem;">
                <span class="dot"></span>{'Artifacts loaded' if artifacts else 'Artifacts missing'}
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return page


# --------------------------------------------------------------------------
# Page 1 - assign a customer
# --------------------------------------------------------------------------

PRESETS = {
    "High-spend regular": (18, 26, 21000.0),
    "Occasional buyer": (135, 2, 540.0),
    "Borderline case": (55, 9, 4200.0),
}


def _init_inputs() -> None:
    st.session_state.setdefault("in_recency", 30)
    st.session_state.setdefault("in_frequency", 5)
    st.session_state.setdefault("in_monetary", 1200.0)


def assign_page(artifacts: dict, profiles: pd.DataFrame, models: pd.DataFrame) -> None:
    hero(
        "Customer grouping · K-Means++ segmenter",
        "Assign a customer to a segment",
        "Enter four RFM numbers for one customer. The saved scaler and the tuned "
        "K-Means++ model from the project notebooks return the segment that customer "
        "belongs to, next to that segment's profile.",
    )

    scaler = artifacts["scaler"]
    model = artifacts["model"]
    name_map = {str(k): v for k, v in artifacts["name_map"].items()}

    profile_by_name = {row["Segment_Name"]: row for _, row in profiles.iterrows()}
    counts = {row["Segment_Name"]: int(row["Customers"]) for _, row in profiles.iterrows()}
    total = sum(counts.values()) or TOTAL_CUSTOMERS

    _init_inputs()

    section(
        "Customer input",
        "Pick a starting point or type your own numbers. Average order value is derived, "
        "not entered: Monetary ÷ Frequency.",
    )

    preset_cols = st.columns([1, 1, 1, 2.2], gap="small")
    for col, (label, values) in zip(preset_cols, PRESETS.items()):
        with col:
            if stretch(st.button, label, key=f"preset_{label}"):
                r, f, m = values
                st.session_state["in_recency"] = r
                st.session_state["in_frequency"] = f
                st.session_state["in_monetary"] = m
                st.session_state["result"] = None

    left, right = st.columns([0.92, 1.08], gap="large")

    with left:
        with st.form("customer_form"):
            recency = st.number_input(
                "Recency — days since the last purchase",
                min_value=0, max_value=2000, step=1, key="in_recency",
            )
            frequency = st.number_input(
                "Frequency — number of invoices",
                min_value=1, max_value=2000, step=1, key="in_frequency",
            )
            monetary = st.number_input(
                "Monetary — total spend (£)",
                min_value=1.0, max_value=1_000_000.0, step=50.0, format="%.2f",
                key="in_monetary",
            )
            avg_order = monetary / frequency
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:baseline;'
                f'border-top:1px solid #E2E7EE;padding-top:0.75rem;margin-top:0.35rem;">'
                f'<span style="font-size:0.82rem;color:#7A8798;">Average order value (derived)</span>'
                f'<span style="font-size:1.05rem;font-weight:600;color:#101E33;'
                f'font-variant-numeric:tabular-nums;">{money(avg_order)}</span></div>',
                unsafe_allow_html=True,
            )
            submitted = stretch(st.form_submit_button, "Assign segment", type="primary")

    if submitted:
        features = pd.DataFrame(
            [[float(recency), float(frequency), float(monetary), float(avg_order)]],
            columns=FEATURES,
        )
        scaled = scaler.transform(features)
        # pass a DataFrame so scikit-learn keeps the feature names it was fitted with
        cluster = int(model.predict(pd.DataFrame(scaled, columns=FEATURES))[0])
        segment = name_map.get(str(cluster), f"Cluster {cluster}")
        distance = float(np.linalg.norm(scaled[0] - model.cluster_centers_[cluster]))
        st.session_state["result"] = {
            "segment": segment,
            "cluster": cluster,
            "scaled": scaled[0].tolist(),
            "distance": distance,
            "inputs": {"recency": recency, "frequency": frequency, "monetary": monetary, "aov": avg_order},
        }

    result = st.session_state.get("result")
    segment = result["segment"] if result else None
    color = SEGMENT_COLOR.get(segment, PALETTE["accent"]) if segment else PALETTE["accent"]
    prof = profile_by_name.get(segment) if segment else None

    with right:
        if not result:
            st.markdown(
                """
                <div class="empty" style="margin-top:0.1rem;min-height:372px;display:flex;flex-direction:column;justify-content:center;">
                  <div class="empty-title">No customer scored yet</div>
                  <div class="empty-sub">Fill in the three numbers on the left and press
                  <b>Assign segment</b>. The result appears here, with the segment profile
                  it was matched against underneath.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result" style="border-left-color:{color};">
                  <div class="result-label">Assigned segment</div>
                  <div class="result-name">{segment}</div>
                  <div style="margin-bottom:0.7rem;">
                    <span class="chip">Cluster {result['cluster']}</span>
                    <span class="chip chip-grey">{pct(counts.get(segment, 0) / total)} of the customer base</span>
                  </div>
                  <div class="result-meta">{SEGMENT_BLURB.get(segment, "")}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if prof is not None:
                st.markdown('<div style="height:0.8rem;"></div>', unsafe_allow_html=True)
                kpi_strip([
                    ("Segment size", f"{int(prof['Customers']):,}", f"of {total:,} customers"),
                    ("Segment avg spend", money(prof["Avg_Monetary"]), "total, per customer"),
                    ("Segment avg orders", f"{prof['Avg_Frequency']:.1f}", "invoices per customer"),
                    ("This customer's AOV", money(result["inputs"]["aov"]), "Monetary \u00f7 Frequency"),
                ], cols=2)

    if not result:
        return

    section(
        "This customer against the segment",
        "The segment averages are the unclipped ones from the profile table, so the "
        "comparison uses the real spending figures rather than the capped values the "
        "model was trained on.",
    )

    if prof is not None:
        table_col, chart_col = st.columns([1.18, 1], gap="large")
        with table_col:
            rows = []
            pairs = [
                ("Recency (days)", result["inputs"]["recency"], float(prof["Avg_Recency"]), False),
                ("Frequency (invoices)", result["inputs"]["frequency"], float(prof["Avg_Frequency"]), False),
                ("Monetary (\u00a3)", result["inputs"]["monetary"], float(prof["Avg_Monetary"]), True),
                ("Avg order value (\u00a3)", result["inputs"]["aov"], float(prof["Avg_Order_Value"]), True),
            ]
            for label, mine, avg, is_money in pairs:
                diff = (mine - avg) / avg * 100 if avg else 0.0
                mine_s = money(mine) if is_money else f"{mine:,.0f}"
                avg_s = money(avg) if is_money else f"{avg:,.1f}"
                sign = "+" if diff >= 0 else ""
                rows.append(
                    f'<td class="strong">{label}</td>'
                    f'<td class="num">{mine_s}</td>'
                    f'<td class="num">{avg_s}</td>'
                    f'<td class="num">{sign}{diff:,.0f}%</td>'
                )
            table(
                [("Metric", ""), ("This customer", "num"), ("Segment average", "num"), ("Difference", "num")],
                rows,
                widths=[34, 22, 24, 20],
            )

        with chart_col:
            ratio_rows = [
                ("Recency", result["inputs"]["recency"] / float(prof["Avg_Recency"])),
                ("Frequency", result["inputs"]["frequency"] / float(prof["Avg_Frequency"])),
                ("Monetary", result["inputs"]["monetary"] / float(prof["Avg_Monetary"])),
                ("Order value", result["inputs"]["aov"] / float(prof["Avg_Order_Value"])),
            ]
            ratio_df = pd.DataFrame(ratio_rows, columns=["Metric", "Ratio"])
            bars = (
                alt.Chart(ratio_df)
                .mark_bar(size=20, cornerRadiusEnd=3)
                .encode(
                    y=alt.Y("Metric:N", sort=list(ratio_df["Metric"]), title=None,
                            axis=alt.Axis(labelFontSize=12)),
                    x=alt.X("Ratio:Q", title="times the segment average (1.0 = average)",
                            axis=alt.Axis(tickCount=6, format=".1f"),
                            scale=alt.Scale(domainMax=max(1.35, float(ratio_df["Ratio"].max()) * 1.12))),
                    color=alt.condition(
                        alt.datum.Ratio >= 1, alt.value(color), alt.value("#C3CFDD")
                    ),
                    tooltip=[alt.Tooltip("Metric:N"), alt.Tooltip("Ratio:Q", format=".2f")],
                )
                .properties(height=180)
            )
            rule = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(
                color="#7A8798", strokeDash=[4, 3]
            ).encode(x="x:Q")
            stretch(st.altair_chart, chart_style(bars + rule))

    with st.expander("Technical detail (for the discussion)"):
        scaled = result["scaled"]
        st.markdown(
            f"""
            <div class="mono">
            raw input&nbsp;&nbsp;&nbsp; Recency {result['inputs']['recency']:,.0f} \u00b7
            Frequency {result['inputs']['frequency']:,.0f} \u00b7
            Monetary \u00a3{result['inputs']['monetary']:,.2f} \u00b7
            AvgOrderValue \u00a3{result['inputs']['aov']:,.2f}<br>
            scaled input&nbsp; {scaled[0]:+.2f} \u00b7 {scaled[1]:+.2f} \u00b7 {scaled[2]:+.2f} \u00b7 {scaled[3]:+.2f}<br>
            centroid&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; cluster {result['cluster']} \u00b7
            Euclidean distance {result['distance']:.2f} (scaled units)
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "The scaler is the RobustScaler saved by notebook 01: it centres each feature on "
            "its median and divides by the interquartile range, so a scaled value of 0 means "
            "the median customer. K-Means++ assigns the nearest centroid, which is why that "
            "distance is the model's whole decision rule."
        )
        if max(abs(v) for v in scaled) > 6:
            st.caption(
                "Heads-up: at least one input sits far beyond the range the model was trained on "
                "(Frequency, Monetary and AvgOrderValue were capped at the 99th percentile before "
                "scaling), so this assignment extrapolates rather than interpolates."
            )


# --------------------------------------------------------------------------
# Page 2 - segment profiles
# --------------------------------------------------------------------------

def segments_page(profiles: pd.DataFrame) -> None:
    hero(
        "Segment profiles",
        "The two customer segments",
        "K-Means++ with k = 2 splits the 4,338 customers of the cleaned 2010–2011 "
        "dataset into one large low-value segment and one small high-value segment. "
        "Averages below are computed on unclipped RFM values, so the spending figures "
        "are the real ones rather than the capped values used for clustering.",
    )

    total = int(profiles["Customers"].sum())
    ordered = profiles.sort_values("Avg_Monetary", ascending=False)

    segs = "".join(
        f'<div class="stack-seg" style="width:{row["Customers"] / total * 100:.4f}%;'
        f'background:{SEGMENT_COLOR.get(row["Segment_Name"], PALETTE["accent"])};"></div>'
        for _, row in ordered.iterrows()
    )
    legend = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:0.45rem;margin-right:1.6rem;'
        f'font-size:0.84rem;color:#3B4C63;">'
        f'<span style="width:10px;height:10px;border-radius:3px;'
        f'background:{SEGMENT_COLOR.get(row["Segment_Name"], PALETTE["accent"])};display:inline-block;"></span>'
        f'{row["Segment_Name"]} · {row["Customers"] / total * 100:.1f}% '
        f'({int(row["Customers"]):,})</span>'
        for _, row in ordered.iterrows()
    )
    section("Share of the customer base")
    st.markdown(f'<div class="stack">{segs}</div><div style="margin-top:0.8rem;">{legend}</div>',
                unsafe_allow_html=True)

    section("Segment cards")
    cols = st.columns(len(ordered), gap="medium")
    for col, (_, row) in zip(cols, ordered.iterrows()):
        color = SEGMENT_COLOR.get(row["Segment_Name"], PALETTE["accent"])
        with col:
            st.markdown(
                f"""
                <div class="card" style="border-top:4px solid {color};height:100%;min-height:320px;">
                  <div class="card-title">{row["Segment_Name"]}</div>
                  <div style="font-size:0.76rem;color:#7A8798;margin-bottom:0.9rem;">
                    Cluster {int(row["Cluster"])} · {int(row["Customers"]):,} customers ·
                    {row["Customers"] / total * 100:.1f}% of base
                  </div>
                  <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.7rem 0.9rem;
                              border-top:1px solid #EEF2F6;padding-top:0.9rem;">
                    <div><div class="kpi-label">Avg recency</div>
                      <div style="font-size:1.15rem;font-weight:600;color:#101E33;
                        font-variant-numeric:tabular-nums;">{row["Avg_Recency"]:.1f} d</div></div>
                    <div><div class="kpi-label">Avg orders</div>
                      <div style="font-size:1.15rem;font-weight:600;color:#101E33;
                        font-variant-numeric:tabular-nums;">{row["Avg_Frequency"]:.2f}</div></div>
                    <div><div class="kpi-label">Avg spend</div>
                      <div style="font-size:1.15rem;font-weight:600;color:#101E33;
                        font-variant-numeric:tabular-nums;">{money(row["Avg_Monetary"])}</div></div>
                    <div><div class="kpi-label">Avg order value</div>
                      <div style="font-size:1.15rem;font-weight:600;color:#101E33;
                        font-variant-numeric:tabular-nums;">{money(row["Avg_Order_Value"])}</div></div>
                  </div>
                  <p class="card-sub" style="margin-top:1rem;">
                    {SEGMENT_BLURB.get(row["Segment_Name"], "")}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    section(
        "Profile table",
        "Notebook 06, section 5: unclipped RFM values grouped by the K-Means++ label.",
    )
    rows = []
    for _, row in ordered.iterrows():
        color = SEGMENT_COLOR.get(row["Segment_Name"], PALETTE["accent"])
        rows.append(
            f'<td class="strong"><span style="display:inline-block;width:8px;height:8px;border-radius:2px;'
            f'background:{color};margin-right:0.5rem;"></span>{row["Segment_Name"]}</td>'
            f'<td class="num">{int(row["Cluster"])}</td>'
            f'<td class="num">{int(row["Customers"]):,}</td>'
            f'<td class="num">{row["Customers"] / total * 100:.1f}%</td>'
            f'<td class="num">{row["Avg_Recency"]:.2f}</td>'
            f'<td class="num">{row["Avg_Frequency"]:.2f}</td>'
            f'<td class="num">{money(row["Avg_Monetary"])}</td>'
            f'<td class="num">{money(row["Avg_Order_Value"])}</td>'
        )
    table(
        [
            ("Segment", ""),
            ("Cluster", "num"),
            ("Customers", "num"),
            ("Share", "num"),
            ("Avg recency (d)", "num"),
            ("Avg frequency", "num"),
            ("Avg monetary", "num"),
            ("Avg order value", "num"),
        ],
        rows,
        widths=[27, 8, 11, 9, 13, 12, 10, 10],
    )

    st.markdown(
        '<p class="sec-note" style="margin-top:0.9rem;">'
        'The gap between the two segments is roughly 19× in spend and 7× in order '
        'frequency, while recency differs by about 74 days. That separation is what the '
        '0.7438 silhouette score is measuring.</p>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Page 3 - model comparison
# --------------------------------------------------------------------------

def models_page(models: pd.DataFrame) -> None:
    hero(
        "Model comparison",
        "Four clustering families, one winner",
        "Every family taught in Lecture 8 was trained on the same scaled features and "
        "tuned with GridSearchCV. Silhouette score rewards tight, well-separated clusters; "
        "Davies-Bouldin index rewards the same thing from the opposite direction, so lower "
        "is better there.",
    )

    section(
        "Scores",
        "Ranked by silhouette score, the metric the tuning optimised.",
    )
    rows, wins = [], set()
    for i, row in models.iterrows():
        if row["Selected"]:
            wins.add(i)
        rows.append(
            f'<td class="strong">{row["Model"]}{" · selected" if row["Selected"] else ""}</td>'
            f'<td class="num">{int(row["N_Clusters"])}</td>'
            f'<td class="num">{row["Silhouette_Score"]:.4f}</td>'
            f'<td class="num">{row["Davies_Bouldin_Index"]:.4f}</td>'
            f'<td>{row["Note"]}</td>'
        )
    table(
        [("Model", ""), ("Clusters", "num"), ("Silhouette", "num"), ("Davies-Bouldin", "num"), ("Note", "")],
        rows,
        wins,
        widths=[27, 11, 13, 16, 33],
    )

    section("Silhouette score by model", "Higher is better. DBSCAN's bar excludes its 191 noise customers.")
    chart_df = models[["Model", "Silhouette_Score", "Selected"]].copy()
    bars = (
        alt.Chart(chart_df)
        .mark_bar(size=22, cornerRadiusEnd=3)
        .encode(
            y=alt.Y("Model:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=12)),
            x=alt.X("Silhouette_Score:Q", title="silhouette score",
                    axis=alt.Axis(tickCount=6, format=".1f"),
                    scale=alt.Scale(domain=[0, 1.06])),
            color=alt.condition(alt.datum.Selected, alt.value(PALETTE["teal"]), alt.value("#9DB0C6")),
            tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("Silhouette_Score:Q", format=".4f")],
        )
        .properties(height=200)
    )
    labels = bars.mark_text(align="left", dx=6, fontSize=11, color="#3B4C63").encode(
        text=alt.Text("Silhouette_Score:Q", format=".4f")
    )
    stretch(st.altair_chart, chart_style(bars + labels))

    section("Why K-Means++ wins")
    c1, c2 = st.columns([1.15, 0.85], gap="large")
    with c1:
        st.markdown(
            f"""
            <div class="card">
              <div class="card-title">The DBSCAN score is not a fair comparison</div>
              <p class="card-sub" style="margin-top:0.5rem;">
                DBSCAN reports 0.8574 silhouette, but that is computed after dropping
                191 customers as noise. Re-scored over all 4,338 customers, noise included,
                it falls to <b>{DBSCAN_FAIR['Silhouette_Score']:.4f}</b> silhouette and
                <b>{DBSCAN_FAIR['Davies_Bouldin_Index']:.4f}</b> Davies-Bouldin — below
                K-Means++ on both metrics.
              </p>
              <p class="card-sub" style="margin-top:0.8rem;">
                Hierarchical and GMM score higher on the two metrics, but neither gives a
                clean assignment for a customer the model has never seen: agglomerative
                clustering has no <span class="mono">.predict()</span>, and the GMM label
                ordering is not stable across refits. A GUI that scores new customers needs
                that one property, which is what K-Means++ provides natively.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="card">
              <div class="card-title">Decision in one line</div>
              <p class="card-sub" style="margin-top:0.5rem;">
                K-Means++ covers <b>100%</b> of customers, drops nobody as noise, and can
                label a new customer on demand. Its honest full-dataset silhouette of
                <b>0.7438</b> beats the only model that would otherwise claim the top spot.
              </p>
              <div style="border-top:1px solid #EEF2F6;margin-top:1rem;padding-top:0.9rem;">
                <div class="kpi-label">Selected model</div>
                <div style="font-size:1.25rem;font-weight:600;color:#0B6B5E;">K-Means++ · k = 2</div>
                <div class="kpi-foot">init='k-means++', n_init=10</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    section("Best parameters found by GridSearchCV")
    rows = [
        f'<td class="strong">{row["Model"]}</td>'
        f'<td class="mono">{row["Best_Params"]}</td>'
        f'<td class="num">{int(row["N_Clusters"])}</td>'
        for _, row in models.iterrows()
    ]
    table([("Model", ""), ("Best parameters", ""), ("Clusters", "num")], rows, widths=[30, 54, 16])


# --------------------------------------------------------------------------
# Page 4 - how it works
# --------------------------------------------------------------------------

PIPELINE = [
    ("01 · Preprocessing", "Clean 541,910 transactions, build RFM + AvgOrderValue per customer, cap outliers, scale with RobustScaler."),
    ("02 · K-Means family", "K-Means with random and k-means++ initialisation, plus Bisecting K-Means; elbow method and GridSearchCV."),
    ("03 · DBSCAN", "k-distance plot to pick eps, GridSearchCV over eps and min_samples, noise handled explicitly."),
    ("04 · Hierarchical", "Dendrogram, AgglomerativeClustering tuned with GridSearchCV."),
    ("05 · GMM", "BIC and AIC curves, GaussianMixture tuned with GridSearchCV."),
    ("06 · Comparison", "Score all models, justify the winner, profile the segments, export the pickles."),
    ("07 · HDBSCAN (bonus)", "Upgraded density-based variant of DBSCAN; cuts noise by 63.4% (70 vs 191) and scores 0.7821 overall."),
]


def method_page() -> None:
    hero(
        "How it works",
        "From raw transactions to a segment",
        "The GUI is the last step of a seven-notebook pipeline. Everything it shows was "
        "produced by that pipeline; the app only loads the saved artifacts and applies them.",
    )

    section("Dataset and cleaning")
    kpi_strip([
        ("Raw transactions", "541,910", "Online Retail II, 2010–2011"),
        ("Rows after cleaning", "392,693", "missing IDs, duplicates, cancellations removed"),
        ("Customers modelled", f"{TOTAL_CUSTOMERS:,}", "each with one RFM row"),
        ("Features", "4", "Recency, Frequency, Monetary, AOV"),
    ])
    st.markdown(
        '<p class="sec-note" style="margin-top:0.9rem;">'
        'The raw sheet carries 135,080 rows with no Customer ID (24.9%), 5,268 duplicate rows, '
        'negative quantities and prices, and cancellation invoices. Those are removed, then '
        'Frequency, Monetary and AvgOrderValue are capped at the 99th percentile so a handful '
        'of extreme business accounts cannot dominate the distances, and the four features are '
        'scaled with RobustScaler. All six models see the same scaled matrix.</p>',
        unsafe_allow_html=True,
    )

    section("Pipeline")
    cards = []
    for title, text in PIPELINE:
        cards.append(
            f'<div style="padding:0.9rem 1rem;border-left:2px solid #DCE3EC;">'
            f'<div style="font-size:0.8rem;font-weight:650;color:#1F5FA8;'
            f'letter-spacing:0.02em;margin-bottom:0.3rem;">{title}</div>'
            f'<div style="font-size:0.85rem;line-height:1.6;color:#3B4C63;">{text}</div></div>'
        )
    grid = "".join(cards)
    st.markdown(
        f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:0.4rem 1.4rem;'
        f'background:#FFFFFF;border:1px solid #E2E7EE;border-radius:12px;padding:1.1rem;">'
        f'{grid}</div>',
        unsafe_allow_html=True,
    )

    section("Run it")
    st.markdown(
        """
        <div class="card">
          <div class="card-title">On any machine with Python 3.9+</div>
          <p class="card-sub" style="margin:0.5rem 0 0.7rem 0;">
            Keep <span class="mono">app.py</span> in the same folder as
            <span class="mono">scaler.pkl</span>, <span class="mono">best_model.pkl</span> and
            <span class="mono">cluster_name_map.json</span>, then:</p>
          <div class="mono" style="background:#F5F7FA;border:1px solid #E2E7EE;border-radius:8px;
               padding:0.8rem 1rem;margin:0;color:#101E33;font-size:0.82rem;line-height:1.9;">
            pip install streamlit scikit-learn pandas numpy<br>
            streamlit run app.py
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section("Limits worth saying out loud")
    st.markdown(
        """
        <div class="card">
          <p class="card-sub" style="margin:0;">
            The model knows two segments only: with k = 2 it separates high-value from
            low-value customers, not finer personas. It also scores one customer at a time
            from four numbers, so it cannot see purchase history, product mix or seasonality.
            Inputs far beyond the capped training range are extrapolations, and the app says so
            in the technical detail panel when that happens.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Customer Grouping · ML Project",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    artifacts, missing = load_artifacts()
    profiles = load_profiles()
    models = load_models()

    page = sidebar(artifacts)

    if missing:
        hero(
            "Setup needed",
            "Model artifacts not found",
            "This app loads the files the notebooks saved. Place them next to app.py and reload.",
        )
        st.error("Missing from " + str(APP_DIR) + ": " + ", ".join(missing))
        st.markdown(
            '<p class="sec-note">Copy <span class="mono">scaler.pkl</span>, '
            '<span class="mono">best_model.pkl</span> and '
            '<span class="mono">cluster_name_map.json</span> from the project folder into the '
            'same folder as <span class="mono">app.py</span>.</p>',
            unsafe_allow_html=True,
        )
        st.stop()

    if page == PAGES[0]:
        assign_page(artifacts, profiles, models)
    elif page == PAGES[1]:
        segments_page(profiles)
    elif page == PAGES[2]:
        models_page(models)
    else:
        method_page()

    st.markdown(
        f'<hr><p style="font-size:0.74rem;color:#94A3B8;letter-spacing:0.02em;">'
        f'Customer Grouping · Machine Learning course project · Helwan National University · '
        f'Fall 2026/2027 · {TOTAL_CUSTOMERS:,} customers, 4 features, K-Means++ k = 2</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
