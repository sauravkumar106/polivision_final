import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backtest_engine import generate_backtest_table


# =============================================================================
# LIFE INSURANCE ANALYTICS & FORECASTING DASHBOARD
# Single-file Streamlit application
#
# IMPORTANT:
# - Reads existing CSV / JSON / PKL / joblib files only.
# - Does NOT retrain models.
# - Does NOT overwrite existing project files.
# - Forecast page uses an existing saved six-month forecast when available.
# - Uploaded newer data is kept in memory for optional exploration only.
# =============================================================================


st.set_page_config(
    page_title="POLIVISION · Life Insurance Analytics & Forecasting",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_NAME = "POLIVISION"
APP_TAGLINE = "Advanced Time-Series Analysis & Predictive Forecasting for New Business Performance"


# =============================================================================
# CONFIGURATION
# =============================================================================
# Chart colorway only — kept as high-contrast, glowing blues/cyans/white so
# every figure reads clearly against the dark glassmorphism background.
# NOTE: key names are intentionally unchanged ("navy", "gold", etc.) even
# though the underlying hex values are now bright, on-dark blues — this way
# every existing chart call-site below keeps working without modification.

COLORS = {
    "navy": "#60A5FA",     # primary chart blue (bright, on-dark)
    "navy2": "#3B82F6",    # secondary blue, for gradients
    "blue": "#38BDF8",     # core accent sky-blue
    "gold": "#7DD3FC",     # secondary series / accent glow (kept key name "gold")
    "green": "#34D399",    # positive deltas
    "red": "#F87171",      # negative deltas
    "purple": "#A5B4FC",   # soft periwinkle, chart variety
    "orange": "#67E8F9",   # cyan, chart variety
    "bg": "#0F172A",
    "card": "rgba(255,255,255,0.07)",
    "border": "rgba(255,255,255,0.16)",
    "text": "#FFFFFF",
    "muted": "#CBD5E1",
}

# All-blue/cyan glow sequence for multi-series/category charts, so the whole
# dashboard reads as one consistent blue-and-white glassmorphism palette.
PALETTE = [
    COLORS["navy"],
    COLORS["blue"],
    COLORS["gold"],
    COLORS["purple"],
    COLORS["navy2"],
    COLORS["orange"],
    "#93C5FD",
]

# Portable path system: everything is resolved relative to this file, so the
# app works unchanged on Windows, Linux, macOS and Streamlit Community Cloud.
# No Google Drive / Colab paths are used.
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# discover_files() below recursively scans SEARCH_ROOTS for known file types,
# so files may live directly in the project root or under data/ and models/.
SEARCH_ROOTS = [PROJECT_ROOT]


# =============================================================================
# STYLING
# =============================================================================

def inject_css():
    st.markdown(
        f"""
        <style>
        * {{
            font-family: 'Inter', 'Segoe UI', sans-serif;
        }}

        html, body, [data-testid="stAppViewContainer"], .stApp {{
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 50%, #0369a1 100%);
            background-attachment: fixed;
            color: {COLORS["text"]};
        }}

        [data-testid="stHeader"] {{
            background: rgba(15, 23, 42, 0.35);
            backdrop-filter: blur(8px);
        }}

        [data-testid="stToolbar"] {{ right: 1rem; }}

        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, rgba(15,23,42,0.96) 0%, rgba(3,10,30,0.98) 100%);
            border-right: 1px solid rgba(255,255,255,0.08);
        }}

        [data-testid="stSidebar"] * {{
            color: #F1F5F9 !important;
        }}

        [data-testid="stSidebar"] .stRadio label {{
            font-size: 0.92rem;
            font-weight: 500;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
            background: rgba(56, 189, 248, 0.12);
            border-radius: 8px;
        }}

        h1, h2, h3, h4 {{
            color: #FFFFFF !important;
            letter-spacing: -0.02em;
            font-weight: 800;
        }}

        p, span, label, li, .stMarkdown {{
            color: #E2E8F0;
        }}

        /* ---------- Core glass surface, reused by every custom widget ---------- */
        .glass {{
            background: rgba(255, 255, 255, 0.07);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.15);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            border-radius: 18px;
            transform: translateZ(0);
        }}

        .brand {{
            padding: 8px 0 18px 0;
        }}

        .brand-title {{
            font-size: 1.15rem;
            font-weight: 800;
            letter-spacing: .08em;
            color: white;
            display: flex;
            align-items: center;
            gap: 8px;
        }}

        .brand-sub {{
            font-size: .72rem;
            color: #93C5FD;
            margin-top: 4px;
            letter-spacing: .06em;
            text-transform: uppercase;
        }}

        .section-kicker {{
            color: #7DD3FC;
            font-size: .75rem;
            font-weight: 800;
            letter-spacing: .16em;
            text-transform: uppercase;
            margin-bottom: 6px;
            text-shadow: 0 0 14px rgba(56,189,248,.55);
        }}

        /* ---------- Hero ---------- */
        .hero {{
            background: rgba(255, 255, 255, 0.07);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.15);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            border-radius: 20px;
            padding: 34px 36px;
            color: white;
            margin-bottom: 22px;
        }}

        .hero h1 {{
            color: #FFFFFF !important;
            margin: 0;
            font-size: 2.1rem;
            text-shadow: 0 0 26px rgba(96,165,250,.35);
        }}

        .hero p {{
            color: #DBEAFE;
            margin: 9px 0 0 0;
            font-size: 1.02rem;
            max-width: 780px;
        }}

        /* ---------- Landing / marketing sections ---------- */
        .glass-card {{
            background: rgba(255, 255, 255, 0.07);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.15);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            border-radius: 18px;
            padding: 24px 26px;
            height: 100%;
            transition: transform .15s ease, box-shadow .15s ease;
        }}

        .glass-card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 12px 40px 0 rgba(56,189,248,.18);
            border-color: rgba(125, 211, 252, 0.35);
        }}

        .glass-card h4 {{
            margin-top: 0;
            margin-bottom: 10px;
            font-size: 1.05rem;
        }}

        .glass-card p, .glass-card li {{
            color: #CBD5E1;
            font-size: .92rem;
            line-height: 1.55;
        }}

        .glow-dot {{
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #38BDF8;
            box-shadow: 0 0 10px 2px rgba(56,189,248,.9);
            margin-right: 8px;
        }}

        .pill {{
            display: inline-block;
            background: rgba(56,189,248,0.12);
            border: 1px solid rgba(125,211,252,0.35);
            color: #7DD3FC;
            font-size: .68rem;
            font-weight: 800;
            letter-spacing: .1em;
            text-transform: uppercase;
            padding: 5px 12px;
            border-radius: 999px;
            margin-bottom: 14px;
        }}

        /* ---------- KPI / metric widgets ---------- */
        .kpi {{
            background: rgba(255, 255, 255, 0.07);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.15);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            border-radius: 16px;
            padding: 16px 18px;
            min-height: 112px;
            transition: transform .15s ease;
        }}

        .kpi:hover {{
            transform: translateY(-2px);
            border-color: rgba(125,211,252,0.4);
        }}

        .kpi-label {{
            color: #93C5FD;
            font-size: .72rem;
            text-transform: uppercase;
            letter-spacing: .08em;
            font-weight: 700;
        }}

        .kpi-value {{
            color: #FFFFFF;
            font-size: 1.6rem;
            line-height: 1.2;
            font-weight: 800;
            margin-top: 8px;
            text-shadow: 0 0 18px rgba(96,165,250,.25);
        }}

        .kpi-delta {{
            font-size: .78rem;
            margin-top: 6px;
            font-weight: 650;
        }}

        .positive {{ color: {COLORS["green"]}; }}
        .negative {{ color: {COLORS["red"]}; }}
        .neutral {{ color: {COLORS["muted"]}; }}

        /* ---------- Model metrics grid ---------- */
        .metric-tile {{
            background: rgba(255, 255, 255, 0.07);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.15);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            border-radius: 16px;
            padding: 20px 18px;
            text-align: center;
        }}

        .metric-tile .metric-icon {{
            font-size: 1.4rem;
            margin-bottom: 6px;
        }}

        .metric-tile .metric-value {{
            font-size: 1.7rem;
            font-weight: 800;
            color: #FFFFFF;
            text-shadow: 0 0 18px rgba(56,189,248,.35);
        }}

        .metric-tile .metric-label {{
            font-size: .78rem;
            font-weight: 800;
            color: #7DD3FC;
            letter-spacing: .08em;
            text-transform: uppercase;
            margin-top: 4px;
        }}

        .metric-tile .metric-note {{
            font-size: .74rem;
            color: #94A3B8;
            margin-top: 4px;
        }}

        .insight {{
            background: rgba(255, 255, 255, 0.06);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-left: 4px solid #38BDF8;
            border-radius: 12px;
            padding: 14px 17px;
            margin: 8px 0;
        }}

        .insight strong {{
            color: #7DD3FC;
        }}

        .status {{
            border-radius: 999px;
            padding: 4px 10px;
            display: inline-block;
            font-size: .72rem;
            font-weight: 800;
        }}

        .status-ok {{
            color: #A7F3D0;
            background: rgba(52,211,153,0.15);
            border: 1px solid rgba(52,211,153,0.35);
        }}

        .status-warn {{
            color: #FDE68A;
            background: rgba(251,191,36,0.15);
            border: 1px solid rgba(251,191,36,0.35);
        }}

        .status-bad {{
            color: #FCA5A5;
            background: rgba(248,113,113,0.15);
            border: 1px solid rgba(248,113,113,0.35);
        }}

        .small-muted {{
            color: #94A3B8;
            font-size: .82rem;
        }}

        /* ---------- Native Streamlit widgets, re-skinned to match glass theme ---------- */
        div[data-testid="stMetric"] {{
            background: rgba(255,255,255,0.07);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.15);
            padding: 12px 14px;
            border-radius: 14px;
        }}

        div[data-testid="stMetric"] label, div[data-testid="stMetric"] div {{
            color: #FFFFFF !important;
        }}

        [data-testid="stDataFrame"] {{
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid rgba(255,255,255,0.12);
        }}

        .stDownloadButton button, .stButton button {{
            border-radius: 10px;
            font-weight: 650;
            background: rgba(56,189,248,0.14);
            border: 1px solid rgba(125,211,252,0.4);
            color: #E0F2FE;
        }}

        .stDownloadButton button:hover, .stButton button:hover {{
            background: rgba(56,189,248,0.28);
            border-color: #7DD3FC;
            color: #FFFFFF;
        }}

        [data-testid="stExpander"] {{
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 14px;
        }}

        .footer {{
            color: #94A3B8;
            font-size: .74rem;
            padding: 24px 0 6px;
            text-align: center;
            border-top: 1px solid rgba(255,255,255,0.08);
            margin-top: 20px;
        }}

        /* ---------------------------------------------------------------
           SPACING & RESPONSIVE LAYOUT
           Gives every card / chart breathing room, adds a deliberate
           vertical rhythm down the page, and reflows gracefully on
           tablet and mobile widths instead of squashing content.
        ------------------------------------------------------------------ */

        [data-testid="stAppViewContainer"] .main .block-container {{
            padding-top: 2.2rem;
            padding-bottom: 5rem;
            padding-left: clamp(1rem, 3vw, 3rem);
            padding-right: clamp(1rem, 3vw, 3rem);
            max-width: 1440px;
        }}

        /* Breathing room around every chart, so consecutive charts never
           feel stacked edge-to-edge. */
        [data-testid="stPlotlyChart"] {{
            margin-top: 6px;
            margin-bottom: 34px;
            padding: 4px;
        }}

        [data-testid="stPlotlyChart"] > div {{
            border-radius: 16px;
            overflow: hidden;
        }}

        /* Gap between side-by-side columns (chart pairs, KPI rows, etc.) */
        [data-testid="stHorizontalBlock"] {{
            gap: 22px;
            row-gap: 30px;
            margin-bottom: 6px;
        }}

        [data-testid="column"] {{
            padding: 4px 6px;
        }}

        /* Vertical rhythm between stacked blocks (cards, tables, expanders) */
        [data-testid="stVerticalBlock"] > [style*="flex-direction: column"] > div {{
            margin-bottom: 4px;
        }}

        .glass-card, .kpi, .metric-tile {{
            margin-bottom: 20px;
        }}

        .hero {{
            margin-bottom: 36px;
        }}

        .insight {{
            margin: 18px 0 28px 0;
        }}

        [data-testid="stDataFrame"] {{
            margin-bottom: 30px;
        }}

        [data-testid="stExpander"] {{
            margin: 10px 0 30px 0;
        }}

        h3 {{
            margin-top: 40px;
            margin-bottom: 16px;
        }}

        h3:first-of-type {{
            margin-top: 10px;
        }}

        .stDownloadButton {{
            margin-bottom: 22px;
        }}

        /* ---------------------------------------------------------------
           RESPONSIVE BREAKPOINTS
        ------------------------------------------------------------------ */

        /* Tablets */
        @media (max-width: 992px) {{
            [data-testid="stAppViewContainer"] .main .block-container {{
                padding-left: 1.25rem;
                padding-right: 1.25rem;
            }}

            .hero {{ padding: 28px 26px; }}
            .hero h1 {{ font-size: 1.8rem; }}

            [data-testid="stHorizontalBlock"] {{
                flex-wrap: wrap;
            }}

            [data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
                min-width: 46% !important;
                flex: 1 1 46% !important;
            }}
        }}

        /* Phones */
        @media (max-width: 640px) {{
            [data-testid="stAppViewContainer"] .main .block-container {{
                padding-left: .85rem;
                padding-right: .85rem;
                padding-top: 1.4rem;
            }}

            .hero {{ padding: 22px 18px; border-radius: 16px; }}
            .hero h1 {{ font-size: 1.45rem; }}
            .hero p {{ font-size: .92rem; }}

            .kpi {{ min-height: 92px; padding: 14px 14px; }}
            .kpi-value {{ font-size: 1.28rem; }}

            .metric-tile .metric-value {{ font-size: 1.35rem; }}

            [data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
                min-width: 100% !important;
                flex: 1 1 100% !important;
            }}

            [data-testid="stPlotlyChart"] {{
                margin-bottom: 26px;
            }}

            h3 {{ font-size: 1.08rem; margin-top: 30px; }}

            [data-testid="stSidebar"] {{ width: 100% !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# FILE DISCOVERY
# =============================================================================

@st.cache_data(show_spinner=False)
def discover_files():
    found = []
    seen = set()

    for root in SEARCH_ROOTS:
        if not root.exists():
            continue
        try:
            for p in root.rglob("*"):
                if p.is_file() and p.suffix.lower() in {".csv", ".json", ".pkl", ".pickle", ".joblib"}:
                    key = str(p.resolve())
                    if key not in seen:
                        seen.add(key)
                        found.append(p)
        except Exception:
            continue

    return sorted(found, key=lambda x: str(x).lower())


def filename_score(path, keywords):
    name = path.name.lower()
    return sum(1 for k in keywords if k in name)


def choose_file(files, include, exclude=None, suffix=None):
    exclude = exclude or []
    candidates = []
    for p in files:
        name = p.name.lower()
        if suffix and p.suffix.lower() != suffix.lower():
            continue
        if all(k.lower() in name for k in include) and not any(k.lower() in name for k in exclude):
            candidates.append(p)

    if not candidates:
        return None

    return max(candidates, key=lambda p: (filename_score(p, include), len(str(p))))


def all_csvs(files):
    return [p for p in files if p.suffix.lower() == ".csv"]


# =============================================================================
# DATA LOADING
# =============================================================================

def normalize_columns(df):
    df = df.copy()
    df.columns = [
        re.sub(r"\s+", "_", str(c).strip().lower())
        for c in df.columns
    ]
    return df


def find_col(df, aliases):
    cols = list(df.columns)
    normalized = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in cols}

    for alias in aliases:
        key = re.sub(r"[^a-z0-9]", "", alias.lower())
        if key in normalized:
            return normalized[key]

    # Soft contains fallback
    for alias in aliases:
        key = re.sub(r"[^a-z0-9]", "", alias.lower())
        for norm, original in normalized.items():
            if key and (key in norm or norm in key):
                return original

    return None


def canonicalize_master(df):
    if df is None or df.empty:
        return pd.DataFrame()

    x = normalize_columns(df)

    aliases = {
        "Date": ["date", "month", "reporting_month", "month_date"],
        "Company": ["company", "insurer", "insurance_company", "company_name"],
        "Company_Type": ["company_type", "companytype", "type"],
        "Particulars": ["particulars", "particular", "category", "business_category"],
        "Premium_Current_Month": [
            "premium_current_month", "premium", "current_month_premium",
            "premium_current", "premium_currentmonth"
        ],
        "Policies_Current_Month": [
            "policies_current_month", "policies", "policy_count",
            "current_month_policies", "policies_current"
        ],
    }

    out = pd.DataFrame(index=x.index)
    for canonical, names in aliases.items():
        col = find_col(x, names)
        if col is not None:
            out[canonical] = x[col]

    if "Date" in out:
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce")

    for c in ["Premium_Current_Month", "Policies_Current_Month"]:
        if c in out:
            out[c] = pd.to_numeric(
                out[c].astype(str).str.replace(",", "", regex=False),
                errors="coerce"
            )

    for c in ["Company", "Company_Type", "Particulars"]:
        if c in out:
            out[c] = out[c].fillna("Unknown").astype(str).str.strip()

    required = {"Date", "Premium_Current_Month", "Policies_Current_Month"}
    if not required.issubset(out.columns):
        return pd.DataFrame()

    out = out.dropna(subset=["Date"]).copy()
    out = out.sort_values("Date")
    return out


@st.cache_data(show_spinner=False)
def load_master_data(files):
    # Exact known project file first.
    known = [
        p for p in files
        if p.name.lower() == "master_clean_2017_2026_corrected.csv"
    ]

    if known:
        candidates = known
    else:
        candidates = sorted(
            all_csvs(files),
            key=lambda p: filename_score(
                p,
                ["master", "clean", "2017", "2026"]
            ),
            reverse=True,
        )

    for p in candidates:
        try:
            raw = pd.read_csv(p, low_memory=False)
            df = canonicalize_master(raw)
            if not df.empty and len(df) >= 12:
                return df, p
        except Exception:
            pass

    return pd.DataFrame(), None


def load_csv_safely(path):
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        try:
            return pd.read_csv(path, encoding="latin1", low_memory=False)
        except Exception:
            return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_forecast(files):
    # Prefer explicit forecast result files.
    scored = []
    for p in all_csvs(files):
        name = p.name.lower()
        score = 0
        if "forecast" in name:
            score += 5
        if "6_month" in name or "6month" in name:
            score += 4
        if "production" in name or "dashboard" in name:
            score += 2
        if "dynamic" in name:
            score += 2
        scored.append((score, p))

    for _, p in sorted(scored, reverse=True):
        df = load_csv_safely(p)
        if df.empty:
            continue

        x = normalize_columns(df)
        date_col = find_col(x, ["date", "month", "forecast_date"])
        prem_col = find_col(x, ["premium", "forecast_premium", "predicted_premium"])
        pol_col = find_col(x, ["policies", "policy_count", "forecast_policies", "predicted_policies"])

        if date_col and prem_col and pol_col:
            out = pd.DataFrame({
                "Date": pd.to_datetime(x[date_col], errors="coerce"),
                "Premium": pd.to_numeric(x[prem_col], errors="coerce"),
                "Policies": pd.to_numeric(x[pol_col], errors="coerce"),
            })
            # Preserve useful dimensions if present.
            for canonical, aliases in {
                "Company": ["company", "insurer"],
                "Particulars": ["particulars", "category"],
            }.items():
                col = find_col(x, aliases)
                if col:
                    out[canonical] = x[col].astype(str)

            out = out.dropna(subset=["Date"])
            if not out.empty:
                return out.sort_values("Date"), p

    return pd.DataFrame(), None


@st.cache_resource(show_spinner=False)
def load_saved_models(files):
    try:
        import joblib
    except Exception:
        return None, None, None, None

    premium_path = None
    policies_path = None

    for p in files:
        name = p.name.lower()
        if p.suffix.lower() not in {".pkl", ".pickle", ".joblib"}:
            continue

        if "premium" in name and ("random" in name or "forest" in name):
            if "tuned" in name or premium_path is None:
                premium_path = p

        if ("polic" in name or "policy" in name) and "xgboost" in name:
            if "tuned" in name or policies_path is None:
                policies_path = p

    premium_model = policies_model = None

    try:
        if premium_path:
            premium_model = joblib.load(premium_path)
    except Exception:
        premium_model = None

    try:
        if policies_path:
            policies_model = joblib.load(policies_path)
    except Exception:
        policies_model = None

    return premium_model, policies_model, premium_path, policies_path


@st.cache_data(show_spinner=False)
def load_model_config(files):
    candidates = [
        p for p in files
        if p.suffix.lower() == ".json" and "model" in p.name.lower() and "config" in p.name.lower()
    ]

    if not candidates:
        candidates = [
            p for p in files
            if p.suffix.lower() == ".json" and "configuration" in p.name.lower()
        ]

    for p in candidates:
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data, p
        except Exception:
            pass

    return {}, None


# =============================================================================
# RESULT / METRIC DISCOVERY
# =============================================================================

def looks_like_metrics(df):
    if df.empty:
        return False
    cols = " ".join(str(c).lower() for c in df.columns)
    return any(k in cols for k in ["mae", "rmse", "wape", "bias", "mape"])


@st.cache_data(show_spinner=False)
def load_result_tables(files):
    tables = []

    for p in all_csvs(files):
        name = p.name.lower()
        if any(skip in name for skip in ["master_clean", "filtered", "forecast"]):
            continue

        df = load_csv_safely(p)
        if df.empty:
            continue

        if looks_like_metrics(df):
            tables.append((p, df))

    return tables


def find_backtest_tables(files):
    tables = []

    for p in all_csvs(files):
        name = p.name.lower()
        if any(k in name for k in ["backtest", "actual_vs", "actual-pred", "prediction", "predicted"]):
            df = load_csv_safely(p)
            if not df.empty:
                tables.append((p, df))

    # If filename is unhelpful, inspect columns.
    for p in all_csvs(files):
        if any(p == q for q, _ in tables):
            continue
        df = load_csv_safely(p)
        if df.empty:
            continue
        cols = " ".join(str(c).lower() for c in df.columns)
        if ("actual" in cols and "pred" in cols) or ("y_true" in cols and "y_pred" in cols):
            tables.append((p, df))

    return tables


# =============================================================================
# GENERIC CALCULATIONS
# =============================================================================

def safe_pct(new, old):
    try:
        if old is None or pd.isna(old) or float(old) == 0:
            return np.nan
        return (float(new) - float(old)) / abs(float(old)) * 100
    except Exception:
        return np.nan


def fmt_num(v):
    if v is None or pd.isna(v):
        return "—"
    v = float(v)
    if abs(v) >= 1_000_000_000:
        return f"{v/1_000_000_000:.2f}B"
    if abs(v) >= 1_000_000:
        return f"{v/1_000_000:.2f}M"
    if abs(v) >= 1_000:
        return f"{v/1_000:.1f}K"
    return f"{v:,.0f}"


def fmt_pct(v):
    if v is None or pd.isna(v):
        return "—"
    return f"{float(v):+.2f}%"


def direction_label(values, tolerance=0.02):
    s = pd.Series(values).dropna()
    if len(s) < 3:
        return "Insufficient history"

    # Compare recent slope with recent level changes.
    y = s.astype(float).values
    x = np.arange(len(y))
    slope = np.polyfit(x, y, 1)[0]
    mean_level = np.mean(np.abs(y))

    if mean_level == 0:
        return "Stable"

    normalized = slope * len(y) / mean_level
    if normalized > tolerance:
        return "Increasing"
    if normalized < -tolerance:
        return "Declining"
    return "Stable"


def growth_stability(growth_series):
    s = pd.Series(growth_series).dropna()
    if len(s) < 3:
        return "Insufficient history", np.nan
    volatility = float(s.std())
    if volatility < 3:
        label = "Very stable"
    elif volatility < 7:
        label = "Stable"
    elif volatility < 15:
        label = "Moderately volatile"
    else:
        label = "Volatile"
    return label, volatility


def correlation_label(corr):
    if pd.isna(corr):
        return "Unavailable"
    a = abs(corr)
    if a >= .8:
        strength = "very strong"
    elif a >= .6:
        strength = "strong"
    elif a >= .4:
        strength = "moderate"
    elif a >= .2:
        strength = "weak"
    else:
        strength = "very weak"
    direction = "positive" if corr >= 0 else "negative"
    return f"{strength} {direction}"


def add_growth_columns(monthly):
    x = monthly.copy().sort_values("Date")
    if "Premium" in x:
        x["Premium_MoM_%"] = x["Premium"].pct_change() * 100
        x["Premium_YoY_%"] = x["Premium"].pct_change(12) * 100
    if "Policies" in x:
        x["Policies_MoM_%"] = x["Policies"].pct_change() * 100
        x["Policies_YoY_%"] = x["Policies"].pct_change(12) * 100
    return x


def aggregate_monthly(df):
    out = (
        df.groupby("Date", as_index=False)
        .agg(
            Premium=("Premium_Current_Month", "sum"),
            Policies=("Policies_Current_Month", "sum"),
        )
        .sort_values("Date")
    )
    return add_growth_columns(out)


def filtered_master(df, companies=None, categories=None, types=None, date_range=None):
    x = df.copy()

    if companies and "Company" in x:
        x = x[x["Company"].isin(companies)]
    if categories and "Particulars" in x:
        x = x[x["Particulars"].isin(categories)]
    if types and "Company_Type" in x:
        x = x[x["Company_Type"].isin(types)]

    if date_range and len(date_range) == 2:
        start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        x = x[(x["Date"] >= start) & (x["Date"] <= end)]

    return x


# =============================================================================
# GLOBAL FILTERS
# =============================================================================

def sidebar_filters(master_df):
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Global Filters")

    companies = sorted(master_df["Company"].dropna().unique()) if "Company" in master_df else []
    categories = sorted(master_df["Particulars"].dropna().unique()) if "Particulars" in master_df else []
    types = sorted(master_df["Company_Type"].dropna().unique()) if "Company_Type" in master_df else []

    selected_companies = st.sidebar.multiselect(
        "Insurer / Company",
        companies,
        default=companies,
        key="global_company",
    )

    selected_categories = st.sidebar.multiselect(
        "Category / Particular",
        categories,
        default=categories,
        key="global_category",
    )

    selected_types = st.sidebar.multiselect(
        "Company Type",
        types,
        default=types,
        key="global_type",
    )

    min_date = master_df["Date"].min().date()
    max_date = master_df["Date"].max().date()

    selected_dates = st.sidebar.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="global_dates",
    )

    if isinstance(selected_dates, (list, tuple)) and len(selected_dates) == 2:
        date_range = selected_dates
    else:
        date_range = (min_date, max_date)

    return filtered_master(
        master_df,
        selected_companies,
        selected_categories,
        selected_types,
        date_range,
    )


# =============================================================================
# UI HELPERS
# =============================================================================

def hero(title, subtitle, kicker=None):
    kicker_html = f'<div class="section-kicker">{kicker}</div>' if kicker else ""
    st.markdown(
        _flatten_html(f"""
        <div class="hero">
            {kicker_html}
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """),
        unsafe_allow_html=True,
    )


def kpi_card(label, value, delta=None):
    delta_html = ""
    if delta is not None and not pd.isna(delta):
        cls = "positive" if delta > 0 else "negative" if delta < 0 else "neutral"
        delta_html = f'<div class="kpi-delta {cls}">{fmt_pct(delta)} vs prior period</div>'

    st.markdown(
        _flatten_html(f"""
        <div class="kpi">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """),
        unsafe_allow_html=True,
    )


def insight_box(title, text):
    st.markdown(
        f'<div class="insight"><strong>{title}</strong><br>{text}</div>',
        unsafe_allow_html=True,
    )


def status(text, kind="ok"):
    cls = {"ok": "status-ok", "warn": "status-warn", "bad": "status-bad"}.get(kind, "status-warn")
    st.markdown(f'<span class="status {cls}">{text}</span>', unsafe_allow_html=True)


def metric_tile(icon, value, label, note=None):
    note_html = f'<div class="metric-note">{note}</div>' if note else ""
    st.markdown(
        _flatten_html(f"""
        <div class="metric-tile">
            <div class="metric-icon">{icon}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
            {note_html}
        </div>
        """),
        unsafe_allow_html=True,
    )


def _flatten_html(html):
    """Collapse a triple-quoted, Python-indented HTML template into a single
    line with no leading whitespace on any sub-line. Streamlit's markdown
    renderer treats any line indented 4+ spaces as a literal code block, so
    without this, multi-line HTML (e.g. bullet lists) built from indented
    Python string literals renders as visible raw tags instead of styled
    markup."""
    return "".join(line.strip() for line in html.strip().splitlines())


def glass_card(title, body_html, icon=None):
    icon_html = f"{icon} " if icon else ""
    html = _flatten_html(f"""
        <div class="glass-card">
            <h4>{icon_html}{title}</h4>
            {_flatten_html(body_html)}
        </div>
    """)
    st.markdown(html, unsafe_allow_html=True)


def base_layout(fig, height=420):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=20, r=20, t=55, b=30),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.08, x=0, font=dict(color="#E2E8F0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", color="#E2E8F0", size=13),
        title=dict(font=dict(color="#FFFFFF", size=16)),
        colorway=PALETTE,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(255,255,255,0.18)", color="#CBD5E1")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.08)", gridwidth=1, zeroline=False, color="#CBD5E1")
    return fig


def donut_layout(fig, height=460, max_legend_chars=26):
    """Shared layout for pie/donut charts. Labels are drawn *inside* each
    slice (auto-hidden via uniformtext when a slice is too small to hold its
    label), and the legend is a compact vertical list on the right — this is
    what prevents outside percentage labels and a wrapped top legend from
    overlapping the chart, which happens with the default horizontal legend
    used for line/bar charts once there are more than a few categories."""
    fig = base_layout(fig, height=height)

    fig.for_each_trace(
        lambda t: t.update(
            textposition="inside",
            textinfo="percent",
            insidetextorientation="radial",
            hovertemplate="%{label}: %{value:,.0f} (%{percent})<extra></extra>",
        )
    )

    # Trim very long legend labels (e.g. full insurer names) so the legend
    # column stays a fixed, predictable width instead of pushing into the
    # chart area.
    for trace in fig.data:
        if getattr(trace, "labels", None) is not None:
            trimmed = [
                (str(l)[: max_legend_chars - 1] + "…") if len(str(l)) > max_legend_chars else str(l)
                for l in trace.labels
            ]
            trace.update(labels=trimmed)

    fig.update_layout(
        uniformtext_minsize=9,
        uniformtext_mode="hide",
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="middle", y=0.5,
            xanchor="left", x=1.02,
            font=dict(size=11, color="#E2E8F0"),
            itemwidth=30,
        ),
        margin=dict(l=10, r=210, t=55, b=20),
    )
    return fig


def line_chart(df, x, y, title, color=None, y_title=None):
    fig = px.line(
        df,
        x=x,
        y=y,
        title=title,
        color=color,
        markers=True,
        color_discrete_sequence=PALETTE,
    )
    if y_title:
        fig.update_yaxes(title=y_title)
    return base_layout(fig)


def download_csv(label, df, filename):
    if df is None or df.empty:
        return
    st.download_button(
        label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        use_container_width=False,
    )


# =============================================================================
# HOME / LANDING PAGE
# =============================================================================


def home_page(master_df, forecast_df, model_tables):
    # ---- Hero -------------------------------------------------------------
    st.markdown(
        f"""
        <div class="hero">
            <div class="pill">✨ AI-Powered Insurance Analytics</div>
            <h1>{APP_NAME}</h1>
            <p>{APP_TAGLINE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Quick pulse (only if data is already loaded) ----------------------
    if not master_df.empty:
        latest = master_df["Date"].max()
        latest_df = master_df[master_df["Date"] == latest]
        premium = latest_df["Premium_Current_Month"].sum()
        policies = latest_df["Policies_Current_Month"].sum()
        insurers = latest_df["Company"].nunique() if "Company" in latest_df else np.nan
        span = f'{master_df["Date"].min():%b %Y} – {master_df["Date"].max():%b %Y}'

        c = st.columns(4)
        with c[0]:
            kpi_card("Data Coverage", span)
        with c[1]:
            kpi_card("Latest Industry Premium", fmt_num(premium))
        with c[2]:
            kpi_card("Latest Policy Volume", fmt_num(policies))
        with c[3]:
            kpi_card("Insurers Tracked", fmt_num(insurers))

    # ---- What we do ---------------------------------------------------------
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">What We Do</div>', unsafe_allow_html=True)
    st.markdown("### Turning fragmented monthly filings into a single, forecastable signal")

    cols = st.columns(4)
    steps = [
        ("📥", "Acquire & Consolidate",
         "Pull historical monthly new-business premium and policy data published by the "
         "Life Insurance Council across insurers, categories and years."),
        ("🧹", "Clean & Standardize",
         "Reconcile inconsistent naming for reporting periods, companies and premium "
         "categories into one canonical, analysis-ready schema."),
        ("📊", "Analyze Trends & Seasonality",
         "Surface growth trajectories, YoY / MoM movement, insurer share shifts and "
         "recurring seasonal patterns in the cleaned time series."),
        ("🤖", "Build Baseline Forecasts",
         "Train and evaluate baseline and tuned machine-learning models to project "
         "premium and policy volumes forward on a rolling basis."),
    ]
    for col, (icon, title, text) in zip(cols, steps):
        with col:
            glass_card(title, f"<p>{text}</p>", icon=icon)

    # ---- Benefits vs Why we're best (side-by-side) --------------------------
    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns(2)

    with left:
        st.markdown('<div class="section-kicker">How You Benefit</div>', unsafe_allow_html=True)
        glass_card(
            "Built for decision-makers",
            """
            <ul>
                <li><span class="glow-dot"></span>Real-time visibility into current-state sales trends across insurers and categories</li>
                <li><span class="glow-dot"></span>Precise premium &amp; policy volume forecasts for the months ahead</li>
                <li><span class="glow-dot"></span>Actual-vs-forecast validation ranges so you know how much to trust each number</li>
                <li><span class="glow-dot"></span>Deep category and business-mix insights for portfolio-level strategy</li>
            </ul>
            """,
            icon="🎯",
        )

    with right:
        st.markdown('<div class="section-kicker">Why We Are Best</div>', unsafe_allow_html=True)
        glass_card(
            "Rigor over guesswork",
            """
            <ul>
                <li><span class="glow-dot"></span>Rigorous, time-ordered validation — models are backtested the way they'll actually be used</li>
                <li><span class="glow-dot"></span>A reproducible pipeline architecture, from raw filings to saved model artifacts</li>
                <li><span class="glow-dot"></span>Context-aware financial algorithms tuned to insurance seasonality and scale</li>
                <li><span class="glow-dot"></span>A read-only analytics layer — every number traces back to a saved, auditable artifact</li>
            </ul>
            """,
            icon="🏆",
        )

    # ---- Model metrics grid --------------------------------------------------
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">Model Performance</div>', unsafe_allow_html=True)
    st.markdown("### Saved evaluation metrics from the production model")

    best_rows = best_model_rows_by_target(model_tables)
    best_premium = best_rows.get("Premium")
    best_policies = best_rows.get("Policies")

    def _metric_row(target_label, row):
        st.markdown(
            f'<p class="small-muted" style="margin-bottom:6px;">'
            f'<strong style="color:#FFFFFF;">{target_label}</strong> — '
            f'best saved model: <strong style="color:#7DD3FC;">{row.get("Model","—") if row is not None else "Not identified"}</strong></p>',
            unsafe_allow_html=True,
        )
        cols = st.columns(4)
        if row is not None:
            with cols[0]:
                metric_tile("📏", fmt_num(row.get("MAE")), "MAE", "Avg. absolute error")
            with cols[1]:
                metric_tile("📐", fmt_num(row.get("RMSE")), "RMSE", "Penalizes large errors")
            wape = row.get("WAPE")
            with cols[2]:
                metric_tile("⚖️", f"{wape:.2f}%" if pd.notna(wape) else "—", "WAPE", "Scale-adjusted error")
            bias = row.get("Bias")
            with cols[3]:
                metric_tile("🎯", fmt_num(bias) if pd.notna(bias) else "—", "Bias", "Over / under prediction")
        else:
            for col, (icon, label, note) in zip(cols, [
                ("📏", "MAE", "Avg. absolute error"),
                ("📐", "RMSE", "Penalizes large errors"),
                ("⚖️", "WAPE", "Scale-adjusted error"),
                ("🎯", "Bias", "Over / under prediction"),
            ]):
                with col:
                    metric_tile(icon, "—", label, note)

    if best_premium is not None or best_policies is not None:
        _metric_row("Premium", best_premium)
        st.markdown("<br>", unsafe_allow_html=True)
        _metric_row("Policies", best_policies)
        st.markdown(
            '<p class="small-muted" style="margin-top:10px;">'
            'Figures are from saved evaluation results — models are not retrained here.</p>',
            unsafe_allow_html=True,
        )
    else:
        _metric_row("Premium", None)
        st.markdown("<br>", unsafe_allow_html=True)
        _metric_row("Policies", None)
        insight_box(
            "Model metrics",
            "No saved model-comparison CSV was discovered yet — visit the Model Comparison "
            "page once evaluation artifacts are available.",
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<p class="small-muted" style="text-align:center;">'
        'Use the navigation on the left to explore historical trends, insurer breakdowns, '
        'backtesting and the six-month forecast.</p>',
        unsafe_allow_html=True,
    )


# =============================================================================
# EXECUTIVE OVERVIEW
# =============================================================================

def executive_page(master_df, forecast_df, model_tables):
    hero(
        "Life Insurance Analytics & Forecasting",
        "A complete view of historical performance, growth, insurer dynamics, model quality and the six-month outlook.",
        "Executive Overview",
    )

    if master_df.empty:
        st.error("No compatible historical dataset was found.")
        return

    latest = master_df["Date"].max()
    latest_df = master_df[master_df["Date"] == latest]
    previous_date = latest - pd.DateOffset(months=1)
    previous_df = master_df[master_df["Date"] == previous_date]

    premium = latest_df["Premium_Current_Month"].sum()
    policies = latest_df["Policies_Current_Month"].sum()
    prev_premium = previous_df["Premium_Current_Month"].sum()
    prev_policies = previous_df["Policies_Current_Month"].sum()

    ytd = master_df[
        (master_df["Date"].dt.year == latest.year)
        & (master_df["Date"] <= latest)
    ]
    prior_ytd = master_df[
        (master_df["Date"].dt.year == latest.year - 1)
        & (master_df["Date"].dt.month <= latest.month)
    ]

    ytd_premium = ytd["Premium_Current_Month"].sum()
    prior_ytd_premium = prior_ytd["Premium_Current_Month"].sum()
    yoy = safe_pct(ytd_premium, prior_ytd_premium)

    active_insurers = latest_df["Company"].nunique() if "Company" in latest_df else np.nan

    c = st.columns(6)
    with c[0]:
        kpi_card("Latest Month", latest.strftime("%b %Y"))
    with c[1]:
        kpi_card("Industry Premium", fmt_num(premium), safe_pct(premium, prev_premium))
    with c[2]:
        kpi_card("Total Policies", fmt_num(policies), safe_pct(policies, prev_policies))
    with c[3]:
        kpi_card("Active Insurers", fmt_num(active_insurers))
    with c[4]:
        kpi_card("YTD Premium YoY", fmt_pct(yoy))
    with c[5]:
        model_name = best_model_name(model_tables)
        kpi_card("Selected Best Model", model_name or "Saved results")

    st.markdown("### Historical Performance")

    monthly = aggregate_monthly(master_df)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            line_chart(monthly, "Date", "Premium", "Industry Premium Trend", y_title="Premium"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            line_chart(monthly, "Date", "Policies", "Industry Policy Count Trend", y_title="Policies"),
            use_container_width=True,
        )

    c3, c4 = st.columns(2)
    with c3:
        growth = monthly[["Date", "Premium_YoY_%", "Policies_YoY_%"]].dropna()
        if not growth.empty:
            fig = px.line(
                growth,
                x="Date",
                y=["Premium_YoY_%", "Policies_YoY_%"],
                title="YoY Growth: Premium vs Policies",
                markers=True,
                color_discrete_sequence=[COLORS["navy"], COLORS["gold"]],
            )
            fig.add_hline(y=0, line_dash="dot")
            st.plotly_chart(base_layout(fig), use_container_width=True)

    with c4:
        if not forecast_df.empty:
            st.markdown("#### Six-Month Outlook")
            combined = pd.DataFrame({
                "Date": forecast_df["Date"],
                "Premium": forecast_df["Premium"],
                "Policies": forecast_df["Policies"],
            })
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=combined["Date"], y=combined["Premium"],
                name="Premium", mode="lines+markers",
                line=dict(color=COLORS["navy"], width=3),
            ))
            fig.add_trace(go.Scatter(
                x=combined["Date"], y=combined["Policies"],
                name="Policies", mode="lines+markers",
                line=dict(color=COLORS["gold"], width=3),
                yaxis="y2",
            ))
            fig.update_layout(
                title="Forecast: Premium & Policies",
                yaxis=dict(title="Premium"),
                yaxis2=dict(title="Policies", overlaying="y", side="right"),
            )
            st.plotly_chart(base_layout(fig), use_container_width=True)
        else:
            insight_box(
                "Forecast file",
                "No compatible saved forecast CSV was discovered. The dashboard will not retrain or generate a new forecast.",
            )

    st.markdown("### Executive Business Readout")
    generate_business_insights(master_df, forecast_df, compact=True)


# =============================================================================
# HISTORICAL ANALYSIS
# =============================================================================

def historical_page(df):
    hero(
        "Historical Analysis",
        "Understand long-term performance, growth, stability and whether premium and policy volumes move together.",
        "Performance",
    )

    if df.empty:
        st.warning("No rows match the current filters.")
        return

    monthly = aggregate_monthly(df)

    latest = monthly.iloc[-1]
    previous = monthly.iloc[-2] if len(monthly) >= 2 else None

    c = st.columns(5)
    with c[0]:
        kpi_card("Latest Premium", fmt_num(latest["Premium"]),
                 safe_pct(latest["Premium"], previous["Premium"]) if previous is not None else None)
    with c[1]:
        kpi_card("Latest Policies", fmt_num(latest["Policies"]),
                 safe_pct(latest["Policies"], previous["Policies"]) if previous is not None else None)
    with c[2]:
        prem_stability, prem_vol = growth_stability(monthly["Premium_MoM_%"])
        kpi_card("Premium Stability", prem_stability)
    with c[3]:
        pol_stability, pol_vol = growth_stability(monthly["Policies_MoM_%"])
        kpi_card("Policy Stability", pol_stability)
    with c[4]:
        corr = monthly["Premium"].corr(monthly["Policies"])
        kpi_card("Premium–Policy Correlation", "—" if pd.isna(corr) else f"{corr:.2f}")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            line_chart(monthly, "Date", "Premium", "Premium Over Time"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            line_chart(monthly, "Date", "Policies", "Policies Over Time"),
            use_container_width=True,
        )

    growth = monthly[[
        "Date", "Premium_MoM_%", "Policies_MoM_%",
        "Premium_YoY_%", "Policies_YoY_%"
    ]].copy()

    c3, c4 = st.columns(2)
    with c3:
        fig = px.line(
            growth, x="Date", y=["Premium_MoM_%", "Policies_MoM_%"],
            title="Month-over-Month Growth",
            markers=True,
            color_discrete_sequence=[COLORS["navy"], COLORS["gold"]],
        )
        fig.add_hline(y=0, line_dash="dot")
        st.plotly_chart(base_layout(fig), use_container_width=True)

    with c4:
        fig = px.line(
            growth, x="Date", y=["Premium_YoY_%", "Policies_YoY_%"],
            title="Year-over-Year Growth",
            markers=True,
            color_discrete_sequence=[COLORS["navy"], COLORS["gold"]],
        )
        fig.add_hline(y=0, line_dash="dot")
        st.plotly_chart(base_layout(fig), use_container_width=True)

    st.markdown("### Premium vs Policy Movement")
    movement = monthly[["Date", "Premium", "Policies"]].copy()
    movement["Premium_Index"] = movement["Premium"] / movement["Premium"].iloc[0] * 100
    movement["Policies_Index"] = movement["Policies"] / movement["Policies"].iloc[0] * 100

    fig = px.line(
        movement,
        x="Date",
        y=["Premium_Index", "Policies_Index"],
        title="Indexed Movement (First Period = 100)",
        markers=True,
        color_discrete_sequence=[COLORS["navy"], COLORS["gold"]],
    )
    st.plotly_chart(base_layout(fig), use_container_width=True)

    corr = monthly["Premium"].corr(monthly["Policies"])
    insight_box(
        "Relationship",
        f"Premium and policies show a {correlation_label(corr)} relationship (correlation = {corr:.2f})"
        if not pd.isna(corr)
        else "Correlation could not be calculated for the current selection.",
    )

    st.markdown("### Monthly Analytical Table")
    display = monthly.copy()
    for col in display.columns:
        if col != "Date":
            display[col] = display[col].round(2)
    st.dataframe(display, use_container_width=True, height=390)
    download_csv("Download historical analytics CSV", display, "historical_analytics.csv")


# =============================================================================
# INSURER / COMPANY ANALYSIS
# =============================================================================

def insurer_page(df):
    hero(
        "Insurer / Company Analysis",
        "Compare insurer scale, market share, growth contribution and consistency over the selected period.",
        "Insurer Intelligence",
    )

    if df.empty or "Company" not in df:
        st.warning("Company-level fields are not available.")
        return

    company_month = (
        df.groupby(["Date", "Company"], as_index=False)
        .agg(
            Premium=("Premium_Current_Month", "sum"),
            Policies=("Policies_Current_Month", "sum"),
        )
    )

    latest_date = company_month["Date"].max()
    latest = company_month[company_month["Date"] == latest_date].copy()
    total_latest = latest["Premium"].sum()
    latest["Market_Share_%"] = latest["Premium"] / total_latest * 100 if total_latest else np.nan

    rankings = latest.sort_values("Premium", ascending=False).copy()

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            rankings.head(15),
            x="Premium",
            y="Company",
            orientation="h",
            title=f"Top Insurers by Premium — {latest_date:%b %Y}",
            color="Premium",
            color_continuous_scale=[COLORS["navy"], COLORS["gold"]],
        )
        st.plotly_chart(base_layout(fig), use_container_width=True)

    with c2:
        fig = px.bar(
            rankings.head(15),
            x="Policies",
            y="Company",
            orientation="h",
            title=f"Top Insurers by Policies — {latest_date:%b %Y}",
            color="Policies",
            color_continuous_scale=[COLORS["blue"], COLORS["gold"]],
        )
        st.plotly_chart(base_layout(fig), use_container_width=True)

    st.markdown("### Market Share")
    top_n = 8
    share = rankings.head(top_n)[["Company", "Premium"]].copy()
    other_premium = rankings.iloc[top_n:]["Premium"].sum()
    if other_premium > 0:
        share = pd.concat(
            [share, pd.DataFrame([{"Company": "Other Insurers", "Premium": other_premium}])],
            ignore_index=True,
        )
    fig = px.pie(
        share,
        names="Company",
        values="Premium",
        title="Latest-Month Premium Market Share",
        hole=.55,
        color_discrete_sequence=PALETTE,
    )
    st.plotly_chart(donut_layout(fig, height=460), use_container_width=True)

    st.markdown("### Growth Comparison")

    pivot = company_month.pivot_table(
        index="Date", columns="Company", values="Premium", aggfunc="sum"
    ).sort_index()

    growth_rows = []
    for company in pivot.columns:
        s = pivot[company].dropna()
        if len(s) >= 13:
            yoy = s.pct_change(12).iloc[-1] * 100
        elif len(s) >= 2:
            yoy = s.pct_change().iloc[-1] * 100
        else:
            yoy = np.nan

        stability, vol = growth_stability(s.pct_change() * 100)
        growth_rows.append({
            "Company": company,
            "Latest Premium": s.iloc[-1] if len(s) else np.nan,
            "Growth %": yoy,
            "Growth Volatility": vol,
            "Consistency": stability,
        })

    growth_df = pd.DataFrame(growth_rows).sort_values("Growth %", ascending=False)

    c3, c4 = st.columns(2)
    with c3:
        fig = px.bar(
            growth_df.head(15),
            x="Growth %",
            y="Company",
            orientation="h",
            title="Fastest-Growing Insurers",
            color="Growth %",
            color_continuous_scale=[COLORS["red"], COLORS["gold"], COLORS["green"]],
        )
        fig.add_vline(x=0, line_dash="dot")
        st.plotly_chart(base_layout(fig), use_container_width=True)

    with c4:
        fig = px.bar(
            growth_df.sort_values("Growth Volatility", ascending=True).head(15),
            x="Growth Volatility",
            y="Company",
            orientation="h",
            title="Most Consistent Insurers",
            color="Growth Volatility",
            color_continuous_scale=[COLORS["green"], COLORS["gold"], COLORS["red"]],
        )
        st.plotly_chart(base_layout(fig), use_container_width=True)

    selected_company = st.selectbox(
        "Inspect insurer trend",
        options=["All insurers"] + sorted(company_month["Company"].unique().tolist()),
    )

    trend = company_month if selected_company == "All insurers" else company_month[
        company_month["Company"] == selected_company
    ]

    if selected_company == "All insurers":
        trend_plot = trend.groupby("Date", as_index=False)["Premium"].sum()
        fig = px.line(trend_plot, x="Date", y="Premium", title="Industry Premium Trend")
    else:
        fig = px.line(
            trend, x="Date", y="Premium",
            title=f"{selected_company} Premium Trend",
            markers=True,
        )
    st.plotly_chart(base_layout(fig), use_container_width=True)

    st.markdown("### Insurer Ranking Table")
    show = rankings.merge(
        growth_df[["Company", "Growth %", "Growth Volatility", "Consistency"]],
        on="Company", how="left"
    )
    st.dataframe(show.round(2), use_container_width=True, height=420)
    download_csv("Download insurer analysis", show, "insurer_analysis.csv")


# =============================================================================
# CATEGORY / BUSINESS MIX
# =============================================================================

def category_page(df):
    hero(
        "Category / Business Mix",
        "See how business categories contribute to premium and policy volume, and how the mix changes over time.",
        "Business Mix",
    )

    if df.empty or "Particulars" not in df:
        st.warning("Category / Particular fields are not available.")
        return

    cat = (
        df.groupby(["Date", "Particulars"], as_index=False)
        .agg(
            Premium=("Premium_Current_Month", "sum"),
            Policies=("Policies_Current_Month", "sum"),
        )
    )

    latest_date = cat["Date"].max()
    latest = cat[cat["Date"] == latest_date].copy()
    total_premium = latest["Premium"].sum()
    total_policies = latest["Policies"].sum()

    latest["Premium_Share_%"] = latest["Premium"] / total_premium * 100 if total_premium else np.nan
    latest["Policy_Share_%"] = latest["Policies"] / total_policies * 100 if total_policies else np.nan

    # Roll-up rows ("Total", "Grand Total", "Private Total") double-count the
    # granular categories beneath them. Excluding them from the mix pies
    # keeps slices to genuine, non-overlapping business categories that sum
    # to ~100%, instead of one dominant "Total" slice crowding out the rest.
    AGGREGATE_LABELS = {"total", "grand total", "private total"}
    mix = latest[~latest["Particulars"].astype(str).str.strip().str.lower().isin(AGGREGATE_LABELS)]
    if mix.empty:
        mix = latest

    c1, c2 = st.columns(2)
    with c1:
        fig = px.pie(
            mix,
            names="Particulars",
            values="Premium",
            title=f"Premium Mix — {latest_date:%b %Y}",
            hole=.5,
            color_discrete_sequence=PALETTE,
        )
        st.plotly_chart(donut_layout(fig, height=440), use_container_width=True)

    with c2:
        fig = px.pie(
            mix,
            names="Particulars",
            values="Policies",
            title=f"Policy Mix — {latest_date:%b %Y}",
            hole=.5,
            color_discrete_sequence=PALETTE,
        )
        st.plotly_chart(donut_layout(fig, height=440), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig = px.line(
            cat, x="Date", y="Premium", color="Particulars",
            title="Category Premium Trend",
            color_discrete_sequence=PALETTE,
        )
        st.plotly_chart(base_layout(fig), use_container_width=True)

    with c4:
        fig = px.line(
            cat, x="Date", y="Policies", color="Particulars",
            title="Category Policy Trend",
            color_discrete_sequence=PALETTE,
        )
        st.plotly_chart(base_layout(fig), use_container_width=True)

    st.markdown("### Latest-Month Business Mix")
    st.dataframe(
        latest.sort_values("Premium", ascending=False).round(2),
        use_container_width=True,
    )
    download_csv("Download category analysis", latest, "category_business_mix.csv")


# =============================================================================
# SEASONALITY
# =============================================================================

def seasonality_page(df):
    hero(
        "Seasonality Analysis",
        "Identify strong and weak calendar months using historical average premium and policy performance.",
        "Seasonality",
    )

    monthly = aggregate_monthly(df)
    if monthly.empty:
        return

    monthly["Calendar_Month"] = monthly["Date"].dt.month
    monthly["Month"] = monthly["Date"].dt.strftime("%b")

    season = (
        monthly.groupby(["Calendar_Month", "Month"], as_index=False)
        .agg(
            Avg_Premium=("Premium", "mean"),
            Avg_Policies=("Policies", "mean"),
            Premium_Median=("Premium", "median"),
            Policies_Median=("Policies", "median"),
        )
        .sort_values("Calendar_Month")
    )

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            season,
            x="Month", y="Avg_Premium",
            title="Average Premium by Calendar Month",
            color="Avg_Premium",
            color_continuous_scale=[COLORS["navy"], COLORS["gold"]],
        )
        st.plotly_chart(base_layout(fig), use_container_width=True)

    with c2:
        fig = px.bar(
            season,
            x="Month", y="Avg_Policies",
            title="Average Policies by Calendar Month",
            color="Avg_Policies",
            color_continuous_scale=[COLORS["blue"], COLORS["gold"]],
        )
        st.plotly_chart(base_layout(fig), use_container_width=True)

    best_prem = season.loc[season["Avg_Premium"].idxmax()]
    worst_prem = season.loc[season["Avg_Premium"].idxmin()]
    best_pol = season.loc[season["Avg_Policies"].idxmax()]
    worst_pol = season.loc[season["Avg_Policies"].idxmin()]

    c = st.columns(4)
    with c[0]:
        kpi_card("Strongest Premium Month", best_prem["Month"])
    with c[1]:
        kpi_card("Weakest Premium Month", worst_prem["Month"])
    with c[2]:
        kpi_card("Strongest Policy Month", best_pol["Month"])
    with c[3]:
        kpi_card("Weakest Policy Month", worst_pol["Month"])

    insight_box(
        "Seasonality readout",
        f"Premium is historically strongest in {best_prem['Month']} and weakest in {worst_prem['Month']}. "
        f"Policies are strongest in {best_pol['Month']} and weakest in {worst_pol['Month']}.",
    )

    st.dataframe(season.round(2), use_container_width=True)
    download_csv("Download seasonality table", season, "seasonality_analysis.csv")


# =============================================================================
# MODEL COMPARISON
# =============================================================================

def metric_column(df, names):
    return find_col(df, names)


def standardize_metric_table(df, source):
    if df.empty:
        return pd.DataFrame()

    x = normalize_columns(df)

    model_col = find_col(x, ["model", "model_name", "algorithm", "estimator"])
    target_col = find_col(x, ["target", "variable", "output"])

    mae_col = find_col(x, ["validation_mae", "mae", "test_mae"])
    rmse_col = find_col(x, ["validation_rmse", "rmse", "test_rmse"])
    wape_col = find_col(x, ["validation_wape", "wape", "test_wape"])
    bias_col = find_col(x, ["validation_bias", "bias", "test_bias"])
    mape_col = find_col(x, ["validation_mape", "mape", "test_mape"])

    if not any([mae_col, rmse_col, wape_col, bias_col, mape_col]):
        return pd.DataFrame()

    out = pd.DataFrame()
    out["Model"] = x[model_col].astype(str) if model_col else source.stem
    out["Target"] = x[target_col].astype(str) if target_col else "Unknown"

    for name, col in [
        ("MAE", mae_col),
        ("RMSE", rmse_col),
        ("WAPE", wape_col),
        ("Bias", bias_col),
        ("MAPE", mape_col),
    ]:
        out[name] = pd.to_numeric(x[col], errors="coerce") if col else np.nan

    out["Source"] = source.name
    return out


def best_model_name(model_tables):
    """Name of the model actually shipped with this project (the tuned
    family, since final_premium_random_forest_tuned.pkl and
    final_policies_xgboost_tuned.pkl are the only two saved model files).
    Falls back to comparing every saved row only if no "Tuned" rows exist,
    so this never silently breaks if the evaluation file's naming changes."""
    standardized = []
    for p, df in model_tables:
        t = standardize_metric_table(df, p)
        if not t.empty:
            standardized.append(t)

    if not standardized:
        return None

    all_metrics = pd.concat(standardized, ignore_index=True)

    tuned = all_metrics[all_metrics["Model"].astype(str).str.contains("tuned", case=False, na=False)]
    pool = tuned if not tuned.empty else all_metrics

    if pool["WAPE"].notna().any():
        row = pool.loc[pool["WAPE"].idxmin()]
        return str(row["Model"])
    if pool["RMSE"].notna().any():
        row = pool.loc[pool["RMSE"].idxmin()]
        return str(row["Model"])
    if pool["MAE"].notna().any():
        row = pool.loc[pool["MAE"].idxmin()]
        return str(row["Model"])
    return None


def best_model_rows_by_target(model_tables):
    """Best saved (tuned-family) evaluation row per target ("Premium" and
    "Policies" separately), instead of one row collapsed across both. Falls
    back to comparing every saved row for a target only if that target has
    no "Tuned" rows. Returns {target: pandas.Series or None}."""
    standardized = []
    for p, df in model_tables:
        t = standardize_metric_table(df, p)
        if not t.empty:
            standardized.append(t)

    if not standardized:
        return {}

    all_metrics = pd.concat(standardized, ignore_index=True)
    result = {}

    for target, g in all_metrics.groupby("Target"):
        tuned = g[g["Model"].astype(str).str.contains("tuned", case=False, na=False)]
        pool = tuned if not tuned.empty else g

        if pool["WAPE"].notna().any():
            result[target] = pool.loc[pool["WAPE"].idxmin()]
        elif pool["RMSE"].notna().any():
            result[target] = pool.loc[pool["RMSE"].idxmin()]
        elif pool["MAE"].notna().any():
            result[target] = pool.loc[pool["MAE"].idxmin()]
        else:
            result[target] = None

    return result


def model_comparison_page(model_tables, config):
    hero(
        "Model Comparison & Evaluation",
        "Compare saved baseline, ML and time-series results using the metrics already produced by the modelling workflow.",
        "Model Governance",
    )

    standardized = []
    for p, df in model_tables:
        t = standardize_metric_table(df, p)
        if not t.empty:
            standardized.append(t)

    if not standardized:
        st.warning(
            "No saved model-comparison CSV with recognizable MAE, RMSE, WAPE, MAPE or Bias columns was found."
        )
        return

    metrics = pd.concat(standardized, ignore_index=True)
    metrics = metrics.drop_duplicates()

    # Normalize percentage-looking WAPE/MAPE values for readable display only.
    for c in ["MAE", "RMSE", "WAPE", "MAPE", "Bias"]:
        if c in metrics:
            metrics[c] = pd.to_numeric(metrics[c], errors="coerce")

    best_rows = best_model_rows_by_target(model_tables)
    best_premium = best_rows.get("Premium")
    best_policies = best_rows.get("Policies")

    cols = st.columns(5)
    with cols[0]:
        kpi_card("Best Model — Premium", str(best_premium["Model"]) if best_premium is not None else "Not identified")
    with cols[1]:
        kpi_card("Best Model — Policies", str(best_policies["Model"]) if best_policies is not None else "Not identified")
    with cols[2]:
        kpi_card("Compared Models", fmt_num(metrics["Model"].nunique()))
    with cols[3]:
        kpi_card("Targets", fmt_num(metrics["Target"].nunique()))
    with cols[4]:
        available = [m for m in ["MAE", "RMSE", "WAPE", "MAPE", "Bias"] if metrics[m].notna().any()]
        kpi_card("Metrics Available", ", ".join(available) if available else "—")

    st.markdown("### Saved Evaluation Results")
    st.dataframe(metrics.round(4), use_container_width=True, height=420)

    metric_specs = [
        ("WAPE", "Lower is better"),
        ("MAE", "Lower is better"),
        ("RMSE", "Lower is better"),
        ("MAPE", "Lower is better"),
        ("Bias", "Closer to zero is better"),
    ]

    for metric, note in metric_specs:
        if metric not in metrics or not metrics[metric].notna().any():
            continue

        fig = px.bar(
            metrics.sort_values(metric),
            x="Model",
            y=metric,
            color="Target",
            barmode="group",
            title=f"{metric} — {note}",
            color_discrete_sequence=PALETTE,
        )
        st.plotly_chart(base_layout(fig), use_container_width=True)

    if config:
        st.markdown("### Production Configuration")
        st.json(config)

    download_csv("Download model comparison", metrics, "model_comparison_dashboard.csv")


# =============================================================================
# BACKTESTING / ACTUAL VS PREDICTED
# =============================================================================

@st.cache_data(show_spinner=False)
def compute_live_backtest(master_df, premium_path_str, policies_path_str, feature_names, horizon_months=12):
    """
    Cache-friendly wrapper around backtest_engine.generate_backtest_table.
    Model objects themselves are not hashable cache keys, so this loads the
    already-saved model files fresh (paths as strings are hashable) and
    only re-runs when the underlying data/paths/feature list change.
    Read-only inference only — no training happens here.
    """
    import joblib

    premium_model = None
    policies_model = None

    try:
        if premium_path_str:
            premium_model = joblib.load(premium_path_str)
    except Exception:
        premium_model = None

    try:
        if policies_path_str:
            policies_model = joblib.load(policies_path_str)
    except Exception:
        policies_model = None

    if premium_model is None and policies_model is None:
        return pd.DataFrame()

    return generate_backtest_table(
        master_df, premium_model, policies_model, list(feature_names), horizon_months=horizon_months
    )


def standardize_backtest(df):
    if df.empty:
        return pd.DataFrame()

    x = normalize_columns(df)

    date_col = find_col(x, ["date", "month", "prediction_date"])
    model_col = find_col(x, ["model", "model_name", "estimator"])
    target_col = find_col(x, ["target", "variable"])
    actual_col = find_col(x, ["actual", "actual_value", "y_true", "observed"])
    pred_col = find_col(x, ["predicted", "prediction", "predicted_value", "y_pred", "forecast"])

    if not actual_col or not pred_col:
        return pd.DataFrame()

    out = pd.DataFrame({
        "Date": pd.to_datetime(x[date_col], errors="coerce") if date_col else pd.NaT,
        "Actual": pd.to_numeric(x[actual_col], errors="coerce"),
        "Predicted": pd.to_numeric(x[pred_col], errors="coerce"),
        "Model": x[model_col].astype(str) if model_col else "Saved Model",
        "Target": x[target_col].astype(str) if target_col else "Unknown",
    })

    out["Error"] = out["Predicted"] - out["Actual"]
    out["Absolute_Error"] = out["Error"].abs()
    out = out.dropna(subset=["Actual", "Predicted"])

    return out


def backtesting_page(files, master_df=None, premium_path=None, policies_path=None, config=None, model_tables=None):
    hero(
        "Actual vs Predicted / Backtesting",
        "Inspect saved historical test-period predictions and quantify how closely the models reproduce observed values.",
        "Model Validation",
    )

    # --------------------------------------------------------------------
    # Official test-split metrics (data/model_test_comparison.csv). These
    # were produced by the original training pipeline using the exact
    # preprocessing the models were trained on, so they are always shown
    # here as the trustworthy validation numbers, regardless of whether a
    # per-row backtest table is available below.
    # --------------------------------------------------------------------
    official_metrics = pd.DataFrame()
    if model_tables:
        standardized_metrics = []
        for p, df in model_tables:
            t = standardize_metric_table(df, p)
            if not t.empty:
                standardized_metrics.append(t)
        if standardized_metrics:
            official_metrics = pd.concat(standardized_metrics, ignore_index=True).drop_duplicates()

    if not official_metrics.empty:
        st.markdown("### Official Test-Split Performance")
        st.caption(
            "From the saved model-evaluation file, computed by the original training pipeline "
            "(the same run that produced the saved models) — this is the trustworthy validation source."
        )
        tuned = official_metrics[official_metrics["Model"].astype(str).str.contains("Tuned", case=False, na=False)]
        show_metrics = tuned if not tuned.empty else official_metrics
        c = st.columns(min(4, max(1, len(show_metrics))))
        for i, (_, row) in enumerate(show_metrics.iterrows()):
            if i >= len(c):
                break
            with c[i]:
                value = f"{fmt_num(row['MAE'])} MAE"
                if pd.notna(row.get("WAPE")):
                    value += f" · {row['WAPE']:.1f}% WAPE"
                kpi_card(f"{row['Target']} — {row['Model']}", value)
        st.dataframe(official_metrics.round(4), use_container_width=True)
        st.markdown("---")

    tables = find_backtest_tables(files)
    standardized = []

    for p, df in tables:
        x = standardize_backtest(df)
        if not x.empty:
            x["Source"] = p.name
            standardized.append(x)

    if standardized:
        bt = pd.concat(standardized, ignore_index=True)
    else:
        # No saved backtest file shipped with the project. Reconstruct one by
        # running the already-trained, already-saved models over the most
        # recent 12 months of history (read-only inference — the models are
        # not retrained). This uses the same feature-engineering approach
        # already used elsewhere in this project to build the saved forecast.
        feature_names = list((config or {}).get("feature_columns", []))
        bt = pd.DataFrame()

        if master_df is not None and not master_df.empty and feature_names and (premium_path or policies_path):
            with st.spinner("Preparing Actual vs Predicted results..."):
                bt = compute_live_backtest(
                    master_df,
                    str(premium_path) if premium_path else None,
                    str(policies_path) if policies_path else None,
                    tuple(feature_names),
                    horizon_months=12,
                )
            if not bt.empty:
                bt["Source"] = "Computed live from saved models (read-only inference)"

        if bt.empty:
            insight_box(
                "Backtesting",
                "Detailed Actual vs Predicted results aren't available for the current data/model "
                "configuration yet — check back once historical data and saved models are in sync.",
            )
            return

        # Sanity check: a tree model trained on scaled/normalized features
        # produces wildly inflated, near-constant predictions when it's fed
        # raw unscaled feature values at inference time. This project ships
        # the trained models but not the original feature scaler, so detect
        # that failure mode explicitly instead of presenting garbage numbers
        # as if they were validated.
        unreliable_targets = []
        for tgt, g in bt.groupby("Target"):
            med_actual, med_pred = g["Actual"].median(), g["Predicted"].median()
            if med_actual and med_actual > 0 and (med_pred / med_actual > 5 or med_pred / med_actual < 0.2):
                unreliable_targets.append(tgt)

        if unreliable_targets:
            status(
                f"{', '.join(unreliable_targets)} predictions in this live reconstruction land far outside "
                "the actual historical range — a sign the saved models expect a feature-scaling step that "
                "wasn't shipped with this project. See 'Official Test-Split Performance' above for the "
                "trustworthy validation numbers instead.",
                "bad",
            )
            with st.expander("Show the live reconstruction anyway (unverified — not recommended)"):
                _render_backtest_results(bt)
            return

    _render_backtest_results(bt)


def _render_backtest_results(bt):
    targets = sorted(bt["Target"].dropna().unique())
    models = sorted(bt["Model"].dropna().unique())

    target_options = ["All"] + targets
    # Default to a single target (not "All") so the chart below never sums
    # Premium (rupees) and Policies (counts) together.
    default_target_index = 1 if len(target_options) > 1 else 0

    c1, c2 = st.columns(2)
    with c1:
        target = st.selectbox("Target", target_options, index=default_target_index)
    with c2:
        model = st.selectbox("Model", ["All"] + models)

    view = bt.copy()
    if target != "All":
        view = view[view["Target"] == target]
    if model != "All":
        view = view[view["Model"] == model]

    mae = view["Absolute_Error"].mean()
    rmse = np.sqrt(np.mean(view["Error"] ** 2))
    bias = view["Error"].mean()

    c = st.columns(4)
    with c[0]:
        kpi_card("Backtest Rows", fmt_num(len(view)))
    with c[1]:
        kpi_card("MAE", fmt_num(mae))
    with c[2]:
        kpi_card("RMSE", fmt_num(rmse))
    with c[3]:
        kpi_card("Bias", fmt_num(bias))

    if "Date" in view and view["Date"].notna().any():
        view = view.sort_values("Date")

        if target == "All":
            st.info(
                "Pick a single Target (Premium or Policies) above to see the "
                "monthly Actual vs Predicted trend line — Premium (₹) and "
                "Policies (count) can't be summed on one chart."
            )
        else:
            # view is one row per Company x Category x Month at this grain.
            # Aggregate to one row per month so the line chart reads as a
            # simple two-line comparison instead of hundreds of overlapping
            # points per date.
            monthly = view.groupby("Date", as_index=False)[["Actual", "Predicted"]].sum()
            monthly["Error"] = monthly["Predicted"] - monthly["Actual"]

            fig = px.line(
                monthly,
                x="Date",
                y=["Actual", "Predicted"],
                color_discrete_sequence=[COLORS["navy"], COLORS["gold"]],
                title=f"Actual vs Predicted — Monthly Total {target}",
                markers=True,
            )
            st.plotly_chart(base_layout(fig), use_container_width=True)

            fig2 = px.bar(
                monthly,
                x="Date",
                y="Error",
                title="Prediction Error Over Time (Monthly Total)",
                color="Error",
                color_continuous_scale=[COLORS["red"], "#FFFFFF", COLORS["green"]],
            )
            fig2.add_hline(y=0, line_dash="dot")
            st.plotly_chart(base_layout(fig2), use_container_width=True)

        # Self-explanatory regardless of target/model filter: every dot is one
        # Company x Category x Month prediction. Dots on the diagonal are
        # exact; the further above/below, the bigger the miss.
        lo = float(min(view["Actual"].min(), view["Predicted"].min()))
        hi = float(max(view["Actual"].max(), view["Predicted"].max()))
        fig3 = px.scatter(
            view,
            x="Actual",
            y="Predicted",
            color="Target" if target == "All" else None,
            opacity=0.5,
            title="Predicted vs Actual (each dot = one Company x Category x Month; closer to the dotted line = better)",
        )
        fig3.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color=COLORS["navy"], dash="dot"))
        st.plotly_chart(base_layout(fig3), use_container_width=True)

    st.dataframe(view.round(4), use_container_width=True, height=400)
    download_csv("Download backtesting results", view, "backtesting_results.csv")


# =============================================================================
# FORECAST
# =============================================================================

def forecast_page(forecast_df, premium_model, policies_model, premium_path, policies_path, config):
    hero(
        "Future Forecast",
        "Six-month production outlook from the saved tuned Random Forest Premium model and tuned XGBoost Policy model.",
        "Production Forecast",
    )

    if premium_path:
        status("Premium model file found", "ok")
    else:
        status("Premium model file not found", "warn")

    if policies_path:
        status("Policy model file found", "ok")
    else:
        status("Policy model file not found", "warn")

    if forecast_df.empty:
        st.warning(
            "No saved six-month forecast output was found. This dashboard intentionally does not retrain or generate a replacement forecast."
        )
        return

    detail = forecast_df.copy().sort_values("Date")

    # detailed_forecast.csv has one row per Company x Category per month.
    # Charts and KPIs need one row per month, so aggregate to a monthly
    # total first. (This is the fix: previously the charts below plotted
    # every Company x Category row against Date directly, which is why the
    # indexed chart showed a 0-4 axis instead of a clean ~100 line.)
    f = detail.groupby("Date", as_index=False)[["Premium", "Policies"]].sum().sort_values("Date")
    f["Premium_MoM_%"] = f["Premium"].pct_change() * 100
    f["Policies_MoM_%"] = f["Policies"].pct_change() * 100

    c = st.columns(5)
    with c[0]:
        kpi_card("Forecast Start", f["Date"].min().strftime("%b %Y"))
    with c[1]:
        kpi_card("Forecast End", f["Date"].max().strftime("%b %Y"))
    with c[2]:
        kpi_card("6-Month Premium", fmt_num(f["Premium"].sum()))
    with c[3]:
        kpi_card("6-Month Policies", fmt_num(f["Policies"].sum()))
    with c[4]:
        kpi_card("Premium Direction", direction_label(f["Premium"]))

    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(
            f, x="Date", y="Premium",
            title="Premium Forecast — Next 6 Months",
            markers=True,
        )
        fig.update_traces(line=dict(color=COLORS["navy"], width=3))
        st.plotly_chart(base_layout(fig), use_container_width=True)

    with c2:
        fig = px.line(
            f, x="Date", y="Policies",
            title="Policy Forecast — Next 6 Months",
            markers=True,
        )
        fig.update_traces(line=dict(color=COLORS["gold"], width=3))
        st.plotly_chart(base_layout(fig), use_container_width=True)

    # Combined normalized forecast makes direction comparable even though units differ.
    normalized = pd.DataFrame({
        "Date": f["Date"],
        "Premium Index": f["Premium"] / f["Premium"].iloc[0] * 100,
        "Policies Index": f["Policies"] / f["Policies"].iloc[0] * 100,
    })

    fig = px.line(
        normalized,
        x="Date",
        y=["Premium Index", "Policies Index"],
        title="Forecast Direction — Indexed to First Forecast Month = 100",
        markers=True,
        color_discrete_sequence=[COLORS["navy"], COLORS["gold"]],
    )
    st.plotly_chart(base_layout(fig), use_container_width=True)

    # Uncertainty is shown only when existing output columns provide it.
    uncertainty_candidates = [
        c for c in forecast_df.columns
        if any(k in str(c).lower() for k in ["lower", "upper", "interval", "std", "uncertainty", "confidence"])
    ]

    if uncertainty_candidates:
        st.markdown("### Saved Forecast Uncertainty Information")
        st.dataframe(f[["Date"] + [c for c in uncertainty_candidates if c in f.columns]], use_container_width=True)
    else:
        insight_box(
            "Uncertainty",
            "The discovered forecast output does not contain explicit lower/upper bounds, standard deviation or confidence-interval columns. "
            "No synthetic confidence interval is added by the dashboard.",
        )

    # -------------------------------------------------------------------
    # Company-wise forecast breakdown
    # The saved forecast detail (`detail`) is one row per Company x
    # Category per month, so it already carries insurer-level granularity
    # — no separate file is needed as long as that Company column exists.
    # -------------------------------------------------------------------
    st.markdown("### Company-wise Forecast Outlook")

    if "Company" in detail.columns and detail["Company"].notna().any():
        insight_box(
            "How to read this",
            "The same six-month outlook broken down by insurer, so a company employee "
            "can see at a glance which insurers are expected to drive premium and policy "
            "growth over the next six months — useful for account prioritization, "
            "budget conversations and monitoring competitor momentum.",
        )

        company_forecast = (
            detail.groupby("Company", as_index=False)[["Premium", "Policies"]]
            .sum()
            .sort_values("Premium", ascending=False)
            .reset_index(drop=True)
        )
        total_forecast_premium = company_forecast["Premium"].sum()
        company_forecast["Forecast_Share_%"] = (
            company_forecast["Premium"] / total_forecast_premium * 100
            if total_forecast_premium else np.nan
        )

        top_row = company_forecast.iloc[0] if not company_forecast.empty else None

        cc = st.columns(4)
        with cc[0]:
            kpi_card("Companies In Forecast", f"{company_forecast['Company'].nunique():,}")
        with cc[1]:
            kpi_card("Leading Company", top_row["Company"] if top_row is not None else "—")
        with cc[2]:
            kpi_card("Leading Company — 6M Premium", fmt_num(top_row["Premium"]) if top_row is not None else "—")
        with cc[3]:
            kpi_card("Leading Company — Forecast Share", fmt_pct(top_row["Forecast_Share_%"]) if top_row is not None else "—")

        cw1, cw2 = st.columns(2)
        with cw1:
            fig = px.bar(
                company_forecast.head(15).sort_values("Premium"),
                x="Premium",
                y="Company",
                orientation="h",
                title="Top Companies — Total 6-Month Forecast Premium",
                color="Premium",
                color_continuous_scale=[COLORS["navy"], COLORS["gold"]],
            )
            st.plotly_chart(base_layout(fig), use_container_width=True)

        with cw2:
            fig = px.bar(
                company_forecast.sort_values("Policies", ascending=False).head(15).sort_values("Policies"),
                x="Policies",
                y="Company",
                orientation="h",
                title="Top Companies — Total 6-Month Forecast Policies",
                color="Policies",
                color_continuous_scale=[COLORS["blue"], COLORS["gold"]],
            )
            st.plotly_chart(base_layout(fig), use_container_width=True)

        st.markdown("### Forecasted Market Share by Company")
        top_n = 8
        share = company_forecast.head(top_n)[["Company", "Premium"]].copy()
        other_premium = company_forecast.iloc[top_n:]["Premium"].sum()
        if other_premium > 0:
            share = pd.concat(
                [share, pd.DataFrame([{"Company": "Other Companies", "Premium": other_premium}])],
                ignore_index=True,
            )
        fig = px.pie(
            share,
            names="Company",
            values="Premium",
            title="Share of Forecasted 6-Month Premium by Company",
            hole=.55,
            color_discrete_sequence=PALETTE,
        )
        st.plotly_chart(donut_layout(fig, height=460), use_container_width=True)

        st.markdown("### Company-wise Monthly Forecast Trend")
        default_companies = company_forecast["Company"].head(5).tolist()
        chosen_companies = st.multiselect(
            "Companies to plot (defaults to the top 5 by forecast premium)",
            options=company_forecast["Company"].tolist(),
            default=default_companies,
        )

        if chosen_companies:
            trend = detail[detail["Company"].isin(chosen_companies)]
            trend_monthly = (
                trend.groupby(["Date", "Company"], as_index=False)[["Premium", "Policies"]]
                .sum()
                .sort_values("Date")
            )

            ct1, ct2 = st.columns(2)
            with ct1:
                fig = px.line(
                    trend_monthly,
                    x="Date", y="Premium", color="Company",
                    title="Forecasted Premium by Company — Month by Month",
                    markers=True,
                    color_discrete_sequence=PALETTE,
                )
                st.plotly_chart(base_layout(fig), use_container_width=True)
            with ct2:
                fig = px.line(
                    trend_monthly,
                    x="Date", y="Policies", color="Company",
                    title="Forecasted Policies by Company — Month by Month",
                    markers=True,
                    color_discrete_sequence=PALETTE,
                )
                st.plotly_chart(base_layout(fig), use_container_width=True)
        else:
            st.info("Select at least one company above to see its month-by-month forecast trend.")

        st.markdown("### Company Forecast Summary Table")
        summary_table = company_forecast.rename(columns={
            "Premium": "Total Forecast Premium",
            "Policies": "Total Forecast Policies",
        }).round(2)
        st.dataframe(summary_table, use_container_width=True, height=420)
        download_csv("Download company-wise forecast", summary_table, "company_wise_forecast.csv")
    else:
        insight_box(
            "Company-wise forecast unavailable",
            "The discovered forecast file does not carry a Company / insurer column, so a "
            "company-wise breakdown cannot be shown here. Re-export the six-month forecast "
            "with one row per Company (and, ideally, per Category) per month — the same "
            "detailed file already used in the 'Company / Category level detail' section below "
            "— and this section will populate automatically. No other new file type is required.",
        )

    st.markdown("### Forecast Table (Monthly Total)")
    st.dataframe(f.round(2), use_container_width=True)
    download_csv("Download forecast CSV", f, "six_month_forecast_dashboard.csv")

    with st.expander("Company / Category level detail"):
        st.dataframe(detail.round(2), use_container_width=True, height=400)
        download_csv("Download detailed forecast CSV", detail, "six_month_forecast_detail.csv")

    # Forecast safety checks, read-only.
    st.markdown("### Forecast Health Checks")
    checks = []

    checks.append(("No negative Premium forecasts", bool((f["Premium"] >= 0).all())))
    checks.append(("No negative Policy forecasts", bool((f["Policies"] >= 0).all())))
    checks.append(("No missing Premium values", bool(f["Premium"].notna().all())))
    checks.append(("No missing Policy values", bool(f["Policies"].notna().all())))
    checks.append(("Six or fewer forecast months", bool(len(f) <= 6)))

    for label, ok in checks:
        status(("✓ " if ok else "⚠ ") + label, "ok" if ok else "warn")

    if config:
        with st.expander("Saved production model configuration"):
            st.json(config)


# =============================================================================
# AUTOMATIC BUSINESS INSIGHTS
# =============================================================================

def generate_business_insights(df, forecast_df=None, compact=False):
    if df.empty:
        st.info("No data available for automatic insights.")
        return

    monthly = aggregate_monthly(df)
    if len(monthly) < 2:
        st.info("More than one month is required for trend insights.")
        return

    premium_direction = direction_label(monthly["Premium"])
    policy_direction = direction_label(monthly["Policies"])

    prem_yoy = monthly["Premium_YoY_%"].dropna()
    pol_yoy = monthly["Policies_YoY_%"].dropna()

    prem_growth_direction = direction_label(prem_yoy) if len(prem_yoy) >= 3 else "Insufficient history"
    pol_growth_direction = direction_label(pol_yoy) if len(pol_yoy) >= 3 else "Insufficient history"

    corr = monthly["Premium"].corr(monthly["Policies"])

    latest_prem_yoy = prem_yoy.iloc[-1] if len(prem_yoy) else np.nan
    latest_pol_yoy = pol_yoy.iloc[-1] if len(pol_yoy) else np.nan

    insight_box(
        "Premium growth",
        f"Historical premium level is **{premium_direction.lower()}**. "
        f"The direction of YoY premium growth is **{prem_growth_direction.lower()}**."
        + (f" Latest available YoY growth is {latest_prem_yoy:.2f}%." if not pd.isna(latest_prem_yoy) else ""),
    )

    insight_box(
        "Policy growth",
        f"Historical policy volume is **{policy_direction.lower()}**. "
        f"The direction of YoY policy growth is **{pol_growth_direction.lower()}**."
        + (f" Latest available YoY growth is {latest_pol_yoy:.2f}%." if not pd.isna(latest_pol_yoy) else ""),
    )

    same_direction = (
        premium_direction == policy_direction
        and premium_direction in {"Increasing", "Declining", "Stable"}
    )

    insight_box(
        "Premium vs policies",
        f"Premium and policy levels move in the same broad direction: **{same_direction}**. "
        f"The historical correlation is {corr:.2f}, indicating a {correlation_label(corr)} relationship."
        if not pd.isna(corr)
        else "Premium and policy relationship could not be calculated.",
    )

    if "Company" in df:
        company_latest = (
            df[df["Date"] == df["Date"].max()]
            .groupby("Company")["Premium_Current_Month"]
            .sum()
            .sort_values(ascending=False)
        )
        if not company_latest.empty:
            top_company = company_latest.index[0]
            top_share = company_latest.iloc[0] / company_latest.sum() * 100 if company_latest.sum() else np.nan
            insight_box(
                "Market leader",
                f"{top_company} has the largest latest-month premium contribution"
                + (f", representing approximately {top_share:.1f}% of selected premium." if not pd.isna(top_share) else "."),
            )

    if "Particulars" in df:
        category_latest = (
            df[df["Date"] == df["Date"].max()]
            .groupby("Particulars")["Premium_Current_Month"]
            .sum()
            .sort_values(ascending=False)
        )
        if not category_latest.empty:
            insight_box(
                "Category leader",
                f"{category_latest.index[0]} is the largest latest-month premium category.",
            )

    if compact:
        return

    if forecast_df is not None and not forecast_df.empty:
        forecast_direction_p = direction_label(forecast_df["Premium"])
        forecast_direction_po = direction_label(forecast_df["Policies"])

        insight_box(
            "Forward outlook",
            f"The saved six-month premium forecast is {forecast_direction_p.lower()} while the saved policy forecast is "
            f"{forecast_direction_po.lower()}. This is based on the saved forecast output, not a newly generated forecast.",
        )


# =============================================================================
# DATA & MODEL HEALTH
# =============================================================================

def data_health_page(master_df, master_path, forecast_df, forecast_path,
                     premium_path, policies_path, config, files):
    hero(
        "Data & Model Health",
        "A read-only operational view of data coverage, freshness, model artifacts and dashboard inputs.",
        "Governance",
    )

    if master_df.empty:
        status("Historical dataset not loaded", "bad")
        return

    latest = master_df["Date"].max()
    earliest = master_df["Date"].min()

    c = st.columns(6)
    with c[0]:
        kpi_card("Dataset Start", earliest.strftime("%b %Y"))
    with c[1]:
        kpi_card("Dataset End", latest.strftime("%b %Y"))
    with c[2]:
        kpi_card("Records", fmt_num(len(master_df)))
    with c[3]:
        kpi_card("Insurers", fmt_num(master_df["Company"].nunique()) if "Company" in master_df else "—")
    with c[4]:
        kpi_card("Categories", fmt_num(master_df["Particulars"].nunique()) if "Particulars" in master_df else "—")
    with c[5]:
        kpi_card("Missing Cells", fmt_num(int(master_df.isna().sum().sum())))

    st.markdown("### Artifact Status")

    artifacts = [
        ("Historical master dataset", master_path),
        ("Saved forecast result", forecast_path),
        ("Premium production model", premium_path),
        ("Policy production model", policies_path),
    ]

    rows = []
    for label, path in artifacts:
        rows.append({
            "Artifact": label,
            "Status": "Found" if path else "Not found",
            "File": str(path) if path else "—",
            "Modified": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            if path and path.exists() else "—",
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.markdown("### Data Quality")
    quality = pd.DataFrame({
        "Column": master_df.columns,
        "Data Type": [str(master_df[c].dtype) for c in master_df.columns],
        "Missing": [int(master_df[c].isna().sum()) for c in master_df.columns],
        "Unique": [int(master_df[c].nunique(dropna=True)) for c in master_df.columns],
    })
    st.dataframe(quality, use_container_width=True)

    st.markdown("### Saved Model Information")
    if config:
        st.json(config)
    else:
        st.info("No model configuration JSON was discovered.")

    st.markdown("### Discovered Project Files")
    file_df = pd.DataFrame({
        "File": [str(p) for p in files],
        "Type": [p.suffix.lower() for p in files],
        "Modified": [
            datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            for p in files
        ],
    })
    st.dataframe(file_df, use_container_width=True, height=350)


# =============================================================================
# FAQ / ASSUMPTIONS
# =============================================================================

def faq_page():
    hero(
        "FAQ & Assumptions",
        "Definitions and interpretation rules used by this dashboard.",
        "Documentation",
    )

    faqs = {
        "What does Premium mean?":
            "Premium is the value in the existing Premium_Current_Month field of the historical dataset. "
            "The dashboard does not redefine or reconstruct this field.",
        "What does Policies mean?":
            "Policies is the value in the existing Policies_Current_Month field. "
            "The dashboard treats it as the policy-count measure supplied by the project data.",
        "How is YoY growth calculated?":
            "For monthly series, YoY growth compares the current month with the same calendar month twelve months earlier.",
        "How is MoM growth calculated?":
            "MoM growth compares a month with the immediately preceding available month in the aggregated series.",
        "How is premium-versus-policy relationship measured?":
            "The dashboard uses Pearson correlation on the aggregated monthly premium and policy series. "
            "Correlation indicates association, not causation.",
        "How is growth stability measured?":
            "The dashboard uses the standard deviation of monthly percentage changes as a simple descriptive stability indicator. "
            "It is not a formal risk model.",
        "How is the best model identified?":
            "When saved metrics contain WAPE, the lowest WAPE is preferred. Otherwise RMSE and then MAE are used. "
            "The dashboard reports saved results; it does not retrain or promote models.",
        "Does the dashboard retrain models?":
            "No. Production models are loaded only to verify that the saved artifacts exist. "
            "The forecast page uses the existing forecast output and does not generate a replacement.",
        "Are confidence intervals invented?":
            "No. Forecast uncertainty is shown only when the saved forecast output contains explicit uncertainty, interval, lower/upper or related fields.",
        "Can I upload newer monthly data?":
            "Yes. The Upload page can inspect a CSV in memory and compare it with the dashboard schema. "
            "The uploaded file is not written into the project and existing files are not modified.",
        "What are the main limitations?":
            "The dashboard depends on the quality, definitions, period coverage and saved outputs of the underlying project. "
            "Automatic insights are descriptive and should be reviewed before being used as management decisions.",
    }

    for question, answer in faqs.items():
        with st.expander(question):
            st.write(answer)


# =============================================================================
# UPLOAD / OPTIONAL NEW DATA
# =============================================================================

def upload_page(master_df):
    hero(
        "Upload & Inspect New Monthly Data",
        "Optional read-only support for newer data. Uploads remain in memory and do not modify project files or retrain models.",
        "Data Refresh",
    )

    uploaded = st.file_uploader(
        "Upload a CSV",
        type=["csv"],
        help="The dashboard will validate and preview the file without saving it.",
    )

    if uploaded is None:
        st.info("Upload a newer monthly CSV when you want to inspect it.")
        return

    try:
        raw = pd.read_csv(uploaded, low_memory=False)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        return

    clean = canonicalize_master(raw)

    c = st.columns(4)
    with c[0]:
        kpi_card("Uploaded Rows", fmt_num(len(raw)))
    with c[1]:
        kpi_card("Columns", fmt_num(len(raw.columns)))
    with c[2]:
        kpi_card("Missing Cells", fmt_num(int(raw.isna().sum().sum())))
    with c[3]:
        kpi_card("Recognized Rows", fmt_num(len(clean)))

    if clean.empty:
        st.error(
            "The uploaded file does not contain the required recognizable fields: Date, Premium and Policies."
        )
        st.dataframe(raw.head(30), use_container_width=True)
        return

    status("Schema recognized", "ok")

    st.markdown("### Uploaded Data Preview")
    st.dataframe(clean.head(50), use_container_width=True)

    uploaded_monthly = aggregate_monthly(clean)
    st.markdown("### Uploaded Monthly Trend")
    st.plotly_chart(
        line_chart(uploaded_monthly, "Date", "Premium", "Uploaded Premium Trend"),
        use_container_width=True,
    )

    st.plotly_chart(
        line_chart(uploaded_monthly, "Date", "Policies", "Uploaded Policy Trend"),
        use_container_width=True,
    )

    if not master_df.empty:
        st.markdown("### Compare With Existing Dataset")
        existing = aggregate_monthly(master_df)

        comparison = pd.concat([
            existing[["Date", "Premium", "Policies"]].assign(Source="Existing"),
            uploaded_monthly[["Date", "Premium", "Policies"]].assign(Source="Uploaded"),
        ], ignore_index=True)

        fig = px.line(
            comparison,
            x="Date",
            y="Premium",
            color="Source",
            title="Existing vs Uploaded Premium",
            markers=True,
            color_discrete_sequence=[COLORS["navy"], COLORS["gold"]],
        )
        st.plotly_chart(base_layout(fig), use_container_width=True)

        fig = px.line(
            comparison,
            x="Date",
            y="Policies",
            color="Source",
            title="Existing vs Uploaded Policies",
            markers=True,
            color_discrete_sequence=[COLORS["blue"], COLORS["gold"]],
        )
        st.plotly_chart(base_layout(fig), use_container_width=True)

    download_csv("Download normalized uploaded data", clean, "normalized_uploaded_data.csv")


# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================

PAGES = [
    ("🏠", "Home"),
    ("📈", "Executive Overview"),
    ("🕒", "Historical Analysis"),
    ("🏢", "Insurer / Company"),
    ("🧩", "Category / Business Mix"),
    ("📅", "Seasonality"),
    ("🧪", "Model Comparison"),
    ("🎯", "Actual vs Predicted"),
    ("🔮", "Future Forecast"),
    ("💡", "Business Insights"),
    ("🩺", "Data & Model Health"),
    ("❓", "FAQ / Assumptions"),
    ("📤", "Upload & Inspect"),
]


def sidebar_navigation(master_df):
    st.sidebar.markdown(
        f"""
        <div class="brand">
            <div class="brand-title">🔷 {APP_NAME}</div>
            <div class="brand-sub">LIFE INSURANCE ANALYTICS & FORECASTING</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    labels = [f"{icon}  {name}" for icon, name in PAGES]
    selected = st.sidebar.radio("Navigation", labels, index=0)
    page = selected.split("  ", 1)[1]

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Data Status")

    if not master_df.empty:
        status("● Historical data loaded", "ok")
        st.sidebar.caption(
            f"{len(master_df):,} rows · "
            f"{master_df['Date'].min():%b %Y} – {master_df['Date'].max():%b %Y}"
        )
    else:
        status("● Historical data not found", "bad")

    st.sidebar.caption(f"Project root: {PROJECT_ROOT}")

    if st.sidebar.button("↻ Refresh discovered files", use_container_width=True):
        discover_files.clear()
        load_master_data.clear()
        load_forecast.clear()
        load_model_config.clear()
        st.cache_resource.clear()
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.caption("Read-only analytics layer · no model retraining")

    return page


# =============================================================================
# MAIN
# =============================================================================

def main():
    inject_css()

    files = discover_files()
    master_df, master_path = load_master_data(files)
    forecast_df, forecast_path = load_forecast(files)
    premium_model, policies_model, premium_path, policies_path = load_saved_models(files)
    config, config_path = load_model_config(files)
    model_tables = load_result_tables(files)

    page = sidebar_navigation(master_df)

    # Filters are global for analytical pages, while Executive / Forecast / Health
    # retain access to the complete saved data.
    filtered_df = master_df
    if page not in {"Home", "Data & Model Health", "FAQ / Assumptions", "Upload & Inspect", "Future Forecast", "Model Comparison", "Actual vs Predicted"}:
        if not master_df.empty:
            filtered_df = sidebar_filter_state(master_df)

    if page == "Home":
        home_page(master_df, forecast_df, model_tables)
    elif page == "Executive Overview":
        executive_page(filtered_df, forecast_df, model_tables)
    elif page == "Historical Analysis":
        historical_page(filtered_df)
    elif page == "Insurer / Company":
        insurer_page(filtered_df)
    elif page == "Category / Business Mix":
        category_page(filtered_df)
    elif page == "Seasonality":
        seasonality_page(filtered_df)
    elif page == "Model Comparison":
        model_comparison_page(model_tables, config)
    elif page == "Actual vs Predicted":
        backtesting_page(
            files,
            master_df=master_df,
            premium_path=premium_path,
            policies_path=policies_path,
            config=config,
            model_tables=model_tables,
        )
    elif page == "Future Forecast":
        forecast_page(
            forecast_df,
            premium_model,
            policies_model,
            premium_path,
            policies_path,
            config,
        )
    elif page == "Business Insights":
        hero(
            "Business Insights",
            "Automatically generated descriptive insights from the selected historical data and saved forecast.",
            "Management Readout",
        )
        generate_business_insights(filtered_df, forecast_df, compact=False)
    elif page == "Data & Model Health":
        data_health_page(
            master_df,
            master_path,
            forecast_df,
            forecast_path,
            premium_path,
            policies_path,
            config,
            files,
        )
    elif page == "FAQ / Assumptions":
        faq_page()
    elif page == "Upload & Inspect":
        upload_page(master_df)

    st.markdown(
        f'<div class="footer">{APP_NAME} · Life Insurance Analytics & Forecasting · '
        'Read-only analytics layer — existing project artifacts are never overwritten</div>',
        unsafe_allow_html=True,
    )


# Separate cached filter widget state so changing a page does not rebuild the
# underlying dataset.
def sidebar_filter_state(master_df):
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Global Filters")

    companies = sorted(master_df["Company"].dropna().unique()) if "Company" in master_df else []
    categories = sorted(master_df["Particulars"].dropna().unique()) if "Particulars" in master_df else []
    types = sorted(master_df["Company_Type"].dropna().unique()) if "Company_Type" in master_df else []

    selected_companies = st.sidebar.multiselect(
        "Insurer / Company", companies, default=companies, key="filter_company"
    )
    selected_categories = st.sidebar.multiselect(
        "Category / Particular", categories, default=categories, key="filter_category"
    )
    selected_types = st.sidebar.multiselect(
        "Company Type", types, default=types, key="filter_type"
    )

    min_date = master_df["Date"].min().date()
    max_date = master_df["Date"].max().date()
    dates = st.sidebar.date_input(
        "Date range", value=(min_date, max_date),
        min_value=min_date, max_value=max_date, key="filter_dates"
    )

    if isinstance(dates, (list, tuple)) and len(dates) == 2:
        date_range = dates
    else:
        date_range = (min_date, max_date)

    return filtered_master(
        master_df,
        selected_companies,
        selected_categories,
        selected_types,
        date_range,
    )


if __name__ == "__main__":
    main()