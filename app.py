"""Brain Tumor Detection and Segmentation from MRI using Deep Learning.

Clinical-style Streamlit web prototype acting as a decision-support tool for
radiologists (NOT a clinical diagnosis tool). Run with:
    streamlit run app.py
"""

from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from analysis import (
    SEVERITY_STYLES,
    analyze_slice,
    generate_report_text,
    image_to_png_bytes,
)
from demo_data import SAMPLE_OPTIONS, SAMPLE_SMALL, get_sample_scan
from model import (
    DEMO_MODE_LABEL,
    REAL_MODE_LABEL,
    load_real_models,
    predict_demo,
    predict_real,
)
from preprocess import (
    UNSUPPORTED_FILE_MESSAGE,
    extract_slice,
    load_uploaded_file,
    normalize_slice,
    validate_file_type,
)


# ---------------------------------------------------------------------------
# Page configuration & polished medical UI theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Brain Tumor Detection & Segmentation",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --primary: #1F4E9C;
        --primary-dark: #153973;
        --primary-soft: #EEF4FC;
        --primary-border: #C7DAFA;
        --navy: #0F2342;
        --bg: #F6F8FB;
        --card: #FFFFFF;
        --viewport: #0A0F1C;
        --border: #E2E8F0;
        --border-strong: #CBD5E1;
        --text: #0F172A;
        --text-secondary: #475569;
        --muted: #64748B;
        --radius: 14px;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
    }

    /* Hide default Streamlit chrome while keeping sidebar toggle accessible */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    [data-testid="stDeployButton"] { display: none; }
    [data-testid="stDecoration"] { display: none; }
    header[data-testid="stHeader"] {
        background: transparent;
        color: #0F172A;
    }
    header[data-testid="stHeader"] button,
    [data-testid="collapsedControl"] {
        color: #0F172A !important;
    }

    /* Main workspace canvas */
    .stApp,
    [data-testid="stAppViewContainer"] {
        background-color: var(--bg) !important;
        color: var(--text) !important;
    }

    /* Enforce readable dark ink on light Streamlit surfaces regardless of OS theme */
    .stApp label,
    .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMarkdownContainer"] li,
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] p,
    .stApp .stRadio label p,
    .stApp .stSelectbox label p,
    .stApp .stSlider label p,
    .stApp .stNumberInput label p,
    .stApp .stAlert p {
        color: var(--text);
    }
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] p {
        color: var(--text-secondary) !important;
    }
    .stApp .hero-card,
    .stApp .hero-card p,
    .stApp .hero-card h1,
    .stApp .hero-card span {
        color: #FFFFFF !important;
    }
    .stApp .hero-subtitle {
        color: rgba(235, 243, 255, 0.95) !important;
    }
    .stApp .notice-bar,
    .stApp .notice-bar span {
        color: #92400E !important;
    }
    .stApp .viewport-header,
    .stApp .viewport-header span {
        color: #F1F5F9 !important;
    }
    .stApp .viewport-tag {
        color: #93C5FD !important;
    }
    .stApp .workflow-num {
        color: #FFFFFF !important;
    }
    .stApp .mode-pill-demo,
    .stApp .status-demo {
        color: #1F4E9C !important;
    }
    .stApp .mode-pill-real,
    .stApp .status-real {
        color: #166534 !important;
    }
    .stApp [data-baseweb="select"] > div,
    .stApp [data-baseweb="input"] > div,
    .stApp input[type="number"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-color: var(--border-strong) !important;
    }
    .stApp [data-baseweb="select"] span,
    .stApp [data-baseweb="select"] svg {
        color: #0F172A !important;
        fill: #0F172A !important;
    }
    .stApp [data-testid="stNumberInput"] button {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
    }
    .stApp [data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
    }
    .stApp [data-testid="stFileUploaderDropzone"] span,
    .stApp [data-testid="stFileUploaderDropzone"] small,
    .stApp [data-testid="stFileUploaderDropzone"] div {
        color: #334155 !important;
    }
    .stApp [data-testid="stFileUploaderDropzone"] button {
        background-color: #FFFFFF !important;
        color: var(--primary) !important;
        border: 1px solid var(--primary-border) !important;
    }
    .stApp div.stButton > button[kind="primary"],
    .stApp div.stButton > button[kind="primary"] p,
    .stApp div.stButton > button[kind="primary"] span {
        color: #FFFFFF !important;
    }
    .stApp div.stDownloadButton > button p,
    .stApp div.stDownloadButton > button span {
        color: var(--primary) !important;
    }

    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1320px;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 1.4rem;
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding-bottom: 1rem;
        margin-bottom: 1rem;
        border-bottom: 1px solid var(--border);
    }
    .sidebar-logo {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        background: linear-gradient(135deg, #1F4E9C 0%, #0F2342 100%);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        box-shadow: 0 3px 8px rgba(31, 78, 156, 0.22);
    }
    .sidebar-brand-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: var(--navy);
        line-height: 1.2;
    }
    .sidebar-brand-sub {
        font-size: 0.72rem;
        color: var(--muted);
        font-weight: 500;
        letter-spacing: 0.02em;
    }
    .sidebar-section-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--muted);
        margin: 0.65rem 0 0.45rem 0;
    }
    .sidebar-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.28rem 0.65rem;
        border-radius: 999px;
        margin: 0.2rem 0 0.85rem 0;
    }
    .status-demo {
        background: var(--primary-soft);
        color: var(--primary);
        border: 1px solid var(--primary-border);
    }
    .status-real {
        background: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
    }
    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
    }

    /* Sidebar vertical workflow */
    .workflow-list {
        display: flex;
        flex-direction: column;
        gap: 0.55rem;
        margin-top: 0.35rem;
    }
    .workflow-item {
        display: flex;
        align-items: flex-start;
        gap: 0.6rem;
        padding: 0.5rem 0.6rem;
        background: var(--bg);
        border: 1px solid var(--border);
        border-radius: 10px;
    }
    .workflow-num {
        flex-shrink: 0;
        width: 24px;
        height: 24px;
        border-radius: 7px;
        background: var(--primary);
        color: #FFFFFF;
        font-size: 0.7rem;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-top: 1px;
    }
    .workflow-text-title {
        font-size: 0.82rem;
        font-weight: 600;
        color: var(--text);
        line-height: 1.25;
    }
    .workflow-text-desc {
        font-size: 0.74rem;
        color: var(--muted);
        line-height: 1.3;
    }
    .sidebar-footer {
        margin-top: 1.35rem;
        padding-top: 0.85rem;
        border-top: 1px solid var(--border);
        font-size: 0.74rem;
        color: var(--muted);
        line-height: 1.45;
    }
    .sidebar-footer strong {
        color: var(--text-secondary);
        font-weight: 600;
    }

    /* Hero header card */
    .hero-card {
        background: linear-gradient(120deg, #0F2342 0%, #1B4284 58%, #1F4E9C 100%);
        border-radius: 16px;
        padding: 1.45rem 1.75rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 8px 24px rgba(15, 35, 66, 0.14);
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.25rem;
        flex-wrap: wrap;
    }
    .hero-left {
        display: flex;
        align-items: center;
        gap: 1rem;
        min-width: 260px;
        flex: 1;
    }
    .hero-icon-wrap {
        width: 50px;
        height: 50px;
        border-radius: 13px;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .hero-title {
        color: #FFFFFF;
        font-size: clamp(1.22rem, 2vw, 1.62rem);
        font-weight: 700;
        margin: 0 0 0.22rem 0;
        letter-spacing: -0.015em;
        line-height: 1.22;
    }
    .hero-subtitle {
        color: rgba(226, 236, 252, 0.92);
        font-size: 0.9rem;
        font-weight: 400;
        margin: 0;
        line-height: 1.4;
    }
    .hero-pills {
        display: flex;
        gap: 0.45rem;
        flex-wrap: wrap;
        align-items: center;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #F1F5F9;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.3rem 0.72rem;
        border-radius: 999px;
        white-space: nowrap;
    }

    /* Safety notice strip */
    .notice-bar {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        color: #92400E;
        border-radius: 10px;
        padding: 0.58rem 0.95rem;
        font-size: 0.86rem;
        font-weight: 600;
        margin-bottom: 1.15rem;
    }

    /* Styled tabs */
    button[data-baseweb="tab"] {
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        color: var(--text-secondary) !important;
        padding: 0.65rem 1.25rem !important;
        border-radius: 10px 10px 0 0 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--primary) !important;
        background-color: #FFFFFF !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: var(--primary) !important;
        height: 3px !important;
    }
    div[data-baseweb="tab-list"] {
        border-bottom: 1px solid var(--border) !important;
        gap: 0.35rem;
        margin-bottom: 1.1rem;
    }

    /* Native st.container(border=True) card polish */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--card);
        border: 1px solid var(--border) !important;
        border-radius: var(--radius) !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        padding: 0.35rem 0.5rem;
    }

    /* Dark radiology viewport frame for MRI images */
    .viewport-header {
        background: #0F172A;
        color: #F1F5F9;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        padding: 0.45rem 0.75rem;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-bottom: 1px solid #1E293B;
        margin-bottom: 0.3rem;
    }
    .viewport-tag {
        font-size: 0.68rem;
        font-weight: 600;
        color: #93C5FD;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stImage"] {
        background: var(--viewport);
        border-radius: 10px;
        overflow: hidden;
        padding: 0.3rem;
        margin-top: 0 !important;
    }
    div[data-testid="stImage"] img {
        border-radius: 6px;
    }

    /* Section headings */
    .section-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--navy);
        margin: 0.1rem 0 0.55rem 0;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }
    .section-sub {
        font-size: 0.84rem;
        color: var(--muted);
        margin-top: -0.35rem;
        margin-bottom: 0.75rem;
    }

    /* Mode pill shown on every result */
    .mode-pill-demo {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        background: var(--primary-soft);
        color: var(--primary);
        border: 1px solid var(--primary-border);
        border-radius: 999px;
        padding: 0.3rem 0.88rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.85rem;
    }
    .mode-pill-real {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        background: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
        border-radius: 999px;
        padding: 0.3rem 0.88rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.85rem;
    }

    /* KPI metric cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        gap: 0.85rem;
        margin-bottom: 1rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 13px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--muted);
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: var(--navy);
        line-height: 1.15;
        letter-spacing: -0.02em;
    }
    .kpi-foot {
        font-size: 0.76rem;
        color: var(--muted);
        margin-top: 0.28rem;
    }

    /* Custom probability bar with threshold tick */
    .prob-track-wrap {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 13px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 1.15rem;
    }
    .prob-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.82rem;
        font-weight: 600;
        color: var(--text-secondary);
        margin-bottom: 0.55rem;
    }
    .prob-track {
        position: relative;
        width: 100%;
        height: 12px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: visible;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.3s ease;
    }
    .prob-marker {
        position: absolute;
        top: -5px;
        width: 3px;
        height: 22px;
        background: var(--navy);
        border-radius: 2px;
    }
    .prob-scale {
        display: flex;
        justify-content: space-between;
        font-size: 0.7rem;
        color: var(--muted);
        margin-top: 0.45rem;
    }

    /* Clinical report card */
    .report-card {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-top: 4px solid var(--primary);
        border-radius: 14px;
        padding: 1.3rem 1.45rem;
        box-shadow: 0 3px 12px rgba(15, 35, 66, 0.05);
        margin-top: 1.15rem;
        margin-bottom: 1rem;
    }
    .report-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        padding-bottom: 0.85rem;
        margin-bottom: 0.95rem;
        border-bottom: 1px solid var(--border);
    }
    .report-title {
        color: var(--navy);
        font-size: 1.06rem;
        font-weight: 700;
        margin: 0;
    }
    .report-ref {
        font-size: 0.76rem;
        color: var(--muted);
        font-weight: 500;
    }
    .report-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 0.75rem;
    }
    .report-item {
        background: var(--bg);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
    }
    .report-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--muted);
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .report-value {
        font-size: 0.98rem;
        font-weight: 700;
        color: var(--text);
        line-height: 1.3;
    }
    .report-footer-note {
        margin-top: 0.95rem;
        padding-top: 0.75rem;
        border-top: 1px dashed var(--border-strong);
        font-size: 0.82rem;
        color: var(--muted);
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.4rem;
    }

    /* Severity pill badge */
    .severity-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        border-radius: 999px;
        padding: 0.22rem 0.8rem;
        font-size: 0.84rem;
        font-weight: 700;
        border: 1px solid transparent;
    }

    /* Stage pill for Pipeline tab */
    .stage-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--primary);
        background: var(--primary-soft);
        border: 1px solid var(--primary-border);
        border-radius: 999px;
        padding: 0.2rem 0.65rem;
        margin-bottom: 0.45rem;
    }

    /* Legend strip under side-by-side results */
    .legend-strip {
        display: flex;
        align-items: center;
        gap: 1.1rem;
        flex-wrap: wrap;
        font-size: 0.8rem;
        color: var(--text-secondary);
        background: var(--bg);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 0.5rem 0.9rem;
        margin-top: 0.6rem;
    }
    .legend-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 0.35rem;
    }

    /* Info cards on About tab */
    .about-card {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
        height: 100%;
        margin-bottom: 0.9rem;
    }
    .about-card h3 {
        color: var(--navy);
        font-size: 1rem;
        font-weight: 700;
        margin: 0 0 0.6rem 0;
        padding-bottom: 0.45rem;
        border-bottom: 1px solid var(--border);
    }
    .about-card p, .about-card li {
        font-size: 0.89rem;
        color: var(--text-secondary);
        line-height: 1.6;
    }
    .about-card ul {
        padding-left: 1.15rem;
        margin: 0;
    }
    .about-card code {
        background: var(--primary-soft);
        color: var(--primary);
        padding: 0.1rem 0.38rem;
        border-radius: 5px;
        font-size: 0.82rem;
    }

    /* Buttons */
    div.stButton > button,
    div.stDownloadButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 0.55rem 1.2rem !important;
        transition: all 0.15s ease !important;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #1F4E9C 0%, #153973 100%) !important;
        border: none !important;
        color: #FFFFFF !important;
        box-shadow: 0 3px 10px rgba(31, 78, 156, 0.25) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        filter: brightness(1.06);
        box-shadow: 0 4px 14px rgba(31, 78, 156, 0.32) !important;
    }
    div.stDownloadButton > button {
        background: #FFFFFF !important;
        border: 1px solid var(--primary-border) !important;
        color: var(--primary) !important;
    }
    div.stDownloadButton > button:hover {
        background: var(--primary-soft) !important;
        border-color: var(--primary) !important;
    }

    /* File uploader styling */
    section[data-testid="stFileUploaderDropzone"] {
        background: var(--bg) !important;
        border: 1.5px dashed var(--border-strong) !important;
        border-radius: 12px !important;
    }

    /* Mobile responsiveness */
    @media (max-width: 768px) {
        .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        .hero-card {
            padding: 1.15rem 1.2rem;
        }
        .kpi-grid {
            grid-template-columns: 1fr 1fr;
        }
        .report-grid {
            grid-template-columns: 1fr 1fr;
        }
    }
    @media (max-width: 480px) {
        .kpi-grid, .report-grid {
            grid-template-columns: 1fr;
        }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Clean inline SVG brain/scan logo
BRAIN_LOGO_SVG = """
<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
  <path d="M9.5 2A2.5 2.5 0 0 1 12 4.5v15a2.5 2.5 0 0 1-4.96.44 2.5 2.5 0 0 1-2.96-3.08 3 3 0 0 1-.34-5.58 2.5 2.5 0 0 1 1.32-4.24 2.5 2.5 0 0 1 1.98-3A2.5 2.5 0 0 1 9.5 2Z"/>
  <path d="M14.5 2A2.5 2.5 0 0 0 12 4.5v15a2.5 2.5 0 0 0 4.96.44 2.5 2.5 0 0 0 2.96-3.08 3 3 0 0 0 .34-5.58 2.5 2.5 0 0 0-1.32-4.24 2.5 2.5 0 0 0-1.98-3A2.5 2.5 0 0 0 14.5 2Z"/>
</svg>
"""


# ---------------------------------------------------------------------------
# Cached model loader so repeated clicks remain fast
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cached_real_models() -> Tuple[Optional[object], Optional[object], str, bool]:
    """Load and cache Keras models once per session."""
    return load_real_models()


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def run_inference(
    img_norm: np.ndarray,
    demo_meta: Optional[Dict[str, object]],
    requested_mode: str,
) -> Tuple[float, np.ndarray, str, Optional[str]]:
    """Run CNN + U-Net prediction using Real mode (if ready) or Demo fallback.

    Returns ``(tumor_prob, prob_map, mode_label, warning_message)``.
    """
    if requested_mode.startswith("Real model mode"):
        cnn_model, unet_model, status_msg, is_loaded = get_cached_real_models()
        if is_loaded and cnn_model is not None and unet_model is not None:
            tumor_prob, prob_map = predict_real(img_norm, cnn_model, unet_model)
            return tumor_prob, prob_map, REAL_MODE_LABEL, None
        tumor_prob, prob_map = predict_demo(img_norm, demo_meta)
        return tumor_prob, prob_map, DEMO_MODE_LABEL, status_msg

    tumor_prob, prob_map = predict_demo(img_norm, demo_meta)
    return tumor_prob, prob_map, DEMO_MODE_LABEL, None


def to_display_u8(image_2d: np.ndarray) -> np.ndarray:
    """Scale any 2D array to uint8 [0, 255] purely for display."""
    arr = np.asarray(image_2d, dtype=np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn <= 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - mn) / (mx - mn) * 255.0, 0, 255).astype(np.uint8)


def render_viewport(title: str, tag: str, image: np.ndarray) -> None:
    """Display an MRI/mask/overlay inside a dark PACS-style viewing frame."""
    st.markdown(
        f'<div class="viewport-header"><span>{title}</span><span class="viewport-tag">{tag}</span></div>',
        unsafe_allow_html=True,
    )
    st.image(image, width="stretch", clamp=True)


def make_probability_figure(prob: float, threshold: float) -> plt.Figure:
    """Create a polished horizontal Matplotlib gauge for CNN probability."""
    fig, ax = plt.subplots(figsize=(5.4, 2.35), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    bar_color = "#DC2626" if prob >= threshold else "#16A34A"
    ax.barh(["Tumor\nScore"], [1.0], color="#E2E8F0", height=0.42, edgecolor="none")
    ax.barh(["Tumor\nScore"], [prob], color=bar_color, height=0.42, edgecolor="none")
    ax.axvline(
        threshold,
        color="#0F2342",
        linestyle="--",
        linewidth=2.0,
        label=f"Threshold ({threshold:.2f})",
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="both", labelsize=8.5, colors="#475569")
    ax.set_xlabel("Predicted Probability", fontsize=8.5, color="#475569", labelpad=6)

    if prob >= 0.24:
        ax.text(
            prob - 0.03,
            0,
            f"{prob * 100:.1f}%",
            va="center",
            ha="right",
            fontsize=10,
            fontweight="bold",
            color="#FFFFFF",
        )
    else:
        ax.text(
            prob + 0.03,
            0,
            f"{prob * 100:.1f}%",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color="#0F172A",
        )

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.legend(
        loc="upper right",
        fontsize=8,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
    )
    fig.tight_layout()
    return fig


def render_mode_pill(mode_label: str) -> None:
    """Render a crisp pill badge indicating Demo mode or Real model mode."""
    if mode_label == REAL_MODE_LABEL:
        cls, dot = "mode-pill-real", "#16A34A"
    else:
        cls, dot = "mode-pill-demo", "#1F4E9C"
    st.markdown(
        f'<div class="{cls}"><span class="status-dot" style="background:{dot};"></span>{mode_label}</div>',
        unsafe_allow_html=True,
    )


def render_results_panel(payload: Dict[str, object]) -> None:
    """Render KPI summary, probability track, side-by-side views, report & downloads."""
    result = payload["result"]
    mode_label = str(payload["mode_label"])
    source_name = str(payload["source_name"])
    img_norm = payload["img_norm"]
    pixel_area_mm2 = float(payload["pixel_area_mm2"])

    prob = float(result["tumor_prob"])
    threshold = float(result["threshold"])
    detected = bool(result["detected"])

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    render_mode_pill(mode_label)

    if payload.get("warning_msg"):
        st.warning(str(payload["warning_msg"]))

    # Custom threshold probability track
    fill_color = "#DC2626" if detected else "#16A34A"
    fill_pct = min(max(prob * 100.0, 0.0), 100.0)
    marker_pct = min(max(threshold * 100.0, 0.0), 100.0)
    prob_status = "Positive (above threshold)" if prob >= threshold else "Negative (below threshold)"
    st.markdown(
        f"""
        <div class="prob-track-wrap">
            <div class="prob-header">
                <span>Tumor Probability: <strong style="color:#0F2342;">{prob * 100:.1f}%</strong> ({prob:.3f})</span>
                <span style="color:{fill_color};font-weight:700;">{prob_status}</span>
            </div>
            <div class="prob-track">
                <div class="prob-fill" style="width:{fill_pct:.1f}%;background:{fill_color};"></div>
                <div class="prob-marker" style="left:calc({marker_pct:.1f}% - 1.5px);" title="Threshold {threshold:.2f}"></div>
            </div>
            <div class="prob-scale">
                <span>0%</span>
                <span>Threshold: {threshold * 100:.0f}% ({threshold:.2f})</span>
                <span>100%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Stop cleanly if negative or mask has fewer than 10 pixels
    if not detected:
        st.success("No tumor detected in this slice")
        if result["reason"] == "mask_too_small":
            st.caption(
                f"Predicted mask contained fewer than 10 pixels ({result['mask_pixels']} px), "
                "so this slice is reported as no tumor."
            )
        return

    # KPI summary strip
    severity = str(result["severity"])
    sev_style = SEVERITY_STYLES[severity]
    badge_html = (
        f'<span class="severity-badge" '
        f'style="background:{sev_style["bg"]};color:{sev_style["fg"]};'
        f'border-color:{sev_style["border"]};">{severity}</span>'
    )
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Tumor Probability</div>
                <div class="kpi-value">{prob * 100:.1f}%</div>
                <div class="kpi-foot">Threshold {threshold:.2f}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Estimated Area</div>
                <div class="kpi-value">{result["area_mm2"]:.1f} <span style="font-size:0.95rem;font-weight:600;color:#64748B;">mm²</span></div>
                <div class="kpi-foot">{result["mask_pixels"]} tumor pixels</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Brain Share</div>
                <div class="kpi-value">{result["brain_share_pct"]:.2f}%</div>
                <div class="kpi-foot">Of {result["brain_pixels"]} brain pixels</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Severity Level</div>
                <div class="kpi-value" style="margin-top:0.15rem;">{badge_html}</div>
                <div class="kpi-foot">Score {result["severity_score"]} · {result["num_regions"]} region(s)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Side-by-side radiology viewer
    with st.container(border=True):
        st.markdown('<div class="section-title">Segmentation &amp; Overlay Viewer</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            render_viewport("Input Slice", "128 × 128", to_display_u8(img_norm))
        with c2:
            mask_vis = (result["mask"].astype(np.uint8)) * 255
            render_viewport("Predicted Mask", "p > 0.5", mask_vis)
        with c3:
            render_viewport("Annotated Overlay", "RGB", result["overlay"])

        st.markdown(
            """
            <div class="legend-strip">
                <span><span class="legend-dot" style="background:#DC2626;"></span>Red outline: tumor outer contour</span>
                <span><span class="legend-dot" style="background:#16A34A;"></span>Green cross: tumor centroid</span>
                <span style="margin-left:auto;color:#64748B;">Normalized 128×128 axial slice</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Clinical summary report card
    st.markdown(
        f"""
        <div class="report-card">
            <div class="report-header">
                <div class="report-title">Analysis Report Card</div>
                <div class="report-ref">Source: {source_name}</div>
            </div>
            <div class="report-grid">
                <div class="report-item">
                    <div class="report-label">Tumor Detected</div>
                    <div class="report-value">Yes</div>
                </div>
                <div class="report-item">
                    <div class="report-label">Location</div>
                    <div class="report-value">{result["location"]}</div>
                </div>
                <div class="report-item">
                    <div class="report-label">Size</div>
                    <div class="report-value">{result["area_mm2"]:.1f} mm² ({result["brain_share_pct"]:.2f}% of brain)</div>
                </div>
                <div class="report-item">
                    <div class="report-label">Tumor Regions</div>
                    <div class="report-value">{result["num_regions"]}</div>
                </div>
                <div class="report-item">
                    <div class="report-label">Severity Level</div>
                    <div class="report-value">{badge_html}</div>
                </div>
            </div>
            <div class="report-footer-note">
                <span><em>Decision support only, not a clinical diagnosis</em></span>
                <span>Processed locally in memory</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Download actions
    overlay_png = image_to_png_bytes(result["overlay"])
    report_txt = generate_report_text(
        result=result,
        mode_label=mode_label,
        source_name=source_name,
        pixel_area_mm2=pixel_area_mm2,
    ).encode("utf-8")

    dl1, dl2, _ = st.columns([1.2, 1.2, 1.4])
    with dl1:
        st.download_button(
            label="Download overlay image (PNG)",
            data=overlay_png,
            file_name="tumor_overlay.png",
            mime="image/png",
            width="stretch",
        )
    with dl2:
        st.download_button(
            label="Download report (TXT)",
            data=report_txt,
            file_name="tumor_report.txt",
            mime="text/plain",
            width="stretch",
        )


# ---------------------------------------------------------------------------
# Sidebar: Branded Control Panel
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-brand">
            <div class="sidebar-logo">{BRAIN_LOGO_SVG}</div>
            <div>
                <div class="sidebar-brand-title">NeuroScan AI</div>
                <div class="sidebar-brand-sub">MRI Decision Support</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section-label">Inference Mode</div>', unsafe_allow_html=True)
    mode_choice = st.radio(
        "Execution mode",
        options=[
            "Demo mode (synthetic images)",
            "Real model mode (loads cnn_detector.h5 and unet_segmenter.h5 if present)",
        ],
        index=0,
        label_visibility="collapsed",
        help="Demo mode simulates CNN & U-Net outputs. Real mode loads Keras .h5 weights if available.",
    )

    if mode_choice.startswith("Demo mode"):
        st.markdown(
            '<div class="sidebar-status-pill status-demo"><span class="status-dot" style="background:#1F4E9C;"></span>Simulated engine active</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sidebar-status-pill status-real"><span class="status-dot" style="background:#16A34A;"></span>Keras weights hook enabled</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sidebar-section-label">Analysis Parameters</div>', unsafe_allow_html=True)
    prob_threshold = st.slider(
        "Tumor probability threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Slices below this CNN score are reported as no tumor.",
    )
    pixel_area_mm2 = st.number_input(
        "Pixel size (mm²)",
        min_value=0.05,
        max_value=25.0,
        value=1.0,
        step=0.1,
        format="%.2f",
        help="Physical area represented by one pixel on the 128×128 normalized slice.",
    )

    st.markdown('<div class="sidebar-section-label" style="margin-top:1.1rem;">How It Works</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="workflow-list">
            <div class="workflow-item">
                <span class="workflow-num">01</span>
                <div>
                    <div class="workflow-text-title">Preprocess</div>
                    <div class="workflow-text-desc">Validate &amp; normalize to 128×128</div>
                </div>
            </div>
            <div class="workflow-item">
                <span class="workflow-num">02</span>
                <div>
                    <div class="workflow-text-title">CNN detection</div>
                    <div class="workflow-text-desc">Estimate tumor probability</div>
                </div>
            </div>
            <div class="workflow-item">
                <span class="workflow-num">03</span>
                <div>
                    <div class="workflow-text-title">U-Net segmentation</div>
                    <div class="workflow-text-desc">Predict pixel-wise tumor mask</div>
                </div>
            </div>
            <div class="workflow-item">
                <span class="workflow-num">04</span>
                <div>
                    <div class="workflow-text-title">Tumor analysis</div>
                    <div class="workflow-text-desc">Border, location, size &amp; severity</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-footer">
            <strong>Privacy First:</strong> All MRI slices are processed locally in memory.
            No patient data is stored or uploaded.<br/>
            <span style="display:inline-block;margin-top:0.35rem;">v1.0 · Decision-Support Prototype</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Header Hero & Clinical Safety Banner
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-left">
            <div class="hero-icon-wrap">{BRAIN_LOGO_SVG}</div>
            <div>
                <h1 class="hero-title">Brain Tumor Detection and Segmentation from MRI using Deep Learning</h1>
                <p class="hero-subtitle">AI-assisted screening, lesion outlining, and quantitative reporting for axial brain MRI slices.</p>
            </div>
        </div>
        <div class="hero-pills">
            <span class="hero-pill">BraTS 2020 Ready</span>
            <span class="hero-pill">FLAIR &amp; T1ce</span>
            <span class="hero-pill">In-Memory Processing</span>
        </div>
    </div>
    <div class="notice-bar">
        <span>⚠</span>
        <span>Decision-support prototype. Not a clinical diagnosis.</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Main Tabs: Analyze | Pipeline | About
# ---------------------------------------------------------------------------
tab_analyze, tab_pipeline, tab_about = st.tabs(["Analyze", "Pipeline", "About"])

active_raw_slice: Optional[np.ndarray] = None
active_demo_meta: Optional[Dict[str, object]] = None
active_source_name: str = ""
upload_error: Optional[str] = None

with tab_analyze:
    # Unified input panel inside a crisp rounded container
    with st.container(border=True):
        in_left, in_right = st.columns([1.25, 1.0], gap="large")

        with in_left:
            st.markdown('<div class="section-title">Upload MRI Scan</div>', unsafe_allow_html=True)
            # type=None allows our validator to catch invalid types and return the exact required message.
            uploaded_file = st.file_uploader(
                "Supported formats: .nii, .nii.gz, .png, .jpg, .jpeg",
                type=None,
                help="Processed strictly locally in memory; no files are stored or transmitted.",
            )

        with in_right:
            st.markdown('<div class="section-title">Use Sample Scan</div>', unsafe_allow_html=True)
            selected_sample = st.selectbox(
                "Choose a built-in synthetic MRI slice",
                options=SAMPLE_OPTIONS,
                index=SAMPLE_OPTIONS.index(SAMPLE_SMALL),
                help="Includes small, medium, and large tumors plus a normal control slice.",
            )

        # Resolve active input source
        if uploaded_file is not None:
            is_valid, _ = validate_file_type(uploaded_file.name)
            if not is_valid:
                upload_error = UNSUPPORTED_FILE_MESSAGE
                st.error(upload_error)
            else:
                try:
                    loaded = load_uploaded_file(uploaded_file.getvalue(), uploaded_file.name)
                    if loaded["kind"] == "nifti" and int(loaded["num_slices"]) > 1:
                        slice_idx = st.slider(
                            "Axial NIfTI slice index",
                            min_value=0,
                            max_value=int(loaded["num_slices"]) - 1,
                            value=int(loaded["default_slice"]),
                            help="Navigate through axial slices of the uploaded 3D volume.",
                        )
                        active_raw_slice = extract_slice(loaded, slice_idx)
                        active_source_name = f"{uploaded_file.name} (slice {slice_idx})"
                    else:
                        active_raw_slice = extract_slice(loaded, 0)
                        active_source_name = uploaded_file.name
                    active_demo_meta = None
                    st.caption(
                        f"Active input: **{active_source_name}** · Remove the upload to switch back to sample scans."
                    )
                except Exception as exc:
                    upload_error = f"Could not read the uploaded file: {exc}"
                    st.error(upload_error)
        else:
            sample = get_sample_scan(selected_sample, size=256)
            active_raw_slice = sample["image"]
            active_demo_meta = sample["demo_meta"]
            active_source_name = f"Sample: {selected_sample}"

    # Preview card & Detect trigger
    detect_clicked = False
    if active_raw_slice is not None and upload_error is None:
        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            pv_col, info_col = st.columns([0.85, 2.15], gap="large")
            with pv_col:
                dims = f"{active_raw_slice.shape[0]}×{active_raw_slice.shape[1]}"
                render_viewport("Active MRI Preview", dims, to_display_u8(active_raw_slice))
            with info_col:
                st.markdown('<div class="section-title">Ready for Analysis</div>', unsafe_allow_html=True)
                st.markdown(f"**Scan:** `{active_source_name}`")
                if active_demo_meta and active_demo_meta.get("description"):
                    st.write(str(active_demo_meta["description"]))
                st.caption(
                    f"Threshold: **{prob_threshold:.2f}** · Pixel area: **{pixel_area_mm2:.2f} mm²** · "
                    f"Mode: **{'Demo (simulated)' if mode_choice.startswith('Demo mode') else 'Real model (fallback enabled)'}**"
                )
                st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
                detect_clicked = st.button("Detect", type="primary")

    if detect_clicked and active_raw_slice is not None:
        with st.spinner("Running preprocessing, detection, segmentation, and analysis..."):
            img_norm = normalize_slice(active_raw_slice)
            tumor_prob, prob_map, mode_label, warn_msg = run_inference(
                img_norm=img_norm,
                demo_meta=active_demo_meta,
                requested_mode=mode_choice,
            )
            result = analyze_slice(
                img_norm=img_norm,
                prob_map=prob_map,
                tumor_prob=tumor_prob,
                detection_threshold=prob_threshold,
                pixel_area_mm2=pixel_area_mm2,
            )
            st.session_state["last_analysis"] = {
                "raw_slice": active_raw_slice,
                "img_norm": img_norm,
                "result": result,
                "mode_label": mode_label,
                "warning_msg": warn_msg,
                "source_name": active_source_name,
                "pixel_area_mm2": pixel_area_mm2,
            }

    if "last_analysis" in st.session_state:
        render_results_panel(st.session_state["last_analysis"])


with tab_pipeline:
    with st.container(border=True):
        top_l, top_r = st.columns([2.2, 1.0])
        with top_l:
            st.markdown('<div class="section-title">Step-by-Step Processing Pipeline</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-sub">Trace the active MRI slice from raw input through normalization, CNN classification, U-Net segmentation, and final contoured overlay.</div>',
                unsafe_allow_html=True,
            )
        with top_r:
            run_pipeline_btn = st.button(
                "Run Pipeline Visualization",
                type="primary",
                width="stretch",
                disabled=(active_raw_slice is None or upload_error is not None),
            )

    pipeline_data: Optional[Dict[str, object]] = None

    if run_pipeline_btn and active_raw_slice is not None:
        progress_bar = st.progress(0, text="Initializing pipeline...")
        status_note = st.empty()

        status_note.caption("Stage 1/5 · Loading original slice...")
        time.sleep(0.14)
        raw_stage = active_raw_slice
        progress_bar.progress(20, text="Stage 1/5 complete · Original slice ready")

        status_note.caption("Stage 2/5 · Normalizing intensity to [0, 1] and resizing to 128×128...")
        time.sleep(0.14)
        img_norm_stage = normalize_slice(raw_stage)
        progress_bar.progress(40, text="Stage 2/5 complete · Normalized 128×128")

        status_note.caption("Stage 3/5 · Estimating tumor probability (CNN)...")
        time.sleep(0.14)
        tumor_prob_stage, prob_map_stage, mode_label_stage, warn_stage = run_inference(
            img_norm=img_norm_stage,
            demo_meta=active_demo_meta,
            requested_mode=mode_choice,
        )
        progress_bar.progress(65, text=f"Stage 3/5 complete · CNN score {tumor_prob_stage:.3f}")

        status_note.caption("Stage 4/5 · Applying segmentation mask threshold (p > 0.5)...")
        time.sleep(0.14)
        result_stage = analyze_slice(
            img_norm=img_norm_stage,
            prob_map=prob_map_stage,
            tumor_prob=tumor_prob_stage,
            detection_threshold=prob_threshold,
            pixel_area_mm2=pixel_area_mm2,
        )
        progress_bar.progress(85, text="Stage 4/5 complete · Predicted mask generated")

        status_note.caption("Stage 5/5 · Drawing contour border and centroid marker...")
        time.sleep(0.14)
        progress_bar.progress(100, text="Pipeline complete (5/5 stages)")
        status_note.empty()

        pipeline_data = {
            "raw_slice": raw_stage,
            "img_norm": img_norm_stage,
            "result": result_stage,
            "mode_label": mode_label_stage,
            "warning_msg": warn_stage,
            "source_name": active_source_name,
            "pixel_area_mm2": pixel_area_mm2,
        }
        st.session_state["last_analysis"] = pipeline_data
    elif "last_analysis" in st.session_state:
        pipeline_data = st.session_state["last_analysis"]
        st.progress(100, text="Showing latest completed pipeline run (5/5 stages)")

    if pipeline_data is None:
        st.info(
            "Choose a sample scan or upload an MRI slice in the **Analyze** tab, "
            "then click **Run Pipeline Visualization** (or **Detect**) to populate every stage."
        )
    else:
        render_mode_pill(str(pipeline_data["mode_label"]))
        if pipeline_data.get("warning_msg"):
            st.warning(str(pipeline_data["warning_msg"]))

        res = pipeline_data["result"]
        st.caption(f"Source: **{pipeline_data['source_name']}**")

        r1_c1, r1_c2, r1_c3 = st.columns([1, 1, 1.35], gap="medium")
        with r1_c1:
            with st.container(border=True):
                st.markdown('<span class="stage-pill">Stage 1</span>', unsafe_allow_html=True)
                dims = f"{pipeline_data['raw_slice'].shape[0]}×{pipeline_data['raw_slice'].shape[1]}"
                render_viewport("Original Slice", dims, to_display_u8(pipeline_data["raw_slice"]))
                st.caption("Raw input image loaded in memory")

        with r1_c2:
            with st.container(border=True):
                st.markdown('<span class="stage-pill">Stage 2</span>', unsafe_allow_html=True)
                render_viewport("Normalized", "128 × 128", to_display_u8(pipeline_data["img_norm"]))
                st.caption("Float32 scaled to [0.0, 1.0]")

        with r1_c3:
            with st.container(border=True):
                st.markdown('<span class="stage-pill">Stage 3</span>', unsafe_allow_html=True)
                st.markdown('<div class="section-title">CNN Probability</div>', unsafe_allow_html=True)
                fig = make_probability_figure(float(res["tumor_prob"]), float(res["threshold"]))
                st.pyplot(fig, width="stretch")
                plt.close(fig)
                decision = (
                    "Positive (≥ threshold)"
                    if res["tumor_prob"] >= res["threshold"]
                    else "Negative (< threshold)"
                )
                st.caption(f"Classification decision: **{decision}**")

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        r2_c1, r2_c2 = st.columns(2, gap="medium")
        with r2_c1:
            with st.container(border=True):
                st.markdown('<span class="stage-pill">Stage 4</span>', unsafe_allow_html=True)
                mask_u8 = res["mask"].astype(np.uint8) * 255
                render_viewport("Predicted Mask", "p > 0.5", mask_u8)
                st.caption(f"Binary segmentation: **{res['mask_pixels']}** tumor pixels")

        with r2_c2:
            with st.container(border=True):
                st.markdown('<span class="stage-pill">Stage 5</span>', unsafe_allow_html=True)
                render_viewport("Bordered Overlay", "Final", res["overlay"])
                if res["detected"]:
                    st.caption(
                        f"**{res['location']}** · **{res['severity']}** severity · "
                        f"{res['area_mm2']:.1f} mm² ({res['brain_share_pct']:.2f}% of brain)"
                    )
                else:
                    st.caption("No tumor detected in this slice")


with tab_about:
    st.markdown(
        """
        <div class="about-card">
            <h3>Project Overview</h3>
            <p>
                <strong>Brain Tumor Detection and Segmentation from MRI using Deep Learning</strong>
                is a decision-support prototype designed to assist radiologists during initial
                screening of axial brain MRI slices. It detects suspected tumor presence, outlines
                the predicted lesion contour, measures area and brain share, identifies location
                relative to the brain centroid, and assigns a rule-based severity level
                (<strong>Low</strong>, <strong>Medium</strong>, or <strong>High</strong>).
                It is strictly a screening prototype and <strong>not a clinical diagnosis tool</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    a1, a2 = st.columns(2, gap="medium")
    with a1:
        st.markdown(
            """
            <div class="about-card">
                <h3>Dataset</h3>
                <ul>
                    <li><strong>Benchmark:</strong> BraTS 2020 (Brain Tumor Segmentation Challenge)</li>
                    <li><strong>MRI Modalities:</strong> FLAIR and T1ce (contrast-enhanced T1)</li>
                    <li><strong>Model Input:</strong> 2D axial slices normalized to <code>128×128</code></li>
                    <li><strong>Supported Uploads:</strong> NIfTI (<code>.nii</code>, <code>.nii.gz</code>), PNG, JPG, JPEG</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="about-card">
                <h3>Model Summary</h3>
                <ul>
                    <li><strong>Detector:</strong> CNN binary classifier (<code>cnn_detector.h5</code>) predicting tumor probability</li>
                    <li><strong>Segmenter:</strong> U-Net encoder–decoder with skip connections (<code>unet_segmenter.h5</code>)</li>
                    <li><strong>Loss Function:</strong> Combined Dice loss + Binary Cross-Entropy (BCE)</li>
                    <li><strong>Post-Processing:</strong> Mask &gt; 0.5, minimum 10 px filter, outer contour &amp; centroid analysis</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    b1, b2 = st.columns(2, gap="medium")
    with b1:
        st.markdown(
            """
            <div class="about-card">
                <h3>Real vs. Simulated Components</h3>
                <ul>
                    <li><strong>Real in this app:</strong> UI workflow, file validation, in-memory NIfTI/image loading, <code>128×128</code> preprocessing, contour/centroid rendering, area/share/severity rules, PNG &amp; TXT downloads, and Keras model loading hooks.</li>
                    <li><strong>Simulated in Demo mode:</strong> Synthetic brain MRI slices, CNN tumor probability, and U-Net segmentation mask. Real trained <code>.h5</code> weights are not bundled.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            """
            <div class="about-card">
                <h3>Limitations</h3>
                <ul>
                    <li>Not clinically validated or approved for medical diagnosis or treatment planning.</li>
                    <li>Analyzes single 2D axial slices rather than full 3D volumetric scans.</li>
                    <li>Demo mode relies on synthetic images and simulated predictions rather than trained BraTS 2020 weights.</li>
                    <li>Assumes uniform pixel spacing unless adjusted manually in the sidebar.</li>
                    <li>Single-threshold masking (<code>p &gt; 0.5</code>) and rule-based severity cannot replace expert radiological review.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "Privacy guarantee: All uploaded MRI files, intermediate arrays, and downloadable reports "
        "are processed strictly locally in memory (`io.BytesIO`). Nothing is written to disk or sent externally."
    )
