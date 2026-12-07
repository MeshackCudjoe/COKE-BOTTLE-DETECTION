"""
Coke Bottle Detection System — Automated Quality Inspection and Fault Detection.
Premium Industrial SaaS Interface featuring:
- Navy (#172B4D) navigation & configuration sidebar with high-contrast white controls
- Light slate (#F1F5F9) workspace with crisp white (#FFFFFF) elevated cards
- Coca-Cola red (#E53945) primary actions & brand accents, Teal (#168C91) secondary highlights
- Unified Bottle Inspection, Batch Evaluation, History & Analytics, and Methodology views
- Strict 3-stage pipeline: Image Validation -> Bottle Presence Gate -> 7-Fault Inspection
"""

from __future__ import annotations
import os
import sys
import io
import glob
import time
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is on sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.bottle_inspector import (
    BottleInspector,
    InspectorConfig,
    InspectionResult,
    InspectionVerdict,
    FaultStatus,
    prepare_canonical_image,
)

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Coke Bottle Detection System | Quality Inspection",
    page_icon="🍾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Design System: Consistent Lucide SVG Icon Helper
# -----------------------------------------------------------------------------
LUCIDE_PATHS: Dict[str, str] = {
    "check-circle": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "x-circle": '<circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/>',
    "alert-triangle": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "minus-circle": '<circle cx="12" cy="12" r="10"/><line x1="8" y1="12" x2="16" y2="12"/>',
    "scan": '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
    "camera": '<path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3"/>',
    "sliders": '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
    "history": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "shield-check": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "bar-chart": '<line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/>',
    "book-open": '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>',
}


def lucide_icon(name: str, color: str = "#172033", size: int = 18) -> str:
    paths = LUCIDE_PATHS.get(name, LUCIDE_PATHS["scan"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" '
        f'style="flex-shrink:0;vertical-align:middle;display:inline-block;">'
        f"{paths}</svg>"
    )


# -----------------------------------------------------------------------------
# Unified Design System CSS (Variables, Typography, Navy Sidebar, SaaS Cards)
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --navy: #172B4D;
        --navy-dark: #0F1E38;
        --navy-hover: #213B68;
        --red: #E53945;
        --red-hover: #CC2935;
        --teal: #168C91;
        --teal-soft: #E6F4F5;
        --bg-page: #F1F5F9;
        --bg-surface: #FFFFFF;
        --text-primary: #172033;
        --text-secondary: #64748B;
        --border: #E2E8F0;
        --pass: #16A34A;
        --pass-bg: #ECFDF5;
        --fail: #E53945;
        --fail-bg: #FEF2F2;
        --amber: #D97706;
        --amber-bg: #FFFBEB;
        --skip: #64748B;
        --skip-bg: #F1F5F9;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: var(--text-primary);
    }

    code, pre, .mono {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Main Workspace Canvas */
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: var(--bg-page) !important;
        color: var(--text-primary) !important;
    }

    header[data-testid="stHeader"] {
        background-color: rgba(241, 245, 249, 0.85) !important;
        backdrop-filter: blur(6px);
    }

    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1420px;
    }

    /* Ensure all standard text & widget labels in main area are crisp & high-contrast */
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] p,
    [data-testid="stAppViewContainer"] [data-testid="stRadio"] p,
    [data-testid="stAppViewContainer"] [data-testid="stCheckbox"] p,
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] h4 {
        color: var(--text-primary) !important;
    }

    /* =======================================================================
       Sophisticated Primary Navy Sidebar (#172B4D)
       ======================================================================= */
    [data-testid="stSidebar"] {
        background-color: var(--navy) !important;
        border-right: 1px solid var(--navy-dark) !important;
    }

    [data-testid="stSidebar"] > div:first-child {
        background-color: var(--navy) !important;
        padding-top: 1rem;
    }

    /* High-contrast white text across all sidebar elements */
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] div,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #F8FAFC !important;
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #CBD5E1 !important;
        font-size: 0.78rem !important;
    }

    /* Sidebar Brand Header */
    .sb-brand {
        display: flex;
        align-items: center;
        gap: 11px;
        padding: 0.75rem 0.85rem;
        background-color: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 10px;
        margin-bottom: 1.15rem;
    }
    .sb-brand-icon {
        width: 36px;
        height: 36px;
        border-radius: 8px;
        background-color: var(--red);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .sb-brand-title {
        font-size: 0.94rem;
        font-weight: 700;
        color: #FFFFFF !important;
        line-height: 1.2;
    }
    .sb-brand-sub {
        font-size: 0.72rem;
        color: #CBD5E1 !important;
        margin-top: 2px;
    }

    .sb-section-label {
        font-size: 0.70rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #94A3B8 !important;
        margin: 0.9rem 0 0.45rem 0.15rem;
    }

    /* Sidebar Navigation Buttons */
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        background-color: var(--red) !important;
        border: 1px solid var(--red) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        justify-content: flex-start !important;
        padding: 0.52rem 0.85rem !important;
        box-shadow: 0 2px 6px rgba(229, 57, 69, 0.35) !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
        background-color: rgba(255, 255, 255, 0.06) !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        color: #F1F5F9 !important;
        font-weight: 500 !important;
        border-radius: 8px !important;
        justify-content: flex-start !important;
        padding: 0.52rem 0.85rem !important;
        transition: all 0.15s ease !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
        background-color: rgba(22, 140, 145, 0.28) !important;
        border-color: var(--teal) !important;
        color: #FFFFFF !important;
    }

    /* Sidebar Controls Styling */
    [data-testid="stSidebar"] [data-testid="stRadio"] > div {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 8px;
        padding: 0.55rem 0.65rem;
    }
    [data-testid="stSidebar"] [data-testid="stCheckbox"] {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 8px;
        padding: 0.45rem 0.65rem;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.15) !important;
        margin: 0.9rem 0 !important;
    }

    .sb-info-card {
        background-color: rgba(15, 30, 56, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 8px;
        padding: 0.75rem 0.85rem;
        font-size: 0.76rem;
        line-height: 1.6;
        color: #E2E8F0 !important;
    }

    /* =======================================================================
       Main Dashboard Header
       ======================================================================= */
    .dash-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        padding: 1rem 1.4rem;
        background-color: var(--bg-surface);
        border: 1px solid var(--border);
        border-left: 5px solid var(--red);
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
    }
    .dash-header-left {
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .dash-emblem {
        width: 44px;
        height: 44px;
        border-radius: 10px;
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .dash-title {
        font-size: 1.38rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0;
        letter-spacing: -0.02em;
        line-height: 1.25;
    }
    .dash-subtitle {
        font-size: 0.86rem;
        color: var(--text-secondary);
        margin-top: 2px;
    }
    .dash-header-badges {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
    }
    .pill-ready {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 0.38rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: var(--teal-soft);
        border: 1px solid #B2E0E2;
        color: #0F666A;
    }
    .pill-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: var(--pass);
    }
    .pill-profile {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 0.38rem 0.8rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background-color: #F8FAFC;
        border: 1px solid var(--border);
        color: var(--navy);
    }

    /* =======================================================================
       6 Coordinated KPI Statistics Cards
       ======================================================================= */
    .kpi-card {
        background-color: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        min-height: 104px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .kpi-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
    }
    .kpi-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--text-secondary);
    }
    .kpi-icon-badge {
        width: 30px;
        height: 30px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 700;
        color: var(--text-primary);
        font-family: 'JetBrains Mono', monospace;
        line-height: 1.2;
        margin-top: 0.25rem;
    }
    .kpi-sub {
        font-size: 0.74rem;
        color: var(--text-secondary);
        margin-top: 0.2rem;
    }

    /* =======================================================================
       Top Horizontal Navigation Bar (.st-key-top_nav_bar)
       ======================================================================= */
    .st-key-top_nav_bar {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        padding: 0.45rem 0.55rem !important;
        margin: 0.85rem 0 1.05rem 0 !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
    }
    /* Active Nav Tab */
    .st-key-top_nav_bar button[kind="primary"] {
        background-color: var(--navy) !important;
        border: 1px solid var(--navy) !important;
        border-bottom: 3px solid var(--red) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
    }
    /* Inactive Nav Tab (crisp readable dark text, never faded) */
    .st-key-top_nav_bar button[kind="secondary"] {
        background-color: #F8FAFC !important;
        border: 1px solid var(--border) !important;
        color: var(--text-primary) !important;
        font-weight: 500 !important;
        border-radius: 8px !important;
    }
    .st-key-top_nav_bar button[kind="secondary"]:hover {
        background-color: var(--teal-soft) !important;
        border-color: var(--teal) !important;
        color: #0F666A !important;
    }

    /* Elevated White Cards for st.container(border=True) */
    [data-testid="stAppViewContainer"] .main [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }

    /* =======================================================================
       Main Workspace Action Buttons & Containers
       ======================================================================= */
    [data-testid="stAppViewContainer"] .main div.stButton > button[kind="primary"] {
        background-color: var(--red);
        border: 1px solid var(--red);
        color: #FFFFFF;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        transition: background-color 0.15s ease;
    }
    [data-testid="stAppViewContainer"] .main div.stButton > button[kind="primary"]:hover {
        background-color: var(--red-hover);
        border-color: var(--red-hover);
        color: #FFFFFF;
    }
    [data-testid="stAppViewContainer"] .main div.stButton > button[kind="secondary"] {
        background-color: var(--bg-surface);
        border: 1px solid #CBD5E1;
        color: var(--text-primary);
        font-weight: 600;
        border-radius: 8px;
    }
    [data-testid="stAppViewContainer"] .main div.stButton > button[kind="secondary"]:hover {
        border-color: var(--teal);
        color: var(--teal);
        background-color: var(--teal-soft);
    }

    /* White Content Surface Cards */
    .surface-card {
        background-color: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }
    .card-header-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 0.65rem;
        margin-bottom: 0.85rem;
        border-bottom: 1px solid var(--border);
    }
    .card-header-title {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.96rem;
        font-weight: 700;
        color: var(--text-primary);
    }

    /* Styled File Uploader Dropzone */
    .upload-banner {
        display: flex;
        align-items: center;
        gap: 12px;
        background-color: #F8FAFC;
        border: 1px solid var(--border);
        border-left: 4px solid var(--teal);
        border-radius: 8px;
        padding: 0.7rem 0.95rem;
        margin-bottom: 0.65rem;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC !important;
        border: 2px dashed #CBD5E1 !important;
        border-radius: 10px !important;
        padding: 1rem !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--teal) !important;
        background-color: var(--teal-soft) !important;
    }
    [data-testid="stFileUploaderDropzone"] * {
        color: var(--text-primary) !important;
    }
    [data-testid="stFileUploaderDropzone"] small {
        color: var(--text-secondary) !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: var(--navy) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
    }

    /* Prominent Verdict Banners */
    .verdict-box {
        display: flex;
        align-items: flex-start;
        gap: 14px;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        border: 1px solid;
        margin: 0.5rem 0 0.9rem 0;
        background-color: var(--bg-surface);
    }
    .verdict-pass {
        background-color: var(--pass-bg);
        border-color: #86EFAC;
        border-left: 5px solid var(--pass);
        color: #14532D;
    }
    .verdict-fail {
        background-color: var(--fail-bg);
        border-color: #FCA5A5;
        border-left: 5px solid var(--fail);
        color: #7F1D1D;
    }
    .verdict-uncertain {
        background-color: var(--amber-bg);
        border-color: #FCD34D;
        border-left: 5px solid var(--amber);
        color: #78350F;
    }
    .verdict-nobottle {
        background-color: var(--fail-bg);
        border-color: #FCA5A5;
        border-left: 5px solid var(--fail);
        color: #7F1D1D;
    }
    .verdict-title {
        font-size: 1.08rem;
        font-weight: 700;
        line-height: 1.3;
    }
    .verdict-desc {
        font-size: 0.86rem;
        margin-top: 3px;
    }

    /* Diagnostic Checkpoint Cards (2-column compact layout) */
    .diag-card {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 10px;
        padding: 0.85rem 1rem;
        background-color: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        margin-bottom: 0.65rem;
        min-height: 106px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .diag-pass { border-left: 4px solid var(--pass); }
    .diag-fail { border-left: 4px solid var(--fail); background-color: #FFFDFD; }
    .diag-uncertain { border-left: 4px solid var(--amber); background-color: #FFFDF7; }
    .diag-skipped { border-left: 4px solid #94A3B8; background-color: #F8FAFC; }

    .badge {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 0.22rem 0.6rem;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .badge-pass { background-color: #DCFCE7; color: #166534; }
    .badge-fail { background-color: #FEE2E2; color: #991B1B; }
    .badge-uncertain { background-color: #FEF3C7; color: #92400E; }
    .badge-skipped { background-color: #E2E8F0; color: #334155; }

    /* Legend Chips */
    .legend-row {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        align-items: center;
    }
    .legend-chip {
        font-size: 0.72rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 999px;
        border: 1px solid;
    }

    /* Ensure inputs & selectboxes in main area are crisp white on #F1F5F9 */
    [data-testid="stAppViewContainer"] .main [data-baseweb="select"] > div,
    [data-testid="stAppViewContainer"] .main [data-baseweb="input"] > div {
        background-color: var(--bg-surface) !important;
        border-color: #CBD5E1 !important;
        color: var(--text-primary) !important;
    }

    /* Clean white card look for Streamlit Expanders & Metrics */
    [data-testid="stExpander"] {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
    }
    [data-testid="stMetric"] {
        background-color: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
PAGES: List[Tuple[str, str]] = [
    ("Bottle Inspection", "scan"),
    ("Batch Evaluation", "bar-chart"),
    ("History & Analytics", "history"),
    ("Methodology & Architecture", "book-open"),
]

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Bottle Inspection"
if "inspection_history" not in st.session_state:
    st.session_state["inspection_history"] = []
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "last_input_rgb" not in st.session_state:
    st.session_state["last_input_rgb"] = None
if "last_annotated_rgb" not in st.session_state:
    st.session_state["last_annotated_rgb"] = None
if "last_source_name" not in st.session_state:
    st.session_state["last_source_name"] = ""
if "last_orig_shape" not in st.session_state:
    st.session_state["last_orig_shape"] = ""
if "uploader_nonce" not in st.session_state:
    st.session_state["uploader_nonce"] = 0


def set_page(page_name: str) -> None:
    st.session_state["active_page"] = page_name


# -----------------------------------------------------------------------------
# Cached Config & Inspection Helpers (Preserved Backend Logic)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_config(config_path: str) -> InspectorConfig:
    return InspectorConfig.from_yaml(config_path)


def record_inspection(source_name: str, res: InspectionResult) -> None:
    """Append an actual inspection result to session history."""
    bd = res.bottle_detection
    st.session_state["inspection_history"].insert(
        0,
        {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Source": source_name,
            "Bottle Detected": "Yes" if (bd and bd.is_present) else (bd.status.value if bd else "No"),
            "Bottle Conf": f"{bd.confidence:.0%}" if bd else "0%",
            "Verdict": res.overall_verdict.value,
            "Defects Detected": ", ".join(res.faults_detected) if res.faults_detected else "None",
            "Defect Count": len(res.faults_detected),
            "Latency (ms)": round(res.execution_time_ms, 2),
            "Cap": res.cap.status.value,
            "Fill": res.fill_level.status.value,
            "Label": res.label_present.status.value,
            "Print": res.label_print.status.value,
            "Straight": res.label_straight.status.value,
            "Deformed": res.deformed.status.value,
        },
    )


def get_intermediate_masks(
    canonical_rgb: np.ndarray, result: InspectionResult, config: InspectorConfig
) -> Dict[str, np.ndarray]:
    """Extract intermediate ROI masks strictly when a bottle was inspected."""
    masks: Dict[str, np.ndarray] = {}
    if result.overall_verdict in (
        InspectionVerdict.NO_BOTTLE_DETECTED,
        InspectionVerdict.INVALID_IMAGE,
    ):
        return masks

    c = result.cap.roi
    if c and c.width > 0 and c.height > 0:
        masks["Cap Neck ROI"] = canonical_rgb[c.y : c.y + c.height, c.x : c.x + c.width]

    f = result.fill_level.roi
    if f and f.width > 0 and f.height > 0:
        fill_crop = canonical_rgb[f.y : f.y + f.height, f.x : f.x + f.width]
        fill_gray = cv2.cvtColor(fill_crop, cv2.COLOR_RGB2GRAY)
        _, fill_bin = cv2.threshold(fill_gray, config.fill_level.dark_pixel_max_val, 255, cv2.THRESH_BINARY_INV)
        masks["Fill Meniscus Mask"] = fill_bin

    lp = result.label_print.roi
    if lp and lp.width > 0 and lp.height > 0:
        lp_crop = canonical_rgb[lp.y : lp.y + lp.height, lp.x : lp.x + lp.width]
        lp_green = lp_crop[:, :, 1]
        _, lp_bin = cv2.threshold(lp_green, config.label_print.dark_pixel_threshold, 255, cv2.THRESH_BINARY_INV)
        masks["Print Contrast (Green)"] = lp_bin

    ls = result.label_straight.roi
    if ls and ls.width > 0 and ls.height > 0:
        ls_crop = canonical_rgb[ls.y : ls.y + ls.height, ls.x : ls.x + ls.width]
        ls_green = ls_crop[:, :, 1]
        _, ls_bin = cv2.threshold(ls_green, config.label_straight.binarize_threshold, 255, cv2.THRESH_BINARY)
        masks["Label Border Strip"] = ls_bin

    return masks


def status_style(status: FaultStatus) -> Tuple[str, str, str]:
    """Return (card_css_class, badge_css_class, icon_html) for a FaultStatus."""
    if status == FaultStatus.PASS:
        return "diag-pass", "badge-pass", lucide_icon("check-circle", "#166534", 14)
    if status == FaultStatus.FAIL:
        return "diag-fail", "badge-fail", lucide_icon("x-circle", "#991B1B", 14)
    if status == FaultStatus.UNCERTAIN:
        return "diag-uncertain", "badge-uncertain", lucide_icon("alert-triangle", "#92400E", 14)
    return "diag-skipped", "badge-skipped", lucide_icon("minus-circle", "#334155", 14)


def render_verdict_banner(result: InspectionResult) -> None:
    """Display the prominent overall verdict banner and per-check summary strip."""
    v = result.overall_verdict
    if v == InspectionVerdict.PASS:
        css, icon_name, icon_col = "verdict-pass", "check-circle", "#16A34A"
        headline = "PASS — Conforming Coca-Cola Bottle"
    elif v == InspectionVerdict.FAIL:
        css, icon_name, icon_col = "verdict-fail", "x-circle", "#E53945"
        headline = f"FAIL — Defects Detected ({', '.join(result.faults_detected)})"
    elif v == InspectionVerdict.UNCERTAIN:
        css, icon_name, icon_col = "verdict-uncertain", "alert-triangle", "#D97706"
        headline = "UNCERTAIN — Manual Verification Required"
    elif v == InspectionVerdict.NO_BOTTLE_DETECTED:
        css, icon_name, icon_col = "verdict-nobottle", "x-circle", "#E53945"
        headline = "NO COCA-COLA BOTTLE DETECTED — Inspection Halted"
    else:
        css, icon_name, icon_col = "verdict-nobottle", "alert-triangle", "#E53945"
        headline = "INVALID IMAGE — Inspection Blocked"

    st.markdown(
        f"""
        <div class="verdict-box {css}">
            {lucide_icon(icon_name, icon_col, 24)}
            <div>
                <div class="verdict-title">{headline}</div>
                <div class="verdict-desc">{result.verdict_reason} &bull; Processed in <b>{result.execution_time_ms:.1f} ms</b></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary_cols = st.columns(7)
    bd = result.bottle_detection
    bd_label = bd.status.value if bd else "N/A"
    bd_status = (
        FaultStatus.PASS
        if (bd and bd.is_present)
        else (FaultStatus.UNCERTAIN if (bd and bd.status.value == "UNCERTAIN") else FaultStatus.FAIL)
    )
    items = [
        ("Bottle Gate", bd_label, bd_status),
        ("Cap", result.cap.status.value, result.cap.status),
        ("Fill Level", result.fill_level.status.value, result.fill_level.status),
        ("Label", result.label_present.status.value, result.label_present.status),
        ("Print", result.label_print.status.value, result.label_print.status),
        ("Straightness", result.label_straight.status.value, result.label_straight.status),
        ("Deformation", result.deformed.status.value, result.deformed.status),
    ]
    for col, (lbl, txt, st_val) in zip(summary_cols, items):
        _, badge_cls, icon_svg = status_style(st_val)
        col.markdown(
            f'<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:0.5rem 0.4rem; text-align:center;">'
            f'<div style="font-size:0.71rem; font-weight:600; color:#64748B; margin-bottom:4px;">{lbl}</div>'
            f'<span class="badge {badge_cls}">{icon_svg} {txt}</span></div>',
            unsafe_allow_html=True,
        )


def render_diagnostic_breakdown(result: InspectionResult) -> None:
    """Render all inspection checkpoints in a compact, scannable 2-column grid."""
    checks_meta = [
        ("Cap Presence (T1)", result.cap, "Upper neck closure intensity sum"),
        ("Fill Level (T2 / T3)", result.fill_level, "Meniscus dark pixel count [min .. max]"),
        ("Label Presence (T4)", result.label_present, "Red channel body dark pixel ratio"),
        ("Label Print Quality (T5)", result.label_print, "Green channel contrast print ratio"),
        ("Label Straightness (T6)", result.label_straight, "Upper label border peak horizontal white %"),
        ("Bottle Geometry (T7)", result.deformed, "Contour aspect ratio & Hough shoulder angle"),
    ]

    for row_idx in range(0, len(checks_meta), 2):
        cols = st.columns(2, gap="medium")
        for col, (title, chk, desc) in zip(cols, checks_meta[row_idx : row_idx + 2]):
            card_cls, badge_cls, icon_svg = status_style(chk.status)
            if chk.status == FaultStatus.SKIPPED:
                measured_str = "N/A (Skipped)"
                roi_str = "None"
            else:
                measured_str = f"{chk.metric_value}"
                roi_str = f"{chk.roi.as_tuple()}" if chk.roi else "None"

            col.markdown(
                f"""
                <div class="diag-card {card_cls}">
                    <div style="min-width:0; flex:1;">
                        <div style="font-weight:700; font-size:0.92rem; color:#172033;">{title}</div>
                        <div style="font-size:0.81rem; color:#334155; margin-top:3px;">
                            <b>{chk.message}</b> <span style="color:#64748B;">— {desc}</span>
                        </div>
                        <div class="mono" style="font-size:0.74rem; color:#64748B; margin-top:6px;">
                            Measured: <b style="color:#172033;">{measured_str}</b> &bull;
                            Threshold: <b style="color:#172033;">{chk.threshold}</b> &bull;
                            ROI: <b style="color:#172033;">{roi_str}</b>
                        </div>
                    </div>
                    <div>
                        <span class="badge {badge_cls}">{icon_svg} {chk.status.value}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# -----------------------------------------------------------------------------
# Sophisticated Navy Sidebar (Navigation + Inspection Settings)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"""
        <div class="sb-brand">
            <div class="sb-brand-icon">{lucide_icon("scan", "#FFFFFF", 20)}</div>
            <div>
                <div class="sb-brand-title">Coke Bottle QC</div>
                <div class="sb-brand-sub">Industrial Vision Platform</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-section-label">Navigation</div>', unsafe_allow_html=True)
    for page_name, _icon in PAGES:
        is_active = st.session_state["active_page"] == page_name
        prefix = "▸ " if is_active else "   "
        if st.button(
            f"{prefix}{page_name}",
            key=f"sb_nav_{page_name}",
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            set_page(page_name)
            st.rerun()

    st.markdown("---")
    st.markdown('<div class="sb-section-label">Inspection Settings</div>', unsafe_allow_html=True)

    profile = st.radio(
        "Threshold Profile",
        ["Factory Default (config.yaml)", "Auto-Calibrated (config_calibrated.yaml)", "Manual Threshold Override"],
        index=0,
    )

    if profile == "Auto-Calibrated (config_calibrated.yaml)" and os.path.exists("config_calibrated.yaml"):
        active_config = InspectorConfig.from_yaml("config_calibrated.yaml")
        profile_short = "Auto-Calibrated"
        st.caption("Active: config_calibrated.yaml")
    else:
        default_cfg = load_config("src/bottle_inspector/config.yaml")
        active_config = InspectorConfig.from_dict(default_cfg.raw_dict)
        profile_short = "Manual Override" if profile == "Manual Threshold Override" else "Factory Default"

    enable_bottle_gate = st.checkbox(
        "Bottle Presence Validation",
        value=active_config.bottle_detection.enabled,
        help="Reject empty backgrounds, unrelated objects, and non-Coca-Cola bottles before fault checks run.",
    )
    active_config.bottle_detection.enabled = enable_bottle_gate

    if profile == "Manual Threshold Override":
        st.markdown('<div class="sb-section-label">Manual Calibration</div>', unsafe_allow_html=True)
        active_config.cap.threshold_intensity_sum = st.slider(
            "Cap Intensity Cutoff", 600000.0, 1800000.0, float(active_config.cap.threshold_intensity_sum), 25000.0
        )
        active_config.fill_level.underfilled_threshold = st.slider(
            "Underfilled Max Dark Px", 1000, 4200, int(active_config.fill_level.underfilled_threshold), 100
        )
        active_config.fill_level.overfilled_threshold = st.slider(
            "Overfilled Min Dark Px", 5000, 9000, int(active_config.fill_level.overfilled_threshold), 100
        )
        active_config.label_print.min_print_ratio = st.slider(
            "Min Label Print Ratio", 0.20, 0.85, float(active_config.label_print.min_print_ratio), 0.02
        )
        active_config.label_straight.min_white_percentage = st.slider(
            "Min Straight White %", 15.0, 70.0, float(active_config.label_straight.min_white_percentage), 1.0
        )

    st.markdown("---")
    st.markdown(
        f"""
        <div class="sb-info-card">
            <div style="display:flex;align-items:center;gap:6px;font-weight:700;margin-bottom:4px;">
                {lucide_icon("cpu", "#4FD1C5", 14)} Engine Telemetry
            </div>
            <div><b>Pipeline:</b> 3-Stage CV + Gate</div>
            <div><b>Resolution:</b> 352 &times; 288 px</div>
            <div><b>Runtime:</b> CPU (Zero-GPU)</div>
            <div><b>Baseline:</b> Prasad et al. (2019)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

inspector = BottleInspector(active_config)
detector_ready = inspector.bottle_detector.has_trained_model or not active_config.bottle_detection.enabled


# -----------------------------------------------------------------------------
# Main Dashboard Header
# -----------------------------------------------------------------------------
engine_badge_txt = "Engine Ready" if detector_ready else "Engine Ready (Fallback)"
st.markdown(
    f"""
    <div class="dash-header">
        <div class="dash-header-left">
            <div class="dash-emblem">{lucide_icon("shield-check", "#E53945", 22)}</div>
            <div>
                <h1 class="dash-title">Coke Bottle Detection System</h1>
                <div class="dash-subtitle">Automated Quality Inspection and Fault Detection</div>
            </div>
        </div>
        <div class="dash-header-badges">
            <span class="pill-profile">{lucide_icon("sliders", "#172B4D", 14)} {profile_short}</span>
            <span class="pill-ready"><span class="pill-dot"></span>{engine_badge_txt}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 6 Coordinated Dashboard Statistics Cards (Real Records Only)
# -----------------------------------------------------------------------------
history_records: List[Dict[str, Any]] = st.session_state["inspection_history"]
total_inspected = len(history_records)
passed_count = sum(1 for r in history_records if r["Verdict"] == InspectionVerdict.PASS.value)
failed_count = sum(1 for r in history_records if r["Verdict"] == InspectionVerdict.FAIL.value)
non_bottle_count = sum(
    1
    for r in history_records
    if r["Verdict"] in (InspectionVerdict.NO_BOTTLE_DETECTED.value, InspectionVerdict.INVALID_IMAGE.value, InspectionVerdict.UNCERTAIN.value)
)
total_defects = sum(int(r["Defect Count"]) for r in history_records)
pass_rate_str = f"{(passed_count / total_inspected * 100.0):.1f}%" if total_inspected > 0 else "—"
avg_latency_str = (
    f"{(sum(float(r['Latency (ms)']) for r in history_records) / total_inspected):.1f} ms"
    if total_inspected > 0
    else "—"
)

kpi_specs = [
    ("Total Inspected", str(total_inspected), "Recorded inspections", "layers", "#172B4D", "#E2E8F0", "#172B4D"),
    ("Passed", str(passed_count), "Conforming bottles", "check-circle", "#16A34A", "#DCFCE7", "#16A34A"),
    ("Failed", str(failed_count), f"+{non_bottle_count} non-bottle/uncertain", "x-circle", "#E53945", "#FEE2E2", "#E53945"),
    ("Defects Found", str(total_defects), "Across 7 fault classes", "alert-triangle", "#D97706", "#FEF3C7", "#D97706"),
    ("Pass Rate", pass_rate_str, "Passed / total runs", "shield-check", "#168C91", "#E6F4F5", "#168C91"),
    ("Average Latency", avg_latency_str, "CPU processing time", "clock", "#334155", "#F1F5F9", "#334155"),
]

kpi_cols = st.columns(6, gap="small")
for col, (lbl, val, sub, ic, ic_col, badge_bg, top_col) in zip(kpi_cols, kpi_specs):
    col.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid {top_col};">
            <div class="kpi-top">
                <span class="kpi-label">{lbl}</span>
                <span class="kpi-icon-badge" style="background-color:{badge_bg};">
                    {lucide_icon(ic, ic_col, 16)}
                </span>
            </div>
            <div class="kpi-value">{val}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Top Horizontal Navigation Bar (Synced with Sidebar)
# -----------------------------------------------------------------------------
with st.container(border=True, key="top_nav_bar"):
    nav_cols = st.columns(4, gap="small")
    for col, (page_name, _ic) in zip(nav_cols, PAGES):
        is_active = st.session_state["active_page"] == page_name
        with col:
            if st.button(
                page_name,
                key=f"top_nav_{page_name}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                set_page(page_name)
                st.rerun()


# =============================================================================
# PAGE 1: Bottle Inspection Workspace
# =============================================================================
if st.session_state["active_page"] == "Bottle Inspection":
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="card-header-bar" style="margin-bottom:0.65rem; padding-bottom:0.5rem;">
                <div class="card-header-title">{lucide_icon("upload", "#168C91", 18)} Image Input &amp; Inspection Controls</div>
                <span style="font-size:0.76rem; color:#64748B;">Stage 1 Validation &rarr; Stage 2 Bottle Gate &rarr; Stage 3 Seven-Fault Checks</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        input_mode = st.radio(
            "Select Input Method",
            ["Upload Image", "Dataset Samples", "Camera Capture"],
            horizontal=True,
        )

        raw_bytes: Optional[bytes] = None
        selected_path: Optional[str] = None
        source_label = ""
        orig_dims_str = ""
        validation_error: Optional[str] = None
        preview_rgb: Optional[np.ndarray] = None

        if input_mode == "Upload Image":
            st.markdown(
                f"""
                <div class="upload-banner">
                    {lucide_icon("upload", "#168C91", 20)}
                    <div>
                        <div style="font-weight:600; font-size:0.88rem; color:#172033;">Upload Bottle Image for Inspection</div>
                        <div style="font-size:0.78rem; color:#64748B;">Drag and drop an image below or click Browse files &bull; Supported formats: JPG, JPEG, PNG, BMP, WEBP</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            uploaded = st.file_uploader(
                "Upload bottle image",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                label_visibility="collapsed",
                key=f"uploader_{st.session_state['uploader_nonce']}",
            )
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                source_label = uploaded.name
                rgb_check, validation_error = inspector.validate_and_load_image(raw_bytes)
                if rgb_check is not None:
                    orig_dims_str = f"{rgb_check.shape[1]}×{rgb_check.shape[0]}"
                    preview_rgb = prepare_canonical_image(rgb_check)

        elif input_mode == "Dataset Samples":
            categories = [
                "Normal",
                "MissingBottle",
                "SideBottles",
                "1-UnderFilled",
                "2-OverFilled",
                "3-NoLabel",
                "4-NoLabelPrint",
                "5-LabelNotStraight",
                "6-CapMissing",
                "7-DeformedBottle",
            ]
            c_cat, c_file = st.columns([1, 2], gap="medium")
            with c_cat:
                chosen_cat = st.selectbox("Benchmark Category", categories)
                cat_files = sorted(glob.glob(os.path.join("data", chosen_cat, "*.jpg")))
            with c_file:
                if cat_files:
                    names = [os.path.basename(f) for f in cat_files]
                    chosen_file = st.selectbox("Sample Image", names)
                    selected_path = os.path.join("data", chosen_cat, chosen_file)
                    source_label = f"{chosen_cat}/{chosen_file}"
                    rgb_check, validation_error = inspector.validate_and_load_image(selected_path)
                    if rgb_check is not None:
                        orig_dims_str = f"{rgb_check.shape[1]}×{rgb_check.shape[0]}"
                        preview_rgb = prepare_canonical_image(rgb_check)
                else:
                    st.warning(f"No images found in data/{chosen_cat}")

        else:
            st.caption("Position the bottle upright against a clean light backdrop and capture a frame.")
            cam_file = st.camera_input(
                "Capture image from camera",
                key=f"cam_{st.session_state['uploader_nonce']}",
            )
            if cam_file is not None:
                raw_bytes = cam_file.getvalue()
                source_label = f"camera_{datetime.now().strftime('%H%M%S')}.jpg"
                rgb_check, validation_error = inspector.validate_and_load_image(raw_bytes)
                if rgb_check is not None:
                    orig_dims_str = f"{rgb_check.shape[1]}×{rgb_check.shape[0]}"
                    preview_rgb = prepare_canonical_image(rgb_check)

        # Clear Action Row
        b1, b2, b_info = st.columns([1.3, 1.1, 3.6], gap="small")
        with b1:
            run_btn = st.button("Run Inspection", type="primary", width="stretch")
        with b2:
            clear_btn = st.button("Clear / Reset", type="secondary", width="stretch")
        with b_info:
            if source_label:
                st.markdown(
                    f'<div style="padding:0.45rem 0.75rem; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; font-size:0.82rem; color:#334155;">'
                    f'Selected: <b>{source_label}</b>'
                    f'{f" ({orig_dims_str})" if orig_dims_str else ""}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    if clear_btn:
        st.session_state["last_result"] = None
        st.session_state["last_input_rgb"] = None
        st.session_state["last_annotated_rgb"] = None
        st.session_state["last_source_name"] = ""
        st.session_state["last_orig_shape"] = ""
        st.session_state["uploader_nonce"] += 1
        st.rerun()

    if run_btn:
        if raw_bytes is None and selected_path is None:
            st.warning("Inspection blocked: please upload an image, choose a dataset sample, or capture a camera frame first.")
        else:
            prog = st.progress(12, text="Stage 1/3: Validating image integrity and dimensions...")
            inspect_payload = raw_bytes if raw_bytes is not None else selected_path
            time.sleep(0.04)
            prog.progress(48, text="Stage 2/3: Running Coca-Cola bottle presence gate and localization...")
            res = inspector.inspect(inspect_payload)
            prog.progress(82, text="Stage 3/3: Evaluating all 7 quality criteria and rendering overlays...")

            annotated = inspector.draw_annotated_overlay(preview_rgb, res) if preview_rgb is not None else None
            prog.progress(100, text="Inspection complete.")
            prog.empty()

            st.session_state["last_result"] = res
            st.session_state["last_input_rgb"] = preview_rgb
            st.session_state["last_annotated_rgb"] = annotated
            st.session_state["last_source_name"] = source_label
            st.session_state["last_orig_shape"] = orig_dims_str
            record_inspection(source_label, res)
            st.rerun()

    # Large Side-by-Side Image Viewing Area
    prev_col, out_col = st.columns(2, gap="large")
    with prev_col:
        with st.container(border=True):
            st.markdown(
                f'<div class="card-header-bar"><div class="card-header-title">{lucide_icon("image", "#172B4D", 17)} Input Image Preview</div>'
                f'<span style="font-size:0.75rem;color:#64748B;">Canonical 352&times;288</span></div>',
                unsafe_allow_html=True,
            )
            if preview_rgb is not None:
                st.image(preview_rgb, caption=f"{source_label} ({orig_dims_str})", width="stretch")
            elif validation_error:
                st.error(f"Invalid Image: {validation_error}")
            elif st.session_state["last_input_rgb"] is not None:
                st.image(
                    st.session_state["last_input_rgb"],
                    caption=f"Last Inspected: {st.session_state['last_source_name']}",
                    width="stretch",
                )
            else:
                st.info("Upload or select an image above to preview it here.")

    with out_col:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="card-header-bar">
                    <div class="card-header-title">{lucide_icon("scan", "#E53945", 17)} Annotated Inspection Output</div>
                    <div class="legend-row">
                        <span class="legend-chip" style="color:#166534;background:#DCFCE7;border-color:#86EFAC;">PASS</span>
                        <span class="legend-chip" style="color:#991B1B;background:#FEE2E2;border-color:#FCA5A5;">FAIL</span>
                        <span class="legend-chip" style="color:#92400E;background:#FEF3C7;border-color:#FCD34D;">UNCERTAIN</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            last_res: Optional[InspectionResult] = st.session_state["last_result"]
            last_ann: Optional[np.ndarray] = st.session_state["last_annotated_rgb"]
            if last_res is not None and last_ann is not None:
                st.image(
                    last_ann,
                    caption=f"Verdict: {last_res.overall_verdict.value} | Source: {st.session_state['last_source_name']}",
                    width="stretch",
                )
            elif last_res is not None and last_res.overall_verdict == InspectionVerdict.INVALID_IMAGE:
                st.error(f"Inspection halted: {last_res.verdict_reason}")
            else:
                st.info("Click Run Inspection to visualize detected bottle bounds and inspection ROIs.")

    # Inspection Verdict & Diagnostic Breakdown
    if st.session_state["last_result"] is not None:
        res_active: InspectionResult = st.session_state["last_result"]
        with st.container(border=True):
            st.markdown(
                f'<div class="card-header-bar"><div class="card-header-title">{lucide_icon("shield-check", "#172B4D", 18)} Inspection Results &amp; Verdict</div></div>',
                unsafe_allow_html=True,
            )
            render_verdict_banner(res_active)

            if len(getattr(res_active, "bottles", [])) > 1:
                with st.expander(f"Multi-Bottle Breakdown ({len(res_active.bottles)} bottles detected)", expanded=True):
                    mb_rows = [
                        {
                            "Bottle": f"Bottle #{b.bottle_index}",
                            "Verdict": b.overall_verdict.value,
                            "Confidence": f"{b.bottle_detection.confidence:.0%}",
                            "Cap": b.cap.status.value,
                            "Fill": b.fill_level.status.value,
                            "Label": b.label_present.status.value,
                            "Print": b.label_print.status.value,
                            "Straight": b.label_straight.status.value,
                            "Deform": b.deformed.status.value,
                            "Faults": ", ".join(b.faults_detected) if b.faults_detected else "None",
                        }
                        for b in res_active.bottles
                    ]
                    st.dataframe(pd.DataFrame(mb_rows), width="stretch", hide_index=True)

        bd = res_active.bottle_detection
        if bd is not None:
            with st.expander("Preliminary Bottle Validation Telemetry", expanded=(not bd.is_present)):
                tb1, tb2, tb3, tb4 = st.columns(4)
                tb1.metric("Gate Status", bd.status.value)
                tb2.metric("Confidence", f"{bd.confidence:.1%}")
                tb3.metric("Bottle Center X", f"{bd.center_x} px" if bd.is_present else "—")
                tb4.metric("Sharpness (Laplacian)", f"{bd.sharpness_lap_var:.1f}")
                st.caption(f"Gate Explanation: {bd.reason}")

        st.markdown(
            f'<div style="display:flex;align-items:center;gap:8px;margin:0.5rem 0 0.65rem 0;">'
            f'{lucide_icon("layers", "#168C91", 18)}'
            f'<span style="font-size:1.05rem;font-weight:700;color:#172033;">Diagnostic Checkpoint Breakdown</span></div>',
            unsafe_allow_html=True,
        )
        render_diagnostic_breakdown(res_active)

        if st.session_state["last_input_rgb"] is not None:
            masks = get_intermediate_masks(st.session_state["last_input_rgb"], res_active, active_config)
            if masks:
                with st.expander("Intermediate ROI & Binary Diagnostic Masks", expanded=False):
                    m_cols = st.columns(len(masks))
                    for m_col, (m_name, m_img) in zip(m_cols, masks.items()):
                        m_col.caption(m_name)
                        m_col.image(m_img, width="stretch")


# =============================================================================
# PAGE 2: Batch Evaluation
# =============================================================================
elif st.session_state["active_page"] == "Batch Evaluation":
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="card-header-bar">
                <div class="card-header-title">{lucide_icon("bar-chart", "#168C91", 18)} Automated Batch Quality Evaluation</div>
                <span style="font-size:0.78rem; color:#64748B;">Evaluate full dataset or individual ground-truth folders</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        b_col1, b_col2 = st.columns([2.5, 1.2], gap="medium")
        with b_col1:
            batch_target = st.selectbox(
                "Target Dataset Subset",
                [
                    "Full Dataset (data/)",
                    "Normal",
                    "MissingBottle",
                    "SideBottles",
                    "1-UnderFilled",
                    "2-OverFilled",
                    "3-NoLabel",
                    "4-NoLabelPrint",
                    "5-LabelNotStraight",
                    "6-CapMissing",
                    "7-DeformedBottle",
                ],
            )
        with b_col2:
            st.write("")
            st.write("")
            run_batch = st.button("Execute Batch Evaluation", type="primary", width="stretch")

    if run_batch:
        if batch_target == "Full Dataset (data/)":
            files = sorted(glob.glob(os.path.join("data", "*", "*.jpg")))
        else:
            files = sorted(glob.glob(os.path.join("data", batch_target, "*.jpg")))

        if not files:
            st.error("No images found in the selected target folder.")
        else:
            prog = st.progress(0.0, text="Running batch inspection...")
            batch_rows = []
            t_start = time.perf_counter()

            for idx, fp in enumerate(files):
                folder_name = os.path.basename(os.path.dirname(fp))
                res = inspector.inspect(fp)
                record_inspection(f"{folder_name}/{os.path.basename(fp)}", res)

                if folder_name == "MissingBottle":
                    expected = InspectionVerdict.NO_BOTTLE_DETECTED.value
                    matched = res.overall_verdict == InspectionVerdict.NO_BOTTLE_DETECTED
                elif folder_name in ("Normal", "SideBottles"):
                    expected = InspectionVerdict.PASS.value
                    matched = res.overall_verdict == InspectionVerdict.PASS
                else:
                    expected = InspectionVerdict.FAIL.value
                    matched = res.overall_verdict == InspectionVerdict.FAIL

                batch_rows.append(
                    {
                        "Filename": os.path.basename(fp),
                        "Folder": folder_name,
                        "Expected Verdict": expected,
                        "Actual Verdict": res.overall_verdict.value,
                        "Bottle Conf": f"{res.bottle_detection.confidence:.0%}" if res.bottle_detection else "0%",
                        "Defects Detected": ", ".join(res.faults_detected) if res.faults_detected else "None",
                        "Match": matched,
                        "Latency (ms)": round(res.execution_time_ms, 2),
                    }
                )
                prog.progress((idx + 1) / len(files), text=f"Inspected {idx + 1}/{len(files)} images...")

            elapsed = time.perf_counter() - t_start
            prog.empty()

            df_batch = pd.DataFrame(batch_rows)
            n_total = len(df_batch)
            n_match = int(df_batch["Match"].sum())
            acc = (n_match / n_total) * 100.0
            fps = n_total / max(1e-6, elapsed)

            st.success(f"Evaluated {n_total} images in {elapsed:.2f}s ({(elapsed / n_total) * 1000:.1f} ms/image | {fps:.1f} img/s).")

            m1, m2, m3, m4 = st.columns(4, gap="small")
            m1.metric("Verdict Accuracy", f"{acc:.1f}%")
            m2.metric("Images Evaluated", n_total)
            m3.metric("Matched Ground Truth", f"{n_match} / {n_total}")
            m4.metric("Throughput", f"{fps:.1f} img/s")

            with st.container(border=True):
                verdict_filter = st.radio("Filter Batch Rows", ["All", "Mismatches Only", InspectionVerdict.NO_BOTTLE_DETECTED.value], horizontal=True)
                if verdict_filter == "Mismatches Only":
                    view_df = df_batch[~df_batch["Match"]]
                elif verdict_filter == InspectionVerdict.NO_BOTTLE_DETECTED.value:
                    view_df = df_batch[df_batch["Actual Verdict"] == InspectionVerdict.NO_BOTTLE_DETECTED.value]
                else:
                    view_df = df_batch

                st.dataframe(view_df, width="stretch", hide_index=True)

                csv_buf = io.StringIO()
                df_batch.to_csv(csv_buf, index=False)
                st.download_button(
                    "Export Batch Results (CSV)",
                    data=csv_buf.getvalue(),
                    file_name="batch_inspection_results.csv",
                    mime="text/csv",
                )


# =============================================================================
# PAGE 3: History & Analytics
# =============================================================================
elif st.session_state["active_page"] == "History & Analytics":
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="card-header-bar">
                <div class="card-header-title">{lucide_icon("history", "#172B4D", 18)} Inspection History &amp; Analytics</div>
                <span style="font-size:0.78rem; color:#64748B;">Searchable audit log computed from live session records</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not history_records:
            st.info("No inspections have been recorded in this session yet. Run a bottle inspection or batch evaluation to populate history and charts.")
        else:
            hist_df = pd.DataFrame(history_records)

            f_col1, f_col2, f_col3 = st.columns([2.2, 1.4, 1.0], gap="small")
            with f_col1:
                search_q = st.text_input("Search filename, defect, or verdict", placeholder="e.g. capmissing, Under-Filled, normal...")
            with f_col2:
                verdict_opt = st.selectbox(
                    "Filter by Verdict",
                    ["All", "PASS", "FAIL", InspectionVerdict.NO_BOTTLE_DETECTED.value, "UNCERTAIN", "INVALID IMAGE"],
                )
            with f_col3:
                st.write("")
                st.write("")
                if st.button("Clear History", type="secondary", width="stretch"):
                    st.session_state["inspection_history"] = []
                    st.rerun()

            filtered_hist = hist_df.copy()
            if verdict_opt != "All":
                filtered_hist = filtered_hist[filtered_hist["Verdict"] == verdict_opt]
            if search_q.strip():
                q = search_q.strip().lower()
                mask = (
                    filtered_hist["Source"].str.lower().str.contains(q, na=False)
                    | filtered_hist["Defects Detected"].str.lower().str.contains(q, na=False)
                    | filtered_hist["Verdict"].str.lower().str.contains(q, na=False)
                )
                filtered_hist = filtered_hist[mask]

            st.dataframe(filtered_hist, width="stretch", hide_index=True)

            hist_csv = io.StringIO()
            filtered_hist.to_csv(hist_csv, index=False)
            st.download_button(
                "Download Filtered History (CSV)",
                data=hist_csv.getvalue(),
                file_name="inspection_history.csv",
                mime="text/csv",
            )

    if history_records:
        hist_df = pd.DataFrame(history_records)
        c_chart1, c_chart2 = st.columns(2, gap="large")
        with c_chart1:
            with st.container(border=True):
                st.markdown(
                    f'<div class="card-header-bar"><div class="card-header-title">{lucide_icon("bar-chart", "#168C91", 17)} Verdict Distribution</div></div>',
                    unsafe_allow_html=True,
                )
                st.bar_chart(hist_df["Verdict"].value_counts(), color="#172B4D")

        with c_chart2:
            with st.container(border=True):
                st.markdown(
                    f'<div class="card-header-bar"><div class="card-header-title">{lucide_icon("alert-triangle", "#E53945", 17)} Fault Frequency</div></div>',
                    unsafe_allow_html=True,
                )
                fault_items: List[str] = []
                for d_str in hist_df["Defects Detected"]:
                    if d_str and d_str != "None":
                        fault_items.extend([x.strip() for x in d_str.split(",")])
                if fault_items:
                    st.bar_chart(pd.Series(fault_items).value_counts(), color="#E53945")
                else:
                    st.caption("No faults detected in recorded inspections yet.")


# =============================================================================
# PAGE 4: Methodology & Architecture
# =============================================================================
else:
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="card-header-bar" style="margin-bottom:0.4rem;">
                <div class="card-header-title">{lucide_icon("book-open", "#172B4D", 18)} Three-Stage Pipeline Architecture</div>
                <span style="font-size:0.78rem; color:#64748B;">Deterministic Classical Computer Vision + Bottle Validation Gate</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    s1, s2, s3 = st.columns(3, gap="medium")
    stages = [
        (
            s1,
            "Stage 1: Image Validation",
            "#172B4D",
            "shield-check",
            "Checks file readability, valid image decoding, supported formats, aspect ratio, and minimum dimensions (>= 64×64) before normalizing to 352×288 canonical coordinates.",
        ),
        (
            s2,
            "Stage 2: Bottle Presence & Localization",
            "#168C91",
            "scan",
            "Combines a trained scikit-learn Logistic Regression classifier (evaluated on leak-free splits) with silhouette, sharpness, exposure, and label-independent Coca-Cola cues to reject empty or non-target images.",
        ),
        (
            s3,
            "Stage 3: 7-Fault Quality Inspection",
            "#E53945",
            "layers",
            "Aligns all inspection windows to the localized bottle center and label anchor, evaluating all seven defect categories independently with strict PASS / FAIL / UNCERTAIN / SKIPPED rules.",
        ),
    ]
    for col, st_title, st_col, st_ic, st_body in stages:
        col.markdown(
            f"""
            <div class="surface-card" style="border-top: 4px solid {st_col}; min-height: 175px;">
                <div style="display:flex;align-items:center;gap:8px;font-weight:700;font-size:0.95rem;color:#172033;margin-bottom:0.5rem;">
                    {lucide_icon(st_ic, st_col, 18)} {st_title}
                </div>
                <div style="font-size:0.84rem;color:#475569;line-height:1.55;">{st_body}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="card-header-bar">
                <div class="card-header-title">{lucide_icon("sliders", "#168C91", 18)} Seven Fault Categories &amp; Decision Boundaries</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        spec_rows = [
            {"ID": "T1", "Defect Category": "Missing Cap", "ROI Alignment": "Neck centered on cx", "Method": "Background-normalized grayscale intensity sum", "Decision Boundary": "Normalized sum > 1,170,000"},
            {"ID": "T2", "Defect Category": "Over-Filled", "ROI Alignment": "Meniscus centered on cx", "Method": "Adaptive dark-pixel histogram count", "Decision Boundary": "Dark pixels > 7,500"},
            {"ID": "T3", "Defect Category": "Under-Filled", "ROI Alignment": "Meniscus centered on cx", "Method": "Adaptive dark-pixel histogram count", "Decision Boundary": "Dark pixels < 3,500"},
            {"ID": "T4", "Defect Category": "Missing Label", "ROI Alignment": "Body centered on (cx, label_y)", "Method": "Red channel dark-vs-bright ratio", "Decision Boundary": "Dark pixel ratio > 0.50"},
            {"ID": "T5", "Defect Category": "Blank Label Print", "ROI Alignment": "Body centered on (cx, label_y)", "Method": "Green channel contrast print ratio", "Decision Boundary": "Print ratio < 0.60 (Skipped if no label)"},
            {"ID": "T6", "Defect Category": "Crooked Label", "ROI Alignment": "Upper strip on (cx, label_y)", "Method": "Green channel peak horizontal white %", "Decision Boundary": "Peak row white <= 46.0% (Skipped if no label)"},
            {"ID": "T7", "Defect Category": "Deformed Bottle", "ROI Alignment": "Shoulder centered on cx", "Method": "Morphology, regionprops & signed Hough angles", "Decision Boundary": "Ratio/area anomaly or angle outside [21°, 28.5°]"},
        ]
        st.dataframe(pd.DataFrame(spec_rows), width="stretch", hide_index=True)
