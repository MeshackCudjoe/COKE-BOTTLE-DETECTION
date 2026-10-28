"""
Coca-Cola Bottle Quality Inspection System - High-Performance Interactive Dashboard
Modernized industrial computer vision terminal with:
1. Immersive Full-Screen / Viewfinder Camera Capture with HUD Alignment Guide
2. Interactive Single Bottle Defect Diagnostics (Visual Bounding Boxes, Intermediate Binary Masks)
3. One-Click Quick Sample Test Gallery across all 8 classes
4. Live Dynamic Threshold Calibration & Presets
5. Batch Quality Evaluation & Throughput Analytics
"""

from __future__ import annotations
import os
import sys
import glob
import time
import io
import pandas as pd
import numpy as np
import cv2
from PIL import Image
import streamlit as st

# Ensure root is on python path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.bottle_inspector import BottleInspector, InspectorConfig
from src.bottle_inspector.inspector import (
    inspect_cap,
    inspect_fill_level,
    inspect_label_presence,
    inspect_label_print,
    inspect_label_straight,
    inspect_deformed,
)

# -----------------------------------------------------------------------------
# Page Configuration & Rich Aesthetics
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Coca-Cola Bottle Quality Inspector | Industrial CV",
    page_icon="🍾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject modern typography, sleek dark palette, glowing glassmorphism, and micro-animations
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    code, pre, .mono-text {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Main Background & Ambient Glow */
    .stApp {
        background: radial-gradient(circle at 15% 15%, rgba(220, 20, 40, 0.08) 0%, transparent 40%),
                    radial-gradient(circle at 85% 85%, rgba(0, 230, 118, 0.04) 0%, transparent 40%),
                    #0B0E14;
        color: #E6EDF3;
    }

    /* Header & Branding */
    .brand-container {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 1.2rem 1.8rem;
        background: rgba(22, 27, 34, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        backdrop-filter: blur(16px);
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
    }
    .brand-title {
        font-size: 1.9rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        background: linear-gradient(135deg, #FFFFFF 30%, #FF6B6B 70%, #FE001A 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .brand-subtitle {
        font-size: 0.88rem;
        color: #8B949E;
        margin-top: 0.25rem;
    }
    .system-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(254, 0, 26, 0.12);
        color: #FF4D4D;
        border: 1px solid rgba(254, 0, 26, 0.3);
        padding: 0.35rem 0.85rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.8px;
        text-transform: uppercase;
    }

    /* Status Badges */
    .status-badge-pass {
        background: linear-gradient(135deg, rgba(0, 230, 118, 0.15) 0%, rgba(0, 200, 83, 0.05) 100%);
        color: #00E676;
        padding: 0.8rem 1.6rem;
        border-radius: 12px;
        font-weight: 800;
        font-size: 1.35rem;
        border: 1px solid rgba(0, 230, 118, 0.35);
        display: flex;
        align-items: center;
        gap: 12px;
        box-shadow: 0 0 25px rgba(0, 230, 118, 0.15);
        margin-bottom: 1rem;
        animation: pulsePass 3s infinite alternate;
    }
    .status-badge-fail {
        background: linear-gradient(135deg, rgba(255, 23, 68, 0.2) 0%, rgba(213, 0, 0, 0.08) 100%);
        color: #FF1744;
        padding: 0.8rem 1.6rem;
        border-radius: 12px;
        font-weight: 800;
        font-size: 1.35rem;
        border: 1px solid rgba(255, 23, 68, 0.4);
        display: flex;
        align-items: center;
        gap: 12px;
        box-shadow: 0 0 30px rgba(255, 23, 68, 0.2);
        margin-bottom: 1rem;
        animation: pulseFail 2s infinite alternate;
    }

    @keyframes pulsePass {
        0% { box-shadow: 0 0 15px rgba(0, 230, 118, 0.1); }
        100% { box-shadow: 0 0 30px rgba(0, 230, 118, 0.3); }
    }
    @keyframes pulseFail {
        0% { box-shadow: 0 0 18px rgba(255, 23, 68, 0.15); }
        100% { box-shadow: 0 0 35px rgba(255, 23, 68, 0.4); }
    }

    /* Modern Card Container */
    .glass-card {
        background: rgba(22, 27, 34, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 1.2rem;
        backdrop-filter: blur(12px);
        margin-bottom: 1rem;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .glass-card:hover {
        border-color: rgba(254, 0, 26, 0.3);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
    }

    /* Diagnostics KPI Chip */
    .kpi-chip {
        display: flex;
        flex-direction: column;
        background: rgba(13, 17, 23, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.06);
        padding: 0.8rem 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .kpi-chip-label {
        font-size: 0.72rem;
        color: #8B949E;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .kpi-chip-val {
        font-size: 1.4rem;
        font-weight: 800;
        color: #FFFFFF;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Camera Viewfinder Styling */
    [data-testid="stCameraInput"] {
        width: 100% !important;
        background: rgba(13, 17, 23, 0.8) !important;
        border-radius: 16px !important;
        border: 2px solid rgba(254, 0, 26, 0.4) !important;
        box-shadow: 0 0 30px rgba(254, 0, 26, 0.15) !important;
        overflow: hidden !important;
        padding: 0.5rem !important;
    }
    [data-testid="stCameraInput"] video {
        border-radius: 12px !important;
        width: 100% !important;
        max-height: 580px !important;
        object-fit: contain !important;
    }
    [data-testid="stCameraInput"] button {
        background: linear-gradient(135deg, #FE001A 0%, #B70012 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        letter-spacing: 0.5px !important;
        padding: 0.6rem 1.4rem !important;
        box-shadow: 0 4px 15px rgba(254, 0, 26, 0.4) !important;
        transition: transform 0.15s ease !important;
    }
    [data-testid="stCameraInput"] button:hover {
        transform: scale(1.02) !important;
    }

    /* HUD Reticle Overlay Banner */
    .hud-banner {
        background: linear-gradient(90deg, rgba(254, 0, 26, 0.15) 0%, rgba(0, 229, 255, 0.15) 100%);
        border: 1px dashed rgba(255, 255, 255, 0.2);
        border-radius: 12px;
        padding: 0.8rem 1.2rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    /* Inspection Check Card */
    .check-card {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.75rem 1rem;
        background: rgba(13, 17, 23, 0.6);
        border-radius: 8px;
        margin-bottom: 0.5rem;
        border-left: 4px solid #30363D;
    }
    .check-card-pass {
        border-left: 4px solid #00E676;
    }
    .check-card-fail {
        border-left: 4px solid #FF1744;
        background: rgba(255, 23, 68, 0.05);
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Configuration Loader
# -----------------------------------------------------------------------------
@st.cache_resource
def load_default_config(config_path: str = "src/bottle_inspector/config.yaml") -> InspectorConfig:
    return InspectorConfig.from_yaml(config_path)


# -----------------------------------------------------------------------------
# Visual Overlays & HUD Drawing
# -----------------------------------------------------------------------------
def draw_roi_overlays(image_rgb: np.ndarray, result) -> np.ndarray:
    """Draw color-coded bounding boxes and HUD reticles on the image."""
    overlay = image_rgb.copy()

    rois = [
        ("Cap [T1]", result.cap.roi, result.cap.is_fault),
        ("Fill [T2/T3]", result.fill_level.roi, result.fill_level.is_fault),
        ("Label [T4]", result.label_present.roi, result.label_present.is_fault),
        ("Print [T5]", result.label_print.roi, result.label_print.is_fault),
        ("Straight [T6]", result.label_straight.roi, result.label_straight.is_fault),
    ]

    for name, bbox, is_fault in rois:
        if bbox is None:
            continue
        # Neon red (fault) or neon green (pass)
        color = (255, 23, 68) if is_fault else (0, 230, 118)
        x1, y1 = bbox.x, bbox.y
        x2, y2 = bbox.x + bbox.width, bbox.y + bbox.height

        # Draw tech corner brackets (HUD aesthetic)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        corner_len = min(12, bbox.width // 4, bbox.height // 4)
        cv2.line(overlay, (x1, y1), (x1 + corner_len, y1), (255, 255, 255), 2)
        cv2.line(overlay, (x1, y1), (x1, y1 + corner_len), (255, 255, 255), 2)
        cv2.line(overlay, (x2, y2), (x2 - corner_len, y2), (255, 255, 255), 2)
        cv2.line(overlay, (x2, y2), (x2, y2 - corner_len), (255, 255, 255), 2)

        # Label tag
        tag_text = f"{name}: {'FAIL' if is_fault else 'OK'}"
        cv2.putText(
            overlay,
            tag_text,
            (x1, max(y1 - 6, 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    return overlay


def draw_hud_alignment_guide(target_shape: tuple = (288, 352, 3)) -> np.ndarray:
    """Generate a high-tech synthetic alignment reticle guide for bottle positioning."""
    h, w = target_shape[:2]
    guide = np.zeros((h, w, 3), dtype=np.uint8)

    # Ambient grid
    for y in range(0, h, 40):
        cv2.line(guide, (0, y), (w, y), (20, 26, 35), 1)
    for x in range(0, w, 40):
        cv2.line(guide, (x, 0), (x, h), (20, 26, 35), 1)

    # Central alignment axis
    cv2.line(guide, (w // 2, 0), (w // 2, h), (40, 50, 70), 1, cv2.LINE_AA)

    # Cap alignment target box
    cv2.rectangle(guide, (116, 0), (232, 52), (0, 229, 255), 1)
    cv2.putText(guide, "CAP TARGET (TOP)", (120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 229, 255), 1)

    # Fill line range
    cv2.line(guide, (117, 95), (237, 95), (255, 171, 0), 1)
    cv2.line(guide, (117, 140), (237, 140), (255, 171, 0), 1)
    cv2.putText(guide, "FILL MENISCUS ZONE", (120, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 171, 0), 1)

    # Label target box
    cv2.rectangle(guide, (100, 170), (270, 240), (255, 64, 129), 1)
    cv2.putText(guide, "LABEL ZONE (CENTER)", (120, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 64, 129), 1)

    # Outer bottle silhouette reference
    pts = np.array([[120, 10], [232, 10], [240, 60], [260, 160], [260, 275], [92, 275], [92, 160], [112, 60]], np.int32)
    cv2.polylines(guide, [pts], isClosed=True, color=(60, 75, 100), thickness=1)

    return guide


def get_roi_visualizations(image_bgr: np.ndarray, result, config: InspectorConfig):
    """Generate intermediate debug crops/masks for visualization."""
    crops = {}
    # Cap crop
    c = result.cap.roi
    if c and c.width > 0 and c.height > 0:
        crops["Cap Neck ROI"] = cv2.cvtColor(image_bgr[c.y : c.y + c.height, c.x : c.x + c.width], cv2.COLOR_BGR2RGB)

    # Fill crop & binary
    f = result.fill_level.roi
    if f and f.width > 0 and f.height > 0:
        fill_crop = image_bgr[f.y : f.y + f.height, f.x : f.x + f.width]
        fill_gray = cv2.cvtColor(fill_crop, cv2.COLOR_BGR2GRAY)
        _, fill_bin = cv2.threshold(fill_gray, config.fill_level.dark_pixel_max_val, 255, cv2.THRESH_BINARY_INV)
        crops["Fill Dark Mask"] = fill_bin

    # Label print crop & mask
    lp = result.label_print.roi
    if lp and lp.width > 0 and lp.height > 0:
        lp_crop = image_bgr[lp.y : lp.y + lp.height, lp.x : lp.x + lp.width]
        lp_gray = cv2.cvtColor(lp_crop, cv2.COLOR_BGR2GRAY)
        _, lp_bin = cv2.threshold(lp_gray, config.label_print.dark_pixel_threshold, 255, cv2.THRESH_BINARY)
        crops["Logo Print Mask"] = lp_bin

    # Label straight green channel thresholded
    ls = result.label_straight.roi
    if ls and ls.width > 0 and ls.height > 0:
        ls_crop = image_bgr[ls.y : ls.y + ls.height, ls.x : ls.x + ls.width]
        ls_green = ls_crop[:, :, 1]
        _, ls_bin = cv2.threshold(ls_green, config.label_straight.binarize_threshold, 255, cv2.THRESH_BINARY)
        crops["Straight Edge Mask"] = ls_bin

    return crops


# -----------------------------------------------------------------------------
# Sidebar Configuration & Dynamic Tuning
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 1rem;">
        <span style="font-size: 1.6rem;">⚙️</span>
        <span style="font-size: 1.2rem; font-weight: 700; color: #FFFFFF;">System Control</span>
    </div>
    """, unsafe_allow_html=True)

    config_source = st.radio(
        "Threshold Profile:",
        ["Default Factory (config.yaml)", "Auto-Calibrated (config_calibrated.yaml)", "🎛️ Manual Threshold Tuning"],
        index=0,
    )

    if config_source == "Auto-Calibrated (config_calibrated.yaml)" and os.path.exists("config_calibrated.yaml"):
        active_config = InspectorConfig.from_yaml("config_calibrated.yaml")
        st.success("Loaded auto-calibrated optimal thresholds")
    else:
        active_config = load_default_config()

    if config_source == "🎛️ Manual Threshold Tuning":
        st.markdown("---")
        st.markdown("#### Dynamic Parameter Override")
        cap_thresh = st.slider(
            "Cap Intensity Cutoff",
            min_value=500000.0,
            max_value=2000000.0,
            value=float(active_config.cap.threshold_intensity_sum),
            step=25000.0,
        )
        under_thresh = st.slider(
            "Underfilled Min Pixels",
            min_value=500,
            max_value=4000,
            value=int(active_config.fill_level.underfilled_threshold),
            step=100,
        )
        over_thresh = st.slider(
            "Overfilled Max Pixels",
            min_value=4000,
            max_value=7000,
            value=int(active_config.fill_level.overfilled_threshold),
            step=100,
        )
        print_thresh = st.slider(
            "Min Logo Print Ratio",
            min_value=0.05,
            max_value=0.60,
            value=float(active_config.label_print.min_print_ratio),
            step=0.01,
        )
        straight_thresh = st.slider(
            "Min Label Straight White %",
            min_value=5.0,
            max_value=25.0,
            value=float(active_config.label_straight.min_white_percentage),
            step=0.5,
        )

        active_config.cap.threshold_intensity_sum = cap_thresh
        active_config.fill_level.underfilled_threshold = under_thresh
        active_config.fill_level.overfilled_threshold = over_thresh
        active_config.label_print.min_print_ratio = print_thresh
        active_config.label_straight.min_white_percentage = straight_thresh

    st.markdown("---")
    st.markdown("""
    <div style="font-size: 0.8rem; color: #8B949E; line-height: 1.5;">
        <b>Engine:</b> OpenCV 4.8 + NumPy + SciPy<br>
        <b>Target Standard:</b> 352 × 288 px @ ~65 FPS<br>
        <b>Attribution:</b> Prem Prasad et al. (2019)
    </div>
    """, unsafe_allow_html=True)

inspector = BottleInspector(active_config)


# -----------------------------------------------------------------------------
# Top Branding Banner
# -----------------------------------------------------------------------------
st.markdown("""
<div class="brand-container">
    <div>
        <h1 class="brand-title">COCA-COLA QUALITY VISION TERMINAL</h1>
        <div class="brand-subtitle">Automated High-Speed Classical Vision Pipeline for Bottling Defect Inspection</div>
    </div>
    <div style="display: flex; gap: 10px; align-items: center;">
        <span class="system-pill">LIVE ENGINE ACTIVE</span>
        <span class="system-pill" style="color: #00E5FF; border-color: rgba(0, 229, 255, 0.3); background: rgba(0, 229, 255, 0.1);">6 CHECKS ENABLED</span>
    </div>
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Main Tabs
# -----------------------------------------------------------------------------
tab_camera, tab_samples, tab_batch, tab_arch = st.tabs([
    "📸 Live Camera & Viewfinder",
    "🔍 Sample Dataset Inspection",
    "📊 Batch Quality Analytics",
    "📖 Vision Architecture",
])


# =============================================================================
# TAB 1: Live Camera & Full-Screen Viewfinder
# =============================================================================
with tab_camera:
    st.markdown("""
    <div class="hud-banner">
        <div>
            <b style="color: #FFFFFF; font-size: 1.05rem;">🎯 Optical Inspection Viewfinder</b><br>
            <span style="color: #8B949E; font-size: 0.85rem;">Hold the Coca-Cola bottle upright in the center against a light background, filling the frame from top to bottom.</span>
        </div>
        <div style="display: flex; gap: 8px;">
            <span class="system-pill" style="color: #00E676; border-color: rgba(0,230,118,0.3); background: rgba(0,230,118,0.1);">CAMERA READY</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Layout toggle: Full-Width Immersive Viewfinder vs Side-by-Side View
    col_view_opt, col_guide_opt = st.columns([1, 1])
    with col_view_opt:
        view_mode = st.radio(
            "Camera Viewport Mode:",
            ["🖥️ Full-Width Viewfinder (Expansive)", "◫ Side-by-Side Terminal"],
            horizontal=True,
        )
    with col_guide_opt:
        show_guide = st.checkbox("Show HUD Target Alignment Reticle Guide", value=True)

    if show_guide:
        with st.expander("📐 Viewfinder Bottle Alignment Overlay Guide", expanded=False):
            guide_img = draw_hud_alignment_guide()
            st.image(guide_img, caption="Align bottle with target zones: Cap at Top, Fill Meniscus in Orange Zone, Label in Pink Zone", use_container_width=True)

    captured_image_bytes = None

    if view_mode == "🖥️ Full-Width Viewfinder (Expansive)":
        # Full width layout
        camera_file = st.camera_input("Capture Coca-Cola Bottle for Inspection", key="cam_full")
        if camera_file is not None:
            captured_image_bytes = camera_file.read()
    else:
        # Split layout
        c_cam, c_prev = st.columns([1, 1], gap="large")
        with c_cam:
            camera_file = st.camera_input("Capture Bottle", key="cam_split")
            if camera_file is not None:
                captured_image_bytes = camera_file.read()
        with c_prev:
            if captured_image_bytes is None:
                st.info("💡 Position your Coke bottle in front of the camera on the left and click **Take Photo** to execute real-time inspection.")
                st.image(draw_hud_alignment_guide(), caption="Reference Alignment Blueprint", use_container_width=True)

    # Process captured camera image
    if captured_image_bytes is not None:
        st.markdown("---")
        st.markdown("### 🔬 Optical Inspection Results")

        nparr = np.frombuffer(captured_image_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_bgr is not None:
            orig_h, orig_w = img_bgr.shape[:2]
            # Normalize to canonical conveyor resolution (352x288)
            if (orig_h, orig_w) != (288, 352):
                img_bgr = cv2.resize(img_bgr, (352, 288), interpolation=cv2.INTER_AREA)

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            t0 = time.perf_counter()
            result = inspector.inspect(img_rgb)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            # Status Banner
            if result.is_conforming:
                st.markdown("""
                <div class="status-badge-pass">
                    <span style="font-size: 2rem;">✅</span>
                    <div>
                        <div>CONFORMING BOTTLE — APPROVED FOR CONVEYOR</div>
                        <div style="font-size: 0.9rem; font-weight: 500; opacity: 0.9;">All 6 quality metrics conform within tolerances. Zero defects detected.</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                faults_str = " • ".join(result.faults_detected)
                st.markdown(f"""
                <div class="status-badge-fail">
                    <span style="font-size: 2rem;">❌</span>
                    <div>
                        <div>BOTTLE REJECTED — DEFECTS DETECTED</div>
                        <div style="font-size: 0.95rem; font-weight: 600; opacity: 0.95;">Detected Faults: {faults_str}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Telemetry KPI Strip
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(f'<div class="kpi-chip"><span class="kpi-chip-label">Latency</span><span class="kpi-chip-val">{dt_ms:.1f} ms</span></div>', unsafe_allow_html=True)
            k2.markdown(f'<div class="kpi-chip"><span class="kpi-chip-label">Checks Passed</span><span class="kpi-chip-val">{6 - len(result.faults_detected)} / 6</span></div>', unsafe_allow_html=True)
            k3.markdown(f'<div class="kpi-chip"><span class="kpi-chip-label">Input Resolution</span><span class="kpi-chip-val">{orig_w}×{orig_h}</span></div>', unsafe_allow_html=True)
            k4.markdown(f'<div class="kpi-chip"><span class="kpi-chip-label">Overall Status</span><span class="kpi-chip-val" style="color: {"#00E676" if result.is_conforming else "#FF1744"}">{"PASS" if result.is_conforming else "REJECT"}</span></div>', unsafe_allow_html=True)

            st.write("")

            # Main Result Display
            disp_col1, disp_col2 = st.columns([1, 1], gap="medium")
            with disp_col1:
                st.markdown("#### 🎯 Color-Coded HUD Overlays")
                overlay_rgb = draw_roi_overlays(img_rgb, result)
                st.image(overlay_rgb, use_container_width=True)

            with disp_col2:
                st.markdown("#### 📋 Diagnostic Breakdown by Checkpoint")

                checks = [
                    ("Cap Presence", result.cap.is_fault, f"Intensity Sum: {result.cap.metric_value:,.0f}", f"Threshold > {active_config.cap.threshold_intensity_sum:,.0f}", result.cap.message),
                    ("Liquid Fill Level", result.fill_level.is_fault, f"Dark Pixels: {result.fill_level.metric_value:,.0f}", f"Nominal: [{active_config.fill_level.underfilled_threshold} .. {active_config.fill_level.overfilled_threshold}]", result.fill_level.message),
                    ("Label Presence", result.label_present.is_fault, f"Dark Ratio: {result.label_present.metric_value:.3f}", f"Max Dark Ratio: {active_config.label.dark_pixel_threshold}", result.label_present.message),
                    ("Logo Print Quality", result.label_print.is_fault, f"Print Ratio: {result.label_print.metric_value:.3f}", f"Min Ratio: {active_config.label_print.min_print_ratio}", result.label_print.message),
                    ("Label Straightness", result.label_straight.is_fault, f"White %: {result.label_straight.metric_value:.2f}%", f"Min White: {active_config.label_straight.min_white_percentage}%", result.label_straight.message),
                    ("Bottle Geometry", result.deformed.is_fault, f"Aspect Ratio: {result.deformed.metric_value:.3f}", "Ellipse & Hough Invariance", result.deformed.message),
                ]

                for name, is_fault, val_str, thresh_str, msg in checks:
                    card_class = "check-card-fail" if is_fault else "check-card-pass"
                    badge_icon = "❌ FAIL" if is_fault else "✅ PASS"
                    badge_color = "#FF1744" if is_fault else "#00E676"
                    st.markdown(f"""
                    <div class="check-card {card_class}">
                        <div>
                            <b style="color: #FFFFFF;">{name}</b><br>
                            <span style="font-size: 0.8rem; color: #8B949E;">{val_str} &bull; {thresh_str}</span>
                        </div>
                        <div style="text-align: right;">
                            <span style="color: {badge_color}; font-weight: 700; font-size: 0.85rem;">{badge_icon}</span><br>
                            <span style="font-size: 0.75rem; color: #8B949E;">{msg}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            # Intermediate Diagnostic Masks
            st.markdown("#### 🔬 Intermediate ROI Masks")
            vis_crops = get_roi_visualizations(img_bgr, result, active_config)
            r_cols = st.columns(4)
            for idx, (label, crop) in enumerate(vis_crops.items()):
                with r_cols[idx]:
                    st.caption(f"**{label}**")
                    st.image(crop, use_container_width=True)


# =============================================================================
# TAB 2: Sample Dataset Browser & File Upload
# =============================================================================
with tab_samples:
    st.markdown("### 📂 Benchmarking & Sample Image Inspection")
    st.write("Test the inspection pipeline against ground-truth dataset bottles across all 8 classes, or upload custom local image files.")

    sample_mode = st.radio("Source:", ["📁 Pre-Packaged Benchmark Samples", "📤 Upload Image File"], horizontal=True)

    img_bgr_sample = None
    img_name_sample = "sample"

    if sample_mode == "📁 Pre-Packaged Benchmark Samples":
        # Quick-click category chips
        col_cat, col_img = st.columns([1, 2])
        classes = [
            "Normal",
            "6-CapMissing",
            "1-UnderFilled",
            "2-OverFilled",
            "3-NoLabel",
            "4-NoLabelPrint",
            "5-LabelNotStraight",
            "7-DeformedBottle",
        ]
        with col_cat:
            selected_class = st.selectbox("Defect Category", classes)
            sample_files = sorted(glob.glob(os.path.join("data", selected_class, "*.jpg")))

        with col_img:
            if sample_files:
                sample_names = [os.path.basename(f) for f in sample_files]
                selected_name = st.selectbox("Sample Image", sample_names)
                sample_path = os.path.join("data", selected_class, selected_name)
                img_bgr_sample = cv2.imread(sample_path)
                img_name_sample = f"{selected_class}/{selected_name}"
    else:
        uploaded_file = st.file_uploader("Choose a Coke Bottle Image (JPG/PNG)", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            nparr = np.frombuffer(uploaded_file.read(), np.uint8)
            img_bgr_sample = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            img_name_sample = uploaded_file.name

    if img_bgr_sample is not None:
        # Resize if necessary
        if img_bgr_sample.shape[:2] != (288, 352):
            img_bgr_sample = cv2.resize(img_bgr_sample, (352, 288), interpolation=cv2.INTER_AREA)

        img_rgb_sample = cv2.cvtColor(img_bgr_sample, cv2.COLOR_BGR2RGB)

        t0 = time.perf_counter()
        res_sample = inspector.inspect(img_rgb_sample)
        dt_sample_ms = (time.perf_counter() - t0) * 1000.0

        st.markdown("---")
        if res_sample.is_conforming:
            st.markdown(f'<div class="status-badge-pass">✅ PASS — Conforming Bottle ({img_name_sample})</div>', unsafe_allow_html=True)
        else:
            faults = ", ".join(res_sample.faults_detected)
            st.markdown(f'<div class="status-badge-fail">❌ REJECT — Faults Detected: {faults} ({img_name_sample})</div>', unsafe_allow_html=True)

        c1, c2 = st.columns([1, 1], gap="medium")
        with c1:
            st.markdown("#### Inspection ROI Bounding Boxes")
            st.image(draw_roi_overlays(img_rgb_sample, res_sample), use_container_width=True)
        with c2:
            st.markdown("#### Intermediate Binary Diagnostic Masks")
            vis_crops = get_roi_visualizations(img_bgr_sample, res_sample, active_config)
            r_c1, r_c2 = st.columns(2)
            crop_items = list(vis_crops.items())
            for i, (l, c) in enumerate(crop_items[:2]):
                with r_c1:
                    st.caption(l)
                    st.image(c, use_container_width=True)
            for i, (l, c) in enumerate(crop_items[2:]):
                with r_c2:
                    st.caption(l)
                    st.image(c, use_container_width=True)

        # Telemetry Table
        st.markdown("#### Diagnostic Telemetry")
        table_rows = [
            {"Check": "Cap Missing", "Fault": res_sample.cap.is_fault, "Measured": f"{res_sample.cap.metric_value:,.0f}", "Threshold": f"> {active_config.cap.threshold_intensity_sum:,.0f}", "Verdict": res_sample.cap.message},
            {"Check": "Fill Level", "Fault": res_sample.fill_level.is_fault, "Measured": f"{res_sample.fill_level.metric_value:,.0f} dark px", "Threshold": f"[{active_config.fill_level.underfilled_threshold} .. {active_config.fill_level.overfilled_threshold}]", "Verdict": res_sample.fill_level.message},
            {"Check": "Label Missing", "Fault": res_sample.label_present.is_fault, "Measured": f"{res_sample.label_present.metric_value:.3f}", "Threshold": f"> {active_config.label.dark_pixel_threshold}", "Verdict": res_sample.label_present.message},
            {"Check": "Label Print", "Fault": res_sample.label_print.is_fault, "Measured": f"{res_sample.label_print.metric_value:.3f}", "Threshold": f"< {active_config.label_print.min_print_ratio}", "Verdict": res_sample.label_print.message},
            {"Check": "Label Straight", "Fault": res_sample.label_straight.is_fault, "Measured": f"{res_sample.label_straight.metric_value:.2f}%", "Threshold": f"<= {active_config.label_straight.min_white_percentage}%", "Verdict": res_sample.label_straight.message},
            {"Check": "Deformed", "Fault": res_sample.deformed.is_fault, "Measured": f"{res_sample.deformed.metric_value:.3f}", "Threshold": "Structural Asymmetry", "Verdict": res_sample.deformed.message},
        ]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True)


# =============================================================================
# TAB 3: Batch Quality Analytics
# =============================================================================
with tab_batch:
    st.markdown("### 📊 Automated High-Throughput Batch Quality Evaluation")
    st.write("Evaluate detection accuracy, latency, and confusion metrics across the entire dataset or selected defect folders.")

    col_b1, col_b2 = st.columns([2, 1])
    with col_b1:
        batch_folder = st.selectbox(
            "Evaluation Target:",
            ["Full Dataset (data/)", "Normal (Golden Samples)", "6-CapMissing", "1-UnderFilled", "2-OverFilled", "3-NoLabel", "4-NoLabelPrint", "5-LabelNotStraight", "7-DeformedBottle"]
        )
    with col_b2:
        st.write("")
        st.write("")
        run_batch = st.button("🚀 Execute Batch Run", type="primary", use_container_width=True)

    if run_batch:
        if batch_folder == "Full Dataset (data/)":
            pattern = os.path.join("data", "*", "*.jpg")
        else:
            folder_clean = batch_folder.split(" ")[0]
            pattern = os.path.join("data", folder_clean, "*.jpg")

        files = sorted(glob.glob(pattern))

        if not files:
            st.error("No images found for the selected path.")
        else:
            prog = st.progress(0.0)
            status_placeholder = st.empty()
            records = []

            start_t = time.perf_counter()
            for idx, p in enumerate(files):
                folder_name = os.path.basename(os.path.dirname(p))
                expected_conforming = (folder_name == "Normal")

                res = inspector.inspect(p)

                records.append({
                    "Filename": os.path.basename(p),
                    "Category": folder_name,
                    "Expected": "Conforming" if expected_conforming else "Faulty",
                    "Detected": "Conforming" if res.is_conforming else "Faulty",
                    "Match": (res.is_conforming == expected_conforming),
                    "Faults Found": ", ".join(res.faults_detected) if res.faults_detected else "None",
                    "Latency (ms)": round(res.execution_time_ms, 2),
                })
                prog.progress((idx + 1) / len(files))
                status_placeholder.text(f"Processing ({idx + 1}/{len(files)}): {os.path.basename(p)}")

            total_elapsed = time.perf_counter() - start_t
            df = pd.DataFrame(records)

            n_total = len(df)
            n_correct = int(df["Match"].sum())
            acc = (n_correct / n_total) * 100.0
            fps = n_total / total_elapsed

            st.success(f"Batch completed in {total_elapsed:.2f} seconds ({total_elapsed / n_total * 1000:.1f} ms/bottle)")

            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(f'<div class="kpi-chip"><span class="kpi-chip-label">Accuracy</span><span class="kpi-chip-val" style="color: #00E676">{acc:.1f}%</span></div>', unsafe_allow_html=True)
            k2.markdown(f'<div class="kpi-chip"><span class="kpi-chip-label">Total Bottles</span><span class="kpi-chip-val">{n_total}</span></div>', unsafe_allow_html=True)
            k3.markdown(f'<div class="kpi-chip"><span class="kpi-chip-label">Correct</span><span class="kpi-chip-val">{n_correct} / {n_total}</span></div>', unsafe_allow_html=True)
            k4.markdown(f'<div class="kpi-chip"><span class="kpi-chip-label">Throughput</span><span class="kpi-chip-val">{fps:.1f} FPS</span></div>', unsafe_allow_html=True)

            st.markdown("#### Inspection Log Table")
            filter_mode = st.radio("Display Filter:", ["Show All", "Only Mismatches/Errors", "Only Conforming"], horizontal=True)
            if filter_mode == "Only Mismatches/Errors":
                filtered_df = df[~df["Match"]]
            elif filter_mode == "Only Conforming":
                filtered_df = df[df["Detected"] == "Conforming"]
            else:
                filtered_df = df

            st.dataframe(filtered_df, use_container_width=True)

            csv_buf = io.StringIO()
            df.to_csv(csv_buf, index=False)
            st.download_button(
                "📥 Export Batch Telemetry CSV",
                data=csv_buf.getvalue(),
                file_name="batch_quality_inspection.csv",
                mime="text/csv",
            )


# =============================================================================
# TAB 4: Pipeline Architecture & Technical Documentation
# =============================================================================
with tab_arch:
    st.markdown("### 🏭 Industrial Computer Vision Pipeline Specification")
    st.markdown("""
    This system ports and parameterizes the classical image processing defect detection engine originally
    authored by **Prem Prasad, Manju Basavaraj, and Oliver Sehou (2019)** for automated bottling inspection.

    #### The 6 Inspection Modules & Physical Criteria:

    | Fault ID | Checkpoint | Crop Region (H×W) | Algorithmic Method | Decision Boundary |
    |---|---|---|---|---|
    | **T1** | **Missing Cap** | Neck Closure ($52 \\times 116$) | Grayscale Intensity Sum | Missing when Ambient Light Sum $> 1,170,000$ |
    | **T2 / T3** | **Fill Level** | Meniscus ($115 \\times 120$) | Dark Pixel Histogram Count | Underfilled $< 3,500$ px; Overfilled $> 5,500$ px |
    | **T4** | **Missing Label** | Body ($116 \\times 125$) | Red/Gray Inversion Threshold | Missing when Dark Pixel Ratio $> 0.50$ |
    | **T5** | **Blank Label Print** | Script Window ($116 \\times 125$) | Logo White Pixel Ratio | Blank when Print Ratio $< 0.30$ |
    | **T6** | **Crooked Label** | Upper Edge Strip ($25 \\times 125$) | Green Channel White % | Tilted when Edge White $\% \\le 11.5\%$ |
    | **T7** | **Deformed Bottle** | Sidewall ($115 \\times 140$) | Binary Hole Fill + Regionprops | Deformed when Axis Ratio or Area Deviates |

    ---
    *Maintained under MIT License with full attribution to original authors.*
    """)
