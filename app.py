"""
Coca-Cola Bottle Quality Inspection System - Interactive Demo App
Streamlit application supporting:
1. Single Image Inspection (ROI bounding boxes, intermediate masks, diagnostic metrics)
2. Interactive Threshold Tuning & Calibration Preset Switching
3. Batch Evaluation & Quality Analytics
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
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Coca-Cola Bottle Quality Inspector",
    page_icon="🍾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #F40009;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #555555;
        margin-bottom: 1.5rem;
    }
    .status-badge-pass {
        background-color: #D4EDDA;
        color: #155724;
        padding: 0.5rem 1.2rem;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.3rem;
        display: inline-block;
        border: 1px solid #C3E6CB;
    }
    .status-badge-fail {
        background-color: #F8D7DA;
        color: #721C24;
        padding: 0.5rem 1.2rem;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.3rem;
        display: inline-block;
        border: 1px solid #F5C6CB;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-left: 4px solid #F40009;
        padding: 0.8rem 1rem;
        border-radius: 4px;
        margin-bottom: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
@st.cache_resource
def load_default_config(config_path: str = "src/bottle_inspector/config.yaml") -> InspectorConfig:
    return InspectorConfig.from_yaml(config_path)


def draw_roi_overlays(image_rgb: np.ndarray, result) -> np.ndarray:
    """Draw color-coded bounding boxes on the original image for each checked ROI."""
    overlay = image_rgb.copy()

    # Define ROIs and their fault status
    rois = [
        ("Cap", result.cap.roi, result.cap.is_fault),
        ("Fill", result.fill_level.roi, result.fill_level.is_fault),
        ("Label", result.label_present.roi, result.label_present.is_fault),
        ("Print", result.label_print.roi, result.label_print.is_fault),
        ("Straight", result.label_straight.roi, result.label_straight.is_fault),
    ]

    for name, bbox, is_fault in rois:
        if bbox is None:
            continue
        color = (244, 0, 9) if is_fault else (34, 139, 34)  # Red for fault, Green for normal
        x1, y1 = bbox.x, bbox.y
        x2, y2 = bbox.x + bbox.width, bbox.y + bbox.height
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            overlay,
            f"{name}: {'FAIL' if is_fault else 'PASS'}",
            (x1, max(y1 - 6, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

    return overlay


def get_roi_visualizations(image_bgr: np.ndarray, result, config: InspectorConfig):
    """Generate intermediate debug crops/masks for visualization."""
    crops = {}
    # Cap crop
    c = result.cap.roi
    if c and c.width > 0 and c.height > 0:
        crops["Cap Crop"] = cv2.cvtColor(image_bgr[c.y : c.y + c.height, c.x : c.x + c.width], cv2.COLOR_BGR2RGB)

    # Fill crop & binary
    f = result.fill_level.roi
    if f and f.width > 0 and f.height > 0:
        fill_crop = image_bgr[f.y : f.y + f.height, f.x : f.x + f.width]
        fill_gray = cv2.cvtColor(fill_crop, cv2.COLOR_BGR2GRAY)
        _, fill_bin = cv2.threshold(fill_gray, config.fill_level.dark_pixel_max_val, 255, cv2.THRESH_BINARY_INV)
        crops["Fill Mask"] = fill_bin

    # Label print crop & mask
    lp = result.label_print.roi
    if lp and lp.width > 0 and lp.height > 0:
        lp_crop = image_bgr[lp.y : lp.y + lp.height, lp.x : lp.x + lp.width]
        lp_gray = cv2.cvtColor(lp_crop, cv2.COLOR_BGR2GRAY)
        _, lp_bin = cv2.threshold(lp_gray, config.label_print.dark_pixel_threshold, 255, cv2.THRESH_BINARY)
        crops["Print Mask"] = lp_bin

    # Label straight green channel thresholded
    ls = result.label_straight.roi
    if ls and ls.width > 0 and ls.height > 0:
        ls_crop = image_bgr[ls.y : ls.y + ls.height, ls.x : ls.x + ls.width]
        ls_green = ls_crop[:, :, 1]
        _, ls_bin = cv2.threshold(ls_green, config.label_straight.binarize_threshold, 255, cv2.THRESH_BINARY)
        crops["Straight Mask"] = ls_bin

    return crops


# -----------------------------------------------------------------------------
# Sidebar Configuration
# -----------------------------------------------------------------------------
st.sidebar.markdown("## ⚙️ Inspector Settings")

config_source = st.sidebar.radio(
    "Configuration Preset:",
    ["Default (config.yaml)", "Calibrated (config_calibrated.yaml)", "Custom Tuning"],
    index=0,
)

if config_source == "Calibrated (config_calibrated.yaml)" and os.path.exists("config_calibrated.yaml"):
    active_config = InspectorConfig.from_yaml("config_calibrated.yaml")
    st.sidebar.success("Loaded auto-calibrated thresholds!")
else:
    active_config = load_default_config()

# Custom tuning sliders
if config_source == "Custom Tuning":
    st.sidebar.markdown("### 🎛️ Tune Thresholds")
    cap_thresh = st.sidebar.slider(
        "Cap Missing Intensity Sum",
        min_value=500000.0,
        max_value=2000000.0,
        value=float(active_config.cap.threshold_intensity_sum),
        step=50000.0,
    )
    under_thresh = st.sidebar.slider(
        "Under-filled Dark Pixels",
        min_value=500,
        max_value=4000,
        value=int(active_config.fill_level.underfilled_threshold),
        step=100,
    )
    over_thresh = st.sidebar.slider(
        "Over-filled Dark Pixels",
        min_value=4000,
        max_value=7000,
        value=int(active_config.fill_level.overfilled_threshold),
        step=100,
    )
    print_thresh = st.sidebar.slider(
        "Min Print White Ratio",
        min_value=0.05,
        max_value=0.60,
        value=float(active_config.label_print.min_print_ratio),
        step=0.01,
    )
    straight_thresh = st.sidebar.slider(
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

inspector = BottleInspector(active_config)

# -----------------------------------------------------------------------------
# Main Navigation Tabs
# -----------------------------------------------------------------------------
st.markdown('<div class="main-header">🍾 Coca-Cola Automated Inspection Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Industrial Quality Assurance System for Automated Defect Detection in Bottling Lines</div>', unsafe_allow_html=True)

tab_single, tab_batch, tab_about = st.tabs(["🔍 Single Bottle Inspection", "📊 Batch Quality Evaluation", "📖 Pipeline Architecture"])

# =============================================================================
# TAB 1: Single Bottle Inspection
# =============================================================================
with tab_single:
    col_input, col_disp = st.columns([1, 2], gap="medium")

    with col_input:
        st.subheader("1. Select or Capture Image")
        input_mode = st.radio("Image Source", ["Sample Dataset", "Upload File", "📸 Live Webcam"], horizontal=True)

        selected_image_path = None
        uploaded_image_bytes = None

        if input_mode == "Sample Dataset":
            data_dir = "data"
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
            selected_class = st.selectbox("Category", classes)
            sample_files = sorted(glob.glob(os.path.join(data_dir, selected_class, "*.jpg")))

            if sample_files:
                sample_names = [os.path.basename(f) for f in sample_files]
                selected_name = st.selectbox("Sample Image", sample_names)
                selected_image_path = os.path.join(data_dir, selected_class, selected_name)
            else:
                st.warning(f"No sample images found in data/{selected_class}")
        elif input_mode == "Upload File":
            uploaded_file = st.file_uploader("Upload Bottle Image", type=["jpg", "jpeg", "png"])
            if uploaded_file is not None:
                uploaded_image_bytes = uploaded_file.read()
        else:
            st.info(
                "💡 **Webcam Framing Guide:**\n\n"
                "1. Place your Coca-Cola bottle upright in the center of the camera.\n"
                "2. Hold it against a plain / light background.\n"
                "3. Ensure the bottle fills the frame vertically (cap near top, label centered).\n"
                "4. Click **Take Photo** below to run instant defect inspection!"
            )
            camera_file = st.camera_input("Capture Bottle from Webcam")
            if camera_file is not None:
                uploaded_image_bytes = camera_file.read()

    with col_disp:
        # Load image into numpy BGR array
        img_bgr = None
        img_name = "image"
        if selected_image_path and os.path.exists(selected_image_path):
            img_bgr = cv2.imread(selected_image_path)
            img_name = os.path.basename(selected_image_path)
        elif uploaded_image_bytes:
            nparr = np.frombuffer(uploaded_image_bytes, np.uint8)
            img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            img_name = "Live Capture / Upload"

        if img_bgr is not None:
            # Auto-resize to benchmark conveyor resolution (width=352, height=288) if needed
            orig_h, orig_w = img_bgr.shape[:2]
            if (orig_h, orig_w) != (288, 352):
                img_bgr = cv2.resize(img_bgr, (352, 288), interpolation=cv2.INTER_AREA)
                st.caption(f"ℹ️ Input image ({orig_w}x{orig_h}) automatically normalized to factory inspection resolution (352x288).")

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            # Run inspection
            t0 = time.perf_counter()
            result = inspector.inspect(img_rgb)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            # Header status badge
            st.subheader(f"Inspection Result: {img_name}")
            if result.is_conforming:
                st.markdown('<div class="status-badge-pass">✅ PASS — Conforming Bottle</div>', unsafe_allow_html=True)
            else:
                faults_str = ", ".join(result.faults_detected)
                st.markdown(f'<div class="status-badge-fail">❌ REJECT — Faults: {faults_str}</div>', unsafe_allow_html=True)

            st.write(f"⏱️ **Processing Latency:** `{dt_ms:.1f} ms` | **Checks Run:** 6 modular tests")

            # Image view with overlays
            overlay_rgb = draw_roi_overlays(img_rgb, result)

            view_mode = st.radio("Display View", ["Overlay Bounding Boxes", "Original Raw Image"], horizontal=True)
            display_img = overlay_rgb if view_mode == "Overlay Bounding Boxes" else img_rgb
            st.image(display_img, use_container_width=True)

            # Intermediate ROIs
            st.markdown("### 🔬 Intermediate Diagnostic ROIs")
            vis_crops = get_roi_visualizations(img_bgr, result, active_config)
            r_cols = st.columns(4)
            for idx, (label, crop) in enumerate(vis_crops.items()):
                with r_cols[idx]:
                    st.caption(label)
                    st.image(crop, use_container_width=True)

            # Detailed Diagnostics Table
            st.markdown("### 📋 Fault Criteria Breakdown")
            breakdown_data = [
                {
                    "Check": "Cap Missing",
                    "Status": "❌ FAIL" if result.cap.is_fault else "✅ PASS",
                    "Metric Value": f"{result.cap.metric_value:,.1f}",
                    "Threshold": f"> {active_config.cap.threshold_intensity_sum:,.1f}",
                    "Message": result.cap.message,
                },
                {
                    "Check": "Fill Level",
                    "Status": "❌ FAIL" if result.fill_level.is_fault else "✅ PASS",
                    "Metric Value": f"{result.fill_level.metric_value:,.0f} dark px",
                    "Threshold": f"[{active_config.fill_level.underfilled_threshold} .. {active_config.fill_level.overfilled_threshold}]",
                    "Message": result.fill_level.message,
                },
                {
                    "Check": "Label Presence",
                    "Status": "❌ FAIL" if result.label_present.is_fault else "✅ PASS",
                    "Metric Value": f"{result.label_present.metric_value:.3f}",
                    "Threshold": f"> {active_config.label.dark_pixel_threshold}",
                    "Message": result.label_present.message,
                },
                {
                    "Check": "Label Print",
                    "Status": "❌ FAIL" if result.label_print.is_fault else "✅ PASS",
                    "Metric Value": f"{result.label_print.metric_value:.3f}",
                    "Threshold": f"< {active_config.label_print.min_print_ratio}",
                    "Message": result.label_print.message,
                },
                {
                    "Check": "Label Straight",
                    "Status": "❌ FAIL" if result.label_straight.is_fault else "✅ PASS",
                    "Metric Value": f"{result.label_straight.metric_value:.2f}%",
                    "Threshold": f"<= {active_config.label_straight.min_white_percentage}%",
                    "Message": result.label_straight.message,
                },
                {
                    "Check": "Deformed Bottle",
                    "Status": "❌ FAIL" if result.deformed.is_fault else "✅ PASS",
                    "Metric Value": f"{result.deformed.metric_value:.3f}",
                    "Threshold": f"ratio != ~1.0",
                    "Message": result.deformed.message,
                },
            ]
            st.table(pd.DataFrame(breakdown_data))
        else:
            st.info("👈 Please select a sample image or upload one to run the inspector.")


# =============================================================================
# TAB 2: Batch Quality Evaluation
# =============================================================================
with tab_batch:
    st.subheader("Batch Evaluation on Dataset")
    st.write("Run the automated inspector across the full dataset or a specific folder to compute accuracy and confusion metrics.")

    batch_folder = st.selectbox(
        "Select Dataset Folder",
        ["All (data/)", "Normal", "6-CapMissing", "1-UnderFilled", "2-OverFilled", "3-NoLabel", "4-NoLabelPrint", "5-LabelNotStraight", "7-DeformedBottle"]
    )

    if st.button("🚀 Run Batch Inspection", type="primary"):
        if batch_folder == "All (data/)":
            search_pattern = os.path.join("data", "*", "*.jpg")
        else:
            search_pattern = os.path.join("data", batch_folder, "*.jpg")

        image_files = sorted(glob.glob(search_pattern))

        if not image_files:
            st.error("No images found for the selected path.")
        else:
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            batch_results = []

            start_batch_time = time.perf_counter()
            for idx, img_path in enumerate(image_files):
                res = inspector.inspect(img_path)
                folder_name = os.path.basename(os.path.dirname(img_path))
                expected_conforming = (folder_name == "Normal")

                batch_results.append({
                    "Filename": os.path.basename(img_path),
                    "Folder": folder_name,
                    "Expected": "Conforming" if expected_conforming else "Faulty",
                    "Predicted": "Conforming" if res.is_conforming else "Faulty",
                    "Correct": (res.is_conforming == expected_conforming),
                    "Faults Detected": ", ".join(res.faults_detected) if res.faults_detected else "None",
                })
                progress_bar.progress((idx + 1) / len(image_files))
                status_text.text(f"Processed {idx + 1}/{len(image_files)}: {os.path.basename(img_path)}")

            total_sec = time.perf_counter() - start_batch_time
            df_batch = pd.DataFrame(batch_results)

            # Summary KPIs
            n_total = len(df_batch)
            n_correct = int(df_batch["Correct"].sum())
            acc = (n_correct / n_total) * 100.0

            st.success(f"Batch completed in {total_sec:.2f} seconds ({total_sec / n_total * 1000:.1f} ms/image)")

            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric("Total Inspected", n_total)
            kpi2.metric("Correctly Classified", n_correct)
            kpi3.metric("Overall Accuracy", f"{acc:.1f}%")
            kpi4.metric("Throughput", f"{n_total / total_sec:.1f} FPS")

            # Filterable Table
            st.markdown("### Detailed Batch Results")
            filter_mode = st.radio("Filter", ["All", "Only Failures/Misclassifications", "Only Conforming"], horizontal=True)
            if filter_mode == "Only Failures/Misclassifications":
                filtered_df = df_batch[~df_batch["Correct"]]
            elif filter_mode == "Only Conforming":
                filtered_df = df_batch[df_batch["Predicted"] == "Conforming"]
            else:
                filtered_df = df_batch

            st.dataframe(filtered_df, use_container_width=True)

            # CSV Download
            csv_buffer = io.StringIO()
            df_batch.to_csv(csv_buffer, index=False)
            st.download_button(
                label="📥 Download Results CSV",
                data=csv_buffer.getvalue(),
                file_name="batch_inspection_results.csv",
                mime="text/csv",
            )


# =============================================================================
# TAB 3: Pipeline Architecture
# =============================================================================
with tab_about:
    st.subheader("Classical Computer Vision Pipeline Architecture")
    st.markdown("""
    This system ports and modernizes the original 2019 MATLAB classical image-processing defect detection
    system developed by Prem Prasad, Manju Basavaraj, and Oliver Sehou into a modular, production-ready Python/OpenCV package.

    ### The 7 Monitored Faults & Detection Principles:

    1. **Missing Cap (`T1`)**:
       - Fixed crop window `[x=185, y=10, w=100, h=40]` at the bottle neck.
       - Sums grayscale pixel intensities across the ROI. A missing cap reveals the bright background, driving the intensity sum above `1,170,000`.

    2. **Over-Filled (`T2`) & Under-Filled (`T3`)**:
       - Inspection window `[x=160, y=100, w=145, h=150]` at the liquid fill line.
       - Binary thresholding identifies dark soda pixels.
       - Dark pixel count `< 3,500` indicates under-fill; `> 5,500` indicates over-fill.

    3. **Missing Label (`T4`)**:
       - Large label crop window `[x=100, y=260, w=270, h=170]`.
       - Grayscale thresholding at `< 100` evaluates dark pixel ratio. If the dark ratio exceeds `0.5`, the bright red label is missing.

    4. **Blank Label Print (`T5`)**:
       - Logo print inspection window `[x=210, y=345, w=50, h=50]`.
       - High-intensity white pixel threshold (`> 200`). White pixel ratio `< 0.30` flags missing Coca-Cola script lettering.

    5. **Crooked / Tilted Label (`T6`)**:
       - Upper label region `[x=140, y=270, w=190, h=20]`.
       - Evaluates green-channel thresholding at `> 240`. White border pixel percentage `<= 11.5%` detects non-horizontal label orientation.

    6. **Deformed Bottle (`T7`)**:
       - Binary hole filling (`scipy.ndimage.binary_fill_holes`) followed by morphological opening.
       - Contour ellipse fitting and Hough line analysis detects structural asymmetry and geometric deformations.

    ---
    *Maintained with full attribution to original 2019 authors.*
    """)
