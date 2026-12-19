"""
Bottle body deformation and structural defect detection.
Combines:
1. Calibrated shoulder-liquid morphology, regionprops, and signed-angle Hough checks
   (MATLAB deformed.m / get_hough_result.m heritage).
2. Full-body multi-height width profile, sidewall linearity, centerline curvature,
   symmetry IoU, and neck-to-body alignment analysis (detecting swollen/bulging,
   bent, pinched, wavy/uneven, and asymmetric bodies).
3. Trained lightweight ML deformation classifier + UNCERTAIN borderline handling
   so visibly abnormal shapes are never silently marked PASS.
"""

from __future__ import annotations
import os
from typing import Tuple, Optional, Dict, Any
import cv2
import numpy as np
import joblib
from scipy import ndimage

from .config import DeformedConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox

DEFAULT_DEFORM_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "artifacts", "deformed_model.joblib"
)


def _calculate_regionprops(binary_mask: np.ndarray) -> Tuple[float, float, int]:
    """
    Calculate equivalent ellipse MajorAxisLength, MinorAxisLength, and Area
    matching MATLAB regionprops mathematical definitions.
    """
    pts = np.argwhere(binary_mask > 0)
    if len(pts) == 0:
        return 0.0, 1e-6, 0

    area = int(len(pts))
    y = pts[:, 0].astype(np.float64)
    x = pts[:, 1].astype(np.float64)

    x_bar = np.mean(x)
    y_bar = np.mean(y)

    u20 = np.mean((x - x_bar) ** 2)
    u02 = np.mean((y - y_bar) ** 2)
    u11 = np.mean((x - x_bar) * (y - y_bar))

    delta = np.sqrt(4.0 * (u11 ** 2) + ((u20 - u02) ** 2))
    lambda1 = (u20 + u02 + delta) / 2.0
    lambda2 = max(0.0, (u20 + u02 - delta) / 2.0)

    major_axis = 4.0 * np.sqrt(max(0.0, lambda1))
    minor_axis = 4.0 * np.sqrt(max(0.0, lambda2)) if lambda2 > 0 else 1e-6

    return float(major_axis), float(minor_axis), area


def _hough_line_check(cleaned_mask: np.ndarray, config: DeformedConfig) -> int:
    """
    Fallback Hough line angle analysis matching MATLAB get_hough_result.m
    with OpenCV [0, 180) -> signed [-90, 90) angle wrapping.

    Returns:
        1 if deformed line angles detected (<21 or >28.5 deg from non-horizontal),
        0 if lines are conforming,
        -1 if no relevant lines detected.
    """
    uint8_mask = (cleaned_mask * 255).astype(np.uint8)
    edges = cv2.Canny(uint8_mask, config.hough_canny_low, config.hough_canny_high)
    lines = cv2.HoughLines(edges, 1, np.pi / 180.0, threshold=config.hough_threshold)

    if lines is None or len(lines) == 0:
        return -1

    non_horiz = []
    for line in lines[:25]:
        theta_deg = float(line[0][1]) * 180.0 / np.pi
        if theta_deg > 90.0:
            theta_deg -= 180.0
        abs_deg = abs(theta_deg)
        if abs(abs_deg - 90.0) >= 15.0:
            non_horiz.append(abs_deg)
            if len(non_horiz) >= 3:
                break

    if len(non_horiz) == 0:
        return -1

    if any(a < 21.0 or a > 28.5 for a in non_horiz):
        return 1
    return 0


def extract_deform_geometry(
    image_rgb: np.ndarray,
    config: DeformedConfig,
    center_x: Optional[int] = None,
    bg_luminance: Optional[float] = None,
    label_top_y: Optional[int] = None,
    is_full_height: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Extract comprehensive shoulder + full-body geometric features for a bottle centered at `center_x`.
    Supports both isolated single-bottle photos and 3-bottle conveyor frames.
    """
    h, w, _ = image_rgb.shape
    cx = int(center_x) if center_x is not None else (config.x_start + config.width // 2)
    channel_idx = 1 if config.channel == "green" else 0
    channel_img = image_rgb[:, :, channel_idx]

    if center_x is not None:
        col_start = max(0, min(w - config.width, cx - config.width // 2))
        col_end = min(w, col_start + config.width)
    else:
        col_start = max(0, config.x_start - 1)
        col_end = min(w, config.x_start + config.width)

    row_start = max(0, config.y_start - 1)
    row_end = min(h, config.y_start + config.height)

    cropped = channel_img[row_start:row_end, col_start:col_end]
    if bg_luminance is not None and bg_luminance > 40.0:
        eff_thresh = int(np.clip(config.dark_threshold * (bg_luminance / 225.0), 70, 145))
    else:
        eff_thresh = config.dark_threshold

    thresh = cropped < eff_thresh
    filled = ndimage.binary_fill_holes(thresh)
    lbl, num_features = ndimage.label(filled)
    cleaned = np.zeros_like(filled, dtype=bool)
    for c in range(1, num_features + 1):
        if np.sum(lbl == c) >= config.min_component_area:
            cleaned[lbl == c] = True

    major, minor, area = _calculate_regionprops(cleaned)
    ratio = major / minor if minor > 0 else 0.0
    hough_res = _hough_line_check(cleaned, config)

    # Shoulder centroid symmetry IoU
    pts = np.argwhere(cleaned)
    if len(pts) > 0:
        cx_m = int(round(np.mean(pts[:, 1])))
        hw = min(cx_m, cleaned.shape[1] - cx_m)
        if hw >= 15:
            left_s = cleaned[:, cx_m - hw : cx_m]
            right_s = cleaned[:, cx_m : cx_m + hw][:, ::-1]
            sh_sym = float(np.sum(left_s & right_s)) / max(1.0, float(np.sum(left_s | right_s)))
        else:
            sh_sym = 0.0
    else:
        sh_sym = 0.0

    # Full-body contour / seam profile analysis (y = 140..258 torso + y = 10..48 neck)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    ug = gray[5:110, :]
    bg_lab = np.median(lab[5:110, :][ug >= np.percentile(ug, 80)], axis=0)
    dist_sq = np.sum((lab - bg_lab[None, None, :]) ** 2, axis=2)
    sx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))

    # Neck center x in y=[10..48] (confined to neck cylinder above shoulders)
    nx0, nx1 = max(0, cx - 42), min(w, cx + 42)
    neck_fg = dist_sq[10:48, nx0:nx1] > 420.0
    if np.any(neck_fg):
        _, xs_n = np.where(neck_fg)
        x_neck = float(np.mean(xs_n)) + nx0
    else:
        x_neck = float(cx)

    # Determine whether bottle is isolated against clean outer backdrop vs 3-bottle conveyor frame
    lm0, lm1 = max(0, cx - 135), max(1, cx - 110)
    rm0, rm1 = min(w - 1, cx + 110), min(w, cx + 135)
    left_open = float(dist_sq[135:255, lm0:lm1].mean()) < 420.0 if (lm1 - lm0 >= 10) else False
    right_open = float(dist_sq[135:255, rm0:rm1].mean()) < 420.0 if (rm1 - rm0 >= 10) else False
    full_height_mode = bool(is_full_height) if is_full_height is not None else (
        (left_open and right_open) and (label_top_y is not None and label_top_y < 150)
    )
    outer_bg_mode = (left_open and right_open) or full_height_mode

    if outer_bg_mode:
        # Use chromatic/dark bottle mask (red label + dark cola) with 7x7 opening to ignore thin
        # background textures/veins and letterbox seam lines, then close across white label script.
        c_scan = int(round(0.5 * (cx + x_neck)))
        is_red_b = ((hsv[:, :, 0] <= 14) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 45)
        dark_v_cutoff = 78 if full_height_mode else 105
        is_dark_b = (hsv[:, :, 2] < dark_v_cutoff) & (hsv[:, :, 1] < 130)
        fg_body = (is_red_b | is_dark_b).astype(np.uint8)
        fg_clean = cv2.morphologyEx(fg_body, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        close_w = 21 if full_height_mode else 15
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, np.ones((9, close_w), np.uint8))
        lbl_fg, num_fg = ndimage.label(fg_clean > 0)
        main_mask = np.zeros_like(fg_clean, dtype=bool)
        best_comp_area = 0
        for cid in range(1, num_fg + 1):
            comp = lbl_fg == cid
            comp_area = int(np.sum(comp))
            if comp_area >= 1200 and np.any(comp[80:220, max(0, c_scan - 30) : min(w, c_scan + 30)]):
                if comp_area > best_comp_area:
                    main_mask = comp
                    best_comp_area = comp_area

        y_scan_a = max(int(label_top_y), 100) if (full_height_mode and label_top_y is not None) else 140
        y_scan_b = min(255, y_scan_a + 80) if full_height_mode else 260
        xls, xrs, ys = [], [], []
        half_w = 90 if full_height_mode else 125
        w0, w1 = max(0, c_scan - half_w), min(w, c_scan + half_w)
        for y in range(y_scan_a, y_scan_b, 5):
            row = main_mask[y : y + 5, :].mean(axis=0) > 0.35
            xs = np.where(row[w0:w1])[0] + w0
            if len(xs) >= 35:
                xls.append(int(xs[0]))
                xrs.append(int(xs[-1]))
                ys.append(y)

        if len(ys) >= 4:
            by = np.array(ys, dtype=np.float32)
            bl = np.array(xls, dtype=np.float32)
            br = np.array(xrs, dtype=np.float32)
            body_ws = br - bl
            body_mids = 0.5 * (bl + br)

            l_err = float(np.max(np.abs(bl - np.polyval(np.polyfit(by, bl, 1), by))))
            r_err = float(np.max(np.abs(br - np.polyval(np.polyfit(by, br, 1), by))))
            wall_dev = max(l_err, r_err)
            mc = float(np.mean(body_mids))
            asym = float(np.max(np.abs((mc - bl) - (br - mc))))
            bend = float(np.max(body_mids) - np.min(body_mids))
            nb_off = abs(mc - x_neck)
            w_mean = float(np.mean(body_ws))
            w_max = float(np.max(body_ws))
            w_min = float(np.min(body_ws))
            w_std = float(np.std(body_ws))
        else:
            wall_dev = asym = bend = nb_off = w_std = 0.0
            w_mean = w_max = w_min = 0.0
    else:
        # 3-bottle conveyor seam profile tracking strictly in outer inter-bottle margin bands
        lx0, lx1 = max(2, cx - 78), max(6, cx - 44)
        rx0, rx1 = min(w - 6, cx + 44), min(w - 2, cx + 78)
        xls_c, xrs_c, ys_c = [], [], []
        for y in range(140, 260, 12):
            band_g = gray[y : y + 12, :].mean(axis=0)
            band_sx = sx[y : y + 12, :].mean(axis=0)
            valley = (255.0 - band_g) + 0.35 * band_sx
            xls_c.append(lx0 + int(np.argmax(valley[lx0:lx1])))
            xrs_c.append(rx0 + int(np.argmax(valley[rx0:rx1])))
            ys_c.append(y)

        by = np.array(ys_c, dtype=np.float32)
        bl = np.array(xls_c, dtype=np.float32)
        br = np.array(xrs_c, dtype=np.float32)
        widths = br - bl
        mids = 0.5 * (bl + br)
        w_mean = float(np.mean(widths))
        w_max = float(np.max(widths))
        w_min = float(np.min(widths))
        w_std = float(np.std(widths))
        bend = float(np.max(mids) - np.min(mids))
        mc = float(np.mean(mids))
        nb_off = abs(mc - x_neck)
        l_err = float(np.max(np.abs(bl - np.polyval(np.polyfit(by, bl, 1), by))))
        r_err = float(np.max(np.abs(br - np.polyval(np.polyfit(by, br, 1), by))))
        wall_dev = max(l_err, r_err)
        asym = float(np.max(np.abs((cx - bl) - (br - cx))))

    roi = BoundingBox(
        x=col_start,
        y=row_start,
        width=col_end - col_start,
        height=row_end - row_start,
    )

    feature_vector = np.array(
        [
            float(area),
            float(ratio),
            float(sh_sym),
            float(w_mean),
            float(w_max),
            float(w_min),
            float(w_std),
            float(bend),
            float(nb_off),
            float(wall_dev),
            float(asym),
            float(1 if hough_res == 1 else 0),
            float(1 if outer_bg_mode else 0),
        ],
        dtype=np.float32,
    )

    return {
        "roi": roi,
        "area": area,
        "ratio": ratio,
        "sh_sym": sh_sym,
        "hough_res": hough_res,
        "outer_bg_mode": outer_bg_mode,
        "full_height_mode": full_height_mode,
        "w_mean": w_mean,
        "w_max": w_max,
        "w_min": w_min,
        "w_std": w_std,
        "bend": bend,
        "nb_off": nb_off,
        "wall_dev": wall_dev,
        "asym": asym,
        "feature_vector": feature_vector,
    }


_DEFORM_MODEL_CACHE = None


def _get_deform_model():
    global _DEFORM_MODEL_CACHE
    if _DEFORM_MODEL_CACHE is None and os.path.exists(DEFAULT_DEFORM_MODEL_PATH):
        _DEFORM_MODEL_CACHE = joblib.load(DEFAULT_DEFORM_MODEL_PATH)
    return _DEFORM_MODEL_CACHE


def inspect_deformed(
    image_rgb: np.ndarray,
    config: DeformedConfig,
    is_underfilled: bool = False,
    center_x: Optional[int] = None,
    bg_luminance: Optional[float] = None,
    label_top_y: Optional[int] = None,
    is_full_height: Optional[bool] = None,
) -> SingleFaultResult:
    """
    Inspect bottle shoulders and body sidewalls for physical deformation, swelling,
    bending, uneven walls, asymmetry, or neck-to-body misalignment.
    """
    geom = extract_deform_geometry(
        image_rgb,
        config,
        center_x=center_x,
        bg_luminance=bg_luminance,
        label_top_y=label_top_y,
        is_full_height=is_full_height,
    )
    roi = geom["roi"]
    ratio = geom["ratio"]
    area = geom["area"]

    # Check clear outer body deformations on isolated single bottles even if underfilled;
    # otherwise preserve underfilled uncertainty rule (meniscus absent in neck).
    outer_bg = geom["outer_bg_mode"]
    full_height = geom["full_height_mode"]

    reasons = []
    uncertain_reasons = []

    if outer_bg:
        # Isolated bottle full-body geometry checks
        if geom["w_max"] > 136.0 or geom["w_mean"] > 131.0 or (geom["w_mean"] > 0 and geom["w_max"] / geom["w_mean"] > 1.18):
            reasons.append(f"swollen body width ({geom['w_max']:.0f}px)")
        elif geom["w_max"] > 128.0 or geom["w_mean"] > 125.5:
            uncertain_reasons.append(f"borderline body width ({geom['w_max']:.0f}px)")

        if geom["w_min"] > 0 and ((geom["w_mean"] >= 105.0 and geom["w_min"] < 94.0) or (geom["w_min"] < geom["w_mean"] * 0.80)):
            reasons.append(f"pinched/crushed body ({geom['w_min']:.0f}px)")

        if geom["wall_dev"] > 4.5:
            reasons.append(f"uneven sidewall curvature (dev={geom['wall_dev']:.1f}px)")
        elif geom["wall_dev"] > 3.2:
            uncertain_reasons.append(f"irregular sidewall (dev={geom['wall_dev']:.1f}px)")

        if geom["bend"] > 9.5:
            reasons.append(f"bent body centerline ({geom['bend']:.1f}px)")
        elif geom["bend"] > 6.5:
            uncertain_reasons.append(f"slight centerline bend ({geom['bend']:.1f}px)")

        if geom["asym"] > 9.5:
            reasons.append(f"asymmetric body profile ({geom['asym']:.1f}px)")
        elif geom["asym"] > 6.5:
            uncertain_reasons.append(f"mild asymmetry ({geom['asym']:.1f}px)")

        if geom["nb_off"] > 12.5:
            reasons.append(f"neck-to-body misalignment ({geom['nb_off']:.1f}px)")
        elif geom["nb_off"] > 9.5:
            uncertain_reasons.append(f"borderline neck alignment ({geom['nb_off']:.1f}px)")

        if not full_height and area > 0 and geom["sh_sym"] < 0.74:
            reasons.append(f"asymmetric shoulder contour (sym={geom['sh_sym']:.2f})")

    if is_underfilled and not reasons:
        return SingleFaultResult(
            fault_name="Deformed Bottle",
            is_fault=False,
            status=FaultStatus.UNCERTAIN,
            metric_name="aspect_ratio",
            metric_value=0.0,
            threshold=(config.normal_ratio_min, config.normal_ratio_max),
            message="Uncertain since Underfilled",
            roi=None,
        )

    if not outer_bg:
        # 3-bottle conveyor frame checks (calibrated to preserve Normal & SideBottles)
        if geom["w_mean"] > 142.5 or geom["w_max"] > 158.0:
            reasons.append(f"swollen body width (mean={geom['w_mean']:.1f}px)")
        elif geom["w_mean"] > 141.0 or geom["w_max"] > 156.0:
            uncertain_reasons.append(f"borderline body width (mean={geom['w_mean']:.1f}px)")

        if geom["nb_off"] > 13.8:
            reasons.append(f"neck-to-body misalignment ({geom['nb_off']:.1f}px)")
        elif geom["nb_off"] > 12.9:
            uncertain_reasons.append(f"borderline neck alignment ({geom['nb_off']:.1f}px)")

        if geom["bend"] > 31.0:
            reasons.append(f"bent body centerline ({geom['bend']:.1f}px)")
        if area > 0 and geom["sh_sym"] < 0.71:
            reasons.append(f"asymmetric shoulder contour (sym={geom['sh_sym']:.2f})")

    # Shoulder-liquid morphology & Hough check (MATLAB heritage + isolated normalization).
    # Skip on full-height bottles where the label sits inside y=60..175 and overlaps the meniscus ROI.
    shoulder_deformed = False
    if not full_height:
        eff_normal_ratio_min = (
            min(config.normal_ratio_min, 2.85) if outer_bg else config.normal_ratio_min
        )
        if (config.deformed_ratio_min < ratio < config.deformed_ratio_max) and (area < config.deformed_area_max):
            shoulder_deformed = True
            reasons.append(f"compressed liquid area ({area}px)")
        elif (eff_normal_ratio_min < ratio < config.normal_ratio_max) and (area > config.normal_area_min):
            shoulder_deformed = False
        else:
            if outer_bg and area > 3700 and ratio >= 2.75 and geom["sh_sym"] >= 0.78:
                if ratio < eff_normal_ratio_min:
                    uncertain_reasons.append(f"borderline shoulder ratio ({ratio:.2f})")
            elif geom["hough_res"] == 1:
                shoulder_deformed = True
                reasons.append("abnormal shoulder Hough angle")
            elif geom["hough_res"] == -1 and not reasons:
                uncertain_reasons.append("shoulder Hough lines inconclusive")

        # Optional trained deformation ML model confirmation (calibrated on 0.5L shoulder+body features)
        model = _get_deform_model()
        if model is not None and not reasons:
            prob_def = float(model.predict_proba(geom["feature_vector"].reshape(1, -1))[0, 1])
            if prob_def >= 0.72:
                reasons.append(f"shape classifier anomaly ({prob_def:.0%})")
            elif prob_def >= 0.48:
                uncertain_reasons.append(f"borderline shape score ({prob_def:.0%})")

    if reasons or shoulder_deformed:
        is_deformed = True
        status = FaultStatus.FAIL
        message = "Deformed — " + "; ".join(dict.fromkeys(reasons))
    elif uncertain_reasons:
        is_deformed = False
        status = FaultStatus.UNCERTAIN
        message = "Uncertain — " + "; ".join(dict.fromkeys(uncertain_reasons))
    else:
        is_deformed = False
        status = FaultStatus.PASS
        message = "Not Deformed"

    return SingleFaultResult(
        fault_name="Deformed Bottle",
        is_fault=is_deformed,
        status=status,
        metric_name="aspect_ratio",
        metric_value=round(ratio, 2),
        threshold=(config.normal_ratio_min, config.normal_ratio_max),
        message=message,
        roi=roi,
    )
