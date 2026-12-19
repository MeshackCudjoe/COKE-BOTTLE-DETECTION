"""
Preliminary Coca-Cola Bottle Validation, Target Recognition, and Multi-Bottle Localization.

Stages 2-4 of the inspection pipeline:
1. Validates photometric quality (blur, exposure, flatness).
2. Detects candidate bottle regions across the image (single center bottle or multiple complete bottles).
3. Verifies genuine Coca-Cola bottle identity using structural backdrop clearance,
   neck-to-body taper, non-Coca-Cola hue/graphic clutter rejection, label-independent
   Coca-Cola cues, and a trained nonlinear RBF-SVM classifier with hard negatives
   (food advertisements, posters, unrelated objects, non-Coke bottles, empty backgrounds).
4. Localizes each confirmed bottle's center_x, label_top_y, bounding box, and backdrop luminance.
"""

from __future__ import annotations
import os
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np
import joblib

from .models import BoundingBox, BottleDetectionResult, BottleDetectionStatus

CANONICAL_W = 352
CANONICAL_H = 288

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "artifacts", "bottle_presence_model.joblib"
)


def prepare_canonical_image(image_rgb: np.ndarray) -> np.ndarray:
    """
    Normalize any valid RGB image to the canonical 352x288 (W x H) inspection frame.
    - Images already 288x352 are returned directly without resampling.
    - Portrait images (H > W, e.g. single upright bottle smartphone photos) are
      horizontally letterboxed using median border color before resizing to 352x288.
    """
    h, w = image_rgb.shape[:2]
    if h == CANONICAL_H and w == CANONICAL_W:
        return image_rgb

    target_aspect = CANONICAL_W / float(CANONICAL_H)
    src_aspect = w / float(h)

    if src_aspect < 1.0:
        target_w = max(w, int(round(h * target_aspect)))
        pad_total = target_w - w
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        border_strip = np.concatenate(
            [image_rgb[:, : min(8, w), :], image_rgb[:, max(0, w - 8) :, :]], axis=1
        )
        bg_color = tuple(int(c) for c in np.median(border_strip.reshape(-1, 3), axis=0))
        padded = cv2.copyMakeBorder(
            image_rgb, 0, 0, pad_left, pad_right, cv2.BORDER_CONSTANT, value=bg_color
        )
        return cv2.resize(padded, (CANONICAL_W, CANONICAL_H), interpolation=cv2.INTER_AREA)

    return cv2.resize(image_rgb, (CANONICAL_W, CANONICAL_H), interpolation=cv2.INTER_AREA)


def _estimate_upper_background(
    gray: np.ndarray, lab: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Estimate background LAB vector and mean luminance from the upper frame's
    lightest quartile (representing the conveyor wall / ambient backdrop).
    """
    upper_gray = gray[5:110, :].astype(np.float32)
    thresh_l = float(np.percentile(upper_gray, 80))
    bg_mask = upper_gray >= thresh_l
    if not np.any(bg_mask):
        return np.median(lab[5:110, :].reshape(-1, 3), axis=0), float(np.mean(upper_gray))
    bg_lab = np.median(lab[5:110, :][bg_mask], axis=0)
    bg_lum = float(np.mean(upper_gray[bg_mask]))
    return bg_lab, bg_lum


def _analyze_candidate_at_cx(
    canonical_rgb: np.ndarray,
    gray: np.ndarray,
    gray_f: np.ndarray,
    hsv: np.ndarray,
    fg: np.ndarray,
    edges: np.ndarray,
    conv_neck: np.ndarray,
    cx: int,
    bg_lum: float,
) -> Dict[str, Any]:
    """Extract structural, chromatic, and ML features for a bottle candidate centered at `cx`."""
    h_img, w_img = gray.shape
    neck_fg_peak = float(conv_neck[min(w_img - 1, max(0, cx))])

    x0 = max(0, cx - 56)
    x1 = min(w_img, cx + 56)
    nx0 = max(0, cx - 35)
    nx1 = min(w_img, cx + 35)

    upper_fg = float(fg[5:65, nx0:nx1].mean())
    mid_fg = float(fg[65:175, x0:x1].mean())
    lower_fg = float(fg[175:280, x0:x1].mean())
    body_fg = float(fg[10:280, x0:x1].mean())

    # Flanking background gaps around neck (critical for separating bottles from full-bleed posters/ads)
    lg0, lg1 = max(0, cx - 88), max(1, cx - 58)
    rg0, rg1 = min(w_img - 1, cx + 58), min(w_img, cx + 88)
    left_gap_fg = float(fg[10:115, lg0:lg1].mean()) if lg1 > lg0 else 1.0
    right_gap_fg = float(fg[10:115, rg0:rg1].mean()) if rg1 > rg0 else 1.0
    gap_fg = 0.5 * (left_gap_fg + right_gap_fg)
    center_vs_gap_fg = neck_fg_peak - gap_fg

    gap_lum = 0.5 * (
        float(gray_f[10:115, lg0:lg1].mean()) + float(gray_f[10:115, rg0:rg1].mean())
    )
    center_neck_lum = float(gray_f[10:115, nx0:nx1].mean())
    gap_lum_diff = abs(gap_lum - center_neck_lum) / 255.0

    # Neck-to-body taper: neck foreground width at y=[25..55] should be narrower than body at y=[145..220]
    neck_span_px = float(np.sum(fg[25:55, x0:x1].mean(axis=0) > 0.35))
    body_span_px = float(np.sum(fg[145:225, x0:x1].mean(axis=0) > 0.35))
    taper_diff = (body_span_px - neck_span_px) / max(1.0, float(x1 - x0))

    neck_edge = float(edges[5:65, nx0:nx1].mean())
    shoulder_edge = float(edges[65:175, x0:x1].mean())
    body_edge = float(edges[175:280, x0:x1].mean())

    # Horizontal symmetry around cx
    half_w = min(cx - x0, x1 - cx, 55)
    if half_w >= 20:
        left_half = fg[10:275, cx - half_w : cx]
        right_half = fg[10:275, cx : cx + half_w][:, ::-1]
        sym_iou = float(np.sum(left_half * right_half)) / max(
            1.0, float(np.sum(np.maximum(left_half, right_half)))
        )
    else:
        sym_iou = 0.0

    # Coca-Cola chromatic cues (HSV) — supports Classic (red cap, white-border red label)
    # and Zero Sugar / variant bottles (black cap, solid red label with black print)
    is_red = ((hsv[:, :, 0] <= 14) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 45)
    red_cap_ratio = float(is_red[0:55, nx0:nx1].mean())
    is_black_cap = (hsv[:, :, 2] < 75) & (hsv[:, :, 1] < 110)
    black_cap_ratio = float(is_black_cap[0:55, nx0:nx1].mean())
    # Take max over lower (cropped 0.5L: y=150..280) and mid (full-height 1L: y=100..220) windows
    # so neither framing dilutes the red label ratio across empty/dark regions.
    red_label_ratio = max(
        float(is_red[150:280, x0:x1].mean()),
        float(is_red[100:220, x0:x1].mean()),
    )

    # Check red background saturation in the upper flanking margins (poster red vs cap red)
    flank_red_ratio = 0.5 * (
        float(is_red[5:60, lg0:lg1].mean()) + float(is_red[5:60, rg0:rg1].mean())
    )

    is_dark_cola = (hsv[:, :, 2] < 105) & (hsv[:, :, 1] < 120)
    dark_cola_ratio = float(
        is_dark_cola[65:275, max(0, cx - 48) : min(w_img, cx + 48)].mean()
    )

    is_white = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 180)
    white_label_ratio = float(is_white[150:280, x0:x1].mean())

    # Non-Coca-Cola hues (green, cyan, blue, purple)
    is_non_coke_color = (
        (hsv[:, :, 0] >= 32)
        & (hsv[:, :, 0] <= 145)
        & (hsv[:, :, 1] >= 70)
        & (hsv[:, :, 2] >= 40)
    )
    non_coke_hue_ratio = float(is_non_coke_color[5:280, x0:x1].mean())

    center_patch = gray[10:275, x0:x1]
    center_gray_std = float(np.std(center_patch))
    mean_luminance = float(np.mean(gray_f))
    lap_var = float(cv2.Laplacian(center_patch, cv2.CV_64F).var())

    # Label top anchor (check standard y=130..235 first, and allow higher y=100..135
    # only when a sustained red label band starts above y=135, e.g. full-height 1L bottles)
    lx0, lx1 = max(0, cx - 42), min(w_img, cx + 42)
    red_row = is_red[130:235, lx0:lx1].mean(axis=1)
    white_row = is_white[130:235, lx0:lx1].mean(axis=1)
    lbl_candidates = np.where((red_row > 0.38) | (white_row > 0.55))[0]
    label_top_y = int(lbl_candidates[0] + 130) if len(lbl_candidates) > 0 else 170
    label_top_y = int(np.clip(label_top_y, 135, 205))
    label_bottom_y = h_img
    is_full_height = False
    rr_high = is_red[100:135, lx0:lx1].mean(axis=1)
    hi_cand = np.where(rr_high > 0.45)[0]
    if len(hi_cand) > 0:
        hi_y = int(100 + hi_cand[0])
        if float(is_red[hi_y : min(h_img, hi_y + 35), lx0:lx1].mean()) > 0.45:
            label_top_y = hi_y
            red_span = np.where(is_red[hi_y:h_img, lx0:lx1].mean(axis=1) > 0.30)[0]
            if len(red_span) > 0:
                label_bottom_y = int(hi_y + red_span[-1])
                if label_bottom_y < 225:
                    is_full_height = True

    # 4x4 spatial foreground grid
    fg_crop = fg[8:280, x0:x1]
    fg_grid = cv2.resize(fg_crop, (4, 4), interpolation=cv2.INTER_AREA).flatten()

    scalar_features = np.array(
        [
            neck_fg_peak,
            upper_fg,
            mid_fg,
            lower_fg,
            body_fg,
            center_vs_gap_fg,
            gap_lum_diff,
            neck_edge,
            shoulder_edge,
            body_edge,
            sym_iou,
            red_cap_ratio,
            black_cap_ratio,
            red_label_ratio,
            dark_cola_ratio,
            white_label_ratio,
            non_coke_hue_ratio,
            center_gray_std / 128.0,
            gap_fg,
            flank_red_ratio,
            taper_diff,
        ],
        dtype=np.float32,
    )
    feature_vector = np.concatenate([scalar_features, fg_grid.astype(np.float32)])

    bx = max(0, cx - 64)
    bw = min(128, w_img - bx)
    bottle_bbox = BoundingBox(x=bx, y=4, width=bw, height=h_img - 8)

    diagnostics = {
        "neck_fg_peak": neck_fg_peak,
        "upper_fg": upper_fg,
        "mid_fg": mid_fg,
        "lower_fg": lower_fg,
        "body_fg": body_fg,
        "center_vs_gap_fg": center_vs_gap_fg,
        "gap_fg": gap_fg,
        "gap_lum_diff": gap_lum_diff,
        "neck_edge": neck_edge,
        "shoulder_edge": shoulder_edge,
        "body_edge": body_edge,
        "sym_iou": sym_iou,
        "red_cap_ratio": red_cap_ratio,
        "black_cap_ratio": black_cap_ratio,
        "red_label_ratio": red_label_ratio,
        "flank_red_ratio": flank_red_ratio,
        "dark_cola_ratio": dark_cola_ratio,
        "white_label_ratio": white_label_ratio,
        "non_coke_hue_ratio": non_coke_hue_ratio,
        "taper_diff": taper_diff,
        "center_gray_std": center_gray_std,
        "mean_luminance": mean_luminance,
        "lap_var": lap_var,
    }

    return {
        "cx": cx,
        "label_top_y": label_top_y,
        "label_bottom_y": label_bottom_y,
        "is_full_height": is_full_height,
        "bg_luminance": bg_lum,
        "bottle_bbox": bottle_bbox,
        "feature_vector": feature_vector,
        "diagnostics": diagnostics,
    }


def _compute_fg_and_neck_profile(
    canonical_rgb: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Precompute shared image planes and 49px neck foreground response curve."""
    bgr = cv2.cvtColor(canonical_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(canonical_rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    gray_f = gray.astype(np.float32)
    bg_lab, bg_lum = _estimate_upper_background(gray, lab)

    diff_lab = lab - bg_lab[None, None, :]
    dist_sq = np.sum(diff_lab * diff_lab, axis=2)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_sq = gx * gx + gy * gy
    fg = ((dist_sq > 484.0) | (grad_sq > 784.0)).astype(np.float32)
    edges = cv2.Canny(gray, 50, 150) > 0

    prof_neck = fg[10:120, :].mean(axis=0)
    kernel = np.ones(49, dtype=np.float32) / 49.0
    conv_neck = np.convolve(prof_neck, kernel, mode="same")
    return gray, gray_f, hsv, fg, edges, conv_neck, dist_sq, bg_lum


def localize_center_bottle(canonical_rgb: np.ndarray) -> Dict[str, Any]:
    """
    Locate the primary center bottle in a canonical 352x288 RGB image and compute
    structural, chromatic, and image-quality features.
    """
    gray, gray_f, hsv, fg, edges, conv_neck, _, bg_lum = _compute_fg_and_neck_profile(canonical_rgb)

    # Primary conveyor search window [130..222]
    center_slice = conv_neck[130:223]
    cx = 130 + int(np.argmax(center_slice))
    neck_fg_peak = float(np.max(center_slice))

    # Allow wider search in [75..277] for off-center single-bottle uploads
    flank_left_fg = float(fg[10:120, 10:65].mean())
    flank_right_fg = float(fg[10:120, 287:342].mean())
    if neck_fg_peak < 0.42 and flank_left_fg < 0.25 and flank_right_fg < 0.25:
        wide_slice = conv_neck[75:278]
        wide_cx = 75 + int(np.argmax(wide_slice))
        wide_peak = float(np.max(wide_slice))
        if wide_peak > neck_fg_peak:
            cx = wide_cx

    return _analyze_candidate_at_cx(
        canonical_rgb, gray, gray_f, hsv, fg, edges, conv_neck, cx, bg_lum
    )


def find_bottle_candidate_centers(
    image_rgb: np.ndarray,
    min_separation: int = 85,
    border_margin: int = 66,
) -> List[int]:
    """
    Find all complete bottle candidate horizontal centers in an RGB image (arbitrary width).
    Candidates closer than `border_margin` to the left/right edges are skipped because
    they are partially clipped (e.g. flanking edge bottles in SideBottles).
    """
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = gray.shape
    gray_f = gray.astype(np.float32)
    bg_lab, _ = _estimate_upper_background(gray, lab)

    diff_lab = lab - bg_lab[None, None, :]
    dist_sq = np.sum(diff_lab * diff_lab, axis=2)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    fg = ((dist_sq > 484.0) | ((gx * gx + gy * gy) > 784.0)).astype(np.float32)

    y_a, y_b = max(0, int(0.035 * h)), max(10, int(0.42 * h))
    prof = fg[y_a:y_b, :].mean(axis=0)
    k_len = max(25, int(round(49.0 * h / 288.0)))
    if k_len % 2 == 0:
        k_len += 1
    conv = np.convolve(prof, np.ones(k_len, dtype=np.float32) / k_len, mode="same")

    # Greedy peak picking separated by min_separation
    scored_x = [(float(conv[x]), x) for x in range(border_margin, max(border_margin + 1, w - border_margin))]
    scored_x.sort(reverse=True)
    selected: List[int] = []
    for val, x in scored_x:
        if val < 0.42:
            break
        if all(abs(x - sx) >= min_separation for sx in selected):
            selected.append(x)
    selected.sort()
    return selected


def extract_presence_features(canonical_rgb: np.ndarray) -> np.ndarray:
    """Extract the 37-D presence classification feature vector from a canonical 352x288 RGB image."""
    return localize_center_bottle(canonical_rgb)["feature_vector"]


class BottlePresenceDetector:
    """
    Validates whether an image (or candidate bottle crop) contains an identifiable
    target Coca-Cola bottle using structural backdrop separation, Coca-Cola chromatic
    and geometric verification, and a trained nonlinear ML classifier.
    """

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self._model = None
        if os.path.exists(self.model_path):
            self._model = joblib.load(self.model_path)

    @property
    def has_trained_model(self) -> bool:
        return self._model is not None

    def _evaluate_candidate(self, loc: Dict[str, Any]) -> BottleDetectionResult:
        d = loc["diagnostics"]
        feats = loc["feature_vector"]

        cx = loc["cx"]
        label_top_y = loc["label_top_y"]
        label_bottom_y = loc["label_bottom_y"]
        is_full_height = loc["is_full_height"]
        bg_lum = loc["bg_luminance"]
        bottle_bbox = loc["bottle_bbox"]
        lap_var = d["lap_var"]

        # 1. Uniform / blank image check
        if d["center_gray_std"] < 8.0:
            return BottleDetectionResult(
                status=BottleDetectionStatus.NO_BOTTLE,
                is_present=False,
                confidence=0.0,
                reason="Empty or uniform background detected (no bottle silhouette).",
                bottle_bbox=None,
                center_x=cx,
                label_top_y=label_top_y,
                bg_luminance=bg_lum,
                sharpness_lap_var=lap_var,
                diagnostics=d,
            )

        # 2. Extreme exposure check
        if d["mean_luminance"] < 25.0 or d["mean_luminance"] > 248.0:
            return BottleDetectionResult(
                status=BottleDetectionStatus.UNCERTAIN,
                is_present=False,
                confidence=0.0,
                reason=f"Image exposure ({d['mean_luminance']:.1f}) is outside reliable inspection range.",
                bottle_bbox=None,
                center_x=cx,
                label_top_y=label_top_y,
                bg_luminance=bg_lum,
                sharpness_lap_var=lap_var,
                diagnostics=d,
            )

        # 3. Structural backdrop separation check:
        # Rejects full-bleed posters, food advertisements (gap_fg ~ 0.99, cvg ~ 0.00), and MissingBottle (cvg <= 0)
        if d["center_vs_gap_fg"] < 0.20 or d["gap_fg"] > 0.65:
            return BottleDetectionResult(
                status=BottleDetectionStatus.NO_BOTTLE,
                is_present=False,
                confidence=0.02,
                reason=(
                    "No isolated Coca-Cola bottle neck silhouette detected against backdrop "
                    f"(contrast={d['center_vs_gap_fg']:.2f}, flank_clutter={d['gap_fg']:.2f})."
                ),
                bottle_bbox=None,
                center_x=cx,
                label_top_y=label_top_y,
                bg_luminance=bg_lum,
                sharpness_lap_var=lap_var,
                diagnostics=d,
            )

        # 4. Non-Coca-Cola chromatic object / different bottle type check
        cap_cue_ratio = max(d["red_cap_ratio"], d["black_cap_ratio"])
        coke_chromatic_score = cap_cue_ratio + d["red_label_ratio"] + d["dark_cola_ratio"]
        if d["non_coke_hue_ratio"] > 0.16 and (d["red_cap_ratio"] + d["red_label_ratio"]) < 0.12:
            return BottleDetectionResult(
                status=BottleDetectionStatus.NO_BOTTLE,
                is_present=False,
                confidence=0.05,
                reason="Detected object exhibits non-Coca-Cola color characteristics (possible different bottle or unrelated object).",
                bottle_bbox=None,
                center_x=cx,
                label_top_y=label_top_y,
                bg_luminance=bg_lum,
                sharpness_lap_var=lap_var,
                diagnostics=d,
            )

        # 5. Center bottle silhouette check
        if d["neck_fg_peak"] < 0.38 or (d["mid_fg"] < 0.22 and d["lower_fg"] < 0.22):
            return BottleDetectionResult(
                status=BottleDetectionStatus.NO_BOTTLE,
                is_present=False,
                confidence=0.05,
                reason="No valid Coca-Cola bottle silhouette found in the inspection zone.",
                bottle_bbox=None,
                center_x=cx,
                label_top_y=label_top_y,
                bg_luminance=bg_lum,
                sharpness_lap_var=lap_var,
                diagnostics=d,
            )

        # 6. Label-independent Coca-Cola substance/closure evidence
        # Black caps must be paired with red label or dark cola so generic black-capped water bottles are rejected.
        has_coke_cue = (
            d["red_cap_ratio"] > 0.08
            or d["red_label_ratio"] > 0.08
            or d["dark_cola_ratio"] > 0.12
        ) and coke_chromatic_score > 0.18
        if not has_coke_cue:
            return BottleDetectionResult(
                status=BottleDetectionStatus.NO_BOTTLE,
                is_present=False,
                confidence=0.10,
                reason="Object lacks Coca-Cola closure, dark beverage, or label signatures.",
                bottle_bbox=None,
                center_x=cx,
                label_top_y=label_top_y,
                bg_luminance=bg_lum,
                sharpness_lap_var=lap_var,
                diagnostics=d,
            )

        # 7. Blur / out-of-focus check -> UNCERTAIN
        if lap_var < 55.0:
            return BottleDetectionResult(
                status=BottleDetectionStatus.UNCERTAIN,
                is_present=False,
                confidence=0.45,
                reason=f"Image is too blurry for reliable defect inspection (sharpness={lap_var:.1f} < 55.0).",
                bottle_bbox=bottle_bbox,
                center_x=cx,
                label_top_y=label_top_y,
                label_bottom_y=label_bottom_y,
                is_full_height=is_full_height,
                bg_luminance=bg_lum,
                sharpness_lap_var=lap_var,
                diagnostics=d,
            )

        # 8. Trained nonlinear presence classifier probability
        if self._model is not None:
            prob = float(self._model.predict_proba(feats.reshape(1, -1))[0, 1])
        else:
            prob = float(
                np.clip(
                    0.40 * d["neck_fg_peak"]
                    + 0.25 * max(0.0, d["center_vs_gap_fg"])
                    + 0.20 * min(1.0, coke_chromatic_score)
                    + 0.15 * min(1.0, d["sym_iou"] * 1.25),
                    0.0,
                    1.0,
                )
            )

        if prob >= 0.62:
            return BottleDetectionResult(
                status=BottleDetectionStatus.PRESENT,
                is_present=True,
                confidence=prob,
                reason=f"Valid Coca-Cola bottle localized at center x={cx} (confidence={prob:.1%}).",
                bottle_bbox=bottle_bbox,
                center_x=cx,
                label_top_y=label_top_y,
                label_bottom_y=label_bottom_y,
                is_full_height=is_full_height,
                bg_luminance=bg_lum,
                sharpness_lap_var=lap_var,
                diagnostics=d,
            )
        elif prob >= 0.40:
            return BottleDetectionResult(
                status=BottleDetectionStatus.UNCERTAIN,
                is_present=False,
                confidence=prob,
                reason=f"Target bottle identity is ambiguous or partially obstructed (confidence={prob:.1%}).",
                bottle_bbox=bottle_bbox,
                center_x=cx,
                label_top_y=label_top_y,
                label_bottom_y=label_bottom_y,
                is_full_height=is_full_height,
                bg_luminance=bg_lum,
                sharpness_lap_var=lap_var,
                diagnostics=d,
            )
        else:
            return BottleDetectionResult(
                status=BottleDetectionStatus.NO_BOTTLE,
                is_present=False,
                confidence=prob,
                reason=f"No valid Coca-Cola bottle detected (confidence={prob:.1%}).",
                bottle_bbox=None,
                center_x=cx,
                label_top_y=label_top_y,
                bg_luminance=bg_lum,
                sharpness_lap_var=lap_var,
                diagnostics=d,
            )

    def detect(self, canonical_rgb: np.ndarray) -> BottleDetectionResult:
        """Validate whether the primary center object is a genuine Coca-Cola bottle."""
        loc = localize_center_bottle(canonical_rgb)
        return self._evaluate_candidate(loc)

    def detect_multi(self, image_rgb: np.ndarray) -> List[Tuple[BottleDetectionResult, np.ndarray, Tuple[int, int, int, int]]]:
        """
        Detect all complete Coca-Cola bottles in an arbitrary-size RGB image.

        Returns a list of (BottleDetectionResult, bottle_canonical_rgb_288x352, original_bbox_xywh)
        for each confirmed or uncertain bottle found.
        If image is single-bottle/conveyor size (<= 420px wide and <= 1 candidate), delegates
        directly to canonical single-target detection to preserve exact coordinate alignment.
        """
        h, w = image_rgb.shape[:2]
        # Scale candidate search to canonical height=288 preserving aspect ratio
        if h != CANONICAL_H:
            scale = CANONICAL_H / float(h)
            scaled_w = max(CANONICAL_W, int(round(w * scale))) if w >= h else CANONICAL_W
            work_rgb = (
                cv2.resize(image_rgb, (scaled_w, CANONICAL_H), interpolation=cv2.INTER_AREA)
                if w >= h
                else prepare_canonical_image(image_rgb)
            )
        else:
            work_rgb = image_rgb

        wh, ww = work_rgb.shape[:2]
        if ww <= 400:
            # Standard conveyor / single-frame path
            canon = prepare_canonical_image(work_rgb)
            res = self.detect(canon)
            if res.bottle_bbox is not None and (res.is_present or res.status == BottleDetectionStatus.UNCERTAIN):
                return [(res, canon, res.bottle_bbox.as_tuple())]
            return []

        # Wide multi-bottle frame: locate all complete candidate centers across work_rgb
        centers = find_bottle_candidate_centers(work_rgb, min_separation=95, border_margin=66)
        found: List[Tuple[BottleDetectionResult, np.ndarray, Tuple[int, int, int, int]]] = []
        for cx in centers:
            # Extract a 352x288 window centered at cx (padding with border color if near edge)
            half_w = CANONICAL_W // 2
            x_start = cx - half_w
            x_end = x_start + CANONICAL_W
            pad_l = max(0, -x_start)
            pad_r = max(0, x_end - ww)
            crop = work_rgb[:, max(0, x_start) : min(ww, x_end)]
            if pad_l > 0 or pad_r > 0:
                bg_col = tuple(int(c) for c in np.median(work_rgb[10:80, :12].reshape(-1, 3), axis=0))
                crop = cv2.copyMakeBorder(crop, 0, 0, pad_l, pad_r, cv2.BORDER_CONSTANT, value=bg_col)
            crop_canon = crop[:, :CANONICAL_W]
            res = self.detect(crop_canon)
            if res.is_present or res.status == BottleDetectionStatus.UNCERTAIN:
                # Map bounding box back to work_rgb coordinates
                bx = max(0, cx - 64)
                bw = min(128, ww - bx)
                found.append((res, crop_canon, (bx, 4, bw, wh - 8)))
        return found
