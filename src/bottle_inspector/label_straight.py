"""
Label alignment and straightness defect detection (crooked / tilted label).
Measures peak horizontal row white-border alignment on the Green channel within a
bottle-localized upper label band so vertical/horizontal bottle shifts do not cause
false positives.
"""

from __future__ import annotations
from typing import Optional
import cv2
import numpy as np

from .config import LabelStraightConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox


def inspect_label_straight(
    image_rgb: np.ndarray,
    config: LabelStraightConfig,
    label_is_missing: bool = False,
    center_x: Optional[int] = None,
    label_top_y: Optional[int] = None,
    bg_luminance: Optional[float] = None,
    full_height: bool = False,
) -> SingleFaultResult:
    """
    Inspect the label alignment to detect whether the label is straight or crooked.

    Logic:
        Locates the upper label boundary band centered on `center_x` and `label_top_y`,
        thresholds the Green channel to isolate the crisp white upper label border,
        and measures the maximum horizontal row white percentage across the band.
        A straight horizontal label aligns with image scanlines (52-92% peak row white),
        whereas a crooked/tilted label cuts diagonally across rows (6-41% peak row white).
        If the label is missing, this check is flagged as SKIPPED.
    """
    if label_is_missing:
        return SingleFaultResult(
            fault_name="Label Straight",
            is_fault=False,
            status=FaultStatus.SKIPPED,
            metric_name="peak_row_white_pct",
            metric_value=0.0,
            threshold=config.min_white_percentage,
            message="Skipped — no label present",
            roi=None,
        )

    h, w, _ = image_rgb.shape
    channel_idx = 1 if config.channel == "green" else 0
    channel_img = image_rgb[:, :, channel_idx]

    if center_x is not None:
        col_start = max(0, min(w - config.width, int(center_x) - config.width // 2))
        col_end = min(w, col_start + config.width)
    else:
        col_start = max(0, config.x_start - 1)
        col_end = min(w, config.x_start + config.width)

    y_anchor = int(label_top_y) if label_top_y is not None else config.y_start
    # Search window around upper label boundary (vertical tolerance for bottle shift)
    band_h = max(config.sub_crop_height, 44)
    row_start = max(0, min(h - band_h, y_anchor - 18))
    row_end = min(h, row_start + band_h)

    strip = channel_img[row_start:row_end, col_start:col_end]

    if bg_luminance is not None and bg_luminance > 40.0:
        eff_thresh = int(np.clip(config.binarize_threshold * (bg_luminance / 225.0), 130, 225))
    else:
        eff_thresh = config.binarize_threshold

    binarized = (strip > eff_thresh).astype(np.float32)
    row_white_pcts = binarized.mean(axis=1) * 100.0
    peak_row_white_pct = float(np.max(row_white_pcts)) if row_white_pcts.size > 0 else 0.0

    is_crooked = peak_row_white_pct <= config.min_white_percentage
    status = FaultStatus.FAIL if is_crooked else FaultStatus.PASS
    message = "Label Not Straight" if is_crooked else "Label Straight"

    # Fallback for borderless red labels (e.g. Coca-Cola Zero Sugar black-on-red labels
    # that have no white top stripe): only triggers when no white border is detected above
    # the red upper label boundary, preserving exact behavior for Classic white-bordered labels.
    if is_crooked:
        cx_eff = int(center_x) if center_x is not None else (col_start + col_end) // 2
        half_span = 26 if full_height else 38
        rx0 = max(0, cx_eff - half_span)
        rx1 = min(w, cx_eff + half_span)
        ry0 = max(0, y_anchor - 18)
        ry1 = min(h, y_anchor + 26)
        hsv_band = cv2.cvtColor(
            cv2.cvtColor(image_rgb[ry0:ry1, rx0:rx1], cv2.COLOR_RGB2BGR),
            cv2.COLOR_BGR2HSV,
        )
        is_red_b = (
            ((hsv_band[:, :, 0] <= 14) | (hsv_band[:, :, 0] >= 165))
            & (hsv_band[:, :, 1] >= 75)
            & (hsv_band[:, :, 2] >= 45)
        )
        hsv_full = cv2.cvtColor(
            cv2.cvtColor(image_rgb[max(0, ry0 - 8) : ry1, rx0:rx1], cv2.COLOR_RGB2BGR),
            cv2.COLOR_BGR2HSV,
        )
        is_wht_full = (hsv_full[:, :, 1] < 75) & (hsv_full[:, :, 2] > 175)
        pad_top = ry0 - max(0, ry0 - 8)

        top_ys = []
        cols = []
        has_white_above = 0
        for c_idx in range(is_red_b.shape[1]):
            r_idxs = np.where(is_red_b[:, c_idx])[0]
            if len(r_idxs) >= 2:
                ty = int(r_idxs[0])
                top_ys.append(ty)
                cols.append(c_idx)
                y_end_w = ty + pad_top
                y_start_w = max(0, y_end_w - 7)
                if y_end_w > y_start_w and np.any(is_wht_full[y_start_w:y_end_w, c_idx]):
                    has_white_above += 1

        if len(top_ys) >= max(25, int(0.6 * is_red_b.shape[1])):
            wht_above_frac = has_white_above / float(len(top_ys))
            if full_height or wht_above_frac < 0.06:
                ys_arr = np.array(top_ys, dtype=np.float32)
                xs_arr = np.array(cols, dtype=np.float32)
                slope_pct = abs(float(np.polyfit(xs_arr, ys_arr, 1)[0])) * 100.0
                spread_px = float(np.percentile(ys_arr, 90) - np.percentile(ys_arr, 10))
                if slope_pct <= 8.0 and spread_px <= 6.0:
                    is_crooked = False
                    status = FaultStatus.PASS
                    message = "Label Straight (borderless red edge)"
                    peak_row_white_pct = round(max(0.0, 100.0 - slope_pct * 5.0 - spread_px * 2.0), 2)
                else:
                    message = f"Label Not Straight (edge slope={slope_pct:.1f}%, spread={spread_px:.1f}px)"

    roi = BoundingBox(
        x=col_start,
        y=row_start,
        width=col_end - col_start,
        height=row_end - row_start,
    )

    return SingleFaultResult(
        fault_name="Label Straight",
        is_fault=is_crooked,
        status=status,
        metric_name="peak_row_white_pct",
        metric_value=round(peak_row_white_pct, 2),
        threshold=config.min_white_percentage,
        message=message,
        roi=roi,
    )
