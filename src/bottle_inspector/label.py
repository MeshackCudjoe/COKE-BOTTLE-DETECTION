"""
Label presence / missing label defect detection.
Ports MATLAB label.m logic with bottle-centered ROI alignment and brightness adaptation.
"""

from __future__ import annotations
from typing import Optional
import cv2
import numpy as np

from .config import LabelConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox


def inspect_label_presence(
    image_rgb: np.ndarray,
    config: LabelConfig,
    center_x: Optional[int] = None,
    label_top_y: Optional[int] = None,
    bg_luminance: Optional[float] = None,
    label_bottom_y: Optional[int] = None,
    full_height: bool = False,
) -> SingleFaultResult:
    """
    Inspect the bottle body region to detect whether a label is present or missing.
    """
    h, w, _ = image_rgb.shape
    channel_idx = 0 if config.channel == "red" else 1
    channel_img = image_rgb[:, :, channel_idx]

    eff_w = 64 if full_height else config.width
    if center_x is not None:
        col_start = max(0, min(w - eff_w, int(center_x) - eff_w // 2))
        col_end = min(w, col_start + eff_w)
    else:
        col_start = max(0, config.x_start - 1)
        col_end = min(w, config.x_start + eff_w)

    y_anchor = int(label_top_y) if label_top_y is not None else config.y_start
    row_start = max(0, min(h - config.height, y_anchor - 1))
    if full_height and label_bottom_y is not None and label_bottom_y > row_start + 30:
        row_end = min(h, int(label_bottom_y) + 1)
    else:
        row_end = min(h, row_start + config.height)

    cropped = channel_img[row_start:row_end, col_start:col_end]

    if bg_luminance is not None and bg_luminance > 40.0:
        eff_thresh = int(np.clip(config.dark_pixel_threshold * (bg_luminance / 225.0), 100, 195))
    else:
        eff_thresh = config.dark_pixel_threshold

    s_black = float(np.sum(cropped <= eff_thresh))
    s_white = float(cropped.size - s_black)

    is_missing = s_black > s_white
    if full_height and is_missing:
        # Zero Sugar black-on-red labels have heavy black lettering on a bright red wrap;
        # confirm actual red label chromatic presence before flagging Missing Label.
        hsv_lbl = cv2.cvtColor(
            cv2.cvtColor(image_rgb[row_start:row_end, col_start:col_end], cv2.COLOR_RGB2BGR),
            cv2.COLOR_BGR2HSV,
        )
        red_frac = float(
            (
                ((hsv_lbl[:, :, 0] <= 14) | (hsv_lbl[:, :, 0] >= 165))
                & (hsv_lbl[:, :, 1] >= 75)
                & (hsv_lbl[:, :, 2] >= 45)
            ).mean()
        )
        if red_frac >= 0.35:
            is_missing = False
            s_black = max(0.0, float(cropped.size) * (1.0 - red_frac) * 0.5)
    status = FaultStatus.FAIL if is_missing else FaultStatus.PASS
    message = "Label missing" if is_missing else "Label Present"

    roi = BoundingBox(
        x=col_start,
        y=row_start,
        width=col_end - col_start,
        height=row_end - row_start,
    )

    return SingleFaultResult(
        fault_name="Missing Label",
        is_fault=is_missing,
        status=status,
        metric_name="dark_pixel_ratio",
        metric_value=round(s_black / max(1.0, float(cropped.size)), 4),
        threshold=0.5,
        message=message,
        roi=roi,
    )
