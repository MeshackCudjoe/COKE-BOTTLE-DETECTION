"""
Label presence / missing label defect detection.
Ports MATLAB label.m logic with bottle-centered ROI alignment and brightness adaptation.
"""

from __future__ import annotations
from typing import Optional
import numpy as np

from .config import LabelConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox


def inspect_label_presence(
    image_rgb: np.ndarray,
    config: LabelConfig,
    center_x: Optional[int] = None,
    label_top_y: Optional[int] = None,
    bg_luminance: Optional[float] = None,
) -> SingleFaultResult:
    """
    Inspect the bottle body region to detect whether a label is present or missing.
    """
    h, w, _ = image_rgb.shape
    channel_idx = 0 if config.channel == "red" else 1
    channel_img = image_rgb[:, :, channel_idx]

    if center_x is not None:
        col_start = max(0, min(w - config.width, int(center_x) - config.width // 2))
        col_end = min(w, col_start + config.width)
    else:
        col_start = max(0, config.x_start - 1)
        col_end = min(w, config.x_start + config.width)

    y_anchor = int(label_top_y) if label_top_y is not None else config.y_start
    row_start = max(0, min(h - config.height, y_anchor - 1))
    row_end = min(h, row_start + config.height)

    cropped = channel_img[row_start:row_end, col_start:col_end]

    if bg_luminance is not None and bg_luminance > 40.0:
        eff_thresh = int(np.clip(config.dark_pixel_threshold * (bg_luminance / 225.0), 100, 195))
    else:
        eff_thresh = config.dark_pixel_threshold

    s_black = float(np.sum(cropped <= eff_thresh))
    s_white = float(cropped.size - s_black)

    is_missing = s_black > s_white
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
