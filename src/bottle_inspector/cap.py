"""
Cap presence and missing cap defect detection.
Ports MATLAB cap.m logic with bottle-centered ROI alignment and background illumination normalization.
"""

from __future__ import annotations
from typing import Optional
import cv2
import numpy as np

from .config import CapConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox


def inspect_cap(
    image_rgb: np.ndarray,
    config: CapConfig,
    center_x: Optional[int] = None,
    bg_luminance: Optional[float] = None,
    full_height: bool = False,
) -> SingleFaultResult:
    """
    Inspect the top closure neck of the bottle for a missing cap.

    Aligns the inspection window horizontally with `center_x` (when provided by
    the bottle localizer) and normalizes pixel intensities against the local
    background luminance so moderate lighting changes do not cause false alarms.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    window_y = int(np.ceil(config.height_ratio * h))
    ref_window_x = int(np.ceil(config.width_ratio * w))
    window_x = int(np.ceil(0.24 * w)) if full_height else ref_window_x

    if center_x is not None:
        col_start = max(0, min(w - window_x, int(center_x) - window_x // 2))
        col_end = min(w, col_start + window_x)
    else:
        x1 = int(np.ceil(config.x_offset_ratio * w))
        col_start = max(0, x1 - 1)
        col_end = min(w, x1 + window_x)

    row_start = config.y_start
    row_end = min(h, window_y)

    cap_region = gray[row_start:row_end, col_start:col_end]
    raw_sum = float(np.sum(cap_region, dtype=np.float64))

    # Normalize intensity sum against local upper background luminance (canonical ~225.0)
    if bg_luminance is None:
        # Estimate local backdrop from flanking upper margins outside the cap
        left_bg = gray[row_start:row_end, max(0, col_start - 30) : col_start]
        right_bg = gray[row_start:row_end, col_end : min(w, col_end + 30)]
        samples = [arr.mean() for arr in (left_bg, right_bg) if arr.size > 0]
        bg_lum = float(np.mean(samples)) if samples else 225.0
    else:
        bg_lum = float(bg_luminance)

    norm_scale = float(np.clip(225.0 / max(60.0, bg_lum), 0.72, 1.35))
    if full_height and cap_region.size > 0:
        # Scale mean intensity to canonical 0.5L cap window area so threshold remains uniform
        ref_area = float(ref_window_x * max(1, row_end - row_start))
        intensity_sum = float(np.mean(cap_region, dtype=np.float64)) * ref_area * norm_scale
    else:
        intensity_sum = raw_sum * norm_scale

    is_missing = intensity_sum > config.threshold_intensity_sum
    status = FaultStatus.FAIL if is_missing else FaultStatus.PASS
    message = "Cap Missing" if is_missing else "Cap Present"

    roi = BoundingBox(
        x=col_start,
        y=row_start,
        width=col_end - col_start,
        height=row_end - row_start,
    )

    return SingleFaultResult(
        fault_name="Cap Missing",
        is_fault=is_missing,
        status=status,
        metric_name="normalized_intensity_sum",
        metric_value=round(intensity_sum, 1),
        threshold=config.threshold_intensity_sum,
        message=message,
        roi=roi,
    )
