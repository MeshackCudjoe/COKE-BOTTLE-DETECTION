"""
Fill level (under-filled / over-filled) defect detection.
Ports MATLAB filled.m logic with bottle-centered ROI alignment and brightness adaptation.
"""

from __future__ import annotations
from typing import Optional
import cv2
import numpy as np

from .config import FillLevelConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox


def inspect_fill_level(
    image_rgb: np.ndarray,
    config: FillLevelConfig,
    center_x: Optional[int] = None,
    bg_luminance: Optional[float] = None,
) -> SingleFaultResult:
    """
    Inspect the liquid fill level meniscus against nominal tolerances.

    Aligns the meniscus window horizontally with `center_x` when provided and
    adapts the dark-pixel intensity cutoff to the estimated backdrop luminance.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    if center_x is not None:
        col_start = max(0, min(w - config.width, int(center_x) - config.width // 2))
        col_end = min(w, col_start + config.width)
    else:
        x_start = int(np.ceil(config.x_offset_ratio * w))
        col_start = max(0, x_start - 1)
        col_end = min(w, x_start + config.width)

    row_start = max(0, config.y_start - 1)
    row_end = min(h, config.y_start + config.height)

    cropped = gray[row_start:row_end, col_start:col_end]

    if bg_luminance is not None and bg_luminance > 40.0:
        eff_dark_max = int(np.clip(config.dark_pixel_max_val * (bg_luminance / 225.0), 105, 195))
    else:
        eff_dark_max = config.dark_pixel_max_val

    dark_pixel_count = float(np.sum(cropped <= eff_dark_max))

    if dark_pixel_count < config.underfilled_threshold:
        is_fault = True
        status = FaultStatus.FAIL
        message = "Under-filled"
        fault_name = "Under-Filled"
    elif dark_pixel_count > config.overfilled_threshold:
        is_fault = True
        status = FaultStatus.FAIL
        message = "Over-filled"
        fault_name = "Over-Filled"
    else:
        is_fault = False
        status = FaultStatus.PASS
        message = "Normal-filled"
        fault_name = "Normal Fill Level"

    roi = BoundingBox(
        x=col_start,
        y=row_start,
        width=col_end - col_start,
        height=row_end - row_start,
    )

    return SingleFaultResult(
        fault_name=fault_name,
        is_fault=is_fault,
        status=status,
        metric_name="dark_pixel_count_le150",
        metric_value=dark_pixel_count,
        threshold=(config.underfilled_threshold, config.overfilled_threshold),
        message=message,
        roi=roi,
    )
