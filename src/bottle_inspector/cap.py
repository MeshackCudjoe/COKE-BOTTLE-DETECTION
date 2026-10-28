"""
Cap presence and missing cap defect detection.
Ports MATLAB cap.m logic with OpenCV and NumPy.
"""

from __future__ import annotations
import cv2
import numpy as np
from typing import Tuple

from .config import CapConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox


def inspect_cap(image_rgb: np.ndarray, config: CapConfig) -> SingleFaultResult:
    """
    Inspect the top closure neck of the bottle for a missing cap.

    Logic:
        Converts image to grayscale, focuses on the upper bottle closure region
        defined by height_ratio and width_ratio. Calculates the total intensity
        sum within the window. If the cap is missing, ambient background illumination
        passes through the glass neck, elevating the sum above threshold_intensity_sum.

    Args:
        image_rgb: Input RGB image as uint8 NumPy array (H x W x 3).
        config: Cap detection configuration parameters.

    Returns:
        SingleFaultResult with detection status and intensity sum.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    window_y = int(np.ceil(config.height_ratio * h))
    window_x = int(np.ceil(config.width_ratio * w))
    x1 = int(np.ceil(config.x_offset_ratio * w))

    # In MATLAB 1-indexed: y1 = 1, y3 = window_y; j = x1 to x1 + window_x
    # In Python 0-indexed: row 0:window_y, col (x1 - 1):(x1 + window_x)
    col_start = max(0, x1 - 1)
    col_end = min(w, x1 + window_x)
    row_start = config.y_start
    row_end = min(h, window_y)

    cap_region = gray[row_start:row_end, col_start:col_end]
    intensity_sum = float(np.sum(cap_region, dtype=np.float64))

    is_missing = intensity_sum > config.threshold_intensity_sum
    status = FaultStatus.FAIL if is_missing else FaultStatus.PASS
    message = "Cap Missing" if is_missing else "Cap Present"

    roi = BoundingBox(
        x=col_start,
        y=row_start,
        width=col_end - col_start,
        height=row_end - row_start
    )

    return SingleFaultResult(
        fault_name="Cap Missing",
        is_fault=is_missing,
        status=status,
        metric_name="intensity_sum",
        metric_value=intensity_sum,
        threshold=config.threshold_intensity_sum,
        message=message,
        roi=roi
    )
