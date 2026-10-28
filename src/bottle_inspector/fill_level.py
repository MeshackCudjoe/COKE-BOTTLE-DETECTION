"""
Fill level (under-filled / over-filled) defect detection.
Ports MATLAB filled.m logic with OpenCV and NumPy.
"""

from __future__ import annotations
import cv2
import numpy as np

from .config import FillLevelConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox


def inspect_fill_level(image_rgb: np.ndarray, config: FillLevelConfig) -> SingleFaultResult:
    """
    Inspect the liquid fill level meniscus against nominal tolerances.

    Logic:
        Crops a meniscus inspection window at (x_start, y_start, width, height)
        and computes the histogram sum of dark pixels (intensity <= 150).
        - Underfilled if dark pixel sum < underfilled_threshold (e.g. 3500)
        - Overfilled if dark pixel sum > overfilled_threshold (e.g. 5500)
        - Conforming / Normal-filled if within [3500, 5500]

    Args:
        image_rgb: Input RGB image as uint8 NumPy array.
        config: Fill level configuration parameters.

    Returns:
        SingleFaultResult with fill level status and pixel count.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    x_start = int(np.ceil(config.x_offset_ratio * w))
    y_start = config.y_start

    # MATLAB 1-indexed: for i = y:y+len_y, j = x:x+len_x
    # Python 0-indexed: [y-1 : y+len_y, x-1 : x+len_x]
    col_start = max(0, x_start - 1)
    col_end = min(w, x_start + config.width)
    row_start = max(0, y_start - 1)
    row_end = min(h, y_start + config.height)

    cropped = gray[row_start:row_end, col_start:col_end]
    dark_pixel_count = float(np.sum(cropped <= config.dark_pixel_max_val))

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
        height=row_end - row_start
    )

    return SingleFaultResult(
        fault_name=fault_name,
        is_fault=is_fault,
        status=status,
        metric_name="dark_pixel_count_le150",
        metric_value=dark_pixel_count,
        threshold=(config.underfilled_threshold, config.overfilled_threshold),
        message=message,
        roi=roi
    )
