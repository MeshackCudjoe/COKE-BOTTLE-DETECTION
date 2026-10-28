"""
Label alignment and straightness defect detection (crooked / tilted label).
Ports MATLAB labelstraight.m logic with OpenCV and NumPy.
"""

from __future__ import annotations
import numpy as np

from .config import LabelStraightConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox


def inspect_label_straight(image_rgb: np.ndarray, config: LabelStraightConfig, label_is_missing: bool = False) -> SingleFaultResult:
    """
    Inspect the label alignment to detect whether the label is straight or crooked.

    Logic:
        Crops label window on the Green channel of RGB (image_rgb[:, :, 1]).
        Applies a threshold of 200 (pixels > 200 -> 255, else 0).
        Crops the upper boundary strip (top 25 rows x 125 cols).
        Measures the percentage of white pixels (boundary line) in the sub-crop.
        - Straight label: white_percentage > min_white_percentage (12.0%)
        - Crooked / tilted label: white_percentage <= min_white_percentage (12.0%)
        If the label is missing, this check is flagged as SKIPPED.

    Args:
        image_rgb: Input RGB image as uint8 NumPy array.
        config: Label straightness configuration parameters.
        label_is_missing: Boolean indicating whether the parent label is absent.

    Returns:
        SingleFaultResult with straightness status and white percentage.
    """
    if label_is_missing:
        return SingleFaultResult(
            fault_name="Label Straight",
            is_fault=False,
            status=FaultStatus.SKIPPED,
            metric_name="white_percentage",
            metric_value=0.0,
            threshold=config.min_white_percentage,
            message="NULL since no Label",
            roi=None
        )

    h, w, _ = image_rgb.shape
    channel_idx = 1 if config.channel == "green" else 0
    channel_img = image_rgb[:, :, channel_idx]

    # MATLAB 1-indexed: image_crop(I_green, 120, 170, 125, 116)
    # Python 0-indexed: [170-1 : 170+116, 120-1 : 120+125]
    col_start = max(0, config.x_start - 1)
    col_end = min(w, config.x_start + config.width)
    row_start = max(0, config.y_start - 1)
    row_end = min(h, config.y_start + config.height)

    cropped = channel_img[row_start:row_end, col_start:col_end]
    cropped_thresh = np.where(cropped > config.binarize_threshold, 255, 0).astype(np.uint8)

    # Upper edge boundary sub-crop: rows 1..1+25 -> Python 0:sub_crop_height+1
    sub_h = min(cropped_thresh.shape[0], config.sub_crop_height + 1)
    sub_w = min(cropped_thresh.shape[1], config.sub_crop_width + 1)
    label_line = cropped_thresh[0:sub_h, 0:sub_w]

    white_count = float(np.sum(label_line == 255))
    total_sub_pixels = float(label_line.size)
    white_percentage = (white_count / max(1.0, total_sub_pixels)) * 100.0

    is_crooked = white_percentage <= config.min_white_percentage
    status = FaultStatus.FAIL if is_crooked else FaultStatus.PASS
    message = "Label Not Straight" if is_crooked else "Label Straight"

    roi = BoundingBox(
        x=col_start,
        y=row_start,
        width=col_end - col_start,
        height=row_end - row_start
    )

    return SingleFaultResult(
        fault_name="Label Straight",
        is_fault=is_crooked,
        status=status,
        metric_name="white_percentage",
        metric_value=round(white_percentage, 2),
        threshold=config.min_white_percentage,
        message=message,
        roi=roi
    )
