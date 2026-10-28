"""
Label presence / missing label defect detection.
Ports MATLAB label.m logic with OpenCV and NumPy.
"""

from __future__ import annotations
import numpy as np

from .config import LabelConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox


def inspect_label_presence(image_rgb: np.ndarray, config: LabelConfig) -> SingleFaultResult:
    """
    Inspect the bottle body region to detect whether a label is present or missing.

    Logic:
        Crops the label body window on the Red channel of RGB (image_rgb[:, :, 0]).
        The distinctive red Coca-Cola label reflects high red intensity (>150).
        If the label is absent, the dark liquid behind the glass causes dark pixels
        (<=150) to dominate over bright pixels (>150).
        Fault (Label missing) if dark_pixels > bright_pixels.

    Args:
        image_rgb: Input RGB image as uint8 NumPy array.
        config: Label presence configuration parameters.

    Returns:
        SingleFaultResult with detection status and pixel counts.
    """
    h, w, _ = image_rgb.shape
    # Red channel in RGB is index 0
    channel_idx = 0 if config.channel == "red" else 1
    channel_img = image_rgb[:, :, channel_idx]

    # MATLAB 1-indexed: image_crop(I_red, 100, 170, 125, 116)
    # Python 0-indexed: [170-1 : 170+116, 100-1 : 100+125]
    col_start = max(0, config.x_start - 1)
    col_end = min(w, config.x_start + config.width)
    row_start = max(0, config.y_start - 1)
    row_end = min(h, config.y_start + config.height)

    cropped = channel_img[row_start:row_end, col_start:col_end]
    s_black = float(np.sum(cropped <= config.dark_pixel_threshold))
    s_white = float(cropped.size - s_black)

    is_missing = s_black > s_white
    status = FaultStatus.FAIL if is_missing else FaultStatus.PASS
    message = "Label missing" if is_missing else "Label Present"

    roi = BoundingBox(
        x=col_start,
        y=row_start,
        width=col_end - col_start,
        height=row_end - row_start
    )

    return SingleFaultResult(
        fault_name="Missing Label",
        is_fault=is_missing,
        status=status,
        metric_name="dark_pixel_ratio",
        metric_value=round(s_black / max(1.0, float(cropped.size)), 4),
        threshold=0.5,
        message=message,
        roi=roi
    )
