"""
Label print defect detection (unprinted / blank label paper).
Ports MATLAB labelprint.m logic with OpenCV and NumPy.
"""

from __future__ import annotations
import numpy as np

from .config import LabelPrintConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox


def inspect_label_print(image_rgb: np.ndarray, config: LabelPrintConfig, label_is_missing: bool = False) -> SingleFaultResult:
    """
    Inspect the label region for blank / unprinted label defect.

    Logic:
        Crops label window on the Red channel. Coca-Cola text printing introduces
        darker red/contrasting typography pixels (intensity <= 200).
        If the ratio of pixels <= 200 over total pixels is < min_print_ratio (0.30),
        the label paper is blank or unprinted.
        If the label itself is missing, this check is flagged as SKIPPED.

    Args:
        image_rgb: Input RGB image as uint8 NumPy array.
        config: Label print configuration parameters.
        label_is_missing: Boolean indicating whether the parent label is absent.

    Returns:
        SingleFaultResult with detection status and print ratio.
    """
    if label_is_missing:
        return SingleFaultResult(
            fault_name="No Label Print",
            is_fault=False,
            status=FaultStatus.SKIPPED,
            metric_name="print_ratio",
            metric_value=0.0,
            threshold=config.min_print_ratio,
            message="NULL since no Label",
            roi=None
        )

    h, w, _ = image_rgb.shape
    channel_idx = 0 if config.channel == "red" else 1
    channel_img = image_rgb[:, :, channel_idx]

    col_start = max(0, config.x_start - 1)
    col_end = min(w, config.x_start + config.width)
    row_start = max(0, config.y_start - 1)
    row_end = min(h, config.y_start + config.height)

    cropped = channel_img[row_start:row_end, col_start:col_end]
    dark_count = float(np.sum(cropped <= config.dark_pixel_threshold))
    total_pixels = float(cropped.size)
    print_ratio = dark_count / max(1.0, total_pixels)

    is_unprinted = print_ratio < config.min_print_ratio
    status = FaultStatus.FAIL if is_unprinted else FaultStatus.PASS
    message = "Label Print Missing" if is_unprinted else "Label Print Present"

    roi = BoundingBox(
        x=col_start,
        y=row_start,
        width=col_end - col_start,
        height=row_end - row_start
    )

    return SingleFaultResult(
        fault_name="No Label Print",
        is_fault=is_unprinted,
        status=status,
        metric_name="print_ratio",
        metric_value=round(print_ratio, 4),
        threshold=config.min_print_ratio,
        message=message,
        roi=roi
    )
