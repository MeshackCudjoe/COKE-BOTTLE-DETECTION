"""
Label print defect detection (unprinted / blank label paper).
Uses the Green channel (as documented in Prasad et al. Section 5.4 and labelprint.m
comments) with bottle-centered ROI alignment and brightness adaptation.
"""

from __future__ import annotations
from typing import Optional
import numpy as np

from .config import LabelPrintConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox


def inspect_label_print(
    image_rgb: np.ndarray,
    config: LabelPrintConfig,
    label_is_missing: bool = False,
    center_x: Optional[int] = None,
    label_top_y: Optional[int] = None,
    bg_luminance: Optional[float] = None,
) -> SingleFaultResult:
    """
    Inspect the label region for blank / unprinted label defect.

    On the Green channel of RGB, a printed Coca-Cola label has strong red
    background and high-contrast printed areas (G <= 200 ratio typically 0.71..0.97),
    whereas blank unprinted label paper has high Green reflectance across the
    strip (G <= 200 ratio typically 0.34..0.49).
    If the label itself is missing, this check is flagged as SKIPPED.
    """
    if label_is_missing:
        return SingleFaultResult(
            fault_name="No Label Print",
            is_fault=False,
            status=FaultStatus.SKIPPED,
            metric_name="print_ratio",
            metric_value=0.0,
            threshold=config.min_print_ratio,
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
    row_start = max(0, min(h - config.height, y_anchor - 1))
    row_end = min(h, row_start + config.height)

    cropped = channel_img[row_start:row_end, col_start:col_end]

    if bg_luminance is not None and bg_luminance > 40.0:
        eff_thresh = int(np.clip(config.dark_pixel_threshold * (bg_luminance / 225.0), 140, 235))
    else:
        eff_thresh = config.dark_pixel_threshold

    dark_count = float(np.sum(cropped <= eff_thresh))
    total_pixels = float(cropped.size)
    print_ratio = dark_count / max(1.0, total_pixels)

    is_unprinted = print_ratio < config.min_print_ratio
    status = FaultStatus.FAIL if is_unprinted else FaultStatus.PASS
    message = "Label Print Missing" if is_unprinted else "Label Print Present"

    roi = BoundingBox(
        x=col_start,
        y=row_start,
        width=col_end - col_start,
        height=row_end - row_start,
    )

    return SingleFaultResult(
        fault_name="No Label Print",
        is_fault=is_unprinted,
        status=status,
        metric_name="print_ratio",
        metric_value=round(print_ratio, 4),
        threshold=config.min_print_ratio,
        message=message,
        roi=roi,
    )
