"""
Label alignment and straightness defect detection (crooked / tilted label).
Measures peak horizontal row white-border alignment on the Green channel within a
bottle-localized upper label band so vertical/horizontal bottle shifts do not cause
false positives.
"""

from __future__ import annotations
from typing import Optional
import numpy as np

from .config import LabelStraightConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox


def inspect_label_straight(
    image_rgb: np.ndarray,
    config: LabelStraightConfig,
    label_is_missing: bool = False,
    center_x: Optional[int] = None,
    label_top_y: Optional[int] = None,
    bg_luminance: Optional[float] = None,
) -> SingleFaultResult:
    """
    Inspect the label alignment to detect whether the label is straight or crooked.

    Logic:
        Locates the upper label boundary band centered on `center_x` and `label_top_y`,
        thresholds the Green channel to isolate the crisp white upper label border,
        and measures the maximum horizontal row white percentage across the band.
        A straight horizontal label aligns with image scanlines (52-92% peak row white),
        whereas a crooked/tilted label cuts diagonally across rows (6-41% peak row white).
        If the label is missing, this check is flagged as SKIPPED.
    """
    if label_is_missing:
        return SingleFaultResult(
            fault_name="Label Straight",
            is_fault=False,
            status=FaultStatus.SKIPPED,
            metric_name="peak_row_white_pct",
            metric_value=0.0,
            threshold=config.min_white_percentage,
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
    # Search window around upper label boundary (vertical tolerance for bottle shift)
    band_h = max(config.sub_crop_height, 44)
    row_start = max(0, min(h - band_h, y_anchor - 18))
    row_end = min(h, row_start + band_h)

    strip = channel_img[row_start:row_end, col_start:col_end]

    if bg_luminance is not None and bg_luminance > 40.0:
        eff_thresh = int(np.clip(config.binarize_threshold * (bg_luminance / 225.0), 130, 225))
    else:
        eff_thresh = config.binarize_threshold

    binarized = (strip > eff_thresh).astype(np.float32)
    row_white_pcts = binarized.mean(axis=1) * 100.0
    peak_row_white_pct = float(np.max(row_white_pcts)) if row_white_pcts.size > 0 else 0.0

    is_crooked = peak_row_white_pct <= config.min_white_percentage
    status = FaultStatus.FAIL if is_crooked else FaultStatus.PASS
    message = "Label Not Straight" if is_crooked else "Label Straight"

    roi = BoundingBox(
        x=col_start,
        y=row_start,
        width=col_end - col_start,
        height=row_end - row_start,
    )

    return SingleFaultResult(
        fault_name="Label Straight",
        is_fault=is_crooked,
        status=status,
        metric_name="peak_row_white_pct",
        metric_value=round(peak_row_white_pct, 2),
        threshold=config.min_white_percentage,
        message=message,
        roi=roi,
    )
