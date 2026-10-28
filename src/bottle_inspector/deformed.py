"""
Bottle body deformation and structural defect detection.
Ports MATLAB deformed.m and get_hough_result.m logic with OpenCV, SciPy, and NumPy.
"""

from __future__ import annotations
import cv2
import numpy as np
from scipy import ndimage
from typing import Tuple

from .config import DeformedConfig
from .models import SingleFaultResult, FaultStatus, BoundingBox


def _calculate_regionprops(binary_mask: np.ndarray) -> Tuple[float, float, int]:
    """
    Calculate equivalent ellipse MajorAxisLength, MinorAxisLength, and Area
    matching MATLAB regionprops mathematical definitions.
    """
    pts = np.argwhere(binary_mask > 0)
    if len(pts) == 0:
        return 0.0, 1e-6, 0

    area = int(len(pts))
    # y is row index, x is col index
    y = pts[:, 0].astype(np.float64)
    x = pts[:, 1].astype(np.float64)

    x_bar = np.mean(x)
    y_bar = np.mean(y)

    u20 = np.mean((x - x_bar) ** 2)
    u02 = np.mean((y - y_bar) ** 2)
    u11 = np.mean((x - x_bar) * (y - y_bar))

    delta = np.sqrt(4.0 * (u11 ** 2) + ((u20 - u02) ** 2))
    lambda1 = (u20 + u02 + delta) / 2.0
    lambda2 = max(0.0, (u20 + u02 - delta) / 2.0)

    major_axis = 4.0 * np.sqrt(max(0.0, lambda1))
    minor_axis = 4.0 * np.sqrt(max(0.0, lambda2)) if lambda2 > 0 else 1e-6

    return float(major_axis), float(minor_axis), area


def _hough_line_check(cleaned_mask: np.ndarray, config: DeformedConfig) -> int:
    """
    Fallback Hough line angle analysis matching MATLAB get_hough_result.m.

    Returns:
        1 if deformed line angles detected (<22 or >28 deg from non-vertical),
        0 if lines are conforming,
        -1 if no relevant lines detected.
    """
    uint8_mask = (cleaned_mask * 255).astype(np.uint8)
    edges = cv2.Canny(uint8_mask, config.hough_canny_low, config.hough_canny_high)
    lines = cv2.HoughLines(edges, 1, np.pi / 180.0, threshold=config.hough_threshold)

    if lines is None or len(lines) == 0:
        return -1

    angles = []
    for line in lines[:5]:
        theta = float(line[0][1]) * 180.0 / np.pi
        angles.append(abs(theta))

    # MATLAB get_hough_result.m: filter out angles within 15 degrees of 90
    filtered = [a for a in angles if abs(a - 90.0) >= 15.0]

    if len(filtered) == 0:
        return -1

    if any(a < 22.0 or a > 28.0 for a in filtered):
        return 1
    return 0


def inspect_deformed(
    image_rgb: np.ndarray,
    config: DeformedConfig,
    is_underfilled: bool = False
) -> SingleFaultResult:
    """
    Inspect bottle sidewalls for physical deformation or crushing.

    Logic:
        1. If the bottle is severely underfilled, the internal meniscus interferes
           with contour silhouette thresholding, returning UNCERTAIN.
        2. Crops green channel at (x=100, y=60, w=140, h=115).
        3. Thresholds dark liquid region (< 100).
        4. Fills morphological holes (binary_fill_holes).
        5. Removes noise components with area < min_component_area (1000).
        6. Extracts regionprops (MajorAxis / MinorAxis ratio and Area).
        7. Classifies:
           - Deformed if ratio in [3.0, 3.9] and Area < 4000
           - Normal if ratio in [3.4, 3.9] and Area > 4000
           - Otherwise evaluates Hough line angles (get_hough_result)

    Args:
        image_rgb: Input RGB image as uint8 NumPy array.
        config: Deformed bottle configuration parameters.
        is_underfilled: Boolean indicating whether the bottle is underfilled.

    Returns:
        SingleFaultResult with deformation status and geometric metrics.
    """
    if is_underfilled:
        return SingleFaultResult(
            fault_name="Deformed Bottle",
            is_fault=False,
            status=FaultStatus.UNCERTAIN,
            metric_name="aspect_ratio",
            metric_value=0.0,
            threshold=(config.normal_ratio_min, config.normal_ratio_max),
            message="Uncertain since Underfilled",
            roi=None
        )

    h, w, _ = image_rgb.shape
    channel_idx = 1 if config.channel == "green" else 0
    channel_img = image_rgb[:, :, channel_idx]

    # MATLAB 1-indexed: image_crop(I_green, 100, 60, 140, 115)
    # Python 0-indexed: [60-1 : 60+115, 100-1 : 100+140]
    col_start = max(0, config.x_start - 1)
    col_end = min(w, config.x_start + config.width)
    row_start = max(0, config.y_start - 1)
    row_end = min(h, config.y_start + config.height)

    cropped = channel_img[row_start:row_end, col_start:col_end]
    thresh = (cropped < config.dark_threshold)

    # Morphological hole filling
    filled = ndimage.binary_fill_holes(thresh)

    # Remove small objects < 1000 pixels (bwareaopen)
    lbl, num_features = ndimage.label(filled)
    cleaned = np.zeros_like(filled, dtype=bool)
    for c in range(1, num_features + 1):
        if np.sum(lbl == c) >= config.min_component_area:
            cleaned[lbl == c] = True

    major, minor, area = _calculate_regionprops(cleaned)
    ratio = major / minor if minor > 0 else 0.0

    # Decision tree matching MATLAB deformed.m
    if (config.deformed_ratio_min < ratio < config.deformed_ratio_max) and (area < config.deformed_area_max):
        is_deformed = True
    elif (config.normal_ratio_min < ratio < config.normal_ratio_max) and (area > config.normal_area_min):
        is_deformed = False
    else:
        # Fallback to Hough line check
        hough_res = _hough_line_check(cleaned, config)
        is_deformed = (hough_res == 1)

    status = FaultStatus.FAIL if is_deformed else FaultStatus.PASS
    message = "Deformed" if is_deformed else "Not Deformed"

    roi = BoundingBox(
        x=col_start,
        y=row_start,
        width=col_end - col_start,
        height=row_end - row_start
    )

    return SingleFaultResult(
        fault_name="Deformed Bottle",
        is_fault=is_deformed,
        status=status,
        metric_name="aspect_ratio",
        metric_value=round(ratio, 2),
        threshold=(config.normal_ratio_min, config.normal_ratio_max),
        message=message,
        roi=roi
    )
