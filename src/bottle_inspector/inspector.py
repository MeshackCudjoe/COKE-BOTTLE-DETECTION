"""
Unified BottleInspector engine orchestrating the 6 functional defect checks.
Ports MATLAB find_faults.m into modern object-oriented Python.
"""

from __future__ import annotations
import os
import time
from typing import Union, Optional, List
import cv2
import numpy as np

from .config import InspectorConfig
from .models import (
    InspectionResult,
    SingleFaultResult,
    FaultStatus,
    BoundingBox
)
from .cap import inspect_cap
from .fill_level import inspect_fill_level
from .label import inspect_label_presence
from .label_print import inspect_label_print
from .label_straight import inspect_label_straight
from .deformed import inspect_deformed


class BottleInspector:
    """
    Industrial automated inspection engine for Coca-Cola soft drink bottles.

    Executes sequential computer vision checks for 7 critical defects:
    1. Cap Missing
    2. Under-Filled
    3. Over-Filled
    4. Missing Label
    5. Blank Label Print
    6. Crooked / Non-Straight Label
    7. Deformed Bottle Sidewall
    """

    def __init__(self, config: Optional[InspectorConfig] = None) -> None:
        if config is None:
            default_config_path = os.path.join(
                os.path.dirname(__file__), "config.yaml"
            )
            config = InspectorConfig.from_yaml(default_config_path)
        self.config = config

    @classmethod
    def from_config(cls, config_path: str) -> "BottleInspector":
        """Instantiate BottleInspector from a YAML configuration path."""
        config = InspectorConfig.from_yaml(config_path)
        return cls(config)

    def load_image(self, image_input: Union[str, np.ndarray]) -> np.ndarray:
        """
        Load an image and guarantee an RGB uint8 format.

        Args:
            image_input: File path to image or existing NumPy array.

        Returns:
            RGB image as uint8 NumPy array.
        """
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image file not found: {image_input}")
            bgr = cv2.imread(image_input)
            if bgr is None:
                raise ValueError(f"Failed to decode image from path: {image_input}")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, np.ndarray):
            if image_input.ndim == 2:
                # Grayscale to RGB
                return cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
            elif image_input.shape[2] == 4:
                return cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
            return image_input.copy()
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

    def inspect(self, image_input: Union[str, np.ndarray]) -> InspectionResult:
        """
        Alias for find_faults: executes comprehensive defect inspection.
        """
        return self.find_faults(image_input)

    def find_faults(self, image_input: Union[str, np.ndarray]) -> InspectionResult:
        """
        Inspect a bottle image and return a structured InspectionResult.
        Equivalent to MATLAB find_faults(I).

        Args:
            image_input: Image filepath or NumPy array.

        Returns:
            InspectionResult dataclass containing full inspection telemetry.
        """
        start_time = time.perf_counter()
        image_path = image_input if isinstance(image_input, str) else "numpy_array"
        img_rgb = self.load_image(image_input)

        # 1. Cap inspection
        cap_result = inspect_cap(img_rgb, self.config.cap)

        # 2. Fill level inspection
        fill_result = inspect_fill_level(img_rgb, self.config.fill_level)
        is_underfilled = (fill_result.message == "Under-filled")

        # 3. Label presence inspection
        label_result = inspect_label_presence(img_rgb, self.config.label)
        label_is_missing = label_result.is_fault

        # 4. Label print inspection (skipped if label is missing)
        print_result = inspect_label_print(
            img_rgb, self.config.label_print, label_is_missing=label_is_missing
        )

        # 5. Label straightness inspection (skipped if label is missing)
        straight_result = inspect_label_straight(
            img_rgb, self.config.label_straight, label_is_missing=label_is_missing
        )

        # 6. Deformed bottle inspection (uncertain if underfilled)
        deformed_result = inspect_deformed(
            img_rgb, self.config.deformed, is_underfilled=is_underfilled
        )

        # Collect detected faults
        faults_detected: List[str] = []
        if cap_result.is_fault:
            faults_detected.append(cap_result.fault_name)
        if fill_result.is_fault:
            faults_detected.append(fill_result.fault_name)
        if label_result.is_fault:
            faults_detected.append(label_result.fault_name)
        if print_result.is_fault:
            faults_detected.append(print_result.fault_name)
        if straight_result.is_fault:
            faults_detected.append(straight_result.fault_name)
        if deformed_result.is_fault:
            faults_detected.append(deformed_result.fault_name)

        is_conforming = len(faults_detected) == 0
        execution_time_ms = (time.perf_counter() - start_time) * 1000.0

        return InspectionResult(
            image_path=image_path,
            is_conforming=is_conforming,
            cap=cap_result,
            fill_level=fill_result,
            label_present=label_result,
            label_print=print_result,
            label_straight=straight_result,
            deformed=deformed_result,
            faults_detected=faults_detected,
            execution_time_ms=execution_time_ms
        )

    def draw_annotated_overlay(
        self,
        image_input: Union[str, np.ndarray],
        result: Optional[InspectionResult] = None
    ) -> np.ndarray:
        """
        Draw visual bounding boxes and status labels over the bottle image.

        Args:
            image_input: Image filepath or NumPy array.
            result: Existing InspectionResult (if None, will run find_faults).

        Returns:
            Annotated RGB image as uint8 NumPy array.
        """
        img_rgb = self.load_image(image_input)
        if result is None:
            result = self.find_faults(img_rgb)

        annotated = img_rgb.copy()

        checks = [
            ("Cap", result.cap),
            ("Fill", result.fill_level),
            ("Label", result.label_present),
            ("Straight", result.label_straight),
            ("Deformed", result.deformed),
        ]

        # Colors in RGB
        green = (40, 200, 60)
        red = (230, 40, 40)
        amber = (240, 180, 20)

        for name, check in checks:
            if check.roi is None:
                continue

            x, y, w, h = check.roi.as_tuple()
            if check.status == FaultStatus.PASS:
                color = green
            elif check.status == FaultStatus.FAIL:
                color = red
            else:
                color = amber

            # Draw rectangle
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)

            # Draw label banner
            label_txt = f"{name}: {check.status.value}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.4
            thickness = 1
            (tw, th), baseline = cv2.getTextSize(label_txt, font, font_scale, thickness)

            badge_y = max(th + 4, y - 4)
            cv2.rectangle(
                annotated,
                (x, badge_y - th - 3),
                (x + tw + 4, badge_y + 3),
                color,
                -1
            )
            cv2.putText(
                annotated,
                label_txt,
                (x + 2, badge_y),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA
            )

        return annotated
