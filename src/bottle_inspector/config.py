"""
Configuration loader and validator for bottle inspector hyperparameters.
"""

from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Dict, Any
import yaml


@dataclass
class BottleDetectionConfig:
    enabled: bool = True
    min_confidence: float = 0.60
    uncertain_confidence: float = 0.38
    min_sharpness_lap_var: float = 55.0
    min_image_dim: int = 64


@dataclass
class PreprocessingConfig:
    normalize_illumination: bool
    target_luminance: float


@dataclass
class CapConfig:
    enabled: bool
    height_ratio: float
    width_ratio: float
    x_offset_ratio: float
    y_start: int
    threshold_intensity_sum: float
    color_space: str


@dataclass
class FillLevelConfig:
    enabled: bool
    x_offset_ratio: float
    y_start: int
    width: int
    height: int
    dark_pixel_max_val: int
    underfilled_threshold: int
    overfilled_threshold: int
    color_space: str


@dataclass
class LabelConfig:
    enabled: bool
    x_start: int
    y_start: int
    width: int
    height: int
    dark_pixel_threshold: int
    channel: str


@dataclass
class LabelPrintConfig:
    enabled: bool
    x_start: int
    y_start: int
    width: int
    height: int
    dark_pixel_threshold: int
    min_print_ratio: float
    channel: str


@dataclass
class LabelStraightConfig:
    enabled: bool
    x_start: int
    y_start: int
    width: int
    height: int
    sub_crop_x: int
    sub_crop_y: int
    sub_crop_width: int
    sub_crop_height: int
    binarize_threshold: int
    min_white_percentage: float
    channel: str


@dataclass
class DeformedConfig:
    enabled: bool
    x_start: int
    y_start: int
    width: int
    height: int
    dark_threshold: int
    min_component_area: int
    normal_ratio_min: float
    normal_ratio_max: float
    normal_area_min: int
    deformed_ratio_min: float
    deformed_ratio_max: float
    deformed_area_max: int
    hough_canny_low: int
    hough_canny_high: int
    hough_threshold: int
    channel: str


@dataclass
class InspectorConfig:
    """Root configuration holding all sub-module settings."""
    version: str
    bottle_detection: BottleDetectionConfig
    preprocessing: PreprocessingConfig
    cap: CapConfig
    fill_level: FillLevelConfig
    label: LabelConfig
    label_print: LabelPrintConfig
    label_straight: LabelStraightConfig
    deformed: DeformedConfig
    raw_dict: Dict[str, Any]

    @classmethod
    def from_yaml(cls, path: str) -> "InspectorConfig":
        """Load configuration from a YAML file."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InspectorConfig":
        """Construct typed InspectorConfig from dictionary."""
        bd_data = data.get("bottle_detection", {})
        bd_cfg = BottleDetectionConfig(
            enabled=bool(bd_data.get("enabled", True)),
            min_confidence=float(bd_data.get("min_confidence", 0.60)),
            uncertain_confidence=float(bd_data.get("uncertain_confidence", 0.38)),
            min_sharpness_lap_var=float(bd_data.get("min_sharpness_lap_var", 55.0)),
            min_image_dim=int(bd_data.get("min_image_dim", 64)),
        )

        pre_data = data.get("preprocessing", {})
        pre_cfg = PreprocessingConfig(
            normalize_illumination=bool(pre_data.get("normalize_illumination", False)),
            target_luminance=float(pre_data.get("target_luminance", 140.0)),
        )

        cap_data = data["cap"]
        cap_roi = cap_data.get("roi_factors", {})
        cap_cfg = CapConfig(
            enabled=cap_data.get("enabled", True),
            height_ratio=float(cap_roi.get("height_ratio", 0.18)),
            width_ratio=float(cap_roi.get("width_ratio", 0.33)),
            x_offset_ratio=float(cap_roi.get("x_offset_ratio", 0.333)),
            y_start=int(cap_roi.get("y_start", 0)),
            threshold_intensity_sum=float(cap_data.get("threshold_intensity_sum", 1170000.0)),
            color_space=cap_data.get("color_space", "grayscale"),
        )

        fill_data = data["fill_level"]
        fill_roi = fill_data.get("roi", {})
        fill_cfg = FillLevelConfig(
            enabled=fill_data.get("enabled", True),
            x_offset_ratio=float(fill_roi.get("x_offset_ratio", 0.333)),
            y_start=int(fill_roi.get("y_start", 60)),
            width=int(fill_roi.get("width", 120)),
            height=int(fill_roi.get("height", 115)),
            dark_pixel_max_val=int(fill_data.get("dark_pixel_max_val", 150)),
            underfilled_threshold=int(fill_data.get("underfilled_threshold", 3500)),
            overfilled_threshold=int(fill_data.get("overfilled_threshold", 7500)),
            color_space=fill_data.get("color_space", "grayscale"),
        )

        label_data = data["label"]
        label_roi = label_data.get("roi", {})
        label_cfg = LabelConfig(
            enabled=label_data.get("enabled", True),
            x_start=int(label_roi.get("x_start", 100)),
            y_start=int(label_roi.get("y_start", 170)),
            width=int(label_roi.get("width", 125)),
            height=int(label_roi.get("height", 116)),
            dark_pixel_threshold=int(label_data.get("dark_pixel_threshold", 150)),
            channel=label_data.get("channel", "red"),
        )

        print_data = data["label_print"]
        print_roi = print_data.get("roi", {})
        print_cfg = LabelPrintConfig(
            enabled=print_data.get("enabled", True),
            x_start=int(print_roi.get("x_start", 100)),
            y_start=int(print_roi.get("y_start", 170)),
            width=int(print_roi.get("width", 125)),
            height=int(print_roi.get("height", 116)),
            dark_pixel_threshold=int(print_data.get("dark_pixel_threshold", 200)),
            min_print_ratio=float(print_data.get("min_print_ratio", 0.60)),
            channel=print_data.get("channel", "green"),
        )

        straight_data = data["label_straight"]
        straight_roi = straight_data.get("roi", {})
        straight_sub = straight_data.get("sub_crop", {})
        straight_cfg = LabelStraightConfig(
            enabled=straight_data.get("enabled", True),
            x_start=int(straight_roi.get("x_start", 120)),
            y_start=int(straight_roi.get("y_start", 170)),
            width=int(straight_roi.get("width", 125)),
            height=int(straight_roi.get("height", 116)),
            sub_crop_x=int(straight_sub.get("x_start", 1)),
            sub_crop_y=int(straight_sub.get("y_start", 1)),
            sub_crop_width=int(straight_sub.get("width", 125)),
            sub_crop_height=int(straight_sub.get("height", 44)),
            binarize_threshold=int(straight_data.get("binarize_threshold", 185)),
            min_white_percentage=float(straight_data.get("min_white_percentage", 46.0)),
            channel=straight_data.get("channel", "green"),
        )

        def_data = data["deformed"]
        def_roi = def_data.get("roi", {})
        def_cfg = DeformedConfig(
            enabled=def_data.get("enabled", True),
            x_start=int(def_roi.get("x_start", 100)),
            y_start=int(def_roi.get("y_start", 60)),
            width=int(def_roi.get("width", 140)),
            height=int(def_roi.get("height", 115)),
            dark_threshold=int(def_data.get("dark_threshold", 100)),
            min_component_area=int(def_data.get("min_component_area", 1000)),
            normal_ratio_min=float(def_data.get("normal_ratio_min", 3.4)),
            normal_ratio_max=float(def_data.get("normal_ratio_max", 3.9)),
            normal_area_min=int(def_data.get("normal_area_min", 4000)),
            deformed_ratio_min=float(def_data.get("deformed_ratio_min", 3.0)),
            deformed_ratio_max=float(def_data.get("deformed_ratio_max", 3.9)),
            deformed_area_max=int(def_data.get("deformed_area_max", 4000)),
            hough_canny_low=int(def_data.get("hough_canny_low", 50)),
            hough_canny_high=int(def_data.get("hough_canny_high", 150)),
            hough_threshold=int(def_data.get("hough_threshold", 20)),
            channel=def_data.get("channel", "green"),
        )

        return cls(
            version=data.get("version", "3.0.0"),
            bottle_detection=bd_cfg,
            preprocessing=pre_cfg,
            cap=cap_cfg,
            fill_level=fill_cfg,
            label=label_cfg,
            label_print=print_cfg,
            label_straight=straight_cfg,
            deformed=def_cfg,
            raw_dict=data,
        )
