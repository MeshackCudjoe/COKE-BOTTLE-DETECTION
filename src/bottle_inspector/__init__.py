"""
Bottle Inspector Package
Automated computer vision quality control system for soft drink bottles.
"""

from .config import InspectorConfig, BottleDetectionConfig
from .models import (
    InspectionResult,
    SingleBottleResult,
    SingleFaultResult,
    FaultStatus,
    BoundingBox,
    BottleDetectionResult,
    BottleDetectionStatus,
    InspectionVerdict,
)
from .bottle_detector import (
    BottlePresenceDetector,
    prepare_canonical_image,
    localize_center_bottle,
)
from .inspector import BottleInspector
from .cap import inspect_cap
from .fill_level import inspect_fill_level
from .label import inspect_label_presence
from .label_print import inspect_label_print
from .label_straight import inspect_label_straight
from .deformed import inspect_deformed

__version__ = "3.0.0"
__all__ = [
    "BottleInspector",
    "InspectorConfig",
    "BottleDetectionConfig",
    "BottlePresenceDetector",
    "BottleDetectionResult",
    "BottleDetectionStatus",
    "InspectionVerdict",
    "InspectionResult",
    "SingleBottleResult",
    "SingleFaultResult",
    "FaultStatus",
    "BoundingBox",
    "prepare_canonical_image",
    "localize_center_bottle",
    "inspect_cap",
    "inspect_fill_level",
    "inspect_label_presence",
    "inspect_label_print",
    "inspect_label_straight",
    "inspect_deformed",
]
