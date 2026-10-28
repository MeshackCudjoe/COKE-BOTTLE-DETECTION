"""
Bottle Inspector Package
Automated computer vision quality control system for soft drink bottles.
"""

from .config import InspectorConfig
from .models import (
    InspectionResult,
    SingleFaultResult,
    FaultStatus,
    BoundingBox
)
from .inspector import BottleInspector
from .cap import inspect_cap
from .fill_level import inspect_fill_level
from .label import inspect_label_presence
from .label_print import inspect_label_print
from .label_straight import inspect_label_straight
from .deformed import inspect_deformed

__version__ = "2.0.0"
__all__ = [
    "BottleInspector",
    "InspectorConfig",
    "InspectionResult",
    "SingleFaultResult",
    "FaultStatus",
    "BoundingBox",
    "inspect_cap",
    "inspect_fill_level",
    "inspect_label_presence",
    "inspect_label_print",
    "inspect_label_straight",
    "inspect_deformed",
]
