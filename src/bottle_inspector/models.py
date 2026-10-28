"""
Data models and typed result containers for bottle defect detection.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional, Tuple, List, Dict, Any


class FaultStatus(str, Enum):
    """Enumeration of inspection outcome states."""
    PASS = "PASS"
    FAIL = "FAIL"
    SKIPPED = "SKIPPED"
    UNCERTAIN = "UNCERTAIN"


@dataclass
class BoundingBox:
    """Region of interest bounding box (x, y, width, height) in 0-indexed pixel coordinates."""
    x: int
    y: int
    width: int
    height: int

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)


@dataclass
class SingleFaultResult:
    """Individual fault detection result for a single inspection checkpoint."""
    fault_name: str
    is_fault: bool
    status: FaultStatus
    metric_name: str
    metric_value: float
    threshold: Any
    message: str
    roi: Optional[BoundingBox] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        if self.roi is not None:
            d["roi"] = self.roi.as_tuple()
        return d


@dataclass
class InspectionResult:
    """Comprehensive structured inspection result for a single bottle image."""
    image_path: str
    is_conforming: bool
    cap: SingleFaultResult
    fill_level: SingleFaultResult
    label_present: SingleFaultResult
    label_print: SingleFaultResult
    label_straight: SingleFaultResult
    deformed: SingleFaultResult
    faults_detected: List[str] = field(default_factory=list)
    execution_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to a structured nested dictionary."""
        return {
            "image_path": self.image_path,
            "is_conforming": self.is_conforming,
            "faults_detected": self.faults_detected,
            "execution_time_ms": round(self.execution_time_ms, 3),
            "checks": {
                "cap": self.cap.to_dict(),
                "fill_level": self.fill_level.to_dict(),
                "label_present": self.label_present.to_dict(),
                "label_print": self.label_print.to_dict(),
                "label_straight": self.label_straight.to_dict(),
                "deformed": self.deformed.to_dict(),
            }
        }
