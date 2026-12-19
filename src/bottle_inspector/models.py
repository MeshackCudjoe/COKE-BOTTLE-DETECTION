"""
Data models and typed result containers for bottle defect detection.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional, Tuple, List, Dict, Any


class FaultStatus(str, Enum):
    """Enumeration of individual inspection checkpoint outcome states."""
    PASS = "PASS"
    FAIL = "FAIL"
    SKIPPED = "SKIPPED"
    UNCERTAIN = "UNCERTAIN"


class BottleDetectionStatus(str, Enum):
    """Outcome state for the preliminary Coca-Cola bottle validation stage."""
    PRESENT = "PRESENT"
    NO_BOTTLE = "NO_BOTTLE"
    UNCERTAIN = "UNCERTAIN"
    INVALID_IMAGE = "INVALID_IMAGE"


class InspectionVerdict(str, Enum):
    """Overall inspection verdict computed from bottle validation and all fault checks."""
    PASS = "PASS"
    FAIL = "FAIL"
    UNCERTAIN = "UNCERTAIN"
    NO_BOTTLE_DETECTED = "NO COCA-COLA BOTTLE DETECTED"
    INVALID_IMAGE = "INVALID IMAGE"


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
class BottleDetectionResult:
    """Structured result from the preliminary bottle-validation and localization stage."""
    status: BottleDetectionStatus
    is_present: bool
    confidence: float
    reason: str
    bottle_bbox: Optional[BoundingBox] = None
    center_x: int = 176
    label_top_y: int = 170
    label_bottom_y: int = 288
    is_full_height: bool = False
    bg_luminance: float = 225.0
    sharpness_lap_var: float = 0.0
    diagnostics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "status": self.status.value,
            "is_present": self.is_present,
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
            "bottle_bbox": self.bottle_bbox.as_tuple() if self.bottle_bbox is not None else None,
            "center_x": self.center_x,
            "label_top_y": self.label_top_y,
            "bg_luminance": round(self.bg_luminance, 2),
            "sharpness_lap_var": round(self.sharpness_lap_var, 2),
            "diagnostics": {k: round(float(v), 4) for k, v in self.diagnostics.items()},
        }
        return d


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
class SingleBottleResult:
    """Individual inspection outcome for a single detected Coca-Cola bottle in a frame."""
    bottle_index: int
    bbox: Tuple[int, int, int, int]
    bottle_detection: BottleDetectionResult
    overall_verdict: InspectionVerdict
    is_conforming: bool
    cap: SingleFaultResult
    fill_level: SingleFaultResult
    label_present: SingleFaultResult
    label_print: SingleFaultResult
    label_straight: SingleFaultResult
    deformed: SingleFaultResult
    faults_detected: List[str] = field(default_factory=list)
    verdict_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bottle_index": self.bottle_index,
            "bbox": self.bbox,
            "overall_verdict": self.overall_verdict.value,
            "is_conforming": self.is_conforming,
            "faults_detected": self.faults_detected,
            "verdict_reason": self.verdict_reason,
            "bottle_detection": self.bottle_detection.to_dict(),
            "checks": {
                "cap": self.cap.to_dict(),
                "fill_level": self.fill_level.to_dict(),
                "label_present": self.label_present.to_dict(),
                "label_print": self.label_print.to_dict(),
                "label_straight": self.label_straight.to_dict(),
                "deformed": self.deformed.to_dict(),
            },
        }


@dataclass
class InspectionResult:
    """Comprehensive structured inspection result for single- or multi-bottle inspection."""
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
    overall_verdict: InspectionVerdict = InspectionVerdict.FAIL
    bottle_detection: Optional[BottleDetectionResult] = None
    verdict_reason: str = ""
    canonical_shape: Tuple[int, int] = (288, 352)
    bottles: List[SingleBottleResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to a structured nested dictionary."""
        return {
            "image_path": self.image_path,
            "overall_verdict": self.overall_verdict.value,
            "is_conforming": self.is_conforming,
            "verdict_reason": self.verdict_reason,
            "faults_detected": self.faults_detected,
            "execution_time_ms": round(self.execution_time_ms, 3),
            "bottle_count": len(self.bottles),
            "bottle_detection": (
                self.bottle_detection.to_dict()
                if self.bottle_detection is not None
                else None
            ),
            "checks": {
                "cap": self.cap.to_dict(),
                "fill_level": self.fill_level.to_dict(),
                "label_present": self.label_present.to_dict(),
                "label_print": self.label_print.to_dict(),
                "label_straight": self.label_straight.to_dict(),
                "deformed": self.deformed.to_dict(),
            },
            "bottles": [b.to_dict() for b in self.bottles],
        }
