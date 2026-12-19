"""
Unified BottleInspector engine orchestrating:
  Stage 1: Input Image Validation (dimensions, format, readability)
  Stage 2: Coca-Cola Bottle Presence Validation & Center Localization
  Stage 3: Sequential 7-Fault Quality Inspection & Verdict Aggregation
"""

from __future__ import annotations
import os
import time
from typing import Union, Optional, List, Tuple
import cv2
import numpy as np

from .config import InspectorConfig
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
from .bottle_detector import BottlePresenceDetector, prepare_canonical_image
from .cap import inspect_cap
from .fill_level import inspect_fill_level
from .label import inspect_label_presence
from .label_print import inspect_label_print
from .label_straight import inspect_label_straight
from .deformed import inspect_deformed

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class BottleInspector:
    """
    Industrial automated inspection engine for Coca-Cola soft drink bottles.

    Executes preliminary bottle validation followed by 7-fault inspection:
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
        self.bottle_detector = BottlePresenceDetector()

    @classmethod
    def from_config(cls, config_path: str) -> "BottleInspector":
        """Instantiate BottleInspector from a YAML configuration path."""
        config = InspectorConfig.from_yaml(config_path)
        return cls(config)

    def validate_and_load_image(
        self, image_input: Union[str, bytes, bytearray, np.ndarray, None]
    ) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """
        Validate an image input (path, raw bytes, or NumPy array) and decode to RGB uint8.

        Returns:
            (rgb_array, None) if valid, or (None, error_message) if invalid/corrupted.
        """
        if image_input is None:
            return None, "No image was provided."

        min_dim = self.config.bottle_detection.min_image_dim

        if isinstance(image_input, str):
            if not image_input.strip():
                return None, "Empty image path provided."
            if not os.path.exists(image_input):
                return None, f"Image file not found: {image_input}"
            if os.path.getsize(image_input) == 0:
                return None, f"Image file is empty (0 bytes): {image_input}"
            ext = os.path.splitext(image_input)[1].lower()
            if ext and ext not in SUPPORTED_EXTENSIONS:
                return None, f"Unsupported image format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            bgr = cv2.imread(image_input, cv2.IMREAD_UNCHANGED)
            if bgr is None:
                return None, f"Corrupted or unreadable image file: {image_input}"
            rgb = self._normalize_channels(bgr)
        elif isinstance(image_input, (bytes, bytearray)):
            if len(image_input) == 0:
                return None, "Uploaded image buffer is empty (0 bytes)."
            nparr = np.frombuffer(image_input, np.uint8)
            bgr = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
            if bgr is None:
                return None, "Corrupted or unsupported image bytes; failed to decode."
            rgb = self._normalize_channels(bgr)
        elif isinstance(image_input, np.ndarray):
            if image_input.size == 0 or image_input.ndim not in (2, 3):
                return None, f"Invalid image array shape: {getattr(image_input, 'shape', None)}"
            rgb = self._normalize_channels(image_input.copy(), is_bgr=False)
        else:
            return None, f"Unsupported image input type: {type(image_input).__name__}"

        if rgb is None:
            return None, "Unsupported image channel layout."

        h, w = rgb.shape[:2]
        if h < min_dim or w < min_dim:
            return None, f"Image dimensions ({w}x{h}) are below minimum required ({min_dim}x{min_dim})."
        aspect = max(w / float(h), h / float(w))
        if aspect > 5.0:
            return None, f"Extreme image aspect ratio ({aspect:.1f}:1) cannot contain a valid bottle view."

        return rgb, None

    @staticmethod
    def _normalize_channels(arr: np.ndarray, is_bgr: bool = True) -> Optional[np.ndarray]:
        """Convert valid 2D/3D/4D image arrays to uint8 RGB."""
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        if arr.ndim != 3:
            return None
        ch = arr.shape[2]
        if ch == 1:
            return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
        if ch == 3:
            return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB) if is_bgr else arr
        if ch == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB) if is_bgr else cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        return None

    def load_image(self, image_input: Union[str, np.ndarray]) -> np.ndarray:
        """
        Load an image and guarantee an RGB uint8 format (raises on invalid input).
        """
        rgb, err = self.validate_and_load_image(image_input)
        if rgb is None:
            if isinstance(image_input, str) and not os.path.exists(image_input):
                raise FileNotFoundError(err or "Image file not found")
            raise ValueError(err or "Invalid image input")
        return rgb

    def _skipped_checks(self, status: FaultStatus, reason_msg: str) -> Tuple[SingleFaultResult, ...]:
        """Construct non-misleading SKIPPED or UNCERTAIN placeholder checks when inspection halts early."""
        return (
            SingleFaultResult("Cap Missing", False, status, "normalized_intensity_sum", 0.0, self.config.cap.threshold_intensity_sum, reason_msg, None),
            SingleFaultResult("Fill Level", False, status, "dark_pixel_count_le150", 0.0, (self.config.fill_level.underfilled_threshold, self.config.fill_level.overfilled_threshold), reason_msg, None),
            SingleFaultResult("Missing Label", False, status, "dark_pixel_ratio", 0.0, 0.5, reason_msg, None),
            SingleFaultResult("No Label Print", False, status, "print_ratio", 0.0, self.config.label_print.min_print_ratio, reason_msg, None),
            SingleFaultResult("Label Straight", False, status, "peak_row_white_pct", 0.0, self.config.label_straight.min_white_percentage, reason_msg, None),
            SingleFaultResult("Deformed Bottle", False, status, "aspect_ratio", 0.0, (self.config.deformed.normal_ratio_min, self.config.deformed.normal_ratio_max), reason_msg, None),
        )

    def inspect(self, image_input: Union[str, bytes, bytearray, np.ndarray, None]) -> InspectionResult:
        """Execute Stage 1 (validation), Stage 2 (bottle presence), and Stage 3 (fault inspection)."""
        return self.find_faults(image_input)

    def _inspect_canonical_bottle(
        self, canonical_rgb: np.ndarray, bd_res: BottleDetectionResult
    ) -> Tuple[
        SingleFaultResult,
        SingleFaultResult,
        SingleFaultResult,
        SingleFaultResult,
        SingleFaultResult,
        SingleFaultResult,
        List[str],
        InspectionVerdict,
        bool,
        str,
    ]:
        """Run all 7 quality checks on one localized canonical bottle view."""
        if bd_res.status == BottleDetectionStatus.UNCERTAIN:
            msg = "Uncertain — bottle inspection conditions unreliable"
            checks = self._skipped_checks(FaultStatus.UNCERTAIN, msg)
            return (
                checks[0],
                checks[1],
                checks[2],
                checks[3],
                checks[4],
                checks[5],
                [],
                InspectionVerdict.UNCERTAIN,
                False,
                bd_res.reason,
            )

        cx = bd_res.center_x
        lbl_y = bd_res.label_top_y
        lbl_bot_y = bd_res.label_bottom_y
        full_h = bd_res.is_full_height
        bg_lum = bd_res.bg_luminance

        cap_result = inspect_cap(
            canonical_rgb,
            self.config.cap,
            center_x=cx,
            bg_luminance=bg_lum,
            full_height=full_h,
        )
        fill_result = inspect_fill_level(
            canonical_rgb,
            self.config.fill_level,
            center_x=cx,
            bg_luminance=bg_lum,
            label_top_y=lbl_y,
            full_height=full_h,
        )
        is_underfilled = (fill_result.message == "Under-filled")

        label_result = inspect_label_presence(
            canonical_rgb,
            self.config.label,
            center_x=cx,
            label_top_y=lbl_y,
            bg_luminance=bg_lum,
            label_bottom_y=lbl_bot_y,
            full_height=full_h,
        )
        label_is_missing = label_result.is_fault

        print_result = inspect_label_print(
            canonical_rgb,
            self.config.label_print,
            label_is_missing=label_is_missing,
            center_x=cx,
            label_top_y=lbl_y,
            bg_luminance=bg_lum,
            label_bottom_y=lbl_bot_y,
            full_height=full_h,
        )
        straight_result = inspect_label_straight(
            canonical_rgb,
            self.config.label_straight,
            label_is_missing=label_is_missing,
            center_x=cx,
            label_top_y=lbl_y,
            bg_luminance=bg_lum,
            full_height=full_h,
        )
        deformed_result = inspect_deformed(
            canonical_rgb,
            self.config.deformed,
            is_underfilled=is_underfilled,
            center_x=cx,
            bg_luminance=bg_lum,
            label_top_y=lbl_y,
            is_full_height=full_h,
        )

        all_checks = [
            cap_result,
            fill_result,
            label_result,
            print_result,
            straight_result,
            deformed_result,
        ]
        faults_detected: List[str] = [c.fault_name for c in all_checks if c.is_fault]
        has_uncertain = any(c.status == FaultStatus.UNCERTAIN for c in all_checks)

        if faults_detected:
            overall_verdict = InspectionVerdict.FAIL
            is_conforming = False
            verdict_reason = f"Defects detected: {', '.join(faults_detected)}."
        elif has_uncertain:
            overall_verdict = InspectionVerdict.UNCERTAIN
            is_conforming = False
            verdict_reason = "One or more quality checks returned UNCERTAIN."
        else:
            overall_verdict = InspectionVerdict.PASS
            is_conforming = True
            verdict_reason = "Valid Coca-Cola bottle passed all applicable quality checks."

        return (
            cap_result,
            fill_result,
            label_result,
            print_result,
            straight_result,
            deformed_result,
            faults_detected,
            overall_verdict,
            is_conforming,
            verdict_reason,
        )

    def find_faults(self, image_input: Union[str, bytes, bytearray, np.ndarray, None]) -> InspectionResult:
        """
        Inspect an image input (single or multi-bottle) and return a structured InspectionResult.
        """
        start_time = time.perf_counter()
        image_path = image_input if isinstance(image_input, str) else "in_memory_image"

        # Stage 1: Image Validation
        img_rgb, val_err = self.validate_and_load_image(image_input)
        if img_rgb is None:
            dt_ms = (time.perf_counter() - start_time) * 1000.0
            msg = f"Skipped — invalid image ({val_err})"
            checks = self._skipped_checks(FaultStatus.SKIPPED, msg)
            bd_res = BottleDetectionResult(
                status=BottleDetectionStatus.INVALID_IMAGE,
                is_present=False,
                confidence=0.0,
                reason=val_err or "Invalid image.",
            )
            return InspectionResult(
                image_path=image_path,
                is_conforming=False,
                cap=checks[0],
                fill_level=checks[1],
                label_present=checks[2],
                label_print=checks[3],
                label_straight=checks[4],
                deformed=checks[5],
                faults_detected=[],
                execution_time_ms=dt_ms,
                overall_verdict=InspectionVerdict.INVALID_IMAGE,
                bottle_detection=bd_res,
                verdict_reason=val_err or "Invalid or unreadable image.",
            )

        orig_h, orig_w = img_rgb.shape[:2]
        scaled_w = int(round(orig_w * (288.0 / float(orig_h)))) if orig_w >= orig_h else 352

        # Stage 2A: Wide multi-bottle scene inspection (when multiple bottles or wide aspect ratio)
        if self.config.bottle_detection.enabled and scaled_w > 400:
            multi_hits = self.bottle_detector.detect_multi(img_rgb)
            if len(multi_hits) >= 1:
                bottle_results: List[SingleBottleResult] = []
                for idx, (bd_b, crop_canon, orig_bbox) in enumerate(multi_hits, start=1):
                    c_res, f_res, l_res, p_res, s_res, d_res, b_faults, b_verdict, b_conf, b_reason = (
                        self._inspect_canonical_bottle(crop_canon, bd_b)
                    )
                    bottle_results.append(
                        SingleBottleResult(
                            bottle_index=idx,
                            bbox=orig_bbox,
                            bottle_detection=bd_b,
                            overall_verdict=b_verdict,
                            is_conforming=b_conf,
                            cap=c_res,
                            fill_level=f_res,
                            label_present=l_res,
                            label_print=p_res,
                            label_straight=s_res,
                            deformed=d_res,
                            faults_detected=b_faults,
                            verdict_reason=b_reason,
                        )
                    )

                if len(bottle_results) == 1:
                    b0 = bottle_results[0]
                    dt_ms = (time.perf_counter() - start_time) * 1000.0
                    return InspectionResult(
                        image_path=image_path,
                        is_conforming=b0.is_conforming,
                        cap=b0.cap,
                        fill_level=b0.fill_level,
                        label_present=b0.label_present,
                        label_print=b0.label_print,
                        label_straight=b0.label_straight,
                        deformed=b0.deformed,
                        faults_detected=b0.faults_detected,
                        execution_time_ms=dt_ms,
                        overall_verdict=b0.overall_verdict,
                        bottle_detection=b0.bottle_detection,
                        verdict_reason=b0.verdict_reason,
                        canonical_shape=(288, scaled_w),
                        bottles=bottle_results,
                    )

                # Aggregate multiple bottles strictly: any FAIL -> FAIL; any UNCERTAIN -> UNCERTAIN; all PASS -> PASS
                any_fail = any(b.overall_verdict == InspectionVerdict.FAIL for b in bottle_results)
                any_unc = any(b.overall_verdict == InspectionVerdict.UNCERTAIN for b in bottle_results)
                if any_fail:
                    agg_verdict = InspectionVerdict.FAIL
                    agg_conf = False
                    rep = next(b for b in bottle_results if b.overall_verdict == InspectionVerdict.FAIL)
                elif any_unc:
                    agg_verdict = InspectionVerdict.UNCERTAIN
                    agg_conf = False
                    rep = next(b for b in bottle_results if b.overall_verdict == InspectionVerdict.UNCERTAIN)
                else:
                    agg_verdict = InspectionVerdict.PASS
                    agg_conf = True
                    rep = bottle_results[0]

                agg_faults = list(dict.fromkeys([f for b in bottle_results for f in b.faults_detected]))
                per_bottle_notes = "; ".join(
                    f"Bottle {b.bottle_index}: {b.overall_verdict.value}"
                    + (f" ({', '.join(b.faults_detected)})" if b.faults_detected else "")
                    for b in bottle_results
                )
                dt_ms = (time.perf_counter() - start_time) * 1000.0
                return InspectionResult(
                    image_path=image_path,
                    is_conforming=agg_conf,
                    cap=rep.cap,
                    fill_level=rep.fill_level,
                    label_present=rep.label_present,
                    label_print=rep.label_print,
                    label_straight=rep.label_straight,
                    deformed=rep.deformed,
                    faults_detected=agg_faults,
                    execution_time_ms=dt_ms,
                    overall_verdict=agg_verdict,
                    bottle_detection=rep.bottle_detection,
                    verdict_reason=f"{len(bottle_results)} bottles inspected — {per_bottle_notes}.",
                    canonical_shape=(288, scaled_w),
                    bottles=bottle_results,
                )

        # Stage 2B: Canonical single-bottle / conveyor inspection
        canonical_rgb = prepare_canonical_image(img_rgb)

        if self.config.bottle_detection.enabled:
            bd_res = self.bottle_detector.detect(canonical_rgb)
        else:
            bd_res = BottleDetectionResult(
                status=BottleDetectionStatus.PRESENT,
                is_present=True,
                confidence=1.0,
                reason="Bottle validation bypassed by configuration.",
                bottle_bbox=BoundingBox(112, 4, 128, 280),
                center_x=176,
                label_top_y=170,
                bg_luminance=225.0,
            )

        if bd_res.status == BottleDetectionStatus.NO_BOTTLE:
            dt_ms = (time.perf_counter() - start_time) * 1000.0
            msg = "Skipped — no valid Coca-Cola bottle detected"
            checks = self._skipped_checks(FaultStatus.SKIPPED, msg)
            return InspectionResult(
                image_path=image_path,
                is_conforming=False,
                cap=checks[0],
                fill_level=checks[1],
                label_present=checks[2],
                label_print=checks[3],
                label_straight=checks[4],
                deformed=checks[5],
                faults_detected=[],
                execution_time_ms=dt_ms,
                overall_verdict=InspectionVerdict.NO_BOTTLE_DETECTED,
                bottle_detection=bd_res,
                verdict_reason=bd_res.reason,
                canonical_shape=canonical_rgb.shape[:2],
            )

        if bd_res.status == BottleDetectionStatus.UNCERTAIN:
            dt_ms = (time.perf_counter() - start_time) * 1000.0
            msg = "Uncertain — bottle inspection conditions unreliable"
            checks = self._skipped_checks(FaultStatus.UNCERTAIN, msg)
            return InspectionResult(
                image_path=image_path,
                is_conforming=False,
                cap=checks[0],
                fill_level=checks[1],
                label_present=checks[2],
                label_print=checks[3],
                label_straight=checks[4],
                deformed=checks[5],
                faults_detected=[],
                execution_time_ms=dt_ms,
                overall_verdict=InspectionVerdict.UNCERTAIN,
                bottle_detection=bd_res,
                verdict_reason=bd_res.reason,
                canonical_shape=canonical_rgb.shape[:2],
            )

        # Stage 3: Execute all 7 quality checks aligned to localized bottle coordinates
        c_res, f_res, l_res, p_res, s_res, d_res, faults_detected, overall_verdict, is_conforming, verdict_reason = (
            self._inspect_canonical_bottle(canonical_rgb, bd_res)
        )
        sb = SingleBottleResult(
            bottle_index=1,
            bbox=bd_res.bottle_bbox.as_tuple() if bd_res.bottle_bbox else (112, 4, 128, 280),
            bottle_detection=bd_res,
            overall_verdict=overall_verdict,
            is_conforming=is_conforming,
            cap=c_res,
            fill_level=f_res,
            label_present=l_res,
            label_print=p_res,
            label_straight=s_res,
            deformed=d_res,
            faults_detected=faults_detected,
            verdict_reason=verdict_reason,
        )
        execution_time_ms = (time.perf_counter() - start_time) * 1000.0

        return InspectionResult(
            image_path=image_path,
            is_conforming=is_conforming,
            cap=c_res,
            fill_level=f_res,
            label_present=l_res,
            label_print=p_res,
            label_straight=s_res,
            deformed=d_res,
            faults_detected=faults_detected,
            execution_time_ms=execution_time_ms,
            overall_verdict=overall_verdict,
            bottle_detection=bd_res,
            verdict_reason=verdict_reason,
            canonical_shape=canonical_rgb.shape[:2],
            bottles=[sb],
        )

    def draw_annotated_overlay(
        self,
        image_input: Union[str, np.ndarray],
        result: Optional[InspectionResult] = None,
    ) -> np.ndarray:
        """
        Draw visual bounding boxes and status labels over the canonicalized image.
        - Green: PASS
        - Red: FAIL
        - Amber: UNCERTAIN
        - Grey: SKIPPED
        Never draws misleading defect boxes on empty backgrounds when NO_BOTTLE_DETECTED.
        """
        img_rgb = self.load_image(image_input)
        canonical_rgb = prepare_canonical_image(img_rgb)
        if result is None:
            result = self.find_faults(canonical_rgb)

        annotated = canonical_rgb.copy()

        # Colors in RGB matching UI semantic palette
        green = (22, 163, 74)
        red = (220, 38, 38)
        amber = (217, 119, 6)
        grey = (107, 114, 128)

        # If no bottle or invalid image, do NOT draw fake inspection boxes
        if result.overall_verdict in (InspectionVerdict.NO_BOTTLE_DETECTED, InspectionVerdict.INVALID_IMAGE):
            banner_txt = result.overall_verdict.value
            (tw, th), _ = cv2.getTextSize(banner_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
            cv2.rectangle(annotated, (6, 6), (min(annotated.shape[1] - 6, 18 + tw), 30), red, -1)
            cv2.putText(
                annotated,
                banner_txt,
                (12, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            return annotated

        # Multi-bottle wide view rendering (draw each inspected bottle box independently)
        if len(result.bottles) >= 2:
            out_h, out_w = result.canonical_shape
            multi_canvas = cv2.resize(img_rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
            for b in result.bottles:
                bx, by, bw, bh = b.bbox
                b_col = (
                    green
                    if b.overall_verdict == InspectionVerdict.PASS
                    else (amber if b.overall_verdict == InspectionVerdict.UNCERTAIN else red)
                )
                cv2.rectangle(multi_canvas, (bx, by), (bx + bw, by + bh), b_col, 2)
                tag = f"B{b.bottle_index}: {b.overall_verdict.value}"
                if b.faults_detected:
                    tag += f" ({b.faults_detected[0]})"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
                cv2.rectangle(multi_canvas, (bx, max(0, by)), (min(out_w - 1, bx + tw + 8), by + th + 8), b_col, -1)
                cv2.putText(
                    multi_canvas,
                    tag,
                    (bx + 4, by + th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            return multi_canvas

        # Wide single-bottle view (draw localized outer box cleanly without shifted canonical ROIs)
        if result.canonical_shape[1] > 400 and len(result.bottles) == 1:
            out_h, out_w = result.canonical_shape
            wide_canvas = cv2.resize(img_rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
            b0 = result.bottles[0]
            bx, by, bw, bh = b0.bbox
            b_col = (
                green
                if b0.overall_verdict == InspectionVerdict.PASS
                else (amber if b0.overall_verdict == InspectionVerdict.UNCERTAIN else red)
            )
            cv2.rectangle(wide_canvas, (bx, by), (bx + bw, by + bh), b_col, 2)
            tag = f"Bottle {b0.bottle_detection.confidence:.0%}: {b0.overall_verdict.value}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(wide_canvas, (bx, max(0, by)), (min(out_w - 1, bx + tw + 8), by + th + 8), b_col, -1)
            cv2.putText(wide_canvas, tag, (bx + 4, by + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            return wide_canvas

        # Draw localized bottle bounding region
        if result.bottle_detection is not None and result.bottle_detection.bottle_bbox is not None:
            bx, by, bw, bh = result.bottle_detection.bottle_bbox.as_tuple()
            b_color = amber if result.overall_verdict == InspectionVerdict.UNCERTAIN else (37, 99, 235)
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), b_color, 1)
            cv2.putText(
                annotated,
                f"Bottle {result.bottle_detection.confidence:.0%}",
                (bx + 2, min(annotated.shape[0] - 5, by + bh - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                b_color,
                1,
                cv2.LINE_AA,
            )

        checks = [
            ("Cap", result.cap, "top"),
            ("Fill", result.fill_level, "inside_top"),
            ("Deform", result.deformed, "top"),
            ("Label", result.label_present, "inside_top"),
            ("Print", result.label_print, "inside_mid"),
            ("Straight", result.label_straight, "top"),
        ]

        for name, check, pos_mode in checks:
            if check.roi is None:
                continue

            x, y, w, h = check.roi.as_tuple()
            if check.status == FaultStatus.PASS:
                color = green
            elif check.status == FaultStatus.FAIL:
                color = red
            elif check.status == FaultStatus.UNCERTAIN:
                color = amber
            else:
                color = grey

            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)

            label_txt = f"{name}: {check.status.value}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.35
            thickness = 1
            (tw, th), _ = cv2.getTextSize(label_txt, font, font_scale, thickness)

            if pos_mode == "inside_top":
                badge_y = min(annotated.shape[0] - 4, y + th + 4)
            elif pos_mode == "inside_mid":
                badge_y = min(annotated.shape[0] - 4, y + th + 18)
            else:
                badge_y = max(th + 4, y - 3)

            cv2.rectangle(
                annotated,
                (x, badge_y - th - 3),
                (x + tw + 4, badge_y + 2),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label_txt,
                (x + 2, badge_y - 1),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

        return annotated
