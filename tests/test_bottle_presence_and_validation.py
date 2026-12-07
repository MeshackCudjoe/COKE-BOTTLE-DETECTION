"""
Comprehensive pytest suite covering:
- Stage 1: Input image validation (none, empty, corrupted, tiny, unsupported)
- Stage 2: Bottle presence detection (MissingBottle, empty walls, unrelated objects,
  non-Coca-Cola bottles, blurry/obstructed frames, missing-label bottles, SideBottles)
- Stage 3: Multiple simultaneous defects, dependency rules (SKIPPED / UNCERTAIN),
  strict overall verdict calculation, and visual annotation behavior.
"""

import os
import glob
import cv2
import numpy as np
import pytest

from src.bottle_inspector import (
    BottleInspector,
    FaultStatus,
    BottleDetectionStatus,
    InspectionVerdict,
    prepare_canonical_image,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


@pytest.fixture(scope="module")
def inspector() -> BottleInspector:
    return BottleInspector()


def _make_blank_image(color_rgb: tuple[int, int, int]) -> np.ndarray:
    img = np.zeros((288, 352, 3), dtype=np.uint8)
    img[:, :] = color_rgb
    return img


def _make_unrelated_red_object() -> np.ndarray:
    img = np.ones((288, 352, 3), dtype=np.uint8) * 230
    cv2.rectangle(img, (80, 70), (240, 210), (210, 30, 30), -1)
    cv2.circle(img, (176, 144), 35, (245, 245, 245), 3)
    return img


def _make_unrelated_document() -> np.ndarray:
    img = np.ones((288, 352, 3), dtype=np.uint8) * 245
    for y in range(24, 265, 18):
        cv2.line(img, (24, y), (310, y), (35, 35, 40), 3)
    return img


def _make_non_coke_bottle(mode: str = "blue") -> np.ndarray:
    img = np.ones((288, 352, 3), dtype=np.uint8) * 228
    cx = 176
    if mode == "blue":
        cap_c, body_c, lbl_c = (20, 90, 215), (180, 220, 248), (15, 110, 225)
    else:
        cap_c, body_c, lbl_c = (25, 145, 55), (45, 125, 65), (30, 165, 70)

    cv2.rectangle(img, (cx - 24, 6), (cx + 24, 48), cap_c, -1)
    cv2.rectangle(img, (cx - 20, 48), (cx + 20, 82), body_c, -1)
    pts = np.array(
        [[cx - 20, 82], [cx + 20, 82], [cx + 56, 150], [cx + 56, 282], [cx - 56, 282], [cx - 56, 150]],
        np.int32,
    )
    cv2.fillPoly(img, [pts], body_c)
    cv2.rectangle(img, (cx - 56, 172), (cx + 56, 265), lbl_c, -1)
    return img


class TestImageValidationStage1:
    """Stage 1: Invalid, empty, and corrupted inputs must be blocked gracefully."""

    def test_no_image_uploaded(self, inspector):
        res = inspector.inspect(None)
        assert res.overall_verdict == InspectionVerdict.INVALID_IMAGE
        assert res.is_conforming is False
        assert res.cap.status == FaultStatus.SKIPPED

    def test_empty_bytes_and_empty_path(self, inspector):
        for bad in (b"", "", "   "):
            res = inspector.inspect(bad)
            assert res.overall_verdict == InspectionVerdict.INVALID_IMAGE
            assert res.is_conforming is False

    def test_corrupted_image_bytes(self, inspector):
        res = inspector.inspect(b"not-a-valid-jpeg-stream-12345")
        assert res.overall_verdict == InspectionVerdict.INVALID_IMAGE
        assert res.is_conforming is False
        assert res.bottle_detection.status == BottleDetectionStatus.INVALID_IMAGE

    def test_missing_file_and_tiny_image(self, inspector):
        res_missing = inspector.inspect(os.path.join(DATA_DIR, "does_not_exist.jpg"))
        assert res_missing.overall_verdict == InspectionVerdict.INVALID_IMAGE

        tiny = np.zeros((24, 24, 3), dtype=np.uint8)
        res_tiny = inspector.inspect(tiny)
        assert res_tiny.overall_verdict == InspectionVerdict.INVALID_IMAGE
        assert res_tiny.is_conforming is False


class TestBottlePresenceStage2:
    """Stage 2: Bottle gate rejects empty backgrounds, unrelated objects, and non-Coke bottles."""

    def test_missing_bottle_dataset_rejected(self, inspector):
        paths = sorted(glob.glob(os.path.join(DATA_DIR, "MissingBottle", "*.jpg")))
        assert len(paths) > 0
        for p in paths:
            res = inspector.inspect(p)
            assert res.overall_verdict == InspectionVerdict.NO_BOTTLE_DETECTED, f"False acceptance on {p}"
            assert res.is_conforming is False
            assert res.bottle_detection.is_present is False
            # No check may be marked PASS or carry misleading measurements
            for chk in (
                res.cap,
                res.fill_level,
                res.label_present,
                res.label_print,
                res.label_straight,
                res.deformed,
            ):
                assert chk.status == FaultStatus.SKIPPED
                assert chk.metric_value == 0.0
                assert chk.roi is None

    @pytest.mark.parametrize("color", [(245, 245, 245), (20, 20, 20), (220, 205, 190)])
    def test_empty_backgrounds_never_pass(self, inspector, color):
        bg = _make_blank_image(color)
        res = inspector.inspect(bg)
        assert res.overall_verdict != InspectionVerdict.PASS
        assert res.overall_verdict in (InspectionVerdict.NO_BOTTLE_DETECTED, InspectionVerdict.UNCERTAIN)
        assert res.is_conforming is False

    def test_unrelated_objects_rejected(self, inspector):
        for img in (_make_unrelated_red_object(), _make_unrelated_document()):
            res = inspector.inspect(img)
            assert res.overall_verdict == InspectionVerdict.NO_BOTTLE_DETECTED
            assert res.is_conforming is False

    @pytest.mark.parametrize("bottle_mode", ["blue", "green"])
    def test_non_coca_cola_bottle_rejected(self, inspector, bottle_mode):
        other = _make_non_coke_bottle(bottle_mode)
        res = inspector.inspect(other)
        assert res.overall_verdict == InspectionVerdict.NO_BOTTLE_DETECTED
        assert res.is_conforming is False

    def test_missing_label_bottle_still_identified(self, inspector):
        """Bottles without labels (3-NoLabel) must pass bottle presence and report Missing Label + SKIPPED dependents."""
        paths = sorted(glob.glob(os.path.join(DATA_DIR, "3-NoLabel", "*.jpg")))
        for p in paths:
            res = inspector.inspect(p)
            assert res.bottle_detection.is_present is True
            assert res.overall_verdict == InspectionVerdict.FAIL
            assert res.label_present.status == FaultStatus.FAIL
            assert res.label_print.status == FaultStatus.SKIPPED
            assert res.label_straight.status == FaultStatus.SKIPPED

    def test_side_angle_bottles_handled_correctly(self, inspector):
        """SideBottles center bottle must be localized and pass without false Cap Missing alarms."""
        paths = sorted(glob.glob(os.path.join(DATA_DIR, "SideBottles", "*.jpg")))
        assert len(paths) > 0
        for p in paths:
            res = inspector.inspect(p)
            assert res.bottle_detection.is_present is True
            assert res.overall_verdict == InspectionVerdict.PASS, f"Unexpected failure on {p}: {res.faults_detected}"
            assert res.is_conforming is True

    def test_blurry_and_overexposed_images_return_uncertain_or_rejected(self, inspector):
        normal = inspector.load_image(os.path.join(DATA_DIR, "Normal", "normal-image1.jpg"))
        blurry = cv2.GaussianBlur(normal, (19, 19), 0)
        res_blur = inspector.inspect(blurry)
        assert res_blur.overall_verdict == InspectionVerdict.UNCERTAIN
        assert res_blur.is_conforming is False

        dark = np.clip(normal.astype(np.float32) * 0.08, 0, 255).astype(np.uint8)
        res_dark = inspector.inspect(dark)
        assert res_dark.overall_verdict in (InspectionVerdict.UNCERTAIN, InspectionVerdict.NO_BOTTLE_DETECTED)
        assert res_dark.is_conforming is False


class TestMultiDefectAndVerdictLogic:
    """Stage 3: Multi-defect reporting, skipped/uncertain rules, and overlays."""

    def test_multiple_defects_reported_simultaneously(self, inspector):
        """Composite bottle with missing cap + blank label must report BOTH faults."""
        cap_missing = inspector.load_image(os.path.join(DATA_DIR, "6-CapMissing", "capmissing-image1.jpg"))
        blank_label = inspector.load_image(os.path.join(DATA_DIR, "4-NoLabelPrint", "nolabelprint-image1.jpg"))

        composite = cap_missing.copy()
        # Splice blank label bottom half onto cap-missing top half
        composite[160:, :, :] = blank_label[160:, :, :]

        res = inspector.inspect(composite)
        assert res.bottle_detection.is_present is True
        assert res.overall_verdict == InspectionVerdict.FAIL
        assert res.is_conforming is False
        assert "Cap Missing" in res.faults_detected
        assert "No Label Print" in res.faults_detected
        assert len(res.faults_detected) >= 2

    def test_underfilled_keeps_deformed_uncertain(self, inspector):
        p = os.path.join(DATA_DIR, "1-UnderFilled", "underfilled-image1.jpg")
        res = inspector.inspect(p)
        assert res.overall_verdict == InspectionVerdict.FAIL
        assert res.fill_level.message == "Under-filled"
        assert res.deformed.status == FaultStatus.UNCERTAIN
        assert res.is_conforming is False

    def test_overlay_does_not_draw_roi_boxes_on_missing_bottle(self, inspector):
        p_missing = os.path.join(DATA_DIR, "MissingBottle", "missingbottle-image010.jpg")
        raw = inspector.load_image(p_missing)
        res = inspector.inspect(p_missing)
        overlay = inspector.draw_annotated_overlay(p_missing, res)
        # Only the top-left NO BOTTLE DETECTED banner should differ from the raw image
        diff_mask = np.any(overlay != raw, axis=2)
        # Ensure center bottle inspection area [y=50..280, x=90..260] is completely untouched
        assert not np.any(diff_mask[50:280, 90:260])

    def test_overlay_draws_aligned_boxes_on_normal_bottle(self, inspector):
        p_norm = os.path.join(DATA_DIR, "Normal", "normal-image1.jpg")
        raw = inspector.load_image(p_norm)
        res = inspector.inspect(p_norm)
        overlay = inspector.draw_annotated_overlay(p_norm, res)
        assert np.any(overlay != raw)
        assert res.overall_verdict == InspectionVerdict.PASS


def _make_promotional_food_poster() -> np.ndarray:
    """Create a saturated red/yellow food-advertisement poster (regression for bf.jpg false pass)."""
    poster = np.full((288, 352, 3), (210, 22, 18), dtype=np.uint8)
    cv2.circle(poster, (245, 110), 46, (240, 240, 240), -1)
    cv2.circle(poster, (245, 110), 40, (195, 145, 60), -1)
    cv2.circle(poster, (205, 195), 48, (240, 240, 240), -1)
    cv2.circle(poster, (205, 195), 42, (205, 150, 55), -1)
    cv2.circle(poster, (295, 185), 44, (240, 240, 240), -1)
    cv2.circle(poster, (295, 185), 38, (210, 160, 65), -1)
    cv2.putText(poster, "Spring Rolls", (18, 128), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 1.0, (250, 220, 40), 2)
    cv2.putText(poster, "ORDER NOW", (36, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.rectangle(poster, (45, 240), (305, 266), (25, 25, 25), -1)
    return poster


def _make_isolated_normal_bottle(inspector: BottleInspector) -> tuple[np.ndarray, int]:
    """Extract clean isolated single Coca-Cola bottle centered at x=175 on studio backdrop."""
    im1 = inspector.load_image(os.path.join(DATA_DIR, "Normal", "normal-image1.jpg"))
    bg = np.median(im1[10:70, 95:115].reshape(-1, 3), axis=0).astype(np.uint8)
    single = np.full_like(im1, bg)
    single[:, 116:235] = im1[:, 116:235]
    return single, 175


def _warp_width(im: np.ndarray, cx: int, y0: int, y1: int, left_out: float, right_out: float) -> np.ndarray:
    h, w, _ = im.shape
    out = im.copy()
    xl = cx - 59
    xr = cx + 59
    xs = np.arange(w, dtype=np.float32)
    for y in range(y0, y1):
        t = np.sin(np.pi * (y - y0) / max(1, y1 - y0))
        src_x = np.interp(xs, [0, xl - left_out * t, cx, xr + right_out * t, w - 1], [0, xl, cx, xr, w - 1]).astype(np.float32)
        out[y] = cv2.remap(im[y : y + 1], src_x[None, :], np.zeros((1, w), np.float32), cv2.INTER_LINEAR)[0]
    return out


class TestDeformationAndMultiBottleImprovements:
    """Regression coverage for food poster rejection, body deformations, and multi-bottle logic."""

    def test_red_yellow_food_poster_rejected_completely(self, inspector):
        poster = _make_promotional_food_poster()
        res = inspector.inspect(poster)
        assert res.overall_verdict == InspectionVerdict.NO_BOTTLE_DETECTED
        assert res.is_conforming is False
        assert res.bottle_detection.is_present is False
        for chk in (res.cap, res.fill_level, res.label_present, res.label_print, res.label_straight, res.deformed):
            assert chk.status == FaultStatus.SKIPPED
            assert chk.roi is None
        overlay = inspector.draw_annotated_overlay(poster, res)
        diff_mask = np.any(overlay != prepare_canonical_image(poster), axis=2)
        assert not np.any(diff_mask[50:280, 90:260])

    def test_isolated_normal_bottle_passes(self, inspector):
        single, _ = _make_isolated_normal_bottle(inspector)
        res = inspector.inspect(single)
        assert res.bottle_detection.is_present is True
        assert res.deformed.status == FaultStatus.PASS
        assert res.overall_verdict == InspectionVerdict.PASS

    def test_physical_body_deformations_detected(self, inspector):
        single, cx = _make_isolated_normal_bottle(inspector)

        swollen = _warp_width(single, cx, 95, 255, 22, 22)
        pinched = _warp_width(single, cx, 130, 220, -18, -18)
        asym = _warp_width(single, cx, 100, 250, 0, 22)

        bent = single.copy()
        for y in range(95, 258):
            bent[y] = np.roll(single[y], int(15 * np.sin(np.pi * (y - 95) / 163.0)), axis=0)

        wavy = single.copy()
        for y in range(110, 250):
            wavy[y] = np.roll(single[y], int(9 * np.sin(3 * np.pi * (y - 110) / 140.0)), axis=0)

        neck_mis = single.copy()
        neck_mis[:75, :] = np.roll(single[:75, :], 16, axis=1)

        for variant_name, img in [
            ("swollen", swollen),
            ("pinched", pinched),
            ("asymmetric", asym),
            ("bent", bent),
            ("wavy", wavy),
            ("neck_misaligned", neck_mis),
        ]:
            res = inspector.inspect(img)
            assert res.bottle_detection.is_present is True, f"Bottle lost on {variant_name}"
            assert res.deformed.status == FaultStatus.FAIL, f"{variant_name} wrongly got {res.deformed.status}: {res.deformed.message}"
            assert res.overall_verdict == InspectionVerdict.FAIL
            assert "Deformed Bottle" in res.faults_detected

        # Borderline swelling must return UNCERTAIN instead of false PASS
        borderline = _warp_width(single, cx, 115, 245, 7, 7)
        res_b = inspector.inspect(borderline)
        assert res_b.deformed.status in (FaultStatus.UNCERTAIN, FaultStatus.FAIL)
        assert res_b.overall_verdict != InspectionVerdict.PASS

    def test_multi_bottle_individual_inspection_and_aggregation(self, inspector):
        single, _ = _make_isolated_normal_bottle(inspector)
        bg = np.median(single[10:70, 15:45].reshape(-1, 3), axis=0).astype(np.uint8)
        patch = single[:, 105:245]

        wide_pass = np.full((288, 520, 3), bg, dtype=np.uint8)
        wide_pass[:, 60:200] = patch
        wide_pass[:, 300:440] = patch

        res_all_pass = inspector.inspect(wide_pass)
        assert len(res_all_pass.bottles) == 2
        assert all(b.overall_verdict == InspectionVerdict.PASS for b in res_all_pass.bottles)
        assert res_all_pass.overall_verdict == InspectionVerdict.PASS

        swollen_patch = _warp_width(patch, 70, 95, 255, 18, 18)
        wide_mix = wide_pass.copy()
        wide_mix[:, 300:440] = swollen_patch

        res_mix = inspector.inspect(wide_mix)
        assert len(res_mix.bottles) == 2
        assert res_mix.bottles[0].overall_verdict == InspectionVerdict.PASS
        assert res_mix.bottles[1].overall_verdict == InspectionVerdict.FAIL
        assert "Deformed Bottle" in res_mix.bottles[1].faults_detected
        assert res_mix.overall_verdict == InspectionVerdict.FAIL
        assert "Deformed Bottle" in res_mix.faults_detected

        overlay = inspector.draw_annotated_overlay(wide_mix, res_mix)
        assert overlay.shape[:2] == res_mix.canonical_shape
        assert np.any(overlay != cv2.resize(wide_mix, (res_mix.canonical_shape[1], res_mix.canonical_shape[0])))
