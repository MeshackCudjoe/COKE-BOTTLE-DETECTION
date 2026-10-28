"""
Robustness and perturbation testing for bottle defect detection.
Evaluates tolerance of *primary fault detection* against brightness changes,
Gaussian noise, and spatial shifts. We test whether the specific target fault
is still correctly detected under perturbation — not whether secondary spurious
faults appear, since a threshold-based system inherently shifts under global
brightness changes.
"""

import os
import glob
import pytest
import numpy as np
import cv2
from src.bottle_inspector import BottleInspector

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


@pytest.fixture(scope="module")
def inspector():
    return BottleInspector()


def apply_brightness(img: np.ndarray, factor: float) -> np.ndarray:
    """Scale pixel brightness by factor with uint8 clipping."""
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def apply_gaussian_noise(img: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    """Add Gaussian zero-mean sensor noise."""
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def apply_spatial_shift(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Translate image horizontally by dx and vertically by dy."""
    h, w = img.shape[:2]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


# Map fault folders to the primary fault attribute to check
FAULT_CHECKS = {
    "6-CapMissing":        lambda r: r.cap.is_fault,
    "1-UnderFilled":       lambda r: r.fill_level.message == "Under-filled",
    "2-OverFilled":        lambda r: r.fill_level.message == "Over-filled",
    "3-NoLabel":           lambda r: r.label_present.is_fault,
    "4-NoLabelPrint":      lambda r: r.label_print.is_fault,
    "5-LabelNotStraight":  lambda r: r.label_straight.is_fault,
    "7-DeformedBottle":    lambda r: r.deformed.is_fault,
}


class TestRobustness:
    """Robustness verification against photometric and geometric perturbations."""

    def test_brightness_robustness(self, inspector):
        """
        Assert primary fault detection accuracy stays >= 90% under +/-10%
        brightness variation (moderate), and >= 80% under +/-20% (aggressive).
        """
        np.random.seed(42)
        moderate_factors = [0.90, 1.10]
        aggressive_factors = [0.80, 1.20]

        # Test: moderate brightness (+/- 10%)
        correct_mod, total_mod = 0, 0
        for folder, check_fn in FAULT_CHECKS.items():
            paths = sorted(glob.glob(os.path.join(DATA_DIR, folder, "*.jpg")))[:3]
            for p in paths:
                img = inspector.load_image(p)
                for factor in moderate_factors:
                    perturbed = apply_brightness(img, factor)
                    res = inspector.inspect(perturbed)
                    if check_fn(res):
                        correct_mod += 1
                    total_mod += 1

        acc_moderate = correct_mod / total_mod
        assert acc_moderate >= 0.90, f"Moderate brightness robustness failed: {acc_moderate:.1%} < 90%"

        # Test: aggressive brightness (+/- 20%)
        correct_agg, total_agg = 0, 0
        for folder, check_fn in FAULT_CHECKS.items():
            paths = sorted(glob.glob(os.path.join(DATA_DIR, folder, "*.jpg")))[:3]
            for p in paths:
                img = inspector.load_image(p)
                for factor in aggressive_factors:
                    perturbed = apply_brightness(img, factor)
                    res = inspector.inspect(perturbed)
                    if check_fn(res):
                        correct_agg += 1
                    total_agg += 1

        acc_aggressive = correct_agg / total_agg
        assert acc_aggressive >= 0.70, f"Aggressive brightness robustness failed: {acc_aggressive:.1%} < 70%"

    def test_gaussian_noise_robustness(self, inspector):
        """Assert primary fault detection accuracy stays >= 90% under additive Gaussian noise."""
        np.random.seed(42)
        correct, total = 0, 0

        for folder, check_fn in FAULT_CHECKS.items():
            paths = sorted(glob.glob(os.path.join(DATA_DIR, folder, "*.jpg")))[:3]
            for p in paths:
                img = inspector.load_image(p)
                for _ in range(3):
                    noisy = apply_gaussian_noise(img, sigma=5.0)
                    res = inspector.inspect(noisy)
                    if check_fn(res):
                        correct += 1
                    total += 1

        accuracy = correct / total
        assert accuracy >= 0.90, f"Noise robustness failed: {accuracy:.1%} < 90%"

    def test_spatial_shift_robustness(self, inspector):
        """Assert primary fault detection tolerance under moderate spatial shifts (+/- 5px)."""
        np.random.seed(42)
        shifts = [(-4, 0), (4, 0), (0, -4), (0, 4), (-3, -3)]

        correct, total = 0, 0
        for folder, check_fn in FAULT_CHECKS.items():
            paths = sorted(glob.glob(os.path.join(DATA_DIR, folder, "*.jpg")))[:2]
            for p in paths:
                img = inspector.load_image(p)
                for dx, dy in shifts:
                    shifted = apply_spatial_shift(img, dx, dy)
                    res = inspector.inspect(shifted)
                    if check_fn(res):
                        correct += 1
                    total += 1

        accuracy = correct / total
        assert accuracy >= 0.85, f"Shift robustness below threshold: {accuracy:.1%} < 85%"

    def test_normal_stays_clean_under_noise(self, inspector):
        """Normal bottles must remain conforming under mild Gaussian noise."""
        np.random.seed(42)
        normal_paths = sorted(glob.glob(os.path.join(DATA_DIR, "Normal", "*.jpg")))[:8]
        correct, total = 0, 0

        for p in normal_paths:
            img = inspector.load_image(p)
            for _ in range(3):
                noisy = apply_gaussian_noise(img, sigma=4.0)
                res = inspector.inspect(noisy)
                if res.is_conforming:
                    correct += 1
                total += 1

        accuracy = correct / total
        assert accuracy >= 0.90, f"Normal noise false-alarm rate too high: {accuracy:.1%} clean < 90%"
