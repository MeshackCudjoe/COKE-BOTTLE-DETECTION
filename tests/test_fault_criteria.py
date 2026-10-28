"""
Pytest test suite verifying functional fault criteria (T1 - T7) against benchmark data.
"""

import os
import glob
import pytest
from src.bottle_inspector import BottleInspector, FaultStatus

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


@pytest.fixture(scope="module")
def inspector():
    return BottleInspector()


def get_image_paths(folder_name: str):
    folder_path = os.path.join(DATA_DIR, folder_name)
    paths = sorted(glob.glob(os.path.join(folder_path, "*.jpg")))
    assert len(paths) > 0, f"No test images found in {folder_path}"
    return paths


class TestFaultCriteria:
    """Test criteria table T1 - T7 verification."""

    def test_t1_cap_missing(self, inspector):
        """T1: Cap missing on 6-CapMissing expects is_fault == True; Normal expects is_fault == False."""
        fault_paths = get_image_paths("6-CapMissing")
        for p in fault_paths:
            res = inspector.inspect(p)
            assert res.cap.is_fault is True, f"Failed on {p}: expected Cap Missing, got {res.cap.message}"
            assert res.cap.status == FaultStatus.FAIL

        normal_paths = get_image_paths("Normal")
        for p in normal_paths:
            res = inspector.inspect(p)
            assert res.cap.is_fault is False, f"False positive cap missing on {p}"
            assert res.cap.status == FaultStatus.PASS

    def test_t2_overfilled(self, inspector):
        """T2: Over-filled on 2-OverFilled expects fill_level == 'Over-filled'."""
        fault_paths = get_image_paths("2-OverFilled")
        for p in fault_paths:
            res = inspector.inspect(p)
            assert res.fill_level.message == "Over-filled", f"Failed on {p}: got {res.fill_level.message}"
            assert res.fill_level.is_fault is True

    def test_t3_underfilled(self, inspector):
        """T3: Under-filled on 1-UnderFilled expects fill_level == 'Under-filled'."""
        fault_paths = get_image_paths("1-UnderFilled")
        for p in fault_paths:
            res = inspector.inspect(p)
            assert res.fill_level.message == "Under-filled", f"Failed on {p}: got {res.fill_level.message}"
            assert res.fill_level.is_fault is True

    def test_t4_no_label(self, inspector):
        """T4: No label on 3-NoLabel expects label_present.is_fault == True."""
        fault_paths = get_image_paths("3-NoLabel")
        for p in fault_paths:
            res = inspector.inspect(p)
            assert res.label_present.is_fault is True, f"Failed on {p}: got {res.label_present.message}"
            assert res.label_present.status == FaultStatus.FAIL

    def test_t5_no_label_print(self, inspector):
        """T5: Blank label print on 4-NoLabelPrint expects label_print.is_fault == True."""
        fault_paths = get_image_paths("4-NoLabelPrint")
        for p in fault_paths:
            res = inspector.inspect(p)
            assert res.label_print.is_fault is True, f"Failed on {p}: got {res.label_print.message}"
            assert res.label_print.status == FaultStatus.FAIL

    def test_t6_label_not_straight(self, inspector):
        """T6: Crooked label on 5-LabelNotStraight expects label_straight.is_fault == True."""
        fault_paths = get_image_paths("5-LabelNotStraight")
        for p in fault_paths:
            res = inspector.inspect(p)
            assert res.label_straight.is_fault is True, f"Failed on {p}: got {res.label_straight.message}"
            assert res.label_straight.status == FaultStatus.FAIL

    def test_t7_deformed_bottle(self, inspector):
        """T7: Deformed bottle on 7-DeformedBottle expects deformed.is_fault == True."""
        fault_paths = get_image_paths("7-DeformedBottle")
        for p in fault_paths:
            res = inspector.inspect(p)
            assert res.deformed.is_fault is True, f"Failed on {p}: got {res.deformed.message}"
            assert res.deformed.status == FaultStatus.FAIL

    def test_normal_bottles_conforming(self, inspector):
        """Normal bottles in Normal/ must be fully conforming with 0 defects detected."""
        normal_paths = get_image_paths("Normal")
        for p in normal_paths:
            res = inspector.inspect(p)
            assert res.is_conforming is True, f"Normal sample {p} incorrectly flagged with faults: {res.faults_detected}"
            assert len(res.faults_detected) == 0
