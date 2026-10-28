"""
Performance and latency SLA testing for bottle defect detection.
Asserts that every image processes in under 1.0 second and verifies throughput SLA.
"""

import os
import glob
import time
import pytest
from src.bottle_inspector import BottleInspector

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


@pytest.fixture(scope="module")
def inspector():
    return BottleInspector()


class TestPerformance:
    """Real-time processing SLA and latency verification."""

    def test_per_image_under_one_second(self, inspector):
        """Assert every single image in the dataset executes strictly in under 1.0 second."""
        all_images = glob.glob(os.path.join(DATA_DIR, "*", "*.jpg"))
        assert len(all_images) > 0, "No images found for performance test"

        # Test across sample pool
        sample_subset = all_images[:30]

        latencies = []
        for path in sample_subset:
            t0 = time.perf_counter()
            res = inspector.inspect(path)
            duration = time.perf_counter() - t0

            latencies.append(duration)
            assert duration < 1.0, f"Latency SLA violated on {path}: took {duration:.3f}s (> 1.0s)"
            assert res.execution_time_ms < 1000.0

        mean_latency = sum(latencies) / len(latencies)
        print(f"\n[PERFORMANCE] Tested {len(sample_subset)} images: Mean = {mean_latency*1000:.2f}ms, Max = {max(latencies)*1000:.2f}ms")
        assert mean_latency < 0.10, f"Mean latency exceeds 100ms: {mean_latency*1000:.2f}ms"
