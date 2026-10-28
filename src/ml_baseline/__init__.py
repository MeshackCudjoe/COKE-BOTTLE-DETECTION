"""
Machine Learning & Deep Learning Baseline for Coca-Cola Bottle Defect Detection.
Provides comparative baseline models against classical computer vision rules.
"""

from .dataset import BottleDataset, extract_features
from .models import get_classifier

__all__ = ["BottleDataset", "extract_features", "get_classifier"]
