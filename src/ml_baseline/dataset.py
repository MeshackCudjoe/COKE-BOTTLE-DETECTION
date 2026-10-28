"""
Dataset loading and feature extraction for machine learning baselines.
"""

from __future__ import annotations
import os
import glob
from typing import List, Tuple, Dict, Optional
import numpy as np
import cv2
from sklearn.model_selection import StratifiedKFold, train_test_split

CLASS_NAMES = [
    "Normal",
    "6-CapMissing",
    "1-UnderFilled",
    "2-OverFilled",
    "3-NoLabel",
    "4-NoLabelPrint",
    "5-LabelNotStraight",
    "7-DeformedBottle",
]

CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}


def extract_features(img_rgb: np.ndarray) -> np.ndarray:
    """
    Extract a compact feature vector combining:
    1. Downsampled grayscale thumbnail (32x32 = 1024 values)
    2. HSV color histogram (16 H bins, 8 S bins, 8 V bins = 32 values)
    3. ROI statistical cues (Cap brightness, Fill dark pixels, Label color cues)
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # 1. Spatial downsampled image (captures global bottle silhouette & deformities)
    thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).flatten() / 255.0

    # 2. Color histograms
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    # Normalize histograms
    hist = np.concatenate([hist_h, hist_s, hist_v])
    hist = hist / (np.sum(hist) + 1e-7)

    # 3. Domain-specific ROI statistical features
    # Cap ROI: [185..285, 10..50]
    cap_roi = gray[10:50, 185:285]
    cap_mean = np.mean(cap_roi) / 255.0 if cap_roi.size > 0 else 0.0

    # Fill ROI: [160..305, 100..250]
    fill_roi = gray[100:250, 160:305]
    fill_dark_ratio = np.mean(fill_roi < 100) if fill_roi.size > 0 else 0.0

    # Label ROI: [100..370, 260..430]
    label_roi = gray[260:430, 100:370]
    label_dark_ratio = np.mean(label_roi < 100) if label_roi.size > 0 else 0.0

    # Label Print ROI: [210..260, 345..395]
    print_roi = gray[345:395, 210:260]
    print_bright_ratio = np.mean(print_roi > 200) if print_roi.size > 0 else 0.0

    # Label Straight ROI: [140..330, 270..290] (Green channel)
    straight_roi = img_rgb[270:290, 140:330, 1]
    straight_white_ratio = np.mean(straight_roi > 240) if straight_roi.size > 0 else 0.0

    domain_features = np.array([
        cap_mean,
        fill_dark_ratio,
        label_dark_ratio,
        print_bright_ratio,
        straight_white_ratio,
    ], dtype=np.float32)

    return np.concatenate([thumb, hist, domain_features]).astype(np.float32)


class BottleDataset:
    """Loads bottle images, extracts feature representations, and handles splits."""

    def __init__(self, data_dir: str = "data") -> None:
        self.data_dir = data_dir
        self.image_paths: List[str] = []
        self.labels: List[int] = []
        self.class_names = CLASS_NAMES

        self._load_dataset()

    def _load_dataset(self) -> None:
        for class_name in self.class_names:
            class_folder = os.path.join(self.data_dir, class_name)
            if not os.path.isdir(class_folder):
                continue
            for img_path in sorted(glob.glob(os.path.join(class_folder, "*.jpg"))):
                self.image_paths.append(img_path)
                self.labels.append(CLASS_TO_IDX[class_name])

    def get_feature_matrix(self) -> Tuple[np.ndarray, np.ndarray]:
        """Extract features for all dataset images and return (X, y)."""
        X_list = []
        y_list = []
        for path, label in zip(self.image_paths, self.labels):
            bgr = cv2.imread(path)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            feats = extract_features(rgb)
            X_list.append(feats)
            y_list.append(label)

        return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64)

    def train_test_split(
        self, test_size: float = 0.25, random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Stratified train/test split of features and labels."""
        X, y = self.get_feature_matrix()
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
