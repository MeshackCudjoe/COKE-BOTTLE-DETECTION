"""
Baseline model definitions for bottle defect classification.
Provides scikit-learn models (Random Forest, SVM, MLP) and an optional
PyTorch convolutional neural network (CNN) baseline.
"""

from __future__ import annotations
from typing import Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def get_classifier(model_name: str = "rf") -> Any:
    """
    Factory function for feature-based scikit-learn classifiers.

    Args:
        model_name: "rf" (Random Forest), "svm" (Support Vector Machine),
                    or "mlp" (Multi-Layer Perceptron Neural Network).
    """
    model_name = model_name.lower()
    if model_name in ("rf", "random_forest"):
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
        )
    elif model_name == "svm":
        return SVC(
            kernel="linear",
            C=1.0,
            probability=True,
            random_state=42,
        )
    elif model_name in ("mlp", "neural_net"):
        return MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=500,
            early_stopping=True,
            random_state=42,
        )
    else:
        raise ValueError(f"Unknown classifier name: '{model_name}'. Choose from: rf, svm, mlp")


if HAS_TORCH:
    class BottleCNN(nn.Module):
        """
        Lightweight Convolutional Neural Network baseline for direct image classification.
        Expects 3x224x224 input images and outputs 8 logits (Normal + 7 Defect classes).
        """
        def __init__(self, num_classes: int = 8) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),  # 112x112

                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),  # 56x56

                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),  # 28x28

                nn.Conv2d(128, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 4 * 4, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.4),
                nn.Linear(128, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.features(x)
            return self.classifier(x)
else:
    class BottleCNN:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "PyTorch is not installed in the environment. "
                "Install torch & torchvision (`pip install torch torchvision`) to use BottleCNN."
            )
