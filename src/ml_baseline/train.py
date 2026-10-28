"""
Training and evaluation script for the Machine Learning Baseline.
Runs stratified cross-validation or train/test evaluation, computes
per-class precision/recall/F1, and generates a comparison table against
the classical computer vision pipeline.
"""

from __future__ import annotations
import os
import sys
import argparse
import json
import time
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import StratifiedKFold

# Ensure project root is on python path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.ml_baseline.dataset import BottleDataset, CLASS_NAMES
from src.ml_baseline.models import get_classifier


def train_and_evaluate(model_name: str = "rf", n_splits: int = 5, test_size: float = 0.25):
    print("=" * 70)
    print(f"ML BASELINE TRAINING & EVALUATION (Model: {model_name.upper()})")
    print("=" * 70)

    dataset = BottleDataset(data_dir="data")
    X, y = dataset.get_feature_matrix()

    print(f"Dataset Loaded: {len(X)} images across {len(CLASS_NAMES)} classes")
    print(f"Feature vector dimensionality: {X.shape[1]}")

    # 1. Stratified K-Fold Cross Validation
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_accuracies = []
    all_y_true = []
    all_y_pred = []

    start_train_time = time.perf_counter()

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        clf = get_classifier(model_name)
        clf.fit(X[train_idx], y[train_idx])
        y_pred = clf.predict(X[val_idx])

        acc = accuracy_score(y[val_idx], y_pred)
        fold_accuracies.append(acc)
        all_y_true.extend(y[val_idx])
        all_y_pred.extend(y_pred)

    total_cv_time = time.perf_counter() - start_train_time
    mean_cv_acc = float(np.mean(fold_accuracies))
    std_cv_acc = float(np.std(fold_accuracies))

    print(f"\n{n_splits}-Fold Stratified Cross-Validation Accuracy: {mean_cv_acc:.1%} (+/- {std_cv_acc:.1%})")
    print(f"Total CV Training Time: {total_cv_time:.3f}s")

    # 2. Per-class report
    print("\nDetailed Per-Class Classification Report:")
    report_dict = classification_report(
        all_y_true, all_y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    print(classification_report(all_y_true, all_y_pred, target_names=CLASS_NAMES, zero_division=0))

    # 3. Benchmark Inference Speed
    final_clf = get_classifier(model_name)
    final_clf.fit(X, y)

    t0 = time.perf_counter()
    n_inferences = 100
    sample_feat = X[0:1]
    for _ in range(n_inferences):
        final_clf.predict(sample_feat)
    infer_latency_ms = ((time.perf_counter() - t0) / n_inferences) * 1000.0

    print(f"Inference Latency: {infer_latency_ms:.2f} ms per sample")

    # 4. Save results to JSON
    os.makedirs("results", exist_ok=True)
    results_payload = {
        "model": model_name,
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "cross_val_accuracy_mean": mean_cv_acc,
        "cross_val_accuracy_std": std_cv_acc,
        "inference_latency_ms": infer_latency_ms,
        "per_class_report": report_dict,
        "confusion_matrix": confusion_matrix(all_y_true, all_y_pred).tolist(),
    }

    out_file = os.path.join("results", f"ml_baseline_{model_name}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    print(f"\nResults saved to: {out_file}")

    # 5. Output Classical CV vs Machine Learning Comparison Table
    print("\n" + "=" * 70)
    print("COMPARATIVE PARADIGM ANALYSIS: Classical CV vs. Machine Learning")
    print("=" * 70)
    comparison = [
        ("Training Data Required", "0 images (Rule-based domain physics)", "Requires labelled training set per defect"),
        ("Sample Size Sensitivity", "Immune to small sample size (129 img)", "High risk of overfitting on tiny datasets"),
        ("Explainability & Traceability", "100% Deterministic (exact ROI & pixels)", "Opaque / Black-box feature weighting"),
        ("Threshold Recalibration", "Directly tunable in config.yaml", "Requires full model retraining"),
        ("Inference Speed", "~35 ms per bottle", f"~{infer_latency_ms:.1f} ms + feature extraction"),
        ("Hardware Requirements", "Any standard CPU (no GPU needed)", "CPU sufficient for RF/SVM; GPU for CNN"),
    ]
    print(f"{'Dimension':<30s} | {'Classical CV (Rule-Based)':<38s} | {'Machine Learning Baseline':<35s}")
    print("-" * 105)
    for dim, cv_desc, ml_desc in comparison:
        print(f"{dim:<30s} | {cv_desc:<38s} | {ml_desc:<35s}")
    print("=" * 105)


def main():
    parser = argparse.ArgumentParser(description="Train ML baseline on Coca-Cola bottle dataset.")
    parser.add_argument(
        "--model",
        choices=["rf", "svm", "mlp"],
        default="rf",
        help="Classifier architecture (rf = Random Forest, svm = Support Vector Machine, mlp = Neural Net)",
    )
    parser.add_argument("--splits", type=int, default=5, help="Number of cross-validation splits")
    args = parser.parse_args()

    train_and_evaluate(model_name=args.model, n_splits=args.splits)


if __name__ == "__main__":
    main()
