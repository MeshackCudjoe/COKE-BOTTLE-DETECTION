"""
Comprehensive Evaluation Engine for Bottle Defect Detection.
Evaluates both:
  1. Preliminary Coca-Cola Bottle Presence Detection (Bottle vs MissingBottle)
  2. All 7 Fault Detectors + Overall Conformance across bottle images,
     computing precision, recall, F1-scores, confusion matrices, and CSV logs
     with stratified train/test support.
"""

from __future__ import annotations
import os
import argparse
import json
import random
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.bottle_inspector import BottleInspector, InspectionVerdict


FAULT_KEYS = [
    "cap_missing",
    "underfilled",
    "overfilled",
    "no_label",
    "no_label_print",
    "label_not_straight",
    "deformed",
]

FAULT_DISPLAY_NAMES = {
    "cap_missing": "Cap Missing",
    "underfilled": "Under-Filled",
    "overfilled": "Over-Filled",
    "no_label": "Missing Label",
    "no_label_print": "No Label Print",
    "label_not_straight": "Label Not Straight",
    "deformed": "Deformed Bottle",
}


def get_ground_truth(folder_name: str, filename: str) -> Dict[str, int]:
    """
    Determine ground-truth fault flags (1=fault, 0=normal) based on folder and filename.
    """
    gt = {k: 0 for k in FAULT_KEYS}

    if folder_name == "6-CapMissing":
        gt["cap_missing"] = 1
    elif folder_name == "1-UnderFilled":
        gt["underfilled"] = 1
    elif folder_name == "2-OverFilled":
        gt["overfilled"] = 1
    elif folder_name == "3-NoLabel":
        gt["no_label"] = 1
    elif folder_name == "4-NoLabelPrint":
        gt["no_label_print"] = 1
    elif folder_name == "5-LabelNotStraight":
        gt["label_not_straight"] = 1
    elif folder_name == "7-DeformedBottle":
        gt["deformed"] = 1
    elif folder_name == "Filled":
        if "underfilled" in filename.lower():
            gt["underfilled"] = 1
        elif "overfilled" in filename.lower():
            gt["overfilled"] = 1
    elif folder_name in ("Normal", "SideBottles"):
        pass  # Conforming center bottle
    return gt


def collect_dataset(data_dir: str) -> List[Dict[str, Any]]:
    """Scan the dataset directory and collect all valid image records."""
    records = []
    supported_extensions = (".jpg", ".jpeg", ".png", ".bmp")

    for root, _, files in os.walk(data_dir):
        folder_name = os.path.basename(root)
        for f in sorted(files):
            if f.lower().endswith(supported_extensions):
                rel_path = os.path.relpath(os.path.join(root, f), data_dir)
                full_path = os.path.join(root, f)
                gt = get_ground_truth(folder_name, f)
                is_bottle_gt = 0 if folder_name == "MissingBottle" else 1
                records.append({
                    "full_path": full_path,
                    "rel_path": rel_path,
                    "filename": f,
                    "folder": folder_name,
                    "gt": gt,
                    "is_bottle_gt": is_bottle_gt,
                    "is_defective_gt": int(any(v == 1 for v in gt.values())),
                })

    return records


def stratified_split(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.70,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Perform stratified train/test split balanced across dataset folders.
    """
    rng = random.Random(seed)
    by_folder: Dict[str, List[Dict[str, Any]]] = {}

    for r in records:
        by_folder.setdefault(r["folder"], []).append(r)

    train_set, test_set = [], []
    for _, items in by_folder.items():
        shuffled = list(items)
        rng.shuffle(shuffled)
        n_train = max(1, int(round(len(shuffled) * train_ratio))) if len(shuffled) > 1 else len(shuffled)
        train_set.extend(shuffled[:n_train])
        test_set.extend(shuffled[n_train:])

    return train_set, test_set


def compute_binary_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """Compute precision, recall, F1, accuracy, FPR, FNR, and confusion counts."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / max(1, len(y_true))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "total": len(y_true),
    }


def plot_confusion_matrices(
    results_df: pd.DataFrame,
    output_path: str,
) -> None:
    """Plot multi-panel confusion matrices for bottle presence and all fault detectors."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    axes = axes.flatten()

    bottle_df = results_df[results_df["bottle_present_gt"] == 1]

    panels = [("bottle_present", "Bottle Presence (All N)", results_df)] + [
        (k, FAULT_DISPLAY_NAMES[k], bottle_df) for k in FAULT_KEYS
    ] + [("overall_defect", "Overall Defective (Bottles)", bottle_df)]

    for idx, (key, title, sub_df) in enumerate(panels):
        ax = axes[idx]
        yt = sub_df[f"{key}_gt"].tolist()
        yp = sub_df[f"{key}_pred"].tolist()
        metrics = compute_binary_metrics(yt, yp)

        matrix = np.array([
            [metrics["tn"], metrics["fp"]],
            [metrics["fn"], metrics["tp"]],
        ])

        ax.matshow(matrix, cmap=plt.cm.Reds if key == "overall_defect" else plt.cm.Blues, alpha=0.85)

        for i in range(2):
            for j in range(2):
                val = matrix[i, j]
                color = "white" if val > matrix.max() / 2.0 else "black"
                ax.text(j, i, str(val), va="center", ha="center", fontsize=14, fontweight="bold", color=color)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Neg", "Pred Pos"], fontsize=9)
        ax.set_yticklabels(["True Neg", "True Pos"], fontsize=9)
        ax.set_title(f"{title}\nF1: {metrics['f1']:.3f} | Acc: {metrics['accuracy']:.1%}", fontsize=10, pad=10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def run_evaluation(
    data_dir: str,
    config_path: str,
    output_dir: str,
    split_ratio: float = 0.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute complete dataset evaluation."""
    os.makedirs(output_dir, exist_ok=True)
    inspector = BottleInspector.from_config(config_path)
    records = collect_dataset(data_dir)

    if not records:
        raise RuntimeError(f"No valid images found in {data_dir}")

    if split_ratio > 0.0:
        train_records, _ = stratified_split(records, split_ratio, seed)
        train_paths = {r["full_path"] for r in train_records}
        for r in records:
            r["split"] = "train" if r["full_path"] in train_paths else "test"
    else:
        for r in records:
            r["split"] = "all"

    results_rows = []
    latencies = []

    for r in records:
        full_path = r["full_path"]
        res = inspector.inspect(full_path)
        gt = r["gt"]

        bottle_pred = 1 if (res.bottle_detection is not None and res.bottle_detection.is_present) else 0
        pred_cap = 1 if res.cap.is_fault else 0
        pred_underfilled = 1 if res.fill_level.message == "Under-filled" else 0
        pred_overfilled = 1 if res.fill_level.message == "Over-filled" else 0
        pred_no_label = 1 if res.label_present.is_fault else 0
        pred_no_print = 1 if res.label_print.is_fault else 0
        pred_not_straight = 1 if res.label_straight.is_fault else 0
        pred_deformed = 1 if res.deformed.is_fault else 0
        pred_defective = 1 if (res.overall_verdict == InspectionVerdict.FAIL) else 0

        latencies.append(res.execution_time_ms)

        results_rows.append({
            "image": r["filename"],
            "folder": r["folder"],
            "split": r["split"],
            "verdict": res.overall_verdict.value,
            "bottle_present_gt": r["is_bottle_gt"],
            "bottle_present_pred": bottle_pred,
            "bottle_conf": round(res.bottle_detection.confidence, 4) if res.bottle_detection else 0.0,
            "is_conforming_gt": int(r["is_bottle_gt"] == 1 and r["is_defective_gt"] == 0),
            "is_conforming_pred": int(res.is_conforming),
            "overall_defect_gt": r["is_defective_gt"],
            "overall_defect_pred": pred_defective,
            "cap_missing_gt": gt["cap_missing"],
            "cap_missing_pred": pred_cap,
            "cap_val": round(res.cap.metric_value, 1),
            "underfilled_gt": gt["underfilled"],
            "underfilled_pred": pred_underfilled,
            "overfilled_gt": gt["overfilled"],
            "overfilled_pred": pred_overfilled,
            "fill_val": round(res.fill_level.metric_value, 1),
            "no_label_gt": gt["no_label"],
            "no_label_pred": pred_no_label,
            "no_label_print_gt": gt["no_label_print"],
            "no_label_print_pred": pred_no_print,
            "label_not_straight_gt": gt["label_not_straight"],
            "label_not_straight_pred": pred_not_straight,
            "straight_val": round(res.label_straight.metric_value, 2),
            "deformed_gt": gt["deformed"],
            "deformed_pred": pred_deformed,
            "deform_val": round(res.deformed.metric_value, 2),
            "execution_time_ms": round(res.execution_time_ms, 2),
        })

    df = pd.DataFrame(results_rows)
    csv_path = os.path.join(output_dir, "results.csv")
    df.to_csv(csv_path, index=False)

    cm_path = os.path.join(output_dir, "confusion_matrices.png")
    plot_confusion_matrices(df, cm_path)

    subsets_to_eval = ["all"] if split_ratio == 0.0 else ["train", "test", "all"]
    summary_report: Dict[str, Any] = {
        "dataset_total": len(df),
        "bottle_images_total": int((df["bottle_present_gt"] == 1).sum()),
        "missing_bottle_images_total": int((df["bottle_present_gt"] == 0).sum()),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "subsets": {},
    }

    for sub in subsets_to_eval:
        sub_df = df if sub == "all" else df[df["split"] == sub]
        bottle_sub_df = sub_df[sub_df["bottle_present_gt"] == 1]

        sub_metrics = {
            "bottle_presence": compute_binary_metrics(
                sub_df["bottle_present_gt"].tolist(),
                sub_df["bottle_present_pred"].tolist(),
            )
        }
        for key in FAULT_KEYS + ["overall_defect"]:
            yt = bottle_sub_df[f"{key}_gt"].tolist()
            yp = bottle_sub_df[f"{key}_pred"].tolist()
            sub_metrics[key] = compute_binary_metrics(yt, yp)

        summary_report["subsets"][sub] = {
            "sample_count": len(sub_df),
            "bottle_count": len(bottle_sub_df),
            "metrics": sub_metrics,
        }

    json_path = os.path.join(output_dir, "evaluation_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)

    print("\n" + "=" * 92)
    print(f"BOTTLE INSPECTOR EVALUATION REPORT ({len(df)} images, Mean Latency: {summary_report['mean_latency_ms']} ms/image)")
    print("=" * 92)

    for sub, sub_info in summary_report["subsets"].items():
        print(f"\n--- SUBSET: {sub.upper()} (Total N = {sub_info['sample_count']}, Bottles = {sub_info['bottle_count']}) ---")
        print(f"{'Checkpoint':<25s} | {'Precision':<10s} | {'Recall':<10s} | {'F1-Score':<10s} | {'Accuracy':<10s} | {'TP/FP/TN/FN'}")
        print("-" * 92)

        bp = sub_info["metrics"]["bottle_presence"]
        print(f"{'Bottle Presence':<25s} | {bp['precision']:<10.4f} | {bp['recall']:<10.4f} | {bp['f1']:<10.4f} | {bp['accuracy']:<10.1%} | {bp['tp']}/{bp['fp']}/{bp['tn']}/{bp['fn']}")
        print("-" * 92)

        for key in FAULT_KEYS:
            m = sub_info["metrics"][key]
            dname = FAULT_DISPLAY_NAMES[key]
            counts = f"{m['tp']}/{m['fp']}/{m['tn']}/{m['fn']}"
            print(f"{dname:<25s} | {m['precision']:<10.4f} | {m['recall']:<10.4f} | {m['f1']:<10.4f} | {m['accuracy']:<10.1%} | {counts}")

        ov = sub_info["metrics"]["overall_defect"]
        counts_ov = f"{ov['tp']}/{ov['fp']}/{ov['tn']}/{ov['fn']}"
        print("-" * 92)
        print(f"{'OVERALL DEFECTIVE':<25s} | {ov['precision']:<10.4f} | {ov['recall']:<10.4f} | {ov['f1']:<10.4f} | {ov['accuracy']:<10.1%} | {counts_ov}")

    print("\nArtifacts Saved:")
    print(f"  - CSV Results:        {csv_path}")
    print(f"  - Confusion Matrices: {cm_path}")
    print(f"  - JSON Summary:       {json_path}")
    print("=" * 92 + "\n")

    return summary_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Bottle Inspector on dataset.")
    parser.add_argument("--data-dir", default="data", help="Path to data directory")
    parser.add_argument("--config", default="src/bottle_inspector/config.yaml", help="Path to config.yaml")
    parser.add_argument("--output-dir", default="results", help="Directory to save evaluation artifacts")
    parser.add_argument("--split", type=float, default=0.70, help="Train/test stratified split ratio (0.0 for full dataset only)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic split")

    args = parser.parse_args()
    run_evaluation(
        data_dir=args.data_dir,
        config_path=args.config,
        output_dir=args.output_dir,
        split_ratio=args.split,
        seed=args.seed,
    )
