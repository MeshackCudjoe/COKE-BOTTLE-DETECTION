"""
Train and evaluate a lightweight ML classifier for bottle body & shoulder
deformation detection using geometric contour features (13-D vector from
`extract_deform_geometry`).

Leakage-free protocol:
1. Deduplicate original dataset images via MD5 hash.
2. Perform a stratified 70% train / 15% validation / 15% held-out test split at the
   original-image level BEFORE generating any isolated or geometric shape variants.
3. Generate realistic isolated normal bottles and synthetic deformed variants
   (swollen, pinched, bent, wavy, asymmetric bulge, neck-misaligned) strictly inside
   each disjoint split.
4. Train candidate classifiers on CPU, select on validation accuracy / balanced F1,
   save `src/bottle_inspector/artifacts/deformed_model.joblib`, and export
   `results/deform_detector_evaluation.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.bottle_inspector.bottle_detector import localize_center_bottle
from src.bottle_inspector.config import InspectorConfig
from src.bottle_inspector.deformed import extract_deform_geometry

CANONICAL_W = 352
CANONICAL_H = 288


def _file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_canonical_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path)
    if bgr is None:
        raise ValueError(f"Unable to read {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (CANONICAL_H, CANONICAL_W):
        rgb = cv2.resize(rgb, (CANONICAL_W, CANONICAL_H), interpolation=cv2.INTER_AREA)
    return rgb


def _isolate_bottle(im_rgb: np.ndarray, cx: int) -> Tuple[np.ndarray, float, int]:
    """Create a clean isolated single bottle on its natural studio wall backdrop."""
    h, w, _ = im_rgb.shape
    gap_l = im_rgb[10:70, max(0, cx - 75) : max(1, cx - 60)]
    gap_r = im_rgb[10:70, min(w - 1, cx + 60) : min(w, cx + 75)]
    if gap_l.size > 0 and gap_r.size > 0:
        bg_samples = np.concatenate([gap_l.reshape(-1, 3), gap_r.reshape(-1, 3)], axis=0)
    elif gap_l.size > 0:
        bg_samples = gap_l.reshape(-1, 3)
    else:
        bg_samples = im_rgb[10:70, 10:30].reshape(-1, 3)
    bg = np.median(bg_samples, axis=0).astype(np.uint8)
    cut_l = max(0, cx - 59)
    cut_r = min(w, cx + 59)
    out = np.full_like(im_rgb, bg)
    out[:, cut_l:cut_r] = im_rgb[:, cut_l:cut_r]
    shift = (w // 2) - cx
    if shift != 0:
        m = np.float32([[1, 0, shift], [0, 1, 0]])
        out = cv2.warpAffine(out, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return out, float(bg.mean()), w // 2


def _warp_width(
    im: np.ndarray, cx: int, y0: int, y1: int, left_out: float, right_out: float
) -> np.ndarray:
    h, w, _ = im.shape
    out = im.copy()
    xl = cx - 58
    xr = cx + 58
    xs = np.arange(w, dtype=np.float32)
    for y in range(max(0, y0), min(h, y1)):
        t = np.sin(np.pi * (y - y0) / max(1, y1 - y0))
        dl = left_out * t
        dr = right_out * t
        src_x = np.interp(
            xs, [0, xl - dl, cx, xr + dr, w - 1], [0, xl, cx, xr, w - 1]
        ).astype(np.float32)
        out[y] = cv2.remap(
            im[y : y + 1], src_x[None, :], np.zeros((1, w), np.float32), cv2.INTER_LINEAR
        )[0]
    return out


def _generate_split_samples(
    items: List[Tuple[str, int]],
    config,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    feats: List[np.ndarray] = []
    labels: List[int] = []

    for path, label in items:
        rgb = _load_canonical_rgb(path)
        loc = localize_center_bottle(rgb)
        geom = extract_deform_geometry(
            rgb, config, center_x=loc["cx"], bg_luminance=loc["bg_luminance"]
        )
        feats.append(geom["feature_vector"])
        labels.append(label)

        if label == 0:
            # Isolated normal sample (negative)
            iso, bgl, cxi = _isolate_bottle(rgb, loc["cx"])
            g_iso = extract_deform_geometry(iso, config, center_x=cxi, bg_luminance=bgl)
            feats.append(g_iso["feature_vector"])
            labels.append(0)

            # Brightness-jittered isolated normal (negative)
            gain = float(rng.uniform(0.90, 1.12))
            iso_lit = np.clip(iso.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            g_lit = extract_deform_geometry(
                iso_lit, config, center_x=cxi, bg_luminance=bgl * gain
            )
            feats.append(g_lit["feature_vector"])
            labels.append(0)

            # Synthetic realistic isolated deformations (positives)
            sw_mag = float(rng.uniform(14.0, 25.0))
            swollen = _warp_width(iso, cxi, 95, 255, sw_mag, sw_mag)
            g_sw = extract_deform_geometry(swollen, config, center_x=cxi, bg_luminance=bgl)
            feats.append(g_sw["feature_vector"])
            labels.append(1)

            pn_mag = float(rng.uniform(-22.0, -14.0))
            pinched = _warp_width(iso, cxi, 125, 225, pn_mag, pn_mag)
            g_pn = extract_deform_geometry(pinched, config, center_x=cxi, bg_luminance=bgl)
            feats.append(g_pn["feature_vector"])
            labels.append(1)

            asym_mag = float(rng.uniform(16.0, 26.0))
            asym = _warp_width(iso, cxi, 100, 250, 0.0, asym_mag)
            g_as = extract_deform_geometry(asym, config, center_x=cxi, bg_luminance=bgl)
            feats.append(g_as["feature_vector"])
            labels.append(1)

            bent = iso.copy()
            bend_amp = float(rng.uniform(12.0, 20.0)) * (1.0 if rng.random() > 0.5 else -1.0)
            for y in range(95, 258):
                dx = int(round(bend_amp * np.sin(np.pi * (y - 95) / 163.0)))
                bent[y] = np.roll(iso[y], dx, axis=0)
            g_bn = extract_deform_geometry(bent, config, center_x=cxi, bg_luminance=bgl)
            feats.append(g_bn["feature_vector"])
            labels.append(1)

            wavy = iso.copy()
            wave_amp = float(rng.uniform(7.5, 12.0))
            for y in range(110, 250):
                dx = int(round(wave_amp * np.sin(3.0 * np.pi * (y - 110) / 140.0)))
                wavy[y] = np.roll(iso[y], dx, axis=0)
            g_wv = extract_deform_geometry(wavy, config, center_x=cxi, bg_luminance=bgl)
            feats.append(g_wv["feature_vector"])
            labels.append(1)

            neck_mis = iso.copy()
            neck_shift = int(rng.choice([-18, -16, 16, 18]))
            neck_mis[:72, :] = np.roll(iso[:72, :], neck_shift, axis=1)
            g_nm = extract_deform_geometry(neck_mis, config, center_x=cxi, bg_luminance=bgl)
            feats.append(g_nm["feature_vector"])
            labels.append(1)
        else:
            # Real deformed flips & slight lighting jitter (positives)
            flip_rgb = cv2.flip(rgb, 1)
            loc_f = localize_center_bottle(flip_rgb)
            g_f = extract_deform_geometry(
                flip_rgb, config, center_x=loc_f["cx"], bg_luminance=loc_f["bg_luminance"]
            )
            feats.append(g_f["feature_vector"])
            labels.append(1)

    return np.asarray(feats, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def main() -> None:
    data_dir = "data"
    config = InspectorConfig.from_yaml("src/bottle_inspector/config.yaml").deformed

    non_def_folders = [
        "Normal",
        "SideBottles",
        "2-OverFilled",
        "3-NoLabel",
        "4-NoLabelPrint",
        "5-LabelNotStraight",
        "6-CapMissing",
    ]
    seen_md5 = set()
    items: List[Tuple[str, int]] = []

    for folder in non_def_folders:
        fpath = os.path.join(data_dir, folder)
        for fn in sorted(os.listdir(fpath)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                p = os.path.join(fpath, fn)
                md5 = _file_md5(p)
                if md5 not in seen_md5:
                    seen_md5.add(md5)
                    items.append((p, 0))

    def_path = os.path.join(data_dir, "7-DeformedBottle")
    for fn in sorted(os.listdir(def_path)):
        if fn.lower().endswith((".jpg", ".jpeg", ".png")):
            p = os.path.join(def_path, fn)
            md5 = _file_md5(p)
            if md5 not in seen_md5:
                seen_md5.add(md5)
                items.append((p, 1))

    y_orig = np.array([lbl for _, lbl in items], dtype=np.int32)
    idx_all = np.arange(len(items))
    idx_train, idx_tmp = train_test_split(
        idx_all, test_size=0.30, random_state=42, stratify=y_orig
    )
    idx_val, idx_test = train_test_split(
        idx_tmp, test_size=0.50, random_state=42, stratify=y_orig[idx_tmp]
    )

    train_items = [items[i] for i in idx_train]
    val_items = [items[i] for i in idx_val]
    test_items = [items[i] for i in idx_test]

    X_train, y_train = _generate_split_samples(train_items, config, seed=101)
    X_val, y_val = _generate_split_samples(val_items, config, seed=202)
    X_test, y_test = _generate_split_samples(test_items, config, seed=303)

    candidates: Dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.5, max_iter=1500, random_state=42)),
            ]
        ),
        "rbf_svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(C=2.0, kernel="rbf", probability=True, random_state=42)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=160, max_depth=8, random_state=42
                    ),
                ),
            ]
        ),
    }

    best_name = ""
    best_model = None
    best_score = -1.0
    val_metrics = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        pred_v = pipe.predict(X_val)
        acc = float(accuracy_score(y_val, pred_v))
        f1 = float(f1_score(y_val, pred_v, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(y_val, pred_v, labels=[0, 1]).ravel()
        fpr = float(fp / max(1, fp + tn))
        val_metrics[name] = {
            "accuracy": acc,
            "f1": f1,
            "fpr": fpr,
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        }
        # Penalize false positives heavily to preserve clean normal conformity
        score = f1 - 0.5 * fpr
        if score > best_score:
            best_score = score
            best_name = name
            best_model = pipe

    assert best_model is not None
    t0 = time.perf_counter()
    pred_t = best_model.predict(X_test)
    inf_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(X_test))

    tn, fp, fn, tp = confusion_matrix(y_test, pred_t, labels=[0, 1]).ravel()
    test_summary = {
        "selected_model": best_name,
        "train_shape": list(X_train.shape),
        "val_shape": list(X_val.shape),
        "test_shape": list(X_test.shape),
        "val_candidates": val_metrics,
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, pred_t)),
            "precision": float(precision_score(y_test, pred_t, zero_division=0)),
            "recall": float(recall_score(y_test, pred_t, zero_division=0)),
            "f1": float(f1_score(y_test, pred_t, zero_division=0)),
            "fpr": float(fp / max(1, fp + tn)),
            "fnr": float(fn / max(1, fn + tp)),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "avg_inference_ms": round(inf_ms, 4),
        },
    }

    os.makedirs("src/bottle_inspector/artifacts", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    model_path = "src/bottle_inspector/artifacts/deformed_model.joblib"
    eval_path = "results/deform_detector_evaluation.json"
    joblib.dump(best_model, model_path)
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(test_summary, f, indent=2)

    print(json.dumps(test_summary, indent=2))


if __name__ == "__main__":
    main()
