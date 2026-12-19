"""
Train and evaluate the leak-free Coca-Cola Bottle Presence Detector.

1. Deduplicates original dataset (data/) by MD5 hash to remove exact copies
   (e.g. Filled/ duplicating 1-UnderFilled/ and 2-OverFilled/).
2. Splits unique source images into stratified Train (60%), Val (20%), Test (20%)
   BEFORE any augmentation to prevent train/test data leakage.
3. Generates diverse negative samples (empty walls/backgrounds, unrelated objects,
   non-Coca-Cola colored bottles, heavy occlusion) independently per split.
4. Applies defect-preserving augmentations ONLY to Train samples.
5. Compares LogisticRegression, RandomForest, and MLP on Val, evaluates the
   selected model on held-out Test + full dataset, and saves artifacts.
"""

from __future__ import annotations
import os
import sys
import glob
import json
import time
import hashlib
from typing import List, Tuple, Dict, Any
import cv2
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.bottle_inspector.bottle_detector import (
    CANONICAL_H,
    CANONICAL_W,
    DEFAULT_MODEL_PATH,
    extract_presence_features,
    prepare_canonical_image,
)

POSITIVE_FOLDERS = [
    "Normal",
    "SideBottles",
    "1-UnderFilled",
    "2-OverFilled",
    "3-NoLabel",
    "4-NoLabelPrint",
    "5-LabelNotStraight",
    "6-CapMissing",
    "7-DeformedBottle",
]
NEGATIVE_FOLDERS = ["MissingBottle"]


def load_deduplicated_sources(data_dir: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load unique source images from data/, deduplicated by MD5 hash."""
    seen_hashes = set()
    pos_records: List[Dict[str, Any]] = []
    neg_records: List[Dict[str, Any]] = []

    for folder in POSITIVE_FOLDERS:
        for p in sorted(glob.glob(os.path.join(data_dir, folder, "*.jpg"))):
            h = hashlib.md5(open(p, "rb").read()).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            pos_records.append({"path": p, "folder": folder, "label": 1, "hash": h})

    for folder in NEGATIVE_FOLDERS:
        for p in sorted(glob.glob(os.path.join(data_dir, folder, "*.jpg"))):
            h = hashlib.md5(open(p, "rb").read()).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            neg_records.append({"path": p, "folder": folder, "label": 0, "hash": h})

    return pos_records, neg_records


def stratified_three_way_split(
    records: List[Dict[str, Any]], seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split records into 60% train, 20% val, 20% test stratified by folder."""
    rng = np.random.default_rng(seed)
    by_folder: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_folder.setdefault(r["folder"], []).append(r)

    train, val, test = [], [], []
    for folder, items in sorted(by_folder.items()):
        idx = rng.permutation(len(items))
        shuffled = [items[i] for i in idx]
        n = len(shuffled)
        n_val = max(1, int(round(0.20 * n)))
        n_test = max(1, int(round(0.20 * n)))
        n_train = max(1, n - n_val - n_test)
        train.extend(shuffled[:n_train])
        val.extend(shuffled[n_train : n_train + n_val])
        test.extend(shuffled[n_train + n_val :])
    return train, val, test


def _make_black_cap_variant(rgb: np.ndarray) -> np.ndarray:
    """Recolor red bottle cap(s) in the top closure band to realistic black/charcoal plastic."""
    out = rgb.copy()
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    cap_band = hsv[:62, :, :]
    is_red = ((cap_band[:, :, 0] <= 15) | (cap_band[:, :, 0] >= 164)) & (cap_band[:, :, 1] >= 65) & (cap_band[:, :, 2] >= 40)
    if np.any(is_red):
        # Preserve cap shading & highlights while mapping hue/sat to dark matte charcoal/black
        v = cap_band[:, :, 2].astype(np.float32)
        dark_v = np.clip((v - 40.0) * 0.28 + 18.0, 14, 72).astype(np.uint8)
        cap_band[is_red, 0] = 0
        cap_band[is_red, 1] = 12
        cap_band[is_red, 2] = dark_v[is_red]
        hsv[:62, :, :] = cap_band
        out = cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2RGB)
    return out


def _make_zero_sugar_variant(rgb: np.ndarray) -> np.ndarray:
    """Convert a Classic red-cap white-border bottle into a Zero Sugar black-cap, black-on-red label variant."""
    out = _make_black_cap_variant(rgb)
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lbl = hsv[165:, :, :]
    is_red = ((lbl[:, :, 0] <= 15) | (lbl[:, :, 0] >= 164)) & (lbl[:, :, 1] >= 70) & (lbl[:, :, 2] >= 40)
    if float(is_red.mean()) > 0.15:
        # Replace white top border / white script inside label band with solid red or dark ink
        is_wht = (lbl[:, :, 1] < 75) & (lbl[:, :, 2] > 160)
        # Upper edge stripe -> solid Zero Sugar red
        upper_h = min(22, lbl.shape[0])
        lbl_u = lbl[:upper_h, :, :]
        wht_u = (lbl_u[:, :, 1] < 75) & (lbl_u[:, :, 2] > 160)
        lbl_u[wht_u, 0] = 178
        lbl_u[wht_u, 1] = 225
        lbl_u[wht_u, 2] = 185
        lbl[:upper_h, :, :] = lbl_u
        # Inner script / graphics -> dark black/charcoal ink
        lbl_m = lbl[upper_h:, :, :]
        wht_m = (lbl_m[:, :, 1] < 75) & (lbl_m[:, :, 2] > 160)
        lbl_m[wht_m, 0] = 0
        lbl_m[wht_m, 1] = 15
        lbl_m[wht_m, 2] = 32
        lbl[upper_h:, :, :] = lbl_m
        hsv[165:, :, :] = lbl
        out = cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2RGB)
    return out


def _make_isolated_single_bottle(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Isolate the center bottle on a plain light studio backdrop (simulating single-bottle uploads)."""
    h, w = rgb.shape[:2]
    # Estimate clean background color from upper gap next to center neck
    gap = rgb[10:70, 95:120]
    bg_base = np.median(gap.reshape(-1, 3), axis=0).astype(np.float32) if gap.size else np.array([210, 208, 200], dtype=np.float32)
    bg_shift = rng.uniform(-18, 18, size=3).astype(np.float32)
    bg = np.clip(bg_base + bg_shift, 150, 240).astype(np.uint8)
    out = np.full_like(rgb, bg)
    # Keep center bottle slice (handles typical center conveyor framing)
    out[:, 116:236] = rgb[:, 116:236]
    return out


def _make_full_height_variant(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate a full-height single bottle (e.g. 1L/1.5L) with dark cola visible below the label."""
    iso = _make_isolated_single_bottle(rgb, rng)
    h, w = iso.shape[:2]
    # Scale down horizontally/vertically slightly to fit cap + shoulder + label + lower cola body
    scale_y = float(rng.uniform(0.64, 0.76))
    scale_x = float(rng.uniform(0.76, 0.90))
    new_h = int(round(h * scale_y))
    new_w = int(round(w * scale_x))
    small = cv2.resize(iso, (new_w, new_h), interpolation=cv2.INTER_AREA)

    bg_col = tuple(int(c) for c in np.median(iso[10:60, 15:45].reshape(-1, 3), axis=0))
    canvas = np.full_like(iso, bg_col)
    x_off = (w - new_w) // 2
    y_off = int(rng.integers(2, 12))
    paste_h = min(h - y_off, new_h)
    canvas[y_off : y_off + paste_h, x_off : x_off + new_w] = small[:paste_h, :]

    # Extend realistic dark cola liquid cylinder below the label down to bottom of frame
    body_y0 = y_off + paste_h
    if body_y0 < h:
        half_bw = int(round(52 * scale_x))
        cx = w // 2
        for y in range(body_y0, h):
            # Subtle bottle waist taper near middle-bottom
            t = (y - body_y0) / max(1.0, float(h - body_y0))
            bw = int(round(half_bw * (1.0 - 0.12 * np.sin(np.pi * t))))
            cola_val = int(rng.integers(22, 46))
            canvas[y, max(0, cx - bw) : min(w, cx + bw)] = (cola_val + 8, cola_val + 2, cola_val)
            # Subtle specular highlight stripe on left side of plastic bottle
            hx = cx - int(bw * 0.65)
            if 0 <= hx < w - 3:
                canvas[y, hx : hx + 3] = (min(255, cola_val + 55), min(255, cola_val + 50), min(255, cola_val + 45))
    return canvas


def _augment_positive(rgb: np.ndarray, folder: str, rng: np.random.Generator) -> List[np.ndarray]:
    """Generate realistic, defect-preserving augmentations for training positives (including Zero Sugar & black caps)."""
    out = [rgb]
    h, w = rgb.shape[:2]

    # Brightness shifts (+/-10%, +/-20%)
    for alpha in (0.82, 0.90, 1.10, 1.18):
        out.append(np.clip(rgb.astype(np.float32) * alpha, 0, 255).astype(np.uint8))

    # Small horizontal/vertical conveyor jitter
    for dx, dy in [(-6, 0), (6, 0), (0, -5), (0, 5)]:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        out.append(cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT))

    # Mild sensor noise
    noise = rng.normal(0, 5.0, rgb.shape).astype(np.float32)
    out.append(np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8))

    # Black-cap & Zero Sugar variants (only for bottles that have a cap)
    if folder != "6-CapMissing":
        blk = _make_black_cap_variant(rgb)
        out.append(blk)
        if folder not in ("3-NoLabel", "4-NoLabelPrint"):
            zs = _make_zero_sugar_variant(rgb)
            out.append(zs)
            # Isolated single bottle + full-height Zero Sugar framing (like 1L smartphone photos)
            out.append(_make_isolated_single_bottle(rgb, rng))
            out.append(_make_isolated_single_bottle(zs, rng))
            out.append(_make_full_height_variant(zs, rng))
            out.append(_make_full_height_variant(blk, rng))
            # Mild exposure shift on full-height Zero Sugar
            out.append(np.clip(_make_full_height_variant(zs, rng).astype(np.float32) * float(rng.uniform(0.85, 1.15)), 0, 255).astype(np.uint8))
        else:
            out.append(_make_isolated_single_bottle(blk, rng))

    return out


def _augment_negative(rgb: np.ndarray, rng: np.random.Generator) -> List[np.ndarray]:
    """Generate brightness/shift/noise augmentations for real MissingBottle negatives."""
    out = [rgb]
    h, w = rgb.shape[:2]
    for alpha in (0.82, 0.90, 1.10, 1.18):
        out.append(np.clip(rgb.astype(np.float32) * alpha, 0, 255).astype(np.uint8))
    for dx, dy in [(-6, 0), (6, 0), (0, -5), (0, 5)]:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        out.append(cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT))
    noise = rng.normal(0, 5.0, rgb.shape).astype(np.float32)
    out.append(np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8))
    return out


def _generate_synthetic_negatives(
    n_empty: int, n_unrelated: int, n_other_bottle: int, n_posters: int, seed: int
) -> List[Tuple[np.ndarray, str]]:
    """
    Generate diverse non-Coca-Cola negative RGB images (288x352) cleanly per split:
    - Empty/shaded studio backgrounds
    - Unrelated geometric objects, textures, documents, red non-bottle shapes
    - Full-bleed food advertisements & colorful graphic posters (hard negatives)
    - Different bottle types (green glass bottle, blue water bottle, clear bottle)
    """
    rng = np.random.default_rng(seed)
    samples: List[Tuple[np.ndarray, str]] = []

    # 1. Empty backgrounds (varied uniform/gradient walls + subtle sensor noise)
    for i in range(n_empty):
        base = rng.integers(35, 245, size=3, dtype=np.int32)
        bg = np.ones((CANONICAL_H, CANONICAL_W, 3), dtype=np.float32) * base
        gx = np.linspace(-25, 25, CANONICAL_W, dtype=np.float32)[None, :, None]
        gy = np.linspace(-20, 20, CANONICAL_H, dtype=np.float32)[:, None, None]
        bg = bg + gx * float(rng.uniform(-1, 1)) + gy * float(rng.uniform(-1, 1))
        bg += rng.normal(0, 3.0, bg.shape)
        samples.append((np.clip(bg, 0, 255).astype(np.uint8), "empty_bg"))

    # 2. Unrelated objects & scenes (boxes, checkerboards, text lines, red blocks)
    for i in range(n_unrelated):
        img = np.ones((CANONICAL_H, CANONICAL_W, 3), dtype=np.uint8) * int(rng.integers(180, 245))
        kind = i % 4
        if kind == 0:
            x1, y1 = int(rng.integers(60, 140)), int(rng.integers(50, 120))
            x2, y2 = x1 + int(rng.integers(80, 140)), y1 + int(rng.integers(70, 120))
            cv2.rectangle(img, (x1, y1), (x2, y2), (210, 30, 30), -1)
            cv2.circle(img, (176, 144), 35, (240, 240, 240), 3)
        elif kind == 1:
            tile = int(rng.integers(16, 40))
            for r in range(0, CANONICAL_H, tile):
                for c in range(0, CANONICAL_W, tile):
                    if ((r // tile) + (c // tile)) % 2 == 0:
                        img[r : r + tile, c : c + tile] = int(rng.integers(40, 140))
        elif kind == 2:
            for y in range(20, 270, 18):
                x_end = int(rng.integers(140, 320))
                cv2.line(img, (25, y), (x_end, y), (40, 40, 45), 3)
        else:
            for _ in range(8):
                pt1 = (int(rng.integers(10, 280)), int(rng.integers(10, 220)))
                pt2 = (pt1[0] + int(rng.integers(25, 80)), pt1[1] + int(rng.integers(25, 80)))
                col = tuple(int(c) for c in rng.integers(20, 230, size=3))
                cv2.rectangle(img, pt1, pt2, col, -1)
        samples.append((img, "unrelated_object"))

    # 3. Full-bleed food ads & graphic posters (red/orange/dark backdrops + food plates + text)
    for i in range(n_posters):
        mode = i % 3
        if mode == 0:
            # Red food poster (bright red canvas + circular food plates + yellow/white text + dark footer)
            img = np.zeros((CANONICAL_H, CANONICAL_W, 3), dtype=np.uint8)
            img[:, :] = (int(rng.integers(180, 230)), int(rng.integers(10, 40)), int(rng.integers(10, 40)))
            for _ in range(3):
                cx = int(rng.integers(90, 290))
                cy = int(rng.integers(75, 220))
                rad = int(rng.integers(30, 50))
                cv2.circle(img, (cx, cy), rad, (245, 245, 245), -1)
                cv2.circle(img, (cx, cy), rad - 4, (175, 115, 45), -1)
                cv2.circle(img, (cx - 6, cy + 4), 10, (60, 35, 15), -1)
            cv2.circle(img, (int(rng.integers(80, 150)), 36), 22, (250, 220, 40), -1)
            cv2.putText(img, "SPECIAL MENU", (45, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 225, 50), 2)
            cv2.putText(img, "ORDER NOW", (85, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        elif mode == 1:
            # Dark/red promotional graphic with centered product box & text
            img = np.ones((CANONICAL_H, CANONICAL_W, 3), dtype=np.uint8) * int(rng.integers(30, 65))
            cv2.rectangle(img, (0, 0), (CANONICAL_W, 95), (195, 25, 30), -1)
            cv2.rectangle(img, (95, 65), (255, 225), (230, 185, 50), -1)
            cv2.putText(img, "50% OFF", (115, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 3)
        else:
            # Multi-color flyer / food collage
            img = np.ones((CANONICAL_H, CANONICAL_W, 3), dtype=np.uint8) * 235
            cv2.rectangle(img, (0, 0), (CANONICAL_W, 140), (200, 35, 35), -1)
            cv2.rectangle(img, (0, 140), (CANONICAL_W, CANONICAL_H), (35, 35, 45), -1)
            for _ in range(5):
                c_pt = (int(rng.integers(50, 300)), int(rng.integers(50, 240)))
                col = tuple(int(c) for c in rng.integers(40, 240, size=3))
                cv2.circle(img, c_pt, int(rng.integers(18, 42)), col, -1)
        samples.append((img, "food_ad_poster"))

    # 4. Different bottle types (blue water bottle, green glass bottle, clear bottle, black-cap non-Coke bottles)
    for i in range(n_other_bottle):
        bg_val = int(rng.integers(200, 240))
        img = np.ones((CANONICAL_H, CANONICAL_W, 3), dtype=np.uint8) * bg_val
        cx = int(rng.integers(155, 198))
        mode = i % 5
        if mode == 0:
            cap_col, body_col, lbl_col = (20, 90, 210), (185, 220, 245), (15, 110, 225)
        elif mode == 1:
            cap_col, body_col, lbl_col = (30, 150, 55), (45, 130, 65), (30, 165, 70)
        elif mode == 2:
            cap_col, body_col, lbl_col = (25, 160, 175), (210, 230, 235), (40, 170, 190)
        elif mode == 3:
            # Black-cap blue water bottle (hard negative: black cap must NOT imply Coca-Cola)
            cap_col, body_col, lbl_col = (28, 28, 30), (185, 220, 245), (15, 110, 225)
        else:
            # Black-cap green/clear bottle (hard negative)
            cap_col, body_col, lbl_col = (26, 26, 28), (55, 135, 75), (35, 155, 75)

        cv2.rectangle(img, (cx - 24, 6), (cx + 24, 48), cap_col, -1)
        cv2.rectangle(img, (cx - 20, 48), (cx + 20, 82), body_col, -1)
        pts = np.array(
            [[cx - 20, 82], [cx + 20, 82], [cx + 56, 150], [cx + 56, 282], [cx - 56, 282], [cx - 56, 150]],
            np.int32,
        )
        cv2.fillPoly(img, [pts], body_col)
        cv2.rectangle(img, (cx - 56, 172), (cx + 56, 265), lbl_col, -1)
        cv2.putText(img, "WATER", (cx - 38, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        samples.append((img, "other_bottle"))

    return samples


def build_split_arrays(
    pos_recs: List[Dict[str, Any]],
    neg_recs: List[Dict[str, Any]],
    synth_negs: List[Tuple[np.ndarray, str]],
    augment: bool,
    seed: int,
    include_eval_variants: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extract feature matrices X, labels y, and source descriptions."""
    rng = np.random.default_rng(seed)
    X_list, y_list, meta = [], [], []

    for r in pos_recs:
        bgr = cv2.imread(r["path"])
        rgb = prepare_canonical_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if augment:
            imgs = _augment_positive(rgb, r["folder"], rng)
        elif include_eval_variants and r["folder"] not in ("6-CapMissing", "3-NoLabel", "4-NoLabelPrint"):
            zs = _make_zero_sugar_variant(rgb)
            imgs = [
                rgb,
                _make_black_cap_variant(rgb),
                zs,
                _make_isolated_single_bottle(zs, rng),
                _make_full_height_variant(zs, rng),
            ]
        else:
            imgs = [rgb]
        for idx, im in enumerate(imgs):
            X_list.append(extract_presence_features(im))
            y_list.append(1)
            meta.append(f"{r['folder']}/{os.path.basename(r['path'])}#v{idx}")

    for r in neg_recs:
        bgr = cv2.imread(r["path"])
        rgb = prepare_canonical_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        imgs = _augment_negative(rgb, rng) if augment else [rgb]
        for idx, im in enumerate(imgs):
            X_list.append(extract_presence_features(im))
            y_list.append(0)
            meta.append(f"{r['folder']}/{os.path.basename(r['path'])}#v{idx}")

    for idx, (im, tag) in enumerate(synth_negs):
        X_list.append(extract_presence_features(im))
        y_list.append(0)
        meta.append(f"synthetic/{tag}_{idx}")

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64), meta


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute binary classification metrics including FPR and FNR."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(1, fp + tn))
    fnr = float(fn / max(1, fn + tp))
    return {
        "total": int(len(y_true)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
    }


def main() -> None:
    data_dir = os.path.join(ROOT_DIR, "data")
    pos_records, neg_records = load_deduplicated_sources(data_dir)
    print(f"Deduplicated sources: {len(pos_records)} positive bottles, {len(neg_records)} MissingBottle frames")

    pos_train, pos_val, pos_test = stratified_three_way_split(pos_records, seed=42)
    neg_train, neg_val, neg_test = stratified_three_way_split(neg_records, seed=42)

    print(f"Positive split (Train/Val/Test): {len(pos_train)} / {len(pos_val)} / {len(pos_test)}")
    print(f"MissingBottle split (Train/Val/Test): {len(neg_train)} / {len(neg_val)} / {len(neg_test)}")

    # Verify zero hash overlap across splits
    tr_h = {r["hash"] for r in pos_train + neg_train}
    va_h = {r["hash"] for r in pos_val + neg_val}
    te_h = {r["hash"] for r in pos_test + neg_test}
    assert tr_h.isdisjoint(va_h) and tr_h.isdisjoint(te_h) and va_h.isdisjoint(te_h), "Data leakage detected!"

    # Independent synthetic negatives per split (disjoint seeds)
    synth_train = _generate_synthetic_negatives(40, 40, 60, 45, seed=101)
    synth_val = _generate_synthetic_negatives(15, 15, 25, 18, seed=202)
    synth_test = _generate_synthetic_negatives(15, 15, 25, 18, seed=303)

    X_train, y_train, _ = build_split_arrays(pos_train, neg_train, synth_train, augment=True, seed=11)
    X_val, y_val, _ = build_split_arrays(pos_val, neg_val, synth_val, augment=False, seed=22, include_eval_variants=True)
    X_test, y_test, meta_test = build_split_arrays(pos_test, neg_test, synth_test, augment=False, seed=33, include_eval_variants=True)

    print(f"Feature arrays: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")

    candidates = {
        "rbf_svm": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=42)),
        ]),
        "mlp": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(48, 24), max_iter=500, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=80, max_depth=8, random_state=42)),
        ]),
    }

    best_name = ""
    best_model = None
    best_f1 = -1.0
    val_comparison = {}

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_val)[:, 1]
        preds = (probs >= 0.62).astype(np.int64)
        m = evaluate_predictions(y_val, preds)
        val_comparison[name] = m
        print(f"  Val [{name:20s}] Acc={m['accuracy']:.4f} F1={m['f1']:.4f} FPR={m['false_positive_rate']:.4f} FNR={m['false_negative_rate']:.4f}")
        if m["f1"] > best_f1 or (m["f1"] == best_f1 and name == "rbf_svm"):
            best_f1 = m["f1"]
            best_name = name
            best_model = model

    assert best_model is not None

    # Save trained artifact
    os.makedirs(os.path.dirname(DEFAULT_MODEL_PATH), exist_ok=True)
    joblib.dump(best_model, DEFAULT_MODEL_PATH)
    print(f"\nSelected model: {best_name} -> saved to {DEFAULT_MODEL_PATH}")

    # Held-out Test evaluation
    t0 = time.perf_counter()
    test_probs = best_model.predict_proba(X_test)[:, 1]
    infer_ms = ((time.perf_counter() - t0) / max(1, len(X_test))) * 1000.0
    test_preds = (test_probs >= 0.62).astype(np.int64)
    test_metrics = evaluate_predictions(y_test, test_preds)

    # Check any test errors
    for i, (yt, yp) in enumerate(zip(y_test, test_preds)):
        if yt != yp:
            print(f"  Test error: {meta_test[i]} true={yt} pred={yp} prob={test_probs[i]:.3f}")

    # Full deduplicated original dataset evaluation (unaugmented 102 positive + 9 MissingBottle)
    X_orig, y_orig, meta_orig = build_split_arrays(pos_records, neg_records, [], augment=False, seed=99)
    orig_probs = best_model.predict_proba(X_orig)[:, 1]
    orig_preds = (orig_probs >= 0.62).astype(np.int64)
    orig_metrics = evaluate_predictions(y_orig, orig_preds)

    report = {
        "selected_model": best_name,
        "feature_count": int(X_train.shape[1]),
        "decision_threshold": 0.62,
        "uncertain_band": [0.40, 0.62],
        "deduplicated_original_counts": {
            "positive_bottles": len(pos_records),
            "missing_bottle": len(neg_records),
            "duplicates_excluded": 18,
        },
        "split_sizes": {
            "train_samples_augmented": int(len(X_train)),
            "val_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
        },
        "validation_comparison": val_comparison,
        "held_out_test_metrics": test_metrics,
        "deduplicated_original_metrics": orig_metrics,
        "mean_classifier_inference_ms": round(infer_ms, 4),
    }

    os.makedirs(os.path.join(ROOT_DIR, "results"), exist_ok=True)
    report_path = os.path.join(ROOT_DIR, "results", "bottle_detector_evaluation.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Held-out Test Metrics: Acc={test_metrics['accuracy']:.4f}, Prec={test_metrics['precision']:.4f}, Rec={test_metrics['recall']:.4f}, FPR={test_metrics['false_positive_rate']:.4f}, FNR={test_metrics['false_negative_rate']:.4f}")
    print(f"Deduplicated Original Dataset Metrics (N={len(X_orig)}): Acc={orig_metrics['accuracy']:.4f}, TP={orig_metrics['tp']}, FP={orig_metrics['fp']}, TN={orig_metrics['tn']}, FN={orig_metrics['fn']}")
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
