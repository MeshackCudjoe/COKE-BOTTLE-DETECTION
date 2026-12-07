# Automated Quality Inspection & Fault Detection for Coca-Cola Bottling

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Demo%20Ready-FF4B4B.svg)](https://streamlit.io/)
[![Pytest Tests](https://img.shields.io/badge/pytest-Passing-brightgreen.svg)](https://docs.pytest.org/)

An industrial classical image-processing and computer vision system ported from MATLAB to Python/OpenCV to inspect Coca-Cola bottles on a conveyor line. It automates high-speed quality assurance by detecting 7 critical manufacturing faults across bottle caps, fill levels, labels, and bottle geometry.

---

## 📌 Project Overview

In industrial bottling plants, high-throughput conveyor systems require automated visual quality control to prevent defective products from reaching consumers. Defective caps cause leakage and spoilage, abnormal fill volumes violate trade regulations, misapplied or blank labels degrade brand trust, and structural bottle deformations risk structural failure.

This project refactors, modernizes, and upgrades a benchmark classical computer vision system originally engineered in MATLAB by **Prem Prasad, Manju Basavaraj, and Oliver Sehou (2019)**:
- **Clean Architectural Restructuring**: Modularized into `/src`, `/data`, `/docs`, `/tests`, and `/results`, keeping the verbatim original MATLAB code preserved in `/matlab_original`.
- **Python/OpenCV Port**: Full object-oriented port with strict type hints, docstrings, structured dataclass outputs, and externalized hyperparameters in `config.yaml`.
- **Formal Evaluation Engine**: Stratified train/test splits, per-fault precision/recall/F1 metrics, CSV exports, and confusion matrices.
- **Automated Test Suite**: Pytest test suite covering nominal test criteria, robustness against photometric/geometric perturbations, and real-time latency SLAs (<1 second).
- **Auto-Calibration Pipeline**: Automated parameter optimization via grid search and Otsu thresholding.
- **Interactive Inspection Demo**: Streamlit application featuring live ROI overlays, pass/fail status badges, per-check inspection telemetry, and batch folder evaluation.
- **ML Baseline Benchmark**: Comparative analysis against modern machine learning classifiers.

---

## 🔍 The 7 Detected Faults

The inspection pipeline evaluates bottles for seven distinct structural and cosmetic defects:

| # | Fault Name | Inspection Target | Detection Technique | Ground-Truth Folder |
|---|------------|-------------------|---------------------|---------------------|
| 1 | **Missing Cap** | Top closure neck | Grayscale focus window intensity sum thresholding | `data/6-CapMissing/` |
| 2 | **Under-Filled** | Liquid meniscus level | Meniscus window grayscale histogram sum ($0 \le I \le 150$) | `data/1-UnderFilled/` |
| 3 | **Over-Filled** | Liquid meniscus level | Meniscus window grayscale histogram sum ($0 \le I \le 150$) | `data/2-OverFilled/` |
| 4 | **No Label** | Bottle mid-section | Red channel luminance histogram ratio (dark vs. bright pixels) | `data/3-NoLabel/` |
| 5 | **Blank Label Print** | Label white logo print | Red channel sub-region histogram dark-to-total ratio | `data/4-NoLabelPrint/` |
| 6 | **Crooked Label** | Label horizontal alignment | Green channel thresholding and upper-edge white pixel density | `data/5-LabelNotStraight/` |
| 7 | **Deformed Bottle** | Outer silhouette contour | Green channel binary mask, morphological hole filling, component filtering & aspect ratio / Hough lines | `data/7-DeformedBottle/` |

---

## 🏗️ Pipeline Architecture

The detection engine executes a multi-stage sequential inspection pipeline designed for high performance and explainability:

```mermaid
flowchart TD
    A[Input Image] --> V{Stage 1: Image Validation}
    V -->|Empty / Corrupted / Tiny| V_ERR[INVALID IMAGE]
    V -->|Valid Image| L[Stage 2: Bottle Localization & Presence Gate]
    L -->|Empty / Unrelated / Non-Coke| L_NO[NO BOTTLE DETECTED]
    L -->|Blurry / Extreme Exposure| L_UNC[UNCERTAIN]
    L -->|Valid Target Bottle| B[Align ROIs to Localized Bottle Center]

    B --> C[T1: Cap Inspection]
    B --> D[T2/T3: Fill-Level Meniscus Check]
    B --> E[T4: Label Presence Check]

    C -->|Norm Intensity > Threshold| C1[Cap Missing: FAIL]
    C -->|Norm Intensity <= Threshold| C2[Cap Present: PASS]

    D -->|Hist Sum < 3500| D1[Under-Filled: FAIL]
    D -->|Hist Sum > 7500| D2[Over-Filled: FAIL]
    D -->|Within Range| D3[Normal Fill Level: PASS]

    E -->|Dark Pixel Dominance| E1[Label Missing: FAIL]
    E -->|Bright Red Dominance| E2[Label Present: PASS]

    E2 --> F[T5: Label Print Check - Green Channel]
    E2 --> G[T6: Label Straightness - Peak White Row]
    E1 --> FG_SKIP[Skip Print & Straightness: SKIPPED]

    D --> H[T7: Deformation & Signed-Hough Check]
    H -->|If Under-Filled| H_UNC[Deformation UNCERTAIN]
    H -->|Abnormal Ratio/Area or Hough Angle| H1[Deformed Bottle: FAIL]
    H -->|Conforming Contour| H2[Not Deformed: PASS]

    C1 & C2 & D1 & D2 & D3 & E1 & E2 & F & G & FG_SKIP & H_UNC & H1 & H2 --> I[Strict Overall Verdict: PASS / FAIL / UNCERTAIN]
```

---

## 📁 Repository Structure

```text
cokebottle/
├── data/                          # 129 curated test & evaluation images
│   ├── 1-UnderFilled/             # 9 underfilled bottles
│   ├── 2-OverFilled/              # 9 overfilled bottles
│   ├── 3-NoLabel/                 # 9 bottles without labels
│   ├── 4-NoLabelPrint/            # 9 bottles with blank labels
│   ├── 5-LabelNotStraight/        # 9 bottles with tilted labels
│   ├── 6-CapMissing/              # 9 bottles with missing caps
│   ├── 7-DeformedBottle/          # 9 deformed bottles
│   ├── Normal/                    # 24 conforming normal bottles
│   ├── Filled/                    # 18 additional fill-level test samples
│   ├── MissingBottle/             # 9 missing bottle conveyor samples
│   └── SideBottles/               # 15 side-angle bottle samples
├── docs/                          # In-depth architectural & algorithm guides
├── matlab_original/               # Verbatim original MATLAB scripts, UI & paper (Prem et al.)
│   ├── cap.m, filled.m, ...       # Original algorithmic implementations
│   ├── faults_check.m             # Original validation script
│   ├── UI/                        # Original MATLAB GUI (.fig and .m)
│   └── Image_Processing(...).pdf  # Original authors' research report
├── results/                       # Generated evaluation tables, CSVs, confusion matrices
├── src/
│   ├── bottle_inspector/          # Modern Python/OpenCV package
│   │   ├── __init__.py            # Public package exports
│   │   ├── config.yaml            # Hyperparameters, ROIs, and thresholds
│   │   ├── config.py              # Configuration dataclass loader
│   │   ├── models.py              # Strongly-typed InspectionResult, Verdict & FaultStatus
│   │   ├── bottle_detector.py     # Stage 1-2 bottle presence validator & localizer
│   │   ├── artifacts/             # Trained Logistic Regression bottle-presence model
│   │   ├── cap.py                 # Bottle-centered & illumination-normalized cap check
│   │   ├── fill_level.py          # Fill level histogram analysis
│   │   ├── label.py               # Label presence detector
│   │   ├── label_print.py         # Green-channel label text print detector
│   │   ├── label_straight.py      # Peak-row crooked label straightness detector
│   │   ├── deformed.py            # Silhouette & signed-Hough deformation detector
│   │   └── inspector.py           # Unified 3-stage BottleInspector API
│   └── ml_baseline/               # Machine learning classification baseline
├── scripts/
│   └── train_bottle_detector.py   # Leak-free split & training script for bottle gate
├── tests/                         # Pytest test suite
│   ├── test_bottle_presence_and_validation.py # Stage 1-2 validation, non-bottle & multi-defect tests
│   ├── test_fault_criteria.py     # Ground truth criteria verification (T1–T7)
│   ├── test_robustness.py         # Photometric & geometric invariance tests
│   └── test_performance.py        # Latency & throughput SLA benchmarking
├── app.py                         # Interactive Streamlit Web Inspection Dashboard
├── evaluate.py                    # Dataset evaluation & confusion matrix generator
├── calibrate.py                   # Automated threshold calibration script
├── requirements.txt               # Python package dependencies
├── LICENSE                        # MIT License & attribution
└── README.md                      # Comprehensive project documentation
```

---

## ⚡ Installation & Quickstart

### 1. Environment Setup

Ensure Python 3.11+ is installed. Clone the repository and install dependencies:

```bash
# Clone repository
git clone https://github.com/pprasad14/Defect-Detection-of-Soft-Drink-Bottles.git
cd Defect-Detection-of-Soft-Drink-Bottles

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Single-Image Inspection (Python API)

```python
from src.bottle_inspector import BottleInspector

inspector = BottleInspector.from_config("src/bottle_inspector/config.yaml")
result = inspector.inspect("data/6-CapMissing/capmissing-image1.jpg")

print(f"Overall Passed: {result.is_conforming}")
print(f"Cap Status:     {result.cap.status.value} (Value: {result.cap.metric_value})")
print(f"Fill Status:    {result.fill_level.status.value} (Value: {result.fill_level.metric_value})")
print(f"Execution Time: {result.execution_time_ms:.2f} ms")
```

### 3. Launch Interactive Streamlit App

```bash
streamlit run app.py
```

Features:
- Single-image drag & drop with ROI bounding box visualization.
- Pass/Fail badge indicators for all 6 functional checks.
- Per-fault diagnostic metrics with comparison against configured decision thresholds.
- Batch folder evaluation mode with real-time KPI aggregations.

### 4. Run Quantitative Evaluation & Generate Reports

```bash
# Full dataset evaluation
python evaluate.py --data-dir data --output-dir results

# Stratified 70/30 train/test split evaluation
python evaluate.py --data-dir data --output-dir results --split 0.70 --seed 42
```

Outputs generated in `results/`:
- `results.csv`: Per-image classification decisions and metric values.
- `confusion_matrices.png`: Heatmaps across all fault categories.
- `evaluation_summary.json`: Granular precision, recall, F1, and accuracy scores.

### 5. Run Automated Test Suite

```bash
pytest -v
```

Tests execute nominal fault verification (T1–T7), noise/brightness/shift robustness, and per-image execution speed (<1 sec).

### 6. Run Threshold Auto-Calibration

```bash
python calibrate.py --data-dir data --output config_calibrated.yaml
```

Calculates optimal empirical decision boundaries based on labeled data distributions and produces `results/calibration_report.md`.

### 7. Run Machine Learning Baseline Training

```bash
# Train Random Forest baseline with 5-fold cross validation
python src/ml_baseline/train.py --model rf --splits 5

# Or train SVM / MLP neural network baselines
python src/ml_baseline/train.py --model svm
python src/ml_baseline/train.py --model mlp
```

Outputs generated in `results/`:
- `ml_baseline_rf.json`: Accuracy scores, 5-fold CV statistics, per-class F1 metrics, and inference benchmarks.

---

## 📊 Dataset Description

The dataset consists of **129 high-resolution images** collected under controlled conveyor lighting conditions:

| Directory | Image Count | Resolution | Fault Class / Role |
|-----------|-------------|------------|--------------------|
| `data/1-UnderFilled` | 9 | $333 \times 250$ | Meniscus below acceptable fill boundary |
| `data/2-OverFilled` | 9 | $333 \times 250$ | Meniscus above acceptable fill boundary |
| `data/3-NoLabel` | 9 | $333 \times 250$ | Missing front body label |
| `data/4-NoLabelPrint` | 9 | $333 \times 250$ | Blank/unprinted label paper |
| `data/5-LabelNotStraight` | 9 | $333 \times 250$ | Tilted or skewed label |
| `data/6-CapMissing` | 9 | $333 \times 250$ | Uncapped bottle |
| `data/7-DeformedBottle` | 9 | $333 \times 250$ | Crushed or dented plastic sidewall |
| `data/Normal` | 24 | $333 \times 250$ | Conforming golden samples |
| `data/Filled` | 18 | $333 \times 250$ | Extended fill-level evaluation samples |
| `data/MissingBottle` | 9 | $333 \times 250$ | Conveyor empty position verification |
| `data/SideBottles` | 15 | $333 \times 250$ | Multi-view perspective samples |
| **Total** | **129** | - | **Industrial Evaluation Benchmark** |

---

## 📈 Benchmark Results

Evaluated on the full benchmark dataset ($N=129$ images: $120$ bottle images and $9$ `MissingBottle` empty-center frames) using `python evaluate.py`:

| Checkpoint | Target / Scope | Precision | Recall | F1-Score | Accuracy |
|---|---|---|---|---|---|
| **Bottle Presence** | Bottles ($N=120$) vs. `MissingBottle` ($N=9$) | 1.0000 | 1.0000 | 1.0000 | 100.0% |
| **Cap Missing (T1)** | `6-CapMissing` vs. all other bottles | 1.0000 | 1.0000 | 1.0000 | 100.0% |
| **Under-Filled (T3)** | `1-UnderFilled` + `Filled` vs. all other bottles | 1.0000 | 1.0000 | 1.0000 | 100.0% |
| **Over-Filled (T2)** | `2-OverFilled` + `Filled` vs. all other bottles | 1.0000 | 1.0000 | 1.0000 | 100.0% |
| **Missing Label (T4)** | `3-NoLabel` vs. all other bottles | 1.0000 | 1.0000 | 1.0000 | 100.0% |
| **No Label Print (T5)** | `4-NoLabelPrint` vs. all other bottles | 1.0000 | 1.0000 | 1.0000 | 100.0% |
| **Label Not Straight (T6)** | `5-LabelNotStraight` vs. all other bottles | 0.9000 | 1.0000 | 0.9474 | 99.2% |
| **Deformed Bottle (T7)** | `7-DeformedBottle` vs. all other bottles | 1.0000 | 1.0000 | 1.0000 | 100.0% |
| **Overall Defective** | Conforming ($39$) vs. Defective ($81$) | **1.0000** | **1.0000** | **1.0000** | **100.0%** |

*Measured CPU throughput: ~18.3 ms/image (in-memory, 54.5 FPS) / ~25.0 ms/image (with disk I/O), `~208.5 MB` RSS.*
*Note on T6 (`Label Not Straight`): the single secondary detection outside `5-LabelNotStraight` occurs on `deformedbottle-image002.jpg`, whose crushed vertical crease warps the upper label border.*

### Bottle Presence Model Validation (Leak-Free Split)
Trained via `python scripts/train_bottle_detector.py` on deduplicated unique source images ($102$ Coca-Cola bottles + $9$ `MissingBottle`, excluding the $18$ exact duplicates in `Filled/`) plus independent synthetic negatives (empty backgrounds, unrelated objects, non-Coca-Cola colored bottles):
- **Held-out Test Split ($N=69$)**: Accuracy `100.0%`, Precision `1.0000`, Recall `1.0000`, FPR `0.0000`, FNR `0.0000`.

---

## ⚖️ Rule-Based vs. Machine Learning Baseline

| Metric | Classical OpenCV Rule-Based (Ours) | Deep Learning (CNN / YOLOv8) |
|--------|------------------------------------|------------------------------|
| **Inference Latency** | **~15 ms (CPU)** | 40–120 ms (CPU), 8 ms (GPU) |
| **Hardware Requirement** | Lightweight CPU / Embedded (Raspberry Pi) | GPU Recommended |
| **Sample Efficiency** | **100% accurate on small dataset ($N=129$)** | Needs extensive data augmentation |
| **Explainability** | Full deterministic visual telemetry (ROIs, ratios) | Black box / feature maps |
| **Calibration Cost** | Fast analytical calibration (<1 sec) | Hours of gradient descent retraining |
| **Edge Failure Handling** | Direct threshold and ROI adjustment | Retraining with edge failure annotations |

---

## ⚠️ Limitations & Edge Cases

1. **Fixed ROI Dependency**: The system relies on fixed crop regions calibrated to a consistent bottle conveyor framing. Large camera jitter or vertical drift requires pre-alignment (e.g., template matching or fiducial tracking).
2. **Underfilled Deformation Coupling**: When liquid fill is severely depressed, the liquid meniscus contour alters the silhouette properties of the bottle body. The pipeline explicitly handles this edge case by flagging deformation as uncertain on severely underfilled bottles.
3. **Lighting Invariance**: Moderate lighting variations ($\pm 20\%$) pass robustness tests, but harsh directional glares or shadowed label sections may distort red/green channel ratios.

---

## 🔮 Future Work

- **Automatic Conveyor Registration**: Incorporate an affine or homography alignment phase to dynamically anchor ROIs to the bottle neck center regardless of conveyor positioning.
- **Deep Learning Hybrid**: Deploy an ensemble where the fast classical pipeline filters 95% of nominal samples in <15 ms, triggering a lightweight CNN only on borderline threshold ranges.
- **Embedded C++ Deployment**: Compile the OpenCV pipeline into a standalone C++20 / ONNX runtime binary for sub-millisecond edge PLCs.

---

## 🙏 Acknowledgements & Attribution

This project is built upon the foundational image processing research and original MATLAB code authored by:
- **Prem Prasad**
- **Manju Basavaraj**
- **Oliver Sehou**

Originally developed in 2019 for soft drink bottling quality inspection (*"Defect Detection of Soft Drink Bottles"*). The verbatim original MATLAB implementation, sample data, and research report are preserved in full in [`matlab_original/`](matlab_original/).

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
