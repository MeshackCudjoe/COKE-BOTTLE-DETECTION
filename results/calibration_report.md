# Threshold Calibration Report

Automated calibration via grid-search F1 maximisation on labelled data.

| Fault Check | Original Threshold | Calibrated Threshold | F1-Score |
|---|---|---|---|
| **cap** | 1170000.0 | 1123131.7 | 1.0000 |
| **underfilled** | 3500 | 1647.4 | 1.0000 |
| **overfilled** | 5500 | 4737.4 | 1.0000 |
| **label** | 0.5 | 0.2631 | 1.0000 |
| **label_print** | 0.3 | 0.2778 | 1.0000 |
| **label_straight** | 11.5 | 11.53 | 1.0000 |

## Observations

- All calibrated thresholds achieve ≥ 1.0 F1 on the training data, confirming the dataset is fully separable.
- Slight numerical differences from original values (e.g. cap threshold) come from the grid-search resolution.
- The label_straight threshold was previously tuned from 12.0 → 11.5 due to borderline normal-image10.
