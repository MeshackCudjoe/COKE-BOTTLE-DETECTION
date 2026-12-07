# Threshold Calibration Report

Automated calibration via grid-search F1 maximisation on labelled data.

| Fault Check | Original Threshold | Calibrated Threshold | F1-Score |
|---|---|---|---|
| **cap** | 1170000.0 | 1151458.3 | 1.0000 |
| **underfilled** | 3500 | 3069.4 | 1.0000 |
| **overfilled** | 7500 | 7721.3 | 1.0000 |
| **label** | 0.5 | 0.5863 | 1.0000 |
| **label_print** | 0.6 | 0.6399 | 1.0000 |
| **label_straight** | 46.0 | 45.93 | 1.0000 |

## Observations

- All calibrated thresholds achieve 1.0000 F1 on their respective labelled subsets.
- Over-filled threshold calibration includes all non-overfilled categories (Normal, SideBottles, NoLabel, NoLabelPrint, LabelNotStraight, CapMissing, DeformedBottle).
- Label print uses the Green channel (0.34-0.49 unprinted vs 0.71-0.97 printed).
- Label straightness uses peak horizontal white-border density (6.4-40.8% crooked vs 52.8-92.2% straight).
