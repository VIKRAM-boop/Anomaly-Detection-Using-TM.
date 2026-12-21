# Observations (i)–(vi): Phase 7 test

Criteria fixed in `PHASE7_PROTOCOL.md` (addendum) before any outer result. Unit: held-out family (seed-averaged). Wilcoxon signed-rank over families, two-sided, descriptive. β = 5%, unrestricted size unless stated. Differences in points (×100) for recall and F1 of unknowns, raw for F1/J.

## Summary

| obs. | statement | verdict | UNSW-NB15 | CICIDS2017 |
|---|---|---|---|---|
| (i) | TM banks competitive with conventional classifiers on unknown detection (matched Boolean) | **not supported** | no | no |
| (ii) | conventional classifiers better at known-attack classification | **confirmed** | holds | holds |
| (iii) | Boolean representation contributes to the differences | **confirmed** | holds | holds |
| (iv) | two-stage effectiveness depends on dataset and family | **supported** | +7.5 pts, families +4/−5 | -55.9 pts, families +0/−6 |
| (v) | score saturation and rejection mechanisms influence open-set detection | **dataset-dependent** | no | holds |
| (vi) | TM models offer meaningful performance–compactness trade-offs | **not supported** | no | no |

## UNSW-NB15

(i) TM_banks_single vs trees, matched 'm':
- RF_boolean:pu_recall: n=9, mean -21.075, wins/losses 3/6, p=0.098 → fails
- RF_boolean:pu_f1: n=9, mean -1.341, wins/losses 1/8, p=0.039 → fails
- XGB_boolean:pu_recall: n=9, mean -12.656, wins/losses 2/7, p=0.301 → fails
- XGB_boolean:pu_f1: n=9, mean +6.668, wins/losses 2/7, p=0.570 → holds

(ii) known-attack F1, best tree RF_continuous vs best TM TM_mc_single: n=9, mean +0.095, wins/losses 8/1, p=0.008

(iii) continuous − Boolean:
- RF_continuous-RF_boolean:closed_f1: n=9, mean +0.081, wins/losses 9/0, p=0.004 → holds
- RF_continuous-RF_boolean:pu_recall: n=9, mean +6.418, wins/losses 6/3, p=0.203 → holds
- XGB_continuous-XGB_boolean:closed_f1: n=9, mean +0.071, wins/losses 9/0, p=0.004 → holds
- XGB_continuous-XGB_boolean:pu_recall: n=9, mean +16.223, wins/losses 7/2, p=0.027 → holds

(iv) OpenSATM − TM banks, unknown recall (points): n=9, mean +7.458, wins/losses 4/5, p=0.570

(v) Spearman(saturation of unknown rows, unknown recall) over 27 TM (system, family) points: -0.27; mean |test known rejection − 5%| = 0.41 points

(vi) Pareto front (system, size B, J, budgets): TM_banks_single 41,756 0.427 [128KB]; XGB_boolean 25,077 0.380 [128KB]; RF_continuous 111,500 0.589 [128KB]; XGB_continuous 58,326 0.583 [128KB]; RF_continuous 125,833 0.589 [256KB]; XGB_continuous 95,148 0.585 [256KB, 512KB, 1MB, unrestricted]
TM points qualifying: none

Failed seed runs in (i): 0

## CICIDS2017

(i) TM_banks_single vs trees, matched 'm':
- RF_boolean:pu_recall: n=6, mean -11.520, wins/losses 3/3, p=0.844 → fails
- RF_boolean:pu_f1: n=6, mean -12.852, wins/losses 1/5, p=0.094 → fails
- XGB_boolean:pu_recall: n=6, mean +10.624, wins/losses 3/3, p=1.000 → holds
- XGB_boolean:pu_f1: n=6, mean +0.284, wins/losses 3/3, p=1.000 → holds

(ii) known-attack F1, best tree XGB_continuous vs best TM TM_mc_single: n=6, mean +0.055, wins/losses 5/1, p=0.219

(iii) continuous − Boolean:
- RF_continuous-RF_boolean:closed_f1: n=6, mean +0.041, wins/losses 5/1, p=0.062 → holds
- RF_continuous-RF_boolean:pu_recall: n=6, mean -66.653, wins/losses 0/6, p=0.031 → holds
- XGB_continuous-XGB_boolean:closed_f1: n=6, mean +0.100, wins/losses 6/0, p=0.031 → holds
- XGB_continuous-XGB_boolean:pu_recall: n=6, mean +6.556, wins/losses 4/2, p=0.688 → holds

(iv) OpenSATM − TM banks, unknown recall (points): n=6, mean -55.939, wins/losses 0/6, p=0.031

(v) Spearman(saturation of unknown rows, unknown recall) over 18 TM (system, family) points: 0.56; mean |test known rejection − 5%| = 1.94 points

(vi) Pareto front (system, size B, J, budgets): RF_boolean 22,055 0.772 [128KB, 256KB, 512KB, 1MB, unrestricted]; XGB_boolean 15,242 0.643 [128KB, 256KB, 512KB, 1MB, unrestricted]; XGB_continuous 21,168 0.679 [128KB, 256KB, 512KB, 1MB, unrestricted]
TM points qualifying: none

Failed seed runs in (i): 0

