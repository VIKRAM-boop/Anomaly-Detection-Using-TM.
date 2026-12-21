# Observations (i)–(vi): Phase 7 test

Criteria fixed in `PHASE7_PROTOCOL.md` (addendum) before any outer result. Unit: held-out family (seed-averaged). Wilcoxon signed-rank over families, two-sided, descriptive. β = 5%, unrestricted size unless stated. Differences in points (×100) for recall and F1 of unknowns, raw for F1/J.

## Summary

| obs. | statement | verdict | CICIDS2017 |
|---|---|---|---|
| (i) | TM banks competitive with conventional classifiers on unknown detection (matched Boolean) | **not supported** | no |
| (ii) | conventional classifiers better at known-attack classification | **dataset-dependent** | holds |
| (iii) | Boolean representation contributes to the differences | **dataset-dependent** | holds |
| (iv) | two-stage effectiveness depends on dataset and family | **not supported** | -55.9 pts, families +0/−6 |
| (v) | score saturation and rejection mechanisms influence open-set detection | **dataset-dependent** | holds |
| (vi) | TM models offer meaningful performance–compactness trade-offs | **not supported** | no |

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

