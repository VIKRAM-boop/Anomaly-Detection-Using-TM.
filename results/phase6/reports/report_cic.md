# Phase 6 report: CICIDS2017

Five seeds (7, 42, 99, 1234, 2024); strict size budgets (largest inner-fold pipeline must fit; refitted outer pipeline verified for every seed, fallback in the fixed inner ranking, else infeasible). Inner pair runs: 15.

Refitted outer encoders (bytes, compact; boolean encodings verified identical to the stored test arrays): Bot: bool 968 B / cont 104 B, BruteForce: bool 964 B / cont 104 B, DDoS: bool 972 B / cont 104 B, DoS: bool 960 B / cont 104 B, PortScan: bool 1012 B / cont 104 B, WebAttack: bool 972 B / cont 104 B.

## Outer test, 1% validation-held-out budget (family average, mean ± sd over 5 seeds)

| system | budget | unk. rec % | unk. prec % | atk F1 | known rej % | Normal FA % | AUROC | AUPRC | pipeline KB (mean / max) | folds feasible | folds with fallback (configs rejected at refit) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TM | 128KB | 28.6 ± 4.6 | 15.9 ± 0.5 | 0.831 ± 0.008 | 1.7 ± 0.4 | 1.1 ± 0.1 | 0.806 ± 0.062 | 0.259 ± 0.011 | 54 / 94 | 6/6 | 0 (0) |
| TM | 256KB | 28.6 ± 4.6 | 15.9 ± 0.5 | 0.831 ± 0.008 | 1.7 ± 0.4 | 1.1 ± 0.1 | 0.806 ± 0.062 | 0.259 ± 0.011 | 54 / 94 | 6/6 | 0 (0) |
| TM | 512KB | 28.6 ± 4.6 | 15.9 ± 0.5 | 0.831 ± 0.008 | 1.7 ± 0.4 | 1.1 ± 0.1 | 0.806 ± 0.062 | 0.259 ± 0.011 | 54 / 94 | 6/6 | 1 (1) |
| TM | 1MB | 28.6 ± 4.6 | 15.9 ± 0.5 | 0.831 ± 0.009 | 1.7 ± 0.5 | 1.0 ± 0.1 | 0.807 ± 0.061 | 0.262 ± 0.012 | 134 / 564 | 6/6 | 0 (0) |
| TM | unrestricted | 28.6 ± 4.6 | 15.9 ± 0.5 | 0.831 ± 0.009 | 1.7 ± 0.5 | 1.0 ± 0.1 | 0.807 ± 0.061 | 0.262 ± 0.012 | 134 / 564 | 6/6 | 0 (0) |
| OpenSATM | 128KB | 7.5 ± 5.9 | 12.1 ± 2.8 | 0.679 ± 0.015 | 1.4 ± 0.2 | 1.3 ± 0.2 | 0.294 ± 0.024 | 0.134 ± 0.026 | 39 / 57 | 6/6 | 2 (4) |
| OpenSATM | 256KB | 0.7 ± 0.7 | 3.7 ± 2.0 | 0.691 ± 0.016 | 1.4 ± 0.2 | 1.3 ± 0.1 | 0.277 ± 0.033 | 0.099 ± 0.011 | 70 / 156 | 6/6 | 0 (0) |
| OpenSATM | 512KB | 2.6 ± 3.3 | 3.8 ± 2.0 | 0.641 ± 0.017 | 1.3 ± 0.3 | 1.8 ± 0.2 | 0.392 ± 0.031 | 0.100 ± 0.011 | 148 / 510 | 6/6 | 0 (0) |
| OpenSATM | 1MB | 2.6 ± 3.3 | 3.8 ± 2.0 | 0.641 ± 0.017 | 1.3 ± 0.3 | 1.8 ± 0.2 | 0.392 ± 0.031 | 0.100 ± 0.011 | 148 / 510 | 6/6 | 0 (0) |
| OpenSATM | unrestricted | 4.0 ± 3.9 | 3.7 ± 2.0 | 0.636 ± 0.019 | 1.5 ± 0.2 | 1.9 ± 0.2 | 0.380 ± 0.036 | 0.100 ± 0.011 | 309 / 1524 | 6/6 | 0 (0) |
| RF | 128KB | 37.9 ± 10.9 | 28.8 ± 7.0 | 0.834 ± 0.006 | 1.4 ± 0.1 | 0.5 ± 0.1 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| RF | 256KB | 37.9 ± 10.9 | 28.8 ± 7.0 | 0.834 ± 0.006 | 1.4 ± 0.1 | 0.5 ± 0.1 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| RF | 512KB | 37.9 ± 10.9 | 28.8 ± 7.0 | 0.834 ± 0.006 | 1.4 ± 0.1 | 0.5 ± 0.1 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| RF | 1MB | 37.9 ± 10.9 | 28.8 ± 7.0 | 0.834 ± 0.006 | 1.4 ± 0.1 | 0.5 ± 0.1 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| RF | unrestricted | 37.9 ± 10.9 | 28.8 ± 7.0 | 0.834 ± 0.006 | 1.4 ± 0.1 | 0.5 ± 0.1 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| XGBoost | 128KB | 25.0 ± 5.1 | 15.1 ± 0.6 | 0.816 ± 0.008 | 2.2 ± 0.3 | 1.6 ± 0.0 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |
| XGBoost | 256KB | 25.0 ± 5.1 | 15.1 ± 0.6 | 0.816 ± 0.008 | 2.2 ± 0.3 | 1.6 ± 0.0 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |
| XGBoost | 512KB | 25.0 ± 5.1 | 15.1 ± 0.6 | 0.816 ± 0.008 | 2.2 ± 0.3 | 1.6 ± 0.0 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |
| XGBoost | 1MB | 25.0 ± 5.1 | 15.1 ± 0.6 | 0.816 ± 0.008 | 2.2 ± 0.3 | 1.6 ± 0.0 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |
| XGBoost | unrestricted | 25.0 ± 5.1 | 15.1 ± 0.6 | 0.816 ± 0.008 | 2.2 ± 0.3 | 1.6 ± 0.0 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |

## Outer test, 5% validation-held-out budget (family average, mean ± sd over 5 seeds)

| system | budget | unk. rec % | unk. prec % | atk F1 | known rej % | Normal FA % | AUROC | AUPRC | pipeline KB (mean / max) | folds feasible | folds with fallback (configs rejected at refit) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TM | 128KB | 60.3 ± 8.0 | 22.1 ± 3.5 | 0.777 ± 0.009 | 4.5 ± 0.7 | 3.0 ± 0.3 | 0.806 ± 0.062 | 0.259 ± 0.011 | 54 / 94 | 6/6 | 0 (0) |
| TM | 256KB | 60.3 ± 8.0 | 22.1 ± 3.5 | 0.777 ± 0.009 | 4.5 ± 0.7 | 3.0 ± 0.3 | 0.806 ± 0.062 | 0.259 ± 0.011 | 54 / 94 | 6/6 | 0 (0) |
| TM | 512KB | 60.3 ± 8.0 | 22.1 ± 3.5 | 0.777 ± 0.009 | 4.5 ± 0.7 | 3.0 ± 0.3 | 0.806 ± 0.062 | 0.259 ± 0.011 | 54 / 94 | 6/6 | 1 (1) |
| TM | 1MB | 60.3 ± 8.0 | 22.1 ± 3.5 | 0.777 ± 0.010 | 4.4 ± 0.7 | 2.9 ± 0.3 | 0.807 ± 0.061 | 0.262 ± 0.012 | 134 / 564 | 6/6 | 0 (0) |
| TM | unrestricted | 60.3 ± 8.0 | 22.1 ± 3.5 | 0.777 ± 0.010 | 4.4 ± 0.7 | 2.9 ± 0.3 | 0.807 ± 0.061 | 0.262 ± 0.012 | 134 / 564 | 6/6 | 0 (0) |
| OpenSATM | 128KB | 9.8 ± 5.3 | 11.2 ± 2.6 | 0.615 ± 0.040 | 3.7 ± 0.5 | 1.3 ± 0.2 | 0.294 ± 0.024 | 0.134 ± 0.026 | 39 / 57 | 6/6 | 2 (4) |
| OpenSATM | 256KB | 1.6 ± 1.0 | 4.2 ± 2.3 | 0.628 ± 0.017 | 3.7 ± 0.6 | 1.3 ± 0.1 | 0.277 ± 0.033 | 0.099 ± 0.011 | 70 / 156 | 6/6 | 0 (0) |
| OpenSATM | 512KB | 3.5 ± 3.6 | 4.3 ± 2.3 | 0.595 ± 0.018 | 3.0 ± 0.6 | 1.8 ± 0.2 | 0.392 ± 0.031 | 0.100 ± 0.011 | 148 / 510 | 6/6 | 0 (0) |
| OpenSATM | 1MB | 3.5 ± 3.6 | 4.3 ± 2.3 | 0.595 ± 0.018 | 3.0 ± 0.6 | 1.8 ± 0.2 | 0.392 ± 0.031 | 0.100 ± 0.011 | 148 / 510 | 6/6 | 0 (0) |
| OpenSATM | unrestricted | 4.9 ± 4.2 | 4.3 ± 2.3 | 0.591 ± 0.019 | 3.2 ± 0.5 | 1.9 ± 0.2 | 0.380 ± 0.036 | 0.100 ± 0.011 | 309 / 1524 | 6/6 | 0 (0) |
| RF | 128KB | 87.6 ± 6.5 | 29.2 ± 1.7 | 0.728 ± 0.009 | 6.4 ± 0.6 | 2.2 ± 0.6 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| RF | 256KB | 87.6 ± 6.5 | 29.2 ± 1.7 | 0.728 ± 0.009 | 6.4 ± 0.6 | 2.2 ± 0.6 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| RF | 512KB | 87.6 ± 6.5 | 29.2 ± 1.7 | 0.728 ± 0.009 | 6.4 ± 0.6 | 2.2 ± 0.6 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| RF | 1MB | 87.6 ± 6.5 | 29.2 ± 1.7 | 0.728 ± 0.009 | 6.4 ± 0.6 | 2.2 ± 0.6 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| RF | unrestricted | 87.6 ± 6.5 | 29.2 ± 1.7 | 0.728 ± 0.009 | 6.4 ± 0.6 | 2.2 ± 0.6 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| XGBoost | 128KB | 57.0 ± 4.7 | 25.4 ± 1.9 | 0.810 ± 0.009 | 6.1 ± 0.3 | 3.9 ± 0.2 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |
| XGBoost | 256KB | 57.0 ± 4.7 | 25.4 ± 1.9 | 0.810 ± 0.009 | 6.1 ± 0.3 | 3.9 ± 0.2 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |
| XGBoost | 512KB | 57.0 ± 4.7 | 25.4 ± 1.9 | 0.810 ± 0.009 | 6.1 ± 0.3 | 3.9 ± 0.2 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |
| XGBoost | 1MB | 57.0 ± 4.7 | 25.4 ± 1.9 | 0.810 ± 0.009 | 6.1 ± 0.3 | 3.9 ± 0.2 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |
| XGBoost | unrestricted | 57.0 ± 4.7 | 25.4 ± 1.9 | 0.810 ± 0.009 | 6.1 ± 0.3 | 3.9 ± 0.2 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |

## Outer test, 10% validation-held-out budget (family average, mean ± sd over 5 seeds)

| system | budget | unk. rec % | unk. prec % | atk F1 | known rej % | Normal FA % | AUROC | AUPRC | pipeline KB (mean / max) | folds feasible | folds with fallback (configs rejected at refit) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TM | 128KB | 63.1 ± 8.3 | 19.0 ± 4.3 | 0.762 ± 0.014 | 6.6 ± 1.4 | 5.1 ± 1.2 | 0.806 ± 0.062 | 0.259 ± 0.011 | 54 / 94 | 6/6 | 0 (0) |
| TM | 256KB | 63.1 ± 8.3 | 19.0 ± 4.3 | 0.762 ± 0.014 | 6.6 ± 1.4 | 5.1 ± 1.2 | 0.806 ± 0.062 | 0.259 ± 0.011 | 54 / 94 | 6/6 | 0 (0) |
| TM | 512KB | 63.1 ± 8.3 | 19.0 ± 4.3 | 0.762 ± 0.014 | 6.6 ± 1.4 | 5.1 ± 1.2 | 0.806 ± 0.062 | 0.259 ± 0.011 | 54 / 94 | 6/6 | 1 (1) |
| TM | 1MB | 63.1 ± 8.3 | 18.7 ± 4.2 | 0.763 ± 0.015 | 6.8 ± 1.2 | 5.3 ± 0.8 | 0.807 ± 0.061 | 0.262 ± 0.012 | 134 / 564 | 6/6 | 0 (0) |
| TM | unrestricted | 63.1 ± 8.3 | 18.7 ± 4.2 | 0.763 ± 0.015 | 6.8 ± 1.2 | 5.3 ± 0.8 | 0.807 ± 0.061 | 0.262 ± 0.012 | 134 / 564 | 6/6 | 0 (0) |
| OpenSATM | 128KB | 11.1 ± 5.3 | 11.1 ± 2.8 | 0.525 ± 0.045 | 6.1 ± 0.6 | 1.3 ± 0.2 | 0.294 ± 0.024 | 0.134 ± 0.026 | 39 / 57 | 6/6 | 2 (4) |
| OpenSATM | 256KB | 2.6 ± 1.5 | 4.7 ± 2.5 | 0.532 ± 0.012 | 6.3 ± 1.0 | 1.3 ± 0.1 | 0.277 ± 0.033 | 0.099 ± 0.011 | 70 / 156 | 6/6 | 0 (0) |
| OpenSATM | 512KB | 7.7 ± 3.7 | 4.7 ± 2.4 | 0.528 ± 0.014 | 5.2 ± 0.9 | 1.8 ± 0.2 | 0.392 ± 0.031 | 0.100 ± 0.011 | 148 / 510 | 6/6 | 0 (0) |
| OpenSATM | 1MB | 7.7 ± 3.7 | 4.7 ± 2.4 | 0.528 ± 0.014 | 5.2 ± 0.9 | 1.8 ± 0.2 | 0.392 ± 0.031 | 0.100 ± 0.011 | 148 / 510 | 6/6 | 0 (0) |
| OpenSATM | unrestricted | 6.0 ± 4.3 | 4.7 ± 2.4 | 0.522 ± 0.013 | 5.2 ± 0.9 | 1.9 ± 0.2 | 0.380 ± 0.036 | 0.100 ± 0.011 | 309 / 1524 | 6/6 | 0 (0) |
| RF | 128KB | 88.2 ± 6.7 | 27.6 ± 2.7 | 0.717 ± 0.007 | 8.8 ± 1.6 | 4.8 ± 2.1 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| RF | 256KB | 88.2 ± 6.7 | 27.6 ± 2.7 | 0.717 ± 0.007 | 8.8 ± 1.6 | 4.8 ± 2.1 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| RF | 512KB | 88.2 ± 6.7 | 27.6 ± 2.7 | 0.717 ± 0.007 | 8.8 ± 1.6 | 4.8 ± 2.1 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| RF | 1MB | 88.2 ± 6.7 | 27.6 ± 2.7 | 0.717 ± 0.007 | 8.8 ± 1.6 | 4.8 ± 2.1 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| RF | unrestricted | 88.2 ± 6.7 | 27.6 ± 2.7 | 0.717 ± 0.007 | 8.8 ± 1.6 | 4.8 ± 2.1 | 0.951 ± 0.026 | 0.353 ± 0.024 | 25 / 45 | 6/6 | 0 (0) |
| XGBoost | 128KB | 63.5 ± 6.3 | 26.3 ± 2.1 | 0.796 ± 0.012 | 8.9 ± 0.4 | 6.4 ± 0.4 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |
| XGBoost | 256KB | 63.5 ± 6.3 | 26.3 ± 2.1 | 0.796 ± 0.012 | 8.9 ± 0.4 | 6.4 ± 0.4 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |
| XGBoost | 512KB | 63.5 ± 6.3 | 26.3 ± 2.1 | 0.796 ± 0.012 | 8.9 ± 0.4 | 6.4 ± 0.4 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |
| XGBoost | 1MB | 63.5 ± 6.3 | 26.3 ± 2.1 | 0.796 ± 0.012 | 8.9 ± 0.4 | 6.4 ± 0.4 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |
| XGBoost | unrestricted | 63.5 ± 6.3 | 26.3 ± 2.1 | 0.796 ± 0.012 | 8.9 ± 0.4 | 6.4 ± 0.4 | 0.894 ± 0.013 | 0.239 ± 0.006 | 10 / 21 | 6/6 | 0 (0) |

## Budget enforcement per fold

| system | budget | fold | outcome | accepted rank | rejected configurations (rank: refit pipeline max KB) |
|---|---|---|---|---|---|
| TM | 512KB | PortScan | ok | 1 | 0: 564 |
| OpenSATM | 128KB | DDoS | ok | 2 | 0: 142; 1: 142 |
| OpenSATM | 128KB | DoS | ok | 2 | 0: 156; 1: 156 |

## Before and after the corrections (5% budget, family average)

v1: 3 seeds, eligibility on the MEAN inner pipeline, refits not checked. v2: 5 seeds, eligibility on the LARGEST inner pipeline, every refit checked with fallback.

| system | budget | v1 unk. rec % | v2 unk. rec % | v1 atk F1 | v2 atk F1 | v1 AUROC | v2 AUROC | v1 refit model KB max | v2 pipeline KB max | v1 within budget? | v2 within budget? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TM | 128KB | 64.5 | 60.3 | 0.776 | 0.777 | 0.812 | 0.806 | 86 | 94 | model only | yes |
| TM | 256KB | 64.5 | 60.3 | 0.776 | 0.777 | 0.812 | 0.806 | 86 | 94 | model only | yes |
| TM | 512KB | 64.5 | 60.3 | 0.774 | 0.777 | 0.811 | 0.806 | 562 | 94 | no | yes |
| TM | 1MB | 64.5 | 60.3 | 0.774 | 0.777 | 0.811 | 0.807 | 562 | 564 | model only | yes |
| TM | unrestricted | 64.5 | 60.3 | 0.774 | 0.777 | 0.811 | 0.807 | 562 | 564 | – | – |
| OpenSATM | 128KB | 2.1 | 9.8 | 0.621 | 0.615 | 0.292 | 0.294 | 155 | 57 | no | yes |
| OpenSATM | 256KB | 2.1 | 1.6 | 0.621 | 0.628 | 0.292 | 0.277 | 155 | 156 | model only | yes |
| OpenSATM | 512KB | 2.4 | 3.5 | 0.589 | 0.595 | 0.403 | 0.392 | 509 | 510 | model only | yes |
| OpenSATM | 1MB | 2.4 | 3.5 | 0.589 | 0.595 | 0.403 | 0.392 | 509 | 510 | model only | yes |
| OpenSATM | unrestricted | 4.9 | 4.9 | 0.586 | 0.591 | 0.382 | 0.380 | 1474 | 1524 | – | – |
| RF | 128KB | 86.1 | 87.6 | 0.725 | 0.728 | 0.944 | 0.951 | 44 | 45 | model only | yes |
| RF | 256KB | 86.1 | 87.6 | 0.725 | 0.728 | 0.944 | 0.951 | 44 | 45 | model only | yes |
| RF | 512KB | 86.1 | 87.6 | 0.725 | 0.728 | 0.944 | 0.951 | 44 | 45 | model only | yes |
| RF | 1MB | 86.1 | 87.6 | 0.725 | 0.728 | 0.944 | 0.951 | 44 | 45 | model only | yes |
| RF | unrestricted | 86.1 | 87.6 | 0.725 | 0.728 | 0.944 | 0.951 | 44 | 45 | – | – |
| XGBoost | 128KB | 56.1 | 57.0 | 0.816 | 0.810 | 0.886 | 0.894 | 21 | 21 | model only | yes |
| XGBoost | 256KB | 56.1 | 57.0 | 0.816 | 0.810 | 0.886 | 0.894 | 21 | 21 | model only | yes |
| XGBoost | 512KB | 56.1 | 57.0 | 0.816 | 0.810 | 0.886 | 0.894 | 21 | 21 | model only | yes |
| XGBoost | 1MB | 56.1 | 57.0 | 0.816 | 0.810 | 0.886 | 0.894 | 21 | 21 | model only | yes |
| XGBoost | unrestricted | 56.1 | 57.0 | 0.816 | 0.810 | 0.886 | 0.894 | 21 | 21 | – | – |

## Seed-wise results (5% budget, family average over the feasible folds)

| system | budget | metric | seed 7 | seed 42 | seed 99 | seed 1234 | seed 2024 |
|---|---|---|---|---|---|---|---|
| TM | 128KB | unk. rec % | 70.4 | 69.3 | 56.4 | 53.7 | 51.6 |
| TM | 128KB | unk. prec % | 18.6 | 28.2 | 18.9 | 21.9 | 22.7 |
| TM | 128KB | atk F1 | 0.770 | 0.779 | 0.766 | 0.780 | 0.791 |
| TM | 128KB | Normal FA % | 3.2 | 2.8 | 3.4 | 2.9 | 2.6 |
| TM | 128KB | AUROC | 0.823 | 0.892 | 0.753 | 0.721 | 0.843 |
| TM | 256KB | unk. rec % | 70.4 | 69.3 | 56.4 | 53.7 | 51.6 |
| TM | 256KB | unk. prec % | 18.6 | 28.2 | 18.9 | 21.9 | 22.7 |
| TM | 256KB | atk F1 | 0.770 | 0.779 | 0.766 | 0.780 | 0.791 |
| TM | 256KB | Normal FA % | 3.2 | 2.8 | 3.4 | 2.9 | 2.6 |
| TM | 256KB | AUROC | 0.823 | 0.892 | 0.753 | 0.721 | 0.843 |
| TM | 512KB | unk. rec % | 70.4 | 69.3 | 56.4 | 53.7 | 51.6 |
| TM | 512KB | unk. prec % | 18.6 | 28.2 | 18.9 | 21.9 | 22.7 |
| TM | 512KB | atk F1 | 0.770 | 0.779 | 0.766 | 0.780 | 0.791 |
| TM | 512KB | Normal FA % | 3.2 | 2.8 | 3.4 | 2.9 | 2.6 |
| TM | 512KB | AUROC | 0.823 | 0.892 | 0.753 | 0.721 | 0.843 |
| TM | 1MB | unk. rec % | 70.4 | 69.3 | 56.4 | 53.7 | 51.6 |
| TM | 1MB | unk. prec % | 18.9 | 28.5 | 18.8 | 21.8 | 22.7 |
| TM | 1MB | atk F1 | 0.765 | 0.779 | 0.771 | 0.779 | 0.794 |
| TM | 1MB | Normal FA % | 3.2 | 2.6 | 3.4 | 2.9 | 2.6 |
| TM | 1MB | AUROC | 0.823 | 0.890 | 0.757 | 0.721 | 0.844 |
| TM | unrestricted | unk. rec % | 70.4 | 69.3 | 56.4 | 53.7 | 51.6 |
| TM | unrestricted | unk. prec % | 18.9 | 28.5 | 18.8 | 21.8 | 22.7 |
| TM | unrestricted | atk F1 | 0.765 | 0.779 | 0.771 | 0.779 | 0.794 |
| TM | unrestricted | Normal FA % | 3.2 | 2.6 | 3.4 | 2.9 | 2.6 |
| TM | unrestricted | AUROC | 0.823 | 0.890 | 0.757 | 0.721 | 0.844 |
| OpenSATM | 128KB | unk. rec % | 1.9 | 7.8 | 13.2 | 17.4 | 8.4 |
| OpenSATM | 128KB | unk. prec % | 8.3 | 14.2 | 13.5 | 7.9 | 12.1 |
| OpenSATM | 128KB | atk F1 | 0.648 | 0.604 | 0.616 | 0.547 | 0.659 |
| OpenSATM | 128KB | Normal FA % | 0.9 | 1.3 | 1.3 | 1.3 | 1.6 |
| OpenSATM | 128KB | AUROC | 0.297 | 0.284 | 0.265 | 0.287 | 0.338 |
| OpenSATM | 256KB | unk. rec % | 3.0 | 2.1 | 0.1 | 1.2 | 1.7 |
| OpenSATM | 256KB | unk. prec % | 7.5 | 6.3 | 3.3 | 1.3 | 2.8 |
| OpenSATM | 256KB | atk F1 | 0.624 | 0.616 | 0.616 | 0.622 | 0.661 |
| OpenSATM | 256KB | Normal FA % | 1.2 | 1.5 | 1.3 | 1.3 | 1.4 |
| OpenSATM | 256KB | AUROC | 0.243 | 0.310 | 0.257 | 0.323 | 0.253 |
| OpenSATM | 512KB | unk. rec % | 3.4 | 1.6 | 0.1 | 2.1 | 10.5 |
| OpenSATM | 512KB | unk. prec % | 7.5 | 6.3 | 3.3 | 1.3 | 2.8 |
| OpenSATM | 512KB | atk F1 | 0.591 | 0.581 | 0.580 | 0.597 | 0.628 |
| OpenSATM | 512KB | Normal FA % | 1.9 | 1.9 | 1.9 | 1.4 | 1.9 |
| OpenSATM | 512KB | AUROC | 0.362 | 0.397 | 0.372 | 0.449 | 0.377 |
| OpenSATM | 1MB | unk. rec % | 3.4 | 1.6 | 0.1 | 2.1 | 10.5 |
| OpenSATM | 1MB | unk. prec % | 7.5 | 6.3 | 3.3 | 1.3 | 2.8 |
| OpenSATM | 1MB | atk F1 | 0.591 | 0.581 | 0.580 | 0.597 | 0.628 |
| OpenSATM | 1MB | Normal FA % | 1.9 | 1.9 | 1.9 | 1.4 | 1.9 |
| OpenSATM | 1MB | AUROC | 0.362 | 0.397 | 0.372 | 0.449 | 0.377 |
| OpenSATM | unrestricted | unk. rec % | 3.0 | 1.6 | 0.1 | 10.0 | 10.0 |
| OpenSATM | unrestricted | unk. prec % | 7.5 | 6.3 | 3.3 | 1.3 | 2.8 |
| OpenSATM | unrestricted | atk F1 | 0.589 | 0.570 | 0.573 | 0.598 | 0.624 |
| OpenSATM | unrestricted | Normal FA % | 1.8 | 2.1 | 1.8 | 1.5 | 2.1 |
| OpenSATM | unrestricted | AUROC | 0.362 | 0.337 | 0.377 | 0.446 | 0.376 |
| RF | 128KB | unk. rec % | 91.8 | 82.3 | 98.3 | 84.3 | 81.1 |
| RF | 128KB | unk. prec % | 29.7 | 25.8 | 30.5 | 30.4 | 29.5 |
| RF | 128KB | atk F1 | 0.736 | 0.713 | 0.731 | 0.724 | 0.737 |
| RF | 128KB | Normal FA % | 2.1 | 2.7 | 3.0 | 1.9 | 1.4 |
| RF | 128KB | AUROC | 0.971 | 0.901 | 0.972 | 0.961 | 0.953 |
| RF | 256KB | unk. rec % | 91.8 | 82.3 | 98.3 | 84.3 | 81.1 |
| RF | 256KB | unk. prec % | 29.7 | 25.8 | 30.5 | 30.4 | 29.5 |
| RF | 256KB | atk F1 | 0.736 | 0.713 | 0.731 | 0.724 | 0.737 |
| RF | 256KB | Normal FA % | 2.1 | 2.7 | 3.0 | 1.9 | 1.4 |
| RF | 256KB | AUROC | 0.971 | 0.901 | 0.972 | 0.961 | 0.953 |
| RF | 512KB | unk. rec % | 91.8 | 82.3 | 98.3 | 84.3 | 81.1 |
| RF | 512KB | unk. prec % | 29.7 | 25.8 | 30.5 | 30.4 | 29.5 |
| RF | 512KB | atk F1 | 0.736 | 0.713 | 0.731 | 0.724 | 0.737 |
| RF | 512KB | Normal FA % | 2.1 | 2.7 | 3.0 | 1.9 | 1.4 |
| RF | 512KB | AUROC | 0.971 | 0.901 | 0.972 | 0.961 | 0.953 |
| RF | 1MB | unk. rec % | 91.8 | 82.3 | 98.3 | 84.3 | 81.1 |
| RF | 1MB | unk. prec % | 29.7 | 25.8 | 30.5 | 30.4 | 29.5 |
| RF | 1MB | atk F1 | 0.736 | 0.713 | 0.731 | 0.724 | 0.737 |
| RF | 1MB | Normal FA % | 2.1 | 2.7 | 3.0 | 1.9 | 1.4 |
| RF | 1MB | AUROC | 0.971 | 0.901 | 0.972 | 0.961 | 0.953 |
| RF | unrestricted | unk. rec % | 91.8 | 82.3 | 98.3 | 84.3 | 81.1 |
| RF | unrestricted | unk. prec % | 29.7 | 25.8 | 30.5 | 30.4 | 29.5 |
| RF | unrestricted | atk F1 | 0.736 | 0.713 | 0.731 | 0.724 | 0.737 |
| RF | unrestricted | Normal FA % | 2.1 | 2.7 | 3.0 | 1.9 | 1.4 |
| RF | unrestricted | AUROC | 0.971 | 0.901 | 0.972 | 0.961 | 0.953 |
| XGBoost | 128KB | unk. rec % | 52.4 | 54.7 | 64.1 | 61.2 | 52.7 |
| XGBoost | 128KB | unk. prec % | 24.8 | 24.3 | 29.2 | 24.7 | 24.2 |
| XGBoost | 128KB | atk F1 | 0.823 | 0.814 | 0.800 | 0.811 | 0.803 |
| XGBoost | 128KB | Normal FA % | 4.0 | 4.2 | 3.6 | 3.8 | 3.7 |
| XGBoost | 128KB | AUROC | 0.875 | 0.884 | 0.900 | 0.899 | 0.912 |
| XGBoost | 256KB | unk. rec % | 52.4 | 54.7 | 64.1 | 61.2 | 52.7 |
| XGBoost | 256KB | unk. prec % | 24.8 | 24.3 | 29.2 | 24.7 | 24.2 |
| XGBoost | 256KB | atk F1 | 0.823 | 0.814 | 0.800 | 0.811 | 0.803 |
| XGBoost | 256KB | Normal FA % | 4.0 | 4.2 | 3.6 | 3.8 | 3.7 |
| XGBoost | 256KB | AUROC | 0.875 | 0.884 | 0.900 | 0.899 | 0.912 |
| XGBoost | 512KB | unk. rec % | 52.4 | 54.7 | 64.1 | 61.2 | 52.7 |
| XGBoost | 512KB | unk. prec % | 24.8 | 24.3 | 29.2 | 24.7 | 24.2 |
| XGBoost | 512KB | atk F1 | 0.823 | 0.814 | 0.800 | 0.811 | 0.803 |
| XGBoost | 512KB | Normal FA % | 4.0 | 4.2 | 3.6 | 3.8 | 3.7 |
| XGBoost | 512KB | AUROC | 0.875 | 0.884 | 0.900 | 0.899 | 0.912 |
| XGBoost | 1MB | unk. rec % | 52.4 | 54.7 | 64.1 | 61.2 | 52.7 |
| XGBoost | 1MB | unk. prec % | 24.8 | 24.3 | 29.2 | 24.7 | 24.2 |
| XGBoost | 1MB | atk F1 | 0.823 | 0.814 | 0.800 | 0.811 | 0.803 |
| XGBoost | 1MB | Normal FA % | 4.0 | 4.2 | 3.6 | 3.8 | 3.7 |
| XGBoost | 1MB | AUROC | 0.875 | 0.884 | 0.900 | 0.899 | 0.912 |
| XGBoost | unrestricted | unk. rec % | 52.4 | 54.7 | 64.1 | 61.2 | 52.7 |
| XGBoost | unrestricted | unk. prec % | 24.8 | 24.3 | 29.2 | 24.7 | 24.2 |
| XGBoost | unrestricted | atk F1 | 0.823 | 0.814 | 0.800 | 0.811 | 0.803 |
| XGBoost | unrestricted | Normal FA % | 4.0 | 4.2 | 3.6 | 3.8 | 3.7 |
| XGBoost | unrestricted | AUROC | 0.875 | 0.884 | 0.900 | 0.899 | 0.912 |

## Attack-family-wise results (5% budget, mean ± sd over 5 seeds)

**unk. rec %**

| system | budget | Bot | BruteForce | DDoS | DoS | PortScan | WebAttack |
|---|---|---|---|---|---|---|---|
| TM | 128KB | 32.2 ± 23.8 | 28.9 ± 32.3 | 9.1 ± 16.5 | 100.0 ± 0.1 | 100.0 ± 0.0 | 91.6 ± 14.3 |
| TM | 256KB | 32.2 ± 23.8 | 28.9 ± 32.3 | 9.1 ± 16.5 | 100.0 ± 0.1 | 100.0 ± 0.0 | 91.6 ± 14.3 |
| TM | 512KB | 32.2 ± 23.8 | 28.9 ± 32.3 | 9.1 ± 16.5 | 100.0 ± 0.1 | 100.0 ± 0.0 | 91.6 ± 14.3 |
| TM | 1MB | 32.2 ± 23.8 | 28.9 ± 32.3 | 9.1 ± 16.5 | 100.0 ± 0.1 | 100.0 ± 0.0 | 91.6 ± 14.3 |
| TM | unrestricted | 32.2 ± 23.8 | 28.9 ± 32.3 | 9.1 ± 16.5 | 100.0 ± 0.1 | 100.0 ± 0.0 | 91.6 ± 14.3 |
| OpenSATM | 128KB | 4.1 ± 3.3 | 0.1 ± 0.2 | 0.0 ± 0.0 | 53.8 ± 30.8 | 0.0 ± 0.0 | 0.5 ± 1.1 |
| OpenSATM | 256KB | 4.1 ± 3.3 | 0.1 ± 0.2 | 1.0 ± 2.0 | 3.9 ± 4.7 | 0.0 ± 0.0 | 0.5 ± 1.1 |
| OpenSATM | 512KB | 4.1 ± 3.3 | 0.1 ± 0.2 | 1.0 ± 2.0 | 3.9 ± 4.7 | 0.0 ± 0.0 | 12.1 ± 20.4 |
| OpenSATM | 1MB | 4.1 ± 3.3 | 0.1 ± 0.2 | 1.0 ± 2.0 | 3.9 ± 4.7 | 0.0 ± 0.0 | 12.1 ± 20.4 |
| OpenSATM | unrestricted | 4.1 ± 3.3 | 0.1 ± 0.2 | 1.0 ± 2.0 | 3.9 ± 4.7 | 0.0 ± 0.0 | 20.5 ± 25.2 |
| RF | 128KB | 43.6 ± 35.9 | 97.9 ± 1.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 83.9 ± 23.2 | 100.0 ± 0.0 |
| RF | 256KB | 43.6 ± 35.9 | 97.9 ± 1.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 83.9 ± 23.2 | 100.0 ± 0.0 |
| RF | 512KB | 43.6 ± 35.9 | 97.9 ± 1.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 83.9 ± 23.2 | 100.0 ± 0.0 |
| RF | 1MB | 43.6 ± 35.9 | 97.9 ± 1.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 83.9 ± 23.2 | 100.0 ± 0.0 |
| RF | unrestricted | 43.6 ± 35.9 | 97.9 ± 1.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 83.9 ± 23.2 | 100.0 ± 0.0 |
| XGBoost | 128KB | 11.5 ± 20.3 | 15.6 ± 5.3 | 18.3 ± 26.7 | 97.8 ± 0.8 | 100.0 ± 0.0 | 98.9 ± 1.3 |
| XGBoost | 256KB | 11.5 ± 20.3 | 15.6 ± 5.3 | 18.3 ± 26.7 | 97.8 ± 0.8 | 100.0 ± 0.0 | 98.9 ± 1.3 |
| XGBoost | 512KB | 11.5 ± 20.3 | 15.6 ± 5.3 | 18.3 ± 26.7 | 97.8 ± 0.8 | 100.0 ± 0.0 | 98.9 ± 1.3 |
| XGBoost | 1MB | 11.5 ± 20.3 | 15.6 ± 5.3 | 18.3 ± 26.7 | 97.8 ± 0.8 | 100.0 ± 0.0 | 98.9 ± 1.3 |
| XGBoost | unrestricted | 11.5 ± 20.3 | 15.6 ± 5.3 | 18.3 ± 26.7 | 97.8 ± 0.8 | 100.0 ± 0.0 | 98.9 ± 1.3 |

**atk F1**

| system | budget | Bot | BruteForce | DDoS | DoS | PortScan | WebAttack |
|---|---|---|---|---|---|---|---|
| TM | 128KB | 0.772 ± 0.006 | 0.687 ± 0.033 | 0.757 ± 0.018 | 0.787 ± 0.046 | 0.741 ± 0.011 | 0.919 ± 0.009 |
| TM | 256KB | 0.772 ± 0.006 | 0.687 ± 0.033 | 0.757 ± 0.018 | 0.787 ± 0.046 | 0.741 ± 0.011 | 0.919 ± 0.009 |
| TM | 512KB | 0.772 ± 0.006 | 0.687 ± 0.033 | 0.757 ± 0.018 | 0.787 ± 0.046 | 0.741 ± 0.011 | 0.919 ± 0.009 |
| TM | 1MB | 0.772 ± 0.006 | 0.687 ± 0.033 | 0.757 ± 0.018 | 0.787 ± 0.046 | 0.743 ± 0.017 | 0.919 ± 0.009 |
| TM | unrestricted | 0.772 ± 0.006 | 0.687 ± 0.033 | 0.757 ± 0.018 | 0.787 ± 0.046 | 0.743 ± 0.017 | 0.919 ± 0.009 |
| OpenSATM | 128KB | 0.688 ± 0.033 | 0.591 ± 0.071 | 0.596 ± 0.060 | 0.501 ± 0.139 | 0.558 ± 0.010 | 0.754 ± 0.028 |
| OpenSATM | 256KB | 0.688 ± 0.033 | 0.591 ± 0.071 | 0.656 ± 0.055 | 0.520 ± 0.036 | 0.558 ± 0.010 | 0.754 ± 0.028 |
| OpenSATM | 512KB | 0.688 ± 0.033 | 0.591 ± 0.071 | 0.656 ± 0.055 | 0.520 ± 0.036 | 0.558 ± 0.010 | 0.559 ± 0.013 |
| OpenSATM | 1MB | 0.688 ± 0.033 | 0.591 ± 0.071 | 0.656 ± 0.055 | 0.520 ± 0.036 | 0.558 ± 0.010 | 0.559 ± 0.013 |
| OpenSATM | unrestricted | 0.688 ± 0.033 | 0.591 ± 0.071 | 0.656 ± 0.055 | 0.520 ± 0.036 | 0.558 ± 0.010 | 0.533 ± 0.022 |
| RF | 128KB | 0.767 ± 0.061 | 0.714 ± 0.065 | 0.650 ± 0.005 | 0.670 ± 0.003 | 0.716 ± 0.005 | 0.854 ± 0.031 |
| RF | 256KB | 0.767 ± 0.061 | 0.714 ± 0.065 | 0.650 ± 0.005 | 0.670 ± 0.003 | 0.716 ± 0.005 | 0.854 ± 0.031 |
| RF | 512KB | 0.767 ± 0.061 | 0.714 ± 0.065 | 0.650 ± 0.005 | 0.670 ± 0.003 | 0.716 ± 0.005 | 0.854 ± 0.031 |
| RF | 1MB | 0.767 ± 0.061 | 0.714 ± 0.065 | 0.650 ± 0.005 | 0.670 ± 0.003 | 0.716 ± 0.005 | 0.854 ± 0.031 |
| RF | unrestricted | 0.767 ± 0.061 | 0.714 ± 0.065 | 0.650 ± 0.005 | 0.670 ± 0.003 | 0.716 ± 0.005 | 0.854 ± 0.031 |
| XGBoost | 128KB | 0.877 ± 0.040 | 0.765 ± 0.009 | 0.752 ± 0.011 | 0.773 ± 0.013 | 0.823 ± 0.005 | 0.871 ± 0.026 |
| XGBoost | 256KB | 0.877 ± 0.040 | 0.765 ± 0.009 | 0.752 ± 0.011 | 0.773 ± 0.013 | 0.823 ± 0.005 | 0.871 ± 0.026 |
| XGBoost | 512KB | 0.877 ± 0.040 | 0.765 ± 0.009 | 0.752 ± 0.011 | 0.773 ± 0.013 | 0.823 ± 0.005 | 0.871 ± 0.026 |
| XGBoost | 1MB | 0.877 ± 0.040 | 0.765 ± 0.009 | 0.752 ± 0.011 | 0.773 ± 0.013 | 0.823 ± 0.005 | 0.871 ± 0.026 |
| XGBoost | unrestricted | 0.877 ± 0.040 | 0.765 ± 0.009 | 0.752 ± 0.011 | 0.773 ± 0.013 | 0.823 ± 0.005 | 0.871 ± 0.026 |

**Normal FA %**

| system | budget | Bot | BruteForce | DDoS | DoS | PortScan | WebAttack |
|---|---|---|---|---|---|---|---|
| TM | 128KB | 1.5 ± 0.4 | 2.6 ± 0.6 | 2.3 ± 0.4 | 3.0 ± 1.1 | 6.4 ± 0.2 | 1.9 ± 0.7 |
| TM | 256KB | 1.5 ± 0.4 | 2.6 ± 0.6 | 2.3 ± 0.4 | 3.0 ± 1.1 | 6.4 ± 0.2 | 1.9 ± 0.7 |
| TM | 512KB | 1.5 ± 0.4 | 2.6 ± 0.6 | 2.3 ± 0.4 | 3.0 ± 1.1 | 6.4 ± 0.2 | 1.9 ± 0.7 |
| TM | 1MB | 1.5 ± 0.4 | 2.6 ± 0.6 | 2.3 ± 0.4 | 3.0 ± 1.1 | 6.3 ± 0.1 | 1.9 ± 0.7 |
| TM | unrestricted | 1.5 ± 0.4 | 2.6 ± 0.6 | 2.3 ± 0.4 | 3.0 ± 1.1 | 6.3 ± 0.1 | 1.9 ± 0.7 |
| OpenSATM | 128KB | 2.9 ± 0.5 | 0.0 ± 0.0 | 2.9 ± 1.0 | 2.1 ± 0.2 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| OpenSATM | 256KB | 2.9 ± 0.5 | 0.0 ± 0.0 | 1.4 ± 0.3 | 3.7 ± 0.5 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| OpenSATM | 512KB | 2.9 ± 0.5 | 0.0 ± 0.0 | 1.4 ± 0.3 | 3.7 ± 0.5 | 0.0 ± 0.0 | 2.8 ± 1.1 |
| OpenSATM | 1MB | 2.9 ± 0.5 | 0.0 ± 0.0 | 1.4 ± 0.3 | 3.7 ± 0.5 | 0.0 ± 0.0 | 2.8 ± 1.1 |
| OpenSATM | unrestricted | 2.9 ± 0.5 | 0.0 ± 0.0 | 1.4 ± 0.3 | 3.7 ± 0.5 | 0.0 ± 0.0 | 3.2 ± 0.9 |
| RF | 128KB | 2.3 ± 1.8 | 1.9 ± 1.2 | 1.5 ± 0.2 | 1.5 ± 0.1 | 1.4 ± 0.8 | 4.6 ± 2.5 |
| RF | 256KB | 2.3 ± 1.8 | 1.9 ± 1.2 | 1.5 ± 0.2 | 1.5 ± 0.1 | 1.4 ± 0.8 | 4.6 ± 2.5 |
| RF | 512KB | 2.3 ± 1.8 | 1.9 ± 1.2 | 1.5 ± 0.2 | 1.5 ± 0.1 | 1.4 ± 0.8 | 4.6 ± 2.5 |
| RF | 1MB | 2.3 ± 1.8 | 1.9 ± 1.2 | 1.5 ± 0.2 | 1.5 ± 0.1 | 1.4 ± 0.8 | 4.6 ± 2.5 |
| RF | unrestricted | 2.3 ± 1.8 | 1.9 ± 1.2 | 1.5 ± 0.2 | 1.5 ± 0.1 | 1.4 ± 0.8 | 4.6 ± 2.5 |
| XGBoost | 128KB | 1.2 ± 0.2 | 5.5 ± 0.3 | 3.1 ± 0.2 | 1.4 ± 0.1 | 5.3 ± 0.5 | 6.7 ± 1.3 |
| XGBoost | 256KB | 1.2 ± 0.2 | 5.5 ± 0.3 | 3.1 ± 0.2 | 1.4 ± 0.1 | 5.3 ± 0.5 | 6.7 ± 1.3 |
| XGBoost | 512KB | 1.2 ± 0.2 | 5.5 ± 0.3 | 3.1 ± 0.2 | 1.4 ± 0.1 | 5.3 ± 0.5 | 6.7 ± 1.3 |
| XGBoost | 1MB | 1.2 ± 0.2 | 5.5 ± 0.3 | 3.1 ± 0.2 | 1.4 ± 0.1 | 5.3 ± 0.5 | 6.7 ± 1.3 |
| XGBoost | unrestricted | 1.2 ± 0.2 | 5.5 ± 0.3 | 3.1 ± 0.2 | 1.4 ± 0.1 | 5.3 ± 0.5 | 6.7 ± 1.3 |

**AUROC**

| system | budget | Bot | BruteForce | DDoS | DoS | PortScan | WebAttack |
|---|---|---|---|---|---|---|---|
| TM | 128KB | 0.742 ± 0.083 | 0.455 ± 0.358 | 0.699 ± 0.118 | 0.998 ± 0.001 | 0.956 ± 0.010 | 0.988 ± 0.003 |
| TM | 256KB | 0.742 ± 0.083 | 0.455 ± 0.358 | 0.699 ± 0.118 | 0.998 ± 0.001 | 0.956 ± 0.010 | 0.988 ± 0.003 |
| TM | 512KB | 0.742 ± 0.083 | 0.455 ± 0.358 | 0.699 ± 0.118 | 0.998 ± 0.001 | 0.956 ± 0.010 | 0.988 ± 0.003 |
| TM | 1MB | 0.742 ± 0.083 | 0.455 ± 0.358 | 0.699 ± 0.118 | 0.998 ± 0.001 | 0.959 ± 0.007 | 0.988 ± 0.003 |
| TM | unrestricted | 0.742 ± 0.083 | 0.455 ± 0.358 | 0.699 ± 0.118 | 0.998 ± 0.001 | 0.959 ± 0.007 | 0.988 ± 0.003 |
| OpenSATM | 128KB | 0.242 ± 0.146 | 0.016 ± 0.006 | 0.516 ± 0.138 | 0.913 ± 0.094 | 0.019 ± 0.011 | 0.060 ± 0.014 |
| OpenSATM | 256KB | 0.242 ± 0.146 | 0.016 ± 0.006 | 0.428 ± 0.189 | 0.899 ± 0.068 | 0.019 ± 0.011 | 0.060 ± 0.014 |
| OpenSATM | 512KB | 0.242 ± 0.146 | 0.016 ± 0.006 | 0.428 ± 0.189 | 0.899 ± 0.068 | 0.019 ± 0.011 | 0.746 ± 0.076 |
| OpenSATM | 1MB | 0.242 ± 0.146 | 0.016 ± 0.006 | 0.428 ± 0.189 | 0.899 ± 0.068 | 0.019 ± 0.011 | 0.746 ± 0.076 |
| OpenSATM | unrestricted | 0.242 ± 0.146 | 0.016 ± 0.006 | 0.428 ± 0.189 | 0.899 ± 0.068 | 0.019 ± 0.011 | 0.674 ± 0.219 |
| RF | 128KB | 0.851 ± 0.053 | 0.983 ± 0.007 | 0.980 ± 0.000 | 1.000 ± 0.000 | 0.916 ± 0.122 | 0.979 ± 0.006 |
| RF | 256KB | 0.851 ± 0.053 | 0.983 ± 0.007 | 0.980 ± 0.000 | 1.000 ± 0.000 | 0.916 ± 0.122 | 0.979 ± 0.006 |
| RF | 512KB | 0.851 ± 0.053 | 0.983 ± 0.007 | 0.980 ± 0.000 | 1.000 ± 0.000 | 0.916 ± 0.122 | 0.979 ± 0.006 |
| RF | 1MB | 0.851 ± 0.053 | 0.983 ± 0.007 | 0.980 ± 0.000 | 1.000 ± 0.000 | 0.916 ± 0.122 | 0.979 ± 0.006 |
| RF | unrestricted | 0.851 ± 0.053 | 0.983 ± 0.007 | 0.980 ± 0.000 | 1.000 ± 0.000 | 0.916 ± 0.122 | 0.979 ± 0.006 |
| XGBoost | 128KB | 0.843 ± 0.020 | 0.694 ± 0.072 | 0.899 ± 0.025 | 0.989 ± 0.003 | 0.959 ± 0.002 | 0.979 ± 0.002 |
| XGBoost | 256KB | 0.843 ± 0.020 | 0.694 ± 0.072 | 0.899 ± 0.025 | 0.989 ± 0.003 | 0.959 ± 0.002 | 0.979 ± 0.002 |
| XGBoost | 512KB | 0.843 ± 0.020 | 0.694 ± 0.072 | 0.899 ± 0.025 | 0.989 ± 0.003 | 0.959 ± 0.002 | 0.979 ± 0.002 |
| XGBoost | 1MB | 0.843 ± 0.020 | 0.694 ± 0.072 | 0.899 ± 0.025 | 0.989 ± 0.003 | 0.959 ± 0.002 | 0.979 ± 0.002 |
| XGBoost | unrestricted | 0.843 ± 0.020 | 0.694 ± 0.072 | 0.899 ± 0.025 | 0.989 ± 0.003 | 0.959 ± 0.002 | 0.979 ± 0.002 |

## Selected configuration per outer fold (inner validation only; after size check)

| system | budget | fold | inner J | pseudo-unk rec | atk F1 (inner) | inner pipeline KB max | refit pipeline KB max | rank | configuration |
|---|---|---|---|---|---|---|---|---|---|
| TM | 128KB | Bot | 0.921 | 0.97 | 0.880 | 74 | 84 | 0 | mc/none C=1000 T=50 single_mc clipped global |
| TM | 128KB | BruteForce | 0.948 | 0.94 | 0.959 | 16 | 19 | 0 | banks/smote C=100 T=5 single_banks clipped classcond |
| TM | 128KB | DDoS | 0.990 | 1.00 | 0.980 | 79 | 94 | 0 | mc/smote C=1000 T=50 single_mc clipped global |
| TM | 128KB | DoS | 0.971 | 0.96 | 0.981 | 49 | 59 | 0 | banks/smote C=300 T=15 single_banks clipped global |
| TM | 128KB | PortScan | 0.969 | 0.96 | 0.975 | 49 | 57 | 0 | banks/smote C=300 T=15 single_banks unclipped classcond |
| TM | 128KB | WebAttack | 0.764 | 0.75 | 0.977 | 22 | 27 | 0 | mc/none C=300 T=15 single_mc unclipped global |
| TM | 256KB | Bot | 0.921 | 0.97 | 0.880 | 74 | 84 | 0 | mc/none C=1000 T=50 single_mc clipped global |
| TM | 256KB | BruteForce | 0.948 | 0.94 | 0.959 | 16 | 19 | 0 | banks/smote C=100 T=5 single_banks clipped classcond |
| TM | 256KB | DDoS | 0.990 | 1.00 | 0.980 | 79 | 94 | 0 | mc/smote C=1000 T=50 single_mc clipped global |
| TM | 256KB | DoS | 0.971 | 0.96 | 0.981 | 49 | 59 | 0 | banks/smote C=300 T=15 single_banks clipped global |
| TM | 256KB | PortScan | 0.969 | 0.96 | 0.975 | 49 | 57 | 0 | banks/smote C=300 T=15 single_banks unclipped classcond |
| TM | 256KB | WebAttack | 0.764 | 0.75 | 0.977 | 22 | 27 | 0 | mc/none C=300 T=15 single_mc unclipped global |
| TM | 512KB | Bot | 0.921 | 0.97 | 0.880 | 74 | 84 | 0 | mc/none C=1000 T=50 single_mc clipped global |
| TM | 512KB | BruteForce | 0.948 | 0.94 | 0.959 | 16 | 19 | 0 | banks/smote C=100 T=5 single_banks clipped classcond |
| TM | 512KB | DDoS | 0.990 | 1.00 | 0.980 | 79 | 94 | 0 | mc/smote C=1000 T=50 single_mc clipped global |
| TM | 512KB | DoS | 0.971 | 0.96 | 0.981 | 49 | 59 | 0 | banks/smote C=300 T=15 single_banks clipped global |
| TM | 512KB | PortScan | 0.969 | 0.96 | 0.975 | 49 | 57 | 1 | banks/smote C=300 T=15 single_banks unclipped classcond |
| TM | 512KB | WebAttack | 0.764 | 0.75 | 0.977 | 22 | 27 | 0 | mc/none C=300 T=15 single_mc unclipped global |
| TM | 1MB | Bot | 0.921 | 0.97 | 0.880 | 74 | 84 | 0 | mc/none C=1000 T=50 single_mc clipped global |
| TM | 1MB | BruteForce | 0.948 | 0.94 | 0.959 | 16 | 19 | 0 | banks/smote C=100 T=5 single_banks clipped classcond |
| TM | 1MB | DDoS | 0.990 | 1.00 | 0.980 | 79 | 94 | 0 | mc/smote C=1000 T=50 single_mc clipped global |
| TM | 1MB | DoS | 0.971 | 0.96 | 0.981 | 49 | 59 | 0 | banks/smote C=300 T=15 single_banks clipped global |
| TM | 1MB | PortScan | 0.979 | 0.98 | 0.979 | 486 | 564 | 0 | banks/smote C=3000 T=150 single_banks unclipped classcond |
| TM | 1MB | WebAttack | 0.764 | 0.75 | 0.977 | 22 | 27 | 0 | mc/none C=300 T=15 single_mc unclipped global |
| TM | unrestricted | Bot | 0.921 | 0.97 | 0.880 | 74 | 84 | 0 | mc/none C=1000 T=50 single_mc clipped global |
| TM | unrestricted | BruteForce | 0.948 | 0.94 | 0.959 | 16 | 19 | 0 | banks/smote C=100 T=5 single_banks clipped classcond |
| TM | unrestricted | DDoS | 0.990 | 1.00 | 0.980 | 79 | 94 | 0 | mc/smote C=1000 T=50 single_mc clipped global |
| TM | unrestricted | DoS | 0.971 | 0.96 | 0.981 | 49 | 59 | 0 | banks/smote C=300 T=15 single_banks clipped global |
| TM | unrestricted | PortScan | 0.979 | 0.98 | 0.979 | 486 | 564 | 0 | banks/smote C=3000 T=150 single_banks unclipped classcond |
| TM | unrestricted | WebAttack | 0.764 | 0.75 | 0.977 | 22 | 27 | 0 | mc/none C=300 T=15 single_mc unclipped global |
| OpenSATM | 128KB | Bot | 0.402 | 0.46 | 0.622 | 44 | 52 | 0 | banks/none C=100 T=25 two_stage unclipped classcond |
| OpenSATM | 128KB | BruteForce | 0.363 | 0.33 | 0.885 | 16 | 19 | 0 | banks/smote C=100 T=5 two_stage clipped margin |
| OpenSATM | 128KB | DDoS | 0.230 | 0.25 | 0.581 | 42 | 49 | 2 | banks/smote C=100 T=25 two_stage unclipped relmargin |
| OpenSATM | 128KB | DoS | 0.253 | 0.35 | 0.471 | 43 | 52 | 2 | banks/none C=100 T=25 two_stage clipped margin |
| OpenSATM | 128KB | PortScan | 0.244 | 0.24 | 0.824 | 49 | 57 | 0 | banks/smote C=300 T=15 two_stage clipped margin |
| OpenSATM | 128KB | WebAttack | 0.354 | 0.36 | 0.899 | 16 | 19 | 0 | banks/smote C=100 T=5 two_stage clipped global |
| OpenSATM | 256KB | Bot | 0.402 | 0.46 | 0.622 | 44 | 52 | 0 | banks/none C=100 T=25 two_stage unclipped classcond |
| OpenSATM | 256KB | BruteForce | 0.363 | 0.33 | 0.885 | 16 | 19 | 0 | banks/smote C=100 T=5 two_stage clipped margin |
| OpenSATM | 256KB | DDoS | 0.257 | 0.20 | 0.920 | 106 | 142 | 0 | banks/smote C=300 T=75 two_stage clipped classcond |
| OpenSATM | 256KB | DoS | 0.296 | 0.35 | 0.473 | 127 | 156 | 0 | banks/none C=300 T=75 two_stage clipped margin |
| OpenSATM | 256KB | PortScan | 0.244 | 0.24 | 0.824 | 49 | 57 | 0 | banks/smote C=300 T=15 two_stage clipped margin |
| OpenSATM | 256KB | WebAttack | 0.354 | 0.36 | 0.899 | 16 | 19 | 0 | banks/smote C=100 T=5 two_stage clipped global |
| OpenSATM | 512KB | Bot | 0.402 | 0.46 | 0.622 | 44 | 52 | 0 | banks/none C=100 T=25 two_stage unclipped classcond |
| OpenSATM | 512KB | BruteForce | 0.363 | 0.33 | 0.885 | 16 | 19 | 0 | banks/smote C=100 T=5 two_stage clipped margin |
| OpenSATM | 512KB | DDoS | 0.257 | 0.20 | 0.920 | 106 | 142 | 0 | banks/smote C=300 T=75 two_stage clipped classcond |
| OpenSATM | 512KB | DoS | 0.296 | 0.35 | 0.473 | 127 | 156 | 0 | banks/none C=300 T=75 two_stage clipped margin |
| OpenSATM | 512KB | PortScan | 0.244 | 0.24 | 0.824 | 49 | 57 | 0 | banks/smote C=300 T=15 two_stage clipped margin |
| OpenSATM | 512KB | WebAttack | 0.421 | 0.46 | 0.729 | 431 | 510 | 0 | banks/none C=1000 T=250 two_stage zcal classcond |
| OpenSATM | 1MB | Bot | 0.402 | 0.46 | 0.622 | 44 | 52 | 0 | banks/none C=100 T=25 two_stage unclipped classcond |
| OpenSATM | 1MB | BruteForce | 0.363 | 0.33 | 0.885 | 16 | 19 | 0 | banks/smote C=100 T=5 two_stage clipped margin |
| OpenSATM | 1MB | DDoS | 0.257 | 0.20 | 0.920 | 106 | 142 | 0 | banks/smote C=300 T=75 two_stage clipped classcond |
| OpenSATM | 1MB | DoS | 0.296 | 0.35 | 0.473 | 127 | 156 | 0 | banks/none C=300 T=75 two_stage clipped margin |
| OpenSATM | 1MB | PortScan | 0.244 | 0.24 | 0.824 | 49 | 57 | 0 | banks/smote C=300 T=15 two_stage clipped margin |
| OpenSATM | 1MB | WebAttack | 0.421 | 0.46 | 0.729 | 431 | 510 | 0 | banks/none C=1000 T=250 two_stage zcal classcond |
| OpenSATM | unrestricted | Bot | 0.402 | 0.46 | 0.622 | 44 | 52 | 0 | banks/none C=100 T=25 two_stage unclipped classcond |
| OpenSATM | unrestricted | BruteForce | 0.363 | 0.33 | 0.885 | 16 | 19 | 0 | banks/smote C=100 T=5 two_stage clipped margin |
| OpenSATM | unrestricted | DDoS | 0.257 | 0.20 | 0.920 | 106 | 142 | 0 | banks/smote C=300 T=75 two_stage clipped classcond |
| OpenSATM | unrestricted | DoS | 0.296 | 0.35 | 0.473 | 127 | 156 | 0 | banks/none C=300 T=75 two_stage clipped margin |
| OpenSATM | unrestricted | PortScan | 0.244 | 0.24 | 0.824 | 49 | 57 | 0 | banks/smote C=300 T=15 two_stage clipped margin |
| OpenSATM | unrestricted | WebAttack | 0.485 | 0.55 | 0.752 | 1232 | 1524 | 0 | banks/none C=3000 T=750 two_stage zcal classcond |
| RF | 128KB | Bot | 0.994 | 1.00 | 0.991 | 14 | 15 | 0 | rf boolean n=30 leaves=64 global |
| RF | 128KB | BruteForce | 0.904 | 0.87 | 0.985 | 17 | 18 | 0 | rf boolean n=30 leaves=512 margin |
| RF | 128KB | DDoS | 0.996 | 1.00 | 0.992 | 40 | 45 | 0 | rf boolean n=100 leaves=64 global |
| RF | 128KB | DoS | 0.985 | 0.98 | 0.992 | 36 | 37 | 0 | rf boolean n=100 leaves=64 global |
| RF | 128KB | PortScan | 0.977 | 0.97 | 0.984 | 21 | 22 | 0 | rf continuous n=30 leaves=None global |
| RF | 128KB | WebAttack | 0.998 | 1.00 | 0.997 | 14 | 14 | 0 | rf boolean n=30 leaves=64 global |
| RF | 256KB | Bot | 0.994 | 1.00 | 0.991 | 14 | 15 | 0 | rf boolean n=30 leaves=64 global |
| RF | 256KB | BruteForce | 0.904 | 0.87 | 0.985 | 17 | 18 | 0 | rf boolean n=30 leaves=512 margin |
| RF | 256KB | DDoS | 0.996 | 1.00 | 0.992 | 40 | 45 | 0 | rf boolean n=100 leaves=64 global |
| RF | 256KB | DoS | 0.985 | 0.98 | 0.992 | 36 | 37 | 0 | rf boolean n=100 leaves=64 global |
| RF | 256KB | PortScan | 0.977 | 0.97 | 0.984 | 21 | 22 | 0 | rf continuous n=30 leaves=None global |
| RF | 256KB | WebAttack | 0.998 | 1.00 | 0.997 | 14 | 14 | 0 | rf boolean n=30 leaves=64 global |
| RF | 512KB | Bot | 0.994 | 1.00 | 0.991 | 14 | 15 | 0 | rf boolean n=30 leaves=64 global |
| RF | 512KB | BruteForce | 0.904 | 0.87 | 0.985 | 17 | 18 | 0 | rf boolean n=30 leaves=512 margin |
| RF | 512KB | DDoS | 0.996 | 1.00 | 0.992 | 40 | 45 | 0 | rf boolean n=100 leaves=64 global |
| RF | 512KB | DoS | 0.985 | 0.98 | 0.992 | 36 | 37 | 0 | rf boolean n=100 leaves=64 global |
| RF | 512KB | PortScan | 0.977 | 0.97 | 0.984 | 21 | 22 | 0 | rf continuous n=30 leaves=None global |
| RF | 512KB | WebAttack | 0.998 | 1.00 | 0.997 | 14 | 14 | 0 | rf boolean n=30 leaves=64 global |
| RF | 1MB | Bot | 0.994 | 1.00 | 0.991 | 14 | 15 | 0 | rf boolean n=30 leaves=64 global |
| RF | 1MB | BruteForce | 0.904 | 0.87 | 0.985 | 17 | 18 | 0 | rf boolean n=30 leaves=512 margin |
| RF | 1MB | DDoS | 0.996 | 1.00 | 0.992 | 40 | 45 | 0 | rf boolean n=100 leaves=64 global |
| RF | 1MB | DoS | 0.985 | 0.98 | 0.992 | 36 | 37 | 0 | rf boolean n=100 leaves=64 global |
| RF | 1MB | PortScan | 0.977 | 0.97 | 0.984 | 21 | 22 | 0 | rf continuous n=30 leaves=None global |
| RF | 1MB | WebAttack | 0.998 | 1.00 | 0.997 | 14 | 14 | 0 | rf boolean n=30 leaves=64 global |
| RF | unrestricted | Bot | 0.994 | 1.00 | 0.991 | 14 | 15 | 0 | rf boolean n=30 leaves=64 global |
| RF | unrestricted | BruteForce | 0.904 | 0.87 | 0.985 | 17 | 18 | 0 | rf boolean n=30 leaves=512 margin |
| RF | unrestricted | DDoS | 0.996 | 1.00 | 0.992 | 40 | 45 | 0 | rf boolean n=100 leaves=64 global |
| RF | unrestricted | DoS | 0.985 | 0.98 | 0.992 | 36 | 37 | 0 | rf boolean n=100 leaves=64 global |
| RF | unrestricted | PortScan | 0.977 | 0.97 | 0.984 | 21 | 22 | 0 | rf continuous n=30 leaves=None global |
| RF | unrestricted | WebAttack | 0.998 | 1.00 | 0.997 | 14 | 14 | 0 | rf boolean n=30 leaves=64 global |
| XGBoost | 128KB | Bot | 0.995 | 1.00 | 0.991 | 6 | 8 | 0 | xgb continuous n=10 depth=6 global |
| XGBoost | 128KB | BruteForce | 0.967 | 0.96 | 0.977 | 3 | 4 | 0 | xgb boolean n=10 depth=3 margin |
| XGBoost | 128KB | DDoS | 0.995 | 1.00 | 0.991 | 15 | 17 | 0 | xgb boolean n=30 depth=6 global |
| XGBoost | 128KB | DoS | 0.994 | 1.00 | 0.988 | 5 | 6 | 0 | xgb boolean n=10 depth=6 global |
| XGBoost | 128KB | PortScan | 0.992 | 1.00 | 0.987 | 19 | 21 | 0 | xgb continuous n=100 depth=3 global |
| XGBoost | 128KB | WebAttack | 0.992 | 1.00 | 0.988 | 3 | 3 | 0 | xgb boolean n=10 depth=3 global |
| XGBoost | 256KB | Bot | 0.995 | 1.00 | 0.991 | 6 | 8 | 0 | xgb continuous n=10 depth=6 global |
| XGBoost | 256KB | BruteForce | 0.967 | 0.96 | 0.977 | 3 | 4 | 0 | xgb boolean n=10 depth=3 margin |
| XGBoost | 256KB | DDoS | 0.995 | 1.00 | 0.991 | 15 | 17 | 0 | xgb boolean n=30 depth=6 global |
| XGBoost | 256KB | DoS | 0.994 | 1.00 | 0.988 | 5 | 6 | 0 | xgb boolean n=10 depth=6 global |
| XGBoost | 256KB | PortScan | 0.992 | 1.00 | 0.987 | 19 | 21 | 0 | xgb continuous n=100 depth=3 global |
| XGBoost | 256KB | WebAttack | 0.992 | 1.00 | 0.988 | 3 | 3 | 0 | xgb boolean n=10 depth=3 global |
| XGBoost | 512KB | Bot | 0.995 | 1.00 | 0.991 | 6 | 8 | 0 | xgb continuous n=10 depth=6 global |
| XGBoost | 512KB | BruteForce | 0.967 | 0.96 | 0.977 | 3 | 4 | 0 | xgb boolean n=10 depth=3 margin |
| XGBoost | 512KB | DDoS | 0.995 | 1.00 | 0.991 | 15 | 17 | 0 | xgb boolean n=30 depth=6 global |
| XGBoost | 512KB | DoS | 0.994 | 1.00 | 0.988 | 5 | 6 | 0 | xgb boolean n=10 depth=6 global |
| XGBoost | 512KB | PortScan | 0.992 | 1.00 | 0.987 | 19 | 21 | 0 | xgb continuous n=100 depth=3 global |
| XGBoost | 512KB | WebAttack | 0.992 | 1.00 | 0.988 | 3 | 3 | 0 | xgb boolean n=10 depth=3 global |
| XGBoost | 1MB | Bot | 0.995 | 1.00 | 0.991 | 6 | 8 | 0 | xgb continuous n=10 depth=6 global |
| XGBoost | 1MB | BruteForce | 0.967 | 0.96 | 0.977 | 3 | 4 | 0 | xgb boolean n=10 depth=3 margin |
| XGBoost | 1MB | DDoS | 0.995 | 1.00 | 0.991 | 15 | 17 | 0 | xgb boolean n=30 depth=6 global |
| XGBoost | 1MB | DoS | 0.994 | 1.00 | 0.988 | 5 | 6 | 0 | xgb boolean n=10 depth=6 global |
| XGBoost | 1MB | PortScan | 0.992 | 1.00 | 0.987 | 19 | 21 | 0 | xgb continuous n=100 depth=3 global |
| XGBoost | 1MB | WebAttack | 0.992 | 1.00 | 0.988 | 3 | 3 | 0 | xgb boolean n=10 depth=3 global |
| XGBoost | unrestricted | Bot | 0.995 | 1.00 | 0.991 | 6 | 8 | 0 | xgb continuous n=10 depth=6 global |
| XGBoost | unrestricted | BruteForce | 0.967 | 0.96 | 0.977 | 3 | 4 | 0 | xgb boolean n=10 depth=3 margin |
| XGBoost | unrestricted | DDoS | 0.995 | 1.00 | 0.991 | 15 | 17 | 0 | xgb boolean n=30 depth=6 global |
| XGBoost | unrestricted | DoS | 0.994 | 1.00 | 0.988 | 5 | 6 | 0 | xgb boolean n=10 depth=6 global |
| XGBoost | unrestricted | PortScan | 0.992 | 1.00 | 0.987 | 19 | 21 | 0 | xgb continuous n=100 depth=3 global |
| XGBoost | unrestricted | WebAttack | 0.992 | 1.00 | 0.988 | 3 | 3 | 0 | xgb boolean n=10 depth=3 global |

## Inference cost (one thread, fresh process, batch 10,000 rows)

Hardware: Apple M1, 8 logical CPUs, 8 GB, macOS-26.3-arm64-arm-64bit; Python 3.12.4, numpy 1.26.4, scikit-learn 1.4.2, xgboost 3.4.1. Throughput: median of 7 timed batches after 3 warm-ups. Latency: 3 x 1,000 single-row calls after 50 warm-ups. Peak extra = peak RSS over all inference minus RSS after loading (before any inference). The TM runs NumPy clause evaluation, not bit-parallel kernels.

| fold | seed | system/budgets | pipeline KB | model-only rows/s | model-only latency µs (median / p95) | end-to-end rows/s | end-to-end latency µs (median / p95) | RSS after load MB | peak extra MB (model / e2e) |
|---|---|---|---|---|---|---|---|---|---|
| DoS | 42 | OpenSATM 128KB | 50 | 40675 | 216 / 219 | 37390 | 294 / 299 | 105 | 39.7 / 57.8 |
| DoS | 42 | OpenSATM 1MB, OpenSATM 256KB, OpenSATM 512KB, OpenSATM unrestricted | 145 | 15186 | 380 / 395 | 14720 | 459 / 467 | 111 | 73.4 / 94.6 |
| DoS | 42 | RF 128KB, RF 1MB, RF 256KB, RF 512KB, RF unrestricted | 37 | 233303 | 1761 / 1787 | 150400 | 1865 / 1895 | 192 | 0.0 / 27.5 |
| DoS | 42 | TM 128KB, TM 1MB, TM 256KB, TM 512KB, TM unrestricted | 59 | 15184 | 362 / 365 | 14734 | 448 / 457 | 111 | 72.9 / 92.9 |
| DoS | 42 | XGBoost 128KB, XGBoost 1MB, XGBoost 256KB, XGBoost 512KB, XGBoost unrestricted | 6 | 659065 | 109 / 116 | 282243 | 205 / 221 | 181 | 0.5 / 15.2 |
| DoS | 1234 | OpenSATM 128KB | 49 | 40637 | 216 / 221 | 37621 | 294 / 299 | 104 | 45.9 / 69.9 |
| DoS | 1234 | OpenSATM 1MB, OpenSATM 256KB, OpenSATM 512KB, OpenSATM unrestricted | 155 | 15188 | 371 / 376 | 14713 | 453 / 465 | 110 | 73.0 / 97.2 |
| DoS | 1234 | RF 128KB, RF 1MB, RF 256KB, RF 512KB, RF unrestricted | 37 | 229738 | 1745 / 1774 | 152564 | 1846 / 1895 | 192 | 0.7 / 27.0 |
| DoS | 1234 | TM 128KB, TM 1MB, TM 256KB, TM 512KB, TM unrestricted | 56 | 15177 | 368 / 391 | 14717 | 439 / 445 | 110 | 67.3 / 78.4 |
| DoS | 1234 | XGBoost 128KB, XGBoost 1MB, XGBoost 256KB, XGBoost 512KB, XGBoost unrestricted | 6 | 667702 | 108 / 115 | 283593 | 206 / 220 | 179 | 0.0 / 25.0 |
| PortScan | 42 | OpenSATM 128KB, OpenSATM 1MB, OpenSATM 256KB, OpenSATM 512KB, OpenSATM unrestricted | 57 | 15194 | 376 / 385 | 14714 | 458 / 466 | 110 | 70.3 / 88.0 |
| PortScan | 42 | RF 128KB, RF 1MB, RF 256KB, RF 512KB, RF unrestricted | 21 | 1452451 | 592 / 605 | 1036932 | 783 / 827 | 177 | 0.0 / 10.1 |
| PortScan | 42 | TM 128KB, TM 256KB, TM 512KB | 57 | 15197 | 365 / 410 | 14719 | 444 / 452 | 112 | 73.3 / 83.6 |
| PortScan | 42 | TM 1MB, TM unrestricted | 564 | 1698 | 2617 / 3324 | 1690 | 3034 / 3527 | 194 | 227.8 / 270.4 |
| PortScan | 42 | XGBoost 128KB, XGBoost 1MB, XGBoost 256KB, XGBoost 512KB, XGBoost unrestricted | 21 | 239501 | 145 / 152 | 222062 | 387 / 409 | 168 | 0.0 / 35.4 |
| PortScan | 1234 | OpenSATM 128KB, OpenSATM 1MB, OpenSATM 256KB, OpenSATM 512KB, OpenSATM unrestricted | 52 | 15169 | 376 / 388 | 14707 | 455 / 465 | 111 | 73.0 / 97.6 |
| PortScan | 1234 | RF 128KB, RF 1MB, RF 256KB, RF 512KB, RF unrestricted | 22 | 1485590 | 590 / 602 | 1032143 | 780 / 794 | 177 | 0.0 / 18.8 |
| PortScan | 1234 | TM 128KB, TM 256KB, TM 512KB | 52 | 15173 | 361 / 366 | 14711 | 442 / 452 | 111 | 70.0 / 79.4 |
| PortScan | 1234 | TM 1MB, TM unrestricted | 525 | 1697 | 2866 / 2897 | 1691 | 3044 / 3568 | 193 | 228.0 / 284.0 |
| PortScan | 1234 | XGBoost 128KB, XGBoost 1MB, XGBoost 256KB, XGBoost 512KB, XGBoost unrestricted | 21 | 240379 | 144 / 150 | 224899 | 323 / 373 | 169 | 0.0 / 20.8 |

**Summary over all measured folds, seeds and budgets (median [min–max])**

| model family | runs | pipeline KB | model-only rows/s | end-to-end rows/s | model-only latency µs | end-to-end latency µs | peak extra MB model-only | peak extra MB end-to-end |
|---|---|---|---|---|---|---|---|---|
| RF | 4 | 29 [21–37] | 842877 [229738–1485590] | 592353 [150400–1036932] | 1168 [590–1761] | 1315 [780–1865] | 0.0 [0.0–0.7] | 22.9 [10.1–27.5] |
| TM | 6 | 58 [52–564] | 15175 [1697–15197] | 14714 [1690–14734] | 366 [361–2866] | 446 [439–3044] | 73.1 [67.3–228.0] | 88.2 [78.4–284.0] |
| TM (two-stage) | 6 | 55 [49–155] | 15191 [15169–40675] | 14717 [14707–37621] | 374 [216–380] | 454 [294–459] | 71.6 [39.7–73.4] | 91.3 [57.8–97.6] |
| XGBoost | 4 | 13 [6–21] | 449722 [239501–667702] | 253571 [222062–283593] | 127 [108–145] | 265 [205–387] | 0.0 [0.0–0.5] | 22.9 [15.2–35.4] |

