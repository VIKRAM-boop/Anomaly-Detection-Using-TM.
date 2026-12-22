# Phase 6 — pre-specified protocol (written before the Phase 6 runs; not a formal preregistration)

Written 2026-11-28, before any Phase 6 selection or outer-test result was
computed. Every choice below is fixed. If one changes, the change is listed
in "Deviations", with its reason and the time it was made, and the
original choice is still reported.

## Task 1 — fully nested open-set selection

**Outer loop.**

- For each held-out family *u*, all rows of *u* are excluded from training,
  window construction, hyperparameter tuning, threshold calibration and
  configuration selection.
- The outer evaluation is unchanged: *u*'s test-period rows are Unknown,
  and outer thresholds are calibrated on outer known validation rows only.
- The outer test is scored once, after selection is final. No decision
  uses outer test results.

**Inner loop.** For each other family *v* ≠ *u*:

1. Train with **both *u* and *v*** absent.
2. Recompute the fit/validation split on the remaining known rows.
3. Calibrate thresholds on known validation rows.
4. Measure unknown detection on *v*'s validation-period rows (the
   pseudo-unknowns).

A model trained without {*u*, *v*} is the same model for (outer *u*, inner
*v*) and (outer *v*, inner *u*). One run per unordered pair therefore
serves both directions; only the pseudo-unknown rows differ.

**Windows** (both datasets; script `51_nested_inner.py`):

- **Known rows.** Windows are built over traffic with every flow of *u*
  and *v* removed.
- **Pseudo-unknown rows of *v*.** Windows are built with every *u* flow
  and *v*'s fit-period flows removed, so *v*'s validation-period traffic is
  present, as a new attack's would be in deployment.
- **CICIDS2017 only.** Test-partition flows of every class are removed
  before any training-side window is built (see "CICIDS2017" below).

**Eligible inner families.** A direction (*u*, *v*) counts only if *v* has
at least **30** pseudo-unknown validation rows:

- UNSW-NB15: Worms (19 rows) is never an inner family.
- CICIDS2017: WebAttack (about 15 rows) is never an inner family.

**Objective, fixed in advance.**

- J = **harmonic mean of pseudo-unknown recall and known-attack macro F1**.
  Known-attack macro F1 is measured on known validation rows after
  rejection, at a **5%** validation rejection budget.
- The harmonic mean is zero if either term is zero, so a configuration
  cannot win by never rejecting (the failure of Phase 5's objective) or by
  rejecting everything.
- Unknown precision is not in J. The ratio of pseudo-unknown to known rows
  in validation is arbitrary, so precision there carries no meaning for
  deployment.
- For outer fold *u*, the score is the **mean of J over the eligible inner
  *v***.

**Selection rule.**

- The configuration with the highest mean J wins.
- Configurations within 0.005 of the best count as tied, and the one with
  the smallest compact pipeline size wins.
- The same rule is used for the TM, RF and XGBoost.

**TM candidates** (hyperparameters revisited on the corrected data):

| | |
|---|---|
| family banks | clauses {100, 300, 1000, 3000} × T/clauses {0.05, 0.25}, s = 5, 1 epoch |
| multi-class TM | clauses {300, 1000} × T/clauses {0.05, 0.25}, s = 5, 1 epoch |
| resampling | smote, none |
| architecture | two-stage (OpenSATM), single-stage over the banks, single-stage multi-class |
| score | clipped (as in Phase 5), unclipped votes, validation-standardised |
| rule | global, class-conditional, margin; relative margin with unclipped votes |

**Tree candidates.**

- RF: n_estimators {10, 30, 100} × max_leaf_nodes {64, 512, 4096,
  unlimited}, max_features 0.3, balanced class weights.
- XGBoost: n_estimators {10, 30, 100, 300} × max_depth {3, 6}, learning
  rate 0.1, subsample 0.9, colsample 0.8, balanced weights.
- Each on Boolean (the TM's literals) and continuous input, with rules
  global and margin.

**Inner-loop economies, fixed in advance.**

- One seed (42).
- Banks train on at most 10,000 positives each; the multi-class TM on at
  most 10,000 rows per class.
- Inner validation keeps every known attack row and at most 50,000 Normal
  rows.

**Outer refit.**

- The selected configuration is retrained on the outer fit data with seeds
  7, 42 and 1234, then evaluated once on the outer test.
- The training recipe is the one the configuration was selected under:
  - TM banks: at most 10,000 positives each, drawn from the full outer fit
    set;
  - multi-class TM: at most 10,000 rows per class;
  - trees: the capped real rows.

  The configuration is judged as it was selected, not with a different
  amount of data.
- Budgets 1%, 5% and 10%; the metrics are those of Phase 5.

**CICIDS2017 and the per-class split.**

- Each class is split 72/8/20 on its own timeline, so one class's test
  rows can be earlier than another class's training rows.
- Phase 6 therefore builds every training- and validation-side window with
  all test-partition flows removed. It also removes all held-out-family
  flows, not only its fit and validation flows.
- Test rows' windows still include every non-excluded flow.
- `52_cicids_window_audit.py` measures how much the Phase 5 construction
  was affected. The CICIDS2017 outer data are rebuilt under this rule.

## Task 2 — scoring mechanisms

Existing trained models are rescored without retraining (`50_score_votes.py`,
`53_score_mechanisms.py`):

1. Clipped class-support scores (Phase 5).
2. Unclipped signed clause-vote sums.
3. Votes normalised by the active weight: the sum of |weight| over
   non-empty clauses.
4. Normalised top-two margin: (s1 − s2)/(|s1| + |s2| + 1), on unclipped
   votes.
5. Validation-calibrated: z-score of the unclipped score, using the
   bank's or class's own validation rows.

**Reported for each mechanism:**

- score distributions for Normal, known attacks and unknowns;
- share of saturated scores;
- threshold ties and decisions settled by tie-breaking;
- unknown recall and precision;
- known-attack macro F1;
- AUROC and AUPRC;
- known rejection and Normal false alarms;
- all at 1%, 5% and 10%.

Explanations of rejections are re-measured with unclipped scores.

## Task 3 — equal model-size budgets

**Budgets.** 128 KB, 256 KB, 512 KB, 1 MB, and unrestricted, on the
**complete inference pipeline**:

- Boolean encoder (quantile thresholds, categories, relational thresholds),
  or the categorical code tables for continuous trees;
- every model (all OpenSATM banks for the TM);
- rejection thresholds.

**Size measurement.**

- One serialisation for everything: pickle (protocol 5) of the arrays
  inference needs, then LZMA preset 9.
  - TM: bit-packed include masks of non-empty clauses and int8 weights.
  - RF: children, feature, threshold and leaf class distributions.
  - XGBoost: children, split index and split value / leaf value.
- Native sizes (sklearn/xgboost pickle + LZMA; the TM's npz) are reported
  alongside.

**Selection under a budget.** Task 1's nested rule, restricted to
candidates whose compact pipeline fits the budget. The selected
configurations are refitted and measured on:

- outer test performance;
- size;
- single-row latency;
- batch throughput;
- peak inference memory (fresh process).

Pareto curves plot performance against size.

The TM is reported twice under each budget:

- selected over all TM candidates;
- restricted to the two-stage OpenSATM pipeline (normality bank plus every
  family bank).

The size of each selected configuration is taken as its mean compact size
over the inner runs. Its refitted outer size is also measured. Any refitted
pipeline that exceeds its budget is reported as such.

## Deviations

1. **2026-11-29, before any selection or outer result.** XGBoost's
   n_estimators=300 settings were dropped from the inner grid, leaving
   {10, 30, 100} × max_depth {3, 6}.
   - Reason: one test pair took 92 minutes in the tree stage. Training 300
     rounds costs about 100 s per fit, about 70% of all XGBoost time.
   - Effect: at learning rate 0.1, the strongest XGBoost candidate is now
     100 rounds. Phase 5 used 300 rounds.
   - The test pair {Worms, Analysis} was run with the full grid. Its extra
     candidates appear in no other pair, so selection, which needs a
     candidate in every inner fold, never uses them.
2. **2026-11-30, before any CICIDS2017 selection.** The first CICIDS2017
   run failed at load time: the raw CSVs are in `cicids2017/raw/csv/`, not
   `cicids2017/raw/`.
   - The path was corrected, and the CICIDS2017 steps were re-run unchanged.
   - No CICIDS2017 output existed before the fix.
   - The method is unaffected.
3. **2026-12-01, benchmark.** The spawned training workers of the size
   benchmark (56) could not import the refit module.
   - The module is now registered when the script loads.
   - The benchmark was re-run alone on an idle machine, with the same fold,
     seed and measurements as specified.

## Revision 1 (2026-12-07): corrections requested after the first results

These rules were fixed and written down before any revised outer result was
produced. The version-1 outputs are kept unchanged as the "before" results:
`selection_v1_meansize.json`, `outer_v1_3seed_meansize.json`,
`outer_cache_v1.json` and `benchmark_v1.json`.

### R1. Five seeds

- The outer refits (55) and Task 2 (50, 53, 32) use seeds 7, 42, 99, 1234
  and 2024 for every TM, OpenSATM, RF and XGBoost model. Version 1 used
  7, 42 and 1234.
- These are the five seeds of Phases 3–4.
- The Phase 5 models used by Task 2 were trained for seeds 99 and 2024 with
  the unchanged Phase 5 commands (10, 25).
- Results are reported as the mean ± sd over seeds, together with per-seed
  and per-family values.
- The inner loop (51) is unchanged: one model per candidate, seed 42. The
  hyperparameter search was not repeated.

### R2. Strict size budgets (54, 55)

1. **Inner eligibility.** A candidate is eligible under a budget only if
   its largest pipeline over the inner runs fits. Version 1 used the mean.
2. **What the pipeline counts:**
   - the encoder;
   - the compact model;
   - the rejection and calibration state: the gate threshold (two-stage),
     the rule threshold (one per class for classcond), and the zcal mean
     and sd for each score column.

   The rejection and calibration state is sized as incompressible float64
   values for the largest number of known classes
   (`54_nested_select.rejection_bytes`). The serialisation is the same for
   every system: pickle protocol 5, then LZMA preset 9, over the arrays
   that inference needs.
3. **Fixed fallback order**, decided on inner results only. The selection
   rule is applied repeatedly: the highest J, with ties within 0.005 broken
   by the smaller largest size. The order is stored as `fallback` in
   `selection.json`.
4. **Outer verification.**
   - Each selected configuration is refitted for all five seeds.
   - Its actual pipeline is sized. The encoder is refitted on the outer
     fold's fit rows and checked to reproduce the stored encodings exactly.
   - If the largest seed's pipeline exceeds the budget, the configuration
     is discarded without being evaluated, and the next one in the fixed
     order is tried.
   - Sizes are the only information used. No outer test result is computed
     for a rejected configuration, or consulted in choosing.
5. **Infeasible budgets.** If no eligible configuration remains, the budget
   is reported as infeasible for that fold, and the system's family average
   under that budget is reported only together with this note.

### R3. Inference cost (56)

- **Scope:** both datasets.
  - UNSW-NB15 folds: DoS, Fuzzers and Reconnaissance.
  - CICIDS2017 folds: DoS and PortScan.
  - Seeds 42 and 1234.
  - Every distinct configuration accepted under any budget.
- **Two measurements:**
  - model-only: encoded input, then scores, the score transform and the
    rejection decision;
  - end-to-end: raw per-flow record with its window features, then the
    encoder transform, then everything in model-only.

  The window computation itself is upstream and excluded.
- **Procedure:**
  - a fresh process, one thread, a batch of 10,000 rows;
  - 3 warm-up batches, then 7 timed batches (median and IQR);
  - 50 warm-up rows, then 3 × 1,000 single-row calls (median and p95);
  - peak RSS increase, and RSS after load;
  - the same machine for every model.
- **TM implementation.** The TM is run with this framework's NumPy clause
  evaluation. The results describe that implementation, not
  Tsetlin-machine inference in general.

### R4. CICIDS2017 chronology (59)

- **Test performed.** A single global time cut was examined in two forms:
  - global 72/8/20 time quantiles;
  - every weekday boundary.

  For each, the per-partition class counts were taken, and each held-out
  fold was checked for:
  - test rows of the held-out family (at least 30);
  - fit rows for every known attack family (at least 100).
- **Rule fixed in advance.** If no candidate makes every fold feasible, the
  per-class chronological protocol is kept and reported as a limitation.
  It is never described as a chronological evaluation of future traffic.

### R5. Reproducibility (60, 58)

- **Raw outputs in the repository.** `results/phase6/` holds:
  - the JSON outputs;
  - per-seed and per-family CSV;
  - the selection and fallback records;
  - thresholds;
  - sizes;
  - benchmark runs;
  - logs and drivers.
- **Tables and figures from those outputs alone.** `58_phase6_tables.py`
  rebuilds every table and figure from `results/phase6/`.
- **Commands, dependencies and hardware** are in `REPRODUCE_PHASE6.md` and
  `requirements-phase6.txt`.
