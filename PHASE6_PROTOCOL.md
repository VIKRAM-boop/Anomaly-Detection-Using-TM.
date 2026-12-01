# Phase 6 — pre-registered protocol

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
