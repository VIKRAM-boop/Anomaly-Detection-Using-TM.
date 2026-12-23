# Phase 7: final corrected nested LOAFO evaluation (protocol)

Written 2026-12-20, before any Phase 7 selection or outer-test result was
computed. Any later change is listed under "Deviations" with its reason.

## Scope

- Datasets: UNSW-NB15 (held-out families Analysis, Backdoor, DoS, Exploits,
  Fuzzers, Generic, Reconnaissance, Shellcode, Worms) and CICIDS2017
  (Bot, BruteForce, DDoS, DoS, PortScan, WebAttack): every family evaluated
  in Phase 6.
- Seeds (outer refit): 7, 42, 99, 1234, 2024. Inner runs: seed 42.
- Size budgets: 128 KB, 256 KB, 512 KB, 1 MB, unrestricted. Rejection
  budgets: 1%, 5%, 10% of known calibration rows.
- Systems: TM_mc_single, TM_banks_single, OpenSATM_two_stage, RF_boolean,
  XGB_boolean, RF_continuous, XGB_continuous. Native tmu prediction of the
  multi-class TM as a closed-set reference.

## Pipeline (scripts)

| step | script | data used |
|---|---|---|
| inner grid, every unordered family pair | `90_p7_inner.py prep/grid` | training-period data without both families |
| selection pass 1 | `91_p7_select.py <ds> grid` | inner rows only |
| epoch retraining of the top 2 model keys per system, budget and fold | `90_p7_inner.py epochs` | inner pairs of that fold |
| final selection (epoch rule, size budgets, fallback order) | `91_p7_select.py <ds> final` | inner rows only |
| outer refit and single test evaluation | `92_p7_outer.py` | outer fit, outer validation (calibration), outer test (scored once) |
| tables | `93_p7_tables.py` | outer results |

Runners: `scripts/p7_inner_run.sh`, `scripts/p7_rest_run.sh`.

## Fixed choices

- Candidate grid: Phase 6's (PHASE6_PROTOCOL.md), with the code's XGBoost
  grid n_estimators {10, 30, 100}.
- Scores: clipped, unclipped, zcal (one-vote floor), range, Platt (banks);
  rules global, margin, class-conditional, relative margin (unclipped);
  architectures single_mc, single_banks, two_stage. All fitted on the cal
  half of known inner validation rows.
- Objective: J = harmonic mean(pseudo-unknown recall, known-attack macro F1)
  at 5% on (cal, sel) halves, mean over eligible inner families (>= 30
  pseudo-unknown rows). Tie rule 0.005, smallest pipeline.
- Exclusion: a candidate infeasible at any budget in any inner run of the
  fold.
- Epochs (audit A13): checkpoints {1, 2, 5, 10}; per (model, decision) the
  smallest checkpoint within 0.005 of its best J; checkpoint 20 omitted for
  compute (deviation from the diagnostic set {1, 2, 5, 10, 20}, decided
  before any Phase 7 result).
- Size: encoder + compact model + rejection state, the largest over inner
  runs (selection) and over seeds (outer); over-budget outer candidates are
  discarded unevaluated, next in order.
- Infeasible outer calibration (audit A12): next inner-ranked decision of
  the same trained model that is feasible on outer validation; otherwise
  failed; all counted and marked, never averaged away.
- Matched variant: unrestricted picks retrained on one balanced sample
  S_bal per fold (indices saved), no class weights.
- Aggregation: family average per seed, mean ± SD over seeds; paired tests
  over families (Wilcoxon, descriptive).
- `TM_LEGACY_DECISIONS` must be unset; 90 and 92 assert it.

## Deviations

- Checkpoint 20 omitted from the epoch search (compute; decided before any
  Phase 7 result; see "Fixed choices").
- Compute platform (2026-12-21, before any UNSW-NB15 outer result): to
  finish in time, the UNSW-NB15 epoch retraining of 26 of the 36 inner pairs (the other
  10 ran on the laptop and their `epochs.json` were copied to the VM; the
  epoch work was split between machines with lock directories, so each pair
  was trained once),
  the UNSW-NB15 final selection and the UNSW-NB15 outer refit/evaluation ran
  on a Google Cloud n2-standard-32 VM (Ubuntu 22.04, x86-64) with the same
  code and the same pinned package versions (`scripts/vm_setup.sh`,
  `scripts/vm_run.sh`, `scripts/vm_tail.sh`, `scripts/p7_mac_ep.sh`); everything else ran on the Apple-silicon laptop.
  Check: training a TM with the pipeline's own code path (`np.random.seed`,
  `banks.make_tm`, 3 epochs) gives an identical extracted model and
  identical predictions on both platforms (`scripts/xplat_check.py`, hashes
  0a2819f9d8417904 / 7e79c8b778882da5 on both). Run times on the two
  platforms are not comparable; UNSW-NB15 timings come from the VM. The
  number of worker processes (`DC_WORKERS`) differed between runs; it
  changes only parallelism, not results.
- Incident (2026-12-21, UNSW-NB15 outer): the first outer launch on the VM
  stopped while loading data, before any model was trained, because the
  `*_none` data folders contain absolute symlinks to the laptop's home
  directory. `/Users/vikram` was linked to the VM home (all 36 link
  targets verified present), the two partial outer folders were deleted,
  and the outer stage was restarted from scratch (`scripts/vm_outer.sh`).
  No outer result existed before the restart.
  In that restart the Backdoor process lost all its pool workers in the
  first minutes (no worker process remained and the parent made no
  progress for two hours; a `multiprocessing.Pool` does not recover a lost
  task). It was killed and Backdoor was rerun from scratch with 12
  workers; no Backdoor result had been written. Seeds are set per model in
  fresh processes, so the rerun is not affected by the failed attempt.

## Addendum (2026-12-20, 15:40): criteria for observations (i)–(vi)

Fixed before any Phase 7 outer result exists (no outer JSON had been
written). Implemented in `scripts/97_p7_observations.py`. Unit: held-out
family (seed-averaged); paired Wilcoxon signed-rank test over families,
two-sided, alpha 0.05 (descriptive; CICIDS2017 has only 6 families, so it
cannot reach significance below p = 0.03). Default setting: rejection
budget 5%, unrestricted size. Each observation is labelled **confirmed**
(criterion holds on both datasets), **dataset-dependent** (holds on one),
or **not supported** (holds on neither).

| obs. | statement | comparison | criterion |
|---|---|---|---|
| (i) | TM banks competitive with conventional classifiers on unknown detection under matched Boolean representations | matched variant 'm': TM_banks_single vs each of RF_boolean, XGB_boolean; unknown recall and unknown F1 | mean family difference ≥ −5 points and not significantly worse, against both trees, on both metrics |
| (ii) | conventional classifiers better at known-attack classification | model-specific 'p': best of the four trees vs best of the three TM systems (best = highest family-average); known-attack F1 | tree better on the family average and in ≥ 2/3 of families |
| (iii) | Boolean representation contributes to differences | 'p': RF_continuous vs RF_boolean, XGB_continuous vs XGB_boolean; closed-set F1 and unknown recall | for at least one tree, \|mean difference\| ≥ 0.02 F1 or ≥ 5 points recall, with the same sign in ≥ 2/3 of families |
| (iv) | two-stage effectiveness depends on dataset and family | 'p': OpenSATM_two_stage vs TM_banks_single; unknown recall | supported if the sign of the family-average difference differs between datasets, or within a dataset each sign occurs in ≥ 2 families |
| (v) | saturation and rejection mechanisms influence open-set detection | (a) 'p', TM systems: Spearman correlation over (system, family) of unknown-row saturation vs unknown recall; (b) known rejection on test vs nominal 5% | \|rho\| ≥ 0.5 or test rejection off by ≥ 2 points on average; mechanism dependence also reported from R2.9 (not re-tested) |
| (vi) | TM models offer meaningful performance–compactness trade-offs | 'p': J at 5% vs size budget | a TM system lies on the (size, J) Pareto front of the seven systems at some budget, and its J at that budget is within 0.05 of the best system's J at that budget |

Each comparison reports n families, mean difference, wins/losses and p.
Confirmed findings and plausible explanations are kept in separate lists in
PHASE6_RESULTS.md.

## Addendum (2026-12-22): size accounting of fallbacks and use of outer-test scores

Added after the supervisor's review, after all Phase 7 results existed; it
changes no result.

- **Fallback sizes.** `92_p7_outer.py` recorded each seed's pipeline size
  with the rejection state of the *primary* decision, also for a seed and
  rejection budget at which an infeasible calibration made it use a
  same-model fallback decision. `scripts/98_p7_size_check.py` recomputes
  every evaluated case with the decision actually used (no retraining, no
  test metric read): 9,450 cases checked, 15 used a fallback (all at the 1%
  budget on CICIDS2017; Bot / OpenSATM and BruteForce / TM multi-class), and
  in each the actual pipeline is 44 bytes smaller than recorded (a
  class-conditional rule replaced by a global one). No size budget is
  violated and no result changes (`results/phase7/size_check.json`). The
  code now records `size_pipeline_used` per seed and rejection budget, and
  skips a fallback whose own rejection state would exceed the size budget.
- **Outer-test scores and selection.** `TMScored` computes the outer-test
  votes when a trained model is loaded, which can happen before the size
  check of a later candidate in the fallback order. These scores are not
  read by any selection step: the size check uses serialised sizes only;
  the feasibility of a decision (and hence any fallback) is decided by the
  calibrator on the outer validation rows before `pred()` is applied to the
  test scores; configurations, epochs, scores, rules and fallback orders
  come from `91_p7_select.py`, which reads only the inner pair directories
  (`grid.json`, `epochs.json`). No outer-test metric influences any choice.
- **Raw verification output (2026-12-23).** `98_p7_size_check.py` also
  writes `results/phase7/size_check_records.csv`: one row for each of the
  9,450 evaluated records (9,435 primary, 15 fallback) with the recorded
  pipeline size, its decomposition into model bytes, rejection-state bytes
  of the primary decision and the remaining encoder bytes, the
  rejection-state bytes of the decision actually used, the actual pipeline
  size, the size budget and whether it is met. All 9,450 records are within
  their size budget; the derived encoder size is identical for every system
  and record of a fold, as expected for a shared encoder.
