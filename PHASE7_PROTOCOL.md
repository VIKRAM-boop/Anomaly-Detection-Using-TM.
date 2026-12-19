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

None yet.
