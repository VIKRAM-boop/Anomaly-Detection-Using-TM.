# Phase 6 and Phase 7 — results (revision 2)

This document reports the final, fully corrected evaluation (Phase 7,
first section) and, unchanged below it, the three Phase 6 tasks after the
corrections requested on the first results.

- **Protocol.** The protocol, objective and grids were fixed in advance in
  `PHASE6_PROTOCOL.md`. The corrections (rules R1–R5) were added there
  before any revised result was produced.
- **Sources.** Every number below is regenerated from the raw outputs in
  `results/phase6/` by `scripts/58_phase6_tables.py`. The full tables are
  in `PHASE6_TABLES.md`; the commands, environment and execution order are
  in `REPRODUCE_PHASE6.md`.
- **Conventions.** Unless stated otherwise, a result is the family average
  over the outer folds at the 5% validation-held-out budget. It is given as
  mean ± sd over the five seeds 7, 42, 99, 1234 and 2024.

## Phase 7: final corrected nested LOAFO evaluation

Phase 7 is the final evaluation requested after the implementation audit.
**It replaces the Phase 6 numbers as the principal results.** The Phase 6
sections below are kept unchanged, as the record of the original run and
its retrospective correction.

- **Protocol.** `PHASE7_PROTOCOL.md`, written before any Phase 7 selection
  or outer result. The criteria for observations (i)–(vi) were added to it
  (addendum, 2026-12-20 15:40) before any outer result existed. Deviations
  and incidents are listed there (checkpoint 20 omitted; UNSW-NB15 work
  moved to a cloud VM, with a cross-platform determinism check; one
  restarted outer stage, before any result had been written).
- **Corrections in force.** All audit items A1–A13
  (`TM_IMPLEMENTATION_AUDIT.md`): no score perturbation; floor budgets with
  strict ties; enforced class-conditional budgets; zcal fitted on clean
  scores with a one-vote floor; training configuration honoured;
  infeasible calibrations reported, with validation-only fallbacks and
  counts; epochs chosen from {1, 2, 5, 10} by the tolerance rule.
  `TM_LEGACY_DECISIONS` is unset (asserted by the scripts).
- **Design.** Nested LOAFO on every family evaluated in Phase 6
  (UNSW-NB15 9, CICIDS2017 6).
  - Inner loop: every unordered pair of training-period families as
    pseudo-unknowns (both removed from training); configuration, epoch,
    score, rule and architecture chosen by mean inner J at 5%.
  - Outer: refit on all known classes; thresholds on known outer
    validation rows; outer test scored once; five seeds (7, 42, 99, 1234,
    2024).
  - Seven systems, kept separate: multi-class TM (TM_mc_single),
    single-stage TM banks (TM_banks_single), two-stage OpenSATM, and RF and
    XGBoost on the same Boolean literals (`*_boolean`) and on continuous
    features (`*_continuous`).
  - Two training-data variants: model-specific recipe (p) and strictly
    matched balanced sample (m, the unrestricted picks retrained on one
    shared sample per fold).
- **Sources.** Raw outer results per family, selections, gzipped inner
  results and logs: `results/phase7/`. Tables:
  `results/phase7/PHASE7_TABLES.md` (`scripts/93_p7_tables.py`).
  Observation tests: `results/phase7/OBSERVATIONS.md`
  (`scripts/97_p7_observations.py`). Figures: `results/phase7/figures/fig4–7`
  (`scripts/96_p7_figures.py`). Every number below comes from these files.
- **Conventions.** As in Phase 6: family average over held-out families,
  mean ± sd over five seeds; 5% rejection budget, unrestricted size, model-
  specific training data (p) unless stated. Paired tests use the held-out
  family as the unit (seed-averaged first); they are descriptive (with 6
  families the smallest attainable two-sided p is 0.031).
- **Completeness.** At the 5% budget every family × seed run of every
  system is a primary run (UNSW-NB15 45/0/0, CICIDS2017 30/0/0 per
  system). Fallbacks occur only at 1% on CICIDS2017 (multi-class TM 2 of
  30, OpenSATM 1 of 30); no run failed; no size budget was infeasible.

### P7 results at a glance (5%, unrestricted, p)

| system | UNSW-NB15 unknown recall % | UNSW-NB15 known-attack F1 | CICIDS2017 unknown recall % | CICIDS2017 known-attack F1 |
|---|---|---|---|---|
| TM multi-class | 58.1 ± 6.6 | 0.351 ± 0.004 | 77.4 ± 8.1 | 0.799 ± 0.016 |
| TM banks | 60.6 ± 5.6 | 0.348 ± 0.008 | 74.3 ± 4.5 | 0.756 ± 0.018 |
| OpenSATM | 68.1 ± 4.4 | 0.340 ± 0.005 | 18.4 ± 7.1 | 0.684 ± 0.024 |
| RF Boolean | 81.7 ± 3.0 | 0.352 ± 0.002 | 88.3 ± 7.2 | 0.745 ± 0.017 |
| XGB Boolean | 73.1 ± 1.2 | 0.302 ± 0.003 | 65.1 ± 4.3 | 0.800 ± 0.004 |
| RF continuous | 88.1 ± 1.1 | 0.446 ± 0.003 | 21.7 ± 10.0 | 0.813 ± 0.013 |
| XGB continuous | 89.3 ± 0.3 | 0.442 ± 0.002 | 71.6 ± 7.1 | 0.853 ± 0.010 |

1. **UNSW-NB15: the trees lead, and the continuous trees lead most.**
   - XGBoost and RF on continuous features detect 89.3% and 88.1% of
     unknown-family records, with known-attack F1 0.44; the TM systems
     reach 58–68% with known-attack F1 0.34–0.35.
   - On the same Boolean literals, RF (81.7%) and XGBoost (73.1%) are
     also ahead of the TM systems in unknown recall, but not in known-attack
     F1 (RF Boolean 0.352, XGB Boolean 0.302, TM 0.340–0.351).
   - OpenSATM is the best TM system on UNSW-NB15 (68.1% vs 58.1% and
     60.6%); its gate sends only 6.0% of unknown records to Normal on
     average.
   - No TM system leads on any single UNSW-NB15 family (P7.6). The Phase 6
     exception, Reconnaissance, does not hold: TM banks 51.1%, OpenSATM
     58.3%, RF Boolean 64.6%, RF continuous 72.8%.
2. **CICIDS2017: the single-stage TMs are competitive, OpenSATM fails.**
   - RF Boolean leads (88.3 ± 7.2%). The multi-class TM (77.4 ± 8.1%) and
     the banks (74.3 ± 4.5%) are next, ahead of XGB continuous
     (71.6 ± 7.1%) and XGB Boolean (65.1 ± 4.3%). Over families none of
     these differences is significant (P7.8; e.g. TM multi-class − RF
     Boolean −10.9 points, 2 families higher / 4 lower, p = 0.56).
   - Known-attack F1: XGB continuous 0.853 is best; the multi-class TM
     (0.799) equals XGB Boolean (0.800) and is above RF Boolean (0.745).
   - OpenSATM reaches 18.4 ± 7.1%: its Normal gate passes 50.7% of the
     unknown records as Normal (94% of Bot, 99% of BruteForce).
   - RF on continuous features also fails (21.7%): it labels 67.3% of
     unknown records Normal. On the Boolean literals the same RF reaches
     88.3%.
   - Bot and DDoS are the hard families for most systems (P7.6).
3. **Size budgets hardly bind.** Every system is at or near its
   unrestricted result at 128 KB (P7.4); the largest change is UNSW-NB15
   RF continuous (84.6% at 128 KB, 88.1% unrestricted). As in Phase 6, size
   does not separate the systems.
4. **Matched vs model-specific training data changes little** (P7.5): at
   most 1.6 points of unknown recall for any TM system, and the ranking of
   systems is the same under both. The largest change is RF continuous on
   CICIDS2017 (35.7% matched vs 21.7%).
5. **Rejection budgets are met on test data on UNSW-NB15** (known-row
   rejection 4.2–5.0% at a nominal 5%), **less well on CICIDS2017**
   (0.6–7.8%); distributional differences between the outer validation
   and test periods introduced by the per-class split may contribute
   (not tested).
6. **Cost.** TM pipelines are small (CICIDS2017 43–121 KB, UNSW-NB15
   42–341 KB), comparable to XGBoost and smaller than RF on UNSW-NB15.
   Per-row scoring latency in this implementation is 38–89 µs for the TM
   systems vs 1–3 µs for the trees (UNSW-NB15 timings from the VM,
   CICIDS2017 from the laptop; not comparable across datasets).

### Observations (i)–(vi): tested

Criteria fixed before any outer result (PHASE7_PROTOCOL.md, addendum).
Full output: `results/phase7/OBSERVATIONS.md`. A verdict is
**confirmed** if the criterion holds on both datasets,
**dataset-dependent** if on one, **not supported** if on neither.

| obs. | statement | UNSW-NB15 | CICIDS2017 | verdict |
|---|---|---|---|---|
| (i) | TM banks competitive with conventional classifiers on unknown detection under matched Boolean representations | no: −21.1 points recall vs RF Boolean (unknown F1 −1.3, 1/8 families, p = 0.039), −12.7 vs XGB Boolean | no: −11.5 vs RF Boolean (F1 −12.9, 1/5 families); holds vs XGB Boolean (+10.6) | **not supported** |
| (ii) | conventional classifiers better at known-attack classification | holds: RF continuous − TM multi-class +0.095, 8/1 families, p = 0.008 | holds: XGB continuous − TM multi-class +0.055, 5/1, p = 0.22 | **confirmed** |
| (iii) | Boolean representation contributes to the differences | holds: continuous − Boolean closed-set F1 +0.081 (RF) and +0.071 (XGB), 9/0; XGB recall +16.2 points, 7/2 | holds: closed-set F1 +0.041 (RF, 5/1), +0.100 (XGB, 6/0); RF recall −66.7 points (0/6) | **confirmed** |
| (iv) | two-stage effectiveness depends on dataset and family | OpenSATM − TM banks +7.5 points, 4/5 families | −55.9 points, 0/6 | **supported** |
| (v) | score saturation and rejection mechanisms influence open-set detection | no: ρ = −0.27, rejection off by 0.41 points | holds: ρ = 0.56 (see below); rejection off by 1.94 points | **dataset-dependent** |
| (vi) | TM models offer meaningful performance–compactness trade-offs | no: TM banks on the Pareto front at 128 KB (41 KB, J 0.427) but 0.16 below the best J at that budget | no: no TM system on the front | **not supported** |

#### Confirmed findings (shown directly by the Phase 7 tests)

1. **Known-attack classification: the conventional classifiers are better
   (ii).** The best tree beats the best TM system on known-attack F1 on
   both datasets, in 8 of 9 UNSW-NB15 and 5 of 6 CICIDS2017 families.
   On the same Boolean literals the gap is smaller and not consistent: the
   multi-class TM equals XGB Boolean on CICIDS2017 (0.799 vs 0.800) and is
   above it on UNSW-NB15 (0.351 vs 0.302).
2. **The Boolean representation matters for the trees (iii).** On both
   datasets, continuous features give the trees higher closed-set F1 than
   the Boolean literals in every UNSW-NB15 family and in 5–6 of 6
   CICIDS2017 families. Its effect on unknown recall has no fixed sign:
   continuous XGB gains 16.2 points on UNSW-NB15, while continuous RF
   loses 66.7 points on CICIDS2017 (it labels unseen attacks Normal).
3. **The two-stage architecture's effect depends on the dataset (iv).**
   OpenSATM is 7.5 points better than the single-stage banks on
   UNSW-NB15 on average (better on 4 families, worse on 5) and 55.9
   points worse on every CICIDS2017 family. On CICIDS2017 its gate passes
   50.7% of unknown records as Normal; on UNSW-NB15 6.0%.
4. **Under matched Boolean data the TM banks are not competitive with RF
   on unknown detection (i, not supported).** They trail RF Boolean on
   both datasets (−21.1 and −11.5 points of unknown recall). Against XGB
   Boolean they are ahead on CICIDS2017 (+10.6) and behind on UNSW-NB15
   (−12.7), so the criterion (competitive against both trees on both
   datasets) fails.
5. **No TM system offers a better size–performance trade-off (vi, not
   supported).** On UNSW-NB15 the TM banks are on the (size, J) Pareto
   front at 128 KB (41 KB, J 0.427), but their J is 0.16 below the best
   system at that budget (RF continuous, 0.589 at 109 KB). On CICIDS2017
   RF Boolean (22 KB, J 0.772) dominates every TM system; the multi-class TM (72 KB, J 0.747) is within 0.03 but larger.
6. **Saturation is ubiquitous but does not explain the differences (v,
   dataset-dependent).** The single-stage TMs have votes beyond ±T on 100%
   of rows on both datasets, at every family, yet reach 74–77% unknown
   recall on CICIDS2017. The CICIDS2017 correlation (ρ = 0.56 over 18
   system × family points) comes from the difference between OpenSATM and
   the single-stage systems: within the single-stage systems saturation is
   constant, and within OpenSATM ρ = −0.35. On UNSW-NB15 ρ = −0.27. The
   test-set rejection rate stays within 0.4 (UNSW-NB15) and 1.9
   (CICIDS2017) points of the nominal 5% on average, below the 2-point
   criterion; the CICIDS2017 criterion is met only through ρ.

#### Plausible explanations (consistent with the results, not isolated)

- **The gate's failure on CICIDS2017 is a property of the data.** The
  held-out CICIDS2017 families (Bot, BruteForce, WebAttack in particular)
  are scored as Normal by the Normal bank, while UNSW-NB15 families are
  not. Combined with the diagnostic result that single-stage banks on the
  same models reach 98.7–100% on the CICIDS2017 pairs (audit R2.9), this
  points to Normal–attack overlap rather than to the bank models. Not
  isolated.
- **Continuous RF on CICIDS2017 is over-confident on Normal.** It assigns
  unseen attacks to Normal with high probability (67% of unknown records),
  whereas its Boolean counterpart rejects them. The quantile ladder may
  remove the fine-grained cues that let a deep forest be confident; not
  tested.
- **The TM's known-attack deficit on UNSW-NB15 is partly the
  representation.** The trees lose 0.07–0.08 closed-set F1 when moved
  from continuous to Boolean inputs, which is of the same order as the
  TM's gap to the continuous trees (0.08–0.14). On Boolean inputs the
  TM is within 0.05 of RF Boolean on closed-set F1. A better Boolean
  encoding might help all Boolean models; not tested.
- **Ties at the threshold lower the rejection of coarse scores.** Tied
  calibration rows at θ are numerous for the TM systems (e.g. 66,392
  multi-class on UNSW-NB15), and ties are kept (never rejected). This
  explains test rejections below the budget, but its effect on recall was
  not separated.

### Original vs retrospective vs fully corrected (P7.9)

Unknown recall at 5%, unrestricted, family average. Phase 6 "TM" chose
among all TM architectures and Phase 6 "RF"/"XGBoost" among both
representations, so each is compared with the closest Phase 7 systems.

| | Phase 6 (original) | retrospective (A10, selection only) | Phase 7 (fully corrected) |
|---|---|---|---|
| UNSW-NB15 TM | 67.3 ± 4.1 | unchanged | multi-class 58.1 ± 6.6, banks 60.6 ± 5.6 |
| UNSW-NB15 OpenSATM | 66.3 ± 2.7 | unchanged | 68.1 ± 4.4 |
| UNSW-NB15 RF | 87.8 ± 0.5 | unchanged | Boolean 81.7 ± 3.0, continuous 88.1 ± 1.1 |
| UNSW-NB15 XGBoost | 89.3 ± 0.3 | unchanged | Boolean 73.1 ± 1.2, continuous 89.3 ± 0.3 |
| CICIDS2017 TM | 60.3 ± 8.0 | 70.0 ± 5.4 | multi-class 77.4 ± 8.1, banks 74.3 ± 4.5 |
| CICIDS2017 OpenSATM | 4.9 ± 4.2 | 0.8 ± 0.8 | 18.4 ± 7.1 |
| CICIDS2017 RF | 87.6 ± 6.5 | unchanged | Boolean 88.3 ± 7.2, continuous 21.7 ± 10.0 |
| CICIDS2017 XGBoost | 57.0 ± 4.7 | unchanged | Boolean 65.1 ± 4.3, continuous 71.6 ± 7.1 |

- **CICIDS2017.** The corrections raise the single-stage TM in two steps:
  60.3% → 70.0% (selection restricted to budget-feasible candidates) →
  77.4% (all corrections, separate systems, epoch selection, more scores).
  Only the first step (exact-budget selection with the Phase 6 models) was
  measured in isolation; the second combines several changes (no
  perturbation, corrected standardisation, exact calibration budgets,
  epoch selection, revised model and rule selection) whose individual
  effects were not isolated. The TM is now second to RF Boolean rather
  than tied with XGBoost; RF Boolean's lead comes with a higher observed
  known-test rejection (7.8% vs 5.0% at a nominal 5%).
- **UNSW-NB15.** The fully corrected single-stage TMs are about 7–9
  points *below* the original Phase 6 TM (67.3%); the best Phase 7 TM
  system, OpenSATM (68.1%), matches it. The Phase 6 TM was the best of
  all TM architectures per fold, and its decisions were partly settled by
  the tie-breaking perturbation (A6); Phase 7 selects each system
  separately with deterministic ties. Which change accounts for the
  difference was not isolated. The trees' ranking is unchanged, and the
  gap between the TM systems and the best trees is 21–31 points, as in
  Phase 6.
- **The comparison is retrospective.** The audit and Phase 7 were done
  after the Phase 6 outer results had been seen. Every Phase 7 choice was
  made on inner validation data and the protocol and criteria were fixed
  before any Phase 7 outer result, but the candidate grids, architectures
  and questions were shaped by the earlier results. Phase 7 is therefore a
  corrected re-evaluation, not a blind test.

### What Phase 7 changes in the Phase 6 conclusions

| Phase 6 conclusion | Phase 7 |
|---|---|
| UNSW-NB15: RF and XGBoost detect more unknown families than the TM at every size budget | holds; the margin is largest for the continuous trees; on Boolean literals XGBoost is closer (73.1% vs 68.1% for OpenSATM) |
| UNSW-NB15: TM leads on Reconnaissance | no longer: RF (Boolean and continuous) is ahead; OpenSATM 58.3%, TM banks 51.1% |
| CICIDS2017: RF best; TM and XGBoost not separable (retrospectively: TM ahead of XGBoost) | RF Boolean best; both single-stage TMs ahead of both XGBoost variants on the family average, not significantly |
| CICIDS2017: OpenSATM fails because of its Normal gate | holds (18.4%; 50.7% of unknowns passed as Normal) |
| size budgets hardly bind | holds |
| score saturation is real but does not limit detection | holds; observation (v) is dataset-dependent and the CICIDS2017 correlation is a between-system effect |
| efficiency: TM pipelines small, inference slower | holds |

---

### Review revision (2026-12-22): added tables, figures and checks

- `results/phase7/MANUSCRIPT_TABLES.md` (`scripts/99_p7_manuscript_tables.py`):
  every system with closed-set macro-F1, known-attack macro-F1, unknown
  recall / precision / F1, AUROC, AUPRC and known rejection on calibration
  and on test rows, for the model-specific and the strictly matched
  variants at 1/5/10%; paired matched comparisons (TM vs Boolean trees) per
  held-out family; per-family matched-minus-model-specific unknown recall.
  Under matched Boolean inputs the TMs are below RF on both datasets in
  unknown recall but within 0.06 of the Boolean trees in known-attack F1;
  sampling changes single families by up to 51.6 points (TM banks, UNSW-NB15
  Exploits) although family averages move by ≤ 1.6 points.
- `results/phase7/size_check.json` (`scripts/98_p7_size_check.py`): pipeline
  sizes of the 15 fallback cases recomputed with the decision actually used;
  all 44 bytes smaller than recorded, no budget violated, no result changed
  (`PHASE7_PROTOCOL.md`, addendum 2026-12-22).
- Figures: fig6 now plots unknown recall against the *observed* known-test
  rejection at β = 1/5/10%; fig5 has seed-SD error bars; fig7 is labelled as
  outer-test J.

## Phase 6 summary (original run; Phase 7 above supersedes it where they differ)

1. **The corrections change little.**
   - **Five seeds.** UNSW-NB15 results move by at most 3.3 points of
     unknown recall.
   - **Strict size budgets.**
     - Selection now uses the largest inner pipeline, and every refitted
       outer pipeline is verified.
     - This removed every budget overrun of the first run. It needed a
       fallback on 3 of 300 CICIDS2017 picks and none on UNSW-NB15.
     - No budget is infeasible.
   - **One visible change.** On CICIDS2017 the single-stage TM's unknown
     recall falls from 64.5% to 60.3%. This comes entirely from the two
     added seeds. The first three seeds reproduce 64.5% exactly.
2. **UNSW-NB15.** RF and XGBoost detect more unknown families than the TM
   at every size budget:
   - unknown recall: 83–90% for the trees, 66–70% for the TM systems;
   - known-attack F1: 0.44–0.46 vs 0.30–0.34.

   The TM systems do better on one family only, Reconnaissance: TM 52%,
   OpenSATM 80%, RF 34%, XGBoost 46%.
3. **CICIDS2017.**
   - RF is best: 87.6 ± 6.5% unknown recall.
   - The single-stage TM (60.3 ± 8.0%) and XGBoost (57.0 ± 4.7%) cannot be
     separated across seeds. XGBoost has the higher known-attack F1 (0.810
     vs 0.777).
   - The two-stage OpenSATM fails (2–10%), because its Normal gate passes
     new attacks as Normal.
   - *Retrospective correction (TM implementation audit, revision 2):*
     with selection restricted to budget-feasible candidates (exact row
     counts), the single-stage TM's CICIDS2017 unknown recall is
     **70.0 ± 5.4%** (was 60.3 ± 8.0%; known-attack F1 0.791, AUROC 0.893).
     The TM is then ahead of XGBoost on every seed, by 1.5–23.7 points.
     OpenSATM's range becomes 1–9%. See "Addendum: rejection-budget
     correction" under Task 3.
4. **Size budgets hardly bind.** Every system is at or near its best result
   at 128 KB. Size does not separate the systems.
5. **Score saturation (Task 2) is real but is not what limits detection.**
   - Clipping settles 14–16% of two-stage decisions by tie-break, and up to
     66% for the multi-class TM.
   - Unclipped scores remove the ties but change unknown recall by at most
     1.4 points for the SMOTE-trained banks. The gains are larger without
     SMOTE: two-stage TM 52.2% → 57.7%, multi-class TM 46.0% → 55.2%.
   - Rejection explanations do not become more faithful.
6. **Inference cost.**
   - With this implementation, which evaluates TM clauses in NumPy rather
     than with bit-parallel kernels, the TM is the slowest model in batch
     throughput:
     - TM: 10–41k rows/s;
     - XGBoost: 86–668k rows/s;
     - RF: 0.2–2.8M rows/s.
   - The TM also uses the most working memory: 32–73 MB above load, 228 MB
     for its 564 KB model.
   - Its pipelines are small (15–155 KB), comparable to XGBoost and smaller
     than most RF pipelines.
   - End-to-end single-row latency is about 0.2–3 ms for every system, and
     is dominated by encoding and Python overhead.
7. **CICIDS2017 chronology.**
   - A globally chronological split was examined and is infeasible: each
     attack family lies inside a single block of a few hours on one day,
     so every global cut leaves 0 of 6 folds usable.
   - The per-class split is therefore kept, as a stated limitation.
   - It is not an evaluation on future traffic.

---

## Revision 1: what was corrected, where, and its effect

| request | correction | code | effect |
|---|---|---|---|
| five seeds | Outer refits and Task 2 use seeds 7, 42, 99, 1234 and 2024 for TM, OpenSATM, RF and XGBoost. The Phase 5 models for seeds 99 and 2024 were trained with the unchanged Phase 5 commands. Inner selection and its hyperparameter search are unchanged (seed 42). | `55_outer_refit.py` `SEEDS`; `50_score_votes.py`, `53_score_mechanisms.py` `SEEDS` and `per_seed`; `32_explain_compare.py` `TM_EXPLAIN_SEEDS` | see "Before and after" |
| eligibility on the largest inner size | A candidate is eligible only if its largest inner pipeline fits (v1 used the mean). | `54_nested_select.py` `main` (`size_max`, line 140) | changed 3 of 180 UNSW-NB15 picks, 0 of 120 CICIDS2017 picks |
| count every inference component | Pipeline = refitted encoder + compact model + rejection and calibration state (gate threshold, rule thresholds per class, zcal mean and sd). The state is sized as incompressible float64 values. Serialisation is the same for every system: pickle protocol 5 + LZMA preset 9. | `54_nested_select.py` `rejection_bytes`; `55_outer_refit.py` `outer_encoder`, `encoder_info`, `tree_fit`; `phase6_encoders.py` | sizes in the before/after table |
| verify the refitted size, predefined fallback | Each selected configuration is refitted for all 5 seeds and its actual pipeline sized. If the largest seed exceeds the budget, it is discarded without being evaluated and the next one in the fixed inner ranking is tried; if none fits, the result is "infeasible_refit". Outer test results are never used to choose. | `54_nested_select.py` `rank` (stored as `fallback`); `55_outer_refit.py` `main`, lines 364–460 | 3 fallbacks (CICIDS2017), 0 infeasible |
| encoder verification | The refitted outer encoders reproduce the stored boolean and continuous test encodings exactly for every fold, or the run stops. | `55_outer_refit.py` `encoder_info` | all 15 folds verified |
| thresholds and rejection statistics | Calibrated thresholds, including the gate τ_B, are stored for every fold, configuration and seed, with rejection counts. | `55_outer_refit.py` `tm_decisions`, `tree_eval` | `outer_cache_v2.json`, `csv/thresholds_<ds>.csv` |
| benchmark | Both datasets, several folds and seeds. Model-only and end-to-end are measured separately, with warm-ups, repeats, one thread, fixed batch size, and peak memory measured from the post-load baseline. | `56_size_benchmark.py` (`child`, `main`) | "Inference cost" |
| CICIDS2017 chronology | A global time split was tested for feasibility. | `59_cicids_global_chrono.py` | infeasible; per-class split kept as a limitation |
| raw outputs and regeneration | All raw outputs are exported into `results/phase6/`. Tables and figures are rebuilt from them alone. | `60_export_results.py`, `58_phase6_tables.py`, `57_phase6_report.py` | this document and `PHASE6_TABLES.md` |

The version-1 outputs are kept as the "before" results:
`selection_v1_meansize.json`, `outer_v1_3seed_meansize.json`,
`outer_cache_v1.json` and `benchmark_v1.json`.

---

## Task 1 — nested open-set validation

### What was run

- **Outer folds.** For each outer family u, u is removed from everything:
  training, encoder fitting, window features, tuning, calibration and
  selection.
- **Inner folds.** For each other family v, the models are trained with
  both u and v removed, and v's validation-period rows act as
  pseudo-unknowns.
  - A family is eligible as a pseudo-unknown only with at least 30 such
    rows.
  - Worms (UNSW-NB15) and WebAttack (CICIDS2017) are never pseudo-unknowns,
    but they are still outer folds.
- **One run per pair.** Each unordered pair is one run (51): 36 UNSW-NB15
  pairs and 15 CICIDS2017 pairs, all with seed 42.
- **Objective, fixed in advance.** J is the harmonic mean of pseudo-unknown
  recall and known-attack macro F1, at the 5% budget, averaged over the
  eligible inner families.
  - Candidates within 0.005 of the best J are tied, and the smallest
    largest-inner pipeline among them wins (54).
  - Applying the rule repeatedly gives the fixed fallback ranking.
- **Outer refit.** The selected configuration is retrained on the full
  outer training data for the five seeds. Its size is verified, and it is
  evaluated once on u's test rows (55).
- **Candidates:**
  - TM:
    - banks or multi-class, SMOTE or none;
    - clauses {100, 300, 1000, 3000} × T/clauses {0.05, 0.25};
    - architecture: two-stage, single-stage over banks, or multi-class;
    - score: clipped, unclipped or zcal;
    - rule: global, classcond or margin.
  - RF: n_estimators {10, 30, 100} × max_leaf_nodes {64, 512, 4096, none}.
  - XGBoost: n_estimators {10, 30, 100} × max_depth {3, 6}.
  - Trees run on both the boolean and the continuous representation.
- **Window features** use completed flows only, with both held-out
  families removed for training-side rows. CICIDS2017 outer data were
  rebuilt this way (`data_cic6`).

### Selected hyperparameters (after the strict size check)

Counts are over all outer folds and the five size budgets: UNSW-NB15
9 × 5 = 45 per system, CICIDS2017 6 × 5 = 30 per system. The selected
configuration for every fold and budget, with its inner J and its sizes, is
in `PHASE6_TABLES.md` and `results/phase6/csv/selection_<ds>.csv`.

| | UNSW-NB15, TM | UNSW-NB15, OpenSATM | CICIDS2017, TM | CICIDS2017, OpenSATM |
|---|---|---|---|---|
| clauses per class | 300 ×23, 100 ×16, 1000 ×6 | 100 ×29, 300 ×10, 1000 ×6 | 300 ×13, 1000 ×10, 100 ×5, 3000 ×2 | 100 ×14, 300 ×13, 1000 ×2, 3000 ×1 |
| T / clauses | 0.05 ×38, 0.25 ×7 | 0.25 ×32, 0.05 ×13 | 0.05 ×30 | 0.25 ×18, 0.05 ×12 |
| architecture | single-stage banks ×28, two-stage ×12, multi-class ×5 | two-stage | multi-class ×15, single-stage banks ×15 | two-stage |
| score | clipped ×27, unclipped ×14, zcal ×4 | clipped ×37, unclipped ×4, zcal ×4 | clipped ×20, unclipped ×10 | clipped ×21, unclipped ×6, zcal ×3 |
| rule | global ×44, classcond ×1 | global ×42, margin ×2, classcond ×1 | global ×20, classcond ×10 | margin ×16, classcond ×12, global ×2 |
| resampling | none ×23, SMOTE ×22 | SMOTE ×29, none ×16 | SMOTE ×20, none ×10 | SMOTE ×17, none ×13 |

| | UNSW-NB15, RF | UNSW-NB15, XGBoost | CICIDS2017, RF | CICIDS2017, XGBoost |
|---|---|---|---|---|
| size | n_estimators 10 ×33, 30 ×9, 100 ×3; max_leaf_nodes 512 ×29, 4096 ×8, none ×5, 64 ×3 | n_estimators 100 ×23, 30 ×12, 10 ×10; max_depth 6 ×30, 3 ×15 | n_estimators 30 ×20, 100 ×10; max_leaf_nodes 64 ×20, 512 ×5, none ×5 | n_estimators 10 ×20, 30 ×5, 100 ×5; max_depth 6 ×15, 3 ×15 |
| representation | continuous ×45 | continuous ×45 | boolean ×25, continuous ×5 | boolean ×20, continuous ×10 |
| rule | global ×31, margin ×14 | global ×45 | global ×25, margin ×5 | global ×25, margin ×5 |

- The nested loop prefers smaller TMs (100–300 clauses per class) than the
  1000 used in Phases 3–5, with T at 5% of the clause count for the
  single-stage systems.
- On UNSW-NB15 this does not change the outer result much:
  - nested TM: 69.9 ± 3.3% unknown recall at 128 KB;
  - the Phase 5 fixed two-stage TM, re-evaluated on five seeds in Task 2:
    63.6 ± 3.2%.

### CICIDS2017: what its per-class split means

#### A globally chronological split is infeasible (59)

Each class of the Phase 5 CICIDS2017 frame, with its time span:

| class | flows | day | time span (2017) |
|---|---|---|---|
| BruteForce | 6,953 | Tuesday | 07-04 14:17 – 21:04 |
| DoS | 171,779 | Wednesday | 07-05 14:48 – 16:19 |
| WebAttack | 190 | Thursday | 07-06 14:15 – 15:42 |
| Bot | 738 | Friday | 07-07 14:34 – 16:20 |
| PortScan | 159,151 | Friday | 07-07 17:37 – 20:23 |
| DDoS | 95,123 | Friday | 07-07 20:56 – 21:16 |
| Normal | 1,657,693 | Monday–Friday | 07-03 13:55 – 07-07 22:02 |

Each attack family lies inside one block of minutes to a few hours, so any
single global cut puts a whole family on one side. Candidate splits and
their attack-class counts (fit / validation / test):

| global split | BruteForce | DoS | WebAttack | Bot | PortScan | DDoS | feasible folds |
|---|---|---|---|---|---|---|---|
| time quantiles 72/8/20 | 6953 / 0 / 0 | 171779 / 0 / 0 | 190 / 0 / 0 | 0 / 738 / 0 | 0 / 0 / 159151 | 0 / 0 / 95123 | 0 of 6 |
| fit Mon, val first 30% Tue | 0 / 3973 / 2980 | 0 / 0 / 171779 | 0 / 0 / 190 | 0 / 0 / 738 | 0 / 0 / 159151 | 0 / 0 / 95123 | 0 of 6 |
| fit Mon–Tue, val first 30% Wed | 6953 / 0 / 0 | 0 / 56601 / 115178 | 0 / 0 / 190 | 0 / 0 / 738 | 0 / 0 / 159151 | 0 / 0 / 95123 | 0 of 6 |
| fit Mon–Wed, val first 30% Thu | 6953 / 0 / 0 | 171779 / 0 / 0 | 0 / 190 / 0 | 0 / 0 / 738 | 0 / 0 / 159151 | 0 / 0 / 95123 | 0 of 6 |
| fit Mon–Thu, val first 30% Fri | 6953 / 0 / 0 | 171779 / 0 / 0 | 190 / 0 / 0 | 0 / 738 / 0 | 0 / 5 / 159146 | 0 / 0 / 95123 | 0 of 6 |

- **What a fold needs:**
  - at least 30 test rows of the held-out family;
  - at least 100 fit rows of every known attack family.
- **No candidate meets both.** Under the global quantile split:
  - only DDoS and PortScan have unknown test rows;
  - Bot, DDoS and PortScan have no fit rows, so they could not be known
    classes for any other fold.
- **The rule fixed in advance (R4) therefore applies:**
  - the per-class split (each class split 72/8/20 on its own timeline) is
    kept;
  - it is reported as a limitation;
  - it is not described as an evaluation on chronologically future
    traffic.

  The full counts and per-fold checks are in
  `results/phase6/cicids/cicids_global_chrono.json`.

#### What the per-class split implies (52)

- **Window leakage in Phase 5 was negligible.**
  - No known fit/validation row had a held-out family's test-partition
    flow in its 10 s window.
  - Only 0.04–0.07% had a test-partition flow of any class.
  - The Phase 6 rebuild removes even these.
- **Test rows are not later in time than training rows.** The table gives
  the share of class X's test rows that come before the last fit row of
  class Y:

  | test class X | share before Y's last fit row, for Y = |
  |---|---|
  | BruteForce | every other class (100%) |
  | DoS | Bot, DDoS, Normal, PortScan, WebAttack (100%) |
  | WebAttack | Bot, DDoS, Normal, PortScan (100%) |
  | Bot | DDoS, PortScan (100%) |
  | PortScan | DDoS (100%) |
  | Normal | DDoS 92%, PortScan 76%, Bot 38% |

  So on CICIDS2017, "outer test" means held out within each class, not
  later in time. The UNSW-NB15 statements about time order do not carry
  over.
- **The inner loop overstates CICIDS2017 performance.**
  - Mean inner J at 128 KB: XGBoost 0.989, RF 0.975, TM 0.927.
  - Outer unknown recall is much lower: RF 87.6%, TM 60.3%, XGBoost 57.0%.
  - Inner pseudo-unknowns are validation-period rows, close in time to the
    fit period. Outer unknowns are a whole family's test period.
  - On this dataset the inner loop is therefore an optimistic and poorly
    ranked guide. By inner J XGBoost is best; by outer recall it is not.
  - On UNSW-NB15 the inner ranking matches the outer one: inner J is
    0.52–0.53 for the trees and 0.45–0.46 for the TM systems.

---

## Task 2 — TM score saturation and alternative scores

The Phase 5 models are reused, now for five seeds. Their unclipped class
votes were recovered exactly (50): clipping them reproduces the stored
scores bit for bit.

| mechanism | score |
|---|---|
| clipped | Phase 5 score: votes clipped to [−T, T]; bank margin = clip(v1) − clip(v0) |
| unclipped | raw vote margin v1 − v0 |
| normalised | unclipped margin ÷ the bank's active clause weight |
| relmargin | top-two relative margin (s1 − s2) / (\|s1\| + \|s2\| + 1) |
| zcal | per-bank z-score using the validation mean and standard deviation |

### Saturation (share of test rows)

| | UNSW-NB15, any bank at bound | UNSW-NB15, top family at 2T | UNSW-NB15, gate at bound | CICIDS2017, gate at bound |
|---|---|---|---|---|
| Normal | 99.9% | 2.1% | 78.2% | 93.1% |
| known attack | 99.6% | 73.8% | 93.3% | 89.8% |
| unknown | 98.6% | 21.8% | 80.5% | 13.5% |

Banks trained with SMOTE, five seeds. Saturation is close to universal but
still carries signal: known attacks reach the top bound far more often
than unknowns.

### Ties

A tie-settled decision is a row whose raw score occurs on both sides of the
actual (jittered) decision, so the tie-break decides it.

- **Clipped scores:**
  - two-stage TM: 14–16% of test decisions (UNSW-NB15 14.1% SMOTE, 15.5%
    none; CICIDS2017 15.9%);
  - single-stage over banks with the classcond rule: 21–24%;
  - multi-class TM without SMOTE: 51.7% with the global rule, 65.5% with
    classcond.
- **Unclipped or normalised scores:** 0.0–2.8%.

### Detection (5% budget, family average, mean ± sd over 5 seeds)

**UNSW-NB15**

| system | unknown recall % | precision % | known-attack F1 | AUROC | tie-settled % |
|---|---|---|---|---|---|
| two-stage SMOTE clipped global (Phase 5) | 63.6 ± 3.2 | 11.9 ± 2.3 | 0.338 | 0.827 | 14.1 |
| two-stage SMOTE unclipped global | 65.0 ± 3.6 | 11.6 ± 2.3 | 0.314 | 0.797 | 0.2 |
| two-stage SMOTE normalised global | 64.4 ± 3.3 | 11.5 ± 2.3 | 0.319 | 0.796 | 0.1 |
| two-stage SMOTE relmargin | 65.4 ± 0.5 | 8.4 ± 0.1 | 0.286 | 0.823 | 0.0 |
| two-stage SMOTE zcal global | 18.9 ± 3.4 | 6.4 ± 2.7 | 0.178 | 0.730 | 0.5 |
| single banks SMOTE clipped global | 51.2 ± 6.1 | 12.5 ± 2.9 | 0.366 | 0.815 | 4.7 |
| single banks SMOTE unclipped global | 51.6 ± 6.5 | 12.6 ± 3.0 | 0.368 | 0.836 | 0.5 |
| single banks none relmargin | 74.0 ± 1.4 | 9.5 ± 0.4 | 0.257 | 0.960 | 0.0 |
| multi-class none clipped global | 46.0 ± 3.1 | 14.1 ± 0.8 | 0.323 | 0.730 | 51.7 |
| multi-class none unclipped global | 55.2 ± 5.4 | 16.1 ± 0.4 | 0.315 | 0.876 | 1.1 |

**CICIDS2017** (banks, SMOTE)

| system | unknown recall % | precision % | known-attack F1 | AUROC | tie-settled % |
|---|---|---|---|---|---|
| two-stage clipped global | 4.7 ± 1.3 | 3.5 ± 0.8 | 0.643 | 0.101 | 15.9 |
| two-stage unclipped global | 4.4 ± 1.8 | 2.5 ± 1.1 | 0.475 | 0.084 | 0.5 |
| single banks clipped global | 75.5 ± 3.9 | 28.8 ± 2.1 | 0.852 | 0.930 | 3.0 |
| single banks unclipped global | 75.5 ± 3.8 | 29.2 ± 2.1 | 0.852 | 0.953 | 0.1 |
| single banks clipped classcond | 82.6 ± 7.7 | 31.2 ± 2.0 | 0.865 | 0.841 | 17.6 |
| single banks unclipped classcond | 85.5 ± 5.7 | 25.8 ± 0.9 | 0.796 | 0.873 | 0.3 |

The complete Task 2 tables are in `PHASE6_TABLES.md`. They cover:

- every architecture, resampling, mechanism and rule;
- the 1%, 5% and 10% budgets, with known rejection and Normal false alarm;
- family-wise unknown recall (mean ± sd);
- per-seed family averages;
- saturation.

The score distributions are in
`figures/phase6/score_distributions_{unsw,cic}.png`.

What these tables show:

- **Removing saturation removes the ties but barely moves recall.**
  - With SMOTE, unclipped and normalised scores change unknown recall by at
    most 1.4 points for the two-stage and single-bank systems on UNSW-NB15,
    within one seed sd. Without SMOTE the two-stage TM gains more (52.2% →
    57.7%, sd about 2.5); the single-bank systems barely move.
  - They lower the two-stage AUROC on UNSW-NB15: 0.827 → 0.797 with SMOTE,
    0.829 → 0.793 without.
- **One real gain: the multi-class TM without SMOTE, global rule.**
  - Recall rises from 46.0% to 55.2%, and AUROC from 0.730 to 0.876.
  - Its clipped class sums tied on about half the rows.
- **The classcond rule on CICIDS2017.** Unclipped scores raise recall
  (82.6% → 85.5%) but lower known-attack F1 (0.865 → 0.796).
- **relmargin** gives the highest AUROC for single-stage banks without
  SMOTE (0.960), but with lower precision and known-attack F1.
- **zcal** is clearly worse everywhere.
- **The architecture and the rule matter far more than clipping.**
  - Two-stage vs single-stage, and global vs classcond, produce the large
    differences.
  - On CICIDS2017 every two-stage variant detects under 7% of unknowns,
    and almost all of what it does detect is DDoS (26–39%).

### Do rejection explanations become more faithful? (five seeds)

The Phase 5 explanation tests (32) were re-run on the DoS and Fuzzers folds
for all five seeds, once with clipped and once with unclipped scores. Each
cell shows clipped → unclipped.

| fold, group | tie share | completeness exact | fidelity@1 | flips: top-3 / random-3 | seed stability |
|---|---|---|---|---|---|
| DoS, known correct | 0.00 | 0.02 → 0.99 | 1.00 → 0.99 | 0.99/0.08 → 0.99/0.06 | 0.48 → 0.63 |
| DoS, known rejected | 0.36 | 0.94 → 0.94 | 0.90 → 0.90 | 0.56/0.10 → 0.56/0.10 | 0.46 → 0.58 |
| DoS, unknown rejected | 0.01 | 0.96 → 0.96 | 0.99 → 0.99 | 0.04/0.01 → 0.04/0.01 | 0.46 → 0.46 |
| DoS, unknown missed | 0.00 | 0.30 → 1.00 | 0.97 → 0.97 | 0.89/0.32 → 0.89/0.32 | 0.55 → 0.59 |
| Fuzzers, known correct | 0.00 | 0.11 → 1.00 | 1.00 → 1.00 | 0.83/0.06 → 0.93/0.09 | 0.56 → 0.59 |
| Fuzzers, known rejected | 0.56 | 0.83 → 0.83 | 0.44 → 0.44 | 0.82/0.24 → 0.82/0.24 | 0.59 → 0.60 |
| Fuzzers, unknown rejected | 0.03 | 0.96 → 0.96 | 0.94 → 0.94 | 0.20/0.04 → 0.20/0.04 | 0.44 → 0.44 |
| Fuzzers, unknown missed | 0.04 → 0.00 | 0.64 → 0.98 | 0.92 → 0.92 | 0.85/0.18 → 0.85/0.17 | 0.49 → 0.50 |

- **Rejection explanations are unchanged in every per-row metric.**
  - A row is rejected when its top score falls below the rejection
    threshold.
  - Their per-row metrics are identical under both scores. This shows
    that clipping does not alter the scores near the rejection threshold:
    the threshold lies below the clip bound.
  - The seed stability of known rejections still changes (DoS 0.46 →
    0.58). It compares attributions across the five seed models, and we
    have not isolated why that comparison changes.
- **Rejection explanations remain weak:**
  - removing the top 3 features flips only 4% (DoS) and 20% (Fuzzers) of
    unknown rejections;
  - 36% (DoS) and 56% (Fuzzers) of known rejections are settled by ties.
- **Accepted rows gain completeness.**
  - With clipped scores, the clause attributions of accepted rows add up
    to the unclipped vote, not the clipped score.
  - With unclipped scores they add up exactly for 98–100% of these rows.
  - Which features are cited (fidelity@1) does not change.

---

## Task 3 — TM vs RF vs XGBoost under strict equal size budgets

- **The pipeline counts everything inference needs:**
  - the refitted encoder: boolean thresholds, or scaling arrays for trees
    on the continuous representation;
  - the compact model: only the arrays inference reads;
  - the rejection and calibration state: gate and rule thresholds, and the
    zcal statistics.
- **The same serialisation for every system:** pickle protocol 5, then LZMA
  preset 9.
- **OpenSATM** counts as the complete two-stage pipeline: gate bank, family
  banks and both thresholds.
- **Budget checks:**
  - selection uses the largest inner pipeline;
  - every refitted outer pipeline is checked on all five seeds;
  - a fixed fallback is applied when a refit does not fit.

### Budget enforcement

| dataset | picks (system × budget × fold) | first choice fitted | fallback needed | infeasible |
|---|---|---|---|---|
| UNSW-NB15 | 180 | 180 | 0 | 0 |
| CICIDS2017 | 120 | 117 | 3 | 0 |

The three fallbacks, all on CICIDS2017:

| system | budget | fold | rejected (inner rank: largest refit pipeline) | accepted rank |
|---|---|---|---|---|
| TM | 512 KB | PortScan | 0: 564 KB | 1 |
| OpenSATM | 128 KB | DDoS | 0: 142 KB; 1: 142 KB | 2 |
| OpenSATM | 128 KB | DoS | 0: 156 KB; 1: 156 KB | 2 |

These are the cases where refitting on the full outer training data grew
the model beyond the budget.

### Outer test, 5% budget (family average, mean ± sd over 5 seeds)

**UNSW-NB15** (9 folds; every budget feasible for every fold)

| system | budget | unknown recall % | precision % | known-attack F1 | known rejected % | Normal FA % | AUROC | AUPRC | pipeline KB (mean / max) |
|---|---|---|---|---|---|---|---|---|---|
| TM | 128 KB | 69.9 ± 3.3 | 14.7 ± 1.8 | 0.333 ± 0.004 | 4.8 | 3.7 | 0.876 | 0.143 | 37 / 65 |
| TM | unrestricted | 67.3 ± 4.1 | 14.5 ± 2.0 | 0.337 ± 0.006 | 4.6 | 3.2 | 0.864 | 0.139 | 137 / 715 |
| OpenSATM | 128 KB | 67.7 ± 3.3 | 14.7 ± 2.2 | 0.300 ± 0.004 | 4.8 | 3.2 | 0.844 | 0.139 | 55 / 69 |
| OpenSATM | unrestricted | 66.3 ± 2.7 | 14.5 ± 2.1 | 0.309 ± 0.004 | 4.6 | 2.8 | 0.836 | 0.137 | 155 / 715 |
| RF | 128 KB | 84.4 ± 1.2 | 17.5 ± 0.2 | 0.460 ± 0.001 | 4.7 | 3.2 | 0.970 | 0.184 | 109 / 125 |
| RF | unrestricted | 87.8 ± 0.5 | 18.1 ± 0.1 | 0.440 ± 0.005 | 4.8 | 2.9 | 0.959 | 0.197 | 974 / 4325 |
| XGBoost | 128 KB | 89.5 ± 0.4 | 17.6 ± 0.1 | 0.439 ± 0.002 | 4.8 | 2.9 | 0.973 | 0.195 | 57 / 80 |
| XGBoost | unrestricted | 89.3 ± 0.3 | 17.5 ± 0.1 | 0.442 ± 0.001 | 4.8 | 2.8 | 0.973 | 0.189 | 93 / 246 |

**CICIDS2017** (6 folds; every budget feasible for every fold)

| system | budget | unknown recall % | precision % | known-attack F1 | known rejected % | Normal FA % | AUROC | AUPRC | pipeline KB (mean / max) |
|---|---|---|---|---|---|---|---|---|---|
| TM | 128 KB | 60.3 ± 8.0 | 22.1 ± 3.5 | 0.777 ± 0.009 | 4.5 | 3.0 | 0.806 | 0.259 | 54 / 94 |
| TM | unrestricted | 60.3 ± 8.0 | 22.1 ± 3.5 | 0.777 ± 0.010 | 4.4 | 2.9 | 0.807 | 0.262 | 134 / 564 |
| OpenSATM | 128 KB | 9.8 ± 5.3 | 11.2 ± 2.6 | 0.615 ± 0.040 | 3.7 | 1.3 | 0.294 | 0.134 | 39 / 57 |
| OpenSATM | unrestricted | 4.9 ± 4.2 | 4.3 ± 2.3 | 0.591 ± 0.019 | 3.2 | 1.9 | 0.380 | 0.100 | 309 / 1524 |
| RF | 128 KB | 87.6 ± 6.5 | 29.2 ± 1.7 | 0.728 ± 0.009 | 6.4 | 2.2 | 0.951 | 0.353 | 25 / 45 |
| RF | unrestricted | 87.6 ± 6.5 | 29.2 ± 1.7 | 0.728 ± 0.009 | 6.4 | 2.2 | 0.951 | 0.353 | 25 / 45 |
| XGBoost | 128 KB | 57.0 ± 4.7 | 25.4 ± 1.9 | 0.810 ± 0.009 | 6.1 | 3.9 | 0.894 | 0.239 | 10 / 21 |
| XGBoost | unrestricted | 57.0 ± 4.7 | 25.4 ± 1.9 | 0.810 ± 0.009 | 6.1 | 3.9 | 0.894 | 0.239 | 10 / 21 |

The 256 KB, 512 KB and 1 MB rows, and the 1% and 10% budgets, are in
`PHASE6_TABLES.md`. The Pareto curves (pipeline size vs unknown recall and
known-attack F1, with seed sd) are in `figures/phase6/pareto_{unsw,cic}.png`.

### Addendum: rejection-budget correction (retrospective, CICIDS2017 TM and OpenSATM)

This addendum was added after Phase 6, from the TM implementation audit
(`TM_IMPLEMENTATION_AUDIT.md`, issues A2 and A10). The tables above are
left as originally reported.

**Revision 2 of the audit supersedes the first version of this addendum.**

- The first version checked the budget with a 0.5-point tolerance and at
  the 5% budget only. It found that only OpenSATM picks changed.
- Revision 2 checks exact row counts at every budget. It allows one row
  above `floor(beta · n)`, the legacy `round()`. Under that check the TM's
  CICIDS2017 BruteForce pick is also over budget, at a budget other than
  5%, and is replaced.
- The bullets below describe the first version's procedure. The tables
  give the revision-2 results.

- **The problem.** The class-conditional rejection rule
  (`18_openset_eval.Calibrated`, `24_single_stage.SingleStage`) can return a
  threshold that rejects more known rows than its budget, without flagging
  it. On CICIDS2017 some inner-loop evaluations rejected up to 41% of known
  rows at a 1–10% budget. The global and margin rules cannot overshoot.
- **What was rerun.** Selection was repeated with one change: a candidate
  is eligible only if its validation rejection is within the 5% budget
  (+0.005) in every inner run (`scripts/77_budget_reselect.py`). That
  script first reproduces Phase 6's `selection.json` exactly. The changed
  outer folds were then refit with the unchanged `55_outer_refit.py`, into
  a separate folder (`scripts/78_budget_refit.py`). The Phase 6 outputs
  were not modified.
- **What changed (revision 2).**
  - CICIDS2017 OpenSATM picks changed on the Bot, DDoS and WebAttack folds
    (13 picks over the size budgets).
  - The CICIDS2017 TM pick changed on the BruteForce fold, at every size
    budget: clipped single-stage banks with the class-conditional rule
    became the same models with the global rule.
  - No RF or XGBoost pick changed, and no UNSW-NB15 pick changed.
  - The picks that did not change reproduced identical outer results.
  - Every new pick meets its validation budget (at most one row above
    `floor(beta · n)`).
  - The refit uses Phase 6's decision code unchanged, so only the selection
    differs.

**CICIDS2017 single-stage TM, outer test, 5% budget (family average, mean ± sd over 5 seeds; every size budget)**

| | unknown recall % | known-attack F1 | known rejected % | AUROC |
|---|---|---|---|---|
| Phase 6 | 60.3 ± 8.0 | 0.777 | 4.5 | 0.807 |
| corrected | **70.0 ± 5.4** | 0.791 | 4.4 | 0.893 |
| BruteForce fold only | 28.9 → 87.3 | | | |

Per seed (7, 42, 99, 1234, 2024), unknown recall at 5%, unrestricted
budget:

| system | per seed | mean |
|---|---|---|
| TM, corrected | 76.1, 74.1, 72.6, 62.7, 64.5 | 70.0 |
| XGBoost | 52.4, 54.7, 64.1, 61.2, 52.7 | 57.0 |
| RF | 91.8, 82.3, 98.3, 84.3, 81.1 | 87.6 |

With the corrected selection the TM is ahead of XGBoost on every seed.
Phase 6 reported them as not separable. RF remains first.

**CICIDS2017 OpenSATM, outer test, 5% budget (family average, mean ± sd over 5 seeds)**

| budget | unknown recall %, Phase 6 | unknown recall %, corrected | known-attack F1, Phase 6 | known-attack F1, corrected | known rejected % | AUROC |
|---|---|---|---|---|---|---|
| 128 KB | 9.8 ± 5.3 | 9.1 ± 5.1 | 0.615 ± 0.040 | 0.616 ± 0.040 | 3.7 → 3.3 | 0.294 → 0.297 |
| 256 KB | 1.6 ± 1.0 | 0.8 ± 0.8 | 0.628 ± 0.017 | 0.620 ± 0.029 | 3.7 → 2.9 | 0.277 → 0.295 |
| 512 KB | 3.5 ± 3.6 | 0.8 ± 0.8 | 0.595 ± 0.018 | 0.620 ± 0.029 | 3.0 → 2.9 | 0.392 → 0.295 |
| 1 MB | 3.5 ± 3.6 | 0.8 ± 0.8 | 0.595 ± 0.018 | 0.620 ± 0.029 | 3.0 → 2.9 | 0.392 → 0.295 |
| unrestricted | 4.9 ± 4.2 | 0.8 ± 0.8 | 0.591 ± 0.019 | 0.620 ± 0.029 | 3.2 → 2.9 | 0.380 → 0.295 |

- **Effect.**
  - OpenSATM's CICIDS2017 unknown recall falls further, to 1–9%, which
    strengthens the conclusion that OpenSATM is not viable on CICIDS2017.
  - The TM's rises to 70.0%, which changes the TM-vs-XGBoost conclusion on
    CICIDS2017 (above).
  - The UNSW-NB15 results are unchanged.
- **Where the numbers are.**
  - Revision 2:
    - `results/audit/r2/phase6_budgetfix_rows_compare.json` (family
      averages and changed folds);
    - `results/audit/task7_budget_reselect_rows.json` (violation counts and
      changed picks).
  - Revision 1 (superseded):
    - `results/audit/task11_budget_refit.json`;
    - `results/audit/task7_budget_reselect.json`;
    - `results/audit/task11/`.
- **Pending.** These numbers still use Phase 6's decision code, which
  includes the score perturbation and `round()` budgets (audit issues A5
  and A6). A rerun with the corrected decision code is part of the
  five-seed run that follows the professor's review.

### Before and after the corrections (5% budget, unknown recall %)

v1: 3 seeds, eligibility on the mean inner size, refits not checked,
encoder not counted. v2: 5 seeds, the strict rules above.

| system | budget | UNSW-NB15 v1 | UNSW-NB15 v2 | UNSW-NB15 v1 largest refit model KB | CICIDS2017 v1 | CICIDS2017 v2 | CICIDS2017 v1 largest refit model KB |
|---|---|---|---|---|---|---|---|
| TM | 128 KB | 68.7 | 69.9 | 64 | 64.5 | 60.3 | 86 |
| TM | 512 KB | 66.9 | 70.2 | **578 (over)** | 64.5 | 60.3 | **562 (over)** |
| TM | unrestricted | 65.7 | 67.3 | 713 | 64.5 | 60.3 | 562 |
| OpenSATM | 128 KB | 67.3 | 67.7 | 67 | 2.1 | 9.8 | **155 (over)** |
| OpenSATM | 512 KB | 66.1 | 67.7 | **578 (over)** | 2.4 | 3.5 | 509 |
| OpenSATM | unrestricted | 64.9 | 66.3 | 713 | 4.9 | 4.9 | 1474 |
| RF | 128 KB | 84.9 | 84.4 | 124 | 86.1 | 87.6 | 44 |
| RF | unrestricted | 87.6 | 87.8 | 4324 | 86.1 | 87.6 | 44 |
| XGBoost | 128 KB | 89.5 | 89.5 | 79 | 56.1 | 57.0 | 21 |
| XGBoost | unrestricted | 89.3 | 89.3 | 243 | 56.1 | 57.0 | 21 |

- **Four v1 results exceeded their budget.** All four now fit:
  - UNSW-NB15 TM and OpenSATM at 512 KB;
  - CICIDS2017 OpenSATM at 128 KB;
  - CICIDS2017 TM at 512 KB.

  The v1 write-up flagged only the first three; the fourth was missed.
- **UNSW-NB15 changes are small** (at most +3.3 points, at TM 512 KB). The
  over-budget 578 KB configuration is replaced by a 185 KB one that does
  slightly better.
- **CICIDS2017 TM, 64.5% → 60.3%: the seeds alone explain it.** Per seed
  at 128 KB:

  | seed | 7 | 42 | 99 | 1234 | 2024 |
  |---|---|---|---|---|---|
  | unknown recall % | 70.4 | 69.3 | 56.4 | 53.7 | 51.6 |

  - The mean of seeds 7, 42 and 1234 is 64.5%, exactly the v1 value.
  - The selected configurations did not change.
- **CICIDS2017 OpenSATM, 2.1% → 9.8%.** The over-budget picks on DDoS and
  DoS were replaced by fallbacks. Almost all of the gain is the DoS fold
  (53.8 ± 30.8%), and every OpenSATM budget remains far below the other
  systems.
- The complete before/after table, with every budget, metric and size, is
  in `PHASE6_TABLES.md`.

### Seed-wise and family-wise results

`PHASE6_TABLES.md` has, for every system and budget:

- the family average for each seed;
- each family's mean ± sd over seeds for unknown recall, known-attack F1,
  Normal false alarm and AUROC.

`results/phase6/csv/outer_seedwise_familywise_<ds>.csv` has every fold ×
seed × budget × system row.

**Seed-wise family averages at 128 KB (unknown recall %)**

| dataset | system | seed 7 | seed 42 | seed 99 | seed 1234 | seed 2024 |
|---|---|---|---|---|---|---|
| UNSW-NB15 | TM | 69.0 | 64.1 | 70.6 | 72.9 | 73.1 |
| UNSW-NB15 | OpenSATM | 67.2 | 63.5 | 64.8 | 71.3 | 71.6 |
| UNSW-NB15 | RF | 85.5 | 83.5 | 84.8 | 85.7 | 82.6 |
| UNSW-NB15 | XGBoost | 89.2 | 90.0 | 89.1 | 89.2 | 90.0 |
| CICIDS2017 | TM | 70.4 | 69.3 | 56.4 | 53.7 | 51.6 |
| CICIDS2017 | OpenSATM | 1.9 | 7.8 | 13.2 | 17.4 | 8.4 |
| CICIDS2017 | RF | 91.8 | 82.3 | 98.3 | 84.3 | 81.1 |
| CICIDS2017 | XGBoost | 52.4 | 54.7 | 64.1 | 61.2 | 52.7 |

**Per-family unknown recall at 128 KB (mean ± sd over 5 seeds, %)**

| UNSW-NB15 | Analysis | Backdoor | DoS | Exploits | Fuzzers | Generic | Recon | Shellcode | Worms |
|---|---|---|---|---|---|---|---|---|---|
| TM | 71.5 ± 5.6 | 84.6 ± 6.1 | 86.8 ± 1.8 | 64.6 ± 9.1 | 84.3 ± 3.1 | 59.2 ± 31.0 | 52.2 ± 5.6 | 62.0 ± 16.1 | 64.2 ± 9.5 |
| OpenSATM | 71.0 ± 7.2 | 65.6 ± 5.3 | 83.8 ± 2.9 | 85.0 ± 5.1 | 51.6 ± 6.9 | 59.2 ± 31.0 | 80.4 ± 4.8 | 62.0 ± 16.1 | 50.4 ± 20.8 |
| RF | 99.7 ± 0.2 | 98.8 ± 0.6 | 93.0 ± 0.7 | 83.7 ± 2.1 | 82.6 ± 2.1 | 97.8 ± 1.7 | 34.4 ± 0.7 | 92.0 ± 3.1 | 77.7 ± 10.6 |
| XGBoost | 99.9 ± 0.0 | 97.7 ± 0.5 | 94.8 ± 0.1 | 94.9 ± 1.6 | 86.4 ± 0.9 | 99.0 ± 0.3 | 45.8 ± 1.4 | 92.8 ± 0.1 | 94.2 ± 1.7 |

| CICIDS2017 | Bot | BruteForce | DDoS | DoS | PortScan | WebAttack |
|---|---|---|---|---|---|---|
| TM | 32.2 ± 23.8 | 28.9 ± 32.3 | 9.1 ± 16.5 | 100.0 ± 0.1 | 100.0 ± 0.0 | 91.6 ± 14.3 |
| OpenSATM | 4.1 ± 3.3 | 0.1 ± 0.2 | 0.0 ± 0.0 | 53.8 ± 30.8 | 0.0 ± 0.0 | 0.5 ± 1.1 |
| RF | 43.6 ± 35.9 | 97.9 ± 1.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 83.9 ± 23.2 | 100.0 ± 0.0 |
| XGBoost | 11.5 ± 20.3 | 15.6 ± 5.3 | 18.3 ± 26.7 | 97.8 ± 0.8 | 100.0 ± 0.0 | 98.9 ± 1.3 |

On UNSW-NB15, TM and OpenSATM have identical Generic and Shellcode results
because the TM's pick for those folds is itself a two-stage configuration.

### What Task 3 shows

- **Size budgets hardly bind, even under strict enforcement.**
  - The inner loop chooses small models when no limit is set.
  - Every system's 128 KB result is within 5 points of its unrestricted
    result. On CICIDS2017, RF, XGBoost and the TM pick the
    same models at every budget.
  - The Pareto curves are nearly flat. The ranking between systems comes
    from the model family, not from size.
- **UNSW-NB15:**
  - The trees lead the TM systems by 13–23 points of unknown recall and
    0.10–0.16 of known-attack F1 at every budget, with similar Normal
    false alarms (2.8–3.7%).
  - Seed variation is far smaller than this gap: per-seed TM 64–73%,
    trees 83–90%.
  - A tree is the best system on 8 of 9 families:
    - Reconnaissance is the exception: TM 52%, OpenSATM 80%, RF 34%,
      XGBoost 46%.
    - On Fuzzers the TM (84%) is close to the trees (83–86%).
    - On Exploits OpenSATM (85%) is level with RF (84%), below XGBoost
      (95%).
- **CICIDS2017:**
  - RF leads on unknown recall (87.6%).
  - The single-stage TM (60.3 ± 8.0%) and XGBoost (57.0 ± 4.7%) overlap
    across seeds: the TM is ahead for seeds 7 and 42, XGBoost for 99, 1234
    and 2024. No ordering between them is supported.
  - *Retrospective (audit revision 2):* with budget-feasible selection the
    TM is at 70.0 ± 5.4% and ahead of XGBoost on every seed (addendum
    above).
  - XGBoost has the higher known-attack F1 (0.810 vs 0.777). The TM has
    the lower Normal false alarm (3.0% vs 3.9%).
  - Results depend strongly on the family. The TM detects DoS, PortScan
    and WebAttack almost completely, but only 9% of DDoS; RF detects 100%
    of DDoS. Family sds of 15–36 points show how unstable several of these
    cells are across seeds.
- **OpenSATM is not viable on CICIDS2017.**
  - Its Normal gate admits almost every new attack as Normal, and AUROC is
    below 0.5.
  - This repeats Phase 5 and Task 2.

---

## Inference cost (56)

- **Scope.**
  - UNSW-NB15 folds: DoS, Fuzzers and Reconnaissance.
  - CICIDS2017 folds: DoS and PortScan.
  - Seeds 42 and 1234.
  - Every distinct configuration accepted under any budget, giving 42
    UNSW-NB15 runs and 20 CICIDS2017 runs.
- **Conditions.**
  - Each measurement runs in a fresh process with one thread
    (OMP/OpenBLAS/MKL/vecLib/numba threads = 1, n_jobs = 1).
  - Batch size 10,000.
  - The same machine for every run (Apple M1, 8 GB, macOS 26.3, Python
    3.12.4), with nothing else running.
- **Two measurements:**
  - **model-only:** encoded input, then scores, the score transform and the
    open-set decision (gate, rule threshold, margin or zcal);
  - **end-to-end:** the raw per-flow record with its window features, then
    the refitted encoder, then everything in model-only. The window
    computation itself is upstream and excluded.
- **Procedure.**
  - Throughput: median of 7 timed batches after 3 warm-ups.
  - Latency: 3 × 1,000 single-row calls after 50 warm-up rows.
  - Memory: RSS after loading, and the peak RSS increase above it during
    inference.
- **The TM is evaluated with this framework's NumPy clause evaluation
  (`tm_fast.class_votes`), not with bit-parallel kernels.** Its numbers
  describe this implementation, not the best a Tsetlin machine can do.

**Summary (median [min–max] over runs)**

| dataset | model family | runs | pipeline KB | model-only rows/s | end-to-end rows/s | model-only latency µs | end-to-end latency µs | peak extra MB, model-only | peak extra MB, end-to-end |
|---|---|---|---|---|---|---|---|---|---|
| UNSW-NB15 | TM (single-stage) | 6 | 26 [15–48] | 21,249 [10,490–28,081] | 19,011 [9,875–24,170] | 298 [255–544] | 1,270 [1,227–1,549] | 64.9 [32.1–72.9] | 91.1 [64.7–97.9] |
| UNSW-NB15 | OpenSATM | 8 | 52 [15–68] | 27,997 [10,464–28,131] | 24,085 [9,870–24,216] | 301 [297–542] | 1,283 [1,272–1,561] | 40.6 [34.2–72.6] | 71.2 [56.9–98.3] |
| UNSW-NB15 | RF | 20 | 375 [56–4,312] | 1,786,461 [307,902–2,824,859] | 884,926 [265,709–1,214,452] | 429 [266–1,743] | 1,188 [1,011–2,534] | 0.7 [0.4–6.5] | 11.8 [2.0–33.5] |
| UNSW-NB15 | XGBoost | 8 | 79 [77–237] | 278,092 [85,786–280,009] | 239,204 [82,177–240,917] | 128 [126–195] | 888 [876–955] | 0.7 [0.6–3.8] | 14.2 [10.5–22.1] |
| CICIDS2017 | TM (single-stage) | 6 | 58 [52–564] | 15,175 [1,697–15,197] | 14,714 [1,690–14,734] | 366 [361–2,866] | 446 [439–3,044] | 73.1 [67.3–228.0] | 88.2 [78.4–284.0] |
| CICIDS2017 | OpenSATM | 6 | 55 [49–155] | 15,191 [15,169–40,675] | 14,717 [14,707–37,621] | 374 [216–380] | 454 [294–459] | 71.6 [39.7–73.4] | 91.3 [57.8–97.6] |
| CICIDS2017 | RF | 4 | 29 [21–37] | 842,877 [229,738–1,485,590] | 592,353 [150,400–1,036,932] | 1,168 [590–1,761] | 1,315 [780–1,865] | 0.0 [0.0–0.7] | 22.9 [10.1–27.5] |
| CICIDS2017 | XGBoost | 4 | 13 [6–21] | 449,722 [239,501–667,702] | 253,571 [222,062–283,593] | 127 [108–145] | 265 [205–387] | 0.0 [0.0–0.5] | 22.9 [15.2–35.4] |

Every individual run (fold, seed, configuration, the budgets it serves,
encoder / model / rejection bytes, IQR, p95) is in `PHASE6_TABLES.md` and
`results/phase6/csv/benchmark_<ds>.csv`.

- **Batch throughput separates the model families sharply.**
  - Model-only:
    - RF: 0.2–2.8M rows/s;
    - XGBoost: 86–668k rows/s;
    - TM and OpenSATM: 10–41k rows/s, and 1.7k rows/s for the 564 KB
      CICIDS2017 TM.
  - End-to-end throughput is lower for every system. Encoding costs the
    trees the most in relative terms: RF loses up to about 60% of its
    throughput, the TM about 3–15%.
- **Single-row latency.**
  - Model-only: XGBoost about 0.13 ms; TM 0.26–0.54 ms (2.9 ms for the
    564 KB model); RF 0.27–1.7 ms, growing with the number of trees.
  - End-to-end on UNSW-NB15: about 0.9–2.5 ms for every system. The pandas
    encoding of one record dominates.
  - End-to-end on CICIDS2017: 0.2–1.9 ms, and 3.0 ms for the 564 KB TM.
- **Memory.**
  - With a 10,000-row batch, the TM needs 32–73 MB above its loaded state
    (228 MB for the 564 KB model). This is the clause-output matrix;
    scoring in smaller chunks would reduce it.
  - The trees need under 7 MB for model-only inference.
- **Size.** TM pipelines are 15–155 KB in the measured runs (one 564 KB).
  They are comparable to XGBoost (6–237 KB) and smaller than most RF
  pipelines (21–4,312 KB).
- **Overall.** With this implementation the TM is not faster or lighter
  at run time than the trees; it is only comparable in stored size.
  Whether bit-parallel TM inference would change this was not tested.

Compared with the v1 benchmark (UNSW-NB15 DoS fold only, model-only, batch
50,000), the model-only throughput is of the same order: TM about 28k rows/s
then and 21k now; XGBoost 0.38–0.42M then and 0.28M now. The v1 table did
not include encoding, covered one fold and seed, and measured memory as the
peak increase during a single 50,000-row batch, so its memory figures are
not comparable.

---

## Limitations

1. **CICIDS2017 is not evaluated on future traffic.**
   - A global chronological split is infeasible (0 of 6 folds), so each
     class is split on its own timeline.
   - Test rows of one class can precede training rows of another.
   - The inner loop is optimistic on this dataset: inner J of 0.93–0.99 vs
     outer recall of 57–88%.
2. **One seed for selection.**
   - The inner loop trains one model per candidate (seed 42), and the
     search was not repeated.
   - The reported sd reflects refit seeds only, not the variability of the
     selection itself.
3. **Five seeds are few.**
   - Several family-level cells vary by 15–36 points across seeds:
     UNSW-NB15 Generic and Shellcode; CICIDS2017 Bot, BruteForce and DDoS.
   - Differences of a few points, such as TM vs OpenSATM on UNSW-NB15 or TM
     vs XGBoost on CICIDS2017, are not reliable.
4. **Small unknown families.**
   - Worms and WebAttack have few test rows and cannot act as inner
     pseudo-unknowns.
   - Their outer results have wide intervals (Wilson intervals are in
     `outer_v2.json`).
5. **Size accounting is one reasonable convention.** It uses compact
   arrays, pickle 5 + LZMA 9, and rejection state sized as incompressible
   float64 values.
   - Other formats, such as native libraries, quantised weights or C
     structs, would give different absolute sizes.
   - The rule is the same for all systems.
6. **Benchmark scope.**
   - One machine, Python implementations, one thread.
   - A subset of folds (5 of 15) and seeds (2 of 5).
   - Window features excluded from the end-to-end measurement.
   - The TM uses NumPy clause evaluation.
7. **Task 2 reuses the fixed Phase 5 TMs** (1000 clauses, T = 50). The
   Task 1 TMs selected under the nested protocol are smaller and were not
   re-examined for saturation.

## Conclusions

- **The corrections do not change the conclusions of the first run.** The
  first run did contain four over-budget results and was based on three
  seeds; both are now corrected.
- **UNSW-NB15.**
  - Under a fully nested protocol with strict equal size budgets, RF and
    XGBoost detect substantially more unknown attack families than the TM
    systems, with higher known-attack F1 and similar false alarms. This
    holds at every budget, including 128 KB.
  - The TM systems lead on one family (Reconnaissance) and are close on
    Fuzzers.
- **CICIDS2017.**
  - RF leads. As reported, the single-stage TM and XGBoost were not
    separable.
  - After the retrospective rejection-budget correction (audit revision 2;
    addendum under Task 3):
    - the TM's BruteForce pick is replaced, and the TM reaches 70.0 ± 5.4%,
      ahead of XGBoost (57.0%) on every seed;
    - the two-stage OpenSATM, which fails because of its Normal gate,
      falls further, to 1–9%.
  - Because of the per-class split, these results do not measure detection
    of future attacks.
- **Score saturation** causes many ties but does not limit detection,
  except for the multi-class TM. Unclipped scores make the explanations of
  accepted rows complete but leave rejection explanations unchanged and
  weak.
- **Efficiency.** With the implementation evaluated here, the TM's
  advantage is limited to a small stored pipeline. It is slower in batch
  inference and uses more working memory than RF and XGBoost.

---

## Deviations and incidents

1. **XGBoost grid** (protocol deviation 1, made before any selection). The
   300-round settings were dropped. See `PHASE6_PROTOCOL.md`.
2. **CICIDS2017 raw path** (2026-11-30, before any CICIDS2017 selection).
   - The raw CSVs are in `cicids2017/raw/csv/`.
   - No output had been produced before the fix.
3. **v1 benchmark re-run.** Spawned workers could not import the refit
   module. It is now registered at load, and the benchmark was re-run
   alone.
4. **v1 pauses.** The runs were paused with SIGSTOP/SIGCONT. No process was
   restarted, and no partial result was reused.
5. **Revision: selection speed.** The strict selection (54) first took over
   15 minutes, because it compressed a size for every inner row. Both size
   functions are now cached. Results are identical; it runs in 16 s.
6. **Revision: test outputs discarded.**
   - A functional test of 55 on the Worms fold ran before the gate
     threshold was being recorded.
   - Its outputs were moved aside (`phase6/trash_worms_test/`, not
     exported), and the main run recomputed Worms from scratch.
7. **Revision: memory measurement.** In a test, 56 measured peak memory
   after the warm-ups had already reached the peak, so the "extra" was
   about 0. It was changed before the real run to peak RSS minus RSS after
   loading (before any inference).
8. **Revision: cloud-synced folder** (2026-12-07/08).
   - The CICIDS2017 Task 2 step (53) failed with a file-read timeout. The
     scripts were in a cloud-synced folder, and their files had been
     evicted to the cloud.
   - The first driver for the remaining steps (`phase6r_main.sh`) then
     reported every step as finished. In fact each step had exited almost
     at once with an empty log, and none produced output.
   - Nothing from that attempt was used. All remaining steps were re-run
     in full by `phase6r_rest.sh`, from a byte-identical copy of `scripts/`
     on a local disk. That driver stops at the first failed or empty step.
   - The UNSW-NB15 Task 2 step had finished before the failure. Its
     results were checked and kept.
9. **Revision: table label.** In the outer tables, the column "fallbacks
   used" counted rejected configurations, not folds. It now reads "folds
   with fallback (configs rejected at refit)", for example "2 (4)" for
   CICIDS2017 OpenSATM at 128 KB. No number changed.

## Where the numbers are

Everything is in this repository:

| path | contents |
|---|---|
| `results/phase7/PHASE7_TABLES.md`, `results/phase7/phase7_summary.json` | Phase 7 tables P7.1–P7.9, regenerated by `scripts/93_p7_tables.py` from `results/phase7/` alone |
| `results/phase7/OBSERVATIONS.md`, `observations.json` | Phase 7 tests of observations (i)–(vi) (`scripts/97_p7_observations.py`) |
| `results/phase7/<ds>/outer/<family>.json` | Phase 7 outer results per family: per system, size budget, variant (p/m) and seed: metrics at 1/5/10%, status, thresholds, sizes, timings |
| `results/phase7/<ds>/selection.json`, `selection_grid.json`, `epoch_requests.json`, `inner/` | Phase 7 inner selection, epoch requests and gzipped inner results per pair |
| `results/phase7/logs/` | Phase 7 logs (laptop and VM) |
| `results/phase7/figures/fig4–fig7` | Phase 7 figures (`scripts/96_p7_figures.py`) |
| `PHASE7_PROTOCOL.md` | Phase 7 protocol, observation criteria, deviations and incidents |
| `PHASE6_TABLES.md` | every result table, regenerated by `scripts/58_phase6_tables.py` from `results/phase6/` alone |
| `figures/phase6/pareto_{unsw,cic}.png` | Pareto curves: pipeline size vs unknown recall and known-attack F1, with seed sd |
| `figures/phase6/score_distributions_{unsw,cic}.png` | Task 2 score distributions (redrawn from `results/phase6/task2/score_histograms_*.json`) |
| `PHASE6_PROTOCOL.md` | the pre-specified protocol, its deviations, and revision rules R1–R5 |
| `REPRODUCE_PHASE6.md`, `requirements-phase6.txt` | commands, execution order, data sources, seeds, environment and hardware |
| `results/phase6/<ds>/pair_*/results.json` | every inner candidate × inner fold × rule × budget |
| `results/phase6/<ds>/selection.json` | strict selection with its fixed fallback ranking (`selection_v1_meansize.json`: before) |
| `results/phase6/<ds>/outer_budget_enforcement.json` | accepted rank, rejected refits and their sizes, infeasible budgets, per fold |
| `results/phase6/<ds>/outer_cache_v2.json` | per fold × configuration × seed: metrics at 1/5/10%, thresholds, rejection counts, model and pipeline bytes |
| `results/phase6/<ds>/outer_v2.json` | five-seed summaries (family average, micro, per family with Wilson intervals) |
| `results/phase6/<ds>/outer_encoders.json` | refitted encoder sizes and their verification |
| `results/phase6/<ds>/outer_v1_3seed_meansize.json`, `outer_cache_v1.json` | before the corrections |
| `results/phase6/<ds>/benchmark_v2.json` | every benchmark run, with hardware (`benchmark_v1.json`: before) |
| `results/phase6/task2/` | Task 2 scores (five seeds, per seed), explanations, histogram data |
| `results/phase6/cicids/` | CICIDS2017 window audit and global-chronology test |
| `results/phase6/csv/` | the same results flattened: seed-wise and family-wise outer results, thresholds, selections, inner candidates, benchmark |
| `results/phase6/inputs/` | the Phase 5 tuned settings that Phase 6 reads |
| `results/phase6/logs/`, `results/phase6/drivers/` | every log and driver script |

Scripts, in `scripts/`:

| script | role |
|---|---|
| 50 | unclipped votes |
| 51 | inner pairs |
| 52 | CICIDS2017 window audit |
| 53 | Task 2 scoring mechanisms |
| 54 | strict selection and fallback ranking |
| 55 | strict outer refit, size verification, encoders, thresholds |
| 56 | inference benchmark |
| 57 | per-dataset report |
| 58 | all tables and figures from `results/phase6/` |
| 59 | CICIDS2017 global-chronology test |
| 60 | export of raw outputs and CSVs into `results/phase6/` |
| `phase6_encoders.py`, `phase6_plots.py` | outer encoders; figure drawing |
