# Phase 6 — results

This document reports the three Phase 6 tasks. The protocol, objective and
grids were fixed in advance in `PHASE6_PROTOCOL.md`, before any selection
or outer result was produced. Every number below comes from the files
listed in "Where the numbers are". Deviations from the protocol are listed
at the end.

The results in brief:

1. **Task 1, nested open-set validation.**
   - The corrected protocol now runs end to end on both datasets: 36
     UNSW-NB15 inner pairs and 15 CICIDS2017 inner pairs. Selection never
     reads outer test data.
   - Re-tuning the TM under it changes its settings: smaller banks (100–300
     clauses) and T at 5% of the clause count. It does not change its
     results. Outer unknown recall stays at the Phase 5 level: 68.7% vs
     65.7% on UNSW-NB15 at the 5% budget.
2. **Task 2, score saturation.**
   - Saturation is real: almost every row has at least one bank at the
     clip bound.
   - Saturation creates many ties: 9–16% of two-stage test decisions, and
     up to 63% for the multi-class TM, are settled by the tie-break.
   - It is not what limits detection. Unclipped and normalised scores
     remove almost all ties but leave unknown recall essentially unchanged,
     and they lower AUROC for the two-stage system.
   - Rejection explanations do not become more faithful. Rejected rows
     score below the bound, so clipping never touches them. Unclipped
     scores only make the explanations of accepted rows complete
     (attributions that add up exactly).
3. **Task 3, equal size budgets.**
   - Under a fully nested protocol, RF and XGBoost detect more unknowns
     than the TM on UNSW-NB15 at every budget.
   - On CICIDS2017, RF is best. The single-stage TM beats XGBoost on
     unknown recall (64.5% vs 56.1%) but has a lower known-attack F1.
   - The two-stage OpenSATM fails on CICIDS2017 (2–5% unknown recall),
     because its Normal gate passes new attacks as Normal.
   - All systems already reach their best results at 128 KB. Size is not
     the constraint that separates them.

---

## Task 1 — correct nested open-set validation

### What was run

- **Outer folds.** For each outer family u, u is removed from everything:
  training, encoder fitting, window features, tuning, calibration and
  selection.
- **Inner folds.** For each other family v, the models are trained with
  both u and v removed. v's validation-period rows then act as
  pseudo-unknowns. A family is eligible as a pseudo-unknown only with at
  least 30 such rows. Worms (UNSW-NB15, 19 rows) and WebAttack
  (CICIDS2017) are never pseudo-unknowns, but they still serve as outer
  folds.
- **One run per pair.** Each unordered pair {a, b} is one run (51). It
  supplies both inner results: (outer a, inner b) and (outer b, inner a).
- **Objective, fixed in advance.** J = harmonic mean of pseudo-unknown
  recall and known-attack macro F1, at the 5% validation-held-out budget,
  averaged over the eligible inner families. Candidates within 0.005 of the
  best J count as tied, and the smallest compact pipeline among them wins
  (54).
- **Outer refit.** The selected configuration is retrained on the full
  outer training data with the same recipe, for seeds 7, 42 and 1234. It is
  evaluated once on u's test rows (55). No decision uses the outer results.
- **Candidates.**
  - TM:
    - bank or multi-class model;
    - SMOTE or no resampling;
    - clauses {100, 300, 1000, 3000} × T/clauses {0.05, 0.25} (multi-class
      {300, 1000});
    - architecture: two-stage, single-stage over banks, or single-stage
      multi-class;
    - score mechanism: clipped, unclipped or zcal;
    - rule: global, class-conditional or margin.
  - RF: n_estimators {10, 30, 100} × max_leaf_nodes {64, 512, 4096, none}.
  - XGBoost: n_estimators {10, 30, 100} × max_depth {3, 6}.
  - Trees run on both the boolean and the continuous representation.
- **Window features** use completed flows only. For training-side rows,
  every flow of both held-out families is removed. For a pseudo-unknown
  row of v, u is removed entirely and so are v's fit-period flows. On
  CICIDS2017, test-partition flows are also removed for training-side
  windows. The CICIDS2017 outer data were rebuilt this way into
  `data_cic6` (40, `CIC_WINDOWS=phase6`).

### Hyperparameters chosen when re-tuning on the corrected data

Counts are taken over all outer folds and all five size budgets (UNSW-NB15:
9 × 5 = 45 picks; CICIDS2017: 6 × 5 = 30 picks).

| | UNSW-NB15, TM | UNSW-NB15, OpenSATM | CICIDS2017, TM | CICIDS2017, OpenSATM |
|---|---|---|---|---|
| clauses per class | 300 ×22, 100 ×16, 1000 ×7 | 100 ×30, 300 ×8, 1000 ×7 | 300 ×12, 1000 ×10, 100 ×5, 3000 ×3 | 300 ×15, 100 ×12, 1000 ×2, 3000 ×1 |
| T / clauses | 0.05 ×37, 0.25 ×8 | 0.25 ×33, 0.05 ×12 | 0.05 ×30 | 0.25 ×18, 0.05 ×12 |
| architecture | single-stage banks ×27, two-stage ×13, multi-class ×5 | two-stage | multi-class ×15, single-stage banks ×15 | two-stage |
| score | clipped ×28, unclipped ×13, zcal ×4 | clipped ×38, zcal ×4, unclipped ×3 | clipped ×20, unclipped ×10 | clipped ×22, unclipped ×5, zcal ×3 |
| rule | global ×44 | global ×41, margin ×3 | global ×20, classcond ×10 | margin ×15, classcond ×13 |
| resampling | none ×23, SMOTE ×22 | SMOTE ×28, none ×17 | SMOTE ×20, none ×10 | SMOTE ×17, none ×13 |

- **Smaller banks win.** The nested loop prefers 100–300 clauses per class
  over the 1000 used in Phases 3–5, and T at 5% of the clause count for the
  single-stage systems.
- **The outer result barely moves.** At the 5% budget, UNSW-NB15 family
  average:
  - nested TM: 68.7% unknown recall, known-attack F1 0.335;
  - Phase 5 fixed two-stage TM (1000 clauses, T=50, SMOTE, clipped,
    global): 65.7%, F1 0.333.

### CICIDS2017: what its per-class chronological split implies

Each CICIDS2017 class is split 72/8/20 on its own timeline. The audit (52)
measures what this does to the data.

- **Window leakage in Phase 5 was negligible.**
  - Of the known fit/validation rows, none had a held-out family's
    test-partition flow in its 10 s window.
  - Only 0.04–0.07% had a test-partition flow of any class in their
    windows.
  - The Phase 6 rebuild removes even these flows.
- **Test does not come after training in time.** Share of class X's test
  rows that come before the last fit row of class Y:

  | test class X | X's test rows come before Y's last fit row, for Y = |
  |---|---|
  | BruteForce | every other class (100%) |
  | DoS | Bot, DDoS, Normal, PortScan, WebAttack (100%) |
  | WebAttack | Bot, DDoS, Normal, PortScan (100%) |
  | Bot | DDoS, PortScan (100%) |
  | PortScan | DDoS (100%) |
  | Normal | DDoS 92%, PortScan 76%, Bot 38% |

  So on CICIDS2017, "outer test" means held out per class, not later in
  time. The UNSW-NB15 claims about time order do not carry over to it.
- **The inner loop overstates CICIDS2017 performance.**
  - The inner J of the trees is 0.98–0.99, and the TM's is 0.93.
  - Outer unknown recall is much lower: RF 86.1%, TM 64.5%, XGBoost 56.1%.
  - The inner pseudo-unknowns are validation-period rows, which sit close
    in time to the fit period. Outer unknowns are a whole family's test
    period.
  - The inner loop is therefore an optimistic and poorly ranked guide on
    this dataset. By inner J, XGBoost is best (0.989); by outer recall it
    is worst of the three. On UNSW-NB15 the inner ranking matches the outer
    one.

---

## Task 2 — TM score saturation and alternative scores

The existing Phase 5 models were reused. Their unclipped class votes were
recovered exactly (50); clipping these votes reproduces the stored scores
bit for bit.

### Mechanisms

| mechanism | score |
|---|---|
| clipped | Phase 5 score: votes clipped to [−T, T]; bank margin = clip(v1) − clip(v0) |
| unclipped | raw vote margin v1 − v0 |
| normalised | unclipped margin ÷ the bank's active clause weight |
| relmargin | top-two relative margin (s1 − s2) / (\|s1\| + \|s2\| + 1) |
| zcal | per-bank z-score using validation mean and standard deviation |

### Saturation (UNSW-NB15, banks, SMOTE)

| test rows | any bank at the bound | top family score at 2T | gate at its bound |
|---|---|---|---|
| Normal | 99.9% | 2.3% | 79.2% |
| known attack | 99.6% | 74.1% | 92.4% |
| unknown | 98.4% | 20.6% | 80.8% |

- **Saturation is close to universal.**
- **It still carries signal:** known attacks hit the top bound 74% of the
  time, unknowns only 21%.
- **CICIDS2017 is similar:** the gate is at its bound for about 91% of
  rows.

### Ties

A tie-settled decision is a row whose raw score occurs on both sides of the
threshold, so the jitter tie-break decides it.

- **Clipped scores:**
  - two-stage TM: 14–16% of test decisions on UNSW-NB15, 16% on CICIDS2017;
  - single-stage over the banks, class-conditional rule: 22–23%;
  - multi-class TM without SMOTE: up to 54% (global rule) and 63%
    (class-conditional).
- **Unclipped or normalised scores:** 0.1–2.4%.

### Detection (5% budget, family average, mean of 3 seeds)

**UNSW-NB15**

| system | unknown recall | precision | known-attack F1 | AUROC | tie-settled |
|---|---|---|---|---|---|
| two-stage SMOTE clipped global (Phase 5) | 65.7% | 12.8% | 0.333 | 0.840 | 14.0% |
| two-stage SMOTE unclipped global | 65.9% | 12.2% | 0.310 | 0.808 | 0.2% |
| two-stage SMOTE normalised global | 65.2% | 12.2% | 0.315 | 0.807 | 0.2% |
| two-stage SMOTE relmargin | 65.1% | 8.5% | 0.285 | 0.831 | 0.0% |
| two-stage SMOTE zcal global | 20.0% | 7.0% | 0.176 | 0.740 | 0.5% |
| single banks SMOTE clipped global | 52.9% | 13.2% | 0.361 | 0.823 | 3.8% |
| single banks SMOTE unclipped global | 53.2% | 13.2% | 0.363 | 0.843 | 0.4% |
| single banks none relmargin | 73.3% | 9.4% | 0.258 | 0.959 | 0.0% |
| multi-class none clipped global | 47.3% | 14.3% | 0.324 | 0.739 | 53.9% |
| multi-class none unclipped global | 55.8% | 16.4% | 0.316 | 0.882 | 1.0% |

**CICIDS2017**

| system | unknown recall | precision | known-attack F1 | AUROC |
|---|---|---|---|---|
| two-stage clipped global | 5.7% | 4.0% | 0.642 | 0.100 |
| two-stage unclipped global | 3.1% | 2.2% | 0.473 | 0.071 |
| single banks clipped global | 78.3% | 30.3% | 0.849 | 0.940 |
| single banks unclipped global | 78.3% | 30.7% | 0.849 | 0.957 |
| single banks clipped classcond | 88.1% | 31.3% | 0.863 | 0.850 |
| single banks unclipped classcond | 89.2% | 26.1% | 0.796 | 0.870 |

The full tables cover every architecture, resampling, mechanism and rule at
the 1%, 5% and 10% budgets, with known rejection and Normal false alarm
included. They are in `PHASE6_TABLES.md`, with the saturation statistics.
The score distributions are plotted in
`figures/phase6/score_distributions_{unsw,cic}.png`.

What these tables show:

- **Removing saturation removes the ties but does not lift recall.**
  - Unclipped and normalised scores change unknown recall by at most about
    ±1 point for the two-stage and single-bank systems.
  - They lower AUROC for the two-stage system: 0.840 → 0.808 on UNSW-NB15,
    0.100 → 0.071 on CICIDS2017.
- **One real gain:** the multi-class TM without SMOTE, global rule.
  Recall rises from 47.3% to 55.8% and AUROC from 0.739 to 0.882. Its
  clipped class sums tied on more than half the rows.
- **relmargin** raises AUROC for single-stage banks (0.959) but lowers
  precision and known-attack F1.
- **zcal** is clearly worse everywhere.
- **The gate and the rule matter more than clipping.** The largest
  differences in Task 2 come from the architecture and the rule:
  two-stage vs single-stage, global vs class-conditional.

### Do rejection explanations become more faithful?

The Phase 5 explanation tests (32) were re-run on the DoS and Fuzzers folds
with `TM_SCORE=unclipped`. Each cell shows clipped → unclipped.

| fold, group | completeness exact | fidelity@1 | flips: top-3 vs random-3 | seed stability |
|---|---|---|---|---|
| DoS, known correct | 0.02 → 0.99 | 1.00 → 0.99 | 0.99/0.08 → 0.99/0.06 | 0.48 → 0.60 |
| DoS, known rejected | 0.94 → 0.94 | 0.90 → 0.90 | 0.56/0.10 → 0.56/0.10 | 0.45 → 0.55 |
| DoS, unknown rejected | 0.96 → 0.96 | 0.99 → 0.99 | 0.04/0.01 → 0.04/0.01 | 0.46 → 0.46 |
| DoS, unknown missed | 0.30 → 1.00 | 0.97 → 0.97 | 0.89/0.32 → 0.89/0.32 | 0.55 → 0.56 |
| Fuzzers, known correct | 0.11 → 1.00 | 1.00 → 1.00 | 0.83/0.06 → 0.93/0.09 | 0.51 → 0.55 |
| Fuzzers, known rejected | 0.83 → 0.83 | 0.44 → 0.44 | 0.82/0.24 → 0.82/0.24 | 0.62 → 0.62 |
| Fuzzers, unknown rejected | 0.96 → 0.96 | 0.94 → 0.94 | 0.20/0.04 → 0.20/0.04 | 0.44 → 0.44 |
| Fuzzers, unknown missed | 0.64 → 0.98 | 0.92 → 0.92 | 0.85/0.18 → 0.85/0.17 | 0.53 → 0.54 |

- **Rejection explanations are unchanged, and this is expected.**
  - A row is rejected when its top score falls below θ.
  - θ is 39 on DoS and 23 on Fuzzers, both below T = 50. So clipping never
    touches a rejected row.
  - The DoS "known rejected" group shows the same metrics but a different
    seed stability (0.45 → 0.55), because the seed models were retrained.
  - Rejection explanations stay as weak as in Phase 5:
    - removing the top 3 features flips only 4% (DoS) and 20% (Fuzzers) of
      unknown rejections;
    - 36–56% of known rejections are settled by ties.
- **Accepted rows gain completeness.**
  - Clipping broke the additivity of accepted rows, which sit above the
    bound: clause attributions summed to the unclipped vote, not to the
    clipped score.
  - With unclipped scores the attributions add up exactly for 98–100% of
    accepted rows.
  - Which features are cited (fidelity@1) does not change.

---

## Task 3 — TM vs RF vs XGBoost under equal size budgets

- **Pipeline size counts everything inference needs:**
  - the encoder: the boolean thresholds for the TM, or for trees on the
    continuous representation, the scaling arrays;
  - the compact model: only the arrays inference reads;
  - the rejection thresholds (gate and rule).
- **The same serialisation for every system:** pickle protocol 5, then LZMA
  preset 9.
- **OpenSATM counts as the complete two-stage pipeline:** gate bank, family
  banks and both thresholds.
- **Selection** under each budget keeps only candidates whose inner-run
  pipeline fits. Refitted outer sizes are also reported; a refit can come
  out larger than the inner model.

### Outer test, 5% budget (family average, mean ± sd over 3 seeds)

**UNSW-NB15**

| system | budget | unknown recall | precision | known-attack F1 | known rejected | Normal FA | AUROC | AUPRC | refit pipeline KB (mean / max) |
|---|---|---|---|---|---|---|---|---|---|
| TM | 128 KB | 68.7 ± 3.6 | 13.8 ± 1.9 | 0.335 | 4.8 | 3.4 | 0.861 | 0.129 | 37 / 65 |
| TM | unrestricted | 65.7 ± 4.5 | 13.5 ± 2.0 | 0.340 | 4.6 | 3.3 | 0.848 | 0.126 | 137 / 715 |
| OpenSATM | 128 KB | 67.3 ± 3.2 | 13.7 ± 2.2 | 0.300 | 4.8 | 2.6 | 0.822 | 0.120 | 55 / 68 |
| OpenSATM | unrestricted | 64.9 ± 2.7 | 13.3 ± 1.9 | 0.310 | 4.6 | 2.6 | 0.812 | 0.118 | 154 / 715 |
| RF | 128 KB | 84.9 ± 1.0 | 17.5 ± 0.2 | 0.460 | 4.6 | 3.1 | 0.970 | 0.185 | 109 / 125 |
| RF | unrestricted | 87.6 ± 0.3 | 18.1 ± 0.1 | 0.440 | 4.8 | 2.9 | 0.959 | 0.197 | 974 / 4325 |
| XGBoost | 128 KB | 89.5 ± 0.4 | 17.6 ± 0.0 | 0.439 | 4.8 | 2.9 | 0.974 | 0.194 | 57 / 80 |
| XGBoost | unrestricted | 89.3 ± 0.2 | 17.5 ± 0.0 | 0.442 | 4.9 | 2.8 | 0.973 | 0.188 | 93 / 244 |

**CICIDS2017**

| system | budget | unknown recall | precision | known-attack F1 | known rejected | Normal FA | AUROC | AUPRC | refit pipeline KB (mean / max) |
|---|---|---|---|---|---|---|---|---|---|
| TM | 128 KB | 64.5 ± 7.6 | 22.9 ± 4.0 | 0.776 | 4.5 | 3.0 | 0.812 | 0.258 | 54 / 87 |
| TM | unrestricted | 64.5 ± 7.6 | 23.1 ± 4.0 | 0.774 | 4.4 | 2.9 | 0.811 | 0.255 | 136 / 564 |
| OpenSATM | 128 KB | 2.1 ± 0.7 | 5.0 ± 2.7 | 0.621 | 3.8 | 1.3 | 0.292 | 0.099 | 70 / 156 (over budget) |
| OpenSATM | unrestricted | 4.9 ± 3.7 | 5.0 ± 2.7 | 0.586 | 3.5 | 1.8 | 0.382 | 0.099 | 303 / 1475 |
| RF | 128 KB | 86.1 ± 4.1 | 28.6 ± 2.0 | 0.725 | 6.5 | 2.2 | 0.944 | 0.348 | 25 / 45 |
| RF | unrestricted | 86.1 ± 4.1 | 28.6 ± 2.0 | 0.725 | 6.5 | 2.2 | 0.944 | 0.348 | 25 / 45 |
| XGBoost | 128 KB | 56.1 ± 3.7 | 24.6 ± 0.2 | 0.816 | 5.9 | 4.0 | 0.886 | 0.235 | 10 / 22 |
| XGBoost | unrestricted | 56.1 ± 3.7 | 24.6 ± 0.2 | 0.816 | 5.9 | 4.0 | 0.886 | 0.235 | 10 / 22 |

The 256 KB, 512 KB and 1 MB rows, and the 1% and 10% budget tables, are in
`PHASE6_TABLES.md`, with every fold's selected configuration. They lie between the two rows shown
here.

**Per-family unknown recall (128 KB, 5% budget)**

| UNSW-NB15 | Analysis | Backdoor | DoS | Exploits | Fuzzers | Generic | Recon | Shellcode | Worms |
|---|---|---|---|---|---|---|---|---|---|
| TM | 72 | 82 | 86 | 69 | 85 | 41 | 51 | 69 | 63 |
| OpenSATM | 76 | 66 | 85 | 85 | 51 | 41 | 81 | 69 | 53 |
| RF | 100 | 99 | 93 | 84 | 84 | 99 | 35 | 91 | 80 |
| XGBoost | 100 | 98 | 95 | 94 | 87 | 99 | 45 | 93 | 94 |

| CICIDS2017 | Bot | BruteForce | DDoS | DoS | PortScan | WebAttack |
|---|---|---|---|---|---|---|
| TM | 40 | 46 | 15 | 100 | 100 | 86 |
| OpenSATM | 5 | 0 | 2 | 5 | 0 | 1 |
| RF | 40 | 98 | 100 | 100 | 79 | 100 |
| XGBoost | 18 | 17 | 5 | 98 | 100 | 98 |

### What Task 3 shows

- **Size budgets hardly bind.**
  - The inner loop chose small models even when no limit was set.
  - Each system's 128 KB result is within a few points of its unrestricted
    result. On CICIDS2017, RF, XGBoost and the TM pick the same or
    equivalent models at every budget.
  - So the Pareto curves (`figures/phase6/pareto_{unsw,cic}.png`) are
    nearly flat.
  - The ranking between systems comes from the model family, not from
    size.
- **UNSW-NB15:** the trees lead the TM by about 16–24 points of unknown
  recall and about 0.1 of known-attack F1 at every budget, with similar
  Normal false alarms. Reconnaissance is the one family where the TM
  (51%) and OpenSATM (81%) beat the trees (35–45%).
- **CICIDS2017:**
  - RF leads on unknown recall.
  - The single-stage TM beats XGBoost on unknown recall (64.5% vs 56.1%)
    with lower Normal false alarms, but has lower known-attack F1 (0.776
    vs 0.816).
  - Results vary a lot by family: the TM detects 15% of DDoS, while RF
    detects 100%.
- **OpenSATM is not viable on CICIDS2017.** Its Normal gate admits almost
  every new attack as Normal, and AUROC is below 0.5. This repeats Phase 5
  and Task 2.
- **Budget overruns after refit.** A few refitted pipelines exceed the
  budget they were selected under, because refitting on the full outer
  training set grows the model:
  - CICIDS2017 OpenSATM at 128 KB: max 156 KB;
  - UNSW-NB15 TM and OpenSATM at 512 KB: max 579 KB.

  The results above count them as selected, and the tables flag them.

### Inference cost (UNSW-NB15, DoS fold, seed 42)

Each budget winner for the DoS fold was retrained and then timed in a
fresh process on one thread (56):

- throughput: one batch of 50,000 encoded test rows, model scores plus the
  open-set decision;
- latency: 1,000 single-row calls;
- memory: RSS after loading the model, and the peak RSS increase during the
  batch.

Encoding is excluded; Phase 5 timed it separately. Where a system picked
the same model for several budgets, its rows are repeat measurements and
show the timing noise. Model KB here is the compact model alone, without
the encoder or thresholds.

| system | budget | model KB | rows/s | latency median µs | p95 µs | RSS after load MB | peak extra MB |
|---|---|---|---|---|---|---|---|
| OpenSATM | 128KB | 67 | 45164 | 179 | 193 | 119 | 65.8 |
| OpenSATM | 256KB | 67 | 43769 | 180 | 205 | 118 | 77.8 |
| OpenSATM | 512KB | 67 | 41481 | 202 | 216 | 118 | 73.9 |
| OpenSATM | 1MB | 67 | 41122 | 202 | 216 | 118 | 68.3 |
| OpenSATM | unrestricted | 67 | 37771 | 203 | 218 | 119 | 70.0 |
| RF | 128KB | 111 | 3663798 | 188 | 197 | 123 | 6.9 |
| RF | 256KB | 111 | 3493907 | 178 | 195 | 123 | 7.3 |
| RF | 512KB | 422 | 3217132 | 177 | 248 | 141 | 6.9 |
| RF | 1MB | 422 | 3233272 | 168 | 185 | 143 | 6.9 |
| RF | unrestricted | 1242 | 1578810 | 408 | 441 | 184 | 6.9 |
| TM | 128KB | 25 | 27903 | 187 | 203 | 120 | 62.8 |
| TM | 256KB | 25 | 28231 | 175 | 187 | 120 | 62.7 |
| TM | 512KB | 25 | 28445 | 175 | 187 | 120 | 62.8 |
| TM | 1MB | 25 | 29021 | 175 | 187 | 120 | 97.8 |
| TM | unrestricted | 25 | 29349 | 175 | 187 | 121 | 86.0 |
| XGBoost | 128KB | 78 | 381968 | 90 | 97 | 117 | 3.4 |
| XGBoost | 256KB | 78 | 422854 | 85 | 92 | 116 | 2.8 |
| XGBoost | 512KB | 78 | 382982 | 86 | 98 | 117 | 1.8 |
| XGBoost | 1MB | 78 | 417749 | 78 | 88 | 117 | 2.1 |
| XGBoost | unrestricted | 78 | 410002 | 85 | 89 | 116 | 1.8 |

- **Single-row latency is similar for all systems:** about 80–200 µs, and
  400 µs for the largest RF. At this scale Python call overhead dominates.
- **Batch throughput separates them sharply:**
  - RF: 1.6–3.7 M rows/s;
  - XGBoost: about 0.4 M rows/s;
  - TM: about 28k rows/s (OpenSATM about 40k).

  The TM path (`tm_fast.class_votes`) evaluates every clause for every row
  in numpy, without the bit-parallel kernels a deployed TM would use. These
  numbers measure this implementation, not the best a TM can do.
- **TM batch memory.** The TM's peak extra memory for a 50k-row batch is
  60–100 MB: the clause-output matrix. Scoring in smaller chunks would
  reduce it. The trees need 2–7 MB.
- **Model sizes:** the DoS TM picks are 25 KB (single-stage) and 67 KB
  (OpenSATM), smaller than RF (111–1242 KB) and XGBoost (78 KB).


---

## Deviations and incidents

1. **XGBoost grid (protocol deviation 1, made before any selection).** The
   300-round settings were dropped. See `PHASE6_PROTOCOL.md`.
2. **CICIDS2017 raw path (2026-11-30, before any CICIDS2017 selection).**
   - The first CICIDS2017 run failed at load time. The raw CSVs are in
     `cicids2017/raw/csv/`, not `cicids2017/raw/`.
   - No CICIDS2017 output had been produced, so nothing needed discarding.
   - After the path fix, the audit, the 15 pairs, the rebuild, selection and
     refits all ran unchanged.
3. **Benchmark re-run.**
   - The size benchmark first failed: its spawned training workers could
     not import the refit module.
   - The module is now registered when the script loads. The benchmark was
     then run alone on an idle machine, as the protocol requires.
4. **Pauses.** The runs were paused twice and resumed with SIGSTOP/SIGCONT.
   No process was restarted, and no partial result was reused.

## Where the numbers are

In this repository:

| path | contents |
|---|---|
| `PHASE6_TABLES.md` | every result table: Task 2 at the 1/5/10% budgets with ties and saturation; Tasks 1 and 3 outer tables for every size budget; the selected configuration per fold; the benchmark |
| `figures/phase6/pareto_{unsw,cic}.png` | Pareto curves: pipeline size vs unknown recall and known-attack F1 |
| `figures/phase6/score_distributions_{unsw,cic}.png` | Task 2 score distributions |
| `PHASE6_PROTOCOL.md` | the pre-registered protocol and its deviations |

The raw outputs are research artifacts too large for the repository. They
stay in `~/tm_scratch/`:

| path | contents |
|---|---|
| `phase6/<ds>/pair_*/results.json` | inner results per pair |
| `phase6/<ds>/selection.json` | selections |
| `phase6/<ds>/outer.json`, `outer_cache.json` | outer results |
| `phase6/report_<ds>.md` | full tables (57) |
| `phase6/plots/pareto_<ds>.png` | Pareto plots |
| `phase6/unsw/benchmark.json` | benchmark |
| `data_v2/phase6/score_mechanisms.json`, `data_cic/phase6/score_mechanisms_cic.json` | Task 2 scores |
| `data_v2/phase6/plots/score_distributions_unsw.png`, `data_cic/phase6/plots/score_distributions_cic.png` | Task 2 score distributions |
| `data_v2/phase6/explain_tm_unclipped.json` | unclipped explanations |
| `data_cic/phase6/cicids_window_audit.json` | CICIDS2017 window audit |
| `logs/phase6/` | logs |

Scripts, in `paper 3/scripts/`:

| script | role |
|---|---|
| 50 | unclipped votes |
| 51 | inner pairs |
| 52 | CICIDS2017 audit |
| 53 | Task 2 scoring mechanisms |
| 54 | selection |
| 55 | outer refit |
| 56 | benchmark |
| 57 | report |
| 58 | collects the tables and figures into this repository |
