# Reproducing Phase 6

This guide covers two levels:

1. **Regenerate every Phase 6 table and figure from the published outputs.**
   This needs only this repository and takes about a minute.
2. **Rerun the experiments from the raw datasets.** This takes days of CPU
   time.

## 1. Tables and figures from the published outputs

`results/phase6/` holds the raw outputs of every Phase 6 step. They are
listed in its file map below.

```bash
cd "paper 3/scripts"
python 58_phase6_tables.py      # rebuilds PHASE6_TABLES.md, results/phase6/reports/, figures/phase6/
```

`58` reads only `results/phase6/` and calls `57_phase6_report.py` on it. Two
details:

- The CSV files in `results/phase6/csv/` are flattened copies of the same
  JSON.
- `60_export_results.py` produced the CSVs and copied the JSON into the
  repository. Rerun it only after rerunning the experiments.

## 2. Environment

The machine and software that produced every number in Phase 6:

| item | value |
|---|---|
| hardware | Apple M1 (4 performance + 4 efficiency cores, 8 logical CPUs), 8 GB RAM |
| OS | macOS 26.3 (arm64) |
| Python | 3.12.4 (Anaconda) |
| numpy | 1.26.4 |
| pandas | 2.2.2 |
| pyarrow | 14.0.2 |
| scipy | 1.13.1 |
| scikit-learn | 1.4.2 |
| imbalanced-learn | 0.12.3 |
| tmu | 0.7.1 |
| xgboost | 3.4.1 |
| lightgbm | 4.7.0 (earlier-phase baselines only) |
| numba | 0.59.1 |
| matplotlib | 3.8.4 |
| shap | 0.49.1 (TreeSHAP, explanation comparison) |

`requirements-phase6.txt` pins these versions.

Parallelism:

- TM training uses 7 worker processes (`N_WORKERS` in `51`).
- Tree training uses 8 threads (`TREE_JOBS`).
- Every inference benchmark runs on 1 thread.

Timing results depend on this machine. The detection results depend only on
the seeds and the library versions.

## 3. Data

| dataset | source files | location used |
|---|---|---|
| UNSW-NB15 | the four `UNSW-NB15_[1-4].csv` and `NUSW-NB15_features.csv` | `paper 3/raw_data_full/` |
| CICIDS2017 | the corrected release of Engelen et al. (2021), one CSV per weekday (`Monday-WorkingHours.csv` … `Friday-WorkingHours.csv`) | `~/tm_scratch/cicids2017/raw/csv/` |

The scripts write their working data to the directory named by
`TM_DATA_DIR`. Phase 6 uses these directories:

| directory | contents |
|---|---|
| `~/tm_scratch/data` | the original windows |
| `~/tm_scratch/data_v2` | UNSW-NB15: corrected windows, Phase 5 and 6 inputs and models |
| `~/tm_scratch/data_cic` | CICIDS2017: Phase 5 inputs and models |
| `~/tm_scratch/data_cic6` | CICIDS2017: Phase 6 outer-fold inputs |
| `~/tm_scratch/phase6/` | Phase 6 inner, selection, outer and benchmark outputs |

## 4. Execution order

The driver scripts that actually ran these steps are in
`results/phase6/drivers/`. Their logs are in `results/phase6/logs/`.

### 4.1 Phase 5 inputs (Phase 6 starts from these)

```bash
S="paper 3/scripts"; PY=python
# UNSW-NB15 windows: original (00), then corrected, completed flows only (00b)
$PY $S/00_build_temporal_windows.py         # writes paper 3/data/temporal (our runs used a copy at ~/tm_scratch/data/temporal)
TM_DATA_DIR=~/tm_scratch/data_v2 TM_SOURCE_WINDOWS=~/tm_scratch/data/temporal $PY $S/00b_build_windows_v2.py
for F in Analysis Backdoor DoS Exploits Fuzzers Generic Reconnaissance Shellcode Worms; do
  TM_DATA_DIR=~/tm_scratch/data_v2 TM_SOURCE_WINDOWS=~/tm_scratch/data/temporal $PY $S/00b_build_windows_v2.py --exclude $F
done
# then results/phase6/drivers/phase5_rerun.sh, which runs, with TM_DATA_DIR=data_v2:
#   09_openset_preprocess.py <F> medium {smote,none}                      outer-fold arrays
#   10_train_family_banks.py <F> medium <seed> {smote,none}               family banks
#   25_train_single_stage.py {smote,none} <seeds>                         multi-class TM
#   20_openset_baselines.py                                               tree baselines
# and results/phase6/drivers/phase5_part2.sh for CICIDS2017 (40_cicids_prepare.py,
# 10 with TM_DATA_DIR=data_cic).
```

The tuned TM configurations that `10` reads (`<data>/tuned/open_<family>.json`)
are copied in `results/phase6/inputs/tuned_{unsw,cic}/`.

### 4.2 Phase 6 (first run, `phase6.sh`, `phase6_part3.sh`)

```bash
# Task 2 inputs: unclipped class votes of every Phase 5 model
$PY $S/50_score_votes.py unsw cic
# Task 1: inner loop, one run per unordered family pair (36 + 15 runs, ~15-22 min each)
for pair in <itertools.combinations of the families>; do $PY $S/51_nested_inner.py unsw A B; done
for pair in <...CICIDS2017 families...>; do $PY $S/51_nested_inner.py cic A B; done
$PY $S/52_cicids_window_audit.py
# CICIDS2017 outer-fold rebuild with Phase 6 windows
TM_DATA_DIR=~/tm_scratch/data_cic6 CIC_WINDOWS=phase6 \
  $PY $S/40_cicids_prepare.py ~/tm_scratch/cicids2017/raw/csv smote none
```

### 4.3 Phase 6 revision (`phase6r_train.sh`, then `phase6r_rest.sh`)

The drivers are in `results/phase6/drivers/`. `phase6r_main.sh` is kept as
a record of the first attempt; its steps did not run (see
`PHASE6_RESULTS.md`, "Deviations and incidents"). `phase6r_rest.sh` ran
them, from a copy of `scripts/` on a local disk. Run the scripts from a
folder that is not cloud-synced: a cloud-evicted file can time out when
Python reads it.

```bash
# five seeds for Task 2: the Phase 5 models for seeds 99 and 2024
for st in smote none; do for F in <UNSW families>; do for s in 99 2024; do
  TM_DATA_DIR=~/tm_scratch/data_v2 $PY $S/10_train_family_banks.py $F medium $s $st; done; done
  TM_DATA_DIR=~/tm_scratch/data_v2 $PY $S/25_train_single_stage.py $st 99,2024; done
for F in <CICIDS2017 families>; do for s in 99 2024; do
  TM_DATA_DIR=~/tm_scratch/data_cic $PY $S/10_train_family_banks.py $F medium $s smote; done; done
$PY $S/50_score_votes.py unsw cic
$PY $S/53_score_mechanisms.py unsw          # Task 2, five seeds
$PY $S/53_score_mechanisms.py cic
# Tasks 1 and 3: strict selection, then strict outer refits on five seeds
$PY $S/54_nested_select.py unsw; $PY $S/54_nested_select.py cic
$PY $S/55_outer_refit.py unsw;   $PY $S/55_outer_refit.py cic
# Task 2 explanations, five seeds
TM_DATA_DIR=~/tm_scratch/data_v2 TM_EXPLAIN_SEEDS=7,42,99,1234,2024 TM_EXPLAIN_OUT=explain_tm_clipped_5seed.json \
  $PY $S/32_explain_compare.py --folds dos,fuzzers --models tm
TM_DATA_DIR=~/tm_scratch/data_v2 TM_EXPLAIN_SEEDS=7,42,99,1234,2024 TM_SCORE=unclipped \
  TM_EXPLAIN_OUT=explain_tm_unclipped_5seed.json $PY $S/32_explain_compare.py --folds dos,fuzzers --models tm
# CICIDS2017 global-chronology feasibility
$PY $S/59_cicids_global_chrono.py
# inference cost (run with nothing else on the machine)
$PY $S/56_size_benchmark.py unsw; $PY $S/56_size_benchmark.py cic
# outputs into the repository, then tables and figures
$PY $S/60_export_results.py
$PY $S/58_phase6_tables.py
```

Every step skips work that is already done, so a stopped run can be
restarted with the same command. The exceptions are `55` and `56`: they
skip whole folds or runs that are already recorded.

### Seeds

- Phase 6 uses seeds 7, 42, 99, 1234 and 2024 for every TM, RF and XGBoost
  model in the outer evaluation and in Task 2. These are the same five seeds
  as Phases 3 and 4.
- The inner loop (`51`) trains one model per candidate with seed 42.
- The benchmark measures seeds 42 and 1234.
- Tie-break jitter uses seed 0 for the scores (vb, tb, vf, tf). The
  validation-held-out rows use seeds 11 and 12 (seed 13 for the multi-class
  TM).

## 5. File map of `results/phase6/`

| path | produced by | contents |
|---|---|---|
| `<ds>/pair_<a>__<b>/results.json` | 51 | every inner candidate × inner fold × rule × budget: pseudo-unknown recall, known-attack F1, J, known rejection, Normal false alarm, compact and native sizes |
| `<ds>/selection.json` | 54 | strict selection per system × size budget × outer fold, with its fixed fallback ranking |
| `<ds>/selection_v1_meansize.json` | 54 (v1) | selection before the correction (mean-size eligibility) |
| `<ds>/outer_budget_enforcement.json` | 55 | per fold: accepted configuration and rank, rejected refits with their sizes, infeasible budgets, encoder sizes and verification |
| `<ds>/outer_cache_v2.json` | 55 | per fold × configuration × seed: all metrics and rejection counts at 1/5/10%, calibrated thresholds, model and pipeline bytes |
| `<ds>/outer_v2.json` | 55 | five-seed summaries: family average, micro, per family, with Wilson intervals |
| `<ds>/outer_encoders.json` | 55 | refitted outer encoders: sizes and exact-match verification |
| `<ds>/outer_v1_3seed_meansize.json`, `outer_cache_v1.json` | 55 (v1) | results before the corrections |
| `<ds>/benchmark_v2.json` | 56 | inference cost per fold × seed × configuration, model-only and end-to-end, with hardware |
| `unsw/benchmark_v1.json` | 56 (v1) | the first benchmark (one fold, one seed, model-only) |
| `task2/score_mechanisms*.json` | 53 | Task 2: every mechanism × rule × budget, per seed and per family; ties; saturation |
| `task2/score_histograms_*.json` | 53 | data behind the score-distribution figures |
| `task2/explain_*.json` | 32 | TM explanation tests, clipped and unclipped scores |
| `cicids/cicids_window_audit.json` | 52 | CICIDS2017 window/partition audit |
| `cicids/cicids_global_chrono.json` | 59 | CICIDS2017 globally chronological split: feasibility counts |
| `csv/*.csv` | 60 | flat tables: seed-wise × family-wise outer results, thresholds, selections, every inner row, benchmark runs |
| `reports/report_<ds>.md` | 57 | per-dataset report (part of `PHASE6_TABLES.md`) |
| `logs/`, `drivers/` | — | the execution logs and the shell drivers that produced all of the above |
