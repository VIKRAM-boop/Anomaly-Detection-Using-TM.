# Reproducing the TM implementation audit

Every number in `TM_IMPLEMENTATION_AUDIT.md`, `AUDIT_TABLES.md` and
`results/audit/r2/R2_TABLES.md` comes from the commands below.

## Environment

- Python 3.12.4 (Anaconda), macOS 26.3 on Apple silicon (arm64), 8 cores,
  8 GB RAM.
- Packages: exact versions are in `requirements-audit.txt`, including tmu
  0.7.1.

```bash
python -m pip install -r requirements-audit.txt
```

tmu never reseeds its C random generator. A seed therefore reproduces a
model only as the first model of a fresh process, so every training path
runs one model per process (a spawn pool with `maxtasksperchild=1`).

Raw data: as for Phase 6 (`REPRODUCE_PHASE6.md`, section 3).
`raw_data/` holds UNSW-NB15 and `raw_data_full/` holds CICIDS2017.

## Where outputs go

| where | contents |
|---|---|
| `~/tm_scratch/audit/` (revision 1) | written by the scripts |
| `~/tm_scratch/audit/r2/` (revision 2) | written by the scripts |
| `results/audit/` and `results/audit/r2/` | the committed copies (JSON, index arrays, logs) |
| `~/tm_scratch/phase6_budgetfix_rows/` (corrected selection and refit) | a working copy of `results/phase6/<ds>/`; the refit outputs are summarised in `results/audit/r2/phase6_budgetfix_rows_compare.json` |

Run every command from `scripts/`:

```bash
cd "paper 3/scripts"
PY=python      # the environment above
```

## Tests (about 2.5 minutes)

```bash
cd "paper 3"
python -m pytest -v tests/test_tm_audit.py tests/test_revision2.py \
  --junitxml=results/audit/tests/junit.xml | tee results/audit/tests/pytest_output.txt
```

Expected result: 129 passed (35 + 94).

## Decision code: corrected (default) and legacy

The corrected decision code (`openset_core`, `CalibratedV2`,
`SingleStageV2`, no score perturbation) is the default.
`TM_LEGACY_DECISIONS=1` restores the original Phase 3–6 code. Use it only to
reproduce historical numbers, as in the Phase 6 refit below.

## Revision 1 (commit `31c98a9`)

These numbers were produced with the legacy decision code. To reproduce
them exactly, set `TM_LEGACY_DECISIONS=1` for 72.

```bash
$PY 70_audit_inference.py both              # Task 1: native vs custom vs reference
$PY 71_synthetic.py                         # Task 2: synthetic Boolean rules
for ds in unsw cic; do
  for st in prep c0 lc data hp gate ladder; do
    TM_LEGACY_DECISIONS=1 $PY 72_diagnostics.py $ds $st   # Tasks 3-6, 10
  done
  $PY 73_seed_serial.py $ds                 # Tasks 8-9
  $PY 74_gate_outer.py $ds                  # Task 6.1 (stored Phase 6 counts)
done
$PY 75_audit_tables.py && $PY 76_audit_tables_diag.py     # AUDIT_TABLES.md
```

## Revision 2

### 1. Retrospective budget check of Phase 6's selection (A2, A5, A10)

Reads `results/phase6/<ds>/` only. It first verifies that Phase 6's
selection is reproduced exactly.

```bash
for ds in unsw cic; do $PY 77_budget_reselect.py $ds rows; done
# -> ~/tm_scratch/audit/task7_budget_reselect_rows.json
#    ~/tm_scratch/phase6_budgetfix_rows/<ds>/selection.json
```

Ambiguous one-row class-conditional picks: these runs retrain the inner
pairs, check the legacy reconstruction and recalibrate with the corrected
code (about 10 minutes per dataset).

```bash
for ds in unsw cic; do $PY 81_resolve_ambiguous.py $ds; done   # -> ~/tm_scratch/audit/r2/resolve_<ds>.json
```

Refit of the changed CICIDS2017 picks, using Phase 6's outer refit (55) with
the legacy decision code, so that only the selection changes (about 25
minutes):

```bash
R2_FIX_DIR=phase6_budgetfix_rows TM_LEGACY_DECISIONS=1 $PY 78_budget_refit.py cic Bot BruteForce DDoS WebAttack
R2_FIX_DIR=phase6_budgetfix_rows $PY 79_budget_compare.py cic
# -> ~/tm_scratch/audit/r2/phase6_budgetfix_rows_compare.json
```

UNSW-NB15 needs no refit, because no pick changes.

### 2. Diagnostic pairs (Tasks 3–10)

Seven pairs, five stages each. With the Mac awake, the CICIDS2017 pairs
take 75–80 minutes each and the UNSW-NB15 pairs 2.7–3 hours each, about
15 hours in total. The whole run is in `r2_run.sh` (repository copy:
`scripts/r2_run.sh`). It skips finished stages and deletes the large
regenerable arrays when a pair is done.

```bash
caffeinate -i bash r2_run.sh     # keep the Mac awake and on mains power
```

That is equivalent to:

```bash
for p in "cic DDoS PortScan" "cic BruteForce DDoS" "cic DoS PortScan" \
         "unsw DoS Fuzzers" "unsw Analysis DoS" "unsw Backdoor Exploits" "unsw Reconnaissance Shellcode"; do
  for st in prep grid epochs hp final; do
    $PY -W ignore 82_r2_diagnostics.py $p $st
  done
done
```

Each stage writes `~/tm_scratch/audit/r2/<ds>/<a>__<b>/<stage>.json`:

| stage | what it does |
|---|---|
| prep | builds the pair with Phase 6's code; saves `cap_idx.npy`, `meta.json` |
| grid | Phase 6's TM grid and the tree grid; Task 3 and 4 quantification, bank scales and selection |
| epochs | checkpoints 1/2/5/10/20 |
| hp | coordinate search |
| final | `S_bal` (`S_bal_cap_pos.npy`, `S_bal_fit_idx.npy`), matched and model-specific systems for seeds 7, 42 and 99, the native tmu reference and the mechanism tables |

A smoke test of every stage on tiny settings, run in a few minutes:

```bash
R2_SMOKE=1 $PY 82_r2_diagnostics.py cic DDoS PortScan prep   # then grid, epochs, hp, final
```

### 3. Tables and the repository copy

```bash
mkdir -p ../results/audit/r2
rsync -a --exclude 'X_*' --exclude 'C_*' --exclude 'y_fit.npy' --exclude 'y_smote.npy' \
  ~/tm_scratch/audit/r2/ ../results/audit/r2/
rsync -a ~/tm_scratch/logs/r2/ ../results/audit/logs/r2/
cp ~/tm_scratch/audit/task7_budget_reselect_rows.json ../results/audit/
$PY 84_r2_tables.py                       # -> results/audit/r2/R2_TABLES.md
$PY 83_check_references.py TM_IMPLEMENTATION_AUDIT.md AUDIT_TABLES.md REPRODUCE_AUDIT.md
```

The last command exits with status 1 if any path cited in the three
documents is not in the repository.
