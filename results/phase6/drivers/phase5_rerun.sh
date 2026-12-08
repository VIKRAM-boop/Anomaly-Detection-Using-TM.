#!/bin/bash
# Phase 5 Task 1: rerun on corrected windows (00b) with per-family exclusion
export TM_DATA_DIR=$HOME/tm_scratch/data_v2
S="/Users/vikram/Desktop/TM Anomaly detection./paper 3/scripts"
PY=/opt/anaconda3/bin/python3
L=$HOME/tm_scratch/logs/phase5
cd "$S"
FAMS="Analysis Backdoor DoS Exploits Fuzzers Generic Reconnaissance Shellcode Worms"
SEEDS="7 42 1234"
run() { name=$1; shift; echo "######## $name $(date +%H:%M)"; "$@" > "$L/$name.log" 2>&1 || echo "FAILED $name"; }

run prep_closed_smote $PY -u 01c_preprocess_temporal.py smote 5 medium
run prep_closed_none $PY -u 01c_preprocess_temporal.py none 5 medium
for st in smote none; do for f in $FAMS; do
  run prep_${f}_${st} $PY -u 09_openset_preprocess.py $f medium $st; done; done
for st in smote none; do for s in $SEEDS; do
  run closed_${st}_s$s $PY -u 02c_train_with_scores.py medium $s $st; done; done
for st in smote none; do
  for f in $FAMS; do for s in $SEEDS; do
    run banks_${f}_${st}_s$s $PY -u 10_train_family_banks.py $f medium $s $st; done; done
  run eval_banks_$st $PY -u 24_single_stage.py banks medium $st
  run single_$st $PY -u 25_train_single_stage.py $st 7,42,1234
  run eval_mc_$st $PY -u 24_single_stage.py mc medium $st
done
export BASELINE_JOBS=6 BASELINE_SEEDS=42,7,1234
export BASELINE_REPR=continuous_medium; run baselines_continuous_medium $PY -u 20_openset_baselines.py
export BASELINE_REPR=boolean; run baselines_boolean $PY -u 20_openset_baselines.py
run encoding_closed $PY -u 27_encoding_study.py tm trees
echo "=== PHASE5 RERUN COMPLETE $(date +%H:%M) ==="
