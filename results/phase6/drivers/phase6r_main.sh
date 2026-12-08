#!/bin/bash
# Phase 6 revision, step 2 (after phase6r_train.sh): strict-budget five-seed
# outer refits, five-seed explanations, end-to-end benchmark (alone on the
# machine), export of raw outputs into the repository, tables and figures.
S="/Users/vikram/Desktop/TM Anomaly detection./paper 3/scripts"
PY=/opt/anaconda3/bin/python3
L=$HOME/tm_scratch/logs/phase6r
cd "$S"
run() { name=$1; shift; echo "######## $name $(date '+%d %H:%M')"; "$@" > "$L/$name.log" 2>&1 || echo "FAILED $name"; }
until grep -q "TRAIN COMPLETE" $L/master_train.log; do sleep 60; done
run outer_unsw $PY -u 55_outer_refit.py unsw
run outer_cic $PY -u 55_outer_refit.py cic
export TM_DATA_DIR=$HOME/tm_scratch/data_v2 TM_EXPLAIN_SEEDS=7,42,99,1234,2024
TM_EXPLAIN_OUT=explain_tm_clipped_5seed.json run explain_clipped5 $PY -u 32_explain_compare.py --folds dos,fuzzers --models tm
TM_SCORE=unclipped TM_EXPLAIN_OUT=explain_tm_unclipped_5seed.json run explain_unclipped5 $PY -u 32_explain_compare.py --folds dos,fuzzers --models tm
unset TM_DATA_DIR TM_EXPLAIN_SEEDS
run bench_unsw $PY -u 56_size_benchmark.py unsw
run bench_cic $PY -u 56_size_benchmark.py cic
run export $PY -u 60_export_results.py
run tables $PY -u 58_phase6_tables.py
echo "=== MAIN COMPLETE $(date '+%d %H:%M') ==="
