#!/bin/bash
S="/Users/vikram/Desktop/TM Anomaly detection./paper 3/scripts"
PY=/opt/anaconda3/bin/python3
L=$HOME/tm_scratch/logs/phase6
cd "$S"
until grep -q "PHASE 6 COMPLETE" $L/master.log; do sleep 60; done
echo "######## explain_unclipped $(date '+%d %H:%M')"
TM_DATA_DIR=$HOME/tm_scratch/data_v2 TM_SCORE=unclipped $PY -u 32_explain_compare.py --folds dos,fuzzers --models tm > $L/explain_unclipped.log 2>&1 || echo FAILED explain
echo "######## benchmark $(date '+%d %H:%M')"
$PY -u 56_size_benchmark.py DoS > $L/benchmark.log 2>&1 || echo FAILED benchmark
echo "=== PART 2 COMPLETE $(date '+%d %H:%M') ==="
