#!/bin/bash
# Phase 6 revision, remaining steps. Runs from a local copy of the scripts
# (~/tm_scratch/run_p3/scripts) because files in the cloud-synced Desktop
# folder can be evicted and time out on read. Stops at the first failure;
# a step with an empty log counts as a failure.
S=$HOME/tm_scratch/run_p3/scripts
PY=/opt/anaconda3/bin/python3
L=$HOME/tm_scratch/logs/phase6r
cd "$S" || exit 1
run() {
  name=$1; shift; echo "######## $name $(date '+%d %H:%M')"
  "$@" > "$L/$name.log" 2>&1; rc=$?
  if [ $rc -ne 0 ] || [ ! -s "$L/$name.log" ]; then echo "FAILED $name rc=$rc"; exit 1; fi
}
# outer_unsw was started by hand; wait for it
while pgrep -f "55_outer_refit.py unsw" > /dev/null; do sleep 60; done
grep -q "^exit 0" $L/outer_unsw.log && [ -s $HOME/tm_scratch/phase6/unsw/outer_v2.json ] || { echo "FAILED outer_unsw"; exit 1; }
echo "######## outer_unsw done $(date '+%d %H:%M')"
run task2_cic $PY -u 53_score_mechanisms.py cic
run outer_cic $PY -u 55_outer_refit.py cic
export TM_DATA_DIR=$HOME/tm_scratch/data_v2 TM_EXPLAIN_SEEDS=7,42,99,1234,2024
TM_EXPLAIN_OUT=explain_tm_clipped_5seed.json run explain_clipped5 $PY -u 32_explain_compare.py --folds dos,fuzzers --models tm
TM_SCORE=unclipped TM_EXPLAIN_OUT=explain_tm_unclipped_5seed.json run explain_unclipped5 $PY -u 32_explain_compare.py --folds dos,fuzzers --models tm
unset TM_DATA_DIR TM_EXPLAIN_SEEDS
run bench_unsw $PY -u 56_size_benchmark.py unsw
run bench_cic $PY -u 56_size_benchmark.py cic
run export $PY -u 60_export_results.py
run tables $PY -u 58_phase6_tables.py
echo "=== REST COMPLETE $(date '+%d %H:%M') ==="
