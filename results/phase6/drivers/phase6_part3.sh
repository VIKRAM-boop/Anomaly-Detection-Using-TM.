#!/bin/bash
# Phase 6 follow-up: re-run the CICIDS2017 steps (raw CSVs are in raw/csv),
# then the unclipped explanations and, last on a quiet machine, the benchmark.
S="/Users/vikram/Desktop/TM Anomaly detection./paper 3/scripts"
PY=/opt/anaconda3/bin/python3
L=$HOME/tm_scratch/logs/phase6
cd "$S"
run() { name=$1; shift; echo "######## $name $(date '+%d %H:%M')"; "$@" > "$L/$name.log" 2>&1 || echo "FAILED $name"; }
until grep -q "PHASE 6 COMPLETE" $L/master.log; do sleep 60; done
run cic_audit $PY -u 52_cicids_window_audit.py
C="Bot BruteForce DDoS DoS PortScan WebAttack"
$PY -c "import itertools,sys;[print(a,b) for a,b in itertools.combinations(sys.argv[1:],2)]" $C | while read a b; do
  run inner_cic_${a}_${b} $PY -u 51_nested_inner.py cic $a $b; done
if [ ! -f $HOME/tm_scratch/data_cic6/openset_medium_webattack_none/meta.json ]; then
  TM_DATA_DIR=$HOME/tm_scratch/data_cic6 CIC_WINDOWS=phase6 run cic_prepare6 $PY -u 40_cicids_prepare.py $HOME/tm_scratch/cicids2017/raw/csv smote none
fi
run select_cic $PY -u 54_nested_select.py cic
run outer_cic $PY -u 55_outer_refit.py cic
TM_DATA_DIR=$HOME/tm_scratch/data_v2 TM_SCORE=unclipped run explain_unclipped $PY -u 32_explain_compare.py --folds dos,fuzzers --models tm
run benchmark $PY -u 56_size_benchmark.py DoS
run report $PY -u 57_phase6_report.py
echo "=== PHASE 6 PART 3 COMPLETE $(date '+%d %H:%M') ==="
