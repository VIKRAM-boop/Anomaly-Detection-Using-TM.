#!/bin/bash
# Phase 6 driver: Task 2 analysis, nested inner loops (UNSW, CICIDS),
# CICIDS outer rebuild, selection, outer refits. Each step skips finished work.
S="/Users/vikram/Desktop/TM Anomaly detection./paper 3/scripts"
PY=/opt/anaconda3/bin/python3
L=$HOME/tm_scratch/logs/phase6
cd "$S"
run() { name=$1; shift; echo "######## $name $(date '+%d %H:%M')"; "$@" > "$L/$name.log" 2>&1 || echo "FAILED $name"; }

run task2_unsw $PY -u 53_score_mechanisms.py unsw
run task2_cic $PY -u 53_score_mechanisms.py cic

U="Analysis Backdoor DoS Exploits Fuzzers Generic Reconnaissance Shellcode Worms"
C="Bot BruteForce DDoS DoS PortScan WebAttack"
pairs() { $PY -c "import itertools,sys;[print(a,b) for a,b in itertools.combinations(sys.argv[1:],2)]" $@; }
pairs $U | while read a b; do run inner_unsw_${a}_${b} $PY -u 51_nested_inner.py unsw $a $b; done
run cic_audit $PY -u 52_cicids_window_audit.py
pairs $C | while read a b; do run inner_cic_${a}_${b} $PY -u 51_nested_inner.py cic $a $b; done

if [ ! -f $HOME/tm_scratch/data_cic6/openset_medium_webattack_none/meta.json ]; then
  TM_DATA_DIR=$HOME/tm_scratch/data_cic6 CIC_WINDOWS=phase6 run cic_prepare6 $PY -u 40_cicids_prepare.py $HOME/tm_scratch/cicids2017/raw smote none
fi
run select_unsw $PY -u 54_nested_select.py unsw
run select_cic $PY -u 54_nested_select.py cic
run outer_unsw $PY -u 55_outer_refit.py unsw
run outer_cic $PY -u 55_outer_refit.py cic
echo "=== PHASE 6 COMPLETE $(date '+%d %H:%M') ==="
