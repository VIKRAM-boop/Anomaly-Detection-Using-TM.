#!/bin/bash
# Phase 6 revision, step 1: Task 2 models for the two extra seeds (99, 2024),
# exactly as Phase 5 trained seeds 7/42/1234; then their unclipped votes and
# the five-seed Task 2 analysis.
S="/Users/vikram/Desktop/TM Anomaly detection./paper 3/scripts"
PY=/opt/anaconda3/bin/python3
L=$HOME/tm_scratch/logs/phase6r
cd "$S"
run() { name=$1; shift; echo "######## $name $(date '+%d %H:%M')"; "$@" > "$L/$name.log" 2>&1 || echo "FAILED $name"; }
FAMS="Analysis Backdoor DoS Exploits Fuzzers Generic Reconnaissance Shellcode Worms"
CF="Bot BruteForce DDoS DoS PortScan WebAttack"
export TM_DATA_DIR=$HOME/tm_scratch/data_v2
for st in smote none; do
  for f in $FAMS; do for s in 99 2024; do
    sfx=$([ $st = none ] && echo _none); d=$TM_DATA_DIR/banks_medium_$(echo $f | tr A-Z a-z)${sfx}_s$s
    [ -f $d/banks_meta.json ] || run banks_${f}_${st}_s$s $PY -u 10_train_family_banks.py $f medium $s $st; done; done
  run single_$st $PY -u 25_train_single_stage.py $st 99,2024
done
export TM_DATA_DIR=$HOME/tm_scratch/data_cic
for f in $CF; do for s in 99 2024; do
  d=$TM_DATA_DIR/banks_medium_$(echo $f | tr A-Z a-z)_s$s
  [ -f $d/banks_meta.json ] || run cic_banks_${f}_s$s $PY -u 10_train_family_banks.py $f medium $s smote; done; done
unset TM_DATA_DIR
run votes $PY -u 50_score_votes.py unsw cic
run task2_unsw $PY -u 53_score_mechanisms.py unsw
run task2_cic $PY -u 53_score_mechanisms.py cic
echo "=== TRAIN COMPLETE $(date '+%d %H:%M') ==="
