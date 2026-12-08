#!/bin/bash
# Phase 5 part 2: Task 2 selection on UNSW (v2), Task 6 on CICIDS2017 with
# the selected configuration, Task 4 explanations, Task 3 benchmark (last,
# on an otherwise idle machine), tables.
S="/Users/vikram/Desktop/TM Anomaly detection./paper 3/scripts"
PY=/opt/anaconda3/bin/python3
L=$HOME/tm_scratch/logs/phase5
V2=$HOME/tm_scratch/data_v2; CICD=$HOME/tm_scratch/data_cic
cd "$S"
run() { name=$1; shift; echo "######## $name $(date +%H:%M)"; "$@" > "$L/$name.log" 2>&1 || echo "FAILED $name"; }
until grep -q "PHASE5 RERUN COMPLETE" $L/master.log; do sleep 60; done

TM_DATA_DIR=$V2 run task2_v2 $PY -u 30_task2_compare.py
# the configuration chosen for most UNSW folds is carried to CICIDS unchanged
read ARCH STRAT RULE <<< $($PY -c "
import json, collections
c = json.load(open('$V2/phase5/task2.json'))['selection']['TM']['chosen']
print(*collections.Counter(tuple(v['config']) for v in c.values()).most_common(1)[0][0])")
echo "selected on UNSW validation: $ARCH $STRAT $RULE" | tee $L/selected.txt

CF="Bot BruteForce DDoS DoS PortScan WebAttack"
export TM_DATA_DIR=$CICD
if [ "$ARCH" = "single_mc" ]; then
  run cic_single $PY -u 25_train_single_stage.py $STRAT 7,42,1234 $CF
else
  for f in $CF; do for s in 7 42 1234; do
    run cic_banks_${f}_s$s $PY -u 10_train_family_banks.py $f medium $s $STRAT; done; done
fi
BASELINE_JOBS=6 BASELINE_SEEDS=42,7,1234 run cic_trees $PY -u 41_cicids_trees.py
TM_FAMILIES=bot,bruteforce,ddos,dos,portscan,webattack run task2_cic $PY -u 30_task2_compare.py

export TM_DATA_DIR=$V2
run explain $PY -u 32_explain_compare.py --folds dos,fuzzers
TM_STRATEGY=$STRAT run benchmark $PY -u 31_benchmark.py --fold dos --threads 1,8
run tables $PY -u 33_phase5_tables.py $HOME/tm_scratch/data $V2 $CICD
echo "=== PHASE5 PART2 COMPLETE $(date +%H:%M) ==="
