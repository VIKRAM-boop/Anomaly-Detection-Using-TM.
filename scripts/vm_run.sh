#!/bin/bash
# GCP VM: UNSW-NB15 rest of Phase 7 with 6 lock-aware epoch runners, final selection, outer with 9 family processes.
PY=/opt/anaconda3/bin/python3
S=$HOME/tm_scratch/repo_clone/scripts; L=$HOME/tm_scratch/logs/p7; A=$HOME/tm_scratch/p7; ds=unsw
mkdir -p $L; cd "$S" || exit 1
unset P7_SMOKE TM_LEGACY_DECISIONS R2_SMOKE
rm -rf $A/locks
ep() {
  for pr in $($PY -c "import json;print(' '.join(json.load(open('$A/$ds/epoch_requests.json'))))"); do
    d=$A/$ds/$pr
    [ -f "$d/epochs.json" ] && continue
    mkdir -p $A/locks; mkdir "$A/locks/ep_$pr" 2>/dev/null || continue
    a=$($PY -c "import json;print(json.load(open('$d/grid.json'))['pair'][0])")
    b=$($PY -c "import json;print(json.load(open('$d/grid.json'))['pair'][1])")
    echo "######## $ds $pr epochs $(date '+%d %H:%M') [$1]"
    DC_WORKERS=4 $PY -u -W ignore 90_p7_inner.py $ds $a $b prep > "$L/${ds}_${pr}_eprep.log" 2>&1 || { echo "FAILED $ds $pr prep"; return 1; }
    DC_WORKERS=4 $PY -u -W ignore 90_p7_inner.py $ds $a $b epochs > "$L/${ds}_${pr}_epochs.log" 2>&1 || { echo "FAILED $ds $pr epochs"; return 1; }
    rm -f "$d"/X_fit_packed.npy "$d"/X_smote_packed.npy "$d"/C_cap.npy "$d"/y_fit.npy "$d"/y_smote.npy \
          "$d"/X_pu_*.npy "$d"/C_pu_*.npy "$d"/C_val.npy "$d"/X_val.npy "$d"/X_fit_F.npy "$d"/X_smote_F.npy
    echo "######## $ds $pr epochs done $(date '+%d %H:%M') [$1]"
  done
}
pids=(); for i in 1 2 3 4 5 6; do ep r$i & pids+=($!); sleep 20; done
for p in "${pids[@]}"; do wait $p || { echo "FAILED epochs runner"; exit 1; }; done
for pr in $($PY -c "import json;print(' '.join(json.load(open('$A/$ds/epoch_requests.json'))))"); do
  [ -f "$A/$ds/$pr/epochs.json" ] || { echo "FAILED $ds $pr epochs missing"; exit 1; }; done
echo "######## $ds select final $(date '+%d %H:%M')"
$PY -W ignore 91_p7_select.py $ds final > "$L/${ds}_select_final.log" 2>&1 || { echo "FAILED select final"; exit 1; }
echo "######## $ds outer (9 processes) $(date '+%d %H:%M')"
pids=(); for u in Analysis Backdoor DoS Exploits Fuzzers Generic Reconnaissance Shellcode Worms; do
  DC_WORKERS=3 $PY -u -W ignore 92_p7_outer.py $ds $u > "$L/${ds}_outer_$u.log" 2>&1 & pids+=($!); sleep 120; done
f=0; for p in "${pids[@]}"; do wait $p || f=1; done
[ $f = 1 ] && { echo "FAILED outer"; exit 1; }
echo "######## unsw rest finished $(date '+%d %H:%M')"
