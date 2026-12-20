#!/bin/bash
# Phase 7 after the inner grid: selection (grid pass) -> epoch retraining on inner pairs -> final selection -> outer.
PY=/opt/anaconda3/bin/python3
S=$HOME/tm_scratch/repo_clone/scripts
L=$HOME/tm_scratch/logs/p7
A=$HOME/tm_scratch/p7
mkdir -p "$L"; cd "$S" || exit 1
unset P7_SMOKE TM_LEGACY_DECISIONS R2_SMOKE
for ds in "$@"; do
  echo "######## $ds select grid $(date '+%d %H:%M')"
  $PY -W ignore 91_p7_select.py $ds grid > "$L/${ds}_select_grid.log" 2>&1 || { echo "FAILED $ds select grid"; exit 1; }
  head -1 "$L/${ds}_select_grid.log"
  for pr in $($PY -c "import json;print(' '.join(json.load(open('$A/$ds/epoch_requests.json'))))"); do
    d=$A/$ds/$pr
    if [ -f "$d/epochs.json" ]; then echo "skip $ds $pr epochs"; continue; fi
    a=$($PY -c "import json;print(json.load(open('$d/grid.json'))['pair'][0])")
    b=$($PY -c "import json;print(json.load(open('$d/grid.json'))['pair'][1])")
    echo "######## $ds $pr epochs $(date '+%d %H:%M')"
    $PY -u -W ignore 90_p7_inner.py $ds $a $b prep > "$L/${ds}_${pr}_eprep.log" 2>&1 || { echo "FAILED $ds $pr prep"; exit 1; }
    $PY -u -W ignore 90_p7_inner.py $ds $a $b epochs > "$L/${ds}_${pr}_epochs.log" 2>&1 || { echo "FAILED $ds $pr epochs"; exit 1; }
    rm -f "$d"/X_fit_packed.npy "$d"/X_smote_packed.npy "$d"/C_cap.npy "$d"/y_fit.npy "$d"/y_smote.npy \
          "$d"/X_pu_*.npy "$d"/C_pu_*.npy "$d"/C_val.npy "$d"/X_val.npy "$d"/X_fit_F.npy "$d"/X_smote_F.npy
  done
  echo "######## $ds select final $(date '+%d %H:%M')"
  $PY -W ignore 91_p7_select.py $ds final > "$L/${ds}_select_final.log" 2>&1 || { echo "FAILED $ds select final"; exit 1; }
  echo "######## $ds outer $(date '+%d %H:%M')"
  $PY -u -W ignore 92_p7_outer.py $ds > "$L/${ds}_outer.log" 2>&1 || { echo "FAILED $ds outer"; exit 1; }
done
touch "$A/rest_finished_$1"
echo "######## $1 rest finished $(date '+%d %H:%M')"
[ -f "$A/rest_finished_cic" ] && [ -f "$A/rest_finished_unsw" ] && echo "######## all done $(date '+%d %H:%M')"
