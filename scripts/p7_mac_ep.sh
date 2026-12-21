#!/bin/bash
# Mac helper: UNSW epochs for pairs claimed on the VM (lock dirs created there), then upload epochs.json.
PY=/opt/anaconda3/bin/python3; ds=unsw; A=$HOME/tm_scratch/p7; L=$HOME/tm_scratch/logs/p7
cd $HOME/tm_scratch/repo_clone/scripts || exit 1
unset P7_SMOKE TM_LEGACY_DECISIONS R2_SMOKE
pr=$1; d=$A/$ds/$pr
a=$($PY -c "import json;print(json.load(open('$d/grid.json'))['pair'][0])")
b=$($PY -c "import json;print(json.load(open('$d/grid.json'))['pair'][1])")
echo "######## $ds $pr epochs (mac) $(date '+%d %H:%M')"
DC_WORKERS=4 $PY -u -W ignore 90_p7_inner.py $ds $a $b prep > "$L/${ds}_${pr}_eprep.log" 2>&1 || { echo "FAILED $pr prep"; exit 1; }
DC_WORKERS=4 $PY -u -W ignore 90_p7_inner.py $ds $a $b epochs > "$L/${ds}_${pr}_epochs.log" 2>&1 || { echo "FAILED $pr epochs"; exit 1; }
rm -f "$d"/X_fit_packed.npy "$d"/X_smote_packed.npy "$d"/C_cap.npy "$d"/y_fit.npy "$d"/y_smote.npy \
      "$d"/X_pu_*.npy "$d"/C_pu_*.npy "$d"/C_val.npy "$d"/X_val.npy "$d"/X_fit_F.npy "$d"/X_smote_F.npy
gcloud compute scp "$d/epochs.json" tm-unsw:~/tm_scratch/p7/$ds/$pr/epochs.json --zone=asia-south1-a --quiet || { echo "FAILED $pr upload"; exit 1; }
echo "######## $ds $pr epochs done+uploaded (mac) $(date '+%d %H:%M')"
