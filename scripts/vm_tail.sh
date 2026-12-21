#!/bin/bash
# GCP VM: finish UNSW-NB15 after vm_run.sh stopped on a missing epochs.json: remaining epoch pairs, final selection, outer (9 processes).
PY=/opt/anaconda3/bin/python3
S=$HOME/tm_scratch/repo_clone/scripts; L=$HOME/tm_scratch/logs/p7; A=$HOME/tm_scratch/p7; ds=unsw
cd "$S" || exit 1
unset P7_SMOKE TM_LEGACY_DECISIONS R2_SMOKE
for pr in $($PY -c "import json;print(' '.join(json.load(open('$A/$ds/epoch_requests.json'))))"); do
  d=$A/$ds/$pr; [ -f "$d/epochs.json" ] && continue
  a=$($PY -c "import json;print(json.load(open('$d/grid.json'))['pair'][0])")
  b=$($PY -c "import json;print(json.load(open('$d/grid.json'))['pair'][1])")
  echo "######## $ds $pr epochs $(date '+%d %H:%M') [tail]"
  DC_WORKERS=16 $PY -u -W ignore 90_p7_inner.py $ds $a $b prep > "$L/${ds}_${pr}_eprep.log" 2>&1 || { echo "FAILED $ds $pr prep"; exit 1; }
  DC_WORKERS=16 $PY -u -W ignore 90_p7_inner.py $ds $a $b epochs > "$L/${ds}_${pr}_epochs.log" 2>&1 || { echo "FAILED $ds $pr epochs"; exit 1; }
  echo "######## $ds $pr epochs done $(date '+%d %H:%M') [tail]"
done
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
