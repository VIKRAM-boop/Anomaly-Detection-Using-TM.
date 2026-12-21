#!/bin/bash
# UNSW-NB15 rest of Phase 7, two-way parallel: lock-aware epoch runners (fwd + rev), final selection, outer split in two.
PY=/opt/anaconda3/bin/python3
S=$HOME/tm_scratch/repo_clone/scripts; L=$HOME/tm_scratch/logs/p7; A=$HOME/tm_scratch/p7; ds=unsw
cd "$S" || exit 1
unset P7_SMOKE TM_LEGACY_DECISIONS R2_SMOKE
export DC_WORKERS=4
ep() {   # $1 = fwd | rev
  P=($($PY -c "import json;print(' '.join(json.load(open('$A/$ds/epoch_requests.json'))))"))
  [ "$1" = rev ] && P=($(printf '%s\n' "${P[@]}" | tail -r))
  for pr in "${P[@]}"; do
    d=$A/$ds/$pr
    [ -f "$d/epochs.json" ] && continue
    mkdir -p $A/locks; mkdir "$A/locks/ep_$pr" 2>/dev/null || continue
    a=$($PY -c "import json;print(json.load(open('$d/grid.json'))['pair'][0])")
    b=$($PY -c "import json;print(json.load(open('$d/grid.json'))['pair'][1])")
    echo "######## $ds $pr epochs $(date '+%d %H:%M') [$1]"
    $PY -u -W ignore 90_p7_inner.py $ds $a $b prep > "$L/${ds}_${pr}_eprep.log" 2>&1 || { echo "FAILED $ds $pr prep"; return 1; }
    $PY -u -W ignore 90_p7_inner.py $ds $a $b epochs > "$L/${ds}_${pr}_epochs.log" 2>&1 || { echo "FAILED $ds $pr epochs"; return 1; }
    rm -f "$d"/X_fit_packed.npy "$d"/X_smote_packed.npy "$d"/C_cap.npy "$d"/y_fit.npy "$d"/y_smote.npy \
          "$d"/X_pu_*.npy "$d"/C_pu_*.npy "$d"/C_val.npy "$d"/X_val.npy "$d"/X_fit_F.npy "$d"/X_smote_F.npy
  done
}
ep rev & R=$!
ep fwd || exit 1
wait $R || exit 1
for pr in $($PY -c "import json;print(' '.join(json.load(open('$A/$ds/epoch_requests.json'))))"); do
  [ -f "$A/$ds/$pr/epochs.json" ] || { echo "FAILED $ds $pr epochs missing"; exit 1; }; done
echo "######## $ds select final $(date '+%d %H:%M')"
$PY -W ignore 91_p7_select.py $ds final > "$L/${ds}_select_final.log" 2>&1 || { echo "FAILED $ds select final"; exit 1; }
echo "######## $ds outer (2 processes) $(date '+%d %H:%M')"
$PY -u -W ignore 92_p7_outer.py $ds Analysis DoS Fuzzers Reconnaissance Worms > "$L/${ds}_outer_a.log" 2>&1 & O=$!
$PY -u -W ignore 92_p7_outer.py $ds Backdoor Exploits Generic Shellcode > "$L/${ds}_outer_b.log" 2>&1 || { echo "FAILED $ds outer b"; exit 1; }
wait $O || { echo "FAILED $ds outer a"; exit 1; }
touch "$A/rest_finished_$ds"
echo "######## $ds rest finished $(date '+%d %H:%M')"
[ -f "$A/rest_finished_cic" ] && [ -f "$A/rest_finished_unsw" ] && echo "######## all done $(date '+%d %H:%M')"
exit 0
