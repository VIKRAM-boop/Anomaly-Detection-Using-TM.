#!/bin/bash
# Phase 7 inner grid, lock-aware: several instances can share the pair list.
# argv[1] = fwd | rev (order over the remaining UNSW-NB15 pairs). DC_WORKERS sets training workers.
PY=/opt/anaconda3/bin/python3
S=$HOME/tm_scratch/repo_clone/scripts
L=$HOME/tm_scratch/logs/p7
A=$HOME/tm_scratch/p7
cd "$S" || exit 1
unset P7_SMOKE TM_LEGACY_DECISIONS R2_SMOKE
ORDER=$1
run() {
  ds=$1; a=$2; b=$3; tag=$(echo "${ds}_${a}__${b}" | tr 'A-Z' 'a-z'); d=$A/$ds/$(echo "${a}__${b}" | tr 'A-Z' 'a-z')
  [ -f "$d/grid.json" ] && return 0
  mkdir -p "$A/locks"; mkdir "$A/locks/$tag" 2>/dev/null || return 0      # another instance has it
  echo "######## $tag prep $(date '+%d %H:%M') [$ORDER]"
  $PY -u -W ignore 90_p7_inner.py $ds $a $b prep > "$L/${tag}_prep.log" 2>&1 || { echo "FAILED $tag prep"; return 1; }
  echo "######## $tag grid $(date '+%d %H:%M') [$ORDER]"
  $PY -u -W ignore 90_p7_inner.py $ds $a $b grid > "$L/${tag}_grid.log" 2>&1 || { echo "FAILED $tag grid"; return 1; }
  rm -f "$d"/X_fit_packed.npy "$d"/X_smote_packed.npy "$d"/C_cap.npy "$d"/y_fit.npy "$d"/y_smote.npy \
        "$d"/X_pu_*.npy "$d"/C_pu_*.npy "$d"/C_val.npy "$d"/X_val.npy "$d"/X_fit_F.npy "$d"/X_smote_F.npy
  echo "######## $tag done $(date '+%d %H:%M') [$ORDER]"
}
F=(Analysis Backdoor DoS Exploits Fuzzers Generic Reconnaissance Shellcode Worms)
P=(); for ((i=0;i<${#F[@]};i++)); do for ((j=i+1;j<${#F[@]};j++)); do P+=("${F[$i]} ${F[$j]}"); done; done
if [ "$ORDER" = rev ]; then for ((k=${#P[@]}-1;k>=0;k--)); do run unsw ${P[$k]} || exit 1; done
else for ((k=0;k<${#P[@]};k++)); do run unsw ${P[$k]} || exit 1; done; fi
# the last instance to finish announces completion once every pair has its grid
n=0; for p in "${P[@]}"; do set -- $p; [ -f "$A/unsw/$(echo "${1}__${2}" | tr 'A-Z' 'a-z')/grid.json" ] && n=$((n+1)); done
[ $n -eq ${#P[@]} ] && [ ! -f "$A/locks/ALLDONE" ] && mkdir "$A/locks/ALLDONE" 2>/dev/null && echo "######## all done $(date '+%d %H:%M')"
exit 0
