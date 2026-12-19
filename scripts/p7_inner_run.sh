#!/bin/bash
# Phase 7 inner grid over every unordered family pair (CICIDS2017 first, then UNSW-NB15).
PY=/opt/anaconda3/bin/python3
S=$HOME/tm_scratch/repo_clone/scripts
L=$HOME/tm_scratch/logs/p7
A=$HOME/tm_scratch/p7
mkdir -p "$L"; cd "$S" || exit 1
unset P7_SMOKE TM_LEGACY_DECISIONS R2_SMOKE
run() {
  ds=$1; a=$2; b=$3; tag=$(echo "${ds}_${a}__${b}" | tr 'A-Z' 'a-z'); d=$A/$ds/$(echo "${a}__${b}" | tr 'A-Z' 'a-z')
  if [ -f "$d/grid.json" ]; then echo "skip $tag"; return 0; fi
  echo "######## $tag prep $(date '+%d %H:%M')"
  $PY -u -W ignore 90_p7_inner.py $ds $a $b prep > "$L/${tag}_prep.log" 2>&1 || { echo "FAILED $tag prep"; return 1; }
  echo "######## $tag grid $(date '+%d %H:%M')"
  $PY -u -W ignore 90_p7_inner.py $ds $a $b grid > "$L/${tag}_grid.log" 2>&1 || { echo "FAILED $tag grid"; return 1; }
  rm -f "$d"/X_fit_packed.npy "$d"/X_smote_packed.npy "$d"/C_cap.npy "$d"/y_fit.npy "$d"/y_smote.npy \
        "$d"/X_pu_*.npy "$d"/C_pu_*.npy "$d"/C_val.npy "$d"/X_val.npy "$d"/X_fit_F.npy "$d"/X_smote_F.npy
  echo "######## $tag done $(date '+%d %H:%M')"
}
pairs() { local ds=$1; shift; local f=("$@"); for ((i=0;i<${#f[@]};i++)); do for ((j=i+1;j<${#f[@]};j++)); do run $ds ${f[$i]} ${f[$j]}; done; done; }
pairs cic Bot BruteForce DDoS DoS PortScan WebAttack
pairs unsw Analysis Backdoor DoS Exploits Fuzzers Generic Reconnaissance Shellcode Worms
echo "######## all done $(date '+%d %H:%M')"
