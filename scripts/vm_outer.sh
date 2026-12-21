#!/bin/bash
# GCP VM: UNSW-NB15 outer stage only (9 family processes), after final selection.
PY=/opt/anaconda3/bin/python3
S=$HOME/tm_scratch/repo_clone/scripts; L=$HOME/tm_scratch/logs/p7; ds=unsw
cd "$S" || exit 1
unset P7_SMOKE TM_LEGACY_DECISIONS R2_SMOKE
echo "######## $ds outer restart (9 processes) $(date '+%d %H:%M')"
pids=(); for u in Analysis Backdoor DoS Exploits Fuzzers Generic Reconnaissance Shellcode Worms; do
  DC_WORKERS=3 $PY -u -W ignore 92_p7_outer.py $ds $u > "$L/${ds}_outer_$u.log" 2>&1 & pids+=($!); sleep 60; done
f=0; for p in "${pids[@]}"; do wait $p || f=1; done
[ $f = 1 ] && { echo "FAILED outer"; exit 1; }
echo "######## unsw rest finished $(date '+%d %H:%M')"
