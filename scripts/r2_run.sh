#!/bin/bash
# TM implementation audit, revision 2: every diagnostic pair, every stage.
# Run from anywhere; logs in ~/tm_scratch/logs/r2/. Stops a pair at its first failed stage.
PY=${PY:-python}
S=$(cd "$(dirname "$0")" && pwd)
L=$HOME/tm_scratch/logs/r2
A=$HOME/tm_scratch/audit/r2
mkdir -p "$L"
cd "$S" || exit 1
unset R2_SMOKE TM_LEGACY_DECISIONS
run_pair() {
  ds=$1; a=$2; b=$3
  tag=$(echo "${ds}_${a}__${b}" | tr 'A-Z' 'a-z')
  d=$A/$ds/$(echo "${a}__${b}" | tr 'A-Z' 'a-z')
  for st in prep grid epochs hp final; do
    if [ "$st" != prep ] && [ -f "$d/$st.json" ]; then echo "skip $tag $st"; continue; fi
    if [ "$st" = prep ] && [ -f "$d/meta.json" ] && [ -f "$d/X_fit_packed.npy" ]; then echo "skip $tag prep"; continue; fi
    if [ "$st" = prep ] && [ -f "$d/final.json" ]; then echo "skip $tag prep (done)"; continue; fi
    echo "######## $tag $st $(date '+%d %H:%M')"
    $PY -u -W ignore 82_r2_diagnostics.py $ds $a $b $st > "$L/${tag}_$st.log" 2>&1 || { echo "FAILED $tag $st"; return 1; }
  done
  # large, regenerable arrays (prep rebuilds them exactly); index files and results are kept
  rm -f "$d"/X_fit_packed.npy "$d"/X_smote_packed.npy "$d"/C_cap.npy "$d"/y_fit.npy "$d"/y_smote.npy \
        "$d"/X_pu_*.npy "$d"/C_pu_*.npy "$d"/C_val.npy "$d"/X_val.npy
  echo "######## $tag done $(date '+%d %H:%M')"
}
run_pair cic DDoS PortScan
run_pair cic BruteForce DDoS
run_pair cic DoS PortScan
run_pair unsw DoS Fuzzers
run_pair unsw Analysis DoS
run_pair unsw Backdoor Exploits
run_pair unsw Reconnaissance Shellcode
echo "######## all done $(date '+%d %H:%M')"
