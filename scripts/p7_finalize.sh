#!/bin/bash
# After the Phase 7 chain: copy outputs into the repo, build tables, figures, observation tests; commit (no push of data dirs).
set -e
PY=/opt/anaconda3/bin/python3
R=$HOME/tm_scratch/repo_clone; A=$HOME/tm_scratch/p7; O=$R/results/phase7
DSS="${@:-cic unsw}"
for ds in $DSS; do
  mkdir -p $O/$ds/outer $O/$ds/inner
  cp $A/$ds/outer/*.json $O/$ds/outer/
  cp $A/$ds/selection.json $A/$ds/selection_grid.json $A/$ds/epoch_requests.json $O/$ds/ 2>/dev/null || true
  for d in $A/$ds/*/; do n=$(basename $d); [ "$n" = outer ] && continue
    mkdir -p $O/$ds/inner/$n; for j in $d/*.json; do gzip -9c "$j" > $O/$ds/inner/$n/$(basename $j).gz; done; done
done
mkdir -p $O/logs; cp $HOME/tm_scratch/logs/p7_*master.log $O/logs/; cp $HOME/tm_scratch/logs/p7/*_outer*.log $HOME/tm_scratch/logs/p7/*select*.log $O/logs/ 2>/dev/null || true
cd $R/scripts
$PY -W ignore 93_p7_tables.py > $O/logs/93.log 2>&1
$PY -W ignore 96_p7_figures.py > $O/logs/96.log 2>&1
$PY -W ignore 97_p7_observations.py > $O/logs/97.log 2>&1
du -sh $O
echo "FINALIZED $(date '+%d %H:%M')"
