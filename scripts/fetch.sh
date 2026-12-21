#!/bin/bash
# Pull UNSW-NB15 Phase 7 outputs (JSON + logs) from the VM into ~/tm_scratch/p7/unsw and logs, then finalize both datasets.
set -e
Z="--zone=asia-south1-a --quiet"
gcloud compute ssh tm-unsw $Z --command="cd ~/tm_scratch && tar czf - p7/unsw/outer/*.json p7/unsw/selection*.json p7/unsw/epoch_requests.json p7/unsw/*/epochs.json logs/vm_master.log logs/p7/unsw_*select*.log logs/p7/unsw_outer_*.log logs/p7/unsw_*_epochs.log" 2>/dev/null \
  | tar xzf - -C $HOME/tm_scratch
mkdir -p $HOME/tm_scratch/logs/p7
mv -f $HOME/tm_scratch/logs/vm_master.log $HOME/tm_scratch/logs/p7_unsw_vm_master.log
ls $HOME/tm_scratch/p7/unsw/outer/*.json | wc -l
touch $HOME/tm_scratch/p7/rest_finished_unsw
echo "######## unsw rest finished (GCP VM) $(date '+%d %H:%M')" >> $HOME/tm_scratch/logs/p7_rest_master.log
