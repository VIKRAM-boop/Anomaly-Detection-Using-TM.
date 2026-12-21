#!/bin/bash
# When CICIDS2017 is finished, stop the sequential UNSW runner at the next pair boundary and start the parallel one.
LOG=$HOME/tm_scratch/logs/p7_rest_master.log
until grep -aq "cic rest finished" $LOG; do grep -aq FAILED $LOG && exit 1; sleep 30; done
n=$(grep -ac "unsw .* epochs" $LOG)
until [ $(grep -ac "unsw .* epochs\|unsw select final" $LOG) -gt $n ]; do sleep 2; done
grep -aq "unsw select final" $LOG && exit 0          # sequential runner already finished the epochs; let it continue
pkill -f "p7_rest_ds.sh unsw"; sleep 1; pkill -f "90_p7_inner.py unsw"; sleep 2
echo "######## unsw switched to parallel runner $(date '+%d %H:%M')" >> $LOG
nohup caffeinate -i bash $HOME/tm_scratch/p7_unsw_par.sh >> $LOG 2>&1 &
