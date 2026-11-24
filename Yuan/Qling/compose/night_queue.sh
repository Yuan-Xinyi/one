#!/bin/bash
# Overnight campaign: train the configs named in the list files given as arguments (in that order), at most $PAR at a time,
# with compose/train.py.  Runs with "snap" in their name keep a copy of the policy at every evaluation.  Finished runs are
# skipped, so the script can be restarted.  Works from Yuan/Qling on either machine:
#   local  : PAR=3 bash compose/night_queue.sh compose/configs/night_luna_a.txt ...
#   A6000  : PY=~/miaa/envs/slf/bin/python QLING_IJRR_ROOT=~/xinyi/qling-compose/ijrr QLING_SLF_ROOT=~/xinyi/qling-compose/slf PAR=4 bash compose/night_queue.sh ...
cd "$(dirname "$0")/.."
PY=${PY:-/home/lqin/miniconda3/envs/one/bin/python}; PAR=${PAR:-3}
for LIST in "$@"; do
  for NAME in $(cat $LIST); do
    [ -f compose/runs/$NAME/agent_final.pt ] && continue
    while [ $(jobs -rp | wc -l) -ge $PAR ]; do sleep 20; done
    echo "start $NAME $(date '+%H:%M')"
    SNAP=""; case $NAME in *snap*) SNAP="--snapshots";; esac
    ( PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u -m compose.train --config compose/configs/$NAME.yaml --out compose/runs/$NAME $SNAP > compose/runs/$NAME.log 2>&1; echo "done $NAME $(date '+%H:%M')" ) &
    sleep 15
  done
  echo "list $LIST queued $(date '+%H:%M')"
done
wait
echo "queue finished $(date)"
