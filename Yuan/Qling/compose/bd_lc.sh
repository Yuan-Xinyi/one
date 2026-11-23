#!/bin/bash
# Early learning curves (evaluation after every update, each run stopped after $TLIM seconds) for any list of configs,
# as compose/queue_lc.sh:  bash compose/bd_lc.sh name1 name2 ...   Outputs in compose/runs/lc_<name>.
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python
PAR=${PAR:-4}; TLIM=${TLIM:-540}
for NAME in "$@"; do
  [ -f compose/runs/lc_$NAME.log ] && continue
  while [ $(jobs -rp | wc -l) -ge $PAR ]; do sleep 10; done
  echo "start $NAME $(date '+%H:%M:%S')"
  ( PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True timeout $TLIM $PY -u -m drag.train_drag --config compose/configs/$NAME.yaml --out compose/runs/lc_$NAME --eval-every 131072 > compose/runs/lc_$NAME.log 2>&1; echo "stopped $NAME $(date '+%H:%M:%S')" ) &
  sleep 5
done
wait
echo "queue finished $(date)"
