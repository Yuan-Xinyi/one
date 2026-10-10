#!/bin/bash
# run the compose training configs given as arguments, at most $PAR concurrently
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python
PAR=${PAR:-3}
for NAME in "$@"; do
  while [ $(jobs -rp | wc -l) -ge $PAR ]; do sleep 30; done
  echo "start $NAME $(date '+%H:%M')"
  ( PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u -m drag.train_drag --config compose/configs/$NAME.yaml --out compose/runs/$NAME > compose/runs/$NAME.log 2>&1; cp compose/runs/$NAME/agent.pt compose/runs/$NAME/agent_final.pt; echo "done $NAME $(date '+%H:%M')" ) &
  sleep 20
done
wait
echo "queue finished $(date)"
