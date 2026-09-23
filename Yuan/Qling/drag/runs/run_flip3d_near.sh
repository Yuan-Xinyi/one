#!/bin/bash
# base closer to the table: two shifts in sequence (60M each), keeper per run
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python
for TAG in near25 near15; do
  OUT=drag/runs/task1_flip3d_$TAG
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup $PY -m drag.train_drag --config drag/config_task1_flip3d_$TAG.yaml --out $OUT > $OUT.log 2>&1 &
  PID=$!; echo "$TAG trainer pid $PID $(date)"
  MB=-1; sleep 300
  while kill -0 $PID 2>/dev/null; do
    sleep 60; s=$(tail -1 $OUT/eval_log.csv 2>/dev/null | awk -F, '{print $2}')
    case $s in ''|*[!0-9.]*) continue;; esac
    if awk -v a="$s" -v b="$MB" 'BEGIN{exit !(a>b)}'; then MB=$s; cp $OUT/agent.pt $OUT/agent_best.pt; echo "$TAG new best $s $(date '+%H:%M')"; fi
  done
  cp $OUT/agent.pt $OUT/agent_final.pt; echo "$TAG exited best=$MB $(date)"
done
