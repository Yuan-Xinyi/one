#!/bin/bash
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python
OUT=drag/runs/task1_flip_mass_k16
nohup $PY -m drag.train_drag --config drag/config_task1_flip_mass_k16.yaml --out $OUT --resume drag/runs/task1_flip_mass/agent_best.pt > $OUT.log 2>&1 &
PID=$!; echo "trainer pid $PID $(date)"
MB=-1; sleep 300
while kill -0 $PID 2>/dev/null; do
  sleep 60; s=$(tail -1 $OUT/eval_log.csv 2>/dev/null | awk -F, '{print $2}')
  case $s in ''|*[!0-9.]*) continue;; esac
  if awk -v a="$s" -v b="$MB" 'BEGIN{exit !(a>b)}'; then MB=$s; cp $OUT/agent.pt $OUT/agent_best.pt; echo "new best $s $(date '+%H:%M')"; fi
done
cp $OUT/agent.pt $OUT/agent_final.pt; echo "exited best=$MB $(date)"
