#!/bin/bash
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
RUN=drag/runs/slab_60M
BEST=-1
while true; do
  sleep 45
  [ -f $RUN/eval_log.csv ] || continue
  s=$(tail -1 $RUN/eval_log.csv | awk -F, '{print $2}')
  case $s in ''|*[!0-9.]*) continue;; esac
  better=$(awk -v a="$s" -v b="$BEST" 'BEGIN{print (a>b)?1:0}')
  if [ "$better" = 1 ]; then BEST=$s; cp $RUN/agent.pt $RUN/agent_best.pt 2>/dev/null; echo "new best $s"; fi
  pgrep -f 'train_drag.*slab_60M' >/dev/null || break
done
