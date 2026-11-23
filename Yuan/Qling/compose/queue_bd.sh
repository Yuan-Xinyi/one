#!/bin/bash
# Boundary study, stage by stage: bash compose/queue_bd.sh <group> <marker to wait for in compose/runs/queue_bd.log, or none>
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
G=$1; W=$2; LOG=compose/runs/queue_bd.log
[ "$W" != none ] && until grep -q "$W" $LOG 2>/dev/null; do sleep 60; done
NAMES=$(cat compose/configs/bd_$G.txt | while read n; do [ -f compose/runs/$n/agent_final.pt ] || echo $n; done)
PAR=${PAR:-3} bash compose/run_queue.sh $NAMES > compose/runs/queue_bd_$G.log 2>&1
for D in std hard; do bash compose/bd_eval.sh $D $(grep "_${D}_" compose/configs/bd_$G.txt) > compose/runs/bd_eval_${G}_$D.log 2>&1; done
echo "STAGE $G done $(date '+%m-%d %H:%M')" >> $LOG
