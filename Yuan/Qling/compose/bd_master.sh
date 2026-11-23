#!/bin/bash
# Boundary study: all stages in sequence (detached).  Markers: compose/runs/queue_bd.log
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
until grep -q 'queue finished' compose/runs/queue_bd0.log; do sleep 30; done
for G in "$@"; do bash compose/queue_bd.sh $G none; done
