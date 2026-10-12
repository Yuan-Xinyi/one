#!/bin/bash
# wait for a previous queue log to finish, then run a queue
WAIT_LOG=$1; shift
until grep -q "queue finished" $WAIT_LOG 2>/dev/null; do sleep 60; done
exec /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling/compose/run_queue.sh "$@"
