#!/bin/bash
# Overnight block G (2026-11-27): the equal-time runs of E3 (settings, section 4.3), which failed in block B through an error in the
# script (a comment had cut off the end of a line; fixed).  Four processes on the performance cores 0, 4, 6, 8, so that the
# single-thread runs of the other blocks keep CPU 2.
cd "$(dirname "$0")/.."; LOG=augment/runs/night_g.log; P4="taskset -c 0,4,6,8"; O=augment/runs/e3
say() { echo "== $* $(date '+%H:%M:%S')" >> $LOG; }
until grep -q "fr3 sequential" augment/runs/night_c.log 2>/dev/null; do sleep 5; done
mv $O/timed.log $O/timed_failed.log
for SD in 0 1 2; do
  for PIPE in try v3k1 v3k8; do say "timed 60 $PIPE seed $SD"; $P4 python -m augment.e3 timed $PIPE 4 60 $SD >> $O/timed.log 2>&1; done
done
for PIPE in try v3k1; do say "timed 600 $PIPE"; $P4 python -m augment.e3 timed $PIPE 4 600 0 >> $O/timed.log 2>&1; done
say "block G done"
