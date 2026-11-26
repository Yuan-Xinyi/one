#!/bin/bash
# Overnight block B (2026-11-27), after block A: the formal E2 (lean pipelines, one thread on CPU 2) and the formal E3 (one thread on
# CPU 2; four processes on CPUs 0,2,4,6).  Settings: reports/augment_overnight_settings_1127_zh.md, sections 4.2, 4.3 and 6.
cd "$(dirname "$0")/.."
LOG=augment/runs/night_b.log; P1="taskset -c 2"; P4="taskset -c 0,2,4,6"; O=augment/runs/e3; mkdir -p $O augment/runs/e2
say() { echo "== $* $(date '+%H:%M:%S')" >> $LOG; }
until grep -q "block A done" augment/runs/night_a.log; do sleep 20; done
say "e2 run"; $P1 python -m augment.e2 run C1,C2,C3,C4 > augment/runs/e2/run.log 2>&1
say "e3 dup, build"; $P1 python -m augment.e3 dup > $O/dup.log 2>&1
for R in 0 1 2; do $P4 python -m augment.e3 build 4 $R >> $O/build.log 2>&1; done
for R in 0 1 2 3 4; do
  for PIPE in try v3k1 v3k8; do
    say "queue $PIPE rep $R"; $P1 python -m augment.e3 queue $PIPE 1 $R >> $O/queue.log 2>&1; $P4 python -m augment.e3 queue $PIPE 4 $R >> $O/queue.log 2>&1
  done
done
say "queue v2k1"; $P1 python -m augment.e3 queue v2k1 1 0 >> $O/queue.log 2>&1
for SD in 0 1 2; do
  for PIPE in try v3k1 v3k8; do say "timed 60 $PIPE seed $SD"; $P4 python -m augment.e3 timed $PIPE 4 60 $SD >> $O/timed.log 2>&1; done
done
for PIPE in try v3k1; do say "timed 600 $PIPE"; $P4 python -m augment.e3 timed $PIPE 4 600 0 >> $O/timed.log 2>&1; done
for R in 0 1 2 3 4; do for PIPE in try v3k1; do $P1 python -m augment.e3 cold $PIPE >> $O/cold.log 2>&1; done; done
say "block B done"
