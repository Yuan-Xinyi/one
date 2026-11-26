#!/bin/bash
# Overnight block C (2026-11-27): the replication on the FR3 (settings: reports/augment_overnight_settings_1127_zh.md, section 7).
#   bash augment/night_c.sh run     after block B: build time of the tables with 4 processes, sequential trying and the third version on the 1800 requests (CPU 2)
#   bash augment/night_c.sh ref     after the level references have left the GPU: reference implementation with 128 candidates, beam search
cd "$(dirname "$0")/../fr3"; export AUG_ROBOT=fr3 AUG_SET=rep; O=augment/runs/rep; mkdir -p $O; LOG=../augment/runs/night_c.log
say() { echo "== $* $(date '+%H:%M:%S')" >> $LOG; }
if [ "$1" = run ]; then
  until grep -q "block B done" ../augment/runs/night_b.log 2>/dev/null; do sleep 20; done
  say "fr3 build"; for R in 0 1 2; do taskset -c 0,2,4,6 python -m augment.e3 build 4 $R >> $O/build.log 2>&1; done
  say "fr3 sequential"; taskset -c 2 python -m augment.fast_e0 50 > $O/fast_e0_50.log 2>&1; cp $O/fast_cap50.npz $O/fast_cap50_pinned.npz; cp $O/fast_cap50.json $O/fast_cap50_pinned.json
  say "fr3 third version"; AUG_TABLE=radial taskset -c 2 python -m augment.plane_e0 0.01 q4 sheets point > $O/table_v3.log 2>&1
  say "block C run done"
else
  while kill -0 $2 2>/dev/null; do sleep 30; done
  say "fr3 ref pool"; taskset -c 10-15 python -m augment.e0 pool > $O/pool.log 2>&1
  say "fr3 ref trial"; taskset -c 10-15 python -m augment.e0 trial > $O/trial.log 2>&1
  say "fr3 ref beam"; taskset -c 10-15 python -m augment.e0 ref beam > $O/ref_beam.log 2>&1
  say "block C ref done"
fi
