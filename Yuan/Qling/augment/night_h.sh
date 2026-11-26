#!/bin/bash
# Overnight block H (2026-11-27): the fourth version of the stepper on the third test batch and on the level requests
# (settings: reports/augment_overnight_settings_1127_zh.md, section 10).  One thread on CPU 2; then IKLink witnesses for the batch.
cd "$(dirname "$0")/.."; LOG=augment/runs/night_h.log; P1="taskset -c 2"; O=augment/runs/e1c; mkdir -p $O
say() { echo "== $* $(date '+%H:%M:%S')" >> $LOG; }
say "e1c sequential v3"; AUG_SET=e1c $P1 python -m augment.fast_e0 50 > $O/fast_e0_50.log 2>&1
say "e1c table v3"; AUG_TABLE=radial AUG_SET=e1c $P1 python -m augment.plane_e0 0.01 q4 sheets point > $O/table_v3.log 2>&1
say "e1c sequential v4"; AUG_STEP=4 AUG_SET=e1c $P1 python -m augment.fast_e0 50 > $O/fast_e0_50_v4.log 2>&1
say "e1c table v4"; AUG_STEP=4 AUG_TABLE=radial AUG_SET=e1c $P1 python -m augment.plane_e0 0.01 q4 sheets point > $O/table_v4.log 2>&1
say "e2 v4"; AUG_STEP=4 $P1 python -m augment.e2 run C1,C2,C3,C4 > augment/runs/e2/run_v4.log 2>&1
say "timing runs done"
AUG_SET=e1c taskset -c 0-9,16-23 python -m augment.e0 ref iklink > $O/ref_iklink.log 2>&1
say "block H done"
