#!/bin/bash
# Overnight block E (2026-11-27): the rotation subset (576 requests) once the E1 chain has produced its reference results and the
# timing core is free: sequential trying, the third version and the second version of the table pipeline (CPU 2), then the tables
# of the first round for this subset.  Settings: reports/augment_overnight_settings_1127_zh.md, section 4.1.
cd "$(dirname "$0")/.."; LOG=augment/runs/night_e.log; P1="taskset -c 2"; O=augment/runs/e1rot
say() { echo "== $* $(date '+%H:%M:%S')" >> $LOG; }
until grep -q "chain done" augment/runs/e1/chain.log && grep -q "block C run done" augment/runs/night_c.log 2>/dev/null; do sleep 20; done
say "e1rot sequential"; AUG_SET=e1rot $P1 python -m augment.fast_e0 50 > $O/fast_e0_50_pinned.log 2>&1; cp $O/fast_cap50.npz $O/fast_cap50_pinned.npz; cp $O/fast_cap50.json $O/fast_cap50_pinned.json
say "e1rot third version"; AUG_TABLE=radial AUG_SET=e1rot $P1 python -m augment.plane_e0 0.01 q4 sheets point > $O/table_v3.log 2>&1
say "e1rot second version"; AUG_TABLE=plane AUG_SET=e1rot $P1 python -m augment.plane_e0 0.01 q4 sheets point > $O/table_v2.log 2>&1
say "e1rot report"; AUG_SET=e1rot taskset -c 8,9 /home/lqin/miniconda3/envs/one/bin/python -m augment.e1_report > $O/report.log 2>&1
say "block E done"
