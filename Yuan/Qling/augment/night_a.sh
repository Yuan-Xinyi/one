#!/bin/bash
# Overnight block A (2026-11-27): serial timing runs of the settings in reports/augment_overnight_settings_1127_zh.md, section 4.1 and 4.4.
# One thread on performance core CPU 2; builds and the 4-process runs on CPUs 0,2,4,6.     bash augment/night_a.sh
cd "$(dirname "$0")/.."
LOG=augment/runs/night_a.log; P1="taskset -c 2"; P4="taskset -c 0,2,4,6"
say() { echo "== $* $(date '+%H:%M:%S')" >> $LOG; }
for S in e1b e1; do
  say "$S sequential seed 0"; AUG_SET=$S $P1 python -m augment.fast_e0 50 > augment/runs/$S/fast_e0_50_pinned.log 2>&1
  cp augment/runs/$S/fast_cap50.npz augment/runs/$S/fast_cap50_pinned.npz; cp augment/runs/$S/fast_cap50.json augment/runs/$S/fast_cap50_pinned.json
  say "$S third version"; AUG_TABLE=radial AUG_SET=$S $P1 python -m augment.plane_e0 0.01 q4 sheets point > augment/runs/$S/table_v3.log 2>&1
done
say "e4 build"; AUG_SET=e1b $P4 python -m augment.e4 build > augment/runs/e1b/e4_build.log 2>&1
say "e4"; AUG_SET=e1b $P1 python -m augment.e4 > augment/runs/e1b/e4.log 2>&1
for SD in 1 2; do
  say "seed $SD tables"; AUG_SEED=$SD $P4 python -m augment.radial 15 marker > augment/runs/e1b/seed${SD}_build.log 2>&1; AUG_SEED=$SD $P4 python -m augment.sheets 15 marker - radial 4 >> augment/runs/e1b/seed${SD}_build.log 2>&1
  say "seed $SD third version"; AUG_SEED=$SD AUG_TABLE=radial AUG_SET=e1b $P1 python -m augment.plane_e0 0.01 q4 sheets point > augment/runs/e1b/table_v3_s$SD.log 2>&1
  say "seed $SD sequential"; AUG_SEED=$SD AUG_SET=e1b $P1 python -m augment.fast_e0 50 > augment/runs/e1b/fast_e0_50_s$SD.log 2>&1
done
for C in 5 30; do
  mkdir -p augment/runs/e1b$C
  say "cone $C sequential"; AUG_SET=e1b$C $P1 python -m augment.fast_e0 50 > augment/runs/e1b$C/fast_e0_50.log 2>&1
  say "cone $C third version"; AUG_TABLE=radial AUG_SET=e1b$C $P1 python -m augment.plane_e0 0.01 q4 sheets point > augment/runs/e1b$C/table_v3.log 2>&1
done
say "block A done"
