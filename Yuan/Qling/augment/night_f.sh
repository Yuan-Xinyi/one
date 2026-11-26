#!/bin/bash
# Overnight block F (2026-11-27), after block E: the formal E2 once more with the stepper's margin rule switched off in every
# pipeline (settings: reports/augment_overnight_settings_1127_zh.md, section 9).  One thread on CPU 2.
cd "$(dirname "$0")/.."
until grep -q "block E done" augment/runs/night_e.log 2>/dev/null; do sleep 20; done
echo "== e2 without the margin rule $(date '+%H:%M:%S')" >> augment/runs/night_f.log
AUG_E2_ASCENT=0 taskset -c 2 python -m augment.e2 run C1,C2,C3,C4 > augment/runs/e2/run_noascent.log 2>&1
echo "== block F done $(date '+%H:%M:%S')" >> augment/runs/night_f.log
