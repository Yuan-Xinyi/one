#!/bin/bash
# Overnight block D (2026-11-27): GPU jobs one at a time after the chain, the reference witnesses of the second test batch and the FR3
# references have finished: the beam search of the level references once more, alone on the GPU (augment/e2.py, beam_again).
cd "$(dirname "$0")/.."
until grep -q "refs done" augment/runs/e1b/ref.log 2>/dev/null && grep -q "block C ref done" augment/runs/night_c.log 2>/dev/null; do sleep 30; done
echo "== e2 beam again $(date '+%H:%M:%S')" >> augment/runs/night_d.log
taskset -c 10-15 /home/lqin/miniconda3/envs/one/bin/python -m augment.e2 beam C1,C2,C3,C4 > augment/runs/e2/beam_again.log 2>&1
echo "== block D done $(date '+%H:%M:%S')" >> augment/runs/night_d.log
