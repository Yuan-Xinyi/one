#!/bin/bash
# After the GPU queue of augment/night_gpu.sh: beam-search witnesses for the third test batch, alone on the GPU.
cd "$(dirname "$0")/.."
until grep -q "level beam search again done" augment/runs/night_gpu.log 2>/dev/null; do sleep 30; done
echo "== e1c beam $(date '+%H:%M:%S')" >> augment/runs/night_gpu.log
AUG_SET=e1c taskset -c 10-15 python -m augment.e0 ref beam > augment/runs/e1c/ref_beam.log 2>&1
echo "== e1c beam done $(date '+%H:%M:%S')" >> augment/runs/night_gpu.log
