#!/bin/bash
# Evaluation of the development policies once more with the third start protocol (nearest training start); no retraining.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" AUG_E6_SPLIT=dev OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for src in "arc 0" "switchback 0"; do
  taskset -c 16-23 python3 -m augment.e6 eval $src 8 > "augment/runs/e6_dev/${src// /}_eval2.log" 2>&1
done
python3 -m augment.e6 table > augment/runs/e6_dev/table.log 2>&1
echo "EVAL2 done" >> augment/runs/e6_dev/chain.log
