#!/bin/bash
# Formal run of the two MimicGen-style replay versions on the three test batches (settings: reports/augment_mimic_settings_1128_zh.md).
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in e1 e1b e1c; do for v in osc min; do
  AUG_SET=$s taskset -c 0-7 /home/lqin/miniconda3/envs/one/bin/python -m augment.mimic_replay run $v 8 > augment/runs/$s/mimic_$v.log 2>&1
  echo "STAGE $s $v done $(date +%H:%M:%S)" >> augment/runs/e1/mimic_chain.log
done; done
echo "CHAIN done" >> augment/runs/e1/mimic_chain.log
