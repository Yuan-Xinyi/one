#!/bin/bash
# Formal run of the two CP-Gen-style versions on the first test batch (settings: reports/augment_e6_cpgen_settings_1127_zh.md).
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1          # without this every worker starts 31 BLAS threads and the eight workers starve each other (first launch, stopped after 1 h 45 min without a result)
for v in kp mod; do
  AUG_SET=e1 taskset -c 0-15 python3 -m augment.cpgen_kp run $v 8 > augment/runs/e1/cpgen_$v.log 2>&1
  echo "STAGE $v done $(date +%H:%M:%S)" >> augment/runs/e1/cpgen_chain.log
done
echo "CHAIN done" >> augment/runs/e1/cpgen_chain.log
