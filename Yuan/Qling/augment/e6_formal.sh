#!/bin/bash
# Formal run of E6 on three test sources (settings: reports/augment_e6_cpgen_settings_1127_zh.md, section 5).  CPU only.
# Usage: bash augment/e6_formal.sh <cpu list> <source> [<source> ...]      e.g.  bash augment/e6_formal.sh 16-23 "s_curve 0" "round_rect 0"
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" AUG_E6_SPLIT=test AUG_E6_UPD=20000 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CPUS="$1"; shift; mkdir -p augment/runs/e6_test; LOG=augment/runs/e6_test/chain.log
for src in "$@"; do
  for stage in data train eval; do
    taskset -c $CPUS python3 -m augment.e6 $stage $src 8 > "augment/runs/e6_test/${src// /}_$stage.log" 2>&1
    echo "STAGE $src $stage done $(date +%H:%M:%S)" >> $LOG
  done
done
echo "CHAIN $CPUS done" >> $LOG
