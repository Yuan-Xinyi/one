#!/bin/bash
# Development stage of E6 on two development sources, CPU only (efficiency cores 16-23), 20000 updates per step network.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" AUG_E6_SPLIT=dev AUG_E6_UPD=20000
mkdir -p augment/runs/e6_dev; LOG=augment/runs/e6_dev/chain.log; : > $LOG
for src in "arc 0" "switchback 0"; do
  for stage in data train eval; do
    taskset -c 16-23 python3 -m augment.e6 $stage $src 8 > "augment/runs/e6_dev/${src// /}_$stage.log" 2>&1
    echo "STAGE $src $stage done $(date +%H:%M:%S)" >> $LOG
  done
done
python3 -m augment.e6 table > augment/runs/e6_dev/table.log 2>&1
echo "CHAIN done" >> $LOG
