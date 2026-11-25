#!/bin/bash
# Plan v3, experiment 2 data: after the night run and the training paths are ready, candidates and base-rule rollouts.
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH=/home/lqin/miniconda3/envs/one/lib PYTHONPATH=. OMP_NUM_THREADS=2
PY=/home/lqin/miniconda3/envs/one/bin/python
until grep -q "night finished" compose/runs/v3/night.log && [ -f compose/runs/v3/jw_train/xarm7_tasks.npz ]; do sleep 60; done
echo "start $(date '+%H:%M')"
$PY -u -m compose.v3_exp2_data cands train 2>&1 | grep -v "Warning\|warn"
$PY -u -m compose.v3_exp2_data jobs train 2>&1 | grep -v "Warning\|warn"
NP=14 bash compose/v3_run.sh e2_val_c30 e2_val_c5 e2_train_c5 e2_train_c30
echo "data finished $(date)"
