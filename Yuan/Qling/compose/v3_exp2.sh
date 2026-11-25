#!/bin/bash
# Plan v3, experiment 2 after the data: samples, three predictors, beta on the validation paths, test runs.
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH=/home/lqin/miniconda3/envs/one/lib PYTHONPATH=. OMP_NUM_THREADS=4
PY=/home/lqin/miniconda3/envs/one/bin/python; F() { grep -v "Warning\|warn\|Consider using\|opt.zero_grad"; }
until grep -q "data finished" compose/runs/v3/data.log; do sleep 60; done
echo "samples $(date '+%H:%M')"; $PY -u -m compose.v3_pred data train 2>&1 | F
for S in 0 1 2; do $PY -u -m compose.v3_pred train $S 2>&1 | F; done
echo "tune $(date '+%H:%M')"; $PY -m compose.v3_exp2 tune 2>&1 | F
NP=12 bash compose/v3_run.sh e2_tune_c30_base e2_tune_c5_base e2_tune_c30_b0.5 e2_tune_c5_b0.5 e2_tune_c30_b1 e2_tune_c5_b1 e2_tune_c30_b2 e2_tune_c5_b2 e2_tune_c30_b4 e2_tune_c5_b4
$PY -m compose.v3_exp2 pick 2>&1 | F; $PY -m compose.v3_exp2 test 2>&1 | F
for S in 0 1 2; do NP=12 bash compose/v3_run.sh e2_test_given_c30_s$S e2_test_given_c5_s$S e2_test_X_t05_s$S e2_test_X_t2_s$S e2_test_Y_t05_s$S e2_test_Y_t2_s$S; done
echo "experiment 2 finished $(date)"
