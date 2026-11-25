#!/bin/bash
# Plan v3, night of 11-26: experiment 1 (a, b) and the part of experiment 3 without the predictor, xArm7.
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH=/home/lqin/miniconda3/envs/one/lib PYTHONPATH=. OMP_NUM_THREADS=2
PY=/home/lqin/miniconda3/envs/one/bin/python; B() { $PY -m compose.v3_exp1 $1 2>&1 | grep -v "Warning\|warn"; }
B given; NP=${NP:-10} bash compose/v3_run.sh e1a_given_c30_margin_layer e1a_given_c5_margin_layer e1a_given_c30_ours e1a_given_c5_ours e1a_given_c30_ours_layer e1a_given_c5_ours_layer
B alt; bash compose/v3_run.sh e1a_alt_c30 e1a_alt_c5
B change
for K in X Y; do bash compose/v3_run.sh e1b_${K}_unaware_margin_layer e1b_${K}_unaware_ours e1b_${K}_unaware_ours_layer e1b_${K}_aware_t05 e1b_${K}_aware_t2 e1b_${K}_aware_start e1b_${K}_ref_t05 e1b_${K}_ref_t2 e1b_${K}_ref_start; done
B stack
for C in base X Y XY; do for M in margin_layer ours ours_layer wq_layer; do bash compose/v3_run.sh e3_w_${C}_$M; done; done
bash compose/v3_run.sh e3_c_X e3_c_Y e3_c_XY
echo "night finished $(date)"
