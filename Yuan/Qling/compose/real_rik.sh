#!/bin/bash
# RelaxedIK / RangedIK on the rows of the four measurement runs (compose/real_rik.py); from Yuan/Qling
export LD_LIBRARY_PATH=/home/lqin/miniconda3/envs/one/lib OMP_NUM_THREADS=1
PY=/home/lqin/miniconda3/envs/one/bin/python; D=compose/runs/real/droid_part0.npz
$PY -u -m compose.real_rik $D --robot panda --models panda,either --conds rec,start --mconds rec,start,shifts --out panda --proc 20
$PY -u -m compose.real_rik $D --robot fr3 --models fr3 --conds rec,start --mconds rec,start,shifts --out fr3 --proc 20
$PY -u -m compose.real_rik $D --robot fr3 --models either --conds rec,start --mconds rec,start --out fr3_either --proc 20
$PY -u -m compose.real_rik $D --robot xarm7 --models panda,either --conds 0,x-10 --mconds shifts --out xarm7 --proc 20
