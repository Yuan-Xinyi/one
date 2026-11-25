#!/bin/bash
# E0 for one robot and task set: features, then the simulated pairs with both executors, NP processes at a time.
#   NP=6 bash compose/e0_queue.sh <robot> <new|old> "<cones>"
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LD_LIBRARY_PATH=/home/lqin/miniconda3/envs/one/lib PYTHONPATH=. E0_CHUNK=${E0_CHUNK:-1500}
PY=/home/lqin/miniconda3/envs/one/bin/python; R=$1; W=$2; NP=${NP:-6}
for C in $3; do
  $PY -u -m compose.e0_start feat $R $W $C 2>&1 | grep -v "Warning\|warn" | tail -n 2
  for EX in margin ours; do
    for i in $(seq 0 $((NP - 1))); do $PY -u -m compose.e0_start roll $R $W $C $EX $i $NP > compose/runs/exp0/e0/roll_${R}_${W}_c${C}_${EX}_$i.log 2>&1 & done; wait
    echo "$R $W c$C $EX done $(date '+%H:%M')"
  done
done
