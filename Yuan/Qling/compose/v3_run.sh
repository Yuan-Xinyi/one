#!/bin/bash
# Run jobs one after another, NP workers each:  NP=10 bash compose/v3_run.sh <job name> [<job name> ...]
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LD_LIBRARY_PATH=/home/lqin/miniconda3/envs/one/lib PYTHONPATH=.
PY=/home/lqin/miniconda3/envs/one/bin/python; NP=${NP:-10}
for J in "$@"; do
  F=compose/runs/v3/jobs/$J.npz; [ -f $F ] || { echo "missing $J"; continue; }
  N=$($PY -c "import numpy as np; print(len(np.load('$F')['task']))"); P=$NP; [ $N -lt 3000 ] && P=4
  for i in $(seq 0 $((P - 1))); do $PY -u -m compose.v3_jobs $F $i $P > compose/runs/v3/jobs/$J.$i.log 2>&1 & done; wait
  echo "$J ($N rows) done $(date '+%H:%M')"
done
