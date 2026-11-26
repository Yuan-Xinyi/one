#!/bin/bash
# Full E0 chain (about two hours on one RTX 4090 and 16 CPU processes):  bash augment/e0_chain.sh
cd "$(dirname "$0")/.."
export PYTHONPATH=. LD_LIBRARY_PATH=/home/lqin/miniconda3/envs/one/lib OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/lqin/miniconda3/envs/one/bin/python; L=augment/runs/e0; mkdir -p $L
run() { echo "== $* $(date '+%H:%M:%S')"; $PY -m "$@" > $L/$(echo "$*" | tr ' .' '__').log 2>&1 || echo "FAILED: $*"; }
run augment.e0 pool; run augment.e0 trial; run augment.e0 sel
run augment.e0 ref iklink &
run augment.e0 ref beam; run augment.e0 ref opt; wait
run augment.e0 ext; run augment.e0 diag; run augment.e0_critic; run augment.e0 sens; run augment.e0_report
echo "chain done $(date '+%H:%M:%S')"
