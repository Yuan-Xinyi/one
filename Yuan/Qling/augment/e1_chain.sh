#!/bin/bash
# E1, first round: the E0 stages on the test request sets (main grid, then the rotation subset):  bash augment/e1_chain.sh
cd "$(dirname "$0")/.."
export PYTHONPATH=. LD_LIBRARY_PATH=/home/lqin/miniconda3/envs/one/lib OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/lqin/miniconda3/envs/one/bin/python
run() { echo "== $AUG_SET $* $(date '+%H:%M:%S')"; $PY -m "$@" > $L/$(echo "$*" | tr ' .' '__').log 2>&1 || echo "FAILED: $AUG_SET $*"; }
for S in e1 e1rot; do
  export AUG_SET=$S; L=augment/runs/$S; mkdir -p $L
  run augment.e0 pool; run augment.e0 trial; run augment.e0 sel
  run augment.e0 ref iklink &
  run augment.e0 ref beam; run augment.e0 ref opt; wait
  run augment.e0 ext; run augment.e0 warm; run augment.e0 recheck; run augment.e0 diag; run augment.e0_critic
  if [ $S = e1 ]; then AUG_SENS=norule,nolayer run augment.e0 sens; fi
  run augment.fast_e0 50; run augment.fast_e0
done
echo "chain done $(date '+%H:%M:%S')"
