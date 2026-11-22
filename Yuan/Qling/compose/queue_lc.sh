#!/bin/bash
# Early learning curves of the generalist under the four action interfaces: same configs as the main runs,
# evaluation after every update (131072 steps), each run stopped after $TLIM seconds. Outputs in compose/runs/lc_<name>.
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python
PAR=${PAR:-4}; TLIM=${TLIM:-540}
for S in 0 1 2; do for N in tr_std_gen3 e2e_std_gen3_tol20 e2e_std_gen3_tol3 atacom_std_gen3; do
  NAME=${N}_s$S
  while [ $(jobs -rp | wc -l) -ge $PAR ]; do sleep 10; done
  echo "start $NAME $(date '+%H:%M:%S')"
  ( PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True timeout $TLIM $PY -u -m drag.train_drag --config compose/configs/$NAME.yaml --out compose/runs/lc_$NAME --eval-every 131072 > compose/runs/lc_$NAME.log 2>&1; echo "stopped $NAME $(date '+%H:%M:%S')" ) &
  sleep 5
done; done
wait
echo "queue finished $(date)"
