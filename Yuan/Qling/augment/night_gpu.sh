#!/bin/bash
# Overnight GPU queue (2026-11-27), one job at a time so that the beam search (10 s of wall time per request) has the GPU alone:
# after the E1 chain, the level references and the beam search of the second test batch: the FR3 references (128 candidates,
# beam search), then the beam search of the level references once more (augment/e2.py, beam_again).
cd "$(dirname "$0")/.."; LOG=augment/runs/night_gpu.log
say() { echo "== $* $(date '+%H:%M:%S')" >> $LOG; }
while kill -0 $1 2>/dev/null; do sleep 30; done; say "level references finished"
until grep -q "refs done" augment/runs/e1b/ref.log 2>/dev/null; do sleep 30; done; say "second test batch references finished"
( cd fr3; export AUG_ROBOT=fr3 AUG_SET=rep; O=augment/runs/rep; mkdir -p $O
  taskset -c 10-15 python -m augment.e0 pool > $O/pool.log 2>&1; taskset -c 10-15 python -m augment.e0 trial > $O/trial.log 2>&1; taskset -c 10-15 python -m augment.e0 ref beam > $O/ref_beam.log 2>&1 )
say "fr3 references done"
taskset -c 10-15 /home/lqin/miniconda3/envs/one/bin/python -m augment.e2 beam C1,C2,C3,C4 > augment/runs/e2/beam_again.log 2>&1
say "level beam search again done"
