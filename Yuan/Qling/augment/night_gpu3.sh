#!/bin/bash
# After the beam search of the third test batch: the beam search of the rotation subset once more, alone on the GPU (its first run
# shared the GPU with the level references).  The first result is kept as ref_beam_first.pkl.
cd "$(dirname "$0")/.."
until grep -q "e1c beam done" augment/runs/night_gpu.log 2>/dev/null; do sleep 30; done
cp augment/runs/e1rot/ref_beam.pkl augment/runs/e1rot/ref_beam_first.pkl
echo "== e1rot beam again $(date '+%H:%M:%S')" >> augment/runs/night_gpu.log
AUG_SET=e1rot taskset -c 10-15 python -m augment.e0 ref beam > augment/runs/e1rot/ref_beam_again.log 2>&1
echo "== e1rot beam again done $(date '+%H:%M:%S')" >> augment/runs/night_gpu.log
