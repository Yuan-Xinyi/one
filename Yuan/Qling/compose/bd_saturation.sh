#!/bin/bash
# Boundary study: does the set of solvable tasks stop growing when more randomised controllers are added?
# Correction-layer progress rule with random null-space directions (two noise sizes, 16 seeds each) on the loosest and the tightest family.
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python
until grep -q 'bd_eval hard done' compose/runs/bd_eval_fl_hard.log 2>/dev/null; do sleep 30; done
for D in hard std; do
  OUT=compose/runs/bd/$D/sat; mkdir -p $OUT; ORC=compose/configs/tr_${D}_oracle.yaml
  for k in $(seq 7 22); do for nz in 0.7 1.5; do
    [ -f $OUT/n${nz}_$k.npz ] || PYTHONPATH=. $PY -m compose.eval --baseline progress --config $ORC --noise $nz --noise_seed $k --families pen_plane brush_line --save $OUT/n${nz}_$k.npz 2>&1 | grep 'MEAN\|Error' | sed "s/^/$D $nz $k /"
  done; done
done
echo "saturation done $(date '+%H:%M')"
