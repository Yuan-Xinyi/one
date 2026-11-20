#!/bin/bash
# Evaluate every policy of the transfer-order study and the analytic references on the eight equality families
# (2048 tasks per family, seed 4242), saving per-task success arrays to compose/runs/transfer/<diff>/<name>.npz.
#   bash compose/transfer_eval.sh std   |   bash compose/transfer_eval.sh hard
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python; D=$1; OUT=compose/runs/transfer/$D; mkdir -p $OUT
F="pen_plane pen_sphere pen_cylinder pen_line pen_planes brush_plane face_plane brush_line"
BASE=compose/configs/tr_${D}_pen_plane_s0.yaml; ORC=compose/configs/tr_${D}_oracle.yaml
ev() { PYTHONPATH=. $PY -m compose.eval "$@" --families $F 2>&1 | grep -v '^\s' | grep 'MEAN\|Error' ; }
for n in $(grep "tr_${D}_" compose/configs/tr_names.txt); do
  [ -f compose/runs/$n/agent_final.pt ] && [ ! -f $OUT/$n.npz ] && { echo "$n"; ev --ckpt compose/runs/$n/agent_final.pt --config compose/configs/$n.yaml --save $OUT/$n.npz; }
done
[ -f $OUT/ref_gpm.npz ] || { echo ref_gpm; ev --baseline progress --config $BASE --save $OUT/ref_gpm.npz; }
[ -f $OUT/ref_gpm_margin.npz ] || { echo ref_gpm_margin; ev --baseline margin --config $BASE --save $OUT/ref_gpm_margin.npz; }
# diagnostic oracle: analytic laws behind the correction layer (joint limits as channels), with direction noise for diversity
[ -f $OUT/orc_progress.npz ] || { echo orc_progress; ev --baseline progress --config $ORC --save $OUT/orc_progress.npz; }
[ -f $OUT/orc_margin.npz ] || { echo orc_margin; ev --baseline margin --config $ORC --save $OUT/orc_margin.npz; }
for k in 1 2 3 4 5 6; do
  [ -f $OUT/orc_noise$k.npz ] || { echo orc_noise$k; ev --baseline progress --config $ORC --noise 0.7 --noise_seed $k --save $OUT/orc_noise$k.npz; }
done
echo "transfer_eval $D done $(date '+%H:%M')"
