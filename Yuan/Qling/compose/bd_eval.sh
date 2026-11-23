#!/bin/bash
# Boundary study: evaluate trained runs on the eight equality families and face_line (2048 tasks per family, seed 4242),
# per-task arrays to compose/runs/bd/<diff>/<name>.npz.   bash compose/bd_eval.sh <std|hard> name1 name2 ...
# With the single argument <diff> : the references and the earlier transfer-study policies on face_line only (<name>__fl.npz).
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python; D=$1; shift; OUT=compose/runs/bd/$D; mkdir -p $OUT
F="pen_plane pen_sphere pen_cylinder pen_line pen_planes brush_plane face_plane brush_line face_line"
ev() { PYTHONPATH=. $PY -m compose.eval "$@" 2>&1 | grep 'MEAN\|Error'; }
if [ $# -eq 0 ]; then
  BASE=compose/configs/tr_${D}_pen_plane_s0.yaml; ORC=compose/configs/tr_${D}_oracle.yaml
  for n in $(grep "tr_${D}_" compose/configs/tr_names.txt) $(ls compose/configs | grep "^atacom_${D}_" | sed 's/.yaml//'); do
    [ -f compose/runs/$n/agent_final.pt ] && [ ! -f $OUT/${n}__fl.npz ] && echo "$n $(ev --ckpt compose/runs/$n/agent_final.pt --config compose/configs/$n.yaml --families face_line --save $OUT/${n}__fl.npz)"
  done
  [ -f $OUT/ref_gpm__fl.npz ] || echo "ref_gpm $(ev --baseline progress --config $BASE --families face_line --save $OUT/ref_gpm__fl.npz)"
  [ -f $OUT/ref_gpm_margin__fl.npz ] || echo "ref_gpm_margin $(ev --baseline margin --config $BASE --families face_line --save $OUT/ref_gpm_margin__fl.npz)"
  [ -f $OUT/orc_progress__fl.npz ] || echo "orc_progress $(ev --baseline progress --config $ORC --families face_line --save $OUT/orc_progress__fl.npz)"
  for k in 1 2 3 4 5 6; do [ -f $OUT/orc_noise${k}__fl.npz ] || echo "orc_noise$k $(ev --baseline progress --config $ORC --noise 0.7 --noise_seed $k --families face_line --save $OUT/orc_noise${k}__fl.npz)"; done
else
  for n in "$@"; do
    [ -f compose/runs/$n/agent_final.pt ] && [ ! -f $OUT/$n.npz ] && echo "$n $(ev --ckpt compose/runs/$n/agent_final.pt --config compose/configs/$n.yaml --families $F --save $OUT/$n.npz)"
  done
fi
echo "bd_eval $D done $(date '+%H:%M')"
