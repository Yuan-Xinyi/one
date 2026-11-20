#!/bin/bash
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
until grep -q 'queue finished' compose/runs/queue_e2e.log 2>/dev/null; do sleep 60; done
PAR=3 bash compose/run_queue.sh $(cat compose/configs/atacom_names.txt) > compose/runs/queue_atacom.log 2>&1
# evaluate the baselines on the same eight families and tasks as the transfer study
PY=/home/lqin/miniconda3/envs/one/bin/python; OUT=compose/runs/transfer/std; mkdir -p $OUT
F="pen_plane pen_sphere pen_cylinder pen_line pen_planes brush_plane face_plane brush_line"
for n in $(cat compose/configs/atacom_names.txt) $(ls compose/configs | grep '^e2e_std' | sed 's/.yaml//'); do
  [ -f compose/runs/$n/agent_final.pt ] && [ ! -f $OUT/$n.npz ] && PYTHONPATH=. $PY -m compose.eval --ckpt compose/runs/$n/agent_final.pt --config compose/configs/$n.yaml --families $F --save $OUT/$n.npz 2>&1 | grep 'MEAN\|Error' | sed "s/^/$n /"
done
python3 compose/transfer_matrix.py std > compose/runs/transfer/std/matrix_all.txt 2>&1
echo "STAGE baselines done $(date '+%H:%M')"
