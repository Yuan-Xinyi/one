#!/bin/bash
# After the training queue of the transfer-order study has finished: evaluate, aggregate, probe the mechanism.
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python
until grep -q 'queue finished' compose/runs/queue_tr.log; do sleep 60; done
echo "STAGE eval start $(date '+%H:%M')"
for D in std hard; do bash compose/transfer_eval.sh $D; python3 compose/transfer_matrix.py $D > compose/runs/transfer/$D/matrix.txt 2>&1; echo "STAGE matrix $D done $(date '+%H:%M')"; done
for D in std hard; do for S in 0 1 2; do PYTHONPATH=. $PY -m compose.transfer_mech --diff $D --seed $S --families brush_line face_plane pen_line pen_plane 2>&1 | grep '^|' > compose/runs/transfer/$D/mech_s$S.txt; done; echo "STAGE mech $D done $(date '+%H:%M')"; done
echo "STAGE all done $(date '+%H:%M')"
