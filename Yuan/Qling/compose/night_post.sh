#!/bin/bash
# Overnight campaign, collection and evaluation: every 15 minutes fetch the finished runs of the A6000, evaluate whatever
# is new (robots, snapshots, raw-gradient ablation, temperature runs), until both queues are finished and evaluated.
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python; R=wrs@wrs-a6000; RD=xinyi/qling-compose/Yuan/Qling/compose/runs
F8="pen_plane pen_sphere pen_cylinder pen_line pen_planes brush_plane face_plane brush_line"
FH3=$($PY -c "import numpy as np; print(' '.join(k for k in np.load('compose/runs/h3/soft_s1.npz').files if '/' not in k))")
mkdir -p compose/runs/night/std compose/runs/night/hard compose/runs/h3_tau
ev() { PYTHONPATH=. $PY -m compose.eval "$@" 2>&1 | grep 'MEAN\|Error'; }
while true; do
  rsync -a --exclude='night_queue.log' --include='*/' --include='agent_final.pt' --include='snap_*.pt' --include='eval_log.csv' --include='*.log' --exclude='*' $R:$RD/ compose/runs/ 2>/dev/null
  rsync -a $R:$RD/night_queue.log compose/runs/night_queue_a6000.log 2>/dev/null
  for rob in cobotta luna; do for D in hard std; do PYTHONPATH=. $PY -u -m compose.robot_study $rob $D 2>&1 | grep -v Warning; done; done
  PYTHONPATH=. $PY -u -m compose.snap_eval 2>&1 | grep -v Warning
  for D in hard std; do for s in 0 1 2; do n=rawpg_${D}_gen3_s$s
    [ -f compose/runs/$n/agent_final.pt ] && [ ! -f compose/runs/night/$D/$n.npz ] && { echo $n; ev --ckpt compose/runs/$n/agent_final.pt --config compose/configs/$n.yaml --families $F8 --save compose/runs/night/$D/$n.npz; }
  done; done
  for t in 0.02 0.1 0.2; do n=tau_${t}_s1
    [ -f compose/runs/$n/agent_final.pt ] && [ ! -f compose/runs/h3_tau/$n.npz ] && { echo $n; ev --ckpt compose/runs/$n/agent_final.pt --config compose/configs/$n.yaml --families $FH3 --save compose/runs/h3_tau/$n.npz; }
  done
  echo "pass done $(date '+%H:%M')"
  if grep -q 'queue finished' compose/runs/night_queue.log 2>/dev/null && grep -q 'queue finished' compose/runs/night_queue_a6000.log 2>/dev/null; then
    [ "$LAST" = 1 ] && break; LAST=1; continue       # one more pass after both queues have finished
  fi
  sleep 900
done
echo "post finished $(date)"
