#!/bin/bash
# Boundary study, second chain (detached): seeds 1-2 of the probes after the hard-level baselines, then the early learning curves
# of the hard level and of the new interfaces.  Markers: compose/runs/queue_bd.log
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
bash compose/queue_bd.sh probe_s12 'STAGE e2e_hard done'
N=""
for S in 0 1 2; do for B in tr_hard_gen3 atacom_hard_gen3 e2e_hard_gen3_tol20 e2e_hard_gen3_tol3 task_hard_gen3_tol20 rowobs_hard_gen3 e2ep_hard_gen3_tol20 \
                            task_std_gen3_tol20 rowobs_std_gen3 e2ep_std_gen3_tol20; do N="$N ${B}_s$S"; done; done
bash compose/bd_lc.sh $N > compose/runs/queue_bd_lc.log 2>&1
echo "STAGE lc done $(date '+%m-%d %H:%M')" >> compose/runs/queue_bd.log
