#!/bin/bash
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
until grep -q 'queue finished' compose/runs/queue_tr.log; do sleep 60; done
PAR=3 bash compose/run_queue.sh e2e_std_gen3_tol3_s0 e2e_std_gen3_tol20_s0 e2e_std_gen3_tol3_s1 e2e_std_gen3_tol20_s1 e2e_std_gen3_tol3_s2 e2e_std_gen3_tol20_s2 > compose/runs/queue_e2e.log 2>&1
