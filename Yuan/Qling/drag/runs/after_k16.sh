#!/bin/bash
# after the dense-candidate retraining ends: mass-axis sweep of its final policy (critic/random), oracle at 8 and 10 kg
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python
while kill -0 288754 2>/dev/null; do sleep 60; done
echo "k16 trainer gone $(date)"
CK=drag/runs/task1_flip_mass_k16/agent_final.pt
[ -f $CK ] || CK=drag/runs/task1_flip_mass_k16/agent.pt
$PY -m drag.robust_sweep --ckpt $CK --config drag/config_task1_flip_k16nom.yaml --n 1024 --tag mass_k16 \
    --sweep mass:2.5,4,6,7,8,9,10,12 --out drag/runs/sweeps/mass_k16.csv > drag/runs/sweeps/mass_k16.log 2>&1
$PY -m drag.robust_sweep --ckpt $CK --config drag/config_task1_flip_k16nom.yaml --n 512 --tag mass_k16 --oracle \
    --sweep mass:8,10 --out drag/runs/sweeps/mass_k16_oracle.csv > drag/runs/sweeps/mass_k16_oracle.log 2>&1
echo "k16 sweeps done $(date)"
