#!/bin/bash
# After task1_flip_v4 finishes: keep best, verdict (n=2048 x2), then
# launch the mass-extended family warm-started from the best.
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python
RUN=drag/runs/task1_flip_v4
BEST=$(awk -F, 'NR>1 && $2+0==$2 {if($2>m)m=$2} END{print m+0}' $RUN/eval_log.csv)
echo "start; best so far $BEST"
# phase A: best-keeper until the trainer exits
while pgrep -f 'train_drag.*task1_flip_v4' >/dev/null; do
  sleep 60
  s=$(tail -1 $RUN/eval_log.csv | awk -F, '{print $2}')
  case $s in ''|*[!0-9.]*) continue;; esac
  if awk -v a="$s" -v b="$BEST" 'BEGIN{exit !(a>b)}'; then
    BEST=$s; cp $RUN/agent.pt $RUN/agent_best.pt; echo "new best $s"
  fi
done
echo "trainer exited $(date)"
# phase B: held-out verdicts, same tasks twice (eval nondeterminism)
{
for ck in $RUN/agent_best.pt $RUN/agent.pt models/task1_flip_v4_6M.pt; do
  for rep in 1 2; do
    echo "== $ck  rep $rep"
    $PY -m drag.eval_manifold --config drag/config_task1_flip.yaml \
        --ckpt $ck --n 2048 --tasks-seed 4242
  done
done
} > drag/runs/task1_verdict.log 2>&1
echo "verdict done $(date)"
# phase C: mass-extended family, warm start
OUT=drag/runs/task1_flip_mass
nohup $PY -m drag.train_drag --config drag/config_task1_flip_mass.yaml \
    --out $OUT --resume $RUN/agent_best.pt > $OUT.log 2>&1 &
sleep 120
MB=-1
while pgrep -f 'train_drag.*task1_flip_mass' >/dev/null; do
  sleep 60
  s=$(tail -1 $OUT/eval_log.csv 2>/dev/null | awk -F, '{print $2}')
  case $s in ''|*[!0-9.]*) continue;; esac
  if awk -v a="$s" -v b="$MB" 'BEGIN{exit !(a>b)}'; then
    MB=$s; cp $OUT/agent.pt $OUT/agent_best.pt; echo "mass new best $s"
  fi
done
echo "mass trainer exited $(date) best=$MB"
