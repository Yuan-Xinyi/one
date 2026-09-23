#!/bin/bash
# Campaign stages 4b-6: heavy-2 family (7-10 kg) as the mass-ceiling
# probe, then the nominal second seed (60M) with the heavy-2 sweep
# alongside, then the seed-1 verdict.
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python
SW=drag/runs/sweeps
NOM=drag/config_task1_flip.yaml
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }

train_keep() {   # cfg out [resume]
  local CFG=$1 OUT=$2 RES=$3 MB=-1 s PID
  log "train $OUT start (resume=${RES:-none})"
  nohup $PY -m drag.train_drag --config $CFG --out $OUT ${RES:+--resume $RES} \
      > $OUT.log 2>&1 &
  PID=$!
  sleep 240
  while kill -0 $PID 2>/dev/null; do
    sleep 60
    s=$(tail -1 $OUT/eval_log.csv 2>/dev/null | awk -F, '{print $2}')
    case $s in ''|*[!0-9.]*) continue;; esac
    if awk -v a="$s" -v b="$MB" 'BEGIN{exit !(a>b)}'; then
      MB=$s; cp $OUT/agent.pt $OUT/agent_best.pt; log "$OUT new best $s"
    fi
  done
  cp $OUT/agent.pt $OUT/agent_final.pt
  log "train $OUT exited best=$MB (agent_final.pt = annealed end)"
}

# ---- stage 4b: heavy-2 family; the wide_scratch main sweep (pid $1) is still
# running alongside, its oracle part was lost with the old driver: redo it
train_keep drag/config_task1_flip_heavy2.yaml drag/runs/task1_flip_heavy2 drag/runs/task1_flip_mass/agent_best.pt &
while kill -0 $1 2>/dev/null; do sleep 60; done
log "wide_scratch main sweep done; oracle part"
$PY -m drag.robust_sweep --ckpt drag/runs/task1_flip_wide_scratch/agent_final.pt --config $NOM --n 1024 \
    --tag wide_scratch --oracle --sweep mass:4,6,8,10,12 --sweep table_z:-0.15,0.15 \
    --out $SW/wide_scratch_oracle.csv > $SW/wide_scratch_oracle.log 2>&1
log "sweep wide_scratch done"
wait

# ---- stage 5: nominal task from scratch, second seed (60M) + heavy-2 sweep
sed 's/torch_seed: 0/torch_seed: 1/; s/total_timesteps: 150000000/total_timesteps: 60000000/' $NOM > drag/config_task1_flip_seed1.yaml
train_keep drag/config_task1_flip_seed1.yaml drag/runs/task1_flip_seed1 "" &
sleep 200
$PY -m drag.robust_sweep --ckpt drag/runs/task1_flip_heavy2/agent_final.pt --config $NOM --n 1024 \
    --tag heavy2 --oracle --sweep mass:4,6,7,8,9,10,12 --out $SW/heavy2_oracle.csv > $SW/heavy2_oracle.log 2>&1
log "heavy2 sweep done"
$PY -m drag.trend_stats --ckpt drag/runs/task1_flip_heavy2/agent_final.pt --config $NOM \
    --masses 2.5 6 8 10 --n 256 --out drag/runs/trend/stats_heavy2 > drag/runs/trend/stats_heavy2.log 2>&1
$PY -m drag.trend_stats --ckpt drag/runs/task1_flip_mass/agent_best.pt --config $NOM \
    --masses 2.5 4 6 8 10 --n 256 --out drag/runs/trend/stats_mass > drag/runs/trend/stats_mass.log 2>&1
log "trend stats done"
wait

# ---- stage 6: seed1 verdict
for rep in 1 2; do
  $PY -m drag.eval_manifold --config $NOM --ckpt drag/runs/task1_flip_seed1/agent_final.pt --n 2048 --tasks-seed 4242
done > drag/runs/task1_seed1_verdict.log 2>&1
log "campaign done"
