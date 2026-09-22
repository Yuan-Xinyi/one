#!/bin/bash
# 15-hour robustness / generalization / ceiling campaign for task 1.
# Sequential training runs (one GPU); sweeps of the previous policy
# run concurrently with the next training run. All sweeps are taken
# around the SAME nominal task (config_task1_flip.yaml) so the axes
# are comparable across policies.
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python
SW=drag/runs/sweeps
mkdir -p $SW drag/runs/trend
NOM=drag/config_task1_flip.yaml
AXES="--sweep mass:2.5,4,6,8,10,12,14 --sweep tau:0.4,0.5,0.6,0.75,0.9 \
 --sweep mu:0.1,0.2,0.3,0.45,0.6 --sweep table_z:-0.15,-0.1,-0.05,0.05,0.1,0.15 \
 --sweep pivot:-0.15,-0.1,-0.05,0.05,0.1,0.15 --sweep x0:-0.15,-0.1,-0.05,0.05,0.1,0.15 \
 --sweep hz:0.01,0.02,0.03 --sweep obs_noise:0.01,0.03,0.1,0.3 \
 --sweep act_noise:0.1,0.3,0.5 --sweep mass_bias:-2,-1,1,2,4"
ORACLE="--sweep mass:4,6,8,10,12 --sweep tau:0.4,0.5 --sweep table_z:-0.15,0.15 \
 --sweep pivot:-0.15,0.15 --sweep x0:-0.15,0.15"
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }

sweep() {   # tag ckpt
  log "sweep $1 start"
  $PY -m drag.robust_sweep --ckpt $2 --config $NOM --n 1024 --tag $1 \
      $AXES --out $SW/$1.csv > $SW/$1.log 2>&1
  $PY -m drag.robust_sweep --ckpt $2 --config $NOM --n 1024 --tag $1 --oracle \
      $ORACLE --out $SW/$1_oracle.csv > $SW/$1_oracle.log 2>&1
  log "sweep $1 done"
}

train_keep() {   # cfg out [resume]
  local CFG=$1 OUT=$2 RES=$3 MB=-1 s
  log "train $OUT start (resume=${RES:-none})"
  nohup $PY -m drag.train_drag --config $CFG --out $OUT ${RES:+--resume $RES} \
      > $OUT.log 2>&1 &
  sleep 240
  while pgrep -f "train_drag.*--out $OUT " >/dev/null || pgrep -f "train_drag.*--out $OUT$" >/dev/null; do
    sleep 60
    s=$(tail -1 $OUT/eval_log.csv 2>/dev/null | awk -F, '{print $2}')
    case $s in ''|*[!0-9.]*) continue;; esac
    if awk -v a="$s" -v b="$MB" 'BEGIN{exit !(a>b)}'; then
      MB=$s; cp $OUT/agent.pt $OUT/agent_best.pt; log "$OUT new best $s"
    fi
  done
  log "train $OUT exited best=$MB"
}

# ---- stage 1: v4 sweeps while the mass family (pipeline) trains
while ! pgrep -f 'train_drag.*task1_flip_mass' >/dev/null; do sleep 60; done
log "mass family running; verdict log:"; cat drag/runs/task1_verdict.log | grep -E "==|critic|random|oracle"
sweep v4 drag/runs/task1_flip_v4/agent_best.pt
while pgrep -f 'train_drag.*task1_flip_mass' >/dev/null; do sleep 60; done
log "mass family finished"; sleep 30

# ---- stage 2: wide family (warm start from the mass family) + mass sweeps
train_keep drag/config_task1_flip_wide.yaml drag/runs/task1_flip_wide drag/runs/task1_flip_mass/agent_best.pt &
sleep 300
sweep mass drag/runs/task1_flip_mass/agent_best.pt
for m in 2.5 4 6 8 10 12; do
  $PY -m drag.eval_manifold --config $NOM --ckpt drag/runs/task1_flip_mass/agent_best.pt \
      --n 256 --mass $m --no-oracle --record drag/runs/trend/mass_$m > drag/runs/trend/mass_$m.log 2>&1
done
log "trend recordings done"
wait

# ---- stage 3: wide family from scratch + wide sweeps
train_keep drag/config_task1_flip_wide.yaml drag/runs/task1_flip_wide_scratch "" &
sleep 300
sweep wide drag/runs/task1_flip_wide/agent_best.pt
wait

# ---- stage 4: heavy family (mass ceiling probe) + wide-scratch sweeps
train_keep drag/config_task1_flip_heavy.yaml drag/runs/task1_flip_heavy drag/runs/task1_flip_mass/agent_best.pt &
sleep 300
sweep wide_scratch drag/runs/task1_flip_wide_scratch/agent_best.pt
wait

# ---- stage 5: nominal task from scratch, second seed (ceiling reproducibility) + heavy sweeps
sed 's/torch_seed: 0/torch_seed: 1/; s/total_timesteps: 150000000/total_timesteps: 100000000/' $NOM > drag/config_task1_flip_seed1.yaml
train_keep drag/config_task1_flip_seed1.yaml drag/runs/task1_flip_seed1 "" &
sleep 300
$PY -m drag.robust_sweep --ckpt drag/runs/task1_flip_heavy/agent_best.pt --config $NOM --n 1024 \
    --tag heavy --oracle --sweep mass:4,6,8,10,12,14,16 --out $SW/heavy_oracle.csv > $SW/heavy_oracle.log 2>&1
log "heavy sweep done"
wait

# ---- stage 6: seed1 verdict
for rep in 1 2; do
  $PY -m drag.eval_manifold --config $NOM --ckpt drag/runs/task1_flip_seed1/agent_best.pt --n 2048 --tasks-seed 4242
done > drag/runs/task1_seed1_verdict.log 2>&1
log "campaign done"
