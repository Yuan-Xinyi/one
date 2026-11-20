#!/bin/bash
# After the ATACOM queue and its evaluation: fine-tuning test, H3 seeds, their evaluations, coverage statistic.
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python
until grep -q 'STAGE baselines done' compose/runs/transfer_pipeline.log; do sleep 60; done
# ---- fine-tuning test (resume from the loose specialist of the same seed)
for n in $(cat compose/configs/ft_names.txt); do
  s=${n: -1}; R=""; case $n in ft_*) R="--resume compose/runs/tr_std_pen_plane_s$s/agent_final.pt";; esac
  PYTHONPATH=. $PY -u -m drag.train_drag --config compose/configs/$n.yaml --out compose/runs/$n $R > compose/runs/$n.log 2>&1; cp compose/runs/$n/agent.pt compose/runs/$n/agent_final.pt
  echo "$n $(PYTHONPATH=. $PY -m compose.eval --ckpt compose/runs/$n/agent_final.pt --config compose/configs/$n.yaml --families brush_line pen_plane --save compose/runs/transfer/std/$n.npz 2>&1 | grep 'success' | grep -v MEAN | awk '{printf "%s %s | ", $1, $3}')"
done > compose/runs/transfer/std/finetune.txt 2>&1
echo "STAGE finetune done $(date '+%H:%M')"
# ---- coverage statistic and mechanism probes were run by transfer_pipeline.sh for the mechanism; coverage here
for D in std hard; do PYTHONPATH=. $PY -m compose.transfer_coverage --diff $D --seed 0 2>&1 | grep '^|' > compose/runs/transfer/$D/coverage_s0.txt; done
echo "STAGE coverage done $(date '+%H:%M')"
# ---- H3: two more seeds of the three representations, then per-task evaluation on the training group, the 3-4 channel group and the unseen-type group
PAR=3 bash compose/run_queue.sh $(cat compose/configs/h3_names.txt) > compose/runs/queue_h3.log 2>&1
CORES="pen_plane pen_line brush_plane brush_line face_plane"
A=""; for c in $CORES; do A="$A $c"; for t in cone obs wall band; do A="$A ${c}_$t"; done; done
C=""; for c in pen_plane brush_line; do for t in cone_obs_wall cone_obs_band cone_wall_band obs_wall_band cone_obs_wall_band; do C="$C ${c}_$t"; done; done
Dg=""; for c in $CORES; do Dg="$Dg ${c}_roll ${c}_dyn"; done; for c in pen_plane brush_plane face_plane; do Dg="$Dg ${c}_ball"; done
Dg="$Dg pen_plane_cone_roll brush_line_cone_roll pen_plane_obs_ball face_plane_obs_ball pen_plane_cone_obs_wall_band_roll_ball brush_line_cone_obs_wall_dyn_roll"
OUT=compose/runs/h3; mkdir -p $OUT
ev() { PYTHONPATH=. $PY -m compose.eval "$@" --n 1024 --families $A $C $Dg 2>&1 | grep 'MEAN\|Error'; }
for rep in soft typed topk; do
  [ -f $OUT/${rep}_s0.npz ] || ev --ckpt compose/runs/ineq_${rep}_s/agent_final.pt --config compose/configs/ineq_${rep}_s.yaml --save $OUT/${rep}_s0.npz
  for s in 1 2; do [ -f $OUT/${rep}_s$s.npz ] || ev --ckpt compose/runs/h3_${rep}_s$s/agent_final.pt --config compose/configs/h3_${rep}_s$s.yaml --save $OUT/${rep}_s$s.npz; done
done
ev --baseline progress --config compose/configs/ineq_soft_s.yaml --save $OUT/ref_gpm.npz
ev --baseline margin --config compose/configs/ineq_soft_s.yaml --save $OUT/ref_gpm_margin.npz
ev --baseline progress --config compose/configs/ineq_clip2_s.yaml --save $OUT/orc_progress_clip.npz
ev --baseline margin --config compose/configs/ineq_clip2_s.yaml --save $OUT/orc_margin_clip.npz
ev --ckpt compose/runs/ineq_fb_b/agent_final.pt --config compose/configs/ineq_fb_b.yaml --save $OUT/orc_fb_b.npz
python3 compose/h3_matrix.py > $OUT/matrix.txt 2>&1
echo "STAGE h3 done $(date '+%H:%M')"
