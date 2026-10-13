#!/bin/bash
# Evaluation matrix of the inequality-composition study: one table per family group.
#   compose/eval_ineq.sh <policy names...>      (e.g. ineq_topk_s ineq_soft_s ineq_typed_s ineq_clip_s ineq_topk_p ineq_clip_p)
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
PY=/home/lqin/miniconda3/envs/one/bin/python
N=${N:-2048}
SUF=${SUF:-}
GROUPS_RUN=${GROUPS_RUN:-ABCD}
CORES="pen_plane pen_line brush_plane brush_line face_plane"
A=""; for c in $CORES; do A="$A $c"; for t in cone obs wall band; do A="$A ${c}_$t"; done; done
B=""; for c in $CORES; do for t in cone_obs cone_wall cone_band obs_wall obs_band wall_band; do B="$B ${c}_$t"; done; done
C=""; for c in pen_plane brush_line; do for t in cone_obs_wall cone_obs_band cone_wall_band obs_wall_band cone_obs_wall_band; do C="$C ${c}_$t"; done; done
D=""; for c in $CORES; do D="$D ${c}_roll ${c}_dyn"; done; for c in pen_plane brush_plane face_plane; do D="$D ${c}_ball"; done
D="$D pen_plane_cone_roll brush_line_cone_roll pen_plane_obs_ball face_plane_obs_ball pen_plane_cone_obs_wall_band_roll_ball brush_line_cone_obs_wall_dyn_roll"
BC=${BC:-compose/configs/ineq_topk_s.yaml}
run_group() {
  G=$1; shift
  eval FAMS=\$$G
  echo "== group $G start $(date '+%H:%M')"
  PYTHONPATH=. $PY -m compose.table "$@" --n $N --families $FAMS --baseline_config $BC --baselines margin progress progress+clip --out compose/runs/table_ineq_$G$SUF.md > compose/runs/table_ineq_$G$SUF.log 2>&1
  echo "== group $G done $(date '+%H:%M')"
}
# two groups at a time (each evaluation process takes ~2 GB)
for G in A B C D; do
  case "$GROUPS_RUN" in *$G*) run_group $G "$@" & ;; esac
  sleep 5
done
wait
echo "eval_ineq finished $(date)"
