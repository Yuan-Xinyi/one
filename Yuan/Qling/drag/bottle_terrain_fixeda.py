"""Ablation baseline: terrain WORLD, flat constraint rows.

Same terrain bank, same goals, same observation (the policy still sees
the preview strip), but the constraint machinery is frozen to the flat
[v_z, w_x, w_y] rows and flat holds -- the paper's ``fixed A'' row.
The hypothesis: this action space cannot even REPRESENT on-ramp motion
(any climb violates the held height and dies by drift), so the agent
is confined to flat-to-flat tasks no matter how long it trains.
"""
from __future__ import annotations

import torch

from .drag_env import Nova2DragEnv
from .bottle_terrain_env import BottleTerrainEnv


class BottleTerrainFixedAEnv(BottleTerrainEnv):

    def _constraint_rows(self, J, p, R):
        return Nova2DragEnv._constraint_rows(self, J, p, R)

    def _hold_targets(self, p, R):
        return Nova2DragEnv._hold_targets(self, p, R)

    def _tilt_residual(self, R, z_g, zg_ref):
        return Nova2DragEnv._tilt_residual(self, R, z_g, zg_ref)

    def _residual_components(self, e_z, e_rot, p, R):
        return Nova2DragEnv._residual_components(self, e_z, e_rot, p, R)

    def _project_to_manifold(self, active: torch.Tensor):
        return Nova2DragEnv._project_to_manifold(self, active)

    def _field_governor(self):
        return 1.0
