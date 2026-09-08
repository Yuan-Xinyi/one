"""Scandot-style perceptive policy (legged_gym alignment).

Observation extras are RAW terrain height samples -- the quantity a
depth camera actually measures -- instead of resting-field
coefficients: h(y_c + delta) for 7 offsets within +-12 cm, expressed
relative to the bottle's bottom plane, plus 2 samples around the goal.
The policy learns to interpret raw terrain; the object-conditioned
resting solve stays where it belongs, in the constraint layer.
"""
from __future__ import annotations

import torch

from .bottle_terrain_blind import BottleTerrainBlindEnv

SCAN = (-0.12, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12)


class BottleTerrainScanEnv(BottleTerrainBlindEnv):

    OBS_DIM = 35 + len(SCAN) + 2

    def _height_at(self, y):
        """Bank-profile height h(y) per env row (B,) -> (B,)."""
        yq = y.clamp(float(self.prof_y[0]), float(self.prof_y[-1]))
        i = torch.bucketize(yq, self.prof_y).clamp(
            1, len(self.prof_y) - 1)
        w = (yq - self.prof_y[i - 1]) / (self.prof_y[i]
                                         - self.prof_y[i - 1])
        hz = self.prof_z[self.terrain_id]
        return (hz.gather(1, (i - 1).unsqueeze(1)).squeeze(1)
                * (1 - w)
                + hz.gather(1, i.unsqueeze(1)).squeeze(1) * w)

    def _obs(self):
        base = super()._obs()
        p, R, _, _ = self._frames(self.q)
        center, _ = self._center(p, R)
        z_bot = center[:, 2] - self.BOTTLE_R
        feats = [(self._height_at(center[:, 1] + d) - z_bot) / 0.10
                 for d in SCAN]
        ax_y = torch.cos(self.goal_phi) * torch.sin(self.goal_yaw)
        gy = self.goal_xy[:, 1] + (self.BOTTLE_L / 2) * ax_y
        feats += [(self._height_at(gy) - z_bot) / 0.10,
                  (self._height_at(gy + 0.05) - z_bot) / 0.10]
        return torch.cat([base] + [f.unsqueeze(1) for f in feats],
                         dim=1)
