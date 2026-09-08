"""Rotated-terrain policy with a FINER perception grid.

The 3x3 +-8cm grid (8 cm pitch) under-resolves an oblique fold: its
position and orientation inside the window are aliased at exactly the
scale that decides when to slow down and pre-rotate. Here: 5x5 grid at
4 cm pitch (+-8 cm) around the object plus a 3x3 goal-site grid at
4 cm pitch -- all raw heights, per the perception-ladder lesson.
"""
from __future__ import annotations

import torch

from .bottle_env import BottleCompareEnv
from .bottle_terrain2_env import BottleTerrain2Env

G5 = (-0.08, -0.04, 0.0, 0.04, 0.08)
G3 = (-0.04, 0.0, 0.04)


class BottleTerrain2G5Env(BottleTerrain2Env):

    OBS_DIM = 35 + 25 + 9

    def _obs(self):
        base = BottleCompareEnv._obs(self)
        p, R, _, _ = self._frames(self.q)
        center, _ = self._center(p, R)
        z_bot = center[:, 2] - self.BOTTLE_R
        feats = []
        for dx in G5:
            for dy in G5:
                h = self._height_at_xy(center[:, 0] + dx,
                                       center[:, 1] + dy)
                feats.append((h - z_bot) / 0.10)
        ax_y = torch.cos(self.goal_phi) * torch.sin(self.goal_yaw)
        ax_x = torch.cos(self.goal_phi) * torch.cos(self.goal_yaw)
        gx = self.goal_xy[:, 0] + (self.BOTTLE_L / 2) * ax_x
        gy = self.goal_xy[:, 1] + (self.BOTTLE_L / 2) * ax_y
        for dx in G3:
            for dy in G3:
                h = self._height_at_xy(gx + dx, gy + dy)
                feats.append((h - z_bot) / 0.10)
        return torch.cat([base] + [f.unsqueeze(1) for f in feats],
                         dim=1)
