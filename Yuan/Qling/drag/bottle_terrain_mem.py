"""Memory-augmented terrain-BLIND policy.

Same as BottleTerrainBlindEnv (no field terms in the observation) plus
a proprioceptive HISTORY: 8 strided samples (every 3 steps, covering
1.2 s) of the object's past (center-y, center-z, pitch), expressed
relative to the current pose. The traversed (y, z, phi) triples trace
the terrain profile behind the object, so a memoryless MLP can now
de-alias "flat ahead" states by what it has already touched -- the
contact-history analog of quadruped proprioceptive terrain inference.
Terrain AHEAD of the footprint remains genuinely unobserved.
"""
from __future__ import annotations

import math

import torch

from .bottle_terrain_blind import BottleTerrainBlindEnv

HLEN = 24          # ring length (steps)
STRIDE = 3         # sample every 3rd step
K = 8              # history points in the observation


class BottleTerrainMemEnv(BottleTerrainBlindEnv):

    OBS_DIM = 35 + 3 * K

    def _obj_yzphi(self):
        p, R, _, _ = self._frames(self.q)
        center, _ = self._center(p, R)
        Rg = self.g_R[self.grasp_idx]
        R_obj = R @ Rg.transpose(-1, -2)
        u_b = R_obj[:, :, 1]
        phi = torch.atan2(-u_b[:, 1], u_b[:, 2])
        return torch.stack([center[:, 1], center[:, 2], phi], dim=1)

    def _hist_fill(self, mask):
        if not hasattr(self, '_hist'):
            self._hist = torch.zeros((self.cfg.n_envs, HLEN, 3),
                                     device=self.device)
        cur = self._obj_yzphi()
        self._hist[mask] = cur[mask].unsqueeze(1)

    def _reset_envs(self, mask):
        super()._reset_envs(mask)
        self._hist_fill(mask)

    def step(self, actions, auto_reset: bool = True):
        out = super().step(actions, auto_reset=auto_reset)
        # push post-step state; reset rows were re-filled inside step
        self._hist = torch.roll(self._hist, 1, dims=1)
        self._hist[:, 0] = self._obj_yzphi()
        return out

    def _obs(self):
        base = super()._obs()
        if not hasattr(self, '_hist'):
            self._hist_fill(torch.ones(self.cfg.n_envs,
                                       dtype=torch.bool,
                                       device=self.device))
        cur = self._obj_yzphi()
        idx = torch.arange(STRIDE - 1, HLEN, STRIDE,
                           device=self.device)[:K]
        h = self._hist[:, idx]                       # (B, K, 3)
        feats = torch.stack(
            [(h[..., 0] - cur[:, 0:1]) / 0.10,
             (h[..., 1] - cur[:, 1:2]) / 0.10,
             h[..., 2] / math.radians(45.0)], dim=2)
        return torch.cat([base, feats.reshape(base.shape[0], -1)],
                         dim=1)
