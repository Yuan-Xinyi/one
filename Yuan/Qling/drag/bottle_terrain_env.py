"""Generalist bottle-terrain drag task: one policy over a BANK of
random piecewise-linear terrains (gen_terrain_bank.py).

Mechanically identical to BottleSlopeEnv/BottleHillEnv -- same coupled
constraint rows, body-frame tilt hold, field governor, object-anchored
projection -- with two additions:

1. PER-ENV field tables: env slot e is bound to bank terrain e % T for
   its lifetime; every field lookup carries the env row (the `rows`
   threading in the parent exists for exactly this).
2. TERRAIN-AWARE observation: the scalar local-field extras become a
   5-point preview strip (dz, phi, c, k at y_c + {-8,-4,0,4,8} cm) plus
   the goal-site (dz, phi) -- the policy reads the local terrain shape
   instead of memorizing one terrain. Normalizers are FIXED constants
   (45 deg, k/40) so features mean the same thing on every terrain.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .drag_env import DragEnvConfig
from .bottle_env import BottleCompareEnv
from .bottle_slope_env import BottleSlopeEnv


class BottleTerrainEnv(BottleSlopeEnv):

    OBS_DIM = 57                 # 35 base + 5x4 preview + goal (dz, phi)
    PREVIEW = (-0.08, -0.04, 0.0, 0.04, 0.08)
    TH_N = math.radians(45.0)    # fixed feature normalizers
    K_N = 40.0
    DZ_N = 0.10

    def __init__(self, cfg: DragEnvConfig, yaw_tol_deg: float = 10.0):
        assert cfg.terrain_bank, 'BottleTerrainEnv needs cfg.terrain_bank'
        super().__init__(cfg, yaw_tol_deg=yaw_tol_deg)

    # -- bank ---------------------------------------------------------
    def _build_field_table(self):
        b = np.load(self.cfg.terrain_bank)
        self.tab_y = torch.tensor(b['y'])
        self.tab_psi = torch.tensor(b['psi'])
        for f in ('dz', 'phi', 'c', 'k', 'zp', 'pp'):
            setattr(self, f'tab_{f}', torch.tensor(b[f]))   # (T,npsi,ny)
        self.prof_y = torch.tensor(b['prof_y'])
        self.prof_z = torch.tensor(b['prof_z'])             # (T, nh)
        T = self.tab_dz.shape[0]
        self.terrain_id = torch.arange(self.cfg.n_envs) % T
        self.k_max = self.K_N
        # knots kept on the numpy side for render/audit tooling
        self.bank_knots_y, self.bank_knots_z = b['knots_y'], b['knots_z']
        self.bank_n_knots = b['n_knots']

    def _tid_for(self, y_c, rows):
        if rows is not None:
            return self.terrain_id[rows]
        if y_c.shape[0] == self.cfg.n_envs:
            return self.terrain_id
        # remaining callers (the __init__ anchor probe) query the flat
        # band y < Y_FOLD where every bank entry is identical
        return torch.zeros(y_c.shape[0], dtype=torch.long,
                           device=y_c.device)

    def _fields(self, y_c, psi=None, rows=None):
        if psi is None:
            psi = torch.zeros_like(y_c)
        tid = self._tid_for(y_c, rows)
        y = y_c.clamp(float(self.tab_y[0]), float(self.tab_y[-1]))
        s = psi.clamp(float(self.tab_psi[0]), float(self.tab_psi[-1]))
        iy = torch.bucketize(y, self.tab_y).clamp(1, len(self.tab_y) - 1)
        ip = torch.bucketize(s, self.tab_psi).clamp(
            1, len(self.tab_psi) - 1)
        y0, y1 = self.tab_y[iy - 1], self.tab_y[iy]
        p0, p1 = self.tab_psi[ip - 1], self.tab_psi[ip]
        wy = (y - y0) / (y1 - y0).clamp_min(1e-9)
        wp = (s - p0) / (p1 - p0).clamp_min(1e-9)

        def pick(t):
            a = (t[tid, ip - 1, iy - 1] * (1 - wy)
                 + t[tid, ip - 1, iy] * wy)
            b = t[tid, ip, iy - 1] * (1 - wy) + t[tid, ip, iy] * wy
            return a * (1 - wp) + b * wp
        self._pick = pick
        return (pick(self.tab_dz), pick(self.tab_phi),
                pick(self.tab_c), pick(self.tab_k))

    # -- terrain-dependent geometry -----------------------------------
    def _surface_clearance(self, pts, rr, rows=None):
        if rows is not None:
            tid = self.terrain_id[rows]
        else:
            assert pts.shape[0] == self.cfg.n_envs, \
                'unrowed candidate-batch clearance on a terrain bank'
            tid = self.terrain_id
        y = pts[..., 1].clamp(float(self.prof_y[0]),
                              float(self.prof_y[-1]))
        i = torch.bucketize(y, self.prof_y).clamp(
            1, len(self.prof_y) - 1)
        w = (y - self.prof_y[i - 1]) / (self.prof_y[i]
                                        - self.prof_y[i - 1])
        hz = self.prof_z[tid]                               # (B, nh)
        h = hz.gather(1, i - 1) * (1 - w) + hz.gather(1, i) * w
        # vertical clearance scaled by cos(45): conservative normal
        # bound on every segment of every bank terrain
        return (pts[..., 2] - h) * math.cos(self.TH_N) - rr

    # -- goals --------------------------------------------------------
    def _anchor_yc(self):
        return 0.42               # flat band: identical on every terrain

    def _goal_y_range(self):
        return 0.33, 0.66         # far end pruned by IK compatibility

    def _goal_phi_ok(self, phi, k=None):
        """Resting = face interior (any tilt): the pitch field is flat
        there; transition bands (bridge/pivot) have |k| >> 1."""
        return k.abs() < 0.5

    # -- obs ----------------------------------------------------------
    def _obs(self):
        base = BottleCompareEnv._obs(self)
        p, R, _, _ = self._frames(self.q)
        center, hd = self._center(p, R)
        feats = []
        for d in self.PREVIEW:
            dz, phi, c, k = self._fields(center[:, 1] + d, hd)
            feats += [dz / self.DZ_N, phi / self.TH_N, c,
                      (k / self.K_N).clamp(-3.0, 3.0)]
        ax_y = torch.cos(self.goal_phi) * torch.sin(self.goal_yaw)
        gy = self.goal_xy[:, 1] + (self.BOTTLE_L / 2) * ax_y
        gdz, gphi, _, _ = self._fields(gy, self.goal_yaw)
        feats += [gdz / self.DZ_N, gphi / self.TH_N]
        return torch.cat([base] + [f.unsqueeze(1) for f in feats],
                         dim=1)
