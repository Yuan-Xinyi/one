"""Shared rig for the table-edge unloading comparison.

Holds the task set, the candidate set (grasp x IK branch), the
end-effector paths, the closed-form hand forces, and our method's
batched null-space tracking with a torque guard. Both methods are
scored on exactly these tasks and these candidates.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.kinematics.batched_chain_kin import (  # noqa: E402
    BatchedChainKinematics)

from . import takatsuru_scene as sc                   # noqa: E402
from . import force_model as fm                       # noqa: E402
from .torque_corridor import TAU_RATED, pose_error    # noqa: E402

DEV = 'cuda'
N_WP = 140


def sample_tasks(n, seed):
    rng = np.random.default_rng(seed)
    return [dict(x0=float(rng.uniform(-0.18, 0.18)),
                 y0=float(rng.uniform(0.20, 0.30)),
                 y1=float(rng.uniform(0.66, 0.76))) for _ in range(n)]


class Scene:
    def __init__(self, tasks, k_branch=4, tau_scale=0.8,
                 mass=sc.MASS):
        self.kin = BatchedChainKinematics('xarm7', device=DEV,
                                          dtype=torch.float32,
                                          tcp_offset=0.0)
        self.tasks = tasks
        self.T = len(tasks)
        self.G = sc.N_GRASPS
        self.K = k_branch
        self.tau_scale = tau_scale
        self.mass = mass
        self.g_p, self.g_R = sc.grasp_table(DEV)
        yc = np.zeros((self.T, N_WP))
        zc = np.zeros((self.T, N_WP))
        ph = np.zeros((self.T, N_WP))
        for i, t in enumerate(tasks):
            a, b, c = sc.contact_path(t['y0'], t['y1'], N_WP)
            yc[i], zc[i], ph[i] = a, b, c
        self.yc = torch.tensor(yc, dtype=torch.float32, device=DEV)
        self.zc = torch.tensor(zc, dtype=torch.float32, device=DEV)
        self.ph = torch.tensor(ph, dtype=torch.float32, device=DEV)
        self.x0 = torch.tensor([t['x0'] for t in tasks],
                               dtype=torch.float32, device=DEV)
        self._build_paths()
        self._build_forces()

    # -- geometry ------------------------------------------------------
    def _obj_frames(self):
        T, W = self.T, N_WP
        p = torch.stack([self.x0.view(-1, 1).expand(T, W),
                         self.yc, self.zc], dim=2)
        c, s = torch.cos(self.ph), torch.sin(self.ph)
        R = torch.zeros((T, W, 3, 3), device=DEV)
        R[..., 0, 0] = 1.0
        R[..., 1, 1], R[..., 1, 2] = c, -s
        R[..., 2, 1], R[..., 2, 2] = s, c
        return p, R

    def _build_paths(self):
        p_o, R_o = self._obj_frames()
        # (T, G, W, ...)
        self.p_ee = (p_o.unsqueeze(1)
                     + torch.einsum('twij,gj->tgwi', R_o, self.g_p))
        self.R_ee = torch.einsum('twij,gjk->tgwik', R_o, self.g_R)

    def _build_forces(self):
        """Closed-form minimum hand force along each task path; the
        contact normal is the object's supporting-face normal, which
        covers both face-on-plane and face-on-edge (pivot) contact."""
        T, W = self.T, N_WP
        phi = self.ph.reshape(-1)
        zeros = torch.zeros_like(phi)
        ones = torch.ones_like(phi)
        adv = torch.sign(
            (self.yc[:, 1:] - self.yc[:, :-1]).mean(dim=1)
        ).view(-1, 1).expand(T, W).reshape(-1)
        d = fm.inplane_dirs(phi, zeros, ones, [0.0])[:, 0]
        d = d * adv.unsqueeze(1)
        L = torch.zeros((T * W, 3), device=DEV)
        L[:, 2] = self.mass * fm.G
        v = fm.local_normal(phi, zeros, ones) - fm.MU_DEFAULT * d
        N = ((L * v).sum(1) / (v * v).sum(1).clamp_min(1e-9)
             ).clamp_min(0.0)
        F_obj = L - N.unsqueeze(1) * v          # force ON the object
        self.F_hand = (-F_obj).view(T, W, 3)    # reaction at the hand

    # -- candidates ----------------------------------------------------
    def ik_branches(self, restarts=50):
        """(T, G, K, 7) start configurations at waypoint 0."""
        T, G, K = self.T, self.G, self.K
        p_d = self.p_ee[:, :, 0].reshape(-1, 3)
        R_d = self.R_ee[:, :, 0].reshape(-1, 3, 3)
        B = p_d.shape[0]
        lo, hi = self.kin.lmt_lo.to(DEV), self.kin.lmt_up.to(DEV)
        sols = torch.full((B, K, 7), float('nan'), device=DEV)
        cnt = torch.zeros(B, dtype=torch.long, device=DEV)
        for r in range(restarts):
            q = lo + (hi - lo) * torch.rand((B, 7), device=DEV)
            for _ in range(110):
                p, R, J, _ = self.kin.tcp_fk_jac(q)
                e = pose_error(p, R, p_d, R_d)
                q = (q + (torch.linalg.pinv(J) @ e.unsqueeze(-1)
                          ).squeeze(-1).clamp(-0.2, 0.2)).clamp(lo, hi)
            p, R, J, _ = self.kin.tcp_fk_jac(q)
            ok = pose_error(p, R, p_d, R_d).norm(dim=1) < 1e-3
            for i in ok.nonzero().squeeze(1).tolist():
                k = int(cnt[i])
                if k >= K:
                    continue
                if k and (sols[i, :k] - q[i]).abs().max(
                        dim=1).values.min() < 0.15:
                    continue
                sols[i, k] = q[i]
                cnt[i] += 1
        return sols.view(T, G, K, 7), cnt.view(T, G)

    # -- our controller ------------------------------------------------
    def rollout(self, q0):
        """Batched null-space tracking with a torque guard.

        q0: (T, G, K, 7). Returns realized fraction (T, G, K) and the
        peak torque ratio reached."""
        T, G, K = self.T, self.G, self.K
        B = T * G * K
        q = torch.nan_to_num(q0.reshape(B, 7), nan=0.0).clone()
        alive = ~torch.isnan(q0.reshape(B, 7)[:, 0])
        lo, hi = self.kin.lmt_lo.to(DEV), self.kin.lmt_up.to(DEV)
        tau_max = TAU_RATED.to(DEV) * self.tau_scale
        ti = torch.arange(B, device=DEV) // (G * K)
        gi = (torch.arange(B, device=DEV) // K) % G
        frac = torch.zeros(B, device=DEV)
        peak = torch.zeros(B, device=DEV)
        for w in range(N_WP - 1):
            p_d = self.p_ee[ti, gi, w + 1]
            R_d = self.R_ee[ti, gi, w + 1]
            p, R, J, _ = self.kin.tcp_fk_jac(q)
            e = pose_error(p, R, p_d, R_d)
            q_new = (q + (torch.linalg.pinv(J) @ e.unsqueeze(-1)
                          ).squeeze(-1).clamp(-0.15, 0.15)).clamp(lo,
                                                                  hi)
            W6 = torch.zeros((B, 6), device=DEV)
            W6[:, :3] = self.F_hand[ti, w]
            p2, R2, J2 = self.kin.tcp_fk_jac(q_new)[:3]
            tau = (J2.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
            r = (tau.abs() / tau_max).amax(dim=1)
            lost = pose_error(p2, R2, p_d, R_d).norm(dim=1) > 0.02
            fail = ((r > 1.0) | lost) & alive
            alive = alive & ~fail
            peak = torch.where(alive, torch.maximum(peak, r), peak)
            frac = torch.where(alive,
                               torch.full_like(frac,
                                               (w + 1) / (N_WP - 1)),
                               frac)
            q = torch.where(alive.unsqueeze(1), q_new, q)
        return frac.view(T, G, K), peak.view(T, G, K)

    # -- critic features ------------------------------------------------
    def task_feats(self):
        """(T, F) decision-time task descriptor."""
        idx = torch.linspace(0, N_WP - 1, 12).long().to(DEV)
        phi = self.ph[:, idx] / sc.PHI_MAX
        z = (self.zc[:, idx] - self.zc[:, :1]) / sc.DROP
        f = self.F_hand[:, idx].norm(dim=2) / 60.0
        extra = torch.stack([self.x0 / 0.2,
                             self.yc[:, 0] / 0.3,
                             self.yc[:, -1] / 0.8], dim=1)
        return torch.cat([phi, z, f, extra], dim=1)

    def cand_feats(self, q0):
        """(T*G*K, F) candidate descriptor: grasp identity + start
        configuration quantities."""
        T, G, K = self.T, self.G, self.K
        B = T * G * K
        q = torch.nan_to_num(q0.reshape(B, 7), nan=0.0)
        lo, hi = self.kin.lmt_lo.to(DEV), self.kin.lmt_up.to(DEV)
        qn = (2 * (q - lo) / (hi - lo) - 1).clamp(-1, 1)
        ti = torch.arange(B, device=DEV) // (G * K)
        gi = (torch.arange(B, device=DEV) // K) % G
        p, R, J, _ = self.kin.tcp_fk_jac(q)
        W6 = torch.zeros((B, 6), device=DEV)
        W6[:, :3] = self.F_hand[ti, 0]
        tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
        ratio = (tau.abs() / (TAU_RATED.to(DEV) * self.tau_scale)
                 ).clamp(max=3.0)
        JJt = J @ J.transpose(-1, -2)
        logdet = torch.logdet(JJt + 1e-9 * torch.eye(6, device=DEV)
                              ).nan_to_num(-20.0)
        smin = torch.linalg.svdvals(J)[:, -1]
        jl = (1 - qn.abs()).amin(dim=1)
        g_off = self.g_p[gi, 1] / 0.07
        g_yaw = self.g_R[gi, 0, 0]
        return torch.cat([qn, torch.sin(q), ratio,
                          torch.stack([logdet / 10.0, smin, jl,
                                       g_off, g_yaw], dim=1)], dim=1)
