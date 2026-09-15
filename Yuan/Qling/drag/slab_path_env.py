"""Constrained-action-space RL environment for torque-limited slab
dragging along a contact path (the table-edge unloading family).

This puts the heavy-load line on the SAME architecture as the drag
line:

  CONSTRAINT ROWS  the end-effector twist must stay parallel to the
                   path tangent: A(x) = N(s)^T J with N(s) the 5-D
                   orthonormal complement of the tangent twist V(s).
                   The null space is 2-D -- progress along the path
                   (both directions!) plus the arm's self-motion --
                   and the policy acts inside it through the exact
                   SVD projection, unit direction xi, and
                   qdot = qdot_hold + rho * alpha_feas * xi.
  AMPLITUDE        alpha_feas is the per-joint closed-form velocity
                   budget; a TORQUE-MARGIN governor scales it down as
                   any joint's |tau|/tau_max approaches 1 (the force
                   layer entering the action space).
  CRITIC IN LOOP   at reset the candidates (grasp x IK branch) are
                   scored by the CURRENT value head and the argmax is
                   taken -- the drag line's grasp-selection mechanism,
                   no separate supervised selector.
  RANDOMIZED TASKS drop height, mass and torque budget vary per task,
                   so one policy + one critic covers the family (the
                   fixed-condition supervised ranker failed zero-shot
                   at 6 kg; here mass is part of the training
                   distribution and of the observation).

Deaths: joint torque over budget, joint-limit saturation, drift off
the path. Success: reaching the end of the path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.kinematics.batched_chain_kin import (  # noqa: E402
    BatchedChainKinematics)

from . import takatsuru_scene as sc                   # noqa: E402
from . import force_model as fm                       # noqa: E402
from .torque_corridor import TAU_RATED, pose_error    # noqa: E402


@dataclass
class SlabPathConfig:
    n_envs: int = 512
    device: str = 'cuda'
    seed: int = 0
    dt: float = 0.05
    max_steps: int = 400
    n_bank: int = 2048               # precomputed task bank
    n_wp: int = 140
    # task randomization
    drop_lo: float = 0.08
    drop_hi: float = 0.20
    mass_lo: float = 6.0
    mass_hi: float = 16.0
    tau_lo: float = 0.6
    tau_hi: float = 0.9
    # candidates
    k_branch: int = 2
    eps_cand: float = 0.0            # train-time random-candidate rate
    # control
    lambda_0: float = 0.05
    sigma_thr: float = 0.05
    k_hold: float = 8.0
    drift_eps: float = 0.02
    torque_governor: float = 0.15    # start slowing at this margin
    # reward
    success_reward: float = 5.0
    # interface compatibility with the shared eval loop
    goal_eps: float = 0.02
    start_mode: str = 'wp0'


GRASP_OFFS = (-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09)
GRASP_YAW = (0.0,)
N_G = len(GRASP_OFFS) * len(GRASP_YAW)
ACT_DIM = 8                          # 7 direction + rho


def damped_pinv_rows(A, lambda_0, sigma_thr):
    """Damped pseudo-inverse for (B, 5, 7) constraint rows."""
    AAt = A @ A.transpose(-1, -2)
    eig = torch.linalg.eigvalsh(AAt)
    smin = torch.sqrt(eig[..., 0].clamp(min=0.0))
    ratio = (smin / sigma_thr).clamp(max=1.0)
    lam = lambda_0 * torch.sqrt((1 - ratio * ratio).clamp(min=0.0))
    eye = torch.eye(A.shape[1], device=A.device)
    inv = torch.linalg.solve(AAt + (lam ** 2).view(-1, 1, 1) * eye,
                             torch.eye(A.shape[1], device=A.device)
                             .expand_as(AAt))
    return A.transpose(-1, -2) @ inv


class SlabPathEnv:
    OBS_DIM = 34

    def __init__(self, cfg: SlabPathConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.kin = BatchedChainKinematics('xarm7', device=cfg.device,
                                          dtype=torch.float32,
                                          tcp_offset=0.0)
        self.n = 7
        self.n_envs = cfg.n_envs
        self.obs_dim = self.OBS_DIM
        self.act_dim = ACT_DIM
        self.gen = torch.Generator(device='cpu').manual_seed(cfg.seed)
        self.lo = self.kin.lmt_lo.to(self.device)
        self.hi = self.kin.lmt_up.to(self.device)
        self.qd_limit = torch.full((self.n,), 3.14,
                                   device=self.device) * 0.5
        self.value_fn = None
        self._build_bank()
        B = cfg.n_envs
        dev = self.device
        self.q = torch.zeros((B, self.n), device=dev)
        self.s = torch.zeros(B, device=dev)
        self.task = torch.zeros(B, dtype=torch.long, device=dev)
        self.grasp = torch.zeros(B, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros((B, ACT_DIM), device=dev)
        self.steps = torch.zeros(B, device=dev)
        self.done_persistent = torch.zeros(B, dtype=torch.bool,
                                           device=dev)
        self.succ_latch = torch.zeros(B, dtype=torch.bool, device=dev)
        self.L0 = torch.ones(B, device=dev)
        self.goal_xy = torch.zeros((B, 2), device=dev)

    # ------------------------------------------------------------ bank
    def _build_bank(self):
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed + 977)
        NB, W = cfg.n_bank, cfg.n_wp
        yc = np.zeros((NB, W))
        zc = np.zeros((NB, W))
        ph = np.zeros((NB, W))
        meta = np.zeros((NB, 6))       # x0, drop, mass, tau, y0, y1
        for i in range(NB):
            drop = rng.uniform(cfg.drop_lo, cfg.drop_hi)
            sc.DROP = drop
            mass = rng.uniform(cfg.mass_lo, cfg.mass_hi)
            tau = rng.uniform(cfg.tau_lo, cfg.tau_hi)
            x0 = rng.uniform(-0.15, 0.15)
            y0 = rng.uniform(0.20, 0.30)
            y1 = rng.uniform(0.62, 0.74)
            a, b, c = sc.contact_path(y0, y1, W)
            yc[i], zc[i], ph[i] = a, b, c
            meta[i] = (x0, drop, mass, tau, y0, y1)
        dev = self.device
        self.b_yc = torch.tensor(yc, dtype=torch.float32, device=dev)
        self.b_zc = torch.tensor(zc, dtype=torch.float32, device=dev)
        self.b_ph = torch.tensor(ph, dtype=torch.float32, device=dev)
        self.b_meta = torch.tensor(meta, dtype=torch.float32,
                                   device=dev)
        # closed-form hand force along each path (direction = local
        # advance, kinetic friction)
        phi = self.b_ph.reshape(-1)
        zeros = torch.zeros_like(phi)
        ones = torch.ones_like(phi)
        d = fm.inplane_dirs(phi, zeros, ones, [0.0])[:, 0]
        L = torch.zeros((NB * W, 3), device=dev)
        L[:, 2] = self.b_meta[:, 2].repeat_interleave(W) * fm.G
        v = fm.local_normal(phi, zeros, ones) - fm.MU_DEFAULT * d
        N = ((L * v).sum(1) / (v * v).sum(1).clamp_min(1e-9)
             ).clamp_min(0.0)
        self.b_F = (-(L - N.unsqueeze(1) * v)).view(NB, W, 3)
        # grasp table (object frame)
        gp, gR = [], []
        for off in GRASP_OFFS:
            for yaw in GRASP_YAW:
                cy, sy = math.cos(yaw), math.sin(yaw)
                x_o = np.array([cy, sy, 0.0])
                y_o = np.array([-sy, cy, 0.0])
                Rm = np.stack([x_o, -y_o, [0.0, 0.0, -1.0]], axis=1)
                gp.append([0.0, off, sc.BODY_R])
                gR.append(Rm)
        self.g_p = torch.tensor(np.array(gp), dtype=torch.float32,
                                device=dev)
        self.g_R = torch.tensor(np.array(gR, dtype=float),
                                dtype=torch.float32, device=dev)
        self._seed_branches()

    def _ee_pose_at(self, task, grasp, sidx):
        """EE pose at (bank task, grasp, waypoint index)."""
        yc = self.b_yc[task, sidx]
        zc = self.b_zc[task, sidx]
        phi = self.b_ph[task, sidx]
        x0 = self.b_meta[task, 0]
        c, s = torch.cos(phi), torch.sin(phi)
        B = task.shape[0]
        R_o = torch.zeros((B, 3, 3), device=self.device)
        R_o[:, 0, 0] = 1.0
        R_o[:, 1, 1], R_o[:, 1, 2] = c, -s
        R_o[:, 2, 1], R_o[:, 2, 2] = s, c
        p_o = torch.stack([x0, yc, zc], dim=1)
        p = p_o + (R_o @ self.g_p[grasp].unsqueeze(-1)).squeeze(-1)
        R = R_o @ self.g_R[grasp]
        return p, R

    def _seed_branches(self, restarts=40):
        """IK branches at waypoint 0 for every (bank task, grasp)."""
        cfg = self.cfg
        NB, G, K = cfg.n_bank, N_G, cfg.k_branch
        task = torch.arange(NB, device=self.device
                            ).repeat_interleave(G)
        grasp = torch.arange(G, device=self.device).repeat(NB)
        sidx = torch.zeros(NB * G, dtype=torch.long,
                           device=self.device)
        p_d, R_d = self._ee_pose_at(task, grasp, sidx)
        B = NB * G
        sols = torch.full((B, K, self.n), float('nan'),
                          device=self.device)
        cnt = torch.zeros(B, dtype=torch.long, device=self.device)
        for r in range(restarts):
            q = self.lo + (self.hi - self.lo) * torch.rand(
                (B, self.n), device=self.device)
            for _ in range(100):
                p, R, J, _ = self.kin.tcp_fk_jac(q)
                e = pose_error(p, R, p_d, R_d)
                q = (q + (torch.linalg.pinv(J) @ e.unsqueeze(-1)
                          ).squeeze(-1).clamp(-0.2, 0.2)
                     ).clamp(self.lo, self.hi)
            p, R, J, _ = self.kin.tcp_fk_jac(q)
            ok = pose_error(p, R, p_d, R_d).norm(dim=1) < 1e-3
            for i in ok.nonzero().squeeze(1).tolist():
                k = int(cnt[i])
                if k >= K:
                    continue
                if k and (sols[i, :k] - q[i]).abs().amax(
                        dim=1).min() < 0.15:
                    continue
                sols[i, k] = q[i]
                cnt[i] += 1
            if bool((cnt >= K).all()):
                break
        self.b_q0 = sols.view(NB, G, K, self.n)
        self.b_q0_ok = (cnt > 0).view(NB, G)

    # ------------------------------------------------------- mechanics
    def set_value_fn(self, fn):
        self.value_fn = fn

    def _tau_max(self):
        return (TAU_RATED.to(self.device).unsqueeze(0)
                * self.b_meta[self.task, 3].unsqueeze(1))

    def _wrench(self):
        sidx = self.s.long().clamp(0, self.cfg.n_wp - 1)
        W6 = torch.zeros((self.cfg.n_envs, 6), device=self.device)
        W6[:, :3] = self.b_F[self.task, sidx]
        return W6

    def _tangent(self):
        """Path tangent twist V(s) (B, 6), finite difference."""
        W = self.cfg.n_wp
        s0 = self.s.long().clamp(0, W - 2)
        p0, R0 = self._ee_pose_at(self.task, self.grasp, s0)
        p1, R1 = self._ee_pose_at(self.task, self.grasp, s0 + 1)
        return torch.cat([p1 - p0,
                          pose_error(p0, R0, p1, R1)[:, 3:]], dim=1)

    def _rows(self, J):
        """A = N^T J with N the 5-D complement of the tangent."""
        V = self._tangent()
        Vn = V / V.norm(dim=1, keepdim=True).clamp_min(1e-9)
        # complement basis via SVD of Vn as a 1-row matrix
        _, _, Vh = torch.linalg.svd(Vn.unsqueeze(1), full_matrices=True)
        Nc = Vh[:, 1:, :]                     # (B, 5, 6)
        return Nc @ J, Nc, Vn

    def _obs(self, idx=None):
        """Observation batch; idx (long tensor) restricts it to a row
        subset (used by reset-time candidate scoring so the full-batch
        FK is not repeated per candidate)."""
        if idx is None:
            q, s, task, grasp, a_prev = (self.q, self.s, self.task,
                                         self.grasp, self.a_prev)
        else:
            q, s, task, grasp, a_prev = (self.q[idx], self.s[idx],
                                         self.task[idx],
                                         self.grasp[idx],
                                         self.a_prev[idx])
        q_bar = (2 * (q - self.lo) / (self.hi - self.lo) - 1)
        p, R, J, _ = self.kin.tcp_fk_jac(q)
        W = self.cfg.n_wp
        sidx = s.long().clamp(0, W - 1)
        W6 = torch.zeros((q.shape[0], 6), device=self.device)
        W6[:, :3] = self.b_F[task, sidx]
        tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
        tau_max = (TAU_RATED.to(self.device).unsqueeze(0)
                   * self.b_meta[task, 3].unsqueeze(1))
        ratio = (tau.abs() / tau_max).clamp(max=2.0)
        prog = s / (W - 1)
        meta = self.b_meta[task]
        mgn = meta[:, 2:3] * fm.G                     # weight
        # force-need preview at fractions ahead
        previews = []
        for f in (0.0, 0.1, 0.25, 0.5):
            si = (s + f * W).long().clamp(0, W - 1)
            previews.append(self.b_F[task, si].norm(dim=1,
                                                    keepdim=True)
                            / mgn.clamp_min(1e-6))
        phi = self.b_ph[task, sidx]
        return torch.cat([
            q_bar, q_bar * q_bar,
            prog.unsqueeze(1), ratio,
            torch.cat(previews, dim=1),
            (meta[:, 2:3] - 10.0) / 5.0,              # mass
            meta[:, 3:4],                             # tau scale
            meta[:, 1:2] / 0.2,                       # drop
            torch.sin(phi).unsqueeze(1),
            torch.cos(phi).unsqueeze(1),
            self.g_p[grasp, 1:2] / 0.09,              # grasp offset
            (1 - q_bar.abs()).amin(dim=1, keepdim=True),
            a_prev[:, :7].mean(dim=1, keepdim=True),
        ], dim=1)

    # ---------------------------------------------------------- reset
    def reset(self):
        self._reset_envs(torch.ones(self.cfg.n_envs, dtype=torch.bool,
                                    device=self.device))
        return self._obs()

    def _reset_envs(self, mask):
        n = int(mask.sum())
        if n == 0:
            return
        dev = self.device
        rows = mask.nonzero().squeeze(1)
        task = torch.randint(0, self.cfg.n_bank, (n,),
                             generator=self.gen).to(dev)
        self.task[rows] = task
        self.s[rows] = 0.0
        self.steps[rows] = 0
        self.a_prev[rows] = 0.0
        self.done_persistent[rows] = False
        self.succ_latch[rows] = False
        self.L0[rows] = (self.b_yc[task, -1]
                         - self.b_yc[task, 0]).abs().clamp_min(0.05)
        self.goal_xy[rows] = torch.stack(
            [self.b_meta[task, 0], self.b_yc[task, -1]], dim=1)
        G, K = N_G, self.cfg.k_branch
        cand_q = self.b_q0[task]                     # (n, G, K, 7)
        valid = ~torch.isnan(cand_q[..., 0])
        if self.value_fn is not None:
            # critic-in-the-loop: score every candidate with the
            # CURRENT value head, pick the argmax (drag-line grasp
            # selection, no separate selector)
            save_q = self.q.clone()
            save_g = self.grasp.clone()
            vals = torch.full((n, G, K), -1e9, device=dev)
            for g in range(G):
                for k in range(K):
                    v_ok = valid[:, g, k]
                    if not bool(v_ok.any()):
                        continue
                    r_sel = rows[v_ok]
                    self.q[r_sel] = cand_q[v_ok, g, k]
                    self.grasp[r_sel] = g
                    # sliced obs: FK only on the resetting rows
                    vals[v_ok, g, k] = self.value_fn(self._obs(r_sel))
            self.q = save_q
            self.grasp = save_g
            flat = vals.view(n, G * K)
            if self.cfg.eps_cand > 0.0:
                # counterfactual coverage for the value head: a small
                # fraction of resets executes a random valid candidate
                # instead of the argmax (training-time only; eval
                # scripts never set eps_cand)
                explore = (torch.rand((n,), generator=self.gen)
                           < self.cfg.eps_cand).to(dev)
                rnd = torch.rand((n, G * K), generator=self.gen).to(dev)
                rnd[~valid.view(n, G * K)] = -1e9
                flat = torch.where(explore.unsqueeze(1), rnd, flat)
        else:
            flat = torch.rand((n, G * K), generator=self.gen).to(dev)
            flat[~valid.view(n, G * K)] = -1e9
        pick = flat.argmax(dim=1)
        g_pick = pick // K
        k_pick = pick % K
        ar = torch.arange(n, device=dev)
        q0 = cand_q[ar, g_pick, k_pick]
        q0 = torch.nan_to_num(q0, nan=0.0)
        self.q[rows] = q0
        self.grasp[rows] = g_pick

    # ----------------------------------------------------------- step
    def step(self, actions, auto_reset=True):
        cfg = self.cfg
        actions = actions.clamp(-1, 1).to(self.device)
        u = actions[:, :7]
        rho = 0.5 * (actions[:, 7] + 1.0)
        active = ~self.done_persistent
        B = cfg.n_envs

        p, R, J, _ = self.kin.tcp_fk_jac(self.q)
        A, Nc, Vn = self._rows(J)
        A_pinv = damped_pinv_rows(A, cfg.lambda_0, cfg.sigma_thr)

        # hold feedback: pull the EE back onto the path point P(s).
        # NEAREST waypoint, not floor(s): flooring biases the hold
        # backward by up to one spacing, which turned the final
        # approach into a tug-of-war (progress median froze at
        # (W-2)/(W-1) with success never firing)
        sidx = self.s.round().long().clamp(0, cfg.n_wp - 1)
        p_d, R_d = self._ee_pose_at(self.task, self.grasp, sidx)
        e6 = pose_error(p, R, p_d, R_d)
        e_c = (Nc @ e6.unsqueeze(-1)).squeeze(-1)     # constraint part
        qdot_hold = (A_pinv @ (cfg.k_hold * e_c).unsqueeze(-1)
                     ).squeeze(-1)

        # exact null projection of the joint-space proposal
        _, _, Vh = torch.linalg.svd(A.double(), full_matrices=True)
        Nn = Vh.transpose(-1, -2)[..., 5:]            # (B, 7, 2)
        xi = (Nn @ (Nn.transpose(-1, -2)
                    @ u.double().unsqueeze(-1))).squeeze(-1)
        xi = (xi / xi.norm(dim=1, keepdim=True).clamp_min(1e-6)
              ).to(torch.float32)

        # per-joint velocity budget
        head = (self.qd_limit - qdot_hold) / xi.clamp_min(1e-9)
        room = (self.qd_limit + qdot_hold) / (-xi).clamp_min(1e-9)
        alpha = torch.where(xi >= 0, head, room).amin(dim=1
                                                      ).clamp_min(0.0)
        # torque-margin governor: the force layer inside the action
        # space -- slow down as any joint approaches its torque budget
        W6 = self._wrench()
        tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
        margin = (1.0 - (tau.abs() / self._tau_max()).amax(dim=1)
                  ).clamp(0.0, 1.0)
        alpha = alpha * (margin / cfg.torque_governor).clamp(0.1, 1.0)

        qdot = qdot_hold + (rho * alpha).unsqueeze(1) * xi
        q_new = (self.q + cfg.dt * qdot).clamp(self.lo, self.hi)

        # progress update: tangential component of the realized twist
        p2, R2, J2, _ = self.kin.tcp_fk_jac(q_new)
        d6 = torch.cat([p2 - p, pose_error(p, R, p2, R2)[:, 3:]],
                       dim=1)
        V = self._tangent()
        ds = ((d6 * V).sum(dim=1)
              / (V * V).sum(dim=1).clamp_min(1e-12))
        # cap the per-step advance: an uncapped sprint jumps ~5
        # waypoints per step, and in the pivot section the reference
        # pose then moves >10 deg in one step -- beyond what the
        # reprojection can follow (the drift-death cluster)
        ds = ds.clamp(-2.0, 2.0)
        s_new = (self.s + ds).clamp(0.0, cfg.n_wp - 1.0)

        # Newton reprojection onto the path pose at s_new (the drag
        # line's post-integration step; without it first-order
        # projection error accumulates and random actions die of
        # drift within a few steps)
        sidx2 = s_new.round().long().clamp(0, cfg.n_wp - 1)
        p_d2, R_d2 = self._ee_pose_at(self.task, self.grasp, sidx2)
        for _ in range(2):
            pr, Rr, Jr, _ = self.kin.tcp_fk_jac(q_new)
            er = pose_error(pr, Rr, p_d2, R_d2)
            q_new = (q_new + (torch.linalg.pinv(Jr)
                              @ er.unsqueeze(-1)).squeeze(-1)
                     .clamp(-0.03, 0.03)).clamp(self.lo, self.hi)
        p2, R2, J2, _ = self.kin.tcp_fk_jac(q_new)

        # deaths
        drift = pose_error(p2, R2, p_d2, R_d2).norm(dim=1)
        tau2 = (J2.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
        died_tau = (tau2.abs() > self._tau_max()).any(dim=1)
        died_drift = drift > cfg.drift_eps
        q_bar = (2 * (q_new - self.lo) / (self.hi - self.lo) - 1)
        died_jl = q_bar.abs().amax(dim=1) > 0.999
        died = (died_tau | died_drift | died_jl) & active

        # SUCCESS DOES NOT TERMINATE (drag-line semantics: the shared
        # eval loop guards with ~done_persistent, so a terminate-on-
        # success env reports 0 forever). The bonus is paid once via
        # a latch; the state-level flag stays up for the metric.
        success = (s_new >= cfg.n_wp - 1.5) & active & ~died
        newly = success & ~self.succ_latch
        self.succ_latch |= success
        prog_r = (s_new - self.s) / (cfg.n_wp - 1)
        reward = prog_r * 20.0 + newly.float() * cfg.success_reward
        reward = torch.where(died, torch.full_like(reward, 0.0),
                             reward)

        self.q = torch.where(active.unsqueeze(1), q_new, self.q)
        self.s = torch.where(active, s_new, self.s)
        self.steps += 1
        trunc = (self.steps >= cfg.max_steps) & active
        term = died
        self.done_persistent |= (term | trunc)
        self.a_prev = actions

        info = dict(success=success,
                    died_jl=died_jl & active,
                    died_coll=torch.zeros_like(died),
                    died_ws=died_tau & active,
                    died_drift=died_drift & active)
        obs_pre = self._obs()
        info['terminal_obs'] = obs_pre       # obs BEFORE any reset
        if auto_reset:
            self._reset_envs(self.done_persistent.clone())
            self.done_persistent[:] = False
            obs = self._obs()
        else:
            obs = obs_pre
        return obs, reward / cfg.success_reward, term, trunc, info

    def _object_xy(self, p=None, R=None):
        sidx = self.s.long().clamp(0, self.cfg.n_wp - 1)
        return torch.stack([self.b_meta[self.task, 0],
                            self.b_yc[self.task, sidx]], dim=1)

    def _frames(self, q):
        p, R, J, _ = self.kin.tcp_fk_jac(q)
        return p, R, J, R[:, :, 2]
