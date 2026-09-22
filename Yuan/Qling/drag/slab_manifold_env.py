"""Constrained-action-space RL on the CONTACT MANIFOLD: the only
physical prior is that the object keeps contact with the environment.

Compared with slab_path_env (prescribed contact path), the constraint
rows come from the manifold instead of a curve:

  MANIFOLD   the object pose (y, z, phi) lives on z = Z(y, phi), the
             support height (bar_manifold.py). Its tangent space is
             spanned by two hand twists V_y, V_phi; the constraint
             rows are A = N^T J with N the 4-D complement. Null space
             3-D: two object degrees of freedom on the manifold plus
             the arm's self-motion. When to pivot, how steep, whether
             to slide -- nothing is prescribed.
  STATICS    the hand applies a pure force (no moment). The minimum
             hand force that balances weight and contact forces is
             closed form (bar_manifold.hand_force); it depends on the
             motion direction (kinetic friction) and turns into joint
             torques through J^T. Torque over budget, or no admissible
             force at all, ends the episode. A Robotiq 2F-85 (0.9 kg,
             TCP 0.15 m from the flange) is part of the chain and its
             weight part of the load.
  SCENARIOS  'unload': table -> descent -> lower level, object starts
                       flat on the table; goal 'flat' (settled on the
                       lower level) or 'lean' (lower end touching the
                       lower level while resting on the table edge --
                       Nakatsuru et al. task 2).
             'load':   floor -> step up -> table, the object starts
                       LEANING on the table edge, goal flat on top.
             'flip':   flat table with a near and a far edge; the
                       object is flipped over about its far edge
                       (Nakatsuru et al. task 1); progress = tilt.
  GRASPS     'side': a bar pinched across its width from above at a
                     fraction of its half-length (7 candidates);
             'edge': a plate pinched at its trailing edge across the
                     thickness, candidates = gripper pitch angles.
  SELECTION  critic-in-the-loop over (grasp x IK branch).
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

from . import bar_manifold as bm                      # noqa: E402
from .force_model import G                            # noqa: E402
from .torque_corridor import TAU_RATED, pose_error    # noqa: E402
from .slab_path_env import damped_pinv_rows           # noqa: E402


@dataclass
class SlabManifoldConfig:
    n_envs: int = 512
    device: str = 'cuda'
    seed: int = 0
    dt: float = 0.05
    max_steps: int = 400
    n_bank: int = 2048
    # scenario
    scenario: str = 'unload'         # unload | load | flip
    goal: str = 'flat'               # flat | lean
    progress: str = 'y'              # y | phi
    grasp: str = 'side'              # side | edge
    # terrain
    y_edge: float = 0.45             # far edge
    table_z: float = 0.0             # table-top level (arm base = 0)
    table_len: float = 0.0           # >0 adds a near edge (plateau)
    near_h: float = 0.5              # depth beyond the near edge
    deep_drop: float = 0.5           # flip: depth beyond the far edge
    overhang: float = 0.06           # plate start: rear overhang
    base_h: float = 0.15             # load: arm base above the floor
    h_lo: float = 0.25               # load: table height range
    h_hi: float = 0.32
    run_load: float = 0.01
    phi0_lo_deg: float = 40.0        # load: leaning start tilt
    phi0_hi_deg: float = 55.0
    # task randomization
    drop_lo: float = 0.08
    drop_hi: float = 0.20
    mass_lo: float = 6.0
    mass_hi: float = 16.0
    tau_lo: float = 0.6
    tau_hi: float = 0.9
    # object / gripper
    bar_w: float = 0.07
    bar_hz: float = 0.05
    density: float = 7800.0
    hl_lo: float = 0.08
    hl_hi: float = 0.25
    grip_depth: float = 0.03         # side grasp: fingertips below top
    edge_pad: float = 0.015          # edge grasp: pinch depth
    plate_w: float = 0.20            # edge grasp: plate width (x)
    side_overhang: float = 0.0       # >0: table narrower than the plate
    x0_lo: float = -0.15             # object centre-line x range
    x0_hi: float = 0.15
    edge_tilts_deg: tuple = (-45.0, -30.0, -15.0, 0.0, 15.0)
    tcp_offset: float = 0.15
    grip_mass: float = 0.9
    mu: float = 0.3
    phi_lo_deg: float = -85.0        # admissible tilt range
    phi_hi_deg: float = 85.0
    clearance: float = 0.02
    # candidates
    k_branch: int = 2
    eps_cand: float = 0.0
    # control
    lambda_0: float = 0.05
    sigma_thr: float = 0.05
    k_hold: float = 8.0
    drift_eps: float = 0.02
    torque_governor: float = 0.15
    # reward
    success_reward: float = 5.0
    settle_deg: float = 3.0
    # exploring starts
    start_mode: str = 'wp0'
    p_mid: float = 0.5
    n_mid: int = 8
    mid_force_cap: float = 1.0
    mid_phi_lo_deg: float = -76.0
    mid_phi_hi_deg: float = 10.0
    goal_eps: float = 0.02


GRASP_FRAC = (-0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3)
ACT_DIM = 8
N_ROWS = 4
SCAN_OFFS = (-0.10, 0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
# meta columns
(X0, DROP, MASS, TAU, Y0, Y1, HL_, Z0, RUN_, PHI0, YN, HN, RUNN, YE,
 XL, XH) = range(16)
TERR_COLS = [DROP, Z0, RUN_, YN, HN, RUNN, YE]


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


class SlabManifoldEnv:
    OBS_DIM = 47

    def __init__(self, cfg: SlabManifoldConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        dev = self.device
        self.kin = BatchedChainKinematics('xarm7', device=cfg.device,
                                          dtype=torch.float32,
                                          tcp_offset=cfg.tcp_offset)
        self.mf = bm.BarManifold(cfg.bar_hz, dev)
        self.n = 7
        self.n_envs = cfg.n_envs
        self.obs_dim = self.OBS_DIM
        self.act_dim = ACT_DIM
        self.gen = torch.Generator(device='cpu').manual_seed(cfg.seed)
        self.lo = self.kin.lmt_lo.to(dev)
        self.hi = self.kin.lmt_up.to(dev)
        self.qd_limit = torch.full((self.n,), 3.14, device=dev) * 0.5
        self.value_fn = None
        self.phi_lo = math.radians(cfg.phi_lo_deg)
        self.phi_hi = math.radians(cfg.phi_hi_deg)
        self._grasp_frames()
        self._build_bank()
        B = cfg.n_envs
        self.q = torch.zeros((B, self.n), device=dev)
        self.y = torch.zeros(B, device=dev)
        self.phi = torch.zeros(B, device=dev)
        self.z = torch.zeros(B, device=dev)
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
    def _grasp_frames(self):
        """Gripper rotations in the object frame, one per candidate."""
        cfg = self.cfg
        if cfg.grasp == 'edge':
            # plate pinched near its trailing corner from the SIDE: the
            # gripper approaches along -X (object width axis), closes
            # across the thickness (x_g = Z object); candidates roll
            # the wrist about the approach axis. Approaching along the
            # width keeps the gripper body beside the plate, so reach
            # does not grow with the tilt (an approach from behind
            # puts the flange 0.15 m beyond the edge at 180 deg).
            # z_g = +X (from beside the plate toward its centre-line),
            # x_g = Z (closing across the thickness), y_g = -Y
            R_side = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]],
                              dtype=float)
            Rs = [_rx(math.radians(t)) @ R_side for t in cfg.edge_tilts_deg]
        else:
            Rs = [np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]],
                           dtype=float)] * len(GRASP_FRAC)
        self.n_g = len(Rs)
        self.g_R = torch.tensor(np.stack(Rs), dtype=torch.float32,
                                device=self.device)

    def _build_bank(self):
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed + 977)
        NB = cfg.n_bank
        meta = np.zeros((NB, 16))
        HZ = cfg.bar_hz
        for i in range(NB):
            mass = rng.uniform(cfg.mass_lo, cfg.mass_hi)
            tau = rng.uniform(cfg.tau_lo, cfg.tau_hi)
            x0 = rng.uniform(cfg.x0_lo, cfg.x0_hi)
            # table extent across x (finite only with a side overhang)
            if cfg.side_overhang > 0:
                x_lo = x0 - cfg.plate_w / 2 + cfg.side_overhang
                x_hi = x0 + cfg.plate_w / 2 - cfg.side_overhang
            else:
                x_lo, x_hi = -10.0, 10.0
            HL = float(np.clip(mass / (cfg.density * cfg.bar_w
                                       * 2 * cfg.bar_hz) / 2,
                               cfg.hl_lo, cfg.hl_hi))
            ye = cfg.y_edge
            y_n = ye - cfg.table_len if cfg.table_len > 0 else -10.0
            H_n = cfg.near_h if cfg.table_len > 0 else 0.0
            run_n = 0.01
            if cfg.scenario == 'load':
                H = rng.uniform(cfg.h_lo, cfg.h_hi)
                drop, z0, run = -H, -cfg.base_h, cfg.run_load
                yv = ye + run
                p_lo = max(math.radians(cfg.phi0_lo_deg),
                           math.asin(min(1.0, H / (2 * HL - 0.05))))
                phi0 = rng.uniform(p_lo, max(p_lo + 1e-3,
                                             math.radians(cfg.phi0_hi_deg)))
                yc = yv - H / math.tan(phi0)
                y0 = yc + HL * math.cos(phi0) - HZ * math.sin(phi0)
                y1 = yv + HL + rng.uniform(0.02, 0.05)
            elif cfg.scenario == 'flip':
                drop, z0, run, phi0 = cfg.deep_drop, cfg.table_z, 0.01, 0.0
                y_p = ye - HL - 0.02                 # pivot: front edge
                y0 = y_p - HL
                y1 = y_p + HL
            else:                                    # unload
                drop = rng.uniform(cfg.drop_lo, cfg.drop_hi)
                z0, run, phi0 = cfg.table_z, bm.RUN, 0.0
                if cfg.table_len > 0:                # plate: overhang
                    y0 = y_n - cfg.overhang + HL
                else:
                    y0 = ye - HL - rng.uniform(0.10, 0.20)
                if cfg.goal == 'lean':
                    y1 = ye + HL * 0.5
                else:
                    y1 = ye + run + HL + rng.uniform(0.03, 0.08)
            meta[i] = (x0, drop, mass, tau, y0, y1, HL, z0, run, phi0,
                       y_n, H_n, run_n, ye, x_lo, x_hi)
        dev = self.device
        self.b_meta = torch.tensor(meta, dtype=torch.float32,
                                   device=dev)
        # grasp points in the object frame (NB, G, 3)
        HLt = self.b_meta[:, HL_]
        if cfg.grasp == 'edge':
            sg = (-HLt + cfg.edge_pad).unsqueeze(1).expand(NB, self.n_g)
            zg = torch.zeros_like(sg)
            xg = torch.full_like(sg, -(cfg.plate_w / 2 - cfg.edge_pad))
        else:
            fr = torch.tensor(GRASP_FRAC, device=dev)
            sg = HLt.unsqueeze(1) * fr.unsqueeze(0)
            zg = torch.full_like(sg, HZ - cfg.grip_depth)
            xg = torch.zeros_like(sg)
        self.b_gp = torch.stack([xg, sg, zg], dim=-1)
        self._seed_branches()

    def _terr(self, task):
        return self.b_meta[task][:, TERR_COLS]

    def _gp(self, task, grasp):
        gp = self.b_gp[task, grasp]
        return gp[:, 1], gp[:, 2]

    def _ee_pose(self, task, grasp, y, phi):
        """Hand pose for bank task / grasp at object pose (y, phi)."""
        HL = self.b_meta[task, HL_]
        sg, zg = self._gp(task, grasp)
        g2, Zs = self.mf.grasp_world(y, phi, HL, self._terr(task), sg, zg)
        xg = self.b_gp[task, grasp][:, 0]
        p = torch.stack([self.b_meta[task, X0] + xg, g2[:, 0], g2[:, 1]], 1)
        c, s = torch.cos(phi), torch.sin(phi)
        B = y.shape[0]
        R_o = torch.zeros((B, 3, 3), device=self.device)
        R_o[:, 0, 0] = 1.0
        R_o[:, 1, 1], R_o[:, 1, 2] = c, -s
        R_o[:, 2, 1], R_o[:, 2, 2] = s, c
        return p, R_o @ self.g_R[grasp], Zs

    def _ik(self, p_d, R_d, iters=100):
        B = p_d.shape[0]
        q = self.lo + (self.hi - self.lo) * torch.rand((B, self.n),
                                                       device=self.device)
        for _ in range(iters):
            p, R, J, _ = self.kin.tcp_fk_jac(q)
            e = pose_error(p, R, p_d, R_d)
            q = (q + (torch.linalg.pinv(J) @ e.unsqueeze(-1)
                      ).squeeze(-1).clamp(-0.2, 0.2)).clamp(self.lo, self.hi)
        p, R, J, _ = self.kin.tcp_fk_jac(q)
        ok = pose_error(p, R, p_d, R_d).norm(dim=1) < 1e-3
        return q, ok, J

    def _seed_branches(self, restarts=40):
        cfg = self.cfg
        NB, Gn, K = cfg.n_bank, self.n_g, cfg.k_branch
        dev = self.device
        task = torch.arange(NB, device=dev).repeat_interleave(Gn)
        grasp = torch.arange(Gn, device=dev).repeat(NB)
        p_d, R_d, _ = self._ee_pose(task, grasp, self.b_meta[task, Y0],
                                    self.b_meta[task, PHI0])
        B = NB * Gn
        sols = torch.full((B, K, self.n), float('nan'), device=dev)
        cnt = torch.zeros(B, dtype=torch.long, device=dev)
        for r in range(restarts):
            q, ok, _ = self._ik(p_d, R_d)
            ok &= self._clearance_ok(q, self._terr(task), self._xr(task))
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
        self.b_q0 = sols.view(NB, Gn, K, self.n)
        self.b_q0_ok = (cnt > 0).view(NB, Gn)
        print(f'[manifold] start candidates: {float(self.b_q0_ok.float().mean()):.2f} '
              f'of (task, grasp) pairs reachable; tasks with any: '
              f'{float(self.b_q0_ok.any(1).float().mean()):.2f}')
        if cfg.start_mode == 'mixed':
            self._seed_mid_states()

    def _seed_mid_states(self, restarts=20):
        """Random holdable manifold states per task (exploring starts):
        (y, phi, grasp) with rest force <= mid_force_cap x mg and an
        IK solution clearing the terrain within the torque budget."""
        cfg = self.cfg
        NB, M = cfg.n_bank, cfg.n_mid
        dev = self.device
        gen = torch.Generator(device='cpu').manual_seed(cfg.seed + 4242)
        task = torch.arange(NB, device=dev).repeat_interleave(M)
        B = NB * M
        y0, y1 = self.b_meta[task, Y0], self.b_meta[task, Y1]
        u = torch.rand((B, 3), generator=gen).to(dev)
        y = torch.minimum(y0, y1) + u[:, 0] * (y1 - y0).abs()
        lo, hi = math.radians(cfg.mid_phi_lo_deg), math.radians(cfg.mid_phi_hi_deg)
        phi = lo + u[:, 1] * (hi - lo)
        grasp = (u[:, 2] * self.n_g).long().clamp(0, self.n_g - 1)
        m = self.b_meta[task, MASS]
        F, feas, _, _, _, _, _ = self._statics(
            task, grasp, y, phi, torch.zeros((B, 2), device=dev))
        ok_stat = feas & (F.norm(dim=1) <= cfg.mid_force_cap * m * G)
        p_d, R_d, _ = self._ee_pose(task, grasp, y, phi)
        sols = torch.full((B, self.n), float('nan'), device=dev)
        found = torch.zeros(B, dtype=torch.bool, device=dev)
        W6 = self._arm_wrench(F)
        for r in range(restarts):
            q, ok, J = self._ik(p_d, R_d)
            ok &= self._clearance_ok(q, self._terr(task), self._xr(task)) & ok_stat
            tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
            ok &= (tau.abs() <= self._tau_max(task)).all(dim=1)
            new = ok & ~found
            sols[new] = q[new]
            found |= new
            if bool(found.all()):
                break
        self.b_mid_q = sols.view(NB, M, self.n)
        self.b_mid_y = y.view(NB, M)
        self.b_mid_phi = phi.view(NB, M)
        self.b_mid_g = grasp.view(NB, M)
        self.b_mid_ok = found.view(NB, M)
        frac = float(found.float().mean())
        print(f'[manifold] exploring starts: {frac:.2f} of {B} sampled '
              f'states holdable+reachable; tilt range '
              f'{math.degrees(float(phi[found].min())):.0f}..'
              f'{math.degrees(float(phi[found].max())):.0f} deg')

    # ------------------------------------------------------- mechanics
    def set_value_fn(self, fn):
        self.value_fn = fn

    def _clearance_ok(self, q, terr, xr=None):
        """Link origins 2..7 and the gripper's mid-point stay above the
        terrain by cfg.clearance. Beside the table (outside its x
        extent xr = (B,2)) the ground is the deep floor."""
        T = self.kin.link_transforms(q)
        P = T[:, 2:, :3, 3]                                   # (B,6,3)
        g_mid = T[:, 7, :3, 3] + 0.075 * T[:, 7, :3, 2]       # (B,3)
        P = torch.cat([P, g_mid.unsqueeze(1)], dim=1)
        h = bm.terrain_h(P[..., 1], terr.unsqueeze(1))
        if xr is not None:
            beside = (P[..., 0] < xr[:, 0:1]) | (P[..., 0] > xr[:, 1:2])
            h = torch.where(beside, terr[:, 1:2] - 0.5, h)
        return ((P[..., 2] - h) > self.cfg.clearance).all(dim=1)

    def _xr(self, task):
        return self.b_meta[task][:, [XL, XH]]

    def _tau_max(self, task):
        return (TAU_RATED.to(self.device).unsqueeze(0)
                * self.b_meta[task, TAU].unsqueeze(1))

    def _statics(self, task, grasp, y, phi, v_t):
        """Hand force (B,2) on the object, feasibility, contacts."""
        HL = self.b_meta[task, HL_]
        terr = self._terr(task)
        m = self.b_meta[task, MASS]
        cpts, nrms, nc, Zs = self.mf.contacts(y, phi, HL, terr)
        ctr = torch.stack([y, Zs], 1)
        sg, zg = self._gp(task, grasp)
        g2, _ = self.mf.grasp_world(y, phi, HL, terr, sg, zg)
        W = torch.stack([torch.zeros_like(m), -m * G], 1)
        F, feas, N = bm.hand_force(ctr, g2, cpts, nrms, nc, W,
                                   self.cfg.mu, v_t)
        return F, feas, cpts, nrms, nc, Zs, ctr

    def _arm_wrench(self, F):
        B = F.shape[0]
        W6 = torch.zeros((B, 6), device=self.device)
        W6[:, 1] = F[:, 0]
        W6[:, 2] = F[:, 1] + self.cfg.grip_mass * G
        return W6

    def _contact_vel(self, task, y, phi, cpts, Zs, dy, dphi):
        HL = self.b_meta[task, HL_]
        terr = self._terr(task)
        eps = 1e-3
        Zp = self.mf.support(y + eps, phi, HL, terr)[0]
        Zm = self.mf.support(y - eps, phi, HL, terr)[0]
        Zpp = self.mf.support(y, phi + eps, HL, terr)[0]
        Zpm = self.mf.support(y, phi - eps, HL, terr)[0]
        vz = ((Zp - Zm) / (2 * eps)) * dy + ((Zpp - Zpm) / (2 * eps)) * dphi
        rel = cpts - torch.stack([y, Zs], 1).unsqueeze(1)
        vy_c = dy.unsqueeze(1) - dphi.unsqueeze(1) * rel[..., 1]
        vz_c = vz.unsqueeze(1) + dphi.unsqueeze(1) * rel[..., 0]
        return torch.stack([vy_c, vz_c], dim=-1)

    def _rows(self, J, task, grasp, y, phi):
        HL = self.b_meta[task, HL_]
        sg, zg = self._gp(task, grasp)
        Vy, Vphi = self.mf.tangents(y, phi, HL, self._terr(task), sg, zg)
        T2 = torch.stack([Vy, Vphi], dim=1)
        _, _, Vh = torch.linalg.svd(T2, full_matrices=True)
        Nc = Vh[:, 2:, :]
        return Nc @ J, Nc, Vy, Vphi

    def _twist_to_rates(self, d6, phi, sg, zg):
        dphi = d6[:, 3]
        c, s = torch.cos(phi), torch.sin(phi)
        dy = d6[:, 1] + (sg * s + zg * c) * dphi
        return dy, dphi

    def _success(self, task, y, phi, Zs, nc):
        cfg = self.cfg
        band = math.radians(cfg.settle_deg)
        if cfg.scenario == 'flip':
            # flipped over in either direction (positive tilt raises the
            # front; carrying the rear over the front edge runs 0 -> -pi)
            return (phi.abs() - math.pi).abs() < band
        if cfg.goal == 'lean':
            HL = self.b_meta[task, HL_]
            z_low = self.b_meta[task, Z0] - self.b_meta[task, DROP]
            z_front = Zs + HL * torch.sin(phi) - cfg.bar_hz * torch.cos(phi)
            return (z_front <= z_low + 0.005) & (nc == 2) \
                & (phi < -math.radians(15.0))
        return (phi.abs() < band) & (y >= self.b_meta[task, Y1])

    def _obs(self, idx=None):
        if idx is None:
            q, y, phi, task, grasp, a_prev = (
                self.q, self.y, self.phi, self.task, self.grasp,
                self.a_prev)
        else:
            q, y, phi, task, grasp, a_prev = (
                self.q[idx], self.y[idx], self.phi[idx], self.task[idx],
                self.grasp[idx], self.a_prev[idx])
        B = q.shape[0]
        q_bar = (2 * (q - self.lo) / (self.hi - self.lo) - 1)
        p, R, J, _ = self.kin.tcp_fk_jac(q)
        v0 = torch.zeros((B, 2), device=self.device)
        F, feas, cpts, nrms, nc, Zs, ctr = self._statics(
            task, grasp, y, phi, v0)
        W6 = self._arm_wrench(F)
        tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
        ratio = (tau.abs() / self._tau_max(task)).clamp(max=2.0)
        ratio = torch.where(feas.unsqueeze(1), ratio,
                            torch.full_like(ratio, 2.0))
        meta = self.b_meta[task]
        m, drop, HL = meta[:, MASS], meta[:, DROP], meta[:, HL_]
        terr = self._terr(task)
        mg = (m * G).unsqueeze(1)
        ys = y.unsqueeze(1) + torch.tensor(SCAN_OFFS, device=self.device
                                           ).unsqueeze(0)
        scan = (bm.terrain_h(ys, terr.unsqueeze(1)) - Zs.unsqueeze(1)
                ) / 0.2
        rel_c = (cpts[..., 0] - y.unsqueeze(1)) / HL.unsqueeze(1)
        y_goal = meta[:, Y1]
        L0 = (y_goal - meta[:, Y0]).abs().clamp_min(0.05)
        far_lvl = meta[:, Z0] - drop
        return torch.cat([
            q_bar, q_bar * q_bar,                            # 14
            ratio,                                           # 7
            ((y - meta[:, YE]) / 0.3).unsqueeze(1),          # 4
            torch.sin(phi).unsqueeze(1), torch.cos(phi).unsqueeze(1),
            ((Zs - far_lvl) / 0.2).unsqueeze(1),
            (nc == 2).float().unsqueeze(1), rel_c, nrms[..., 0],  # 5
            F / mg,                                          # 2
            scan,                                            # 7
            ((m - 12.0) / 6.0).unsqueeze(1), meta[:, TAU:TAU + 1],  # 4
            (drop / 0.2).unsqueeze(1), (HL / 0.25).unsqueeze(1),
            (grasp.float() / max(1, self.n_g - 1)).unsqueeze(1),  # 1
            ((y_goal - y) / L0).unsqueeze(1),                # 1
            (1 - q_bar.abs()).amin(dim=1, keepdim=True),     # 2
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
        self.y[rows] = self.b_meta[task, Y0]
        self.phi[rows] = self.b_meta[task, PHI0]
        self.steps[rows] = 0
        self.a_prev[rows] = 0.0
        self.done_persistent[rows] = False
        self.succ_latch[rows] = False
        self.L0[rows] = (self.b_meta[task, Y1]
                         - self.b_meta[task, Y0]).abs().clamp_min(0.05)
        self.goal_xy[rows] = torch.stack(
            [self.b_meta[task, X0], self.b_meta[task, Y1]], dim=1)
        Gn, K = self.n_g, self.cfg.k_branch
        cand_q = self.b_q0[task]
        valid = ~torch.isnan(cand_q[..., 0])
        if self.value_fn is not None:
            save_q = self.q.clone()
            save_g = self.grasp.clone()
            vals = torch.full((n, Gn, K), -1e9, device=dev)
            for g in range(Gn):
                for k in range(K):
                    v_ok = valid[:, g, k]
                    if not bool(v_ok.any()):
                        continue
                    r_sel = rows[v_ok]
                    self.q[r_sel] = cand_q[v_ok, g, k]
                    self.grasp[r_sel] = g
                    vals[v_ok, g, k] = self.value_fn(self._obs(r_sel))
            self.q = save_q
            self.grasp = save_g
            flat = vals.view(n, Gn * K)
            if self.cfg.eps_cand > 0.0:
                explore = (torch.rand((n,), generator=self.gen)
                           < self.cfg.eps_cand).to(dev)
                rnd = torch.rand((n, Gn * K), generator=self.gen).to(dev)
                rnd[~valid.view(n, Gn * K)] = -1e9
                flat = torch.where(explore.unsqueeze(1), rnd, flat)
        else:
            flat = torch.rand((n, Gn * K), generator=self.gen).to(dev)
            flat[~valid.view(n, Gn * K)] = -1e9
        pick = flat.argmax(dim=1)
        g_pick = pick // K
        k_pick = pick % K
        ar = torch.arange(n, device=dev)
        self.q[rows] = torch.nan_to_num(cand_q[ar, g_pick, k_pick], nan=0.0)
        self.grasp[rows] = g_pick
        if self.cfg.start_mode == 'mixed':
            use = (torch.rand((n,), generator=self.gen)
                   < self.cfg.p_mid).to(dev)
            j = (torch.rand((n,), generator=self.gen).to(dev)
                 * self.cfg.n_mid).long().clamp(0, self.cfg.n_mid - 1)
            ok = self.b_mid_ok[task, j] & use
            if bool(ok.any()):
                r_ok = rows[ok]
                t_ok, j_ok = task[ok], j[ok]
                self.q[r_ok] = self.b_mid_q[t_ok, j_ok]
                self.y[r_ok] = self.b_mid_y[t_ok, j_ok]
                self.phi[r_ok] = self.b_mid_phi[t_ok, j_ok]
                self.grasp[r_ok] = self.b_mid_g[t_ok, j_ok]
        self.z[rows] = self._ee_pose(task, self.grasp[rows], self.y[rows],
                                     self.phi[rows])[2]

    # ----------------------------------------------------------- step
    def step(self, actions, auto_reset=True):
        cfg = self.cfg
        actions = actions.clamp(-1, 1).to(self.device)
        u = actions[:, :7]
        rho = 0.5 * (actions[:, 7] + 1.0)
        active = ~self.done_persistent
        task, grasp = self.task, self.grasp
        sg, zg = self._gp(task, grasp)
        y, phi = self.y, self.phi
        HL = self.b_meta[task, HL_]
        terr = self._terr(task)

        p, R, J, _ = self.kin.tcp_fk_jac(self.q)
        A, Nc, Vy, Vphi = self._rows(J, task, grasp, y, phi)
        A_pinv = damped_pinv_rows(A, cfg.lambda_0, cfg.sigma_thr)

        p_d, R_d, _ = self._ee_pose(task, grasp, y, phi)
        e6 = pose_error(p, R, p_d, R_d)
        e_c = (Nc @ e6.unsqueeze(-1)).squeeze(-1)
        qdot_hold = (A_pinv @ (cfg.k_hold * e_c).unsqueeze(-1)
                     ).squeeze(-1)

        _, _, Vh = torch.linalg.svd(A.double(), full_matrices=True)
        Nn = Vh.transpose(-1, -2)[..., N_ROWS:]
        xi = (Nn @ (Nn.transpose(-1, -2)
                    @ u.double().unsqueeze(-1))).squeeze(-1)
        xi = (xi / xi.norm(dim=1, keepdim=True).clamp_min(1e-6)
              ).to(torch.float32)

        head = (self.qd_limit - qdot_hold) / xi.clamp_min(1e-9)
        room = (self.qd_limit + qdot_hold) / (-xi).clamp_min(1e-9)
        alpha = torch.where(xi >= 0, head, room).amin(dim=1
                                                      ).clamp_min(0.0)

        d6 = (J @ xi.unsqueeze(-1)).squeeze(-1)
        dy_p, dphi_p = self._twist_to_rates(d6, phi, sg, zg)
        cpts, nrms, nc, Zs = self.mf.contacts(y, phi, HL, terr)
        vc = self._contact_vel(task, y, phi, cpts, Zs, dy_p, dphi_p)
        t_dir = torch.stack([nrms[..., 1], -nrms[..., 0]], -1)
        # contact slip relative to the hand speed (scale-free); a
        # zero-throttle command leaves every contact at rest
        v_hand = d6[:, :3].norm(dim=1, keepdim=True).clamp_min(1e-6)
        v_t = (vc * t_dir).sum(-1) / v_hand * (rho > 0.05).float().unsqueeze(1)
        F, feas, _, _, _, _, _ = self._statics(task, grasp, y, phi, v_t)
        W6 = self._arm_wrench(F)
        tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
        margin = (1.0 - (tau.abs() / self._tau_max(task)).amax(dim=1)
                  ).clamp(0.0, 1.0)
        alpha = alpha * (margin / cfg.torque_governor).clamp(0.1, 1.0)

        qdot = qdot_hold + (rho * alpha).unsqueeze(1) * xi
        q_new = (self.q + cfg.dt * qdot).clamp(self.lo, self.hi)

        p2, R2, J2, _ = self.kin.tcp_fk_jac(q_new)
        d6r = torch.cat([p2 - p, pose_error(p, R, p2, R2)[:, 3:]], 1)
        dy, dphi = self._twist_to_rates(d6r, phi, sg, zg)
        y_new = y + dy
        phi_raw = phi + dphi
        phi_new = phi_raw.clamp(self.phi_lo, self.phi_hi)
        out_of_range = (phi_raw < self.phi_lo) | (phi_raw > self.phi_hi)

        p_d2, R_d2, Zs2 = self._ee_pose(task, grasp, y_new, phi_new)
        for _ in range(2):
            pr, Rr, Jr, _ = self.kin.tcp_fk_jac(q_new)
            er = pose_error(pr, Rr, p_d2, R_d2)
            q_new = (q_new + (torch.linalg.pinv(Jr)
                              @ er.unsqueeze(-1)).squeeze(-1)
                     .clamp(-0.03, 0.03)).clamp(self.lo, self.hi)
        p2, R2, J2, _ = self.kin.tcp_fk_jac(q_new)

        drift = pose_error(p2, R2, p_d2, R_d2).norm(dim=1)
        cpts2, nrms2, nc2, _ = self.mf.contacts(y_new, phi_new, HL, terr)
        vc2 = self._contact_vel(task, y_new, phi_new, cpts2, Zs2, dy, dphi)
        t2 = torch.stack([nrms2[..., 1], -nrms2[..., 0]], -1)
        v_hand2 = (p2 - p).norm(dim=1, keepdim=True).clamp_min(1e-6)
        F2, feas2, _, _, _, _, _ = self._statics(
            task, grasp, y_new, phi_new, (vc2 * t2).sum(-1) / v_hand2)
        tau2 = (J2.transpose(-1, -2) @ self._arm_wrench(F2).unsqueeze(-1)
                ).squeeze(-1)
        died_tau = (tau2.abs() > self._tau_max(task)).any(dim=1) | ~feas2
        died_drift = drift > cfg.drift_eps
        q_bar = (2 * (q_new - self.lo) / (self.hi - self.lo) - 1)
        died_jl = q_bar.abs().amax(dim=1) > 0.999
        died_coll = ~self._clearance_ok(q_new, terr, self._xr(task)) \
            | out_of_range
        died = (died_tau | died_drift | died_jl | died_coll) & active

        success = self._success(task, y_new, phi_new, Zs2, nc2) \
            & active & ~died
        newly = success & ~self.succ_latch
        self.succ_latch |= success
        if cfg.progress == 'phi':
            prog_r = (phi_new.abs() - phi.abs()) / math.pi
        else:
            prog_r = dy / self.L0
        reward = prog_r * 20.0 + newly.float() * cfg.success_reward
        reward = torch.where(died, torch.zeros_like(reward), reward)

        self.q = torch.where(active.unsqueeze(1), q_new, self.q)
        self.y = torch.where(active, y_new, self.y)
        self.phi = torch.where(active, phi_new, self.phi)
        self.z = torch.where(active, Zs2, self.z)
        self.steps += 1
        trunc = (self.steps >= cfg.max_steps) & active
        term = died
        self.done_persistent |= (term | trunc)
        self.a_prev = actions

        info = dict(success=success,
                    died_jl=died_jl & active,
                    died_coll=died_coll & active,
                    died_ws=died_tau & active,
                    died_drift=died_drift & active)
        obs_pre = self._obs()
        info['terminal_obs'] = obs_pre
        if auto_reset:
            self._reset_envs(self.done_persistent.clone())
            self.done_persistent[:] = False
            obs = self._obs()
        else:
            obs = obs_pre
        return obs, reward / cfg.success_reward, term, trunc, info

    def _object_xy(self, p=None, R=None):
        return torch.stack([self.b_meta[self.task, X0], self.y], dim=1)

    def _frames(self, q):
        p, R, J, _ = self.kin.tcp_fk_jac(q)
        return p, R, J, R[:, :, 2]
