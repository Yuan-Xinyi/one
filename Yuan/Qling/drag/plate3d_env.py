"""3-D tatami flip on the contact manifold: the plate is a rigid box in
SE(3), pinched on its near short edge by the xArm7 + Robotiq 2F-85 and
free to rotate about the pinch line (hinge); it rests on a finite table
under gravity. The hand applies a force and a capped moment with no
component about the pinch axis; contact forces from the 3-D statics
(plate3d.py) load the joints. No planar assumption: the policy moves
the 7 joints, the plate settles on the terrain, the statics decide
whether the motion is admissible and what it costs.

World frame: arm base at the origin (on the pedestal), z up, table
towards +y. Table top z = table_z over [tx_lo, tx_hi] x [ty_lo, ty_hi],
floor at table_z - drop elsewhere. Plate body axes: x across the
plate (width 2a), y along it (length 2b), z thickness (2c). Start:
flat on the table, long axis along y, near short edge at y = ty_c - b,
pivot long edge at x = 0. Goal: flipped (plate normal pointing down)
and resting on the table.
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

from . import plate3d as P3                            # noqa: E402
from .torque_corridor import TAU_RATED, pose_error    # noqa: E402

G = P3.G


@dataclass
class Plate3DConfig:
    n_envs: int = 512
    device: str = 'cuda'
    seed: int = 0
    dt: float = 0.05
    max_steps: int = 400
    n_bank: int = 2048
    # plate (half extents) and table
    a: float = 0.41                  # half width (across, x)
    b: float = 0.82                  # half length (along, y)
    c: float = 0.015                 # half thickness
    table_z: float = 0.295
    tx_lo: float = -0.90
    tx_hi: float = 0.90
    ty_lo: float = 0.70
    ty_hi: float = 1.44
    drop: float = 0.755
    plate_y0: float = 1.07           # start: plate centre y
    pivot_x: float = 0.0             # start: pivot long edge x (plate spans [pivot_x-2a, pivot_x])
    # task randomization
    mass_lo: float = 2.2
    mass_hi: float = 2.8
    tau_lo: float = 0.6
    tau_hi: float = 0.9
    # hand / contact model
    edge_pad: float = 0.015          # pinch depth from the edge
    grasp_d: tuple = (0.29, 0.37, 0.45, 0.53, 0.61, 0.70, 0.78)  # grasp distance from the pivot edge
    M_max: float = 2.0               # hand moment cap (N m), 0 = pure force; with M_yaw >= 0: roll cap (about the plate's long axis)
    M_yaw: float = -1.0              # >= 0: separate cap about the plate normal (pad friction); the cap is then a box in the plate frame
    M_hinge: float = -1.0            # >= 0 (with hinge_free false): cap about the pinch line (pad pressure shift over the pad depth)
    hinge_free: bool = True          # no hand moment about the pinch line
    max_grasp_slip_deg: float = 0.0  # > 0: plate rotation relative to the wrist per step above this = the grasp slipped -> death
    passive: str = 'ball'            # ball: whole orientation passive (moment-free hand) | hinge: pinch-line only
    rest_iters: int = 8              # rest-search iterations per step (ball, warm start)
    rest_iters_seed: int = 30        # ... when seeding states (cold start)
    rest_step_deg: float = 0.3       # initial rotation step per env step (grows to rest_step_max_deg)
    rest_step_max_deg: float = 2.0
    rest_step_seed_deg: float = 4.0
    rest_nrand: int = 14             # random directions per iteration (plus the 26-lattice)
    slide_model: str = 'auto'        # ball mode: 'none' = friction bounded by mu N, direction free (no kinetic rays)
    mu: float = 0.3
    tcp_offset: float = 0.15
    grip_mass: float = 0.9
    slide_ratio: float = 0.25        # relative slip speed: sticking below
    slide_full: float = 1.0          # fully kinetic above
    contact_tol: float = 3e-3
    clearance: float = 0.06
    # real xArm7 constraints (UFACTORY spec page): J2 -117..116 deg; the arm's links must not
    # pass through the plate; the plate may not jump between equilibria (a fall is not quasi-static)
    j2_range_deg: tuple = (-117.0, 116.0)
    arm_collision: bool = True       # capsule model of base column, links and gripper body vs the plate box
    arm_clearance: float = 0.01      # required gap between link capsules and the plate surface [m]
    max_step_rot_deg: float = 15.0   # plate rotation per step above this = a fall -> death (0 = off)
    max_step_slip_deg: float = 8.0   # plate rotation exceeding the wrist's own rotation by more than this per step = a fall (0 = off)
    # candidates
    k_branch: int = 2
    ik_restarts: int = 40
    branch_sep: float = 0.15
    eps_cand: float = 0.0
    # control
    torque_governor: float = 0.15
    # reward / goal
    success_reward: float = 5.0
    goal_nz: float = -0.985          # plate normal z below this = flipped
    # exploring starts
    start_mode: str = 'wp0'          # wp0 | mixed
    p_mid: float = 0.5
    n_mid: int = 8
    mid_theta_lo_deg: float = 20.0   # planar-arc tilt used to seed mid states
    mid_theta_hi_deg: float = 175.0
    goal_eps: float = 0.05


# meta columns
MASS, TAU = 0, 1


class Plate3DEnv:
    def __init__(self, cfg: Plate3DConfig):
        self.cfg = cfg
        dev = torch.device(cfg.device)
        self.device = dev
        self.n = 7
        self.n_envs = cfg.n_envs
        self.kin = BatchedChainKinematics('xarm7', device=cfg.device,
                                          dtype=torch.float32,
                                          tcp_offset=cfg.tcp_offset)
        self.lo = self.kin.lmt_lo.to(dev).clone()
        self.hi = self.kin.lmt_up.to(dev).clone()
        if cfg.j2_range_deg is not None:
            self.lo[1] = max(float(self.lo[1]), math.radians(cfg.j2_range_deg[0]))
            self.hi[1] = min(float(self.hi[1]), math.radians(cfg.j2_range_deg[1]))
        # link capsules: (frame a, frame b, extension of b along its z [m], radius [m]); frame -1 = base column bottom
        self.capsules = [(-1, 1, 0.0, 0.09), (2, 3, 0.0, 0.055), (3, 4, 0.0, 0.055), (4, 5, 0.0, 0.05),
                         (6, 7, 0.0, 0.045), (7, 7, 0.05, 0.045)]     # gripper body: flange -> 5 cm along the tool axis (fingers excluded)
        self.n_cap_pts = 6
        self.qd_limit = torch.full((7,), 3.14, device=dev) * 0.5
        self.value_fn = None
        self.gen = torch.Generator(device='cpu').manual_seed(cfg.seed)
        self.h = torch.tensor([cfg.a, cfg.b, cfg.c], device=dev)
        self.terr = torch.tensor([cfg.tx_lo, cfg.tx_hi, cfg.ty_lo, cfg.ty_hi,
                                  cfg.table_z, cfg.table_z - cfg.drop, 0.0],
                                 device=dev)
        # hand axes in the plate body frame: x_h = body z (closing),
        # y_h = body x (pinch line), z_h = body y (approach, into the plate)
        self.R_gb = torch.tensor([[0., 1, 0], [0, 0, 1], [1, 0, 0]], device=dev)
        self.n_g = len(cfg.grasp_d)
        gb = torch.zeros((self.n_g, 3), device=dev)
        gb[:, 0] = cfg.a - torch.tensor(cfg.grasp_d, device=dev)
        gb[:, 1] = -cfg.b + cfg.edge_pad
        self.g_b = gb                                   # (G,3) grasp point in body
        # start pose of the plate
        self.c0 = torch.tensor([cfg.pivot_x - cfg.a, cfg.plate_y0, cfg.table_z + cfg.c], device=dev)
        self.R0 = torch.eye(3, device=dev)
        # observation / action sizes
        self.obs_dim = 14 + 7 + 1 + 3 + 3 + 3 + 6 + 2 + 1 + 12 + 4 + 1 + 1 + 3 + 1 + 1
        self.act_dim = self.n + 1
        B = cfg.n_envs
        self.q = torch.zeros((B, self.n), device=dev)
        self.psi = torch.zeros(B, device=dev)
        self.pc = torch.zeros((B, 3), device=dev)       # plate centre
        self.pR = torch.eye(3, device=dev).expand(B, 3, 3).clone()
        self.task = torch.zeros(B, dtype=torch.long, device=dev)
        self.grasp = torch.zeros(B, dtype=torch.long, device=dev)
        self.steps = torch.zeros(B, dtype=torch.long, device=dev)
        self.done_persistent = torch.zeros(B, dtype=torch.bool, device=dev)
        self.succ_latch = torch.zeros(B, dtype=torch.bool, device=dev)
        self.a_prev = torch.zeros((B, self.act_dim), device=dev)
        self.f_h = torch.zeros((B, 3), device=dev)
        self.m_h = torch.zeros((B, 3), device=dev)
        self.ccf = torch.zeros((B, 4, 3), device=dev)          # contact forces (world)
        self.pQ = torch.eye(3, device=dev).expand(B, 3, 3).clone()   # plate pose relative to the wrist frame (slip mode)
        self.ratio = torch.zeros((B, 7), device=dev)
        self.cpts = torch.zeros((B, 4, 3), device=dev)
        self.cnrm = torch.zeros((B, 4, 3), device=dev)
        self.cact = torch.zeros((B, 4), dtype=torch.bool, device=dev)
        self.theta0 = torch.zeros(B, device=dev)
        # trainer-eval compatibility
        self.L0 = torch.full((B,), 2 * cfg.a, device=dev)
        self.goal_xy = torch.zeros((B, 2), device=dev)
        self.goal_xy[:, 0] = cfg.pivot_x + cfg.a
        self.goal_xy[:, 1] = cfg.plate_y0
        self._build_bank()

    # ------------------------------------------------------------ bank
    def _build_bank(self):
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed + 977)
        NB = cfg.n_bank
        meta = np.zeros((NB, 2))
        meta[:, MASS] = rng.uniform(cfg.mass_lo, cfg.mass_hi, NB)
        meta[:, TAU] = rng.uniform(cfg.tau_lo, cfg.tau_hi, NB)
        self.b_meta = torch.tensor(meta, dtype=torch.float32, device=self.device)
        self._seed_branches()
        if cfg.start_mode == 'mixed':
            self._seed_mid_states()

    def _hand_pose_at(self, c, R, grasp):
        """Hand pose rigidly attached to the plate pose (hinge angle 0)."""
        gb = self.g_b[grasp]
        p = c + (R @ gb.unsqueeze(-1)).squeeze(-1)
        Rh = R @ self.R_gb
        return p, Rh

    def _psi_for(self, R_h, R_target):
        """Hinge angle psi with R_h rot_y(psi) R_gb^T = R_target (least squares about y)."""
        M = R_h.transpose(-1, -2) @ R_target @ self.R_gb
        return torch.atan2(M[:, 0, 2], M[:, 0, 0])

    def _seed_branches(self):
        cfg = self.cfg
        NB, Gn, K = cfg.n_bank, self.n_g, cfg.k_branch
        dev = self.device
        task = torch.arange(NB, device=dev).repeat_interleave(Gn)
        grasp = torch.arange(Gn, device=dev).repeat(NB)
        B = NB * Gn
        c = self.c0.expand(B, 3)
        R = self.R0.expand(B, 3, 3)
        p_d, R_d = self._hand_pose_at(c, R, grasp)
        sols = torch.full((B, K, self.n), float('nan'), device=dev)
        cnt = torch.zeros(B, dtype=torch.long, device=dev)
        psi_b = torch.zeros((B, K), device=dev)
        for r in range(cfg.ik_restarts):
            q, ok, _ = self._ik(p_d, R_d)
            ok &= self._clearance_ok(q)
            if bool(ok.any()):
                idx = ok.nonzero().squeeze(1)
                _, Rh, _, _ = self._fk(q[idx])
                psi0 = self._psi_for(Rh, R[idx])
                st = self._settle_chunked(q[idx], psi0, task[idx], grasp[idx], seed=True)
                good = (st['ok'] & st['feas'] & st['tau_ok'] & (st['nc'] >= 3)
                        & self._plate_arm_ok(st['q'], st['c'], st['R']))
                q[idx] = st['q']
                ok[idx] = good
                psi_all = torch.zeros(B, device=dev); psi_all[idx] = st['psi']
            for i in ok.nonzero().squeeze(1).tolist():
                k = int(cnt[i])
                if k >= K:
                    continue
                if k and (sols[i, :k] - q[i]).abs().amax(dim=1).min() < cfg.branch_sep:
                    continue
                sols[i, k] = q[i]
                psi_b[i, k] = psi_all[i]
                cnt[i] += 1
            if bool((cnt >= K).all()):
                break
        self.b_q0 = sols.view(NB, Gn, K, self.n)
        self.b_psi0 = psi_b.view(NB, Gn, K)
        # start observations of every valid candidate (task-fixed): the
        # critic scores them by lookup at reset
        valid = ~torch.isnan(self.b_q0[..., 0])
        self.b_obs0 = torch.zeros((NB, Gn, K, self.obs_dim), device=dev)
        sel = valid.nonzero()
        for i in range(0, sel.shape[0], 4096):
            t_i, g_i, k_i = sel[i:i + 4096, 0], sel[i:i + 4096, 1], sel[i:i + 4096, 2]
            ex = (self.b_q0[t_i, g_i, k_i], self.b_psi0[t_i, g_i, k_i], t_i, g_i,
                  torch.zeros((t_i.shape[0], self.act_dim), device=dev))
            self.b_obs0[t_i, g_i, k_i] = self._obs(explicit=ex)
        self.b_q0_ok = (cnt > 0).view(NB, Gn)
        print(f'[plate3d] start candidates: {float(self.b_q0_ok.float().mean()):.2f} of (task, grasp) '
              f'pairs reachable; tasks with any: {float(self.b_q0_ok.any(1).float().mean()):.2f}')

    def _seed_mid_states(self, rounds=48):
        """Exploring starts: random joint configurations whose plate,
        settled by the hinge, rests on the terrain in the flip corridor
        (centre over the table, tilt in range) and is holdable within
        the torque budget; up to n_mid per task."""
        cfg = self.cfg
        NB, M = cfg.n_bank, cfg.n_mid
        dev = self.device
        gen = torch.Generator(device='cpu').manual_seed(cfg.seed + 4242)
        sols = torch.full((NB, M, self.n), float('nan'), device=dev)
        psis = torch.zeros((NB, M), device=dev)
        Rm = torch.eye(3, device=dev).expand(NB, M, 3, 3).clone()
        gs = torch.zeros((NB, M), dtype=torch.long, device=dev)
        cnt = torch.zeros(NB, dtype=torch.long, device=dev)
        lo_t, hi_t = math.radians(cfg.mid_theta_lo_deg), math.radians(cfg.mid_theta_hi_deg)
        for r in range(rounds):
            B = NB * M
            task = torch.arange(NB, device=dev).repeat_interleave(M)
            u = torch.rand((B, self.n + 2), generator=gen).to(dev)
            grasp = (u[:, self.n] * self.n_g).long().clamp(0, self.n_g - 1)
            Rr_init = None
            okik = torch.ones(B, dtype=torch.bool, device=dev)
            if r % 3 == 0:      # plate on the flip arc (random flip angle, random twist about its across-axis), hand attached, IK
                th = lo_t + (hi_t - lo_t) * torch.rand((B,), generator=gen).to(dev)
                tw = (torch.rand((B,), generator=gen).to(dev) * 2 - 1) * math.radians(40.0)
                Ry = P3.rot_y(th)
                Rx = P3._exp_so3(torch.stack([tw, torch.zeros_like(tw), torch.zeros_like(tw)], 1))
                Rp = Ry @ Rx
                pivot = torch.tensor([cfg.pivot_x, cfg.plate_y0, cfg.table_z], device=dev)
                c = pivot + (Ry @ torch.tensor([-cfg.a, 0.0, cfg.c], device=dev)).squeeze(-1)
                p_d, R_d = self._hand_pose_at(c, Rp, grasp)
                q, okik, _ = self._ik(p_d, R_d, iters=60)
                q = torch.nan_to_num(q, nan=0.0)
                Rr_init = Rp
            elif r % 3 == 1:    # global random configurations
                q = self.lo + (self.hi - self.lo) * u[:, :self.n]
            else:               # perturbations of a valid flat-start candidate of the task
                kb = (torch.rand((B,), generator=gen).to(dev) * cfg.k_branch).long()
                q0 = self.b_q0[task, grasp, kb]
                bad = torch.isnan(q0[:, 0])
                q0 = torch.where(bad.unsqueeze(1), torch.nan_to_num(self.b_q0[task, :, 0][:, 0]), q0)
                q = (q0 + 0.35 * torch.randn((B, self.n), generator=gen).to(dev)).clamp(self.lo, self.hi)
            psi0 = (u[:, self.n + 1] * 2 - 1) * math.pi
            if Rr_init is not None and cfg.passive != 'ball':
                # hinge mode: start the hinge sweep from the angle that reproduces the sampled plate pose
                _, R_hq, _, _ = self._fk(q)
                psi0 = self._psi_for(R_hq, Rr_init)
            ok = self._clearance_ok(q) & okik
            if Rr_init is None:
                ax = torch.randn((B, 3), generator=gen).to(dev); ax = ax / ax.norm(dim=1, keepdim=True)
                ang = torch.rand((B,), generator=gen).to(dev) * math.pi
                Rr = P3._exp_so3(ax * ang.unsqueeze(1))
            else:
                Rr = Rr_init
            st = self._settle_chunked(q, psi0, task, grasp, R_prev=Rr, seed=True)
            q = st['q']
            c, R = st['c'], st['R']
            ok = ok & self._clearance_ok(q) & self._plate_arm_ok(q, c, R)
            theta = self._flip_angle(R)
            over = ((c[:, 0] > cfg.tx_lo - 0.3) & (c[:, 0] < cfg.tx_hi + 0.3)
                    & (c[:, 1] > cfg.ty_lo - 0.5) & (c[:, 1] < cfg.ty_hi + 0.5))
            good = ok & st['ok'] & st['feas'] & st['tau_ok'] & over & (theta > lo_t) & (theta < hi_t)
            good = good.view(NB, M)
            for j in range(M):
                gj = good[:, j] & (cnt < M)
                rows = gj.nonzero().squeeze(1)
                if rows.numel() == 0:
                    continue
                k = cnt[rows]
                sols[rows, k] = q.view(NB, M, self.n)[rows, j]
                psis[rows, k] = st['psi'].view(NB, M)[rows, j]
                Rm[rows, k] = R.view(NB, M, 3, 3)[rows, j]
                gs[rows, k] = grasp.view(NB, M)[rows, j]
                cnt[rows] += 1
            if bool((cnt >= M).all()):
                break
        self.b_mid_q = sols
        self.b_mid_psi = psis
        self.b_mid_R = Rm
        self.b_mid_g = gs
        self.b_mid_ok = ~torch.isnan(sols[..., 0])
        print(f'[plate3d] exploring starts: {float(self.b_mid_ok.float().mean()):.2f} of {NB * M} slots filled '
              f'(tasks with any: {float(self.b_mid_ok.any(1).float().mean()):.2f})')

    # ------------------------------------------------------- mechanics
    def set_value_fn(self, fn):
        self.value_fn = fn

    def _fk(self, q):
        p, R, J, T = self.kin.tcp_fk_jac(q)
        return p, R, J, T

    def _frames(self, q):
        return self._fk(q)

    def _object_xy(self, p=None, R=None):
        return self.pc[:, :2]

    def _err(self, p, R, p_d, R_d):
        """Pose error with the rotation about the hand's y axis (hinge) removed."""
        e = pose_error(p, R, p_d, R_d)
        ahat = R_d[:, :, 1]
        w = e[:, 3:]
        w = w - (w * ahat).sum(1, keepdim=True) * ahat
        return torch.cat([e[:, :3], w], 1)

    def _ik(self, p_d, R_d, iters=100):
        B = p_d.shape[0]
        q = self.lo + (self.hi - self.lo) * torch.rand((B, self.n), device=self.device)
        for _ in range(iters):
            p, R, J, _ = self._fk(q)
            e = self._err(p, R, p_d, R_d)
            q = (q + (torch.linalg.pinv(J) @ e.unsqueeze(-1)).squeeze(-1).clamp(-0.2, 0.2)
                 ).clamp(self.lo, self.hi)
        p, R, J, _ = self._fk(q)
        ok = self._err(p, R, p_d, R_d).norm(dim=1) < 1e-3
        return q, ok, J

    def _clearance_ok(self, q):
        T = self.kin.link_transforms(q)
        P = T[:, 2:, :3, 3]
        g_mid = T[:, 7, :3, 3] + 0.075 * T[:, 7, :3, 2]
        P = torch.cat([P, g_mid.unsqueeze(1)], dim=1)
        hh = P3.terrain_h(P[..., :2], self.terr.expand(q.shape[0], -1))
        return ((P[..., 2] - hh) > self.cfg.clearance).all(dim=1)

    def _plate_arm_ok(self, q, c, R):
        """No link capsule (base column, upper arm, forearm, wrist, gripper body)
        intersects the plate box: sample points along each capsule axis, distance
        to the box surface in the plate frame minus the radius > arm_clearance."""
        if not self.cfg.arm_collision:
            return torch.ones(q.shape[0], dtype=torch.bool, device=self.device)
        T = self.kin.link_transforms(q)
        B = q.shape[0]
        ok = torch.ones(B, dtype=torch.bool, device=self.device)
        ts = torch.linspace(0, 1, self.n_cap_pts, device=self.device).view(1, -1, 1)
        for a, b, ext, r in self.capsules:
            pa = T[:, 1, :3, 3] * 0 + torch.tensor([0, 0, -0.46], device=self.device) if a < 0 else T[:, a, :3, 3]
            pb = T[:, b, :3, 3] + ext * T[:, b, :3, 2]
            pts = pa.unsqueeze(1) + ts * (pb - pa).unsqueeze(1)                          # (B,n,3)
            loc = torch.einsum('bji,bkj->bki', R, pts - c.unsqueeze(1))                  # plate frame
            d = (loc.abs() - self.h.view(1, 1, 3)).clamp_min(0).norm(dim=-1)            # distance to the box surface
            ok &= (d - r > self.cfg.arm_clearance).all(dim=1)
        return ok

    def _tau_max(self, task):
        return TAU_RATED.to(self.device).unsqueeze(0) * self.b_meta[task, TAU].unsqueeze(1)

    def _settle_chunked(self, q, psi0, task, grasp, chunk=2048, slide_mu=None, slide_dir=None,
                        R_prev=None, seed=False, fric=None, Q_prev=None, long=False):
        """_settle in chunks (bank building handles tens of thousands of rows)."""
        def sl(x, i):
            return None if x is None else x[i:i + chunk]
        outs = [self._settle(q[i:i + chunk], psi0[i:i + chunk], task[i:i + chunk], grasp[i:i + chunk],
                             slide_mu=sl(slide_mu, i), slide_dir=sl(slide_dir, i),
                             R_prev=sl(R_prev, i), seed=seed, Q_prev=sl(Q_prev, i), long=long,
                             fric=None if fric is None else tuple(sl(x, i) if torch.is_tensor(x) else x for x in fric))
                for i in range(0, q.shape[0], chunk)]
        return {k: torch.cat([o[k] for o in outs], 0) for k in outs[0]}

    def _ik_follow(self, q0, p_d, R_d, iters=8):
        """Wrist follows the plate: damped Newton from q0 to the pose (p_d, R_d)."""
        q = q0.clone()
        for _ in range(iters):
            p, R, J, _ = self._fk(q)
            e = pose_error(p, R, p_d, R_d)
            dq = (torch.linalg.pinv(J) @ e.unsqueeze(-1)).squeeze(-1).clamp(-0.15, 0.15)
            q = (q + dq).clamp(self.lo, self.hi)
        p, R, J, _ = self._fk(q)
        err = pose_error(p, R, p_d, R_d).norm(dim=1)
        return q, err < 3e-3, J

    def _settle(self, q, psi0, task, grasp, slide_mu=None, slide_dir=None, R_prev=None, seed=False,
                fric=None, Q_prev=None, long=False):
        """Plate rest (hinge or fully passive), contacts, statics, torques.
        ball mode: psi0 is ignored, R_prev (B,3,3) is the warm start (flat if None);
        the joint configuration is adjusted so the wrist follows the plate (st['q'])."""
        cfg = self.cfg
        B = q.shape[0]
        p_h, R_h, J, _ = self._fk(q)
        gb = self.g_b[grasp]
        mass = self.b_meta[task, MASS]
        terr = self.terr.expand(B, -1)
        Q = None
        if cfg.passive == 'slip':
            # slip-limited grasp: the plate follows the wrist (R_H = wrist frame with the
            # hinge at zero) until the moment needed exceeds the cap, then it slips;
            # the hinge axis (plate x) is free. Solved as an incremental potential with
            # rotational + contact Coulomb dissipation (rest_orientation).
            R_H = R_h @ self.R_gb.transpose(-1, -2)
            R0 = R_H if R_prev is None else R_prev
            Qp = R_H.transpose(-1, -2) @ R0 if Q_prev is None else Q_prev
            mg = (mass * G).unsqueeze(1)
            m_h = 0.0 if (cfg.hinge_free or cfg.M_hinge < 0) else cfg.M_hinge
            caps = torch.stack([m_h / mg[:, 0], cfg.M_max / mg[:, 0],
                                (cfg.M_yaw if cfg.M_yaw >= 0 else cfg.M_max) / mg[:, 0]], 1)
            # long: a fine warm-started search with more iterations (retry within a step),
            # never the coarse cold-start settings, which can jump to a far-away pose
            R, ok, gap = P3.rest_orientation(p_h, R0, gb, self.h, terr,
                                             iters=cfg.rest_iters_seed if (seed or long) else cfg.rest_iters,
                                             step_deg=cfg.rest_step_seed_deg if seed else cfg.rest_step_deg,
                                             step_max_deg=cfg.rest_step_seed_deg if seed else cfg.rest_step_max_deg,
                                             n_rand=38 if (seed or long) else cfg.rest_nrand,
                                             fric=None if seed else fric, rot=(R_H, Qp, caps))
            c = p_h - (R @ gb.unsqueeze(-1)).squeeze(-1)
            Q = R_H.transpose(-1, -2) @ R
            psi = torch.atan2(Q[:, 2, 1], Q[:, 1, 1])
        elif cfg.passive == 'ball':
            R0 = self.R0.expand(B, 3, 3) if R_prev is None else R_prev
            R, ok, gap = P3.rest_orientation(p_h, R0, gb, self.h, terr,
                                             iters=cfg.rest_iters_seed if seed else cfg.rest_iters,
                                             step_deg=cfg.rest_step_seed_deg if seed else cfg.rest_step_deg,
                                             step_max_deg=cfg.rest_step_seed_deg if seed else cfg.rest_step_max_deg,
                                             n_rand=38 if seed else cfg.rest_nrand)
            c = p_h - (R @ gb.unsqueeze(-1)).squeeze(-1)
            q, ok_ik, J = self._ik_follow(q, p_h, R @ self.R_gb)
            ok = ok & ok_ik
            psi = torch.zeros(B, device=self.device)
            R_h = R @ self.R_gb
        else:
            psi, ok, gap = P3.rest_hinge(p_h, R_h, psi0, self.R_gb, gb, self.h, terr, mass.mean().item()
                                         if B else 1.0)
            c, R = P3.plate_pose(p_h, R_h, psi, self.R_gb, gb)
        pts, nrm, act, nc, gk = P3.contacts_at(c, R, self.h, terr, tol=cfg.contact_tol)
        ahat = R_h[:, :, 1]
        M_cap = cfg.M_max
        if cfg.M_yaw >= 0:
            M_cap = (cfg.M_max, cfg.M_yaw) if (cfg.hinge_free or cfg.M_hinge < 0) else (cfg.M_max, cfg.M_yaw, cfg.M_hinge)
        f, m, cf, feas, resid = P3.hand_wrench(p_h, ahat, c, mass, pts, nrm, act, cfg.mu,
                                               M_cap, slide_dir=slide_dir, bhat=R[:, :, 1],
                                               slide_mu=slide_mu, hinge_free=cfg.hinge_free)
        W6 = torch.cat([f + torch.tensor([0, 0, cfg.grip_mass * G], device=self.device), m], 1)
        tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
        ratio = (tau.abs() / self._tau_max(task)).clamp(max=2.0)
        ratio = torch.where(feas.unsqueeze(1), ratio, torch.full_like(ratio, 2.0))
        tau_ok = (ratio <= 1.0).all(dim=1) & feas
        out = dict(p_h=p_h, R_h=R_h, J=J, psi=psi, ok=ok & (nc > 0), gap=gap, c=c, R=R,
                   pts=pts, nrm=nrm, act=act, nc=nc, f=f, m=m, cf=cf, feas=feas, ratio=ratio,
                   tau_ok=tau_ok, q=q)
        if Q is not None:
            out['Q'] = Q
        return out

    # ------------------------------------------------------------- obs
    def _obs(self, idx=None, explicit=None):
        cfg = self.cfg
        if explicit is not None:
            q, psi, task, grasp, a_prev = explicit
            st = self._settle_chunked(q, psi, task, grasp, seed=True)
            pc, pR, f, m, ratio = st['c'], st['R'], st['f'], st['m'], st['ratio']
            pts, nrm, act = st['pts'], st['nrm'], st['act']
        else:
            sl = slice(None) if idx is None else idx
            q, psi, task, grasp, a_prev = self.q[sl], self.psi[sl], self.task[sl], self.grasp[sl], self.a_prev[sl]
            pc, pR, f, m, ratio = self.pc[sl], self.pR[sl], self.f_h[sl], self.m_h[sl], self.ratio[sl]
            pts, nrm, act = self.cpts[sl], self.cnrm[sl], self.cact[sl]
        B = q.shape[0]
        q_bar = 2 * (q - self.lo) / (self.hi - self.lo) - 1
        mass = self.b_meta[task, MASS]
        mg = (mass * G).unsqueeze(1)
        # plate pose relative to the start geometry
        rel = torch.stack([(pc[:, 0] - cfg.pivot_x) / (2 * cfg.a),
                           (pc[:, 1] - cfg.plate_y0) / cfg.b,
                           (pc[:, 2] - cfg.table_z) / (2 * cfg.a)], 1)
        ax = pR[:, :, 0]
        nz = pR[:, :, 2]
        # contacts in the plate frame
        rel_c = torch.einsum('bji,bkj->bki', pR, pts - pc.unsqueeze(1))      # (B,4,3)
        rel_c = rel_c / self.h.view(1, 1, 3).clamp_min(0.05)
        rel_c = rel_c * act.unsqueeze(-1).float()
        nrm_z = nrm[..., 2] * act.float()
        theta = self._flip_angle(pR)
        return torch.cat([
            q_bar, q_bar * q_bar,                                    # 14
            ratio,                                                   # 7
            (1 - q_bar.abs()).amin(dim=1, keepdim=True),             # 1
            f / mg, m / (mg * cfg.a),                                # 6
            rel,                                                     # 3
            ax, nz,                                                  # 6
            torch.sin(psi).unsqueeze(1), torch.cos(psi).unsqueeze(1),  # 2
            act.float().sum(1, keepdim=True) / 4,                    # 1
            rel_c.reshape(B, 12),                                    # 12
            nrm_z,                                                   # 4
            (theta / math.pi).unsqueeze(1),                          # 1 flip angle
            (torch.acos(nz[:, 2].clamp(-1, 1)) / math.pi).unsqueeze(1),  # 1 normal angle (twist+flip)
            ((mass - 6.0) / 6.0).unsqueeze(1), self.b_meta[task, TAU:TAU + 1],
            (self.g_b[grasp, 0] / cfg.a).unsqueeze(1),               # 3
            a_prev[:, :self.n].mean(dim=1, keepdim=True),            # 1
            (self.cfg.M_max / 5.0) * torch.ones((B, 1), device=self.device),  # 1
        ], dim=1)

    # ----------------------------------------------------------- reset
    def reset(self):
        self._reset_envs(torch.ones(self.cfg.n_envs, dtype=torch.bool, device=self.device))
        return self._obs()

    def _reset_envs(self, mask):
        n = int(mask.sum())
        if n == 0:
            return
        cfg = self.cfg
        dev = self.device
        rows = mask.nonzero().squeeze(1)
        task = torch.randint(0, cfg.n_bank, (n,), generator=self.gen).to(dev)
        self.task[rows] = task
        self.steps[rows] = 0
        self.a_prev[rows] = 0.0
        self.done_persistent[rows] = False
        self.succ_latch[rows] = False
        Gn, K = self.n_g, cfg.k_branch
        cand_q = self.b_q0[task]
        valid = ~torch.isnan(cand_q[..., 0])
        if self.value_fn is not None:
            vals = torch.full((n, Gn, K), -1e9, device=dev)
            sel = valid.nonzero()
            if sel.shape[0] > 0:
                e, g_i, k_i = sel[:, 0], sel[:, 1], sel[:, 2]
                vals[e, g_i, k_i] = self.value_fn(self.b_obs0[task[e], g_i, k_i])
            flat = vals.view(n, Gn * K)
        else:
            flat = torch.rand((n, Gn * K), generator=self.gen).to(dev)
            flat[~valid.view(n, Gn * K)] = -1e9
        pick = flat.argmax(dim=1)
        g_pick, k_pick = pick // K, pick % K
        ar = torch.arange(n, device=dev)
        q = torch.nan_to_num(cand_q[ar, g_pick, k_pick], nan=0.0)
        psi = self.b_psi0[task][ar, g_pick, k_pick]
        grasp = g_pick
        if cfg.start_mode == 'mixed':
            use = (torch.rand((n,), generator=self.gen) < cfg.p_mid).to(dev)
            j = (torch.rand((n,), generator=self.gen).to(dev) * cfg.n_mid).long().clamp(0, cfg.n_mid - 1)
            ok = self.b_mid_ok[task, j] & use
            q = torch.where(ok.unsqueeze(1), self.b_mid_q[task, j], q)
            psi = torch.where(ok, self.b_mid_psi[task, j], psi)
            grasp = torch.where(ok, self.b_mid_g[task, j], grasp)
        self.q[rows] = q
        self.grasp[rows] = grasp
        Rp = self.R0.expand(n, 3, 3).clone()
        if cfg.start_mode == 'mixed':
            Rp = torch.where(ok.view(n, 1, 1), self.b_mid_R[task, j], Rp)
        st = self._settle_chunked(q, psi, task, grasp, R_prev=Rp, seed=True)
        self._store(rows, st)
        self.theta0[rows] = self._flip_angle(st['R'])

    def _store(self, rows, st):
        self.q[rows] = st['q']
        self.psi[rows] = st['psi']
        self.pc[rows] = st['c']
        self.pR[rows] = st['R']
        self.f_h[rows] = st['f']
        self.m_h[rows] = st['m']
        self.ratio[rows] = st['ratio']
        self.cpts[rows] = st['pts']
        self.cnrm[rows] = st['nrm']
        self.cact[rows] = st['act']
        self.ccf[rows] = st['cf']
        if 'Q' in st:
            self.pQ[rows] = st['Q']

    def force_candidate(self, forced):
        """Restart every env from candidate index forced (grasp*K + branch)
        of its task, where that candidate exists."""
        K = self.cfg.k_branch
        g, k = forced // K, forced % K
        q0 = self.b_q0[self.task, g, k]
        ok = ~torch.isnan(q0[:, 0])
        rows = ok.nonzero().squeeze(1)
        if rows.numel() == 0:
            return ok
        self.q[rows] = q0[rows]
        self.grasp[rows] = g[rows]
        st = self._settle_chunked(self.q[rows], self.b_psi0[self.task[rows], g[rows], k[rows]],
                                  self.task[rows], self.grasp[rows], seed=True)
        self._store(rows, st)
        return ok

    # ------------------------------------------------------------ step
    @staticmethod
    def _flip_angle(R):
        return torch.atan2(R[:, 2, 0].abs(), R[:, 0, 0])

    def _success(self, R, nc, c):
        cfg = self.cfg
        flipped = R[:, 2, 2] < cfg.goal_nz
        on_table = ((c[:, 0] > cfg.tx_lo) & (c[:, 0] < cfg.tx_hi)
                    & (c[:, 1] > cfg.ty_lo) & (c[:, 1] < cfg.ty_hi))
        return flipped & (nc >= 3) & on_table

    def step(self, actions, auto_reset=True):
        cfg = self.cfg
        actions = actions.clamp(-1, 1).to(self.device)
        u = actions[:, :self.n]
        rho = 0.5 * (actions[:, self.n] + 1.0)
        active = ~self.done_persistent
        task, grasp = self.task, self.grasp
        B = cfg.n_envs
        # velocity budget: per-joint limit and torque-margin governor
        xi = u / u.norm(dim=1, keepdim=True).clamp_min(1e-6)
        head = self.qd_limit / xi.abs().clamp_min(1e-9)
        alpha = head.amin(dim=1)
        margin = (1.0 - self.ratio.amax(dim=1)).clamp(0.0, 1.0)
        alpha = alpha * (margin / cfg.torque_governor).clamp(0.1, 1.0)
        qdot = (rho * alpha).unsqueeze(1) * xi
        q_new = (self.q + cfg.dt * qdot).clamp(self.lo, self.hi)
        # settle the plate at the new hand pose (sticking statics first)
        fric = None
        if cfg.passive == 'slip':
            mg = (self.b_meta[task, MASS] * G).unsqueeze(1)
            pb = torch.einsum('bji,bkj->bki', self.pR, self.cpts - self.pc.unsqueeze(1))
            Nf = ((self.ccf * self.cnrm).sum(-1) / mg).clamp_min(0) * self.cact.float()
            fric = (pb, Nf, self.cpts, self.cnrm, cfg.mu)
        st = self._settle_chunked(q_new, self.psi, task, grasp, R_prev=self.pR, fric=fric, Q_prev=self.pQ)
        # envs the short warm-started search left statically unbalanced or short of
        # contact (the search is randomised; a rare miss is not a death): retry with the long search
        retry = (~st['feas'] | ~st['ok']) & active
        if cfg.passive in ('ball', 'slip') and bool(retry.any()):
            idx = retry.nonzero().squeeze(1)
            st2 = self._settle_chunked(q_new[idx], self.psi[idx], task[idx], grasp[idx], R_prev=self.pR[idx], long=True,
                                       Q_prev=self.pQ[idx], fric=None if fric is None else tuple(x[idx] if torch.is_tensor(x) else x for x in fric))
            better = (st2['ok'] & st2['feas']) | (st2['ok'] & ~st['ok'][idx])   # take the retry only where it helps
            keep = idx[better]
            for k, v in st2.items():
                if torch.is_tensor(v) and v.shape[0] == idx.shape[0]:
                    st[k][keep] = v[better]
        q_new = st['q']
        # slip test: material velocity of the plate at the contact points
        v_c = (st['c'] - self.pc) / cfg.dt
        dR = st['R'] @ self.pR.transpose(-1, -2)
        w = torch.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0],
                         dR[:, 1, 0] - dR[:, 0, 1]], 1) * 0.5 / cfg.dt
        lever = st['pts'] - st['c'].unsqueeze(1)
        v_p = v_c.unsqueeze(1) + torch.cross(w.unsqueeze(1).expand_as(lever), lever, dim=-1)
        v_n = (v_p * st['nrm']).sum(-1, keepdim=True)
        v_t = v_p - v_n * st['nrm']
        v_hand = (st['p_h'] - self._fk(self.q)[0]).norm(dim=1, keepdim=True) / cfg.dt
        ratio_v = v_t.norm(dim=-1) / v_hand.clamp_min(1e-6) * (rho > 0.05).float().unsqueeze(1)
        frac = ((ratio_v - cfg.slide_ratio) / (cfg.slide_full - cfg.slide_ratio)).clamp(0, 1)
        sliding = (frac > 0) & st['act']
        if cfg.passive in ('ball', 'slip') and cfg.slide_model != 'rays':
            sliding = torch.zeros_like(sliding)
        env_sl = sliding.any(1)
        if bool(env_sl.any()):
            idx = env_sl.nonzero().squeeze(1)
            sdir = v_t / v_t.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            sdir = sdir * sliding.unsqueeze(-1).float()
            st2 = self._settle_chunked(q_new[idx], self.psi[idx], task[idx], grasp[idx],
                                       slide_mu=(cfg.mu * frac)[idx], slide_dir=sdir[idx], R_prev=self.pR[idx])
            for k, v in st2.items():
                if torch.is_tensor(v) and v.shape[0] == idx.shape[0]:
                    st[k][idx] = v
        # deaths
        died_contact = ~st['ok']
        died_tau = ~st['tau_ok']
        q_bar = 2 * (q_new - self.lo) / (self.hi - self.lo) - 1
        died_jl = q_bar.abs().amax(dim=1) > 0.999
        died_coll = ~self._clearance_ok(q_new) | ~self._plate_arm_ok(q_new, st['c'], st['R'])
        # a plate that jumps to a new equilibrium within one step fell: not quasi-static
        dRs = st['R'] @ self.pR.transpose(-1, -2)
        step_rot = torch.acos(((dRs[:, 0, 0] + dRs[:, 1, 1] + dRs[:, 2, 2] - 1) * 0.5).clamp(-1, 1))
        died_snap = (step_rot > math.radians(cfg.max_step_rot_deg)) if cfg.max_step_rot_deg > 0 else torch.zeros_like(died_coll)
        if cfg.max_step_slip_deg > 0:
            # the plate may only turn as far as the wrist drives it (a resting plate under a
            # reorienting wrist is the grasp slipping, which is fine); turning more = falling
            _, R_h0, _, _ = self._fk(self.q)
            dRh = st['R_h'] @ R_h0.transpose(-1, -2)
            wrist_rot = torch.acos(((dRh[:, 0, 0] + dRh[:, 1, 1] + dRh[:, 2, 2] - 1) * 0.5).clamp(-1, 1))
            died_snap = died_snap | (step_rot - wrist_rot > math.radians(cfg.max_step_slip_deg))
        died_slip = torch.zeros_like(died_coll)
        if cfg.max_grasp_slip_deg > 0 and 'Q' in st:
            grasp_slip = P3._log_so3(self.pQ.transpose(-1, -2) @ st['Q']).norm(dim=1)
            died_slip = grasp_slip > math.radians(cfg.max_grasp_slip_deg)
        frozen = self.succ_latch & active
        died = (died_contact | died_tau | died_jl | died_coll | died_snap | died_slip) & active & ~frozen
        # progress = flip angle: rotation of the plate's across-axis (body x)
        # in the world x-z plane, 0 flat, pi flipped; a twist about the
        # table edge (rotation about body x) leaves it unchanged
        theta_old = self._flip_angle(self.pR)
        theta_new = self._flip_angle(st['R'])
        success = self._success(st['R'], st['nc'], st['c']) & active & ~died
        newly = success & ~self.succ_latch
        self.succ_latch |= success
        success = self.succ_latch & active & ~died
        move = active & ~frozen & ~died
        reward = torch.where(move, 4.0 * (theta_new - theta_old) / math.pi, torch.zeros(B, device=self.device))
        reward = reward + newly.float() * cfg.success_reward
        # commit
        rows = move.nonzero().squeeze(1)
        self.q[rows] = q_new[rows]
        sub = {k: (v[rows] if torch.is_tensor(v) and v.shape[0] == B else v) for k, v in st.items()}
        self._store(rows, sub)
        self.steps += 1
        trunc = (self.steps >= cfg.max_steps) & active
        term = died
        self.done_persistent |= (term | trunc)
        self.a_prev = actions
        info = dict(success=success,
                    died_jl=died_jl & active & ~frozen,
                    died_coll=died_coll & active & ~frozen,
                    died_ws=(died_tau | died_contact) & active & ~frozen,
                    died_drift=died_contact & active & ~frozen,
                    died_contact=died_contact, died_feas=~st['feas'], died_torque=(st['ratio'] > 1).any(1),
                    died_snap=died_snap & active & ~frozen, died_slip=died_slip & active & ~frozen,
                    n_sliding=sliding.sum(1), theta=theta_new, nc=st['nc'])
        obs_pre = self._obs()
        info['terminal_obs'] = obs_pre
        if auto_reset:
            self._reset_envs(self.done_persistent.clone())
            self.done_persistent[:] = False
            obs = self._obs()
        else:
            obs = obs_pre
        return obs, reward / cfg.success_reward, term, trunc, info
