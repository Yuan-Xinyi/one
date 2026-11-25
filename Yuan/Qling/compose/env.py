"""Constraint-agnostic null-space environment on a serial manipulator (xArm7 by default; ComposeConfig.robot selects
another chain, n joints).

A task is a composition of basic constraints (p_i, S_i) on tool points plus
a progress function Phi(q) to increase along the admissible motion.  The
policy commands a joint velocity; the environment projects it onto the null
space of the stacked equality rows (and holds the constraint with a small
feedback), so the policy never has to know the constraint's algebra -- it
sees only canonical quantities:

  q (normalised), joint-limit margins, the null-space projector P (n (n + 1) / 2 numbers, 28 on the xArm7),
  the projected progress gradient P grad Phi (direction + attainable rate),
  region margins with their projected gradients, and the constraint drift.

Deaths: a joint at its limit, a region margin below zero (tolerance left),
constraint drift above tolerance.  Success: progress reaches L0.

Families (how the sets are placed through the tool points at the start):
  cores pen_plane, pen_line, pen_sphere, pen_cylinder, brush_plane, brush_line,
  face_plane, followed by any inequality tags:
  _cone (tool axis within a cone), _obs (1-2 spheres beside the path + floor),
  _dyn (moving spheres), _wall (a half-space beside the path, converging on it),
  _band (a slab of half-width r around the straight path of the first point),
  _roll (a cone on the tool x axis), _ball (the first point inside a ball around the path).
  'pen_line_cone' is pen_line + cone.

Inequality channels are generic (margin m >= 0, joint-space gradient, external
drift); the policy sees them through one of four representations (ineq_obs):
  legacy  : two typed slots (cone, collision) -- the layout of the first checkpoints
  typed   : one slot per constraint type (cone, collision, wall, band, roll, ball)
  softmin : one aggregate slot (softmin of all active margins)
  topk    : the K smallest margins, sorted, type-agnostic
and optionally the environment clips the commanded velocity against the near-active
channels (ineq_clip: g . v + drift >= -alpha m, sequentially, inside the null space).
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field

import torch

from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.kinematics.batched_chain_kin import BatchedChainKinematics  # noqa: E402
from .constraint import skew  # noqa: E402
from .collision import ArmCollision  # noqa: E402

FAMILIES = ('pen_plane', 'pen_line', 'pen_line_cone', 'pen_sphere', 'pen_cylinder',
            'brush_plane', 'brush_line', 'face_plane')
COMPOSED = ('pen_plane_cone', 'brush_plane_cone', 'brush_line_cone', 'pen_sphere_cone', 'pen_cylinder_cone')   # unseen compositions
CORES = ('pen_plane', 'pen_line', 'pen_planes', 'pen_sphere', 'pen_cylinder', 'brush_plane', 'brush_line', 'face_plane', 'face_line')
# pen_planes: the pen tip on TWO planes through it (two plane rows on the same point) -- the line built explicitly as a composition
# face_line: two points of the plate on a line and the third on a plane through that line (5 rows; the plate slides along the line with a fixed orientation)
TAGS = ('cone', 'obs', 'dyn', 'wall', 'band', 'roll', 'ball')
MAXP = 3            # tool points per task
MAXR = 2            # legacy region slots (cone, collision)
# generic inequality channel slots
CH_CONE, CH_ROLL, CH_SPH0, CH_SPH1, CH_FLOOR, CH_WALL, CH_BANDP, CH_BANDM, CH_BALL = range(9)
NCH = 9
SLF_ROOT = os.environ.get('QLING_SLF_ROOT', '/home/lqin/sustained-line-following')      # read-only: kinematics of the manipulators other than the xArm7
CH_GROUPS = dict(cone=(CH_CONE,), coll=(CH_SPH0, CH_SPH1, CH_FLOOR), wall=(CH_WALL,), band=(CH_BANDP, CH_BANDM),
                 roll=(CH_ROLL,), ball=(CH_BALL,))
TYPED_ORDER = ('cone', 'coll', 'wall', 'band', 'roll', 'ball')


def make_kin(robot, device, tcp_offset):
    """Kinematics of the manipulator: the xArm7 of the IJRR code base (as before); cobotta, lite6, luna, lingxi of the
    sustained-line-following repository (import only).  Both classes share one interface."""
    if robot == 'xarm7':
        return BatchedChainKinematics('xarm7', device=device, dtype=torch.float32, tcp_offset=tcp_offset)
    if SLF_ROOT not in sys.path:
        sys.path.append(SLF_ROOT)
    from emg.kinematics.batched_chain_kin import BatchedChainKinematics as SlfKinematics
    return SlfKinematics(robot, device=device, dtype=torch.float32, tcp_offset=tcp_offset)


def parse_family(full):
    """'brush_line_cone_obs' -> ('brush_line', {'cone', 'obs'})."""
    toks = full.split('_'); tags = set()
    while len(toks) > 2 and toks[-1] in TAGS:
        tags.add(toks.pop())
    core = '_'.join(toks)
    if core not in CORES:
        raise ValueError(f'unknown family {full}')
    return core, tags


@dataclass
class ComposeConfig:
    n_envs: int = 4096
    device: str = 'cuda'
    seed: int = 0
    robot: str = 'xarm7'            # xarm7 | cobotta | lite6 | luna | lingxi (arm capsules, hence the obstacle families, exist for the xArm7 only)
    dt: float = 0.05
    max_steps: int = 200
    families: tuple = FAMILIES
    family_weights: tuple = ()
    qd_max: float = 1.57            # rad/s per joint (half the xArm7 limit; set per robot)
    tcp_offset: float = 0.15
    L0: float = 0.40                # progress length of a task [m] (angle*R for curved sets)
    drift_tol: float = 3e-3
    jl_margin_death: float = 0.001  # |q_bar| > 1 - this
    jl_start_margin: float = 0.15   # start configurations keep this far from the limits
    k_hold: float = 5.0             # constraint feedback gain [1/s]
    acc_max: float = 0.0            # > 0: joint acceleration bound [rad/s^2]; the joint velocity changes by at most acc_max * dt per step (before the re-projection onto the null space and the Newton correction) and every task starts at rest
    pinv_rtol: float = 0.0          # > 0: truncated pseudo-inverse of the stacked rows (singular values below rtol * largest dropped) instead of the damped solve; needed for redundant descriptions (rank-deficient rows), where the damped solve in single precision is off by 1e-2
    brush_half: float = 0.04        # half edge length of the brush / face
    cone_d: float = 0.10            # axis point distance
    cone_deg_lo: float = 5.0
    cone_deg_hi: float = 20.0
    sphere_r_lo: float = 0.15
    sphere_r_hi: float = 0.35
    success_reward: float = 2.0
    obs_projector: bool = True
    obs_pg_raw: bool = False        # ablation: observe the unprojected progress gradient (direction and norm) instead of the projected one
    obs_rows: bool = False          # raw constraint rows instead of (or in addition to) the projector
    interface: str = 'proj'         # 'proj': the environment projects the action onto the null space and holds the constraint; 'e2e': the action is the joint velocity itself (no projection, no hold, no Newton correction) -- the policy has to keep the constraint, leaving it by drift_tol ends the episode
    obs_rows_all: bool = False      # all stacked constraint rows (3*MAXP x n) and the residual vector (for the e2e interface)
    # interface 'task': the action is a 6-D twist of the tool frame, realised by the minimum-norm joint velocity (no projection, no hold, no Newton correction)
    obs_task_rows: bool = False     # the stacked constraint rows and the progress gradient written for the tool twist (3*MAXP x 6, 6)
    act_residual: float = 0.0       # c > 0 (interface 'proj'): the direction is the unit projected progress gradient + c * action instead of the action itself
    # interface 'atacom': the action mapping of ATACOM (Liu et al., CoRL 2021 / T-RO 2025) re-implemented for this batched kinematic
    # environment: equality rows and inequality constraints (joint limits, active channels) with slack variables form one
    # constraint map c = [k + mu; l]; the policy's action is a coordinate vector in an orthonormal basis of the tangent space
    # (dimension n - number of equality rows, aligned to the first joints by a Procrustes rotation), plus the error-correction term.
    atacom_beta: float = 4.0        # slack dynamics  mu_dot = beta * mu * u_mu
    atacom_lambda: float = 10.0     # error-correction gain [1/s]  (lambda * dt <= 1)
    atacom_tol: float = 1e-3        # lower bound of a slack variable
    atacom_newton: bool = False     # also apply the environment's Newton correction of the equality rows (off = as published)
    atacom_jl_margin: float = 0.01  # joint-limit constraints are placed this fraction of the joint range inside the limits
    obs_curvature: bool = False     # normal curvature of each point's set along the projected progress direction (x L0)
    # collision channel (families with the '_obs' suffix): 1-2 spheres beside the progress path + the floor
    n_sph: int = 2
    sph_r_lo: float = 0.05
    sph_r_hi: float = 0.10
    sph_gap_lo: float = 0.06        # clearance of the sphere surface from the straight tool path
    sph_gap_hi: float = 0.18
    floor_z: float = -0.46
    coll_scale: float = 0.10        # margin normalisation [m]
    sph_v_lo: float = 0.05          # moving obstacles ('_dyn' families): speed range [m/s]
    sph_v_hi: float = 0.25
    obs_drift: bool = False         # observe each region margin's external drift rate (needed for moving obstacles)
    ineq_obs: str = 'legacy'        # inequality representation: legacy | typed | softmin | topk
    ineq_k: int = 4                 # slots of the topk representation
    ineq_tau: float = 0.05          # softmin temperature (margin units)
    ineq_clip: bool = False         # environment-side clipping of the commanded velocity against near-active channels
    clip_alpha: float = 10.0        # barrier rate [1/s]: g . v + drift >= -alpha (m - clip_margin)
    clip_margin: float = 0.05       # the clip keeps this much margin (normalised units) for the discretisation error
    clip_k: int = 4                 # channels (smallest margins) considered by the clip, 2 passes
    clip_jl: bool = False           # also clip against the joint limits (margin (1 - |q_bar|) / jl_scale, one channel per joint)
    jl_scale: float = 0.10
    clip_passes: int = 2
    clip_mode: str = 'seq'          # seq: sequential one-sided corrections; hildreth: dual coordinate ascent of the QP min|v - v_cmd|^2 s.t. g_i.v >= b_i (all channels)
    cone_margin: str = 'cos'        # cos: (u.n - cos th)/(1 - cos th);  angle: (th - angle(u, n))/th (linear near the boundary)
    obs_feedback: bool = False      # realised joint-speed ratio and realised progress of the last step (lets the policy notice a stall)
    obs_preview: int = 0            # H > 0: roll the clipped progress law H steps ahead; observe progress gain ratio, min margin, final speed ratio
    obs_geo_preview: int = 0        # n > 0: geometric preview; point margins of every channel at n points ahead of the first tool point along its motion direction
    geo_preview_ds: tuple = (0.05, 0.10, 0.20, 0.40)   # [m] offsets of the preview points
    clip_check: int = 0             # predictive check: halve the step (up to this many times) while the actual next margin < clip_margin / 2
    wall_gap_lo: float = 0.10       # wall: clearance of the first point's path at the start [m]
    wall_gap_hi: float = 0.22
    wall_deg_hi: float = 12.0       # wall: convergence angle towards the path
    band_r_lo: float = 0.02         # band half-width [m]
    band_r_hi: float = 0.08
    ball_extra_lo: float = 0.02     # ball radius = L0/2 + extra
    ball_extra_hi: float = 0.06
    start_mode: str = 'wp0'         # trainer compatibility
    eps_cand: float = 0.0
    goal_eps: float = 0.05
    # a constraint that tightens on the way (experiment F of the plan of 11-25; the families must have the pen--plane core)
    switch_kinds: tuple = ()        # non-empty: at a progress fraction drawn in [switch_lo, switch_hi] the tool is held by one of these blocks, written at the configuration of that moment: brush_line | pen_line | brush_plane | face_plane | none
    switch_lo: float = 0.3
    switch_hi: float = 0.7
    obs_switch: int = 0             # 1: phase flag and the progress left before the change; 2: + the null-space projector under the coming block (at the current configuration)
    switch_end: bool = False        # the episode ends at the change, with the terminal reward switch_value_fn(observation under the new block)


class ComposeEnv:
    def __init__(self, cfg: ComposeConfig):
        self.cfg = cfg
        dev = torch.device(cfg.device)
        self.device = dev
        self.n_envs = cfg.n_envs
        self.kin = make_kin(cfg.robot, cfg.device, cfg.tcp_offset)
        self.n = n = int(self.kin.lmt_lo.shape[0])
        self.lo = self.kin.lmt_lo.to(dev).clone(); self.hi = self.kin.lmt_up.to(dev).clone()
        if cfg.robot == 'xarm7':
            self.lo[1] = max(float(self.lo[1]), math.radians(-117.0)); self.hi[1] = min(float(self.hi[1]), math.radians(116.0))
        self.gen = torch.Generator(device='cpu').manual_seed(cfg.seed)
        B = cfg.n_envs
        self.fam_names = list(cfg.families)
        self.fam_parsed = [parse_family(f) for f in self.fam_names]
        self.fam_tag = torch.tensor([[t in tags for t in TAGS] for _, tags in self.fam_parsed], dtype=torch.bool, device=dev).view(-1, len(TAGS))
        w = torch.tensor(cfg.family_weights if cfg.family_weights else [1.0] * len(self.fam_names))
        self.fam_w = w / w.sum()
        assert cfg.n_sph == 2 and cfg.ineq_obs in ('legacy', 'typed', 'softmin', 'topk')
        # per-env task description
        self.q = torch.zeros((B, n), device=dev)
        self.fam = torch.zeros(B, dtype=torch.long, device=dev)
        self.r_tool = torch.zeros((B, MAXP, 3), device=dev)         # tool points
        self.p_act = torch.zeros((B, MAXP), dtype=torch.bool, device=dev)
        self.eq_type = torch.zeros((B, MAXP), dtype=torch.long, device=dev)   # 0 none, 1 plane, 2 line, 3 sphere, 4 cylinder
        self.s_pt = torch.zeros((B, MAXP, 3), device=dev)           # set reference point
        self.s_dir = torch.zeros((B, MAXP, 3), device=dev)          # plane normal / line direction / cylinder axis
        self.s_rad = torch.zeros((B, MAXP), device=dev)             # sphere / cylinder radius
        self.reg_act = torch.zeros((B, MAXR), dtype=torch.bool, device=dev)
        self.reg_pt = torch.zeros((B, MAXR, 3), device=dev)         # region tool point (tool frame)
        self.reg_c = torch.zeros((B, MAXR, 3), device=dev)          # disc centre
        self.reg_n = torch.zeros((B, MAXR, 3), device=dev)          # disc normal
        self.reg_r = torch.zeros((B, MAXR), device=dev)             # disc radius
        self.sph_c = torch.zeros((B, cfg.n_sph, 3), device=dev)
        self.sph_r = torch.zeros((B, cfg.n_sph), device=dev)
        self.sph_act = torch.zeros((B, cfg.n_sph), dtype=torch.bool, device=dev)
        self.sph_v = torch.zeros((B, cfg.n_sph, 3), device=dev)
        self.m_drift = torch.zeros((B, MAXR), device=dev)
        # generic inequality channels
        self.ch_act = torch.zeros((B, NCH), dtype=torch.bool, device=dev)
        self.ch_a = torch.zeros((B, NCH, 3), device=dev)             # cone/roll: tool-frame direction; wall: normal; band: +-e
        self.ch_c = torch.zeros((B, NCH, 3), device=dev)             # cone/roll: world axis; wall point; band start; ball centre
        self.ch_r = torch.zeros((B, NCH), device=dev)                # cone/roll: cos(theta); band half-width; ball radius
        self.coll = ArmCollision(self.kin, dev) if cfg.robot == 'xarm7' else None
        assert self.coll is not None or not any(tags & {'obs', 'dyn', 'wall'} for _, tags in self.fam_parsed), 'obstacle families need the arm capsules of the xArm7'
        self.prog_type = torch.zeros(B, dtype=torch.long, device=dev)   # 0 linear (dir), 1 angle about axis through centre
        self.prog_dir = torch.zeros((B, 3), device=dev)
        self.prog_c = torch.zeros((B, 3), device=dev)
        self.prog_scale = torch.ones(B, device=dev)
        self.phi0 = torch.zeros(B, device=dev)
        self.phi = torch.zeros(B, device=dev)
        self.steps = torch.zeros(B, dtype=torch.long, device=dev)
        self.done_persistent = torch.zeros(B, dtype=torch.bool, device=dev)
        self.succ_latch = torch.zeros(B, dtype=torch.bool, device=dev)
        self.value_fn = None
        self.sw_kind = torch.zeros(B, dtype=torch.long, device=dev); self.sw_at = torch.ones(B, device=dev); self.sw_done = torch.zeros(B, dtype=torch.bool, device=dev)
        self.sw_nrm = torch.zeros((B, 3), device=dev); self.switch_value_fn = None
        self.exec_fn = None         # optional: (q, q_target) -> q reached; replaces the kinematic integration (compose/dyn_closed.py)
        # trainer compatibility
        self.L0 = torch.full((B,), cfg.L0, device=dev)
        self.goal_xy = torch.zeros((B, 2), device=dev); self.goal_xy[:, 0] = cfg.L0
        self.n_slots = dict(legacy=MAXR, typed=len(TYPED_ORDER), softmin=1, topk=cfg.ineq_k)[cfg.ineq_obs]
        self.obs_dim = (n + n + (n * (n + 1) // 2 if cfg.obs_projector else 0) + (3 * n if cfg.obs_rows else 0) + ((3 * MAXP) * n + 3 * MAXP if cfg.obs_rows_all else 0) + ((3 * MAXP) * 6 + 6 if cfg.obs_task_rows else 0) + n + 1 + self.n_slots * (1 + n) + 1 + 1
                        + (MAXP if cfg.obs_curvature else 0) + (self.n_slots if cfg.obs_drift else 0)
                        + (2 if cfg.obs_feedback else 0) + (3 if cfg.obs_preview > 0 else 0) + (cfg.obs_geo_preview * NCH if cfg.obs_geo_preview > 0 else 0))
        self.q_prev = self.q.clone(); self.phi_prev = self.phi.clone(); self.rho_prev = torch.ones(B, device=dev); self.rate_prev = torch.ones(B, device=dev)
        self.v_prev = torch.zeros((B, n), device=dev)
        self.obs_dim += (2 if cfg.obs_switch >= 1 else 0) + (n * (n + 1) // 2 if cfg.obs_switch == 2 else 0)
        self.act_dim = n + 1

    # ------------------------------------------------------------ kinematics
    def _fk(self, q):
        p, R, J, _ = self.kin.tcp_fk_jac(q)
        return p, R, J

    def _frames(self, q):
        p, R, J = self._fk(q)
        return p, R, J, None

    def _object_xy(self, p=None, R=None):
        return torch.stack([self.phi - self.phi0, torch.zeros_like(self.phi)], 1)

    def set_value_fn(self, fn):
        self.value_fn = fn

    def _points(self, p, R, J, r_tool=None):
        """World positions (B,MAXP,3) and Jacobians (B,MAXP,3,n) of the tool points."""
        rw = torch.einsum('bij,bkj->bki', R, self.r_tool if r_tool is None else r_tool)
        x = p.unsqueeze(1) + rw
        Jx = J[:, None, :3, :] - skew(rw) @ J[:, None, 3:, :]
        return x, Jx

    def _unit(self, v):
        return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    def _eq_rows(self, x, Jx, fields=None):
        """Stacked equality rows A (B,3*MAXP,n) and residuals (B,3*MAXP), zero rows where absent."""
        B = x.shape[0]
        A = torch.zeros((B, MAXP, 3, self.n), device=self.device); res = torch.zeros((B, MAXP, 3), device=self.device)
        eq_type, s_dir, s_pt = (self.eq_type, self.s_dir, self.s_pt) if fields is None else fields     # fields: the blocks of another task on the same points
        d = x - s_pt
        n = s_dir
        # plane: 1 row along the normal
        r_pl = (d * n).sum(-1)
        # line: 2 rows in the normal plane of the direction
        a = torch.tensor([1.0, 0, 0], device=self.device).expand_as(n)
        a = torch.where((n * a).sum(-1, keepdim=True).abs() > 0.9, torch.tensor([0, 1.0, 0], device=self.device).expand_as(n), a)
        e1 = self._unit(torch.cross(n, a, dim=-1)); e2 = torch.cross(n, e1, dim=-1)
        # sphere: radial row
        rad = self._unit(d)
        # cylinder: radial row perpendicular to the axis
        dperp = d - (d * n).sum(-1, keepdim=True) * n
        rad_c = self._unit(dperp)
        t = eq_type
        N1 = torch.where((t == 1).unsqueeze(-1), n, torch.where((t == 3).unsqueeze(-1), rad, torch.where((t == 4).unsqueeze(-1), rad_c, e1)))
        R1 = torch.where(t == 1, r_pl, torch.where(t == 3, d.norm(dim=-1) - self.s_rad,
                         torch.where(t == 4, dperp.norm(dim=-1) - self.s_rad, (d * e1).sum(-1))))
        N2 = e2; R2 = (d * e2).sum(-1)
        act1 = (t > 0); act2 = (t == 2)
        A[:, :, 0] = (N1.unsqueeze(-2) @ Jx).squeeze(-2) * act1.unsqueeze(-1).float()
        A[:, :, 1] = (N2.unsqueeze(-2) @ Jx).squeeze(-2) * act2.unsqueeze(-1).float()
        res[:, :, 0] = R1 * act1.float(); res[:, :, 1] = R2 * act2.float()
        return A.reshape(B, 3 * MAXP, self.n), res.reshape(B, 3 * MAXP)

    def _channels(self, p, R, J):
        """All inequality channels at the current state: margins m (B,NCH), joint-space
        gradients g (B,NCH,n), external drift rates d (B,NCH) and the active mask.
        Inactive channels: m = 1, g = 0.  Cone-type margins are normalised by their
        tolerance (1 - cos theta); distance-type margins by coll_scale."""
        cfg = self.cfg; B = p.shape[0]; dev = self.device
        act = self.ch_act
        m = torch.ones((B, NCH), device=dev); g = torch.zeros((B, NCH, self.n), device=dev); d = torch.zeros((B, NCH), device=dev)
        x, Jx = self._points(p, R, J)
        # cones (tool direction ch_a within the cone of world axis ch_c, cos ch_r): m = (u.n - c)/(1-c), grad = (u x n)^T J_w
        for k in (CH_CONE, CH_ROLL):
            u = torch.einsum('bij,bj->bi', R, self.ch_a[:, k]); n = self.ch_c[:, k]; c = self.ch_r[:, k]
            cu = (u * n).sum(-1); uxn = torch.cross(u, n, dim=-1)
            if cfg.cone_margin == 'angle':
                th = torch.acos(c.clamp(-1, 1)).clamp_min(1e-6)
                ang = torch.acos(cu.clamp(-1 + 1e-7, 1 - 1e-7))
                m[:, k] = (th - ang) / th
                # d ang/dt = -(u x n) . w / sin(ang)
                g[:, k] = (uxn.unsqueeze(1) @ J[:, 3:, :]).squeeze(1) / (torch.sin(ang).clamp_min(math.sin(math.radians(0.5))) * th).unsqueeze(1)
            else:
                sc = (1 - c).clamp_min(1e-6)
                m[:, k] = (cu - c) / sc
                g[:, k] = (uxn.unsqueeze(1) @ J[:, 3:, :]).squeeze(1) / sc.unsqueeze(1)
        # obstacles: spheres and the floor (arm capsules + tool points), wall (half-space)
        if bool(act[:, [CH_SPH0, CH_SPH1, CH_FLOOR, CH_WALL]].any()):
            T = self.kin.link_transforms(self.q)
            ms, gs, ds, mf, gf = self.coll.per_margins(T, self.sph_c, self.sph_r, self.sph_act, cfg.floor_z, extra=x, sph_v=self.sph_v)
            m[:, CH_SPH0:CH_SPH1 + 1] = ms / cfg.coll_scale; g[:, CH_SPH0:CH_SPH1 + 1] = gs / cfg.coll_scale; d[:, CH_SPH0:CH_SPH1 + 1] = ds / cfg.coll_scale
            m[:, CH_FLOOR] = mf / cfg.coll_scale; g[:, CH_FLOOR] = gf / cfg.coll_scale
            mw, gw = self.coll.halfspace(T, self.ch_c[:, CH_WALL], self.ch_a[:, CH_WALL], extra=x)
            m[:, CH_WALL] = mw / cfg.coll_scale; g[:, CH_WALL] = gw / cfg.coll_scale
        # band: r - (x0 - c) . a for a = +e, -e ; ball: R - |x0 - c|
        x0, J0 = x[:, 0], Jx[:, 0]
        for k in (CH_BANDP, CH_BANDM):
            m[:, k] = (self.ch_r[:, k] - ((x0 - self.ch_c[:, k]) * self.ch_a[:, k]).sum(-1)) / cfg.coll_scale
            g[:, k] = -(self.ch_a[:, k].unsqueeze(1) @ J0).squeeze(1) / cfg.coll_scale
        rb = x0 - self.ch_c[:, CH_BALL]
        m[:, CH_BALL] = (self.ch_r[:, CH_BALL] - rb.norm(dim=-1)) / cfg.coll_scale
        g[:, CH_BALL] = -(self._unit(rb).unsqueeze(1) @ J0).squeeze(1) / cfg.coll_scale
        m = torch.where(act, m, torch.ones_like(m)); g = g * act.unsqueeze(-1).float(); d = d * act.float()
        return m, g, d, act

    def _regions(self, p, R, J):
        """Legacy interface: margins and gradients of the two typed slots (cone, collision);
        also sets self.m_drift (B,MAXR)."""
        m, g, d, act = self._channels(p, R, J)
        mo, go, do, ao = self._slots(m, g, d, act, 'legacy')
        self.m_drift = do
        return mo, go

    @staticmethod
    def _group_min(m, g, d, act, idx):
        """Minimum over the channels idx (tuple): margin, gradient, drift and active flag."""
        mm = torch.where(act[:, idx], m[:, idx], torch.full_like(m[:, idx], 9.0))
        mn, k = mm.min(dim=1)
        bi = torch.arange(m.shape[0], device=m.device)
        kk = torch.tensor(idx, device=m.device)[k]
        a = act[:, idx].any(1)
        return torch.where(a, mn, torch.ones_like(mn)), g[bi, kk] * a.unsqueeze(-1).float(), d[bi, kk] * a.float(), a

    def _slots(self, m, g, d, act, mode):
        """Map the channels to observation slots: (m (B,S), g (B,S,n), drift (B,S), act (B,S))."""
        if mode == 'legacy':
            keys = ('cone', 'coll')
        elif mode == 'typed':
            keys = TYPED_ORDER
        else:
            keys = None
        if keys is not None:
            outs = [self._group_min(m, g, d, act, CH_GROUPS[k]) for k in keys]
            return tuple(torch.stack([o[i] for o in outs], 1) for i in range(4))
        if mode == 'softmin':
            tau = self.cfg.ineq_tau
            mm = torch.where(act, m, torch.full_like(m, 9.0))
            w = torch.softmax(-mm / tau, dim=1) * act.float()
            w = w / w.sum(1, keepdim=True).clamp_min(1e-9)
            a = act.any(1)
            ms = -tau * torch.logsumexp(-mm / tau, dim=1)
            return (torch.where(a, ms, torch.ones_like(ms)).unsqueeze(1), (w.unsqueeze(-1) * g).sum(1, keepdim=True),
                    (w * d).sum(1, keepdim=True), a.unsqueeze(1))
        # topk: the K smallest margins, ascending
        K = self.cfg.ineq_k
        mm = torch.where(act, m, torch.full_like(m, 9.0))
        ms, k = mm.sort(dim=1)
        k = k[:, :K]; bi = torch.arange(m.shape[0], device=m.device).view(-1, 1)
        a = act[bi, k]
        return torch.where(a, ms[:, :K], torch.ones_like(ms[:, :K])), g[bi, k], d[bi, k], a

    def _clip(self, v, P, m, g, d):
        """Barrier clip inside the null space: for the clip_k channels with the smallest
        margins (ascending, two passes) enforce g . v + d >= -alpha m by adding the
        smallest multiple of P g that achieves it."""
        cfg = self.cfg
        act = self.ch_act
        if cfg.clip_jl:
            q_bar = 2 * (self.q - self.lo) / (self.hi - self.lo) - 1
            m_jl = (1 - q_bar.abs()) / cfg.jl_scale
            g_jl = torch.diag_embed(-torch.sign(q_bar) * 2 / (self.hi - self.lo)) / cfg.jl_scale
            m = torch.cat([m, m_jl], 1); g = torch.cat([g, g_jl], 1); d = torch.cat([d, torch.zeros_like(m_jl)], 1)
            act = torch.cat([act, torch.ones_like(m_jl, dtype=torch.bool)], 1)
        if cfg.clip_mode == 'hildreth':
            # QP: min |v - v_cmd|^2 over v = v_cmd + sum_i lam_i P g_i, lam >= 0, s.t. g_i.v + d_i >= -alpha (m_i - m_safe);
            # Hildreth's dual coordinate ascent (cyclic, multipliers may decrease again), all channels
            B, K = m.shape
            pg = (P.unsqueeze(1) @ g.unsqueeze(-1)).squeeze(-1)                         # (B,K,n)
            den = (g * pg).sum(-1).clamp_min(1e-6); ok = act & ((g * pg).sum(-1) > 1e-6)
            lam = torch.zeros((B, K), device=self.device)
            b = -(cfg.clip_alpha * (m - cfg.clip_margin) + d)
            for _ in range(cfg.clip_passes):
                for i in range(K):
                    r = b[:, i] - (g[:, i] * v).sum(-1)                                  # residual of constraint i
                    dl = torch.where(ok[:, i], (r / den[:, i]).clamp_min(-lam[:, i]), torch.zeros_like(r))
                    lam[:, i] = lam[:, i] + dl
                    v = v + dl.unsqueeze(1) * pg[:, i]
            return v
        mm = torch.where(act, m, torch.full_like(m, 9.0))
        order = mm.argsort(dim=1)[:, :cfg.clip_k]
        bi = torch.arange(v.shape[0], device=self.device)
        for _ in range(cfg.clip_passes):
            for j in range(cfg.clip_k):
                k = order[:, j]
                gk = g[bi, k]; mk = m[bi, k]; dk = d[bi, k]; ak = act[bi, k]
                pg = (P @ gk.unsqueeze(-1)).squeeze(-1)
                den = (gk * pg).sum(-1)
                viol = (gk * v).sum(-1) + dk + cfg.clip_alpha * (mk - cfg.clip_margin)
                lam = torch.where(ak & (viol < 0) & (den > 1e-6), -viol / den.clamp_min(1e-6), torch.zeros_like(viol))
                v = v + lam.unsqueeze(1) * pg
        return v

    def _projector(self, A):
        """P = I - A^+ A for the active rows (damped least squares), (B,n,n)."""
        if self.cfg.pinv_rtol > 0:
            Ap = torch.linalg.pinv(A, rtol=self.cfg.pinv_rtol)
            return torch.eye(self.n, device=self.device) - Ap @ A, Ap
        AAt = A @ A.transpose(1, 2)
        eye = torch.eye(AAt.shape[1], device=self.device)
        Ap = A.transpose(1, 2) @ torch.linalg.solve(AAt + 1e-6 * eye, torch.eye(AAt.shape[1], device=self.device).expand_as(AAt))
        return torch.eye(self.n, device=self.device) - Ap @ A, Ap

    def _grad_phi(self, p, R, J):
        x, Jx = self._points(p, R, J)
        x0, J0 = x[:, 0], Jx[:, 0]
        lin = self.prog_dir
        r = x0 - self.prog_c
        ax = self.prog_dir
        rp = r - (r * ax).sum(-1, keepdim=True) * ax
        ang = torch.cross(ax, rp, dim=-1) / rp.norm(dim=-1, keepdim=True).clamp_min(1e-6).pow(2)
        g3 = torch.where((self.prog_type == 1).unsqueeze(-1), ang * self.prog_scale.unsqueeze(-1), lin)
        return (g3.unsqueeze(1) @ J0).squeeze(1), x0

    def _phi_of(self, x0, idx=None):
        sl = slice(None) if idx is None else idx
        pc, ax, e1, sc, pt = self.prog_c[sl], self.prog_dir[sl], self.prog_e1[sl], self.prog_scale[sl], self.prog_type[sl]
        lin = ((x0 - pc) * ax).sum(-1)
        r = x0 - pc
        rp = r - (r * ax).sum(-1, keepdim=True) * ax
        e2 = torch.cross(ax, e1, dim=-1)
        ang = torch.atan2((rp * e2).sum(-1), (rp * e1).sum(-1)) * sc
        return torch.where(pt == 1, ang, lin)

    # --------------------------------------------------------------- tasks
    def _sample_tasks(self, rows):
        cfg = self.cfg; dev = self.device; n = rows.shape[0]
        g = self.gen
        fam = torch.multinomial(self.fam_w, n, replacement=True, generator=g).to(dev)
        # start configuration away from the limits
        u = torch.rand((n, self.n), generator=g).to(dev)
        q = self.lo + (self.hi - self.lo) * (cfg.jl_start_margin + (1 - 2 * cfg.jl_start_margin) * u)
        p, R, J = self._fk(q)
        r_tool = torch.zeros((n, MAXP, 3), device=dev); p_act = torch.zeros((n, MAXP), dtype=torch.bool, device=dev)
        eq_type = torch.zeros((n, MAXP), dtype=torch.long, device=dev)
        s_dir = torch.zeros((n, MAXP, 3), device=dev); s_rad = torch.zeros((n, MAXP), device=dev)
        reg_act = torch.zeros((n, MAXR), dtype=torch.bool, device=dev); reg_pt = torch.zeros((n, MAXR, 3), device=dev)
        reg_c = torch.zeros((n, MAXR, 3), device=dev); reg_n = torch.zeros((n, MAXR, 3), device=dev); reg_r = torch.zeros((n, MAXR), device=dev)
        prog_type = torch.zeros(n, dtype=torch.long, device=dev); prog_dir = torch.zeros((n, 3), device=dev)
        prog_c = torch.zeros((n, 3), device=dev); prog_scale = torch.ones(n, device=dev)
        ch_act = torch.zeros((n, NCH), dtype=torch.bool, device=dev); ch_a = torch.zeros((n, NCH, 3), device=dev)
        ch_c = torch.zeros((n, NCH, 3), device=dev); ch_r = torch.zeros((n, NCH), device=dev)
        tagrows = self.fam_tag[fam]                                   # (n, len(TAGS))
        tag = {t: tagrows[:, i] for i, t in enumerate(TAGS)}
        rnd = self._unit(torch.randn((n, 4, 3), generator=g).to(dev))
        h = cfg.brush_half
        for fi, full in enumerate(self.fam_names):
            m = fam == fi
            if not m.any():
                continue
            name, tags = self.fam_parsed[fi]
            idx = m.nonzero().squeeze(1)
            k = idx.shape[0]
            Ri = R[idx]
            nrm = rnd[idx, 0]; ddir = rnd[idx, 1]
            if name.startswith('pen'):
                p_act[idx, 0] = True
            if name.startswith('brush'):
                p_act[idx, 0] = True; p_act[idx, 1] = True
                r_tool[idx, 0] = torch.tensor([-h, 0, 0], device=dev); r_tool[idx, 1] = torch.tensor([h, 0, 0], device=dev)
            if name in ('face_plane', 'face_line'):
                p_act[idx, :3] = True
                r_tool[idx, 0] = torch.tensor([-h, 0, 0], device=dev); r_tool[idx, 1] = torch.tensor([h, 0, 0], device=dev)
                r_tool[idx, 2] = torch.tensor([0, h, 0], device=dev)
            if name in ('pen_plane', 'brush_plane', 'face_plane'):
                eq_type[idx] = torch.where(p_act[idx], torch.ones_like(eq_type[idx]), eq_type[idx])
                if name == 'pen_plane':
                    s_dir[idx, 0] = nrm
                else:   # all points share one plane; its normal must be perpendicular to the point differences
                    e = self._unit(torch.einsum('bij,j->bi', Ri, torch.tensor([1.0, 0, 0], device=dev)))
                    f = self._unit(torch.einsum('bij,j->bi', Ri, torch.tensor([0, 1.0, 0], device=dev)))
                    nn = self._unit(torch.cross(e, f, dim=-1))
                    if name == 'brush_plane':        # free tilt about the edge
                        ang = (torch.rand((k,), generator=g).to(dev) * 2 - 1) * 1.0
                        nn = self._unit(nn * torch.cos(ang).unsqueeze(1) + f * torch.sin(ang).unsqueeze(1))
                    s_dir[idx] = nn.unsqueeze(1).expand(-1, MAXP, -1)
                # progress: a direction inside the plane
                dd = ddir - (ddir * s_dir[idx, 0]).sum(-1, keepdim=True) * s_dir[idx, 0]
                prog_dir[idx] = self._unit(dd)
            if name == 'pen_planes':
                # same tool point in slots 0 and 1, two independent planes through it; progress along their intersection
                p_act[idx, 0] = True; p_act[idx, 1] = True
                eq_type[idx, 0] = 1; eq_type[idx, 1] = 1
                n1 = nrm
                n2 = self._unit(torch.cross(n1, rnd[idx, 3], dim=-1))          # perpendicular to n1 (independent planes)
                tilt = (torch.rand((k,), generator=g).to(dev) * 2 - 1) * 1.0   # make the dihedral angle random (30-150 deg)
                n2 = self._unit(n2 * torch.cos(tilt).unsqueeze(1) + n1 * torch.sin(tilt).unsqueeze(1))
                s_dir[idx, 0] = n1; s_dir[idx, 1] = n2
                ldir = self._unit(torch.cross(n1, n2, dim=-1))
                sgn = torch.where(torch.rand((k,), generator=g).to(dev) < 0.5, -1.0, 1.0).to(dev)
                prog_dir[idx] = ldir * sgn.unsqueeze(1)
            if name in ('pen_line', 'brush_line'):
                eq_type[idx] = torch.where(p_act[idx], torch.full_like(eq_type[idx], 2), eq_type[idx])
                if name == 'brush_line':
                    ddir = self._unit(torch.einsum('bij,j->bi', Ri, torch.tensor([1.0, 0, 0], device=dev)))
                s_dir[idx] = ddir.unsqueeze(1).expand(-1, MAXP, -1)
                sgn = torch.where(torch.rand((k,), generator=g).to(dev) < 0.5, -1.0, 1.0).to(dev)
                prog_dir[idx] = ddir * sgn.unsqueeze(1)
            if name == 'face_line':
                e = self._unit(torch.einsum('bij,j->bi', Ri, torch.tensor([1.0, 0, 0], device=dev)))
                f = self._unit(torch.einsum('bij,j->bi', Ri, torch.tensor([0, 1.0, 0], device=dev)))
                eq_type[idx, 0] = 2; eq_type[idx, 1] = 2; eq_type[idx, 2] = 1
                s_dir[idx, 0] = e; s_dir[idx, 1] = e; s_dir[idx, 2] = self._unit(torch.cross(e, f, dim=-1))
                sgn = torch.where(torch.rand((k,), generator=g).to(dev) < 0.5, -1.0, 1.0).to(dev)
                prog_dir[idx] = e * sgn.unsqueeze(1)
            for tname, slot, tdir_tool in (('cone', CH_CONE, (0, 0, -1.0)), ('roll', CH_ROLL, (1.0, 0, 0))):
                if tname not in tags:
                    continue
                tool_dir = torch.tensor(tdir_tool, device=dev)
                axis_w = self._unit(torch.einsum('bij,j->bi', Ri, tool_dir))
                # cone axis = current axis tilted by a random fraction of the tolerance so the start is not centred
                th = math.radians(cfg.cone_deg_lo) + (math.radians(cfg.cone_deg_hi) - math.radians(cfg.cone_deg_lo)) * torch.rand((k,), generator=g).to(dev)
                tilt = th * 0.5 * torch.rand((k,), generator=g).to(dev)
                perp = self._unit(torch.cross(axis_w, rnd[idx, 2], dim=-1))
                cax = self._unit(axis_w * torch.cos(tilt).unsqueeze(1) + perp * torch.sin(tilt).unsqueeze(1))
                ch_act[idx, slot] = True; ch_a[idx, slot] = tool_dir; ch_c[idx, slot] = cax; ch_r[idx, slot] = torch.cos(th)
                if slot == CH_CONE:      # legacy slot 0
                    reg_act[idx, 0] = True; reg_pt[idx, 0] = tool_dir; reg_n[idx, 0] = cax; reg_r[idx, 0] = torch.cos(th)
            if name == 'pen_sphere':
                p_act[idx, 0] = True; eq_type[idx, 0] = 3
                rad = cfg.sphere_r_lo + (cfg.sphere_r_hi - cfg.sphere_r_lo) * torch.rand((k,), generator=g).to(dev)
                s_rad[idx, 0] = rad
                prog_type[idx] = 1
                centre = p[idx] - rad.unsqueeze(1) * nrm          # tip on the sphere at the start
                prog_c[idx] = centre
                ax = self._unit(torch.cross(nrm, ddir, dim=-1))      # rotation axis perpendicular to the radius
                prog_dir[idx] = ax; prog_scale[idx] = rad
            if name == 'pen_cylinder':
                p_act[idx, 0] = True; eq_type[idx, 0] = 4
                rad = cfg.sphere_r_lo + (cfg.sphere_r_hi - cfg.sphere_r_lo) * torch.rand((k,), generator=g).to(dev)
                s_rad[idx, 0] = rad
                ax = self._unit(ddir - (ddir * nrm).sum(-1, keepdim=True) * nrm)   # axis perpendicular to the radial direction nrm
                s_dir[idx, 0] = ax
                along = torch.rand((k,), generator=g).to(dev) < 0.5
                centre = p[idx] - rad.unsqueeze(1) * nrm
                prog_type[idx] = torch.where(along, 0, 1)
                prog_c[idx] = centre
                prog_dir[idx] = torch.where(along.unsqueeze(1), ax, ax)
                prog_scale[idx] = torch.where(along, torch.ones_like(rad), rad)
        # obstacles: spheres beside the straight progress path of the first tool point, floor always (for _obs families)
        x, _ = self._points(p, R, J, r_tool)
        sph_c = torch.zeros((n, cfg.n_sph, 3), device=dev); sph_r = torch.zeros((n, cfg.n_sph), device=dev)
        sph_act = torch.zeros((n, cfg.n_sph), dtype=torch.bool, device=dev)
        obs_rows = tag['obs'] | tag['dyn']
        dyn_rows = tag['dyn']
        sph_v = torch.zeros((n, cfg.n_sph, 3), device=dev)
        x0 = x[:, 0]
        # straight-path direction for the first point: linear progress uses prog_dir; angular uses the tangent
        tdir = torch.where((prog_type == 1).unsqueeze(1), self._unit(torch.cross(prog_dir, x0 - prog_c, dim=-1)), prog_dir)
        T = self.kin.link_transforms(q)
        if obs_rows.any():
            reg_act[:, 1] = obs_rows
            for k in range(cfg.n_sph):
                on = obs_rows & ((torch.rand((n,), generator=g).to(dev) < 0.5) | (k == 0))
                s_ = 0.1 + 0.2 * torch.rand((n,), generator=g).to(dev)
                rr = cfg.sph_r_lo + (cfg.sph_r_hi - cfg.sph_r_lo) * torch.rand((n,), generator=g).to(dev)
                uu = torch.randn((n, 3), generator=g).to(dev); uu = self._unit(uu - (uu * tdir).sum(-1, keepdim=True) * tdir)
                hh = rr + cfg.sph_gap_lo + (cfg.sph_gap_hi - cfg.sph_gap_lo) * torch.rand((n,), generator=g).to(dev)
                sph_c[:, k] = x0 + s_.unsqueeze(1) * tdir * cfg.L0 + hh.unsqueeze(1) * uu
                sph_r[:, k] = rr; sph_act[:, k] = on
            # the arm must start clear of the spheres: push offending spheres outwards, then drop them
            for _ in range(3):
                mc, _ = self.coll.margin(T, sph_c, sph_r, sph_act, cfg.floor_z, extra=x)
                bad = (mc < 0.02) & obs_rows
                if not bad.any():
                    break
                # move every active sphere of a bad row further from the path along its own offset
                off = sph_c - x[:, :1]
                off_t = off - (off * tdir.unsqueeze(1)).sum(-1, keepdim=True) * tdir.unsqueeze(1)
                sph_c = torch.where(bad.view(-1, 1, 1), sph_c + 0.08 * self._unit(off_t), sph_c)
            mc, _ = self.coll.margin(T, sph_c, sph_r, sph_act, cfg.floor_z, extra=x)
            sph_act = sph_act & (mc >= 0.02).unsqueeze(1)
            # moving obstacles: head towards a random point of the path (crossing it), random speed
            if dyn_rows.any():
                tgt = x0.unsqueeze(1) + (0.05 + 0.3 * torch.rand((n, cfg.n_sph, 1), generator=g).to(dev)) * cfg.L0 * tdir.unsqueeze(1)
                tgt = tgt + 0.05 * torch.randn((n, cfg.n_sph, 3), generator=g).to(dev)
                vdir = self._unit(tgt - sph_c)
                spd = cfg.sph_v_lo + (cfg.sph_v_hi - cfg.sph_v_lo) * torch.rand((n, cfg.n_sph, 1), generator=g).to(dev)
                sph_v = torch.where(dyn_rows.view(-1, 1, 1), vdir * spd, sph_v)
        ch_act[:, CH_SPH0] = sph_act[:, 0]; ch_act[:, CH_SPH1] = sph_act[:, 1]
        ch_act[:, CH_FLOOR] = obs_rows | tag['wall']
        # wall: half-space beside the path of the first point, converging on it at angle beta
        if tag['wall'].any():
            uu = rnd[:, 3]; uu = self._unit(uu - (uu * tdir).sum(-1, keepdim=True) * tdir)
            h = cfg.wall_gap_lo + (cfg.wall_gap_hi - cfg.wall_gap_lo) * torch.rand((n,), generator=g).to(dev)
            beta = math.radians(cfg.wall_deg_hi) * torch.rand((n,), generator=g).to(dev)
            beta = torch.minimum(beta, torch.atan((h - 0.03).clamp_min(0.0) / cfg.L0))       # the path keeps >= 3 cm at the end
            nw = -torch.cos(beta).unsqueeze(1) * uu - torch.sin(beta).unsqueeze(1) * tdir
            cw = x0 + h.unsqueeze(1) * uu
            for _ in range(6):
                mw, _ = self.coll.halfspace(T, cw, nw, extra=x)
                bad = (mw < 0.02) & tag['wall']
                if not bad.any():
                    break
                cw = torch.where(bad.unsqueeze(1), cw + 0.05 * uu, cw)
            mw, _ = self.coll.halfspace(T, cw, nw, extra=x)
            ok = tag['wall'] & (mw >= 0.02)
            ch_act[:, CH_WALL] = ok; ch_a[:, CH_WALL] = nw; ch_c[:, CH_WALL] = cw
        # band: slab |(x0 - start) . e| <= r around the straight path, e in the plane for plane cores
        if tag['band'].any():
            e = self._unit(torch.randn((n, 3), generator=g).to(dev))
            e = torch.where((eq_type[:, 0] == 1).unsqueeze(1), torch.cross(s_dir[:, 0], tdir, dim=-1), e)
            e = torch.where((prog_type == 1).unsqueeze(1), prog_dir, e)
            e = self._unit(e - (e * tdir).sum(-1, keepdim=True) * tdir)
            rb = cfg.band_r_lo + (cfg.band_r_hi - cfg.band_r_lo) * torch.rand((n,), generator=g).to(dev)
            for slot, sg in ((CH_BANDP, 1.0), (CH_BANDM, -1.0)):
                ch_act[:, slot] = tag['band']; ch_a[:, slot] = sg * e; ch_c[:, slot] = x0; ch_r[:, slot] = rb
        # ball: the first point inside a ball around the midpoint of the straight path (linear progress only)
        if tag['ball'].any():
            ex = cfg.ball_extra_lo + (cfg.ball_extra_hi - cfg.ball_extra_lo) * torch.rand((n,), generator=g).to(dev)
            ch_act[:, CH_BALL] = tag['ball'] & (prog_type == 0); ch_c[:, CH_BALL] = x0 + 0.5 * cfg.L0 * tdir; ch_r[:, CH_BALL] = 0.5 * cfg.L0 + ex
        # set reference points pass through the start points; sphere/cylinder centres
        s_pt = x.clone()
        s_pt = torch.where((eq_type >= 3).unsqueeze(-1), prog_c.unsqueeze(1).expand(-1, MAXP, -1), s_pt)
        # progress frame for angular progress
        r0 = x[:, 0] - prog_c
        e1 = self._unit(r0 - (r0 * prog_dir).sum(-1, keepdim=True) * prog_dir)
        for name_, val in (('fam', fam), ('q', q), ('r_tool', r_tool), ('p_act', p_act), ('eq_type', eq_type), ('s_pt', s_pt),
                           ('s_dir', s_dir), ('s_rad', s_rad), ('reg_act', reg_act), ('reg_pt', reg_pt), ('reg_c', reg_c),
                           ('reg_n', reg_n), ('reg_r', reg_r), ('prog_type', prog_type), ('prog_dir', prog_dir),
                           ('prog_c', prog_c), ('prog_scale', prog_scale), ('sph_c', sph_c), ('sph_r', sph_r), ('sph_act', sph_act), ('sph_v', sph_v),
                           ('ch_act', ch_act), ('ch_a', ch_a), ('ch_c', ch_c), ('ch_r', ch_r)):
            getattr(self, name_)[rows] = val
        if not hasattr(self, 'prog_e1'):
            self.prog_e1 = torch.zeros((self.cfg.n_envs, 3), device=dev)
        self.prog_e1[rows] = e1
        self.phi0[rows] = self._phi_of(x[:, 0], rows)
        self.phi[rows] = self.phi0[rows]
        self.steps[rows] = 0; self.done_persistent[rows] = False; self.succ_latch[rows] = False
        self.q_prev[rows] = q; self.phi_prev[rows] = self.phi[rows]; self.rho_prev[rows] = 1.0; self.rate_prev[rows] = 1.0
        if hasattr(self, 'v_prev'):
            self.v_prev[rows] = 0.0
        if cfg.switch_kinds:
            assert all(name == 'pen_plane' for name, _ in self.fam_parsed), 'the changing task starts from the pen--plane core'
            self.r_tool[rows, 1] = torch.tensor([h, 0, 0], device=dev); self.r_tool[rows, 2] = torch.tensor([0, h, 0], device=dev)      # the later brush / plate points (no rows yet)
            self.sw_kind[rows] = torch.randint(len(cfg.switch_kinds), (n,), generator=g).to(dev)
            self.sw_at[rows] = cfg.switch_lo + (cfg.switch_hi - cfg.switch_lo) * torch.rand((n,), generator=g).to(dev)
            self.sw_done[rows] = False; self.sw_nrm[rows] = s_dir[:, 0]

    def _switch_fields(self, x):
        """The equality blocks after the change, written at the tool points x (B,MAXP,3): types, directions, reference points.
        The tip keeps its straight path: lines are parallel to the progress direction, planes to the plane of the first part."""
        et = torch.zeros_like(self.eq_type); sd = torch.zeros_like(self.s_dir)
        for i, name in enumerate(self.cfg.switch_kinds):
            m = self.sw_kind == i
            npt, typ = dict(none=(1, 1), pen_line=(1, 2), brush_line=(2, 2), brush_plane=(2, 1), face_plane=(3, 1))[name]
            et[m, :npt] = typ; sd[m, :npt] = (self.prog_dir if typ == 2 else self.sw_nrm)[m].unsqueeze(1)
        return et, sd, x.clone()

    # ------------------------------------------------------------- obs/step
    def _obs(self):
        cfg = self.cfg
        p, R, J = self._fk(self.q)
        x, Jx = self._points(p, R, J)
        A, res = self._eq_rows(x, Jx)
        P, Ap = self._projector(A)
        gphi, x0 = self._grad_phi(p, R, J)
        pg = gphi if cfg.interface in ('e2e', 'task') else (P @ gphi.unsqueeze(-1)).squeeze(-1)
        rate = pg.norm(dim=1, keepdim=True)
        pg_dir = pg / rate.clamp_min(1e-6)
        pg_obs = [pg_dir, rate] if not cfg.obs_pg_raw else [gphi / gphi.norm(dim=1, keepdim=True).clamp_min(1e-6), gphi.norm(dim=1, keepdim=True)]
        mc, gc, dc, ac = self._channels(p, R, J)
        m, gm, dm, am = self._slots(mc, gc, dc, ac, cfg.ineq_obs)
        self.m_drift = dm
        pgm = (P.unsqueeze(1) @ gm.unsqueeze(-1)).squeeze(-1)
        pgm = pgm / pgm.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        ract = am.float()
        m_obs = torch.where(am, m.clamp(-1, 1), torch.ones_like(m))
        q_bar = 2 * (self.q - self.lo) / (self.hi - self.lo) - 1
        iu = torch.triu_indices(self.n, self.n, device=self.device)
        parts = [q_bar, 1 - q_bar.abs()]
        if cfg.obs_projector:
            parts.append(P[:, iu[0], iu[1]])
        if cfg.obs_rows:
            parts.append(A[:, :3].reshape(A.shape[0], -1))
        if cfg.obs_rows_all:
            parts += [A.reshape(A.shape[0], -1), (res / cfg.drift_tol).clamp(-3, 3)]
        if cfg.obs_task_rows or cfg.interface == 'task':
            JJt = J @ J.transpose(1, 2)
            Jp = J.transpose(1, 2) @ torch.linalg.solve(JJt + 1e-6 * torch.eye(6, device=self.device), torch.eye(6, device=self.device).expand_as(JJt))
            self._Jp = Jp
        if cfg.obs_task_rows:      # A = T J and grad Phi = t J for the tool twist, so T = A J^+ and t = grad Phi J^+
            tphi = (gphi.unsqueeze(1) @ Jp).squeeze(1)
            parts += [(A @ Jp).reshape(A.shape[0], -1), tphi / tphi.norm(dim=1, keepdim=True).clamp_min(1e-6)]
        parts += pg_obs + [m_obs, (pgm * ract.unsqueeze(-1)).reshape(A.shape[0], -1),
                  (res.norm(dim=1) / cfg.drift_tol).unsqueeze(1),
                  ((self.phi - self.phi0) / cfg.L0).unsqueeze(1)]
        if cfg.obs_drift:
            parts.append((self.m_drift * ract).clamp(-5, 5))
        if cfg.obs_curvature:
            # direction of each point's motion under the projected progress velocity, and the normal
            # curvature of its set along that direction: 0 for planes/lines, 1/R on a sphere,
            # (1 - (t.a)^2)/R on a cylinder
            tdir = (Jx @ pg_dir.view(-1, 1, self.n, 1)).squeeze(-1)
            tdir = tdir / tdir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            ta = (tdir * self.s_dir).sum(-1)
            inv_r = 1.0 / self.s_rad.clamp_min(1e-3)
            kap = torch.where(self.eq_type == 3, inv_r, torch.where(self.eq_type == 4, (1 - ta ** 2) * inv_r, torch.zeros_like(inv_r)))
            parts.append(kap * cfg.L0 * self.p_act.float())
        if cfg.obs_feedback:
            ratio = ((self.q - self.q_prev).abs().amax(dim=1) / (cfg.dt * cfg.qd_max * self.rho_prev.clamp_min(0.05))).clamp(0, 1)
            pfb = ((self.phi - self.phi_prev) / (cfg.dt * cfg.qd_max * self.rate_prev.clamp_min(1e-3))).clamp(-1, 1)
            parts.append(torch.stack([ratio, pfb], 1))
        if cfg.obs_preview > 0:
            parts.append(self._preview(cfg.obs_preview, rate.squeeze(1)))
        if cfg.obs_geo_preview > 0:
            tdir0 = (Jx[:, 0] @ pg_dir.unsqueeze(-1)).squeeze(-1)
            parts.append(self._geo_preview(x0, tdir0 / tdir0.norm(dim=-1, keepdim=True).clamp_min(1e-6)))
        if cfg.obs_switch:
            left = ((self.sw_at - (self.phi - self.phi0) / cfg.L0) * (~self.sw_done).float()).clamp(0, 1)
            parts.append(torch.stack([self.sw_done.float(), left], 1))
            if cfg.obs_switch == 2:
                A_next, _ = self._eq_rows(x, Jx, self._switch_fields(x)); P_next, _ = self._projector(A_next)
                P_next = torch.where(self.sw_done.view(-1, 1, 1), P, P_next)
                parts.append(P_next[:, iu[0], iu[1]])
        self.rate_prev = rate.squeeze(1).detach().clone()
        self._cache = (P, Ap, A, res, x0, mc, gc, dc); self._pg_dir = pg_dir
        return torch.cat(parts, 1)

    def _atacom_velocity(self, u, A, res, mc, gc):
        """Joint velocity (B,n) of the ATACOM action mapping for the action u (B,n) in [-1,1]; only the first
        d = n - E entries are used, E being the number of equality rows of the task.
        Constraints: equality rows l(q) = res (Jacobian A); inequalities k(q) <= 0: joint limits (2 n rows, radians)
        and the active inequality channels (k = -m, Jacobian -g).  Slack mu = max(-k, tol), slack dynamics
        mu_dot = beta mu u_mu, so J_u = [[J_k, beta diag(mu)], [A, 0]] and c = [k + mu; res].
        Control [u_s; u_mu] = -lambda J_u^+ c + B alpha with B an orthonormal basis of ker J_u rotated (Procrustes)
        towards the first d joint axes; the joint part is scaled uniformly into the velocity limits."""
        cfg = self.cfg; dev = self.device; B = u.shape[0]; nq = self.n
        q = self.q
        dj = cfg.atacom_jl_margin * (self.hi - self.lo)
        k_jl = torch.cat([q - self.hi + dj, self.lo - q + dj], 1); J_jl = torch.cat([torch.eye(nq, device=dev), -torch.eye(nq, device=dev)], 0).expand(B, 2 * nq, nq)
        act = self.ch_act
        k_ch = torch.where(act, -mc * cfg.coll_scale, -torch.ones_like(mc)); J_ch = -gc * cfg.coll_scale * act.unsqueeze(-1).float()
        k = torch.cat([k_jl, k_ch], 1); Jk = torch.cat([J_jl, J_ch], 1); K = k.shape[1]
        mu = (-k).clamp_min(cfg.atacom_tol)
        row_on = A.norm(dim=-1) > 1e-9; E = row_on.sum(1)
        v = torch.zeros((B, nq), device=dev)
        for e in torch.unique(E).tolist():
            idx = torch.nonzero(E == e).squeeze(1); n = idx.shape[0]; d = nq - e
            Ae = A[idx]; re = res[idx]
            if e > 0:      # gather the active rows (their number is e for every member of the group)
                order = torch.argsort(row_on[idx].float(), dim=1, descending=True, stable=True)[:, :e]
                Ae = torch.gather(Ae, 1, order.unsqueeze(-1).expand(n, e, nq)); re = torch.gather(re, 1, order)
            else:
                Ae = Ae[:, :0]; re = re[:, :0]
            if nq + K > 32:
                us, sc = self._atacom_reduced(u[idx, :d], Jk[idx], k[idx], mu[idx], Ae, re)
            else:
                Ju = torch.zeros((n, K + e, nq + K), device=dev)
                Ju[:, :K, :nq] = Jk[idx]; Ju[:, :K, nq:] = torch.diag_embed(cfg.atacom_beta * mu[idx]); Ju[:, K:, :nq] = Ae
                c = torch.cat([k[idx] + mu[idx], re], 1)
                U_, S_, Vh = torch.linalg.svd(Ju, full_matrices=True)
                Sinv = torch.where(S_ > 1e-6, 1.0 / S_, torch.zeros_like(S_))
                pinv_c = (Vh[:, :K + e].transpose(1, 2) @ (Sinv.unsqueeze(-1) * (U_.transpose(1, 2) @ c.unsqueeze(-1)))).squeeze(-1)
                Bn = Vh[:, K + e:].transpose(1, 2)                                   # (n, nq+K, d) orthonormal basis of the kernel
                if d > 0:
                    T = torch.zeros((nq + K, d), device=dev); T[:d, :d] = torch.eye(d, device=dev)
                    W, _, Zh = torch.linalg.svd(Bn.transpose(1, 2) @ T)
                    Bn = Bn @ (W @ Zh)
                    us = (Bn @ (u[idx, :d] * cfg.qd_max).unsqueeze(-1)).squeeze(-1)[:, :nq]
                else:
                    us = torch.zeros((n, nq), device=dev)
                sc = pinv_c[:, :nq]
            us = us / (us.abs().amax(dim=1, keepdim=True) / cfg.qd_max).clamp_min(1.0)
            corr = -cfg.atacom_lambda * sc
            vv = us + corr
            v[idx] = vv / (vv.abs().amax(dim=1, keepdim=True) / cfg.qd_max).clamp_min(1.0)
        return v

    def _atacom_reduced(self, ud, Jk, k, mu, Ae, re):
        """The joint part of the two terms of _atacom_velocity from n x n matrices, for chains whose J_u has more than
        32 columns (the batched SVD of the GPU stops there and falls back to one matrix at a time).
        With M = beta diag(mu): ker J_u = {(s, -M^-1 J_k s) : A s = 0}, and the least-norm solution of J_u x = c minimises
        |s|^2 + |M^-1 (c_k - J_k s)|^2 subject to A s = c_e.  ud (n,d), Jk (n,K,nq), k, mu (n,K), Ae (n,e,nq), re (n,e).
        Returns the tangential joint velocity (n,nq) before scaling and the joint part (n,nq) of J_u^+ c."""
        cfg = self.cfg; n, e, nq = Ae.shape; d = nq - e; dd = torch.float64
        Mi = 1.0 / (cfg.atacom_beta * mu.to(dd)); JkM = Jk.to(dd) * Mi.unsqueeze(-1); A = Ae.to(dd)
        H = torch.eye(nq, device=self.device, dtype=dd) + JkM.transpose(1, 2) @ JkM
        g = JkM.transpose(1, 2) @ (Mi * (k + mu).to(dd)).unsqueeze(-1)
        L = torch.linalg.cholesky(H); s = torch.cholesky_solve(g, L)
        if e > 0:
            HA = torch.cholesky_solve(A.transpose(1, 2), L)
            lam = torch.linalg.pinv(A @ HA, hermitian=True) @ (A @ s - re.to(dd).unsqueeze(-1))
            s = s - HA @ lam
            N = torch.linalg.svd(A, full_matrices=True)[2][:, e:].transpose(1, 2)        # (n,nq,d) basis of ker A
        else:
            N = torch.eye(nq, device=self.device, dtype=dd).expand(n, nq, nq)
        if d == 0:
            return torch.zeros((n, nq), device=self.device), s.squeeze(-1).float()
        w, V = torch.linalg.eigh(N.transpose(1, 2) @ H @ N)
        Bq = N @ (V * w.rsqrt().unsqueeze(1)) @ V.transpose(1, 2)        # joint rows of an orthonormal basis of ker J_u
        W, _, Zh = torch.linalg.svd(Bq[:, :d].transpose(1, 2))
        us = (Bq @ (W @ Zh) @ (ud.to(dd) * cfg.qd_max).unsqueeze(-1)).squeeze(-1)
        return us.float(), s.squeeze(-1).float()

    def _geo_preview(self, x0, tdir):
        """Geometric preview (B, n*NCH): for each of the first n offsets in geo_preview_ds, the point margins of every
        inequality channel evaluated at x0 + delta * tdir (the first tool point moved along its current direction of
        motion).  Spheres, floor, wall, band and ball are point-geometric; the cone channels do not depend on the
        point and are reported as 1.  Inactive channels are 1; values are clipped to [-1, 2].  No robot model is
        involved, so this is what the path ahead will meet, not what the arm will do."""
        cfg = self.cfg; B = x0.shape[0]; out = []
        for delta in cfg.geo_preview_ds[:cfg.obs_geo_preview]:
            xf = x0 + delta * tdir
            m = torch.ones((B, NCH), device=self.device)
            for k, j in ((CH_SPH0, 0), (CH_SPH1, 1)):
                m[:, k] = ((xf - self.sph_c[:, j]).norm(dim=-1) - self.sph_r[:, j]) / cfg.coll_scale
            m[:, CH_FLOOR] = (xf[:, 2] - cfg.floor_z) / cfg.coll_scale
            m[:, CH_WALL] = ((xf - self.ch_c[:, CH_WALL]) * self.ch_a[:, CH_WALL]).sum(-1) / cfg.coll_scale
            for k in (CH_BANDP, CH_BANDM):
                m[:, k] = (self.ch_r[:, k] - ((xf - self.ch_c[:, k]) * self.ch_a[:, k]).sum(-1)) / cfg.coll_scale
            m[:, CH_BALL] = (self.ch_r[:, CH_BALL] - (xf - self.ch_c[:, CH_BALL]).norm(dim=-1)) / cfg.coll_scale
            m = torch.where(self.ch_act, m, torch.ones_like(m)).clamp(-1, 2)
            out.append(m)
        return torch.cat(out, 1)

    def _law_velocity(self, q):
        """Clipped progress law at q (self.q must equal q): velocity (B,n) and the attainable rate |P grad Phi|."""
        cfg = self.cfg
        p, R, J = self._fk(q); x, Jx = self._points(p, R, J)
        A, res = self._eq_rows(x, Jx); P, Ap = self._projector(A)
        gphi, x0 = self._grad_phi(p, R, J)
        pg = (P @ gphi.unsqueeze(-1)).squeeze(-1); rate = pg.norm(dim=1)
        v = pg / rate.clamp_min(1e-6).unsqueeze(1) * cfg.qd_max
        v = v - cfg.k_hold * (Ap @ res.unsqueeze(-1)).squeeze(-1)
        mc, gc, dc, _ = self._channels(p, R, J)
        v = self._clip(v, P, mc, gc, dc)
        v = v / (v.abs().amax(dim=1, keepdim=True) / cfg.qd_max).clamp_min(1.0)
        return v, rate, mc, x0

    def _preview(self, H, rate0):
        """Roll the clipped progress law H steps ahead from the current state (obstacles move too):
        (progress gain / attainable gain, min active margin, final speed ratio), (B,3)."""
        cfg = self.cfg
        q_save, sph_save = self.q, self.sph_c
        q = self.q.clone(); sph = self.sph_c.clone()
        phi_start = self.phi
        mmin = torch.ones(q.shape[0], device=self.device); ratio = torch.ones_like(mmin)
        for h in range(H):
            self.q = q; self.sph_c = sph
            v, rate, mc, x0 = self._law_velocity(q)
            q_try = (q + cfg.dt * v).clamp(self.lo, self.hi)
            self.q = q_try
            p_t, R_t, J_t = self._fk(q_try); m_t, _, _, a_t = self._channels(p_t, R_t, J_t)
            m_next = torch.where(a_t, m_t, torch.full_like(m_t, 9.0)).min(1).values
            v = torch.where((m_next < 0.5 * cfg.clip_margin).unsqueeze(1), torch.zeros_like(v), v)
            q = (q + cfg.dt * v).clamp(self.lo, self.hi); sph = sph + cfg.dt * self.sph_v
            ratio = v.abs().amax(dim=1) / cfg.qd_max
            mmin = torch.minimum(mmin, torch.where(self.ch_act, mc, torch.ones_like(mc)).min(1).values)
        self.q = q; p, R, J = self._fk(q); x, _ = self._points(p, R, J)
        gain = (self._phi_of(x[:, 0]) - phi_start) / (H * cfg.dt * cfg.qd_max * rate0.clamp_min(1e-3))
        self.q = q_save; self.sph_c = sph_save
        return torch.stack([gain.clamp(-1, 1), mmin.clamp(-1, 1), ratio], 1)

    def reset(self):
        self._sample_tasks(torch.arange(self.cfg.n_envs, device=self.device))
        return self._obs()

    def step(self, actions, auto_reset=True):
        cfg = self.cfg; B = cfg.n_envs
        a = actions.clamp(-1, 1).to(self.device)
        active = ~self.done_persistent
        P, Ap, A, res, x0, mc, gc, dc = self._cache
        u = a[:, :self.n]
        xi = u / u.norm(dim=1, keepdim=True).clamp_min(1e-6)
        rho = 0.5 * (a[:, self.n] + 1)
        e2e = cfg.interface in ('e2e', 'task'); atacom = cfg.interface == 'atacom'
        if atacom:
            v = self._atacom_velocity(u, A, res, mc, gc)
            e2e = not cfg.atacom_newton          # no projection, no hold; Newton correction only if asked for
        else:
            if cfg.interface == 'task':
                v = (self._Jp @ a[:, :6].unsqueeze(-1)).squeeze(-1)
            elif e2e:
                v = xi
            else:
                v = (P @ (xi if cfg.act_residual <= 0 else self._pg_dir + cfg.act_residual * u).unsqueeze(-1)).squeeze(-1)
            v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-6) * (rho * cfg.qd_max).unsqueeze(1)
        # hold the constraint: cancel the residual through the rows' pseudo-inverse
        if not e2e and not atacom:
            v = v - cfg.k_hold * (Ap @ res.unsqueeze(-1)).squeeze(-1)
        if cfg.ineq_clip:
            v = self._clip(v, P, mc, gc, dc)
            v = v / (v.abs().amax(dim=1, keepdim=True) / cfg.qd_max).clamp_min(1.0)   # uniform scaling keeps the barrier conditions
            for it in range(cfg.clip_check):     # second-order safety: the linear barrier misses the curvature of the margins
                q_try = (self.q + cfg.dt * v).clamp(self.lo, self.hi)
                q_save = self.q; self.q = q_try
                p_t, R_t, J_t = self._fk(q_try); m_t, _, _, a_t = self._channels(p_t, R_t, J_t)
                self.q = q_save
                m_next = torch.where(a_t, m_t, torch.full_like(m_t, 9.0)).min(1).values
                bad = (m_next < 0.5 * cfg.clip_margin).unsqueeze(1)
                v = torch.where(bad, 0.5 * v if it < cfg.clip_check - 1 else torch.zeros_like(v), v)   # last resort: stand still
        else:
            v = v.clamp(-cfg.qd_max, cfg.qd_max)
        if cfg.acc_max > 0:      # bound on the change of the realised joint velocity (v_prev: realised velocity of the last step)
            vc = self.v_prev + (v - self.v_prev).clamp(-cfg.acc_max * cfg.dt, cfg.acc_max * cfg.dt)
            if not e2e and not atacom:      # back into the null space; the component of v along the rows (the hold term) is kept
                vc = vc - (Ap @ (A @ (vc - v).unsqueeze(-1))).squeeze(-1)
            v = vc
        q_new = (self.q + cfg.dt * v).clamp(self.lo, self.hi)
        # Newton projection back onto the constraint set (removes the second-order drift of the Euler step)
        for _ in range(0 if e2e else 2):
            p2, R2, J2 = self._fk(q_new)
            x2, Jx2 = self._points(p2, R2, J2)
            A2, res2 = self._eq_rows(x2, Jx2)
            _, Ap2 = self._projector(A2)
            q_new = (q_new - (Ap2 @ res2.unsqueeze(-1)).squeeze(-1)).clamp(self.lo, self.hi)
        if self.exec_fn is not None:
            q_new = self.exec_fn(self.q, q_new)
        frozen = self.succ_latch & active
        self.sph_c = self.sph_c + cfg.dt * self.sph_v * (active & ~frozen).view(-1, 1, 1).float()
        q_new = torch.where((active & ~frozen).unsqueeze(1), q_new, self.q)
        if cfg.acc_max > 0:
            self.v_prev = (q_new - self.q) / cfg.dt
        self.q_prev = self.q; self.phi_prev = self.phi; self.rho_prev = rho
        self.q = q_new
        p, R, J = self._fk(self.q)
        x, Jx = self._points(p, R, J)
        _, res_new = self._eq_rows(x, Jx)
        m, _, _, act = self._channels(p, R, J)
        q_bar = 2 * (self.q - self.lo) / (self.hi - self.lo) - 1
        died_jl = (q_bar.abs() > 1 - cfg.jl_margin_death).any(1)
        died_drift = res_new.norm(dim=1) > cfg.drift_tol
        viol = act & (m < 0)
        died_reg = viol.any(1)
        died_cone = viol[:, [CH_CONE, CH_ROLL]].any(1); died_obs = viol[:, [CH_SPH0, CH_SPH1, CH_FLOOR, CH_WALL]].any(1)
        died_tol = viol[:, [CH_BANDP, CH_BANDM, CH_BALL]].any(1)
        died = (died_jl | died_drift | died_reg) & active & ~frozen
        phi_old = self.phi
        self.phi = self._phi_of(x[:, 0])
        prog = (self.phi - phi_old) / cfg.L0
        success = (self.phi - self.phi0 >= cfg.L0) & active
        due = torch.zeros_like(active)
        if cfg.switch_kinds:                       # the change: the new blocks pass through the tool points of this moment
            due = active & ~frozen & ~died & ~self.sw_done & (self.phi - self.phi0 >= self.sw_at * cfg.L0)
            if due.any():
                et, sd, sp = self._switch_fields(x); d3 = due.view(-1, 1, 1)
                self.eq_type = torch.where(due.unsqueeze(1), et, self.eq_type); self.p_act = torch.where(due.unsqueeze(1), et > 0, self.p_act)
                self.s_dir = torch.where(d3, sd, self.s_dir); self.s_pt = torch.where(d3, sp, self.s_pt); self.sw_done = self.sw_done | due
        newly = success & ~self.succ_latch
        self.succ_latch |= success
        move = active & ~frozen & ~died
        reward = torch.where(move, prog, torch.zeros_like(prog)) + newly.float() * cfg.success_reward
        term = died                                # success freezes the episode (trainer convention) until truncation
        self.steps += 1
        trunc = (self.steps >= cfg.max_steps) & active
        self.done_persistent |= term | trunc
        info = dict(success=self.succ_latch & active, died_jl=died_jl & active & ~frozen,
                    died_coll=died_obs & active & ~frozen, died_ws=died_cone & active & ~frozen, died_tol=died_tol & active & ~frozen,
                    died_drift=died_drift & active & ~frozen, fam=self.fam,
                    progress=(self.phi - self.phi0) / cfg.L0)
        obs_pre = self._obs()                      # observation at the terminal state, before any reset
        if cfg.switch_end and due.any():           # the first part alone: the value of the state handed to the next block closes the episode
            v_next = self.switch_value_fn(obs_pre) if self.switch_value_fn is not None else torch.zeros_like(reward)
            reward = reward + torch.where(due, v_next, torch.zeros_like(v_next)) * cfg.success_reward; term = term | due; self.done_persistent |= due
        info['terminal_obs'] = obs_pre
        info['episode_done'] = term | trunc
        if auto_reset:
            rows = self.done_persistent.nonzero().squeeze(1)
            if rows.numel():
                self._sample_tasks(rows)
            self.done_persistent[:] = False
            obs = self._obs() if rows.numel() else obs_pre
        else:
            obs = obs_pre
        return obs, reward / cfg.success_reward, term, trunc, info
