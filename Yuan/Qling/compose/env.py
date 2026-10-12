"""Constraint-agnostic null-space environment on the xArm7.

A task is a composition of basic constraints (p_i, S_i) on tool points plus
a progress function Phi(q) to increase along the admissible motion.  The
policy commands a joint velocity; the environment projects it onto the null
space of the stacked equality rows (and holds the constraint with a small
feedback), so the policy never has to know the constraint's algebra -- it
sees only canonical quantities:

  q (normalised), joint-limit margins, the null-space projector P (28 numbers),
  the projected progress gradient P grad Phi (direction + attainable rate),
  region margins with their projected gradients, and the constraint drift.

Deaths: a joint at its limit, a region margin below zero (tolerance left),
constraint drift above tolerance.  Success: progress reaches L0.

Families (how the sets are placed through the tool points at the start):
  pen_plane, pen_line, pen_line_cone, pen_sphere, pen_cylinder,
  brush_plane, brush_line, face_plane.
"""
from __future__ import annotations

import math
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
# suffix '_obs' adds the collision channel (spheres beside the path + floor); suffixes combine: 'brush_line_cone_obs'
MAXP = 3            # tool points per task
MAXR = 2            # region (inequality) slots


@dataclass
class ComposeConfig:
    n_envs: int = 4096
    device: str = 'cuda'
    seed: int = 0
    dt: float = 0.05
    max_steps: int = 200
    families: tuple = FAMILIES
    family_weights: tuple = ()
    qd_max: float = 1.57            # rad/s per joint (half the xArm7 limit)
    tcp_offset: float = 0.15
    L0: float = 0.40                # progress length of a task [m] (angle*R for curved sets)
    drift_tol: float = 3e-3
    jl_margin_death: float = 0.001  # |q_bar| > 1 - this
    jl_start_margin: float = 0.15   # start configurations keep this far from the limits
    k_hold: float = 5.0             # constraint feedback gain [1/s]
    brush_half: float = 0.04        # half edge length of the brush / face
    cone_d: float = 0.10            # axis point distance
    cone_deg_lo: float = 5.0
    cone_deg_hi: float = 20.0
    sphere_r_lo: float = 0.15
    sphere_r_hi: float = 0.35
    success_reward: float = 2.0
    obs_projector: bool = True
    obs_rows: bool = False          # raw constraint rows instead of (or in addition to) the projector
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
    start_mode: str = 'wp0'         # trainer compatibility
    eps_cand: float = 0.0
    goal_eps: float = 0.05


class ComposeEnv:
    def __init__(self, cfg: ComposeConfig):
        self.cfg = cfg
        dev = torch.device(cfg.device)
        self.device = dev
        self.n = 7
        self.n_envs = cfg.n_envs
        self.kin = BatchedChainKinematics('xarm7', device=cfg.device, dtype=torch.float32, tcp_offset=cfg.tcp_offset)
        self.lo = self.kin.lmt_lo.to(dev).clone(); self.hi = self.kin.lmt_up.to(dev).clone()
        self.lo[1] = max(float(self.lo[1]), math.radians(-117.0)); self.hi[1] = min(float(self.hi[1]), math.radians(116.0))
        self.gen = torch.Generator(device='cpu').manual_seed(cfg.seed)
        B = cfg.n_envs
        self.fam_names = list(cfg.families)
        w = torch.tensor(cfg.family_weights if cfg.family_weights else [1.0] * len(self.fam_names))
        self.fam_w = w / w.sum()
        # per-env task description
        self.q = torch.zeros((B, 7), device=dev)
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
        self.coll = ArmCollision(self.kin, dev)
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
        # trainer compatibility
        self.L0 = torch.full((B,), cfg.L0, device=dev)
        self.goal_xy = torch.zeros((B, 2), device=dev); self.goal_xy[:, 0] = cfg.L0
        self.obs_dim = (7 + 7 + (28 if cfg.obs_projector else 0) + (3 * 7 if cfg.obs_rows else 0) + 7 + 1 + MAXR * (1 + 7) + 1 + 1
                        + (MAXP if cfg.obs_curvature else 0) + (MAXR if cfg.obs_drift else 0))
        self.act_dim = 8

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
        """World positions (B,MAXP,3) and Jacobians (B,MAXP,3,7) of the tool points."""
        rw = torch.einsum('bij,bkj->bki', R, self.r_tool if r_tool is None else r_tool)
        x = p.unsqueeze(1) + rw
        Jx = J[:, None, :3, :] - skew(rw) @ J[:, None, 3:, :]
        return x, Jx

    def _unit(self, v):
        return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    def _eq_rows(self, x, Jx):
        """Stacked equality rows A (B,3*MAXP,7) and residuals (B,3*MAXP), zero rows where absent."""
        B = x.shape[0]
        A = torch.zeros((B, MAXP, 3, 7), device=self.device); res = torch.zeros((B, MAXP, 3), device=self.device)
        d = x - self.s_pt
        n = self.s_dir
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
        t = self.eq_type
        N1 = torch.where((t == 1).unsqueeze(-1), n, torch.where((t == 3).unsqueeze(-1), rad, torch.where((t == 4).unsqueeze(-1), rad_c, e1)))
        R1 = torch.where(t == 1, r_pl, torch.where(t == 3, d.norm(dim=-1) - self.s_rad,
                         torch.where(t == 4, dperp.norm(dim=-1) - self.s_rad, (d * e1).sum(-1))))
        N2 = e2; R2 = (d * e2).sum(-1)
        act1 = (t > 0); act2 = (t == 2)
        A[:, :, 0] = (N1.unsqueeze(-2) @ Jx).squeeze(-2) * act1.unsqueeze(-1).float()
        A[:, :, 1] = (N2.unsqueeze(-2) @ Jx).squeeze(-2) * act2.unsqueeze(-1).float()
        res[:, :, 0] = R1 * act1.float(); res[:, :, 1] = R2 * act2.float()
        return A.reshape(B, 3 * MAXP, 7), res.reshape(B, 3 * MAXP)

    def _regions(self, p, R, J):
        """Cone margins (B,MAXR) and their joint-space gradients (B,MAXR,7):
        the tool direction reg_pt (tool frame, unit) must stay within the cone
        of axis reg_n and cos(half-angle) reg_r:  m = u . n - cos(theta),
        normalised by 1 - cos(theta).  u_dot = omega x u -> grad = (n x u)^T J_w."""
        u = torch.einsum('bij,bkj->bki', R, self.reg_pt)                       # (B,MAXR,3) world direction
        n = self.reg_n
        c = (u * n).sum(-1)
        m = (c - self.reg_r) / (1 - self.reg_r).clamp_min(1e-6)
        g3 = torch.cross(u, n, dim=-1) / (1 - self.reg_r).clamp_min(1e-6).unsqueeze(-1)   # dm/dt = n.(w x u) = w.(u x n)
        gm = (g3.unsqueeze(-2) @ J[:, None, 3:, :]).squeeze(-2)
        # slot 1: collision margin (capsules + tool points vs spheres and the floor), in units of coll_scale
        if bool(self.reg_act[:, 1].any()):
            T = self.kin.link_transforms(self.q)
            x, _ = self._points(p, R, J)
            mc, gc, dr = self.coll.margin(T, self.sph_c, self.sph_r, self.sph_act, self.cfg.floor_z, extra=x, sph_v=self.sph_v)
            m = m.clone(); gm = gm.clone()
            m[:, 1] = mc / self.cfg.coll_scale; gm[:, 1] = gc / self.cfg.coll_scale
            self.m_drift = torch.zeros_like(m); self.m_drift[:, 1] = dr / self.cfg.coll_scale
        return m, gm

    def _projector(self, A):
        """P = I - A^+ A for the active rows (damped least squares), (B,7,7)."""
        AAt = A @ A.transpose(1, 2)
        eye = torch.eye(AAt.shape[1], device=self.device)
        Ap = A.transpose(1, 2) @ torch.linalg.solve(AAt + 1e-6 * eye, torch.eye(AAt.shape[1], device=self.device).expand_as(AAt))
        return torch.eye(7, device=self.device) - Ap @ A, Ap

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
        u = torch.rand((n, 7), generator=g).to(dev)
        q = self.lo + (self.hi - self.lo) * (cfg.jl_start_margin + (1 - 2 * cfg.jl_start_margin) * u)
        p, R, J = self._fk(q)
        r_tool = torch.zeros((n, MAXP, 3), device=dev); p_act = torch.zeros((n, MAXP), dtype=torch.bool, device=dev)
        eq_type = torch.zeros((n, MAXP), dtype=torch.long, device=dev)
        s_dir = torch.zeros((n, MAXP, 3), device=dev); s_rad = torch.zeros((n, MAXP), device=dev)
        reg_act = torch.zeros((n, MAXR), dtype=torch.bool, device=dev); reg_pt = torch.zeros((n, MAXR, 3), device=dev)
        reg_c = torch.zeros((n, MAXR, 3), device=dev); reg_n = torch.zeros((n, MAXR, 3), device=dev); reg_r = torch.zeros((n, MAXR), device=dev)
        prog_type = torch.zeros(n, dtype=torch.long, device=dev); prog_dir = torch.zeros((n, 3), device=dev)
        prog_c = torch.zeros((n, 3), device=dev); prog_scale = torch.ones(n, device=dev)
        rnd = self._unit(torch.randn((n, 4, 3), generator=g).to(dev))
        h = cfg.brush_half
        for fi, full in enumerate(self.fam_names):
            m = fam == fi
            if not m.any():
                continue
            has_obs = full.endswith('_obs') or full.endswith('_dyn')
            core = full[:-4] if has_obs else full
            name = core[:-5] if (core.endswith('_cone') and core != 'pen_line_cone') else core
            idx = m.nonzero().squeeze(1)
            k = idx.shape[0]
            Ri = R[idx]
            nrm = rnd[idx, 0]; ddir = rnd[idx, 1]
            if name.startswith('pen'):
                p_act[idx, 0] = True
            if name.startswith('brush'):
                p_act[idx, 0] = True; p_act[idx, 1] = True
                r_tool[idx, 0] = torch.tensor([-h, 0, 0], device=dev); r_tool[idx, 1] = torch.tensor([h, 0, 0], device=dev)
            if name == 'face_plane':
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
            if name in ('pen_line', 'pen_line_cone', 'brush_line'):   # (name has the _cone suffix stripped except for pen_line_cone)
                eq_type[idx] = torch.where(p_act[idx], torch.full_like(eq_type[idx], 2), eq_type[idx])
                if name == 'brush_line':
                    ddir = self._unit(torch.einsum('bij,j->bi', Ri, torch.tensor([1.0, 0, 0], device=dev)))
                s_dir[idx] = ddir.unsqueeze(1).expand(-1, MAXP, -1)
                sgn = torch.where(torch.rand((k,), generator=g).to(dev) < 0.5, -1.0, 1.0).to(dev)
                prog_dir[idx] = ddir * sgn.unsqueeze(1)
            if core.endswith('_cone'):
                reg_act[idx, 0] = True
                reg_pt[idx, 0] = torch.tensor([0, 0, -1.0], device=dev)            # tool axis (unit, tool frame)
                axis_w = self._unit(torch.einsum('bij,j->bi', Ri, torch.tensor([0, 0, -1.0], device=dev)))
                # cone axis = current axis tilted by a random fraction of the tolerance so the start is not centred
                th = math.radians(cfg.cone_deg_lo) + (math.radians(cfg.cone_deg_hi) - math.radians(cfg.cone_deg_lo)) * torch.rand((k,), generator=g).to(dev)
                tilt = th * 0.5 * torch.rand((k,), generator=g).to(dev)
                perp = self._unit(torch.cross(axis_w, rnd[idx, 2], dim=-1))
                cax = self._unit(axis_w * torch.cos(tilt).unsqueeze(1) + perp * torch.sin(tilt).unsqueeze(1))
                reg_n[idx, 0] = cax; reg_r[idx, 0] = torch.cos(th)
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
        obs_rows = torch.tensor([self.fam_names[int(f)].endswith(('_obs', '_dyn')) for f in fam], device=dev)
        dyn_rows = torch.tensor([self.fam_names[int(f)].endswith('_dyn') for f in fam], device=dev)
        sph_v = torch.zeros((n, cfg.n_sph, 3), device=dev)
        if obs_rows.any():
            reg_act[:, 1] = obs_rows
            x0 = x[:, 0]
            # straight-path direction for the first point: linear progress uses prog_dir; angular uses the tangent
            tdir = torch.where((prog_type == 1).unsqueeze(1), self._unit(torch.cross(prog_dir, x0 - prog_c, dim=-1)), prog_dir)
            for k in range(cfg.n_sph):
                on = obs_rows & ((torch.rand((n,), generator=g).to(dev) < 0.5) | (k == 0))
                s_ = 0.1 + 0.2 * torch.rand((n,), generator=g).to(dev)
                rr = cfg.sph_r_lo + (cfg.sph_r_hi - cfg.sph_r_lo) * torch.rand((n,), generator=g).to(dev)
                uu = torch.randn((n, 3), generator=g).to(dev); uu = self._unit(uu - (uu * tdir).sum(-1, keepdim=True) * tdir)
                hh = rr + cfg.sph_gap_lo + (cfg.sph_gap_hi - cfg.sph_gap_lo) * torch.rand((n,), generator=g).to(dev)
                sph_c[:, k] = x0 + s_.unsqueeze(1) * tdir * cfg.L0 + hh.unsqueeze(1) * uu
                sph_r[:, k] = rr; sph_act[:, k] = on
            # the arm must start clear of the spheres: push offending spheres outwards, then drop them
            T = self.kin.link_transforms(q)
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
        # set reference points pass through the start points; sphere/cylinder centres
        s_pt = x.clone()
        s_pt = torch.where((eq_type >= 3).unsqueeze(-1), prog_c.unsqueeze(1).expand(-1, MAXP, -1), s_pt)
        # progress frame for angular progress
        r0 = x[:, 0] - prog_c
        e1 = self._unit(r0 - (r0 * prog_dir).sum(-1, keepdim=True) * prog_dir)
        for name_, val in (('fam', fam), ('q', q), ('r_tool', r_tool), ('p_act', p_act), ('eq_type', eq_type), ('s_pt', s_pt),
                           ('s_dir', s_dir), ('s_rad', s_rad), ('reg_act', reg_act), ('reg_pt', reg_pt), ('reg_c', reg_c),
                           ('reg_n', reg_n), ('reg_r', reg_r), ('prog_type', prog_type), ('prog_dir', prog_dir),
                           ('prog_c', prog_c), ('prog_scale', prog_scale), ('sph_c', sph_c), ('sph_r', sph_r), ('sph_act', sph_act), ('sph_v', sph_v)):
            getattr(self, name_)[rows] = val
        if not hasattr(self, 'prog_e1'):
            self.prog_e1 = torch.zeros((self.cfg.n_envs, 3), device=dev)
        self.prog_e1[rows] = e1
        self.phi0[rows] = self._phi_of(x[:, 0], rows)
        self.phi[rows] = self.phi0[rows]
        self.steps[rows] = 0; self.done_persistent[rows] = False; self.succ_latch[rows] = False

    # ------------------------------------------------------------- obs/step
    def _obs(self):
        cfg = self.cfg
        p, R, J = self._fk(self.q)
        x, Jx = self._points(p, R, J)
        A, res = self._eq_rows(x, Jx)
        P, Ap = self._projector(A)
        gphi, x0 = self._grad_phi(p, R, J)
        pg = (P @ gphi.unsqueeze(-1)).squeeze(-1)
        rate = pg.norm(dim=1, keepdim=True)
        pg_dir = pg / rate.clamp_min(1e-6)
        m, gm = self._regions(p, R, J)
        pgm = (P.unsqueeze(1) @ gm.unsqueeze(-1)).squeeze(-1)
        pgm = pgm / pgm.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        ract = self.reg_act.float()
        m_obs = torch.where(self.reg_act, m.clamp(-1, 1), torch.ones_like(m))
        q_bar = 2 * (self.q - self.lo) / (self.hi - self.lo) - 1
        iu = torch.triu_indices(7, 7, device=self.device)
        parts = [q_bar, 1 - q_bar.abs()]
        if cfg.obs_projector:
            parts.append(P[:, iu[0], iu[1]])
        if cfg.obs_rows:
            parts.append(A[:, :3].reshape(A.shape[0], -1))
        parts += [pg_dir, rate, m_obs, (pgm * ract.unsqueeze(-1)).reshape(A.shape[0], -1),
                  (res.norm(dim=1) / cfg.drift_tol).unsqueeze(1),
                  ((self.phi - self.phi0) / cfg.L0).unsqueeze(1)]
        if cfg.obs_drift:
            parts.append((self.m_drift * ract).clamp(-5, 5))
        if cfg.obs_curvature:
            # direction of each point's motion under the projected progress velocity, and the normal
            # curvature of its set along that direction: 0 for planes/lines, 1/R on a sphere,
            # (1 - (t.a)^2)/R on a cylinder
            tdir = (Jx @ pg_dir.view(-1, 1, 7, 1)).squeeze(-1)
            tdir = tdir / tdir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            ta = (tdir * self.s_dir).sum(-1)
            inv_r = 1.0 / self.s_rad.clamp_min(1e-3)
            kap = torch.where(self.eq_type == 3, inv_r, torch.where(self.eq_type == 4, (1 - ta ** 2) * inv_r, torch.zeros_like(inv_r)))
            parts.append(kap * cfg.L0 * self.p_act.float())
        self._cache = (P, Ap, A, res, x0)
        return torch.cat(parts, 1)

    def reset(self):
        self._sample_tasks(torch.arange(self.cfg.n_envs, device=self.device))
        return self._obs()

    def step(self, actions, auto_reset=True):
        cfg = self.cfg; B = cfg.n_envs
        a = actions.clamp(-1, 1).to(self.device)
        active = ~self.done_persistent
        P, Ap, A, res, x0 = self._cache
        u = a[:, :7]
        xi = u / u.norm(dim=1, keepdim=True).clamp_min(1e-6)
        rho = 0.5 * (a[:, 7] + 1)
        v = (P @ xi.unsqueeze(-1)).squeeze(-1)
        v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-6) * (rho * cfg.qd_max).unsqueeze(1)
        # hold the constraint: cancel the residual through the rows' pseudo-inverse
        v = v - cfg.k_hold * (Ap @ res.unsqueeze(-1)).squeeze(-1)
        v = v.clamp(-cfg.qd_max, cfg.qd_max)
        q_new = (self.q + cfg.dt * v).clamp(self.lo, self.hi)
        # Newton projection back onto the constraint set (removes the second-order drift of the Euler step)
        for _ in range(2):
            p2, R2, J2 = self._fk(q_new)
            x2, Jx2 = self._points(p2, R2, J2)
            A2, res2 = self._eq_rows(x2, Jx2)
            _, Ap2 = self._projector(A2)
            q_new = (q_new - (Ap2 @ res2.unsqueeze(-1)).squeeze(-1)).clamp(self.lo, self.hi)
        frozen = self.succ_latch & active
        self.sph_c = self.sph_c + cfg.dt * self.sph_v * (active & ~frozen).view(-1, 1, 1).float()
        q_new = torch.where((active & ~frozen).unsqueeze(1), q_new, self.q)
        self.q = q_new
        p, R, J = self._fk(self.q)
        x, Jx = self._points(p, R, J)
        _, res_new = self._eq_rows(x, Jx)
        m, _ = self._regions(p, R, J)
        q_bar = 2 * (self.q - self.lo) / (self.hi - self.lo) - 1
        died_jl = (q_bar.abs() > 1 - cfg.jl_margin_death).any(1)
        died_drift = res_new.norm(dim=1) > cfg.drift_tol
        died_reg = (self.reg_act & (m < 0)).any(1)
        died_cone = self.reg_act[:, 0] & (m[:, 0] < 0); died_obs = self.reg_act[:, 1] & (m[:, 1] < 0)
        died = (died_jl | died_drift | died_reg) & active & ~frozen
        phi_old = self.phi
        self.phi = self._phi_of(x[:, 0])
        prog = (self.phi - phi_old) / cfg.L0
        success = (self.phi - self.phi0 >= cfg.L0) & active
        newly = success & ~self.succ_latch
        self.succ_latch |= success
        move = active & ~frozen & ~died
        reward = torch.where(move, prog, torch.zeros_like(prog)) + newly.float() * cfg.success_reward
        term = died                                # success freezes the episode (trainer convention) until truncation
        self.steps += 1
        trunc = (self.steps >= cfg.max_steps) & active
        self.done_persistent |= term | trunc
        info = dict(success=self.succ_latch & active, died_jl=died_jl & active & ~frozen,
                    died_coll=died_obs & active & ~frozen, died_ws=died_cone & active & ~frozen,
                    died_drift=died_drift & active & ~frozen, fam=self.fam,
                    progress=(self.phi - self.phi0) / cfg.L0)
        obs_pre = self._obs()                      # observation at the terminal state, before any reset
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
