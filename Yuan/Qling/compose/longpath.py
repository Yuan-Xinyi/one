"""The long-path setting of the sustained line-following paper, with the
constraint-agnostic interface.

Task (as in the paper): the tool tip follows a table path at a fixed speed v
(feed-forward along the tangent plus lateral feedback, through the damped
pseudo-inverse of the position Jacobian); the policy commands only the motion
in the null space of the three position rows: a joint-space direction (exact
null projection) and a fraction of the attainable amplitude under the joint
velocity limits.  Terminations: tool axis outside the cone, joint limit,
self-collision (chain spheres), lateral safety net; the stroke is the arc
length reached before the first violation.

Interface: q, joint-limit margins, the null projector P (28 numbers), the task
command qdot_task, the generic inequality channels (cone, self-collision,
lateral net, obstacle spheres, wall, roll cone) as (margin, P grad direction,
drift = how fast the forced task motion eats the margin), a preview of the
equality set's future (path points and cone axes ahead, in the path frame),
the cone tolerance.  Optional environment-side clip of the null-space motion.

Kinematics, collision spheres, path tables and the task pool are imported
read-only from the paper repository.
"""
from __future__ import annotations

import math, os, sys
from dataclasses import dataclass

import numpy as np
import torch

SLF = '/home/lqin/sustained-line-following'
if SLF not in sys.path:
    sys.path.insert(0, SLF)
from emg.kinematics.batched_chain_kin import BatchedChainKinematics          # noqa: E402
from emg.kinematics.chain_sphere_collision import ChainSphereCollision       # noqa: E402
from emg.env.path_table import table_at, build_tables, DS, M as TAB_M, PREVIEW_DS, preview_features   # noqa: E402
from emg.env.env import damped_pinv, LATERAL_SAFETY_NET                     # noqa: E402

POOL = os.path.join(SLF, 'runs/paper_fill/ratio_assets/tasks_pool_xarm7.npz')
JW = os.path.join(SLF, 'runs/eval_records/jw100/xarm7_jointwalk_gtstart')
CURVES = dict(p_straight=0.0, seg_len=(0.15, 0.8), p_kg=0.6, kg_max=6.0, p_kn=0.2, kn_max=2.0, p_tau=0.2, tau_max=1.5,
              p_corner=0.3, corner_deg=(30.0, 150.0))     # the flagship's open-curve training family
CH_CONE, CH_COLL, CH_LAT, CH_SPH0, CH_SPH1, CH_WALL, CH_ROLL = range(7)
NCH = 7
TERM = {'none': -1, 'cone': 0, 'jl': 1, 'collision': 2, 'lateral': 3}


@dataclass
class LongPathConfig:
    n_envs: int = 4096
    device: str = 'cuda'
    seed: int = 0
    dt: float = 0.05
    sub: int = 1                    # integration substeps per command (the records use 2)
    v: float = 0.2
    max_steps: int = 500
    lambda_0: float = 0.05
    sigma_thr: float = 0.05
    k_lateral: float = 5.0
    qd_limit: float = 3.14
    tcp_offset: float = 0.1
    cone_deg: float = 30.0          # fixed tolerance (evaluation)
    cone_range: tuple = (5.0, 30.0)   # training: log-uniform per task; () keeps cone_deg
    tab_len: int = TAB_M            # table samples (1 cm)
    train_pool: str = POOL
    curves: dict = None             # None -> CURVES
    # interface
    ineq_k: int = 4
    obs_preview: bool = True
    obs_task: bool = True           # qdot_task / qd_limit
    obs_prev_action: bool = False   # previous executed null-space motion (/ qd_limit) and speed ratio (8)
    w_rate: float = 0.0             # penalty weight on the change of the executed null-space motion between steps
    cone_margin: str = 'angle'
    ineq_clip: bool = False
    clip_alpha: float = 10.0
    clip_margin: float = 0.05
    clip_passes: int = 6
    clip_jl: bool = True
    jl_scale: float = 0.10
    clip_drift: bool = False        # include the cone axis' motion along the path (external drift) in the clip condition
    clip_check: int = 3
    coll_scale: float = 0.05
    # test-time compositions
    n_sph: int = 2
    sph_r_lo: float = 0.04
    sph_r_hi: float = 0.08
    sph_gap_lo: float = 0.05
    sph_gap_hi: float = 0.15
    wall_gap_lo: float = 0.10
    wall_gap_hi: float = 0.22
    wall_deg_hi: float = 8.0
    roll_deg: float = 20.0
    tags: tuple = ()                # subset of ('obs', 'wall', 'roll') applied to every task
    # trainer compatibility
    start_mode: str = 'wp0'
    eps_cand: float = 0.0
    goal_eps: float = 0.05
    success_reward: float = 0.0


class LongPathEnv:
    def __init__(self, cfg: LongPathConfig):
        self.cfg = cfg
        dev = torch.device(cfg.device); self.device = dev
        self.kin = BatchedChainKinematics('xarm7', device=dev, dtype=torch.float32, tcp_offset=cfg.tcp_offset)
        self.coll = ChainSphereCollision('xarm7', self.kin.n_joints + 1, device=dev, dtype=torch.float32, margin=0.0)
        self.n = self.kin.n_joints
        self.lo, self.hi = self.kin.lmt_lo.clone(), self.kin.lmt_up.clone()
        self.q_mid, self.q_half = 0.5 * (self.lo + self.hi), 0.5 * (self.hi - self.lo)
        self.qd_lim = torch.full((self.n,), cfg.qd_limit, device=dev)
        self.axes = self.kin.axes.to(dev)
        self.gen = torch.Generator(device='cpu').manual_seed(cfg.seed)
        self.n_envs = B = cfg.n_envs
        self.q = torch.zeros((B, self.n), device=dev)
        self.tab_pts = torch.zeros((B, cfg.tab_len, 3), device=dev); self.tab_tan = torch.zeros_like(self.tab_pts); self.tab_nrm = torch.zeros_like(self.tab_pts)
        self.L_task = torch.full((B,), (cfg.tab_len - 1) * DS, device=dev)
        self.arc = torch.zeros(B, device=dev); self.stroke = torch.zeros(B, device=dev)
        self.cos_cone = torch.full((B,), math.cos(math.radians(cfg.cone_deg)), device=dev)
        self.cone_deg_b = torch.full((B,), cfg.cone_deg, device=dev)
        self.steps = torch.zeros(B, dtype=torch.long, device=dev)
        self.done_persistent = torch.zeros(B, dtype=torch.bool, device=dev)
        self.succ_latch = torch.zeros(B, dtype=torch.bool, device=dev)
        self.term = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.max_steps_b = torch.full((B,), cfg.max_steps, dtype=torch.long, device=dev)
        # compositions
        self.sph_c = torch.zeros((B, cfg.n_sph, 3), device=dev); self.sph_r = torch.zeros((B, cfg.n_sph), device=dev)
        self.sph_act = torch.zeros((B, cfg.n_sph), dtype=torch.bool, device=dev)
        self.wall_act = torch.zeros(B, dtype=torch.bool, device=dev); self.wall_c = torch.zeros((B, 3), device=dev); self.wall_n = torch.zeros((B, 3), device=dev)
        self.roll_act = torch.zeros(B, dtype=torch.bool, device=dev); self.roll_n = torch.zeros((B, 3), device=dev)
        self.cos_roll = torch.full((B,), math.cos(math.radians(cfg.roll_deg)), device=dev)
        self.pool = None; self.jw = None
        self.value_fn = None
        # trainer compatibility
        self.L0 = self.L_task
        self.goal_xy = torch.zeros((B, 2), device=dev); self.goal_xy[:, 0] = self.L_task
        K = cfg.ineq_k
        self.obs_dim = (7 + 7 + 28 + (7 if cfg.obs_task else 0) + K * (1 + 7 + 1) + (6 * len(PREVIEW_DS) if cfg.obs_preview else 0) + 1 + 1
                        + (8 if cfg.obs_prev_action else 0))
        self.prev_null = torch.zeros((B, self.n), device=dev); self.prev_rho = torch.zeros(B, device=dev)
        self.act_dim = 8
        # sphere-collision bookkeeping: per sphere the link it is fixed to
        self.sph_link = self.coll.link_indices
        self.moves = (torch.arange(self.n, device=dev).view(1, -1) + 1 <= self.sph_link.view(-1, 1)).float()   # (Ns, 7)

    # ------------------------------------------------------------ trainer compatibility
    def _frames(self, q):
        p, R, J, _ = self.kin.tcp_fk_jac(q)
        return p, R, J, None

    def _object_xy(self, p=None, R=None):
        return torch.stack([self.arc, torch.zeros_like(self.arc)], 1)

    def set_value_fn(self, fn):
        self.value_fn = fn

    # ------------------------------------------------------------ geometry helpers
    def _center_jac(self, T):
        """World sphere centres (B,Ns,3) and their Jacobians (B,Ns,3,7)."""
        c = self.coll.sphere_positions(T)
        o = T[:, 1:self.n + 1, :3, 3]
        ax = torch.einsum('bjik,jk->bji', T[:, 1:self.n + 1, :3, :3], self.axes)
        r = c.unsqueeze(2) - o.unsqueeze(1)
        col = torch.cross(ax.unsqueeze(1).expand_as(r), r, dim=-1)
        return c, (col * self.moves.view(1, -1, self.n, 1)).permute(0, 1, 3, 2)

    def _path(self, s):
        return table_at(self.tab_pts, self.tab_tan, self.tab_nrm, s)

    def _lateral(self, p, s):
        Pt, t, n = self._path(s)
        lv = Pt - p; lv = lv - (lv * t).sum(-1, keepdim=True) * t
        return t, n, lv, lv.norm(dim=-1)

    def _channels(self, q, p, R, J, T, t, n, lv):
        """Inequality channels at (q, arc): margins (B,NCH), joint gradients (B,NCH,7), active mask."""
        cfg = self.cfg; B = q.shape[0]; dev = self.device
        m = torch.ones((B, NCH), device=dev); g = torch.zeros((B, NCH, 7), device=dev)
        act = torch.zeros((B, NCH), dtype=torch.bool, device=dev)
        Jw = J[:, 3:, :]; Jp = J[:, :3, :]
        # cone on the tool z axis, roll cone on the tool x axis
        for k, u, nn, c, a in ((CH_CONE, R[:, :, 2], n, self.cos_cone, None), (CH_ROLL, R[:, :, 0], self.roll_n, self.cos_roll, self.roll_act)):
            cu = (u * nn).sum(-1); uxn = torch.cross(u, nn, dim=-1)
            if cfg.cone_margin == 'angle':
                th = torch.acos(c.clamp(-1, 1)).clamp_min(1e-6); ang = torch.acos(cu.clamp(-1 + 1e-7, 1 - 1e-7))
                m[:, k] = (th - ang) / th
                g[:, k] = (uxn.unsqueeze(1) @ Jw).squeeze(1) / (torch.sin(ang).clamp_min(math.sin(math.radians(0.5))) * th).unsqueeze(1)
            else:
                sc = (1 - c).clamp_min(1e-6); m[:, k] = (cu - c) / sc; g[:, k] = (uxn.unsqueeze(1) @ Jw).squeeze(1) / sc.unsqueeze(1)
            act[:, k] = True if a is None else a
        # self-collision: minimum pair margin and its gradient
        cen, Jc = self._center_jac(T)
        d = cen[:, self.coll.pair_i] - cen[:, self.coll.pair_j]
        dist = d.norm(dim=-1) - self.coll.pair_rsum
        mc, k = dist.min(dim=1)
        bi = torch.arange(B, device=dev)
        nk = d[bi, k] / d[bi, k].norm(dim=-1, keepdim=True).clamp_min(1e-9)
        gc = (nk.unsqueeze(1) @ (Jc[bi, self.coll.pair_i[k]] - Jc[bi, self.coll.pair_j[k]])).squeeze(1)
        m[:, CH_COLL] = mc / cfg.coll_scale; g[:, CH_COLL] = gc / cfg.coll_scale; act[:, CH_COLL] = True
        # lateral safety net: m = (NET - |lv|)/NET, d|lv|/dq = -lhat^T J_p
        lat = lv.norm(dim=-1); lh = lv / lat.clamp_min(1e-9).unsqueeze(-1)
        m[:, CH_LAT] = (LATERAL_SAFETY_NET - lat) / LATERAL_SAFETY_NET
        g[:, CH_LAT] = (lh.unsqueeze(1) @ Jp).squeeze(1) / LATERAL_SAFETY_NET; act[:, CH_LAT] = True
        # obstacle spheres (chain spheres + tip), wall (half-space)
        if bool(self.sph_act.any()) or bool(self.wall_act.any()):
            pts = torch.cat([cen, p.unsqueeze(1)], 1); Jpts = torch.cat([Jc, Jp.unsqueeze(1)], 1)
            rad = torch.cat([self.coll.radii, torch.full((1,), 0.01, device=dev)])
            for j, k in enumerate((CH_SPH0, CH_SPH1)):
                dd = pts - self.sph_c[:, j].unsqueeze(1)
                dist = dd.norm(dim=-1) - self.sph_r[:, j].unsqueeze(1) - rad.view(1, -1)
                ms, kk = dist.min(dim=1)
                nn = dd[bi, kk] / dd[bi, kk].norm(dim=-1, keepdim=True).clamp_min(1e-9)
                m[:, k] = ms / cfg.coll_scale; g[:, k] = (nn.unsqueeze(1) @ Jpts[bi, kk]).squeeze(1) / cfg.coll_scale; act[:, k] = self.sph_act[:, j]
            dw = ((pts - self.wall_c.unsqueeze(1)) * self.wall_n.unsqueeze(1)).sum(-1) - rad.view(1, -1)
            mw, kw = dw.min(dim=1)
            m[:, CH_WALL] = mw / cfg.coll_scale; g[:, CH_WALL] = (self.wall_n.unsqueeze(1) @ Jpts[bi, kw]).squeeze(1) / cfg.coll_scale; act[:, CH_WALL] = self.wall_act
        m = torch.where(act, m, torch.ones_like(m)); g = g * act.unsqueeze(-1).float()
        return m, g, act

    def _task(self, q):
        """Task command at q: p, R, J, T, tangent, cone axis, lateral vector, qdot_task, exact null projector P."""
        cfg = self.cfg
        p, R, J, _, T = self.kin.tcp_fk_jac_links(q)
        t, n, lv, lat = self._lateral(p, self.arc)
        Jp = J[:, :3, :]
        x_dot = cfg.v * t + cfg.k_lateral * lv
        Jplus, _ = damped_pinv(Jp, cfg.lambda_0, cfg.sigma_thr)
        qdot_task = (Jplus @ x_dot.unsqueeze(-1)).squeeze(-1)
        P = torch.eye(self.n, device=self.device) - torch.linalg.pinv(Jp) @ Jp
        return p, R, J, T, t, n, lv, qdot_task, P

    def _alpha(self, qdot_task, xi):
        head = (self.qd_lim - qdot_task) / xi.clamp_min(1e-9)
        room = (self.qd_lim + qdot_task) / (-xi).clamp_min(1e-9)
        return torch.where(xi >= 0, head, room).amin(dim=-1).clamp_min(0.0)

    # ------------------------------------------------------------ observation
    def _obs(self):
        cfg = self.cfg
        p, R, J, T, t, n, lv, qdot_task, P = self._task(self.q)
        m, g, act = self._channels(self.q, p, R, J, T, t, n, lv)
        # drift: how fast the forced task motion eats each margin (+ the cone axis moving along the path)
        d = (g * qdot_task.unsqueeze(1)).sum(-1)
        s_next = self.arc + cfg.v * cfg.dt
        _, n_next = self._path(s_next)[0], self._path(s_next)[2]
        u = R[:, :, 2]; cu = (u * n).sum(-1); cu2 = (u * n_next).sum(-1)
        if cfg.cone_margin == 'angle':
            th = torch.acos(self.cos_cone.clamp(-1, 1)).clamp_min(1e-6)
            dn = (torch.acos(cu.clamp(-1 + 1e-7, 1 - 1e-7)) - torch.acos(cu2.clamp(-1 + 1e-7, 1 - 1e-7))) / cfg.dt / th
        else:
            dn = (cu2 - cu) / cfg.dt / (1 - self.cos_cone).clamp_min(1e-6)
        d = d.clone(); d[:, CH_CONE] = d[:, CH_CONE] + dn
        d_ext = torch.zeros_like(d); d_ext[:, CH_CONE] = dn
        # topk slots by margin
        K = cfg.ineq_k
        mm = torch.where(act, m, torch.full_like(m, 9.0)); ms, k = mm.sort(dim=1); k = k[:, :K]
        bi = torch.arange(self.n_envs, device=self.device).view(-1, 1)
        a_k = act[bi, k]; g_k = g[bi, k]; d_k = d[bi, k]
        pg = (P.unsqueeze(1) @ g_k.unsqueeze(-1)).squeeze(-1); pg = pg / pg.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        m_obs = torch.where(a_k, ms[:, :K].clamp(-1, 1), torch.ones_like(ms[:, :K]))
        q_bar = (self.q - self.q_mid) / self.q_half
        iu = torch.triu_indices(7, 7, device=self.device)
        parts = [q_bar, 1 - q_bar.abs(), P[:, iu[0], iu[1]]]
        if cfg.obs_task:
            parts.append(qdot_task / self.qd_lim)
        parts += [m_obs, (pg * a_k.unsqueeze(-1).float()).reshape(self.n_envs, -1), (d_k * a_k.float()).clamp(-5, 5)]
        if cfg.obs_preview:
            Pt, t_s, n_s = self._path(self.arc)
            Pk = []; nk = []
            for dl in PREVIEW_DS:
                a, _, c = self._path(self.arc + dl); Pk.append(a); nk.append(c)
            parts.append(preview_features(Pt, t_s, n_s, torch.stack(Pk, 1), torch.stack(nk, 1)))
        parts += [(self.cone_deg_b / 30.0).unsqueeze(1), (self.arc / self.L_task.clamp_min(1e-3)).clamp(max=1.5).unsqueeze(1)]
        if cfg.obs_prev_action:
            parts += [(self.prev_null / self.qd_lim).clamp(-1, 1), self.prev_rho.unsqueeze(1)]
        self._cache = (P, qdot_task, m, g, d, act); self._d_ext = d_ext
        return torch.cat(parts, 1)

    # ------------------------------------------------------------ clip
    def _clip(self, qnull, P, qdot_task, m, g, d, act):
        """Hildreth QP on the null-space part: min |qnull - qnull_cmd|^2 s.t.
        g_i.(qdot_task + qnull) + d_ext >= -alpha (m_i - m_safe) for all channels (+ joint limits)."""
        cfg = self.cfg
        if cfg.clip_jl:
            q_bar = (self.q - self.q_mid) / self.q_half
            m_jl = (1 - q_bar.abs()) / cfg.jl_scale
            g_jl = torch.diag_embed(-torch.sign(q_bar) / self.q_half) / cfg.jl_scale
            m = torch.cat([m, m_jl], 1); g = torch.cat([g, g_jl], 1); act = torch.cat([act, torch.ones_like(m_jl, dtype=torch.bool)], 1)
            d = None if d is None else torch.cat([d, torch.zeros_like(m_jl)], 1)
        v = qdot_task + qnull
        B, K = m.shape
        pg = (P.unsqueeze(1) @ g.unsqueeze(-1)).squeeze(-1)
        den = (g * pg).sum(-1); ok = act & (den > 1e-6); den = den.clamp_min(1e-6)
        lam = torch.zeros((B, K), device=self.device)
        b = -cfg.clip_alpha * (m - cfg.clip_margin)
        if cfg.clip_drift and d is not None:
            b = b - d
        for _ in range(cfg.clip_passes):
            for i in range(K):
                r = b[:, i] - (g[:, i] * v).sum(-1)
                dl = torch.where(ok[:, i], (r / den[:, i]).clamp_min(-lam[:, i]), torch.zeros_like(r))
                lam[:, i] = lam[:, i] + dl; v = v + dl.unsqueeze(1) * pg[:, i]
        return v - qdot_task

    # ------------------------------------------------------------ tasks
    def _load_pool(self):
        if self.pool is None:
            z = np.load(self.cfg.train_pool)
            self.pool = {k: torch.as_tensor(z[k], device=self.device) for k in ('q0_seed', 'cs_line_dir', 'cs_n_target')}
        return self.pool

    def _sample_tasks(self, rows):
        """Training tasks: start from a pool seed, a random open curve from the tip, mixed cone."""
        cfg = self.cfg; n = rows.shape[0]; g = self.gen; dev = self.device
        pool = self._load_pool(); Np = pool['q0_seed'].shape[0]
        idx = torch.randint(0, Np, (n,), generator=g).to(dev)
        q0 = pool['q0_seed'][idx]; t0 = pool['cs_line_dir'][idx]; n0 = pool['cs_n_target'][idx]
        p0 = self.kin.tcp_fk_jac(q0)[0]
        gen_dev = torch.Generator(device=dev).manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=g)))
        pts, tan, nrm = build_tables(p0, t0, n0, gen_dev, cfg.curves or CURVES)
        TL = cfg.tab_len
        if pts.shape[1] < TL:
            k = torch.arange(1, TL - pts.shape[1] + 1, device=dev).view(1, -1, 1).float()
            pts = torch.cat([pts, pts[:, -1:] + tan[:, -1:] * (DS * k)], 1); tan = torch.cat([tan, tan[:, -1:].expand(-1, TL - tan.shape[1], -1)], 1)
            nrm = torch.cat([nrm, nrm[:, -1:].expand(-1, TL - nrm.shape[1], -1)], 1)
        self.tab_pts[rows] = pts[:, :TL]; self.tab_tan[rows] = tan[:, :TL]; self.tab_nrm[rows] = nrm[:, :TL]
        self.L_task[rows] = (TL - 1) * DS
        if cfg.cone_range:
            lo, hi = cfg.cone_range
            u = torch.rand((n,), generator=g).to(dev)
            cd = torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        else:
            cd = torch.full((n,), cfg.cone_deg, device=dev)
        self.cone_deg_b[rows] = cd; self.cos_cone[rows] = torch.cos(torch.deg2rad(cd))
        self.q[rows] = q0
        self._place_compositions(rows)
        self._reset_state(rows)

    def _place_compositions(self, rows):
        """Test-time compositions along the path: obstacle spheres beside it, a wall converging on it, a roll cone."""
        cfg = self.cfg; n = rows.shape[0]; g = self.gen; dev = self.device
        self.sph_act[rows] = False; self.wall_act[rows] = False; self.roll_act[rows] = False
        if not cfg.tags:
            return
        p0, R0, _, _, T0 = self.kin.tcp_fk_jac_links(self.q[rows])
        cen0 = self.coll.sphere_positions(T0)
        L = self.L_task[rows]
        if 'obs' in cfg.tags:
            for j in range(cfg.n_sph):
                s = (0.15 + 0.6 * torch.rand((n,), generator=g).to(dev)) * L.clamp(max=2.0)
                Pt, t, nn = table_at(self.tab_pts[rows], self.tab_tan[rows], self.tab_nrm[rows], s)
                uu = torch.randn((n, 3), generator=g).to(dev); uu = uu - (uu * t).sum(-1, keepdim=True) * t; uu = uu / uu.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                rr = cfg.sph_r_lo + (cfg.sph_r_hi - cfg.sph_r_lo) * torch.rand((n,), generator=g).to(dev)
                hh = rr + cfg.sph_gap_lo + (cfg.sph_gap_hi - cfg.sph_gap_lo) * torch.rand((n,), generator=g).to(dev)
                c = Pt + hh.unsqueeze(1) * uu
                # clear of the arm at the start: push outwards, then drop
                for _ in range(6):
                    dmin = ((cen0 - c.unsqueeze(1)).norm(dim=-1) - self.coll.radii.view(1, -1)).min(1).values - rr
                    bad = dmin < 0.02
                    if not bad.any():
                        break
                    c = torch.where(bad.unsqueeze(1), c + 0.05 * uu, c)
                dmin = ((cen0 - c.unsqueeze(1)).norm(dim=-1) - self.coll.radii.view(1, -1)).min(1).values - rr
                on = (dmin >= 0.02) & ((torch.rand((n,), generator=g).to(dev) < 0.5) | (j == 0))
                self.sph_c[rows, j] = c; self.sph_r[rows, j] = rr; self.sph_act[rows, j] = on
        if 'wall' in cfg.tags:
            Pt, t, nn = table_at(self.tab_pts[rows], self.tab_tan[rows], self.tab_nrm[rows], torch.zeros(n, device=dev))
            uu = torch.randn((n, 3), generator=g).to(dev); uu = uu - (uu * t).sum(-1, keepdim=True) * t; uu = uu / uu.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            h = cfg.wall_gap_lo + (cfg.wall_gap_hi - cfg.wall_gap_lo) * torch.rand((n,), generator=g).to(dev)
            beta = math.radians(cfg.wall_deg_hi) * torch.rand((n,), generator=g).to(dev)
            beta = torch.minimum(beta, torch.atan((h - 0.03).clamp_min(0.0) / L.clamp(max=2.0)))
            nw = -torch.cos(beta).unsqueeze(1) * uu - torch.sin(beta).unsqueeze(1) * t
            c = Pt + h.unsqueeze(1) * uu
            for _ in range(6):
                dw = (((cen0 - c.unsqueeze(1)) * nw.unsqueeze(1)).sum(-1) - self.coll.radii.view(1, -1)).min(1).values
                bad = dw < 0.02
                if not bad.any():
                    break
                c = torch.where(bad.unsqueeze(1), c + 0.05 * uu, c)
            dw = (((cen0 - c.unsqueeze(1)) * nw.unsqueeze(1)).sum(-1) - self.coll.radii.view(1, -1)).min(1).values
            self.wall_c[rows] = c; self.wall_n[rows] = nw; self.wall_act[rows] = dw >= 0.02
        if 'roll' in cfg.tags:
            self.roll_n[rows] = R0[:, :, 0]; self.roll_act[rows] = True     # roll cone about the start x axis

    def _reset_state(self, rows):
        self.arc[rows] = 0.0; self.stroke[rows] = 0.0; self.steps[rows] = 0
        self.prev_null[rows] = 0.0; self.prev_rho[rows] = 0.0
        self.done_persistent[rows] = False; self.succ_latch[rows] = False; self.term[rows] = -1
        self.goal_xy[rows, 0] = self.L_task[rows]

    def set_tasks(self, q0, pts, tan, nrm, length, cone_deg=None, max_steps=None):
        """Evaluation tasks (e.g. the joint-walk records): tables (N,G,3), starts (N,7), lengths (N,)."""
        N = q0.shape[0]; dev = self.device; rows = torch.arange(N, device=dev)
        assert N <= self.n_envs
        G = pts.shape[1]; TL = self.cfg.tab_len
        if G < TL:
            k = torch.arange(1, TL - G + 1, device=dev).view(1, -1, 1).float()
            pts = torch.cat([pts, pts[:, -1:] + tan[:, -1:] * (DS * k)], 1); tan = torch.cat([tan, tan[:, -1:].expand(-1, TL - G, -1)], 1)
            nrm = torch.cat([nrm, nrm[:, -1:].expand(-1, TL - G, -1)], 1)
        self.tab_pts[rows] = pts[:, :TL]; self.tab_tan[rows] = tan[:, :TL]; self.tab_nrm[rows] = nrm[:, :TL]
        self.L_task[rows] = length; self.q[rows] = q0
        cd = torch.full((N,), self.cfg.cone_deg, device=dev) if cone_deg is None else cone_deg
        self.cone_deg_b[rows] = cd; self.cos_cone[rows] = torch.cos(torch.deg2rad(cd))
        if max_steps is not None:
            self.max_steps_b[:] = max_steps
        self._place_compositions(rows)
        self._reset_state(rows)
        if N < self.n_envs:
            self.done_persistent[N:] = True
        return self._obs()

    def reset(self):
        self._sample_tasks(torch.arange(self.n_envs, device=self.device))
        return self._obs()

    # ------------------------------------------------------------ step
    def step(self, actions, auto_reset=True):
        cfg = self.cfg; B = self.n_envs; dev = self.device
        a = actions.clamp(-1, 1).to(dev)
        u = a[:, :7]; rho = 0.5 * (a[:, 7] + 1)
        reward = torch.zeros(B, device=dev)
        for sub in range(cfg.sub):
            active = ~self.done_persistent & ~self.succ_latch
            if sub == 0:
                P, qdot_task, m, g, d, act = self._cache
                p, R, J, T, t, n, lv, _, _ = self._task(self.q)
            else:
                p, R, J, T, t, n, lv, qdot_task, P = self._task(self.q)
                m, g, act = self._channels(self.q, p, R, J, T, t, n, lv)
            xi = (P @ u.unsqueeze(-1)).squeeze(-1); xi = xi / xi.norm(dim=1, keepdim=True).clamp_min(1e-6)
            alpha = self._alpha(qdot_task, xi)
            qnull = (rho * alpha).unsqueeze(1) * xi
            if cfg.ineq_clip:
                qnull = self._clip(qnull, P, qdot_task, m, g, self._d_ext if sub == 0 else torch.zeros_like(m), act)
                nn = qnull.norm(dim=1); xi2 = qnull / nn.clamp_min(1e-9).unsqueeze(1)
                qnull = torch.minimum(nn, self._alpha(qdot_task, xi2)).unsqueeze(1) * xi2
                for it in range(cfg.clip_check):
                    q_try = self.q + cfg.dt * (qdot_task + qnull)
                    p2, R2, J2, _, T2 = self.kin.tcp_fk_jac_links(q_try)
                    _, n2, lv2, _ = self._lateral(p2, self.arc)
                    m2, _, a2 = self._channels(q_try, p2, R2, J2, T2, t, n, lv2)
                    bad = ((torch.where(a2, m2, torch.full_like(m2, 9.0)).min(1).values < 0.5 * cfg.clip_margin)
                           | ((q_try < self.lo) | (q_try > self.hi)).any(1)).unsqueeze(1)
                    qnull = torch.where(bad, 0.5 * qnull, qnull)
            qdot = qdot_task + qnull
            q_new = torch.where(active.unsqueeze(1), self.q + cfg.dt * qdot, self.q)
            null_exec = torch.where(active.unsqueeze(1), (q_new - self.q) / cfg.dt - qdot_task, torch.zeros_like(qnull))
            if cfg.w_rate > 0:
                pen = cfg.w_rate * ((null_exec - self.prev_null) / self.qd_lim).pow(2).sum(1)
                reward = reward - torch.where(active, pen, torch.zeros_like(pen))
            self.prev_null = null_exec; self.prev_rho = torch.where(active, rho, torch.zeros_like(rho))
            p2, R2, J2, _, T2 = self.kin.tcp_fk_jac_links(q_new)
            coll = self.coll.min_margin(T2) < 0.0
            jl = ((q_new < self.lo) | (q_new > self.hi)).any(1)
            cos_a = (R2[:, :, 2] * n).sum(-1); cone = cos_a < self.cos_cone
            _, _, lv2, lat2 = self._lateral(p2, self.arc)
            lateral = lat2 > LATERAL_SAFETY_NET
            # compositions and roll cone as further deaths (same channel semantics: margin < 0)
            extra = torch.zeros(B, dtype=torch.bool, device=dev)
            if bool(self.sph_act.any()) or bool(self.wall_act.any()) or bool(self.roll_act.any()):
                m3, _, a3 = self._channels(q_new, p2, R2, J2, T2, t, n, lv2)
                extra = (a3[:, [CH_SPH0, CH_SPH1, CH_WALL, CH_ROLL]] & (m3[:, [CH_SPH0, CH_SPH1, CH_WALL, CH_ROLL]] < 0)).any(1)
            died = (coll | jl | cone | lateral | extra) & active
            delta = ((p2 - p) * t).sum(-1).clamp_min(0.0)
            arc_new = self.arc + torch.where(active & ~died, delta, torch.zeros_like(delta))
            self.stroke = torch.where(died, self.arc, torch.where(active, arc_new, self.stroke))
            self.q = torch.where((active & ~died).unsqueeze(1), q_new, self.q)
            self.arc = torch.where(active & ~died, arc_new, self.arc)
            reward = reward + torch.where(active & ~died, (delta / (cfg.v * cfg.dt)).clamp(0, 1), torch.zeros_like(delta))
            tnew = torch.where(cone, TERM['cone'], torch.where(jl, TERM['jl'], torch.where(coll, TERM['collision'], torch.where(lateral | extra, TERM['lateral'], -1))))
            self.term = torch.where(died, tnew, self.term)
            success = (self.arc >= self.L_task - 1e-6) & active & ~died
            self.succ_latch |= success
            self.done_persistent |= died
        self.steps += 1
        trunc = (self.steps >= self.max_steps_b) & ~self.done_persistent
        term = self.done_persistent & ~trunc
        info = dict(success=self.succ_latch, stroke=self.stroke.clone(), term_reason=self.term.clone(),
                    died_jl=self.term == TERM['jl'], died_coll=self.term == TERM['collision'], died_ws=self.term == TERM['cone'],
                    died_drift=self.term == TERM['lateral'], died_tol=torch.zeros(B, dtype=torch.bool, device=dev),
                    progress=self.arc / self.L_task.clamp_min(1e-3))
        episode_done = self.done_persistent | trunc | self.succ_latch
        obs_pre = self._obs()
        info['terminal_obs'] = obs_pre; info['episode_done'] = episode_done
        if auto_reset:
            rows = episode_done.nonzero().squeeze(1)
            if rows.numel():
                self._sample_tasks(rows)
            self.done_persistent[:] = False
            obs = self._obs() if rows.numel() else obs_pre
        else:
            self.done_persistent |= trunc
            obs = obs_pre
        return obs, reward / cfg.sub, term, trunc, info


def load_jw(device='cuda'):
    """The joint-walk benchmark (xArm7, 100 tasks, ground-truth starts) and the recorded results."""
    T = np.load(os.path.join(JW, 'tasks.npz')); C = np.load(os.path.join(JW, 'cands.npz')); Rr = np.load(os.path.join(JW, 'rollouts.npz'))
    Bd = np.load(os.path.join(JW, 'bound.npz'))
    f = lambda a: torch.as_tensor(a, device=device, dtype=torch.float32)
    return dict(q0=f(C['q_start']), pts=f(T['path_pts']), tan=f(T['path_tan']), nrm=f(T['path_nrm']), L=f(Bd['L_lo']),
                rec={k: Rr[k] for k in Rr.files if k.endswith('_stroke') or k.endswith('_term') or k.endswith('_traj')})
