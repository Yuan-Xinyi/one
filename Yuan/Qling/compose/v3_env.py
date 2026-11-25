"""Plan, third version (reports/plan_v3_1126_zh.md): the forced-progress environment of the line-following paper with two
more constraint blocks and with constraints that change on the way.  A subclass of the layer environment of experiment 0;
nothing in the paper's repository is changed.

Per-row scenario (compose.v3_env.SC, arrays of one value per task row, read at reset):
  wall_n (N,3), wall_d (N,)   a wall: every collision sphere (centre x, radius r) must keep  wall_n . x - wall_d - r >= 0
  wall_from (N,)              arc from which the wall is a constraint (0: from the start, inf: never)
  cone_tight (N,), cone_from  the tolerance becomes cone_tight [deg] at the arc cone_from (inf: never)
  know_wall (N,), know_cone   arc from which the controller treats the coming block as active (the one-step rule and the
                              correction layer); equal to wall_from / cone_from for a controller that is not told in advance
  win0, win1 (N,), win_u (N,n)  the law moves along the fixed null-space direction win_u while the arc is in [win0, win1)
Missing keys mean "none".  A violated wall ends the run like any other constraint (termination reason 'wall').
Base rule of the plan: margin ascent over all blocks (soft minimum of the cone, collision / tip-over, wall and joint-limit
margins) behind the correction layer, one parameter set: alpha 5, m_safe 0.1, null-space speed 0.5 rad/s.
"""
import math
import numpy as np, torch
import compose.exp0_layer as e

rec = e.rec; SC = {}; TERM_WALL = 11; e.TERM_NAMES[TERM_WALL] = 'wall'
BASE = dict(alpha=5.0, m_safe=0.1, speed=0.5)
INF = float('inf')


class V3Env(e.LayerEnv):
    def reset(self, *a, **k):
        out = super().reset(*a, **k); B = self.n_envs; dev = self.device; dt = self.kin.dtype

        def col(key, default, shape=()):
            t = torch.full((B,) + shape, default, device=dev, dtype=dt)
            if key in SC:
                v = torch.as_tensor(np.asarray(SC[key]), device=dev, dtype=dt); t[:len(v)] = v
            return t
        self.wall_n = col('wall_n', 0.0, (3,)); self.wall_d = col('wall_d', 0.0); self.wall_from = col('wall_from', INF)
        self.cone_tight = col('cone_tight', 0.0); self.cone_from = col('cone_from', INF)
        self.know_wall = torch.minimum(col('know_wall', INF), self.wall_from); self.know_cone = torch.minimum(col('know_cone', INF), self.cone_from)
        self.win0 = col('win0', INF); self.win1 = col('win1', -INF)
        self.win_u = col('win_u', 0.0, (self.kin.lmt_lo.shape[0],)) if 'win_u' in SC else None
        self.NB = 3 if 'wall_n' in SC else 2
        self.len_b = col('L', 0.0)       # path length of the row (for the predictor's preview)
        return out

    def wall_margin(self, tfs):
        """Smallest signed clearance [m] of the collision spheres from the wall, (B,)."""
        x = self.collision.sphere_positions(tfs)
        return ((x * self.wall_n.unsqueeze(1)).sum(-1) - self.wall_d.unsqueeze(1) - self.collision.radii).amin(1)

    def margins(self, q):
        """Cone, collision / tip-over and (if the scenario has one) wall margins, as the controller is allowed to know them."""
        with torch.enable_grad():
            qg = q.detach().clone().requires_grad_(True)
            _, R, _, _, tfs = self.kin.tcp_fk_jac_links(qg)
            z = R[:, :, 2]; cur = torch.acos(torch.as_tensor(self._cc(), device=q.device, dtype=q.dtype).expand(q.shape[0]).clamp(-1, 1))
            theta = torch.where(self.arc_progress >= self.know_cone, torch.deg2rad(self.cone_tight), cur)
            ang = torch.acos((z * self.n_target).sum(-1).clamp(-1 + 1e-7, 1 - 1e-7))
            ms = [(theta - ang) / theta, (self.collision.min_margin(tfs) - self.collision.margin) / e.MODE['coll_scale']]
            if self.NB == 3:
                known = self.arc_progress >= self.know_wall
                ms.append(torch.where(known, self.wall_margin(tfs) / e.MODE['coll_scale'], torch.full_like(ms[0], 9.0)))
            gs = [torch.autograd.grad(m_.sum(), qg, retain_graph=True)[0] for m_ in ms]
        return torch.stack(ms, 1).detach(), torch.stack(gs, 1).detach(), z.detach(), theta.detach()

    def step(self, actions, auto_reset=True):
        was = ~self.done_persistent.clone()
        tight = self.arc_progress >= self.cone_from                    # the tolerance changes here (the paper's own termination test then uses it)
        if bool(tight.any()):
            self.cone_deg_b = torch.where(tight, self.cone_tight.to(self.cone_deg_b.dtype), self.cone_deg_b)
            self.cos_cone_b = torch.where(tight, torch.cos(torch.deg2rad(self.cone_tight)).to(self.cos_cone_b.dtype), self.cos_cone_b)
        obs, rew, te, tr, info = super().step(actions, auto_reset)
        if self.NB == 3:
            wv = was & (self.arc_progress >= self.wall_from) & (self.wall_margin(self.kin.link_transforms(self.q)) < 0) & ~te
            if bool(wv.any()):
                te = te | wv; info['term_reason'] = torch.where(wv, torch.full_like(info['term_reason'], TERM_WALL), info['term_reason'])
                self.done_persistent = self.done_persistent | wv
        return obs, rew, te, tr, info


rec.NSRLBatchedEnv = V3Env


def run(rob, spec, q0, L, cone, method, scenario=None, **params):
    """e.run on at most 2500 rows with a scenario; the base rule's parameters unless given."""
    assert len(q0) <= 2500
    SC.clear(); SC.update(scenario or {})
    p = dict(BASE) if method.startswith(('margin', 'fore')) else {}
    p.update(params)
    if method.endswith('+layer') and not method.startswith('margin'):
        p.setdefault('alpha', BASE['alpha']); p.setdefault('m_safe', BASE['m_safe'])
    return e.run(rob, 'jointwalk', spec, q0, L, None if cone == 30 else cone, method, **p)


def make_walls(rob, q_gt, L, seed=0, gap=(0.02, 0.05)):
    """One wall per task, placed against the witness trajectory: a random direction u, the plane  u . x = h + gap  where h is the
    largest reach of any collision sphere of the witness along u (sampled every 2 cm) and gap is uniform in `gap` [m]."""
    env, _ = rec.make_env(rob, 'straight', 1, classical=True); kin, coll = env.kin, env.collision; N = len(L); rng = np.random.default_rng(seed)
    u = rng.normal(size=(N, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True); g = rng.uniform(*gap, size=N); wd = np.zeros(N)
    with torch.no_grad():
        for i in range(N):
            G = int(round(L[i] / 0.01)) + 1; q = torch.as_tensor(q_gt[i, :G:2], device=rec.dev, dtype=kin.dtype)
            x = coll.sphere_positions(kin.link_transforms(q)); ut = torch.as_tensor(u[i], device=rec.dev, dtype=x.dtype)
            h = float(((x * ut).sum(-1) + coll.radii).max()); wd[i] = -(h + g[i])
    del env
    return (-u).astype(np.float32), wd.astype(np.float32), g.astype(np.float32)


def witness_ok(rob, q_gt, L, v=0.2):
    """Witness trajectories whose joint velocity and acceleration at the task speed stay inside the limits of the deployed config."""
    import yaml
    y = yaml.safe_load(open(f'{e.SLF}/runs/scratch480/deployed_{rob}/config.yaml'))['env']; qd = np.asarray(y['qd_limit']); qdd = np.asarray(y['qdd_limit'])
    ok = np.zeros(len(L), bool); worst = np.zeros((len(L), 2))
    for i in range(len(L)):
        G = int(round(L[i] / 0.01)) + 1; q = q_gt[i, :G].astype(np.float64); d1 = np.gradient(q, 0.01, axis=0) * v; d2 = np.gradient(d1, 0.01, axis=0) * v
        worst[i] = (np.abs(d1) / qd).max(), (np.abs(d2) / qdd).max(); ok[i] = worst[i, 0] <= 1.0 and worst[i, 1] <= 1.0
    return ok, worst
