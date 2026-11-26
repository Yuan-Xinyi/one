"""Constraint levels C1-C4 on one rigid tool (plan, section 5), development version built on augment/gen.py.

Tool 'plate': the 100 x 50 mm eraser face of the real setup (face centre 0.12 m from the flange, whiteboard/eraser_ee_rigid.py),
tool axis = face normal.  Three face corners are the tool points: r0 (reference point), r1 (next corner along the long edge),
r2 (next corner along the short edge); the fourth corner follows from them.
  C1  r0 tracks the path, tool axis inside the cone                         3 equality rows   point contact
  C2  C1 and r1 on the task plane                                           4                 edge contact
  C3  C2 and r2 on the task plane                                           5                 face contact
  C4  C3 and the long edge r0 -> r1 along a given in-plane direction        6                 face contact with heading
One tool body and one contact rule for all four levels: the face corners (points) and the body above the face may touch the
table and may not go below it; arm links keep the clearance.  A corner that a level puts on the plane by an equality row is
judged by that row's residual (3 mm), not by the penetration test; at C3 and C4 the fourth corner lies on the plane with the
other three and is judged like them.  The levels differ by rows only.

The stepper here is augment/gen.py's with the three position rows replaced by the k rows of the level (the tool point tracks
its target, the plane and heading residuals are driven to zero); rule, layer, step refinement and end tests are unchanged,
except that the tool-table barrier of a tool with free corners has the offset TOOL_SAFE (the corners a level leaves free stay
0.3 mm above the table; with the zero offset used for the marker their height decays to the end test's 0.1 mm and ends the run).
At C1 with the marker it reproduces gen.rollout (checked in augment/levels_check.py).
"""
import math, os, time, zlib
import numpy as np, torch
from scipy.spatial import cKDTree
from . import scene as SC, task as T, gen as G, verify as V, starts as ST

HX, HY, FZ = 0.05, 0.025, 0.12
SC.TOOLS.setdefault('plate', dict(tip=(HX, HY, FZ), axis=(0.0, 0.0, 1.0), pts=((HX, HY, FZ), (-HX, HY, FZ), (HX, -HY, FZ), (-HX, -HY, FZ)),
                                  # the four face corners as points, then the body: two spheres 1 mm above the face, the stem
                                  spheres=((HX, HY, FZ, 0.0), (-HX, HY, FZ, 0.0), (HX, -HY, FZ, 0.0), (-HX, -HY, FZ, 0.0), (0.025, 0.0, 0.095, 0.024), (-0.025, 0.0, 0.095, 0.024), (0.0, 0.0, 0.055, 0.02), (0.0, 0.0, 0.02, 0.025))))
LEVELS = ('C1', 'C2', 'C3', 'C4'); NROW = dict(C1=3, C2=4, C3=5, C4=6)
FREE = dict(C1=(1, 2, 3), C2=(2, 3), C3=(), C4=())          # face corners still subject to the penetration test (indices into pts)
TOL_PLANE, TOL_HEAD = 0.003, math.radians(1.0)
TOOL_SAFE = 3e-4          # [m] offset of the tool-table barrier for free corners (with zero offset the height decays to the end test's bound)


class LRequest(T.Request):
    """A request with a constraint level and, for C4, the in-plane direction of the long edge (angle to the base x axis [deg],
    before the request's own rotation psi is added)."""

    def __init__(self, family, inst, a, c, cone, level='C1', heading=90.0, psi=0.0, split='dev', tool='plate', uid=None):
        super().__init__(family, inst, a, c, cone, psi=psi, split=split, tool=tool, uid=uid); self.level, self.heading = level, float(heading)

    @property
    def id(self):
        return super().id + f'-{self.level}' + (f'-h{self.heading:g}' if self.level == 'C4' else '')

    @property
    def dir(self):
        a = math.radians(self.heading + self.psi); return np.array([math.cos(a), math.sin(a), 0.0])


class LModel(G.Model):
    """gen.Model for a tool with face corners.  Every corner other than r0 has a height above the table and a row (its
    gradient): a level uses it as an equality row (the corner on the plane) or, when the level leaves the corner free, as its own
    barrier and end test (the corner above the plane).  The table test of gen.Model's tool channel keeps the body spheres only."""

    def __init__(self, tool='plate', level='C1', device='cuda', dtype=torch.float64):
        super().__init__(tool=tool, device=device, dtype=dtype); self.level = level; self.tool = tool; self.free = []
        if 'pts' in SC.TOOLS[tool]:
            pts = np.asarray(SC.TOOLS[tool]['pts']); self.it = self.it[len(pts):]; self.free = [j - 1 for j in FREE[level]]          # columns of the corner arrays (corners 1, 2, 3)
            self.rel = torch.as_tensor(pts[1:] - pts[0], device=self.dev, dtype=self.dt)          # r1 - r0, r2 - r0, r3 - r0 in the flange frame

    def pack(self, q, grad=True):
        pk = super().pack(q, grad)
        if 'pts' in SC.TOOLS[self.tool]:
            _, R, J, _ = self.kin.tcp_fk_jac(q); Jw = J[:, 3:]; rho = (R @ self.rel.T.unsqueeze(0)).transpose(1, 2); n = torch.tensor([0.0, 0.0, 1.0], device=self.dev, dtype=self.dt)
            pk['ch'] = pk['p'][:, 2:3] + rho[:, :, 2] - SC.PLANE_Z; pk['cg'] = pk['Jp'][:, 2:3] - torch.linalg.cross(n.expand_as(rho), rho) @ Jw; pk['rho1'] = rho[:, 0]; pk['Jw'] = Jw
        return pk

    def lite(self, q):
        """The entries of pack() that rows() needs, without the collision model (for the start projection)."""
        p, R, J, _ = self.kin.tcp_fk_jac(q); Jw = J[:, 3:]; rho = (R @ self.rel.T.unsqueeze(0)).transpose(1, 2); n = torch.tensor([0.0, 0.0, 1.0], device=self.dev, dtype=self.dt)
        return dict(p=p, Jp=J[:, :3], ch=p[:, 2:3] + rho[:, :, 2] - SC.PLANE_Z, cg=J[:, 2:3] - torch.linalg.cross(n.expand_as(rho), rho) @ Jw, rho1=rho[:, 0], Jw=Jw)

    def legal(self, q, cone_deg, chunk=4096):
        ok = super().legal(q, cone_deg, chunk)
        if self.free:
            ok = ok & torch.cat([self.pack(q[a:a + chunk], grad=False)['ch'][:, self.free].amin(1) >= G.EPS_C for a in range(0, q.shape[0], chunk)])
        return ok

    def rows(self, q, pk, pt, dirs=None):
        """Equality rows of the level at q: A (B,k,7) and the step they ask for b (B,k): the tool point to its target pt, the
        heights of the constrained corners and the heading residual to zero."""
        k = NROW[self.level]; A = [pk['Jp']]; b = [pt - pk['p']]; nc = min(k - 3, 2)
        if nc > 0:
            A.append(pk['cg'][:, :nc]); b.append(-pk['ch'][:, :nc])
        if k == 6:
            n = torch.tensor([0.0, 0.0, 1.0], device=self.dev, dtype=self.dt); e = torch.linalg.cross(n.expand_as(dirs), dirs); ln = pk['rho1'].norm(dim=1, keepdim=True)
            A.append((torch.linalg.cross(pk['rho1'], e) / ln).unsqueeze(1) @ pk['Jw']); b.append(-((e * pk['rho1']).sum(-1, keepdim=True) / ln))
        return torch.cat(A, 1), torch.cat(b, 1)

    def residuals(self, q, dirs=None):
        """Largest height of the constrained corners [m] and heading error [rad] of configurations q (0 where a level has none)."""
        pk = self.pack(q, grad=False); k = NROW[self.level]; z = torch.zeros(q.shape[0], device=self.dev, dtype=self.dt)
        pl = pk['ch'][:, :min(k - 3, 2)].abs().amax(1) if k > 3 else z
        hd = torch.acos((pk['rho1'] * dirs).sum(-1).div(pk['rho1'].norm(dim=1)).clamp(-1, 1)) if k == 6 else z
        return pl, hd


def _pinv(A, lam):
    k = A.shape[1]; return A.transpose(1, 2) @ torch.linalg.inv(A @ A.transpose(1, 2) + lam * torch.eye(k, device=A.device, dtype=A.dtype))


@torch.no_grad()
def rollout(model, paths, ridx, cone, q0, dirs=None, keep=True, rule='margin', layer=True, **par):
    """gen.rollout with the equality rows of model.level.  dirs (B,3): heading direction of every row (C4)."""
    pr = dict(G.PAR); pr.update(par); S, P, n = paths; dev, dt = model.dev, model.dt; B = q0.shape[0]; I7 = torch.eye(7, device=dev, dtype=dt)
    q = q0.clone(); th = torch.deg2rad(cone.to(dt)); k = torch.ones(B, dtype=torch.long, device=dev); s = torch.zeros(B, device=dev, dtype=dt)
    hcap = torch.full((B,), 1e9, device=dev, dtype=dt); done = torch.zeros(B, dtype=torch.bool, device=dev); term = torch.zeros(B, dtype=torch.long, device=dev)
    nlay_fail = torch.zeros(B, dtype=torch.long, device=dev); HS, HQ, HA = [s.clone()], [q.clone()], [torch.ones(B, dtype=torch.bool, device=dev)]; n_iter = 0
    tool_safe = TOOL_SAFE if 'pts' in SC.TOOLS[model.tool] else 0.0          # a tool with free face corners: the barrier holds them a little above the end test's 0.1 mm

    def viol(pk, qq):
        v = torch.zeros(qq.shape[0], dtype=torch.long, device=dev)
        v = torch.where(pk['tool'] < G.EPS_C, torch.full_like(v, 5), v)
        if model.free:
            v = torch.where(pk['ch'][:, model.free].amin(1) < G.EPS_C, torch.full_like(v, 5), v)
        v = torch.where(pk['clear'] < G.EPS_C, torch.full_like(v, 3), v); v = torch.where(pk['ang'] > th - G.EPS_ANG, torch.full_like(v, 2), v)
        return torch.where(((qq < model.lo + G.EPS_Q) | (qq > model.hi - G.EPS_Q)).any(1), torch.full_like(v, 1), v)

    for _ in range(3):          # the start configurations onto the rows of the first path point
        pk = model.pack(q, grad=False); A, b = model.rows(q, pk, P[ridx, 0], dirs); q = q + (_pinv(A, pr['lam']) @ b.unsqueeze(-1)).squeeze(-1)
    pk = model.pack(q); HQ[0] = q.clone(); v0 = viol(pk, q); done |= v0 > 0; term = torch.where(v0 > 0, v0, term)
    while not bool(done.all()):
        act = ~done; kk = k.clamp_max(S.shape[1] - 1); s_hi = S[ridx, kk]; s_lo = S[ridx, kk - 1]; st = torch.minimum(s_hi, s + hcap); f = ((st - s_lo) / (s_hi - s_lo).clamp_min(1e-12)).unsqueeze(1)
        pt = P[ridx, kk - 1] + f * (P[ridx, kk] - P[ridx, kk - 1]); h = (st - s); A, b = model.rows(q, pk, pt, dirs); Ai = _pinv(A, pr['lam']); Pn = I7 - Ai @ A; dq_t = (Ai @ b.unsqueeze(-1)).squeeze(-1)
        m_cone = (th - pk['ang']) / th; g_cone = -pk['g_ang'] / th.unsqueeze(1); m_coll = pk['clear'] / pr['coll_scale']; g_coll = pk['g_clear'] / pr['coll_scale']
        if rule == 'margin':
            qb = (q - model.mid) / model.half; m_jl = (1 - qb.abs()) / pr['jl_scale']; g_jl = torch.diag_embed(-torch.sign(qb) / (model.half * pr['jl_scale']))
            ms = torch.cat([m_cone.unsqueeze(1), m_coll.unsqueeze(1), m_jl], 1); gs = torch.cat([g_cone.unsqueeze(1), g_coll.unsqueeze(1), g_jl], 1)
            d = (torch.softmax(-ms / pr['tau'], dim=1).unsqueeze(-1) * gs).sum(1); d = (Pn @ d.unsqueeze(-1)).squeeze(-1); dq_des = dq_t + pr['ks'] * h.unsqueeze(1) * d / d.norm(dim=1, keepdim=True).clamp_min(1e-9)
        else:
            dq_des = dq_t
        dq = dq_des
        if layer:
            lo_e, hi_e = torch.minimum(model.lo + G.BOX_Q - q, torch.zeros_like(q)), torch.maximum(model.hi - G.BOX_Q - q, torch.zeros_like(q))
            gb = torch.stack([g_cone, g_coll, pk['g_tool'] / pr['coll_scale']], 1); bb = -pr['alpha'] * h.unsqueeze(1) * torch.stack([m_cone - pr['m_safe'], m_coll - pr['m_safe'], (pk['tool'] - tool_safe) / pr['coll_scale']], 1)
            if model.free:          # one barrier per corner the level leaves free
                gb = torch.cat([gb, pk['cg'][:, model.free] / pr['coll_scale']], 1); bb = torch.cat([bb, -pr['alpha'] * h.unsqueeze(1) * (pk['ch'][:, model.free] - tool_safe) / pr['coll_scale']], 1)
            need = act & (((dq_des < lo_e) | (dq_des > hi_e)).any(1) | (((gb * dq_des.unsqueeze(1)).sum(-1)) < bb).any(1)); idx = need.nonzero().squeeze(1)
            if idx.numel():
                Pc = Pn[idx].cpu().numpy(); dd = dq_des[idx].cpu().numpy(); lc, hc = lo_e[idx].cpu().numpy(), hi_e[idx].cpu().numpy()
                gP = (gb[idx] @ Pn[idx]).cpu().numpy(); hb = (bb[idx] - (gb[idx] * dq_des[idx].unsqueeze(1)).sum(-1)).cpu().numpy(); sol = np.zeros((len(idx), 7)); okf = np.ones(len(idx), bool)
                for i in range(len(idx)):
                    Gb = np.vstack([Pc[i], -Pc[i]]); hbx = np.concatenate([lc[i] - dd[i], dd[i] - hc[i]]); y = G.ldp(np.vstack([Gb, gP[i]]), np.concatenate([hbx, hb[i]]))
                    if y is None:
                        okf[i] = False; y = G.ldp(Gb, hbx)
                    if y is not None:
                        sol[i] = Pc[i] @ y
                dq = dq_des.clone(); dq[idx] = dq_des[idx] + torch.as_tensor(sol, device=dev, dtype=dt); nlay_fail[idx] += torch.as_tensor(~okf, device=dev).long()
        q_try = q + dq; pk2 = model.pack(q_try); A2, b2 = model.rows(q_try, pk2, pt, dirs); res = b2.norm(dim=1); v = viol(pk2, q_try)
        num_bad = (dq.abs().amax(1) > pr['dq_max']) | (res > pr['tol_num']) | ~torch.isfinite(dq).all(1)
        q_new = q_try + (_pinv(A2, pr['lam']) @ b2.unsqueeze(-1)).squeeze(-1)          # Newton correction onto the rows
        v = torch.where((v == 0) & ((q_new < model.lo + G.EPS_Q) | (q_new > model.hi - G.EPS_Q)).any(1), torch.ones_like(v), v)
        acc = act & ~num_bad & (v == 0); rej = act & ~acc
        if 'pts' in SC.TOOLS[model.tool]:          # the row quantities of the corrected configuration (the heights and the heading of the uncorrected one would be corrected twice)
            pk2.update(model.lite(q_new))
        else:
            pk2['p'] = pt
        q = torch.where(acc.unsqueeze(1), q_new, q); s = torch.where(acc, st, s); k = torch.where(acc & (st >= s_hi - 1e-12), k + 1, k)
        for key in pk:
            a_ = acc.view(-1, *([1] * (pk[key].dim() - 1))); pk[key] = torch.where(a_, pk2[key], pk[key])
        hcap = torch.where(acc, hcap * 2, 0.5 * h); stop = rej & (hcap < pr['h_min'])
        term = torch.where(stop, torch.where(v > 0, v, torch.full_like(v, 4)), term); fin = acc & (k >= n[ridx]); done = done | stop | fin; n_iter += 1
        if keep:
            HS.append(s.clone()); HQ.append(q.clone()); HA.append(acc.clone())
    out = dict(term=term.cpu().numpy(), s=s.cpu().numpy(), lay_fail=nlay_fail.cpu().numpy(), n_iter=n_iter)
    if keep:
        HS, HQ, HA = torch.stack(HS, 1).cpu().numpy(), torch.stack(HQ, 1).cpu().numpy(), torch.stack(HA, 1).cpu().numpy()
        out['S'] = [HS[i, HA[i]] for i in range(B)]; out['Q'] = [HQ[i, HA[i]] for i in range(B)]
    return out


# ------------------------------------------------------------------ start candidates of a level
_T = {}


def table(model):
    """The table of random configurations with the tool point and axis of this model's tool (cached per tool)."""
    if model.tool not in _T:
        f = os.path.join(os.path.dirname(__file__), 'runs', f'fk_table_{model.tool}.npz')
        if not os.path.exists(f):
            q = np.load(ST.SRC_TABLE)['q']; pos, zax = [], []
            with torch.no_grad():
                for a in range(0, len(q), 50000):
                    p, R, _, _ = model.kin.tcp_fk_jac(torch.as_tensor(q[a:a + 50000], device=model.dev, dtype=model.dt)); pos.append(p.float().cpu().numpy()); zax.append(R[:, :, 2].float().cpu().numpy())
            np.savez_compressed(f, q=q.astype(np.float32), pos=np.concatenate(pos), zax=np.concatenate(zax))
        z = np.load(f); _T[model.tool] = (z['q'], cKDTree(np.concatenate([z['pos'] * ST.POS_SCALE, z['zax']], 1).astype(np.float32)))
    return _T[model.tool]


@torch.no_grad()
def pools(model, reqs, n_pool=128, n_block=1, seed=0, shrink=0.9, rows=32768, iters=40):
    """Candidate pools of requests of model.level: the sequence of augment.starts.pools (directions inside the cone, nearest table
    entries, random order) projected onto (tool point, drawn axis) and then, by Newton steps on the rows of the level, onto the
    level's own start set (for C3 and C4 the drawn axis is the plane normal itself); legal = converged, start test passed,
    residuals of the level below 1e-5.  Returns cands (R, n_pool, 7) and per-request statistics."""
    Tq, tree = table(model); N_B, N_D = ST.N_SEED, ST.N_DIR; k = N_B // N_D; n_seed = n_block * N_B; TT = lambda x: torch.as_tensor(np.asarray(x), device=model.dev, dtype=model.dt)
    cands = np.full((len(reqs), n_pool, 7), np.nan); stats = []; step = max(1, rows // n_seed); flat = model.level in ('C3', 'C4')
    for a in range(0, len(reqs), step):
        sub = reqs[a:a + step]; Rn = len(sub); seeds = np.zeros((Rn, n_seed, 7), np.float32); zz = np.zeros((Rn, n_seed, 3)); p0 = np.zeros((Rn, 3))
        for i, r in enumerate(sub):
            p0[i] = r.at([0.0])[0][0]
            for b in range(n_block):
                rng = np.random.default_rng([seed, zlib.crc32(r.id.encode())] + ([b] if b else [])); d = ST._cone_dirs(SC.AXIS_T, (0.0 if flat else shrink) * r.cone, N_D, rng)
                _, ids = tree.query(np.concatenate([np.repeat(p0[i][None] * ST.POS_SCALE, N_D, 0), d], 1).astype(np.float32), k=k * (b + 1) * (N_D if flat else 1)); ids = ids.reshape(N_D, -1)
                ids = ids[0].reshape(-1)[N_B * b:N_B * (b + 1)] if flat else ids[:, k * b:].reshape(-1)          # one direction only at C3 / C4: its N_SEED nearest entries
                perm = rng.permutation(N_B); seeds[i, b * N_B:(b + 1) * N_B] = Tq[ids][perm]; zz[i, b * N_B:(b + 1) * N_B] = np.repeat(d, k, 0)[perm]
        P0 = TT(np.repeat(p0, n_seed, 0)); q, conv = ST.project(model, TT(seeds.reshape(-1, 7)), P0, TT(zz.reshape(-1, 3))); dirs = TT(np.repeat(np.stack([r.dir for r in sub]), n_seed, 0)) if model.level == 'C4' else None
        if NROW[model.level] > 3:
            for _ in range(iters):
                A, b = model.rows(q, model.lite(q), P0, dirs); q = (q + (_pinv(A, 1e-10) @ b.unsqueeze(-1)).squeeze(-1)).clamp(model.lo, model.hi)
            _, b = model.rows(q, model.lite(q), P0, dirs); conv = conv & (b.abs().amax(1) < 1e-5)
            if model.level == 'C4':          # the heading row is the sine of the error: the long edge must also point along the direction, not against it
                conv = conv & (model.residuals(q, dirs)[1] < 1e-3)
        cone = TT(np.repeat([r.cone for r in sub], n_seed)); ok = (model.legal(q, cone) & conv).view(Rn, n_seed).cpu().numpy(); q = q.view(Rn, n_seed, 7).cpu().numpy()
        for i in range(Rn):
            ql = q[i][ok[i]]; _, ui = np.unique(np.round(ql, 3), axis=0, return_index=True); ql = ql[np.sort(ui)]; m = min(len(ql), n_pool); cands[a + i, :m] = ql[:m]
            stats.append(dict(tried=n_seed, legal=int(ok[i].sum()), unique=len(ui), pool=m))
    return cands, stats


def trials(model, reqs, starts, chunk=3072, ds=0.002, **par):
    """augment.run.trials for requests of model.level."""
    ri = np.concatenate([np.full(len(s), i) for i, s in enumerate(starts)]).astype(int); out = [dict(term=np.zeros(len(s), int), s=np.zeros(len(s)), lay_fail=np.zeros(len(s), int), paths={}) for s in starts]
    if len(ri) == 0:
        return out
    q0 = np.concatenate([np.asarray(s, float).reshape(-1, 7) for s in starts]); loc = np.concatenate([np.arange(len(s)) for s in starts]); order = np.argsort([reqs[i].length for i in ri], kind='stable'); TT = lambda x, **k: torch.as_tensor(np.asarray(x), device=model.dev, **k)
    for a in range(0, len(order), chunk):
        ids = order[a:a + chunk]; ur, inv = np.unique(ri[ids], return_inverse=True); paths = G.pad_paths([reqs[i] for i in ur], model, ds)
        r = rollout(model, paths, TT(inv, dtype=torch.long), TT([reqs[i].cone for i in ri[ids]], dtype=model.dt), TT(q0[ids], dtype=model.dt), dirs=TT(np.stack([reqs[i].dir for i in ri[ids]]), dtype=model.dt) if model.level == 'C4' else None, **par)
        for j, g in enumerate(ids):
            o = out[ri[g]]; o['term'][loc[g]] = r['term'][j]; o['s'][loc[g]] = r['s'][j]; o['lay_fail'][loc[g]] = r['lay_fail'][j]
            if r['term'][j] == 0:
                o['paths'][int(loc[g])] = (r['S'][j], r['Q'][j])
    return out


# ------------------------------------------------------------------ verification of a level (numpy, augment/verify.py's kinematics)
class LBody(V.Body):
    def __init__(self, tool, level):
        super().__init__(tool); self.pts = np.asarray(SC.TOOLS[tool]['pts']); npt = len(self.pts); it = np.nonzero(self.is_tool)[0]
        self.tab = np.zeros(len(self.r), bool); self.tab[[it[j] for j in range(len(it)) if j >= npt or j in FREE[level]]] = True          # tool spheres under the penetration test at this level


def verify(req, S, Q, tol_pos=0.003):
    """The verifier's checks for a request with a level: augment.verify.verify on the reference point r0, with the tool-table test
    on the corners the level leaves free and the body, plus the level's own rows: plane residual of the constrained corners
    <= TOL_PLANE and, at C4, the heading error <= TOL_HEAD, on the same refinement of every segment."""
    if (req.tool, req.level) not in V._BODY:
        V._BODY[(req.tool, req.level)] = LBody(req.tool, req.level)
    body = V._BODY[(req.tool, req.level)]; S = np.asarray(S, float); Q = np.asarray(Q, float); k = NROW[req.level]

    class _B:          # the body handed to verify.verify: its tool-table distance uses the level's set
        r, pi, pj, rsum, lp, bc, br, c, link, is_tool, arm_g, tip, axis = body.r, body.pi, body.pj, body.rsum, body.lp, body.bc, body.br, body.c, body.link, body.is_tool, body.arm_g, body.tip, body.axis

        @staticmethod
        def measure(q, full=False):
            o = V.Body.measure(body, q, full); T_ = V.fk(q); Tl = T_[:, body.link[body.tab]]; x = np.einsum('nkij,kj->nki', Tl[:, :, :3, :3], body.c[body.tab]) + Tl[:, :, :3, 3]
            o[4] = (x[:, :, 2] - body.r[body.tab][None] - SC.PLANE_Z).min(1); return o
    V._BODY[req.tool] = _B; res = V.verify(req, S, Q, tol_pos=tol_pos); V._BODY.pop(req.tool, None)
    if res['reason'] == 'incomplete' or k == 3:
        return res
    # the level's rows on the same refinement as verify.verify's first pass
    dS = np.diff(S); dQ = np.abs(np.diff(Q, axis=0)).max(1); kk = np.maximum(1, np.ceil(np.maximum(dS / V.DS_MAX, dQ / V.DQ_MAX) - 1e-9).astype(int)); seg = np.repeat(np.arange(len(kk)), kk); f = (np.arange(len(seg)) - np.repeat(np.cumsum(kk) - kk, kk) + 1) / kk[seg]
    s1 = np.concatenate([S[:1], S[:-1][seg] + f * dS[seg]]); q1 = np.concatenate([Q[:1], Q[:-1][seg] + f[:, None] * np.diff(Q, axis=0)[seg]]); pl = np.zeros(len(q1)); hd = np.zeros(len(q1))
    for a in range(0, len(q1), 4096):
        T7 = V.fk(q1[a:a + 4096])[:, 7]; x = np.einsum('nij,kj->nki', T7[:, :3, :3], body.pts) + T7[:, None, :3, 3]; pl[a:a + 4096] = np.abs(x[:, 1:(k - 2 if k < 6 else 3), 2] - SC.PLANE_Z).max(1)
        if k == 6:
            e = x[:, 1] - x[:, 0]; hd[a:a + 4096] = np.arccos(np.clip((e @ req.dir) / np.linalg.norm(e, axis=1), -1, 1))
    res['max_plane_res'] = float(pl.max()); res['max_heading_deg'] = float(np.degrees(hd.max())); bad = (pl > TOL_PLANE) | (hd > TOL_HEAD)
    if bad.any() and (res['status'] == 'valid' or s1[bad].min() < res['fail_s']):
        res.update(status='invalid', reason='plane' if pl[np.argmax(bad)] > TOL_PLANE else 'heading', fail_s=float(s1[bad].min()))
    return res


# ------------------------------------------------------------------ reference route for a level: beam search over the self-motion
@torch.no_grad()
def beam(model, req, starts, K=512, B=8, wp=0.01, dq=0.15, cell=0.35, buf_cone=0.03, buf_c=0.002, n_out=8, budget=10.0, seed=0):
    """augment.refbeam.solve with the rows of model.level: children by the minimum-norm step of the rows plus a random step in
    their null space, Newton steps onto the rows, the level's start test with inner buffers; no margin rule, no correction layer."""
    t0 = time.perf_counter(); dev, dt = model.dev, model.dt; info = dict(layers=0, reached=0.0, t=0.0, n_end=0)
    if len(starts) == 0:
        return [], info
    TT = lambda x: torch.as_tensor(np.asarray(x), device=dev, dtype=dt); th = math.radians(req.cone); gen = torch.Generator(device=dev).manual_seed(seed); k6 = model.level == 'C4'
    M = max(2, math.ceil(req.length / wp)); sk = np.linspace(0.0, req.length, M + 1); pk_ = TT(req.at(sk)[0]); I7 = torch.eye(7, device=dev, dtype=dt); d1 = TT(req.dir)
    lo, hi = model.lo + 1e-3, model.hi - 1e-3; base = torch.tensor([20 ** j for j in range(7)], device=dev, dtype=torch.long); dd = lambda n: d1.expand(n, 3) if k6 else None

    def newton(q, p, n=2):
        for _ in range(n):
            A, b = model.rows(q, model.lite(q), p, dd(q.shape[0])); q = q + (_pinv(A, 1e-10) @ b.unsqueeze(-1)).squeeze(-1)
        return q

    def test(q, p):
        ok = torch.zeros(q.shape[0], dtype=torch.bool, device=dev); sc = torch.zeros(q.shape[0], device=dev, dtype=dt)
        for a in range(0, q.shape[0], 4096):
            qq = q[a:a + 4096]; pc = model.pack(qq, grad=False); jm = torch.minimum(qq - lo, hi - qq).amin(1); _, b = model.rows(qq, pc, p[a:a + 4096], dd(qq.shape[0]))
            o = (jm > 0) & (pc['ang'] <= (1 - buf_cone) * th - G.EPS_ANG) & (pc['clear'] >= buf_c) & (pc['tool'] >= G.EPS_C) & (b.abs().amax(1) < 1e-6)
            if model.free:
                o &= pc['ch'][:, model.free].amin(1) >= 2 * G.EPS_C
            ok[a:a + 4096] = o; sc[a:a + 4096] = torch.minimum(torch.minimum((th - pc['ang']) / th, pc['clear'] / 0.05), torch.minimum(qq - model.lo, model.hi - qq).div(model.half * 0.1).amin(1))
        return ok, sc

    q = newton(TT(starts[:K]), pk_[0].expand(min(len(starts), K), 3), 3); ok, _ = test(q, pk_[0].expand(q.shape[0], 3)); q = q[ok]; layers = [q]; parents = [None]
    for k in range(1, M + 1):
        if q.shape[0] == 0 or time.perf_counter() - t0 > budget - 0.5:
            break
        n = q.shape[0]; A, b = model.rows(q, model.lite(q), pk_[k].expand(n, 3), dd(n)); Ai = _pinv(A, 1e-10); step = (Ai @ b.unsqueeze(-1)).squeeze(-1); Pn = I7 - Ai @ A
        z = torch.randn((n, B, 7), device=dev, dtype=dt, generator=gen); d = (Pn.unsqueeze(1) @ z.unsqueeze(-1)).squeeze(-1)
        d = d / d.abs().amax(-1, keepdim=True).clamp_min(1e-9) * (dq * (0.2 + 0.8 * torch.rand((n, B, 1), device=dev, dtype=dt, generator=gen))); d[:, 0] = 0.0
        ch = (q.unsqueeze(1) + step.unsqueeze(1) + d).reshape(-1, 7); par = torch.arange(n, device=dev).repeat_interleave(B); tgt = pk_[k].expand(ch.shape[0], 3)
        ch = newton(ch, tgt, 2); ok, sc = test(ch, tgt); ch, par, sc = ch[ok], par[ok], sc[ok]
        if ch.shape[0] > K:
            key = (((ch - model.lo) / cell).floor().long().clamp(0, 19) * base).sum(1); p1 = torch.argsort(sc, descending=True); k2 = key[p1]; p2 = torch.argsort(k2, stable=True); k3 = k2[p2]
            first = torch.ones_like(k3, dtype=torch.bool); first[1:] = k3[1:] != k3[:-1]; best = p1[p2[first]]
            if best.numel() >= K:
                keep = best[torch.randperm(best.numel(), device=dev, generator=gen)[:K]]
            else:
                rest = torch.ones(ch.shape[0], dtype=torch.bool, device=dev); rest[best] = False; keep = torch.cat([best, p1[rest[p1]][:K - best.numel()]])
            ch, par = ch[keep], par[keep]
        q = ch; layers.append(q); parents.append(par)
    full = len(layers) == M + 1 and layers[-1].shape[0] > 0; info.update(layers=len(layers) - 1, of=M, reached=float(sk[len(layers) - 1] if layers[-1].shape[0] else sk[max(len(layers) - 2, 0)]), n_end=int(layers[-1].shape[0]) if full else 0); out = []
    if full:
        ends = torch.randperm(layers[-1].shape[0], device=dev, generator=gen)[:n_out]; ss = req.sample(); ps = TT(req.at(ss)[0])
        for e in ends.tolist():
            chain = []; j = e
            for k in range(M, -1, -1):
                chain.append(layers[k][j]); j = int(parents[k][j]) if k > 0 else 0
            Qw = torch.stack(chain[::-1]).cpu().numpy(); Q = newton(TT(np.stack([np.interp(ss, sk, Qw[:, c]) for c in range(7)], 1)), ps, 3)
            if bool(model.legal(Q, req.cone).all()):
                out.append((ss, Q.cpu().numpy()))
    info['t'] = time.perf_counter() - t0; info['n_out'] = len(out)
    return out, info
