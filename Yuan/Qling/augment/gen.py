"""Generator side of the augmentation study: batched model (kinematics, collision, margins with their joint-space gradients) and
the geometric stepper that advances by arc length of the target path.

Stepper (plan, section 3; the reference prototype built from existing parts):
  task        the tool reference point tracks the target point of the current progress (the path's own order; no nearest-point
              matching): J_p dq = p(s + h) - p_now, so the tracking error of a point never accumulates;
  rule        margin ascent: the remaining motion moves along the gradient of the soft minimum of all margins (cone, collision /
              table, joint limits), projected onto the null space of J_p; its size is a rate per metre of path (KS);
  layer       the closest step to the wanted one that keeps the task step exactly and satisfies as hard constraints the joint
              range and the first-order barriers  g . dq >= -ALPHA h (m - M_SAFE)  of the cone and of the non-contact clearance
              (exact per row, least-distance programming through non-negative least squares).
  contact     the distance of the tool body to the table is not a margin: the tool is allowed to touch the table, so the rule
              does not try to enlarge that distance (it would only pull the tilt to zero and remove the freedom of the cone);
              it enters the layer as a barrier with zero offset (no penetration) and the end test.
After every accepted step the configuration is corrected onto the target point by one Newton step, so that the task step of
the next iteration is proportional to its arc step (a constant residual would not shrink when a step is refined).
No velocity, acceleration or braking-distance limit enters: time does not exist here.  Step halving, the bound DQ_MAX on a joint
increment and the residual test TOL_NUM control the numerical error only; a path that needs a large joint motion over a short
piece of the path is allowed (the step is refined).  A run ends when a hard condition is violated however small the step.
Parameters converted from the time-stepped rule (0.5 rad/s and alpha 5 /s at 0.2 m/s): KS 2.5 rad/m, ALPHA 25 /m.
"""
import matplotlib; matplotlib.use('Agg')          # before torch (libstdc++ of the environment)
import json, math, sys, time
from pathlib import Path
import numpy as np, torch
from scipy.optimize import nnls
from . import scene as SC

SLF = '/home/lqin/sustained-line-following'
if SLF not in sys.path:
    sys.path.insert(0, SLF)
from emg.kinematics.batched_chain_kin import BatchedChainKinematics          # noqa: E402

PAR = dict(debug=False, ks=2.5, alpha=25.0, m_safe=0.1, tau=0.1, coll_scale=0.05, jl_scale=0.10, dq_max=0.05, tol_num=2e-4, h_min=3e-5, lam=1e-10)
TERM = ('complete', 'joint', 'cone', 'collision', 'step', 'tool')          # reason of the end of a run
EPS_Q, EPS_ANG, EPS_C = 1e-5, 1e-4, 1e-4          # the generator stays this far inside the tolerances the verifier applies
BOX_Q = 2e-3          # the layer keeps the joints this far inside their range [rad] (room for the Newton correction of a step)


def ldp(G, h):
    """min |y| s.t. G y >= h (Lawson & Hanson); y or None when the constraints are inconsistent."""
    m, r = G.shape; E = np.vstack([G.T, h[None]]); f = np.zeros(r + 1); f[r] = 1.0
    u, _ = nnls(E, f, maxiter=50 * m); res = E @ u - f
    if np.linalg.norm(res) < 1e-9 or abs(res[r]) < 1e-12:
        return None
    y = -res[:r] / res[r]
    return y if (G @ y - h).min() > -1e-7 else None


class Model:
    """xArm7 with a tool: tool point, axis, Jacobians and the margins of a batch of configurations."""

    def __init__(self, tool='marker', device='cuda', dtype=torch.float64):
        self.dev, self.dt = torch.device(device), dtype; T = lambda x, **k: torch.as_tensor(np.asarray(x), device=self.dev, **({'dtype': dtype} | k))
        if SC.ROBOT == 'fr3':          # the FR3 chain of the line-following repository; the tool point lies on the axis of joint 7
            from emg.robots.fr3.batched_fr3_kin import BatchedFR3Kinematics
            self.kin = BatchedFR3Kinematics(device=self.dev, dtype=dtype, tcp_offset=SC.TOOLS[tool]['tip'][2] - SC.FLANGE); self.kin.axes = self.kin.axis_z.expand(7, 3).contiguous()
        else:
            self.kin = BatchedChainKinematics('xarm7', device=self.dev, dtype=dtype, tool_xyz=SC.TOOLS[tool]['tip'])
        self.lo, self.hi = T(SC.LMT_LO), T(SC.LMT_UP); assert torch.allclose(self.lo, self.kin.lmt_lo) and torch.allclose(self.hi, self.kin.lmt_up)
        self.mid, self.half = 0.5 * (self.lo + self.hi), 0.5 * (self.hi - self.lo); self.nt = T(SC.AXIS_T)
        c, r, li, it = [], [], [], []
        for k in range(SC.N_LINKS):
            rec = json.loads((Path(SC.SPHERE_DIR) / f'link{k}-spheres.json').read_text()); sp = (rec[0] if isinstance(rec, list) else rec)['spheres']
            for x in sp:
                c.append(x['origin']); r.append(float(x['radius'])); li.append(k); it.append(False)
        for x, y, z, rad in SC.TOOLS[tool]['spheres']:
            c.append([x, y, z]); r.append(rad); li.append(7); it.append(True)
        self.c, self.r, self.link = T(c), T(r), T(li, dtype=torch.long); it = np.asarray(it); li = np.asarray(li)
        i, j = np.nonzero(np.triu(np.abs(li[:, None] - li[None]) > 2, 1)); self.pi, self.pj = T(i, dtype=torch.long), T(j, dtype=torch.long); self.rsum = self.r[self.pi] + self.r[self.pj]
        self.ia = T(np.nonzero((~it) & (li >= SC.GROUND_FROM_LINK))[0], dtype=torch.long); self.it = T(np.nonzero(it)[0], dtype=torch.long)
        self.nP, self.nA = len(i), len(self.ia); self.ar7 = torch.arange(7, device=self.dev)

    def pack(self, q, grad=True):
        """Everything the stepper needs at q (B,7): tool point p, position Jacobian Jp (B,3,7), tilt angle to the nominal axis,
        non-contact clearance (smallest of: pair distance - CLEAR, arm-table distance - CLEAR), distance of the tool body to the
        table, and with grad the joint-space gradients of the three."""
        kin = self.kin; p, R, J, _, links = kin.tcp_fk_jac_links(q); z = R[:, :, 2]; B = q.shape[0]
        cosang = (z * self.nt).sum(-1).clamp(-1.0, 1.0); ang = torch.acos(cosang)
        Tl = links[:, self.link]; x = (Tl[:, :, :3, :3] @ self.c.view(1, -1, 3, 1)).squeeze(-1) + Tl[:, :, :3, 3]
        dv = x[:, self.pi] - x[:, self.pj]; dn = dv.norm(dim=-1); hgt = x[:, :, 2] - self.r - SC.PLANE_Z
        call = torch.cat([dn - self.rsum - SC.CLEAR, hgt[:, self.ia] - SC.CLEAR], 1); clear, k = call.min(1); tool, kt = hgt[:, self.it].min(1)
        out = dict(p=p, Jp=J[:, :3], ang=ang, clear=clear, tool=tool, z=z)
        if not grad:
            return out
        # gradient of the cone angle: d ang / dq = -Jw^T (z x n) / sin ang
        zxn = torch.linalg.cross(z, self.nt.expand(B, 3)); sn = zxn.norm(dim=-1, keepdim=True)
        out['g_ang'] = -(J[:, 3:].transpose(1, 2) @ (zxn / sn.clamp_min(1e-9)).unsqueeze(-1)).squeeze(-1)
        # gradients of the two distances through their active element (a sphere pair, or one sphere against the table)
        ax = (links[:, 1:, :3, :3] @ kin.axes.view(1, 7, 3, 1)).squeeze(-1); org = links[:, 1:, :3, 3]; rows = torch.arange(B, device=self.dev)
        ez = torch.tensor([0.0, 0.0, 1.0], device=self.dev, dtype=self.dt).expand(B, 3)

        def pt_grad(si, u):          # u . J_x for the sphere si (B,) of every row: columns of the joints that move its link
            xs = x[rows, si]; g = (ax * torch.linalg.cross(xs.unsqueeze(1) - org, u.unsqueeze(1).expand(B, 7, 3))).sum(-1)
            return g * (self.ar7[None] < self.link[si][:, None])
        is_pair = k < self.nP; kp = k.clamp_max(self.nP - 1); ka = (k - self.nP).clamp(0, self.nA - 1)
        u = torch.where(is_pair.unsqueeze(1), dv[rows, kp] / dn[rows, kp].clamp_min(1e-12).unsqueeze(1), ez)
        out['g_clear'] = pt_grad(torch.where(is_pair, self.pi[kp], self.ia[ka]), u) - torch.where(is_pair.unsqueeze(1), pt_grad(self.pj[kp], u), torch.zeros((B, 7), device=self.dev, dtype=self.dt))
        out['g_tool'] = pt_grad(self.it[kt], ez)
        return out

    def legal(self, q, cone_deg, chunk=4096):
        """Start test of configurations (B,7): joint range, tool axis inside the cone, clearances, no tool penetration."""
        th = torch.deg2rad(torch.as_tensor(cone_deg, device=self.dev, dtype=self.dt)).expand(q.shape[0]); ok = []
        for a in range(0, q.shape[0], chunk):
            qq = q[a:a + chunk]; pk = self.pack(qq, grad=False)
            ok.append(((qq >= self.lo + EPS_Q) & (qq <= self.hi - EPS_Q)).all(1) & (pk['ang'] <= th[a:a + chunk] - EPS_ANG) & (pk['clear'] >= EPS_C) & (pk['tool'] >= EPS_C))
        return torch.cat(ok)


def pad_paths(reqs, model, ds=0.002):
    """Target paths of the requests, padded: arc lengths S (R,N), points P (R,N,3), number of samples n (R,)."""
    ss = [r.sample(ds) for r in reqs]; N = max(len(s) for s in ss); S = np.zeros((len(reqs), N)); P = np.zeros((len(reqs), N, 3))
    for i, (r, s) in enumerate(zip(reqs, ss)):
        S[i, :len(s)] = s; S[i, len(s):] = s[-1]; P[i, :len(s)] = r.at(s)[0]; P[i, len(s):] = P[i, len(s) - 1]
    T = lambda x, **k: torch.as_tensor(x, device=model.dev, **k)
    return T(S, dtype=model.dt), T(P, dtype=model.dt), T(np.array([len(s) for s in ss]), dtype=torch.long)


@torch.no_grad()
def rollout(model, paths, ridx, cone, q0, keep=True, rule='margin', layer=True, timing=None, **par):
    """The stepper on rows (request index ridx (B,), cone half-angle [deg] (B,), start q0 (B,7)).
    Returns term (B,) index into TERM, progress reached s (B,), and with keep the output path of every row as lists (S_i, Q_i).
    rule: 'margin' | 'none' (minimum-norm tracking); layer False: the wanted step is taken as it is.
    timing: a dict that receives the seconds spent in the model evaluation, the rule and task step, and the layer solves."""
    pr = dict(PAR); pr.update(par); S, P, n = paths; dev, dt = model.dev, model.dt; B = q0.shape[0]; I7 = torch.eye(7, device=dev, dtype=dt)
    q = q0.clone(); th = torch.deg2rad(cone.to(dt)); rows = torch.arange(B, device=dev); k = torch.ones(B, dtype=torch.long, device=dev); s = torch.zeros(B, device=dev, dtype=dt)
    hcap = torch.full((B,), 1e9, device=dev, dtype=dt); done = torch.zeros(B, dtype=torch.bool, device=dev); term = torch.zeros(B, dtype=torch.long, device=dev)
    nsol = 0; nlay_fail = torch.zeros(B, dtype=torch.long, device=dev); HS, HQ, HA = [s.clone()], [q.clone()], [torch.ones(B, dtype=torch.bool, device=dev)]
    tm = dict(model=0.0, step=0.0, layer=0.0, n_iter=0, n_solve=0) if timing is None else timing; tm.update(model=0.0, step=0.0, layer=0.0, n_iter=0, n_solve=0)
    sync = (lambda: torch.cuda.synchronize()) if dev.type == 'cuda' else (lambda: None)

    def viol(pk, qq):          # hard conditions at a configuration: 0 none, else index into TERM
        v = torch.zeros(qq.shape[0], dtype=torch.long, device=dev)
        v = torch.where(pk['tool'] < EPS_C, torch.full_like(v, 5), v); v = torch.where(pk['clear'] < EPS_C, torch.full_like(v, 3), v); v = torch.where(pk['ang'] > th - EPS_ANG, torch.full_like(v, 2), v)
        return torch.where(((qq < model.lo + EPS_Q) | (qq > model.hi - EPS_Q)).any(1), torch.full_like(v, 1), v)

    def pinv(Jp):
        return Jp.transpose(1, 2) @ torch.linalg.inv(Jp @ Jp.transpose(1, 2) + pr['lam'] * torch.eye(3, device=dev, dtype=dt))

    sync(); t0 = time.perf_counter()
    for _ in range(3):          # the start configurations onto the first path point (their projection tolerance is 0.1 mm)
        pk = model.pack(q, grad=False); q = q + (pinv(pk['Jp']) @ (P[ridx, 0] - pk['p']).unsqueeze(-1)).squeeze(-1)
    pk = model.pack(q); HQ[0] = q.clone(); sync(); tm['model'] += time.perf_counter() - t0
    v0 = viol(pk, q); done |= v0 > 0; term = torch.where(v0 > 0, v0, term)
    while not bool(done.all()):
        t0 = time.perf_counter(); act = ~done; kk = k.clamp_max(S.shape[1] - 1)
        s_hi = S[ridx, kk]; s_lo = S[ridx, kk - 1]; st = torch.minimum(s_hi, s + hcap); f = ((st - s_lo) / (s_hi - s_lo).clamp_min(1e-12)).unsqueeze(1)
        pt = P[ridx, kk - 1] + f * (P[ridx, kk] - P[ridx, kk - 1]); h = (st - s)
        Jp = pk['Jp']; Jpi = pinv(Jp); Pn = I7 - Jpi @ Jp
        dq_t = (Jpi @ (pt - pk['p']).unsqueeze(-1)).squeeze(-1)
        m_cone = (th - pk['ang']) / th; g_cone = -pk['g_ang'] / th.unsqueeze(1); m_coll = pk['clear'] / pr['coll_scale']; g_coll = pk['g_clear'] / pr['coll_scale']
        if rule == 'margin':
            qb = (q - model.mid) / model.half; m_jl = (1 - qb.abs()) / pr['jl_scale']; g_jl = torch.diag_embed(-torch.sign(qb) / (model.half * pr['jl_scale']))
            ms = torch.cat([m_cone.unsqueeze(1), m_coll.unsqueeze(1), m_jl], 1); gs = torch.cat([g_cone.unsqueeze(1), g_coll.unsqueeze(1), g_jl], 1)
            d = (torch.softmax(-ms / pr['tau'], dim=1).unsqueeze(-1) * gs).sum(1); d = (Pn @ d.unsqueeze(-1)).squeeze(-1)
            dq_des = dq_t + pr['ks'] * h.unsqueeze(1) * d / d.norm(dim=1, keepdim=True).clamp_min(1e-9)
        else:
            dq_des = dq_t
        dq = dq_des
        sync(); t1 = time.perf_counter(); tm['step'] += t1 - t0
        if layer:
            lo_e, hi_e = torch.minimum(model.lo + BOX_Q - q, torch.zeros_like(q)), torch.maximum(model.hi - BOX_Q - q, torch.zeros_like(q))          # a start inside the BOX_Q band may stay, not go further out
            gb = torch.stack([g_cone, g_coll, pk['g_tool'] / pr['coll_scale']], 1)
            bb = -pr['alpha'] * h.unsqueeze(1) * torch.stack([m_cone - pr['m_safe'], m_coll - pr['m_safe'], pk['tool'] / pr['coll_scale']], 1)
            need = act & (((dq_des < lo_e) | (dq_des > hi_e)).any(1) | (((gb * dq_des.unsqueeze(1)).sum(-1)) < bb).any(1))
            idx = need.nonzero().squeeze(1)
            if idx.numel():
                Pc = Pn[idx].cpu().numpy(); dd = dq_des[idx].cpu().numpy(); lc, hc = lo_e[idx].cpu().numpy(), hi_e[idx].cpu().numpy()
                gP = (gb[idx] @ Pn[idx]).cpu().numpy(); hb = (bb[idx] - (gb[idx] * dq_des[idx].unsqueeze(1)).sum(-1)).cpu().numpy(); sol = np.zeros((len(idx), 7)); okf = np.ones(len(idx), bool)
                for i in range(len(idx)):
                    Gb = np.vstack([Pc[i], -Pc[i]]); hbx = np.concatenate([lc[i] - dd[i], dd[i] - hc[i]])
                    y = ldp(np.vstack([Gb, gP[i]]), np.concatenate([hbx, hb[i]]))
                    if y is None:          # the barriers cannot be kept: the joint range alone (the run goes on until a hard condition is violated)
                        okf[i] = False; y = ldp(Gb, hbx)
                    if y is not None:
                        sol[i] = Pc[i] @ y
                dq = dq_des.clone(); dq[idx] = dq_des[idx] + torch.as_tensor(sol, device=dev, dtype=dt); nlay_fail[idx] += torch.as_tensor(~okf, device=dev).long(); nsol += len(idx)
        sync(); t2 = time.perf_counter(); tm['layer'] += t2 - t1
        q_try = q + dq; pk2 = model.pack(q_try); sync(); t3 = time.perf_counter(); tm['model'] += t3 - t2
        res = (pk2['p'] - pt).norm(dim=1); v = viol(pk2, q_try); num_bad = (dq.abs().amax(1) > pr['dq_max']) | (res > pr['tol_num']) | ~torch.isfinite(dq).all(1)
        q_new = q_try + (pinv(pk2['Jp']) @ (pt - pk2['p']).unsqueeze(-1)).squeeze(-1)          # Newton correction onto the target point
        v = torch.where((v == 0) & ((q_new < model.lo + EPS_Q) | (q_new > model.hi - EPS_Q)).any(1), torch.ones_like(v), v)
        acc = act & ~num_bad & (v == 0); rej = act & ~acc
        if pr.get('debug'):
            print(f"it {tm['n_iter']} s {float(s[0]):.5f} h {float(h[0]):.2e} |dq_t| {float(dq_t[0].abs().max()):.2e} |dq_des| {float(dq_des[0].abs().max()):.2e} |dq| {float(dq[0].abs().max()):.2e} res {float(res[0]):.2e} v {int(v[0])} "
                  f"m_cone {float(m_cone[0]):.3f} m_coll {float(m_coll[0]):.3f} ang2 {math.degrees(float(pk2['ang'][0])):.3f} clear2 {float(pk2['clear'][0]):.4f} tool2 {float(pk2['tool'][0]):.4f} acc {bool(acc[0])}", flush=True)
        pk2['p'] = pt
        q = torch.where(acc.unsqueeze(1), q_new, q); s = torch.where(acc, st, s); k = torch.where(acc & (st >= s_hi - 1e-12), k + 1, k)
        for key in pk:
            a_ = acc.view(-1, *([1] * (pk[key].dim() - 1))); pk[key] = torch.where(a_, pk2[key], pk[key])
        hcap = torch.where(acc, hcap * 2, 0.5 * h); stop = rej & (hcap < pr['h_min'])
        term = torch.where(stop, torch.where(v > 0, v, torch.full_like(v, 4)), term); fin = acc & (k >= n[ridx]); done = done | stop | fin
        if keep:
            HS.append(s.clone()); HQ.append(q.clone()); HA.append(acc.clone())
        tm['n_iter'] += 1; tm['step'] += time.perf_counter() - t3
    tm['n_solve'] = nsol; out = dict(term=term.cpu().numpy(), s=s.cpu().numpy(), lay_fail=nlay_fail.cpu().numpy(), n_iter=tm['n_iter'])
    if keep:
        HS, HQ, HA = torch.stack(HS, 1).cpu().numpy(), torch.stack(HQ, 1).cpu().numpy(), torch.stack(HA, 1).cpu().numpy()
        out['S'] = [HS[i, HA[i]] for i in range(B)]; out['Q'] = [HQ[i, HA[i]] for i in range(B)]
    return out
