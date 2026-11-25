"""Plan v3, experiment 2: the survival predictor and the rule with foresight (xArm7).
Predictor: from a state (joint angles, arc) of a task under a scenario, the fraction of the remaining path that the base rule
survives from there (1 = it completes).  Inputs, all computed from the current configuration:
  global   normalised joint angles; remaining length; the path at 16 points spread evenly over the remaining path, as tool-tip
           positions and cone axes expressed in the current tool frame
  blocks   one entry per constraint block, without a type label: its margin now, its row in joint space (gradient of the
           margin), and two numbers at each of the 16 points (cone: the tolerance there; wall: the clearance of the path point
           and whether the wall is active there; collision and each joint limit: constants).  Entries are pooled by mean and max.
Only what the controller has been told is shown: a change that has not been announced yet is not in the inputs.
    python -m compose.v3_pred data <train|val>                 # samples from the finished jobs e2_<set>_c30 / c5
    python -m compose.v3_pred train <seed>                     # -> compose/runs/v3/pred_s<seed>.pt, validation rank correlation
Rule with foresight (compose.v3_env.run(..., 'fore+layer'), MODE['fore']): direction = unit projected margin gradient + beta * unit
projected gradient of the predictor; speed and the correction layer as for the base rule.
"""
import math, os, sys
import numpy as np, torch, torch.nn as nn
import compose.v3_env as v
import compose.v3_jobs as J

rec = v.rec; NPV = 16; INF = float('inf')
_cache = {}


def kin_coll():
    if 'k' not in _cache:
        env, _ = rec.make_env('xarm7', 'straight', 1, classical=True); _cache['k'] = (env.kin, env.collision)
    return _cache['k']


def features(kin, coll, q, arc, L, pts, nrm, cone_now, cone_tight, cone_from, wall_n, wall_d, wall_from, has_wall):
    """q (B,n) (may require grad), arc, L (B,), pts / nrm (B,G,3) on the 1 cm grid, tolerances in degrees, arcs in metres;
    cone_from / wall_from: where the announced change takes effect (inf: none).  -> glob (B,Dg), ent (B,E,De), mask (B,E)."""
    B, n = q.shape; dev = q.device; dt = q.dtype; G = pts.shape[1]; ar = torch.arange(B, device=dev)
    with torch.enable_grad():
        qg = q if q.requires_grad else q.detach().clone().requires_grad_(True)
        p, R, _, _, tfs = kin.tcp_fk_jac_links(qg)
        frac = torch.arange(1, NPV + 1, device=dev, dtype=dt) / NPV
        a = arc.unsqueeze(1) + frac.unsqueeze(0) * (L - arc).clamp_min(0.0).unsqueeze(1); idx = (a / 0.01).round().long().clamp(0, G - 1)
        P = pts[ar.unsqueeze(1), idx]; A = nrm[ar.unsqueeze(1), idx]
        rel = torch.einsum('bji,bkj->bki', R, P - p.unsqueeze(1)); ax = torch.einsum('bji,bkj->bki', R, A)
        lo, hi = kin.lmt_lo, kin.lmt_up; q_bar = (qg - 0.5 * (lo + hi)) / (0.5 * (hi - lo))
        glob = torch.cat([q_bar, ((L - arc) / 2.0).unsqueeze(1), rel.reshape(B, -1), ax.reshape(B, -1)], 1)
        th_now = torch.deg2rad(torch.where(arc >= cone_from, cone_tight, cone_now)); n_now = nrm[ar, (arc / 0.01).round().long().clamp(0, G - 1)]
        ang = torch.acos((R[:, :, 2] * n_now).sum(-1).clamp(-1 + 1e-7, 1 - 1e-7))
        m_cone = (th_now - ang) / th_now; m_coll = (coll.min_margin(tfs) - coll.margin) / 0.05
        x = coll.sphere_positions(tfs); wm = ((x * wall_n.unsqueeze(1)).sum(-1) - wall_d.unsqueeze(1) - coll.radii).amin(1) / 0.05
        m_wall = torch.where(has_wall & (arc >= wall_from), wm, torch.full_like(wm, 2.0)).clamp(-2, 2)
        ms = torch.stack([m_cone.clamp(-2, 2), m_coll.clamp(-2, 2), m_wall], 1)
        rows = torch.stack([torch.autograd.grad(ms[:, i].sum(), qg, retain_graph=True)[0] for i in range(3)], 1).detach()
    th_f = torch.deg2rad(torch.where(a >= cone_from.unsqueeze(1), cone_tight.unsqueeze(1), cone_now.unsqueeze(1))) / 0.5236
    clear = (((P * wall_n.unsqueeze(1)).sum(-1) - wall_d.unsqueeze(1)) / 0.2).clamp(-1, 1); act = (a >= wall_from.unsqueeze(1)).to(dt)
    one = torch.ones((B, NPV), device=dev, dtype=dt); zero = torch.zeros_like(one)
    fut = torch.stack([torch.stack([th_f, one], -1), torch.stack([zero, one], -1), torch.stack([clear * act, act], -1)], 1)          # (B,3,NPV,2)
    m_jl = ((1 - q_bar.abs()) / 0.10).clamp(-2, 2); r_jl = torch.diag_embed(-torch.sign(q_bar.detach()) / (0.5 * (hi - lo)) / 0.10)
    ent = torch.cat([torch.cat([ms.unsqueeze(-1), rows, fut.reshape(B, 3, -1)], -1),
                     torch.cat([m_jl.unsqueeze(-1), r_jl.expand(B, n, n), torch.stack([zero, one], -1).reshape(B, 1, -1).expand(B, n, -1)], -1)], 1)
    mask = torch.ones((B, 3 + n), device=dev, dtype=dt); mask[:, 2] = has_wall.to(dt)
    return glob, ent, mask


class Pred(nn.Module):
    def __init__(self, dg, de, h=256):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(de, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(dg + 2 * h, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, glob, ent, mask):
        hh = self.phi(ent); mk = mask.unsqueeze(-1)
        mean = (hh * mk).sum(1) / mk.sum(1).clamp_min(1.0); mx = (hh - 1e4 * (1 - mk)).amax(1)
        return self.rho(torch.cat([glob, mean, mx], 1)).squeeze(-1)          # logit of the surviving fraction


def data(name):
    """Samples (state at every 10 % of the path that the run reached) of the two jobs of a set, with their features."""
    kin, coll = kin_coll(); spec, _, L = J.taskset(name); dev = rec.dev; dt = kin.dtype; out = {k: [] for k in ('glob', 'ent', 'mask', 'y', 'task', 'dec', 'kind')}
    pts = torch.as_tensor(spec['path_pts'], device=dev, dtype=dt); nrm = torch.as_tensor(spec['path_nrm'], device=dev, dtype=dt)
    for cone in (30, 5):
        z = np.load(f'{J.D}/jobs/e2_{name}_c{cone}.npz'); r = J.collect(f'e2_{name}_c{cone}', keys=('stroke', 'W'))
        t = z['task']; W = r['W']; st = np.minimum(r['stroke'], L[t]); n = len(t)
        dec = np.arange(10)[None].repeat(n, 0); arc = dec * 0.1 * L[t][:, None]; valid = np.isfinite(W[:, :, 0]) & (arc < st[:, None] - 1e-6)
        ii, kk = np.nonzero(valid); a = arc[ii, kk].astype(np.float32); Lt = L[t][ii]
        y = np.clip((st[ii] - a) / np.maximum(Lt - a, 1e-6), 0, 1).astype(np.float32)
        # what the controller has been told at this state
        know_c = z['sc_know_cone'][ii]; know_w = z['sc_know_wall'][ii]; cf = np.where(a >= know_c, z['sc_cone_from'][ii], np.inf).astype(np.float32)
        wf_raw = z['sc_wall_from'][ii]; wf = np.where(a >= np.minimum(know_w, wf_raw), wf_raw, np.inf).astype(np.float32); hw = np.isfinite(wf)
        T = lambda x: torch.as_tensor(np.asarray(x), device=dev, dtype=dt)
        for s in range(0, len(ii), 20000):
            sl = slice(s, s + 20000); ti = torch.as_tensor(t[ii[sl]], device=dev)
            g, e_, m = features(kin, coll, T(W[ii[sl], kk[sl]]), T(a[sl]), T(Lt[sl]), pts[ti], nrm[ti], torch.full((len(a[sl]),), float(cone), device=dev, dtype=dt),
                                T(z['sc_cone_tight'][ii[sl]]), T(cf[sl]), T(z['sc_wall_n'][ii[sl]]), T(z['sc_wall_d'][ii[sl]]), T(wf[sl]), torch.as_tensor(hw[sl], device=dev))
            out['glob'].append(g.detach().float().cpu()); out['ent'].append(e_.detach().float().cpu()); out['mask'].append(m.float().cpu())
        out['y'].append(torch.as_tensor(y)); out['task'].append(torch.as_tensor(t[ii])); out['dec'].append(torch.as_tensor(kk)); out['kind'].append(torch.as_tensor(z['sc_kind'][ii]))
    out = {k: torch.cat(x) for k, x in out.items()}; torch.save(out, f'{J.D}/pred_data_{name}.pt')
    print(f'{name}: {len(out["y"])} samples from {len(torch.unique(out["task"]))} paths; mean surviving fraction {out["y"].mean():.3f}; complete {float((out["y"] >= 1 - 1e-6).float().mean()):.3f}', flush=True)


def rank_corr(pred, y, key):
    """Median over groups (same path) of the Spearman correlation between prediction and outcome."""
    from scipy.stats import spearmanr
    rho = []
    for k in np.unique(key):
        m = key == k
        if m.sum() >= 8 and np.std(y[m]) > 1e-6:
            rho.append(spearmanr(pred[m], y[m]).statistic)
    return float(np.median(rho)), len(rho)


def train(seed, epochs=30, bs=4096, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed); dev = rec.dev
    tr = torch.load(f'{J.D}/pred_data_train.pt'); va = torch.load(f'{J.D}/pred_data_val.pt')
    mu, sd = tr['glob'].mean(0), tr['glob'].std(0).clamp_min(1e-3); net = Pred(tr['glob'].shape[1], tr['ent'].shape[2]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr); n = len(tr['y']); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (n // bs + 1))
    G = {k: x.to(dev) for k, x in tr.items()}; key = (G['task'] * 10 + G['dec'])
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev); tot = 0.0
        for s in range(0, n, bs):
            i = perm[s:s + bs]; out = net((G['glob'][i] - mu.to(dev)) / sd.to(dev), G['ent'][i], G['mask'][i]); y = G['y'][i]
            loss = nn.functional.binary_cross_entropy_with_logits(out, y)
            # ranking inside a path at the same progress: pairs of the batch that share the key
            o = torch.argsort(key[i]); k2 = key[i][o]; same = (k2[1:] == k2[:-1]); d = (y[o][1:] - y[o][:-1]); use = same & (d.abs() > 0.05)
            if bool(use.any()):
                loss = loss + nn.functional.softplus(-(out[o][1:] - out[o][:-1])[use] * torch.sign(d[use])).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss) * len(i)
        if ep % 5 == 4 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                pv = torch.cat([torch.sigmoid(net((va['glob'][s:s + 65536].to(dev) - mu.to(dev)) / sd.to(dev), va['ent'][s:s + 65536].to(dev), va['mask'][s:s + 65536].to(dev))).cpu() for s in range(0, len(va['y']), 65536)]).numpy()
            net.train(); yv = va['y'].numpy(); rho, ng = rank_corr(pv, yv, (va['task'] * 10 + va['dec']).numpy()); rho0, _ = rank_corr(pv[va['dec'].numpy() == 0], yv[va['dec'].numpy() == 0], va['task'].numpy()[va['dec'].numpy() == 0])
            print(f'seed {seed} epoch {ep + 1}: train loss {tot / n:.4f} | validation: error {np.abs(pv - yv).mean():.3f}, rank correlation inside a path at equal progress {rho:.3f} ({ng} groups), over the starts of a path {rho0:.3f}', flush=True)
    torch.save(dict(net=net.state_dict(), mu=mu, sd=sd, dg=tr['glob'].shape[1], de=tr['ent'].shape[2]), f'{J.D}/pred_s{seed}.pt')


def install(seed, beta):
    """Makes 'fore' the rule: unit projected margin gradient + beta * unit projected gradient of the predictor."""
    ck = torch.load(f'{J.D}/pred_s{seed}.pt', map_location=rec.dev); net = Pred(ck['dg'], ck['de']).to(rec.dev); net.load_state_dict(ck['net']); net.eval()
    mu, sd = ck['mu'].to(rec.dev), ck['sd'].to(rec.dev)

    def fore(env):
        q = env.q; dt = q.dtype; B = q.shape[0]; m, g, _, _ = env.margins(q)
        q_bar = (q - env.kin.q_mid) / env.q_half; ms = torch.cat([m, (1 - q_bar.abs()) / 0.10], 1); gs = torch.cat([g, torch.diag_embed(-torch.sign(q_bar) / env.q_half) / 0.10], 1)
        gm = (torch.softmax(-ms / v.e.MODE['tau'], dim=1).unsqueeze(-1) * gs).sum(1)
        arc = env.arc_progress.to(dt); cur = torch.rad2deg(torch.acos(torch.as_tensor(env._cc(), device=q.device, dtype=dt).expand(B).clamp(-1, 1)))
        cf = torch.where(arc >= env.know_cone, env.cone_from, torch.full_like(arc, INF)); wf = torch.where(arc >= env.know_wall, env.wall_from, torch.full_like(arc, INF))
        with torch.enable_grad():
            qg = q.detach().clone().requires_grad_(True)
            gl, en, mk = features(env.kin, env.collision, qg, arc, env.len_b.to(dt), env.tab_pts.to(dt), env.tab_nrm.to(dt), cur, env.cone_tight, cf, env.wall_n, env.wall_d, wf, torch.isfinite(wf))
            val = net(((gl.float() - mu) / sd), en.float(), mk.float()); gv = torch.autograd.grad(val.sum(), qg)[0].to(dt)
        J_ = env.kin.tcp_fk_jac(q)[2][:, :3]; P = torch.eye(q.shape[1], device=q.device, dtype=dt) - torch.linalg.pinv(J_) @ J_
        un = lambda x: x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)
        d = un((P @ gm.unsqueeze(-1)).squeeze(-1)) + beta * un((P @ gv.unsqueeze(-1)).squeeze(-1))
        return v.e.MODE['speed'] * un(d)
    v.e.MODE['fore_fn'] = fore


if __name__ == '__main__':
    if sys.argv[1] == 'data':
        data(sys.argv[2])
    else:
        train(int(sys.argv[2]))
