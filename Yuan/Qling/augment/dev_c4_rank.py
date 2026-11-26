import numpy as np, os, sys, time
os.environ['AUG_E2_SPLIT'] = 'dev'
from augment import e2, fast as F, polar as PO, plane as PL, scene as SC, verify as V, plate as PT
rq = e2.requests('C4'); f = F.Fast('plate', 'C4'); fw = F.Fast('plate', 'C4', lim=PO.WIDE); po = PO.load(15.0); n, nc = po.R.shape
tip = np.asarray(SC.TOOLS['plate']['tip'])
def sigma(q):          # smallest singular value of [Jv; 0.1 Jw] at the reference corner
    T = V.fk(q); p = T[:, 7, :3, 3] + T[:, 7, :3, :3] @ tip; z = T[:, 1:, :3, 2]; o = T[:, 1:, :3, 3]; Jv = np.cross(z, p[:, None] - o); A = np.concatenate([Jv, 0.1 * z], 2).transpose(0, 2, 1); return np.linalg.svd(A, compute_uv=False)[:, -1]
t0 = time.time(); CL = np.full((n, nc), np.nan); JL = np.full((n, nc), np.nan); SG = np.full((n, nc), np.nan)
for s in range(n):
    idx = np.nonzero(po.R[s])[0]; Q = po.Q[s, idx]; JL[s, idx] = ((1 - np.abs((Q[:, 1:] - PO.MID[1:]) / PO.HALF[1:])) / 0.10).min(1); SG[s, idx] = sigma(Q); CL[s, idx] = [fw.pack(q)['clear'] / 0.05 for q in Q]
print('features %.0f s' % (time.time() - t0), 'sigma percentiles over reached cells', np.round(np.nanpercentile(SG, [1, 10, 50, 90]), 4), 'clear/0.05', np.round(np.nanpercentile(CL, [1, 10, 50, 90]), 2), 'jl/0.10', np.round(np.nanpercentile(JL, [1, 10, 50, 90]), 2)); np.savez_compressed(sys.argv[1], CL=CL, JL=JL, SG=SG)
z = np.load('augment/runs/e2dev/C4.npz'); r = np.load('augment/runs/e2_dev/run_C4.npz', allow_pickle=True); known = (z['first'] >= 0) | z['ext'] | z['beam'] | r['seq_valid'] | r['valid1'] | r['valid8']
def cands(c, th):
    u = np.unique(c); cov = np.nonzero(po.R[:, u].all(1))[0]
    if len(cov) == 0: return cov, u, None, None
    q1 = po.Q[cov][:, c[::4], 0] + th[None, ::4]; lo, hi = q1.min(1), q1.max(1); kk = np.round(-(lo + hi) / 2 / (2 * np.pi)); lo, hi = lo + 2 * np.pi * kk, hi + 2 * np.pi * kk; ok = (lo >= -np.pi + PO.J1_KEEP) & (hi <= np.pi - PO.J1_KEEP)
    return cov[ok], u, kk[ok], (1 - np.maximum(-lo, hi)[ok] / np.pi) / 0.10
rules = {
 'current: capped margin top 64, then smallest jump': lambda m, mu, sg, j, j1: np.argsort(-np.minimum(m, j1))[:64][np.argsort(j[np.argsort(-np.minimum(m, j1))[:64]], kind='stable')],
 'smallest jump over all': lambda m, mu, sg, j, j1: np.argsort(j, kind='stable'),
 'uncapped margin top 64, then smallest jump': lambda m, mu, sg, j, j1: np.argsort(-np.minimum(mu, j1))[:64][np.argsort(j[np.argsort(-np.minimum(mu, j1))[:64]], kind='stable')],
 'uncapped margin': lambda m, mu, sg, j, j1: np.argsort(-np.minimum(mu, j1)),
 'sigma': lambda m, mu, sg, j, j1: np.argsort(-sg),
 'sigma top 64, then smallest jump': lambda m, mu, sg, j, j1: np.argsort(-sg)[:64][np.argsort(j[np.argsort(-sg)[:64]], kind='stable')],
 'sigma top 16, then smallest jump': lambda m, mu, sg, j, j1: np.argsort(-sg)[:16][np.argsort(j[np.argsort(-sg)[:16]], kind='stable')],
 'min(uncapped margin, sigma / 0.02)': lambda m, mu, sg, j, j1: np.argsort(-np.minimum(np.minimum(mu, j1), sg / 0.02)),
 'min(uncapped margin, sigma / 0.02) top 16, then jump': lambda m, mu, sg, j, j1: np.argsort(-np.minimum(np.minimum(mu, j1), sg / 0.02))[:16][np.argsort(j[np.argsort(-np.minimum(np.minimum(mu, j1), sg / 0.02))[:16]], kind='stable')],
 'jump top 16 (smallest), then sigma': lambda m, mu, sg, j, j1: np.argsort(j, kind='stable')[:16][np.argsort(-sg[np.argsort(j, kind='stable')[:16]])],
}
res = {k: [] for k in rules}; cache = {}
for i, q in enumerate(rq):
    S = q.sample(); P = q.at(S)[0]; phi = float(np.arctan2(q.dir[1], q.dir[0])); c, th, ins = po.cells(P, phi); cov, u, kk, j1 = cands(c, th)
    if not ins.all() or len(cov) == 0:
        for k in rules: res[k].append(False)
        continue
    m = po.M[cov][:, u].min(1); mu = np.minimum(CL[cov][:, u], JL[cov][:, u]).min(1); sg = SG[cov][:, u].min(1); j = po.J[cov][:, u].max(1)
    for k, fn in rules.items():
        a = int(fn(m, mu, sg, j, j1)[0]); key = (i, a)
        if key not in cache:
            qs = po.Q[cov[a], c[0]].copy(); qs[0] += th[0] + 2 * np.pi * kk[a]; qq, ok = f.project(qs[None], P[0], f.pack(qs)['z'][None], q.cone, max_iters=50, dir=q.dir); cache[key] = bool(ok[0]) and f.rollout(S, P, q.cone, qq[0], dir=q.dir)[0] == 0
        res[k].append(cache[key])
for k, v in res.items():
    v = np.array(v); print(f'{k:55s}: complete with the first start {int(v.sum())}; of the known feasible {int((v & known).sum())} of {int(known.sum())}')
