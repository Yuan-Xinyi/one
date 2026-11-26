"""Development experiment (marker, 15 deg, queue of 10,000 on development sources): does the consistency of a sheet along the path
(the controller, run from the sheet's configuration in a cell to the centre of the next cell of the path, lands on the sheet's
configuration there) predict that the first start completes?"""
import numpy as np, os, sys, time, multiprocessing as mp
from augment import task as T, fast as F, fastver as FV, planepipe as PP, plane as PL, sheets as SH, radial as RD, scene as SC, throughput as TH
_S = {}
def init():
    _S['f'] = F.Fast(); _S['sh'] = SH.load(15.0, src='radial')
def feats(job):
    i, sp = job; f = _S['f']; sh = _S['sh']; r = T.Request(sp['family'], sp['inst'], sp['a'], (sp['cx'], sp['cy']), sp['cone'], sp['psi'], sp['split'], sp['tool'], uid=sp['uid']); S = r.sample(); P = r.at(S)[0]
    ii = np.floor((P[:, 0] - sh.x0) / SH.HS).astype(int); jj = np.floor((P[:, 1] - sh.y0) / SH.HS).astype(int)
    if (ii < 0).any() or (ii >= sh.nx).any() or (jj < 0).any() or (jj >= sh.ny).any():
        return i, None
    c = ii * sh.ny + jj; u = np.unique(c); cov = np.nonzero(sh.R[:, u].all(1))[0]
    if len(cov) == 0:
        return i, None
    s = sh.M[cov][:, u].min(1); o = np.argsort(-s)[:SH.NJ]; cov = cov[o]; s = s[o]; J = sh.J[cov][:, u].max(1)
    keep = np.concatenate([[True], c[1:] != c[:-1]]); seq = c[keep]; xs, ys = PL.grid(SH.HS); W = np.linspace(0.0, 1.0, 11)[:, None]
    inc = np.zeros(len(cov)); nfail = np.zeros(len(cov), int); done = np.zeros(len(cov), bool)
    for k, sid in enumerate(cov):
        worst = 0.0
        for a, b in zip(seq[:-1], seq[1:]):
            pa = np.array([xs[a // sh.ny], ys[a % sh.ny], SC.PLANE_Z]); pb = np.array([xs[b // sh.ny], ys[b % sh.ny], SC.PLANE_Z]); L = np.linalg.norm(pb - pa); n = max(2, int(np.ceil(L / 0.002))) + 1; Sx = np.linspace(0.0, L, n)
            t, so, qo, st = f.rollout(Sx, pa + (pb - pa) * (Sx / L)[:, None], r.cone, sh.Q[sid, a].astype(np.float64))
            if t != 0:
                nfail[k] += 1; worst = np.inf
            else:
                worst = max(worst, float(np.abs(qo[-1] - sh.Q[sid, b]).max()))
        inc[k] = worst
        # label: does the start of this sheet complete the path?
        q0 = sh.Q[sid, c[0]].astype(np.float64); qq, ok = f.project(q0[None], P[0], f.pack(q0)['z'][None], r.cone, max_iters=50); done[k] = bool(ok[0]) and f.rollout(S, P, r.cone, qq[0])[0] == 0
    return i, dict(s=s, J=J, inc=inc, nfail=nfail, done=done, ncell=len(u))
if __name__ == '__main__':
    reqs, cls = T.stream(10000, TH.SOURCES); z = np.load('augment/runs/throughput_10000_1_sheet1p_radial.npz'); z8 = np.load('augment/runs/throughput_10000_4_sheet8p_radial.npz'); sq = np.load('augment/runs/throughput_10000_4.npz')
    known = z['valid'] | z8['valid'] | sq['valid']; fail = np.nonzero(known & ~z['valid'])[0]; rng = np.random.default_rng(0); big = np.nonzero(z['valid'] & np.isin(cls, (1, 3)))[0]; samp = rng.choice(big, 240, replace=False)
    idx = np.concatenate([fail, samp]); jobs = [(int(i), dict(reqs[i].spec(), uid=reqs[i].uid)) for i in idx]; t0 = time.time()
    with mp.get_context('spawn').Pool(int(sys.argv[1]), initializer=init) as pool:
        out = dict(pool.imap_unordered(feats, jobs, chunksize=2))
    print(f'{len(idx)} requests ({len(fail)} known feasible and failed with one attempt, {len(samp)} completed large-scale ones), {time.time() - t0:.0f} s')
    rules = {'current (jump)': lambda d: np.argsort(d['J'], kind='stable'), 'margin': lambda d: np.arange(len(d['s'])), 'consistency, ties by jump': lambda d: np.lexsort((d['J'], d['inc'])), 'consistency <= 0.05 first, then jump': lambda d: np.lexsort((d['J'], d['inc'] > 0.05)),
             'consistency <= 0.1 first, then jump': lambda d: np.lexsort((d['J'], d['inc'] > 0.1)), 'consistency <= 0.2 first, then jump': lambda d: np.lexsort((d['J'], d['inc'] > 0.2)), 'no failed edge first, then jump': lambda d: np.lexsort((d['J'], d['nfail'] > 0)), 'fewest failed edges, then consistency': lambda d: np.lexsort((d['inc'], d['nfail']))}
    for grp, ids in (('failed with one attempt', fail), ('completed sample', samp)):
        have = [i for i in ids if out[int(i)] is not None]; print(f'{grp}: {len(ids)} requests, {len(have)} with a sheet reaching every cell; some start among the 64 completes: {sum(out[int(i)]["done"].any() for i in have)}')
        for nm, fn in rules.items():
            print(f'    {nm:42s}: first start completes {sum(bool(out[int(i)]["done"][fn(out[int(i)])[0]]) for i in have)}')
        d_all = [out[int(i)] for i in have]; inc_done = np.concatenate([d['inc'][d['done']] for d in d_all]); inc_fail = np.concatenate([d['inc'][~d['done']] for d in d_all])
        q = lambda x: np.round(np.percentile(np.minimum(x, 9.99), [10, 50, 90]), 3).tolist() if len(x) else None
        print(f'    inconsistency of the starts that complete: 10/50/90% {q(inc_done)} (n {len(inc_done)}, with a failed edge {np.mean(np.isinf(inc_done)) if len(inc_done) else 0:.2f}); of the starts that fail: {q(inc_fail)} (n {len(inc_fail)}, with a failed edge {np.mean(np.isinf(inc_fail)) if len(inc_fail) else 0:.2f})')
    np.save(sys.argv[2], out, allow_pickle=True)
