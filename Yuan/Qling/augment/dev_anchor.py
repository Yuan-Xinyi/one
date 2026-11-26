"""Development experiment (2026-11-27): start the trial at the tightest point of the path instead of at its first point.
The sheet chosen for the path gives a configuration in every cell; the cell of the path with the smallest margin is the place
where a trial is most likely to stop.  Anchored trial: take the sheet's configuration there, carry it onto the path point, run
the controller forward to the end and backward to the beginning, and join the two halves (a path traversed backward and then
reversed is a valid path: the checks do not depend on the direction).  Same length of rollout as one ordinary trial.
    python -m augment.dev_anchor [queue|e0]          # development sources only
Reported: requests solved by the ordinary first trial, by the anchored trial, by either.
"""
import sys, multiprocessing as mp
import numpy as np
from . import task as T, fast as F, fastver as FV, planepipe as PP, throughput as TH, radial as RD, sheets as SH

_S = {}


def init():
    _S['f'] = F.Fast(); _S['v'] = FV.FastVer(); [(RD.load(c), SH.load(c, src='radial')) for c in (5.0, 15.0, 30.0)]


def anchored(f, fv, r, mode='min'):
    """One anchored trial; returns (valid, where the anchor was as a fraction of the path, or -1 when there is no covering sheet)."""
    sh = SH.load(r.cone, src='radial'); S = r.sample(); P = r.at(S)[0]; ids, s, qs = sh.query(P, k=1, partial=True, jump=True)
    if len(ids) == 0 or s[0] <= 0.0 and not sh.R[ids[0], np.unique(np.floor((P[:, 0] - sh.x0) / SH.HS).astype(int) * sh.ny + np.floor((P[:, 1] - sh.y0) / SH.HS).astype(int))].all():
        return False, -1.0
    sid = int(ids[0]); c = np.floor((P[:, 0] - sh.x0) / SH.HS).astype(int) * sh.ny + np.floor((P[:, 1] - sh.y0) / SH.HS).astype(int); m = sh.M[sid, c]; k = int(np.argmin(m)); run = np.nonzero(c == c[k])[0]; run = run[(run >= k) & (run - k == np.arange(len(run[run >= k])))] if mode == 'min' else run
    k = int(run[len(run) // 2]); q0 = sh.Q[sid, c[k]].astype(np.float64); qq, ok = f.project(q0[None], P[k], f.pack(q0)['z'][None], r.cone, max_iters=50)
    if not ok[0]:
        return False, k / (len(S) - 1)
    parts = []
    if k > 0:          # backward half: the path from the anchor to the beginning, then reversed
        Sb = (S[k] - S[:k + 1])[::-1].copy(); t, so, qo, st = f.rollout(Sb, P[:k + 1][::-1].copy(), r.cone, qq[0])
        if t != 0:
            return False, k / (len(S) - 1)
        parts.append(((S[k] - so)[::-1], qo[::-1]))
    if k < len(S) - 1:
        t, so, qo, st = f.rollout(S[k:] - S[k], P[k:], r.cone, qq[0])
        if t != 0:
            return False, k / (len(S) - 1)
        parts.append((S[k] + so, qo))
    So = np.concatenate([parts[0][0]] + [p[0][1:] for p in parts[1:]]); Qo = np.concatenate([parts[0][1]] + [p[1][1:] for p in parts[1:]]); So[0] = 0.0; So[-1] = max(So[-1], r.length)
    return fv.verify(r, So, Qo)['status'] == 'valid', k / (len(S) - 1)


def one(sp):
    r = T.Request(sp['family'], sp['inst'], sp['a'], (sp['cx'], sp['cy']), sp['cone'], sp['psi'], sp['split'], sp['tool'], uid=sp['uid']); f, fv = _S['f'], _S['v']
    o = PP.solve(f, r, k_max=1, sheets=True, ret='point', verifier=fv, table='radial'); o8 = PP.solve(f, r, k_max=8, sheets=True, ret='point', verifier=fv, table='radial')
    if o['verdict'] == 'no start class':
        return o['valid'], False, -1.0, o8['valid'], True
    a, where = anchored(f, fv, r); return o['valid'], a, where, o8['valid'], False


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'queue'
    if which == 'queue':
        reqs, cls = T.stream(10000, TH.SOURCES); rq = [r for r, c in zip(reqs, cls) if c in (1, 3)]
    else:
        rq = T.e0_requests()
    with mp.get_context('spawn').Pool(6, initializer=init) as pool:
        out = np.array(pool.map(one, [dict(r.spec(), uid=r.uid) for r in rq], chunksize=16), float)
    v, a, w, v8, ret = out[:, 0] > 0, out[:, 1] > 0, out[:, 2], out[:, 3] > 0, out[:, 4] > 0; has = w >= 0
    print(f'{which}: {len(rq)} requests, returned without a trial {int(ret.sum())}; ordinary first trial valid {int(v.sum())}; anchored trial valid {int(a.sum())} (requests with a covering sheet {int(has.sum())}); either {int((v | a).sum())}; '
          f'anchored where the sheet covers the path, ordinary elsewhere {int((np.where(has, a, v)).sum())}; up to 8 ordinary attempts {int(v8.sum())}; only ordinary {int((v & ~a & has).sum())}, only anchored {int((a & ~v).sum())}; anchor position: median {np.median(w[has]):.2f}')
