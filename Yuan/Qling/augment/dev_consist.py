"""Consistency of the generated joint paths between neighbouring requests (development sources; a measurement, no method change).
Question: is the generator a (piecewise) continuous map from the request to the joint path?  Requests one centimetre apart
should get nearly the same arm motion when it is; a learner that regresses the joint path on the request then sees one target,
several otherwise.
Requests (fixed here before running): instance 0 of the six development families, scales 1, 2 and 4, cone 15 deg, no rotation,
centres on two lines in steps of 1 cm: x from 0.30 L to 0.80 L at y = 0, and y from -0.30 L to +0.30 L at x = 0.55 L.
Methods: the table pipeline of the third version with one attempt and with up to 8 attempts; sequential trying (up to 128 legal
starts in the order of the request's own random sequence, the control of the formal runs).
Quantity per pair of adjacent centres on a line (same source, same scale) with a valid path from the method for both:
  D  = mean over 51 equally spaced progress values of the largest joint difference between the two paths [rad];
  D0 = the largest joint difference at the start.
Joints 1, 3, 5 and 7 have a range of exactly one turn, so their differences are taken modulo one turn (same arm posture); the
raw differences are reported next to them.  Reported per method: number of pairs, median and 90th percentile of D, share of the
pairs with D > 0.2 rad (the arm uses another posture: a shift of 1 cm within one posture moves the joints by a few hundredths
of a radian), the same on the pairs that are valid under all three methods.
    python -m augment.dev_consist          # -> augment/runs/dev_consist.npz, text appended to reports/augment_dev_experiments_1127.log
Second part (written after the first result: the table pipeline changes the posture between neighbours in half of the pairs):
    python -m augment.dev_consist sweep
The sheet of a request is taken in a fixed order instead of by the largest margin (switch sheets.PREFER = rho: among the sheets
that reach every cell of the path and whose smallest margin along the path is at least rho times the best one's, the sheet
reaching the most cells).  rho = 1 is "largest margin", rho = 0 "the largest sheet that reaches every cell".  For each rho: the
share of adjacent pairs with D > 0.2 rad on the lines above (one attempt), and the number of requests solved with one attempt
on a development stream fixed here: 4000 requests of task.stream (seed 5, the six development sources, 15 deg).
"""
import os
import numpy as np
from . import task as T, scene as SC, fast as F, fastpipe as FP, planepipe as PP, fastver as FV

HERE = os.path.dirname(os.path.abspath(__file__)); LOG = os.path.join(HERE, '..', 'reports', 'augment_dev_experiments_1127.log'); SCALES = (1.0, 2.0, 4.0); N = 51; THR = 0.2
TURN = np.array([abs((u - l) - 2 * np.pi) < 1e-6 for l, u in zip(SC.LMT_LO, SC.LMT_UP)])          # joints whose range is exactly one turn


def lines():
    L = SC.L_REACH; xs = np.arange(0.30 * L, 0.80 * L + 1e-9, 0.01); ys = np.arange(-0.30 * L, 0.30 * L + 1e-9, 0.01)
    return [('x', [(float(x), 0.0) for x in xs]), ('y', [(0.55 * L, float(y)) for y in ys])]


def resample(so, qo):
    u = np.linspace(so[0], so[-1], N); return np.stack([np.interp(u, so, qo[:, j]) for j in range(qo.shape[1])], 1)


def dist(a, b, wrap=True):
    d = a - b
    if wrap:
        d = np.where(TURN[None], (d + np.pi) % (2 * np.pi) - np.pi, d)
    return np.abs(d).max(1)          # largest joint difference at each progress value


def main():
    f = F.Fast(); fv = FV.FastVer()
    M = dict(table1=lambda r: PP.solve(f, r, k_max=1, sheets=True, ret='point', verifier=fv, table='radial'),
             table8=lambda r: PP.solve(f, r, k_max=8, sheets=True, ret='point', verifier=fv, table='radial'),
             seq=lambda r: FP.solve(f, r, k_max=128, verifier=fv, ik_iters=50))
    rows = []; paths = {m: [] for m in M}          # one row per request: (family index, scale index, line index, position on the line)
    for fi, fam in enumerate(T.FAMILIES):
        for si, a in enumerate(SCALES):
            for li, (_, cs) in enumerate(lines()):
                for k, c in enumerate(cs):
                    r = T.Request(fam, 0, a, c, 15.0); rows.append((fi, si, li, k))
                    for m, fn in M.items():
                        o = fn(r); paths[m].append(resample(*o['path']) if o['valid'] else None)
    rows = np.array(rows); n = len(rows); pair = [i for i in range(n - 1) if (rows[i, :3] == rows[i + 1, :3]).all() and rows[i + 1, 3] == rows[i, 3] + 1]
    res = {}; ok = {m: np.array([p is not None for p in paths[m]]) for m in M}
    for m in M:
        D = np.full(len(pair), np.nan); D0 = D.copy(); Dr = D.copy()
        for j, i in enumerate(pair):
            if ok[m][i] and ok[m][i + 1]:
                d = dist(paths[m][i], paths[m][i + 1]); D[j] = d.mean(); D0[j] = d[0]; Dr[j] = dist(paths[m][i], paths[m][i + 1], wrap=False).mean()
        res[m] = (D, D0, Dr)
    both = np.all([~np.isnan(res[m][0]) for m in M], 0); out = [f'neighbour consistency (dev, {n} requests, {len(pair)} adjacent pairs 1 cm apart; valid requests: ' + ', '.join(f'{m} {int(ok[m].sum())}' for m in M) + ')']
    out.append('  method   pairs  D median  D p90   share D>0.2 | start: median  share>0.2 | raw D: share>0.2 | common pairs (%d): D median  share D>0.2' % int(both.sum()))
    for m in M:
        D, D0, Dr = res[m]; v = ~np.isnan(D)
        out.append(f'  {m:7s} {int(v.sum()):6d}  {np.median(D[v]):.3f}    {np.percentile(D[v], 90):.3f}   {100 * (D[v] > THR).mean():5.1f} %     |  {np.median(D0[v]):.3f}   {100 * (D0[v] > THR).mean():5.1f} %   |  {100 * (Dr[v] > THR).mean():5.1f} %      |  {np.median(D[both]):.3f}   {100 * (D[both] > THR).mean():5.1f} %')
    for si, a in enumerate(SCALES):
        sel = np.array([rows[i, 1] == si for i in pair])
        out.append(f'  scale {a:g}: ' + ', '.join(f'{m} {100 * (res[m][0][sel & ~np.isnan(res[m][0])] > THR).mean():.1f} % of {int((sel & ~np.isnan(res[m][0])).sum())}' for m in M))
    txt = '\n'.join(out); print(txt); np.savez_compressed(os.path.join(HERE, 'runs', 'dev_consist.npz'), rows=rows, pair=np.array(pair), **{f'{m}_{k}': res[m][j] for m in M for j, k in enumerate(('D', 'D0', 'Draw'))}, **{f'{m}_ok': ok[m] for m in M})
    with open(LOG, 'a') as h:
        h.write('\n' + txt + '\n')


def sweep():
    import time
    from . import sheets as SH
    f = F.Fast(); fv = FV.FastVer(); rq, _ = T.stream(4000, [(fam, 0) for fam in T.FAMILIES], seed=5); out = ['fixed order of the sheets (dev): rho, lines: valid / pairs / share D>0.2 / share D<0.05, stream of 4000: valid with one attempt, time']
    PP.solve(f, rq[0], k_max=1, sheets=True, ret='point', verifier=fv, table='radial')
    for rho in (None, 1.0, 0.9, 0.75, 0.5, 0.25, 0.0):
        SH.PREFER = rho; rows = []; paths = []
        for fi, fam in enumerate(T.FAMILIES):
            for si, a in enumerate(SCALES):
                for li, (_, cs) in enumerate(lines()):
                    for k, c in enumerate(cs):
                        o = PP.solve(f, T.Request(fam, 0, a, c, 15.0), k_max=1, sheets=True, ret='point', verifier=fv, table='radial'); rows.append((fi, si, li, k)); paths.append(resample(*o['path']) if o['valid'] else None)
        rows = np.array(rows); D = np.array([dist(paths[i], paths[i + 1]).mean() for i in range(len(rows) - 1) if (rows[i, :3] == rows[i + 1, :3]).all() and rows[i + 1, 3] == rows[i, 3] + 1 and paths[i] is not None and paths[i + 1] is not None])
        t0 = time.perf_counter(); nv = sum(PP.solve(f, r, k_max=1, sheets=True, ret='point', verifier=fv, table='radial')['valid'] for r in rq); dt = time.perf_counter() - t0
        out.append(f"  rho {'formal rule' if rho is None else format(rho, 'g'):>11s}: lines {sum(p is not None for p in paths)} / {len(D)} / {100 * (D > THR).mean():5.1f} % / {100 * (D < 0.05).mean():5.1f} %   stream {nv} valid, {dt:.1f} s"); print(out[-1], flush=True)
    SH.PREFER = None; txt = '\n'.join(out)
    with open(LOG, 'a') as h:
        h.write('\n' + txt + '\n')


if __name__ == '__main__':
    import sys
    sweep() if sys.argv[1:] == ['sweep'] else main()
