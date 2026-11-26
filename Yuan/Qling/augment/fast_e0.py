"""The lean single-request pipeline on the 432 requests of E0, against the reference implementation's E0 result (trial.npz):
is the same set of requests solved within 128 candidates, and after the same number of attempts?
    python -m augment.fast_e0          # -> augment/runs/e0/fast_e0.json, printed summary
"""
import json, time
import numpy as np
from . import task as T, fast as F, fastpipe as FP, fastver as FV

OUT = __import__('os').path.join(__import__('os').path.dirname(__file__), 'runs', 'e0')


def main():
    rq = T.e0_requests(); tr = np.load(f'{OUT}/trial.npz'); pool = np.load(f'{OUT}/pool.npz'); valid = tr['valid']; f = F.Fast(); fv = FV.FastVer(); FP.solve(f, rq[0], verifier=fv); res = []; t0 = time.time()
    for i, r in enumerate(rq):
        o = FP.solve(f, r, verifier=fv); res.append((o['valid'], o['attempts'], o['candidates'], o['t_total'], o['projections'], o['complete_invalid']))
    wall = time.time() - t0; a = np.array(res, float); ok = a[:, 0] > 0; ref_ok = valid.any(1); ref_first = np.where(ref_ok, valid.argmax(1) + 1, 0)
    S = dict(n=len(rq), wall=wall, solved_lean=int(ok.sum()), solved_ref=int(ref_ok.sum()), same_verdict=int((ok == ref_ok).sum()), same_attempts=int(((a[:, 1] == ref_first) & ok & ref_ok).sum()), both_solved=int((ok & ref_ok).sum()),
             pool_same=int((a[~ok, 2] == pool['n'][~ok]).sum()), unsolved=int((~ok).sum()), complete_invalid=int(a[:, 5].sum()),
             t_solved=[float(np.percentile(a[ok, 3], p)) for p in (50, 95, 100)], t_unsolved=[float(np.percentile(a[~ok, 3], p)) for p in (50, 95, 100)] if (~ok).any() else None)
    json.dump(S, open(f'{OUT}/fast_e0.json', 'w'), indent=1); print(S)
    for i in np.nonzero(ok != ref_ok)[0]:
        print('   different verdict:', rq[i].id, 'lean', bool(ok[i]), 'reference', bool(ref_ok[i]))


if __name__ == '__main__':
    main()
