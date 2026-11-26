"""The lean single-request pipeline (one thread) on the requests of a set (AUG_SET = e0 | e1 | e1rot), against the reference
implementation's result on the same set (trial.npz): is the same set of requests solved within 128 candidates, after the same
number of attempts, and how long does a request take (requests with a verified path inside 0.1, 0.5 and 2 s)?
    python -m augment.fast_e0 [cap]          # cap: iterations of a start projection (default 300) -> runs/<set>/fast[_cap<cap>].json, .npz
"""
import json, os, sys, time
import numpy as np
from . import task as T, fast as F, fastpipe as FP, fastver as FV, radial as RD          # RD.SEED: seed of the candidate sequence (AUG_SEED; seed repetitions)

SET = os.environ.get('AUG_SET', 'e0'); OUT = os.path.join(os.path.dirname(__file__), 'runs', SET)


def main():
    rq = dict(e0=T.e0_requests, e1=T.e1_requests, e1rot=T.e1rot_requests, e1b=T.e1b_requests, e1b5=lambda: T.e1b_cone_requests(5.0), e1b30=lambda: T.e1b_cone_requests(30.0), rep=T.rep_requests, e1c=T.e1c_requests)[SET](); cap = int(sys.argv[1]) if len(sys.argv) > 1 else None; os.makedirs(OUT, exist_ok=True)
    has_ref = os.path.exists(f'{OUT}/trial.npz'); valid = np.load(f'{OUT}/trial.npz')['valid'] if has_ref else None          # without the reference implementation's result the comparison fields repeat the lean result
    f = F.Fast(); fv = FV.FastVer(); FP.solve(f, rq[0], verifier=fv); res = []; t0 = time.time()
    for i, r in enumerate(rq):
        o = FP.solve(f, r, verifier=fv, ik_iters=cap, seed=RD.SEED); res.append((o['valid'], o['attempts'], o['candidates'], o['t_total'], o['projections'], o['complete_invalid'], o['t_seed'] + o['t_project'], o['t_trial'], o['t_verify']))
    wall = time.time() - t0; a = np.array(res, float); ok = a[:, 0] > 0; ref_ok = valid.any(1) if has_ref else ok.copy(); ref_first = np.where(ref_ok, valid.argmax(1) + 1, 0) if has_ref else a[:, 1]
    S = dict(n=len(rq), cap=cap, reference=has_ref, wall=wall, solved_lean=int(ok.sum()), solved_ref=int(ref_ok.sum()), same_verdict=int((ok == ref_ok).sum()), same_attempts=int(((a[:, 1] == ref_first) & ok & ref_ok).sum()), both_solved=int((ok & ref_ok).sum()),
             unsolved=int((~ok).sum()), complete_invalid=int(a[:, 5].sum()), within={str(b): int((ok & (a[:, 3] <= b)).sum()) for b in (0.1, 0.5, 2.0)},
             t_solved=[float(np.percentile(a[ok, 3], p)) for p in (50, 95, 100)], t_unsolved=[float(np.percentile(a[~ok, 3], p)) for p in (50, 95, 100)] if (~ok).any() else None)
    tag = ('' if cap is None else f'_cap{cap}') + (f'_s{RD.SEED}' if RD.SEED else '') + F.VTAG; json.dump(S, open(f'{OUT}/fast{tag}.json', 'w'), indent=1); np.savez_compressed(f'{OUT}/fast{tag}.npz', valid=ok, attempts=a[:, 1], candidates=a[:, 2], t=a[:, 3], t_project=a[:, 6], t_trial=a[:, 7], t_verify=a[:, 8]); print(S)
    for i in np.nonzero(ok != ref_ok)[0][:20]:
        print('   different verdict:', rq[i].id, 'lean', bool(ok[i]), 'reference', bool(ref_ok[i]))


if __name__ == '__main__':
    main()
