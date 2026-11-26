"""Batch helpers of the augmentation study: trial runs of the stepper from many starts of many requests, and the independent
verification of the returned paths in worker processes.
"""
import multiprocessing as mp
import numpy as np, torch
from . import gen as G
from . import task as T

_W = {}


def trials(model, reqs, starts, chunk=3072, ds=0.002, timing=None, **par):
    """The stepper from every start of every request.  starts: per request an array (k_i, 7) (may be empty).
    Returns per request a dict: term (k_i,) index into gen.TERM, s (k_i,) progress reached [m], lay_fail (k_i,) steps whose
    barriers could not be kept, paths {j: (S, Q)} output paths of the starts that reached the end."""
    ri = np.concatenate([np.full(len(s), i) for i, s in enumerate(starts)]).astype(int); q0 = np.concatenate([np.asarray(s, float).reshape(-1, 7) for s in starts])
    out = [dict(term=np.zeros(len(s), int), s=np.zeros(len(s)), lay_fail=np.zeros(len(s), int), paths={}) for s in starts]
    if len(ri) == 0:
        return out
    loc = np.concatenate([np.arange(len(s)) for s in starts]); order = np.argsort([reqs[i].length for i in ri], kind='stable'); TT = lambda x, **k: torch.as_tensor(np.asarray(x), device=model.dev, **k)
    tm_all = dict(model=0.0, step=0.0, layer=0.0, n_iter=0, n_solve=0, rows=len(ri))
    for a in range(0, len(order), chunk):
        ids = order[a:a + chunk]; ur, inv = np.unique(ri[ids], return_inverse=True); paths = G.pad_paths([reqs[i] for i in ur], model, ds); tm = {}
        r = G.rollout(model, paths, TT(inv, dtype=torch.long), TT([reqs[i].cone for i in ri[ids]], dtype=model.dt), TT(q0[ids], dtype=model.dt), timing=tm, **par)
        for key in ('model', 'step', 'layer', 'n_iter', 'n_solve'):
            tm_all[key] += tm[key]
        for j, g in enumerate(ids):
            o = out[ri[g]]; o['term'][loc[g]] = r['term'][j]; o['s'][loc[g]] = r['s'][j]; o['lay_fail'][loc[g]] = r['lay_fail'][j]
            if r['term'][j] == 0:
                o['paths'][int(loc[g])] = (r['S'][j], r['Q'][j])
        del r; torch.cuda.empty_cache() if model.dev.type == 'cuda' else None
    if timing is not None:
        timing.update(tm_all)
    return out


def _ver(job):
    from . import verify as V
    spec, S, Q, tol = job; key = tuple(sorted(spec.items()))
    if key not in _W:
        _W.clear(); _W[key] = T.Request(spec['family'], spec['inst'], spec['a'], (spec['cx'], spec['cy']), spec['cone'], spec['psi'], spec['split'], spec['tool'])
    return V.verify(_W[key], S, Q, tol_pos=tol)


def verify_many(jobs, proc=16, tol=0.003):
    """jobs: list of (request, S, Q).  Returns the verifier's result of each, in order."""
    args = [(r.spec(), S, Q, tol) for r, S, Q in jobs]
    if proc <= 1 or len(args) < 8:
        return [_ver(a) for a in args]
    with mp.get_context('spawn').Pool(proc) as pool:
        return pool.map(_ver, args, chunksize=max(1, len(args) // (proc * 8)))
