"""Single-request pipeline on the lean core: sequential Try-K with early stop.  The candidate sequence is the one of
augment/starts.py (same seeds, same order, same duplicate rule), projected lazily in chunks; every legal candidate is run by the
stepper; the first complete path goes to the independent verifier and the request ends when a path is valid.
    solve(fast, req, k_max=128) -> dict(valid, attempts, candidates, projections, path, t_seed, t_project, t_trial, t_verify, t_total)
The time of a request is measured from the call to the end of the verification of its valid path (or to the end of the budget).
verifier: None = the reference verifier (augment/verify.py); a fastver.FastVer = its compiled copy (same verdicts, checked).
ik_iters: cap on the iterations of a start projection (None: 300 as in augment/starts.py).  par: stepper options (rule, layer, ks, ...).
"""
import os, time, zlib
import numpy as np
from scipy.spatial import cKDTree
from . import scene as SC, verify as V

N_SEED, N_DIR, POS_SCALE, CHUNK = 1024, 32, 1.0 / 0.05, 32
_T = {}


def table():
    if 'tree' not in _T:
        z = np.load(os.path.join(os.path.dirname(__file__), 'runs', 'fk_table_marker.npz')); _T['q'] = z['q'].astype(np.float64); _T['tree'] = cKDTree(np.concatenate([z['pos'] * POS_SCALE, z['zax']], 1).astype(np.float32))
    return _T['q'], _T['tree']


def _cone_dirs(axis, cone_deg, n, rng):          # as augment.starts._cone_dirs
    al = np.radians(cone_deg); c = rng.uniform(np.cos(al), 1.0, n); s = np.sqrt(1 - c * c); ph = rng.uniform(0, 2 * np.pi, n)
    a = np.asarray(axis, float); e1 = np.cross(a, [1.0, 0, 0]); e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 0.1 else np.array([0, 1.0, 0]); e2 = np.cross(a, e1)
    v = c[:, None] * a[None] + s[:, None] * (np.cos(ph)[:, None] * e1[None] + np.sin(ph)[:, None] * e2[None]); v[0] = a
    return v


def seeds(req, block=0, seed=0, shrink=0.9):
    """Seeds (N_SEED,7) and tool axes (N_SEED,3) of one block of the request's candidate sequence."""
    Tq, tree = table(); k = N_SEED // N_DIR; rng = np.random.default_rng([seed, zlib.crc32(req.id.encode())] + ([block] if block else [])); p0 = req.at([0.0])[0][0]
    d = _cone_dirs(SC.AXIS_T, shrink * req.cone, N_DIR, rng); _, ids = tree.query(np.concatenate([np.repeat(p0[None] * POS_SCALE, N_DIR, 0), d], 1).astype(np.float32), k=k * (block + 1)); ids = ids.reshape(N_DIR, -1)[:, k * block:]
    perm = rng.permutation(N_SEED); return Tq[ids.reshape(-1)][perm], np.repeat(d, k, 0)[perm], p0


def solve(fast, req, k_max=128, n_block=1, budget=None, verify=True, tol_pos=0.003, verifier=None, ik_iters=None, seed=0, **par):
    t0 = time.perf_counter(); S = req.sample(); P = req.at(S)[0]; out = dict(valid=False, attempts=0, candidates=0, projections=0, path=None, complete_invalid=0, t_seed=0.0, t_project=0.0, t_trial=0.0, t_verify=0.0); seen = set()
    for b in range(n_block):
        ta = time.perf_counter(); sd, zz, p0 = seeds(req, b, seed); out['t_seed'] += time.perf_counter() - ta
        for a in range(0, N_SEED, CHUNK):
            ta = time.perf_counter(); q, ok = fast.project(sd[a:a + CHUNK], p0, zz[a:a + CHUNK], req.cone, max_iters=ik_iters); out['t_project'] += time.perf_counter() - ta; out['projections'] += len(q)
            for j in np.nonzero(ok)[0]:
                key = tuple(np.round(q[j], 3))
                if key in seen:
                    continue
                seen.add(key); out['candidates'] += 1; ta = time.perf_counter(); t, so, qo, st = fast.rollout(S, P, req.cone, q[j], **par); out['t_trial'] += time.perf_counter() - ta; out['attempts'] += 1
                if t == 0:
                    if verify:
                        ta = time.perf_counter(); v = (V.verify if verifier is None else verifier.verify)(req, so, qo, tol_pos=tol_pos); out['t_verify'] += time.perf_counter() - ta
                    if not verify or v['status'] == 'valid':
                        out.update(valid=True, path=(so, qo), t_total=time.perf_counter() - t0, stats=v if verify else None); return out
                    out['complete_invalid'] += 1
                if out['candidates'] >= k_max or (budget is not None and time.perf_counter() - t0 > budget):
                    out['t_total'] = time.perf_counter() - t0; return out
    out['t_total'] = time.perf_counter() - t0; return out
