"""Experiment 0, test runs with the parameters chosen on the validation paths (compose/exp0_tune.py).
    python -m compose.exp0_final <robot> [jw] [recover] [straight]
jw        the 100 joint-walk test paths, 30 and 5 deg: the deployed policy, the one-step rules with and without the layer
recover   from every failed run of a one-step rule behind the layer, the configuration 2 ... 40 cm before its end is
          handed to the deployed policy (from rest, the rest of the same path; the take-over protocol of the paper)
straight  the 500 straight strokes (length only), 30 deg from the shared start, 5 deg from the shared 5 deg start
Records: compose/runs/exp0/final_<robot>.npz and final_<robot>.json (the numbers of the tables).
"""
import json, os, sys
import numpy as np
import compose.exp0_layer as e
from emg.probes.case_rescue import shift

rob = sys.argv[1]; parts = sys.argv[2:] or ['jw', 'recover', 'straight']
best = json.load(open(f'{e.OUT}/tune_{rob}.json'))['best']
SUF = os.environ.get('EXP0_SUFFIX', ''); CONES = [int(c) for c in os.environ.get('EXP0_CONES', '30 5').split()]      # split runs: own files, a subset of the tolerances
jpath = f'{e.OUT}/final_{rob}{SUF}.json'; J = json.load(open(jpath)) if os.path.exists(jpath) else {}
LAWS = ('task', 'wq', 'nullspace', 'margin'); D = (0.02, 0.05, 0.10, 0.20, 0.40)


def params(cone, method):
    b = best[str(cone)]; base = method.split('+')[0]; p = dict(b['layer'])
    if base in ('wq', 'nullspace'):
        p['gain'] = b[base]
    if base == 'margin':
        p['speed'] = b['margin']
    return p


def put(key, val):
    J[key] = val; json.dump(J, open(jpath, 'w'), indent=0)


rec_npz = {}
if 'jw' in parts or 'recover' in parts:
    family, spec, q_start, L_lo = e.load_group(f'jw100/{rob}_jointwalk_gtstart')
    for cone in CONES:
        runs = {}
        for mth in ['ours', 'ours+layer'] + [f'{l}+layer' for l in LAWS] + list(LAWS):
            if 'jw' not in parts and not mth.endswith('+layer'):
                continue
            r = e.run(rob, family, spec, q_start, L_lo, None if cone == 30 else cone, mth, **params(cone, mth)); runs[mth] = r
            terms = {e.TERM_NAMES.get(int(k), str(k)): int(v) for k, v in zip(*np.unique(r['term'][~r['ok']], return_counts=True))}
            put(f'jw|c{cone}|{mth}', dict(S=float(r['ok'].mean() * 100), stroke=float(r['stroke'].mean()), terms=terms,
                                          S_lay=float((np.minimum(r['stroke'], r['lay_arc']) >= L_lo - 1e-6).mean() * 100), no_sol=float(np.isfinite(r['lay_arc']).mean() * 100)))
            for k in ('stroke', 'term', 'lay_arc', 'ok'):
                rec_npz[f'jw/c{cone}/{mth}/{k}'] = r[k]
        if 'recover' in parts:
            for mth in [f'{l}+layer' for l in LAWS]:
                r = runs[mth]; rows = [(i, d, int(round((r['stroke'][i] - d) / 0.01))) for i in np.nonzero(~r['ok'])[0] for d in D if r['stroke'][i] - d >= 0.0]
                rows = [(i, d, k) for i, d, k in rows if not np.isnan(r['W'][i, k]).any()]
                if not rows:
                    put(f'recover|c{cone}|{mth}', {}); continue
                P = np.stack([shift(spec['path_pts'][i], k, spec['path_tan'][i, -1]) for i, d, k in rows]).astype(np.float32)
                T = np.stack([shift(spec['path_tan'][i], k, None) for i, d, k in rows]).astype(np.float32)
                Nm = np.stack([shift(spec['path_nrm'][i], k, None) for i, d, k in rows]).astype(np.float32)
                q0 = np.stack([r['W'][i, k] for i, d, k in rows]).astype(np.float32); rem = np.array([L_lo[i] - 0.01 * k for i, d, k in rows], np.float32)
                sp = dict(q0=q0, p0=P[:, 0], line_dir=T[:, 0], n_target=Nm[:, 0], path_pts=P, path_tan=T, path_nrm=Nm, figure_length=rem)
                rr = e.run(rob, family, sp, q0, rem, None if cone == 30 else cone, 'ours')
                dd = np.array([d for _, d, _ in rows])
                put(f'recover|c{cone}|{mth}', {f'{d:g}': [float(rr['ok'][dd == d].mean() * 100), int((dd == d).sum())] for d in D if (dd == d).any()})
if 'straight' in parts:
    for cone, start in ((30, None), (5, 'picks_ours_ownpick_cone5.npz')):
        if cone not in CONES:
            continue
        family, spec, q_start, L_lo = e.load_group(f'straight500/{rob}_straight', start)
        for mth in ['ours', 'ours+layer'] + [f'{l}+layer' for l in LAWS]:
            r = e.run(rob, family, spec, q_start, L_lo, cone, mth, **params(cone, mth))
            put(f'straight|c{cone}|{mth}', dict(stroke=float(r['stroke'].mean()), median=float(np.median(r['stroke']))))
            rec_npz[f'straight/c{cone}/{mth}/stroke'] = r['stroke']
if rec_npz:
    old = dict(np.load(f'{e.OUT}/final_{rob}{SUF}.npz')) if os.path.exists(f'{e.OUT}/final_{rob}{SUF}.npz') else {}
    np.savez_compressed(f'{e.OUT}/final_{rob}{SUF}.npz', **dict(old, **rec_npz))
