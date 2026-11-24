"""Records of compose/failure_study.py behind one interface (plain numpy): per controller group (seeds pooled) and family,
on the solvable tasks of the transfer study.
"""
import glob, os, re, numpy as np
from bd_data import load as _load, FAMS

SUCCESS, JL, LEFT, TIMEOUT = 1, 2, 3, 0
GRID = np.linspace(0.0, 1.0, 21)
LABEL = {'ref_gpm': 'GPM', 'ref_gpm_margin': 'GPM + limit avoidance', 'e2e_{D}_gen3_tol20': 'End-to-end', 'task_{D}_gen3_tol20': 'End-effector',
         'atacom_{D}_gen3': 'ATACOM', 'atacom_{D}_brush_line': 'ATACOM (brush-line)', 'tr_{D}_gen3': 'Proposed', 'tr_{D}_brush_line': 'Proposed (brush-line)',
         'tr_{D}_pen_plane': 'Proposed (pen-plane)'}


def load(D):
    """rec[group][family][key] = list over seeds of per-task arrays (solvable tasks only); solv[family] = mask."""
    _, solv = _load(D); rec = {}
    for f in sorted(glob.glob(f'compose/runs/failure/{D}/*.npz')):
        name = os.path.basename(f)[:-4]; grp = re.sub(r'_s\d$', '', name).replace(f'_{D}_', '_{D}_'); z = np.load(f)
        for fam in FAMS:
            for k in ('outcome', 't_end', 'jl_joint', 'progress', 'reserve0', 'reserve_min', 'reserve_at'):
                rec.setdefault(grp, {}).setdefault(fam, {}).setdefault(k, []).append(z[f'{fam}/{k}'][solv[fam]])
    return rec, solv


def pooled(rec, grp, key, fams=FAMS):
    """All seeds and the given families of one group in one array."""
    return np.concatenate([a for fam in fams for a in rec[grp][fam][key]])


def per_seed(rec, grp, fn, fams=FAMS):
    """fn(dict key -> pooled array of one seed) for every seed: mean and standard deviation over the seeds."""
    n = len(rec[grp][fams[0]]['outcome'])
    v = [fn({k: np.concatenate([rec[grp][fam][k][s] for fam in fams]) for k in rec[grp][fams[0]]}) for s in range(n)]
    return np.mean(v, 0), np.std(v, 0)
