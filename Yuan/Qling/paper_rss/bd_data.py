"""Per-task results of the transfer study (compose/runs/transfer/<level>) and of the boundary study (compose/runs/bd/<level>)
behind one interface for the table and figure scripts.  The solvable set of the eight families is the one of the transfer
study; that of plate-line (face_line) is the union of all controllers with the 3 mm tolerance evaluated on it.
"""
import glob, os, re, numpy as np

FAMS = ['pen_plane', 'pen_sphere', 'pen_cylinder', 'pen_line', 'pen_planes', 'brush_plane', 'face_plane', 'brush_line']
FAMS9 = FAMS + ['face_line']
GRP = [[0, 1, 2], [3, 4, 5], [6], [7]]          # families with one, two, three and four rows


def load(level):
    """Returns (runs, solv): runs[name][family] = success per task (bool), solv[family] = solvable mask."""
    old = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(f'compose/runs/transfer/{level}/*.npz'))}
    new = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(f'compose/runs/bd/{level}/*.npz'))}
    runs = {}
    for n, r in list(old.items()) + list(new.items()):
        runs.setdefault(n.replace('__fl', ''), {}).update({f: r[f].astype(bool) for f in r.files if '/' not in f})
    solv = {f: np.any(np.stack([r[f].astype(bool) for n, r in old.items() if f in r.files and 'tol20' not in n]), 0) for f in FAMS}
    fl = [r['face_line'] for n, r in runs.items() if 'face_line' in r and 'tol20' not in n]
    if fl: solv['face_line'] = np.any(np.stack(fl), 0)
    return runs, solv


def score(runs, solv, group, fams=FAMS):
    """Success on the solvable tasks of each family, (mean, std) over the seeds of a run group (name without _s<seed>)."""
    names = [n for n in runs if re.sub(r'_s\d$', '', n) == group]
    v = np.array([[runs[n][f][solv[f]].mean() for f in fams] for n in names])
    return v.mean(0), v.std(0)


def train_eval(name):
    """Periodic evaluation of a training log (512 tasks of the training families, all tasks): success, share of tasks that
    end with a violated constraint, share that end at a joint limit."""
    out = []
    for l in open(f'compose/runs/{name}.log'):
        if l.startswith('[eval]'):
            g = lambda k: float(l.split(k + '=')[1].split()[0])
            out.append((g('success'), g('died_drift') / 512, g('died_jl') / 512))
    return np.array(out)
