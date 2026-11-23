"""Boundary study: one table per level from the per-task arrays of the transfer study (compose/runs/transfer/<diff>)
and of the boundary study (compose/runs/bd/<diff>).  Success on the solvable tasks and on all tasks, mean over the seeds present.
The solvable set of the eight earlier families is the one of the transfer study (frozen); that of face_line is the union of all
controllers with the 3 mm tolerance that were evaluated on it.
    python compose/bd_report.py <std|hard> [raw]
"""
import sys, glob, os, re, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'std'; RAW = len(sys.argv) > 2
FAMS = ['pen_plane', 'pen_sphere', 'pen_cylinder', 'pen_line', 'pen_planes', 'brush_plane', 'face_plane', 'brush_line', 'face_line']
old = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(f'compose/runs/transfer/{D}/*.npz'))}
new = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(f'compose/runs/bd/{D}/*.npz'))}
runs = {}
for n, r in list(old.items()) + list(new.items()):
    runs.setdefault(n.replace('__fl', ''), {}).update({f: r[f].astype(bool) for f in r.files if '/' not in f})
loose = lambda n: 'tol20' in n
solv = {f: np.any(np.stack([r[f].astype(bool) for n, r in old.items() if f in r.files and not loose(n)]), 0) for f in FAMS[:-1]}
fl = [r['face_line'] for n, r in runs.items() if 'face_line' in r and not loose(n)]
if fl: solv['face_line'] = np.any(np.stack(fl), 0)
print(f'[{D}] solvable fraction: ' + ', '.join(f'{f} {solv[f].mean():.3f}' for f in FAMS if f in solv))
groups = {}
for n in runs:
    groups.setdefault(re.sub(r'_s\d$', '', n), []).append(n)
order = sorted(groups, key=lambda g: (not g.startswith('tr_'), g))
print('| run (seeds) | ' + ' | '.join(FAMS) + ' |'); print('|---' * (len(FAMS) + 1) + '|')
for g in order:
    cells = []
    for f in FAMS:
        v = [(runs[n][f].mean() if RAW or f not in solv else runs[n][f][solv[f]].mean()) for n in groups[g] if f in runs[n]]
        cells.append(f'{np.mean(v):.3f}' if v else '')
    print(f'| {g} ({len(groups[g])}) | ' + ' | '.join(cells) + ' |')
