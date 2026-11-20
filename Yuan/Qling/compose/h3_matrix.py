"""H3 table: inequality constraints handled by the policy itself, three representations x three seeds, on the
training group (A), the 3-4 channel compositions (C) and the unseen constraint types (D); raw and on the
known-solvable tasks (union over every controller including the diagnostic oracle runs).
    python compose/h3_matrix.py
"""
import glob, os, numpy as np
import sys
D = sys.argv[1] if len(sys.argv) > 1 else 'compose/runs/h3'; runs = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(f'{D}/*.npz'))}
fams = [k for k in next(iter(runs.values())).files if not k.endswith('/progress')]
tags = ('cone', 'obs', 'wall', 'band'); new = ('roll', 'dyn', 'ball')


def group(f):
    parts = f.split('_')[2:]
    if any(p in new for p in parts): return 'D unseen types'
    return 'A training (0-1 channel)' if len(parts) <= 1 else 'C 3-4 channels'


solv = {f: np.any(np.stack([r[f].astype(bool) for r in runs.values() if f in r.files]), 0) for f in fams}
groups = sorted({group(f) for f in fams})
for screened in (False, True):
    print(('\nknown-solvable tasks only' if screened else '\nall tasks')); print('| controller | ' + ' | '.join(groups) + ' |'); print('|---' * (len(groups) + 1) + '|')
    for rep, lab in (('soft', 'policy, soft-minimum channels'), ('typed', 'policy, one slot per type'), ('topk', 'policy, top-k channels')):
        cells = []
        for g in groups:
            v = []
            for s in (0, 1, 2):
                n = f'{rep}_s{s}'
                if n in runs: v.append(np.mean([(runs[n][f].astype(bool)[solv[f]].mean() if screened else runs[n][f].astype(bool).mean()) for f in fams if group(f) == g]))
            cells.append(f'{np.mean(v):.3f} ±{np.std(v):.3f} ({len(v)})' if v else '-')
        print(f'| {lab} | ' + ' | '.join(cells) + ' |')
    for n in ('ref_gpm', 'ref_gpm_margin', 'orc_progress_clip', 'orc_margin_clip', 'orc_fb_b'):
        if n in runs:
            print(f'| {n} | ' + ' | '.join(f"{np.mean([(runs[n][f].astype(bool)[solv[f]].mean() if screened else runs[n][f].astype(bool).mean()) for f in fams if group(f) == g]):.3f}" for g in groups) + ' |')
print('\nknown-solvable fraction per group: ' + ', '.join(f"{g} {np.mean([solv[f].mean() for f in fams if group(f) == g]):.3f}" for g in groups))
