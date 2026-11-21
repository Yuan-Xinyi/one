"""Transfer-order matrix from the per-task arrays written by compose/transfer_eval.sh.
Rows: training constraint (specialists ordered by the number of constraint rows, then the generalist and the
untrained references); columns: test families ordered by rows.  Reported raw and on the known-solvable tasks
(tasks completed by at least one controller, including the diagnostic oracle runs); mean and spread over seeds.
    python compose/transfer_matrix.py std   (plain numpy; writes compose/runs/transfer/<diff>/matrix.json)
"""
import sys, glob, os, json, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'std'; DIR = f'compose/runs/transfer/{D}'
ROWS = dict(pen_plane=1, pen_sphere=1, pen_cylinder=1, pen_line=2, pen_planes=2, brush_plane=2, face_plane=3, brush_line=4)
FAMS = list(ROWS); TAGS = ['pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line', 'gen3']
runs = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(f'{DIR}/*.npz'))}
if not runs: sys.exit('no arrays in ' + DIR)
# union of the controllers evaluated under the task's own criterion: runs with a relaxed residual tolerance (e2e tol20) do not
# prove a task solvable, and the fine-tuning runs only hold two families
solv = {f: np.any(np.stack([r[f].astype(bool) for n, r in runs.items() if f in r.files and 'tol20' not in n]), 0) for f in FAMS}
print(f'[{D}] controllers {len(runs)}; known-solvable fraction per family: ' + ', '.join(f'{f} {solv[f].mean():.3f}' for f in FAMS))


def cell(names, f, screened):
    v = [(runs[n][f].astype(bool)[solv[f]].mean() if screened else runs[n][f].astype(bool).mean()) for n in names if n in runs and f in runs[n].files]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (float('nan'), 0.0, 0)


out = {}
for screened in (False, True):
    print(('\nknown-solvable tasks only' if screened else '\nall tasks') + ' (mean over seeds, +- std; n seeds)')
    print('| trained on (rows) | ' + ' | '.join(f'{f} ({ROWS[f]})' for f in FAMS) + ' |'); print('|---' * (len(FAMS) + 1) + '|')
    table = {}
    for tag in TAGS:
        names = [f'tr_{D}_{tag}_s{s}' for s in (0, 1, 2)]; row = [cell(names, f, screened) for f in FAMS]; table[tag] = row
        print(f'| {tag} ({ROWS.get(tag, "1-3")}) | ' + ' | '.join(f'{m:.3f} ±{s:.3f} ({k})' for m, s, k in row) + ' |')
    for pre, lab in (('atacom', 'ATACOM mapping'), ('atacompub', 'ATACOM mapping, no Newton'), ('e2e', 'end-to-end'), ('ft', 'fine-tuned from pen_plane'), ('sc', 'from scratch')):
        for tag in TAGS + ['gen3_tol3', 'gen3_tol20', 'brush_line_2M', 'brush_line_8M']:
            names = [f'{pre}_{D}_{tag}_s{s}' for s in (0, 1, 2)]
            if not any(n in runs for n in names): continue
            row = [cell(names, f, screened) for f in FAMS]; table[f'{pre}:{tag}'] = row
            print(f'| {lab}: {tag} | ' + ' | '.join(f'{m:.3f} ±{s:.3f} ({k})' for m, s, k in row) + ' |')
    for ref in ('ref_gpm', 'ref_gpm_margin', 'orc_progress', 'orc_margin'):
        row = [cell([ref], f, screened) for f in FAMS]; table[ref] = row
        print(f'| {ref} | ' + ' | '.join(f'{m:.3f}' for m, s, k in row) + ' |')
    out['screened' if screened else 'raw'] = table
# loss against the strength gap: score of a specialist on a test family relative to the best specialist/generalist on that family
tab = out['screened']; gaps = {}
for tag in TAGS[:-1]:
    for j, f in enumerate(FAMS):
        best = max(tab[t][j][0] for t in TAGS if not np.isnan(tab[t][j][0])) if any(not np.isnan(tab[t][j][0]) for t in TAGS) else float('nan')
        if np.isnan(tab[tag][j][0]) or not best > 0: continue
        gaps.setdefault(ROWS[f] - ROWS[tag], []).append(tab[tag][j][0] / best)
print('\nrelative score (vs best trained policy on that family) by strength gap = rows(test) - rows(train):')
for g in sorted(gaps): print(f'  gap {g:+d}: mean {np.mean(gaps[g]):.3f}  min {np.min(gaps[g]):.3f}  ({len(gaps[g])} cells)')
json.dump(dict(fams=FAMS, rows=ROWS, tags=TAGS, tables=out, solvable={f: float(solv[f].mean()) for f in FAMS}, gaps={str(k): v for k, v in gaps.items()}), open(f'{DIR}/matrix.json', 'w'), indent=1)
