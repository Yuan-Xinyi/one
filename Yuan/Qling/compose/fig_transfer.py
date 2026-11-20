"""Transfer-order figure from compose/runs/transfer/<diff>/matrix.json (run as a script: python compose/fig_transfer.py std hard)."""
import sys, json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'font.size': 9, 'axes.unicode_minus': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
NAME = dict(pen_plane='pen–plane', pen_sphere='pen–sphere', pen_cylinder='pen–cylinder', pen_line='pen–line', pen_planes='pen–two planes', brush_plane='brush–plane',
            face_plane='plate–plane', brush_line='brush–line', gen3='generalist (3)', ref_gpm='no learning (GPM)')
NULL = dict(pen_plane=6, pen_sphere=6, pen_cylinder=6, pen_line=5, pen_planes=5, brush_plane=5, face_plane=4, brush_line=3)
diffs = sys.argv[1:] or ['std']
fig, axs = plt.subplots(1, len(diffs) + 1, figsize=(5.6 * len(diffs) + 4.2, 3.9), gridspec_kw=dict(width_ratios=[1.35] * len(diffs) + [1]))
for ax, D in zip(axs, diffs):
    d = json.load(open(f'compose/runs/transfer/{D}/matrix.json')); fams = d['fams']; tab = d['tables']['screened']
    rows = ['pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line', 'gen3', 'ref_gpm']
    M = np.array([[tab[r][j][0] for j in range(len(fams))] for r in rows])
    best = np.nanmax(M[:6], 0); Rel = M / best
    im = ax.imshow(Rel, cmap='RdYlGn', vmin=0.2, vmax=1.0, aspect='auto')
    for i in range(len(rows)):
        for j in range(len(fams)):
            ax.text(j, i, '%.2f' % M[i, j], ha='center', va='center', fontsize=7.5, color='k')
    ax.set_xticks(range(len(fams))); ax.set_xticklabels(['%s\n(%d free)' % (NAME[f], NULL[f]) for f in fams], rotation=30, ha='right', fontsize=7.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(['%s%s' % (NAME[r], ' (%d free)' % NULL[r] if r in NULL else '') for r in rows], fontsize=8)
    ax.axhline(4.5, color='k', lw=0.8); ax.set_title(f'{D}: success on known-solvable tasks (colour: relative to the best trained policy)', fontsize=8.5)
    ax.set_xlabel('tested on'); ax.set_ylabel('trained on')
ax = axs[-1]
for D, mk in zip(diffs, ('o', 's')):
    d = json.load(open(f'compose/runs/transfer/{D}/matrix.json')); fams = d['fams']; tab = d['tables']['screened']; xs = []; ys = []
    best = [max(tab[t][j][0] for t in d['tags']) for j in range(len(fams))]
    for tag in d['tags'][:-1]:
        for j, f in enumerate(fams):
            xs.append(NULL[tag] - NULL[f]); ys.append(tab[tag][j][0] / best[j])
    ax.scatter(np.array(xs) + (0.06 if mk == 's' else -0.06), ys, marker=mk, s=22, alpha=0.75, label=D)
ax.axvline(0, color='k', lw=0.6); ax.axhline(1, color='k', lw=0.6, ls=':'); ax.set_xlabel('free directions in training − free directions at test\n(positive = deployed on a tighter constraint)'); ax.set_ylabel('success relative to the best trained policy'); ax.legend(frameon=False, fontsize=8)
ax.spines[['top', 'right']].set_visible(False); ax.set_title('transfer against the tightening', fontsize=8.5)
fig.tight_layout(); fig.savefig('reports/fig_ral/fig15_transfer.png'); print('wrote fig15_transfer.png')
