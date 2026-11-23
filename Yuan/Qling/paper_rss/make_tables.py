"""Table bodies and summary numbers of the RSS draft, from the per-task arrays aggregated by compose/transfer_matrix.py.
    python paper_rss/make_tables.py        (writes paper_rss/tab_single.tex, prints the numbers quoted in the text)
"""
import json, os, numpy as np
ROWS = dict(pen_plane=1, pen_sphere=1, pen_cylinder=1, pen_line=2, pen_planes=2, brush_plane=2, face_plane=3, brush_line=4)
d = json.load(open('compose/runs/transfer/std/matrix.json')); fams = d['fams']; tab = d['tables']['screened']


# Table I: one policy on all eight families.  Standard level: mean over the families with one to four rows and the worst family;
# hard level: the worst family.  Rows whose runs are missing are left out.
import bd_data, re
R = {lev: bd_data.load(lev) for lev in ('std', 'hard')}
have = lambda lev, g: any(re.sub(r'_s\d$', '', n) == g for n in R[lev][0])


def row(g):
    out = []
    for lev in ('std', 'hard'):
        v = bd_data.score(*R[lev], g.replace('LEV', lev))[0]
        out += [v[i].mean() for i in bd_data.GRP] + [v.min()] if lev == 'std' else [v.min()]
    return out


rows = [('Proposed, brush--line spec.', 'tr_LEV_brush_line'), ('Proposed, generalist', 'tr_LEV_gen3'),
        ('ATACOM, brush--line spec.', 'atacom_LEV_brush_line'), ('ATACOM, generalist', 'atacom_LEV_gen3'),
        ('End-to-end, generalist', 'e2e_LEV_gen3_tol20'), ('End-effector, generalist', 'task_LEV_gen3_tol20'), ('GPM (no learning)', 'ref_gpm')]
rows = [(lab, g) for lab, g in rows if all(have(lev, g.replace('LEV', lev)) for lev in ('std', 'hard'))]
V = np.array([row(g) for _, g in rows]); best = V.argmax(0); worst = V.argmin(0)
lines = []
for i, (lab, _) in enumerate(rows):
    cells = []
    for j in range(V.shape[1]):
        t = '%.3f' % V[i, j]
        cells.append('\\best{%s}' % t if i == best[j] else '\\worst{%s}' % t if i == worst[j] else t)
    lines.append(lab + ' & ' + ' & '.join(cells) + ' \\\\')
open('paper_rss/tab_single.tex', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))

# numbers quoted in the text
for lev in ('std', 'hard'):
    t = json.load(open(f'compose/runs/transfer/{lev}/matrix.json'))['tables']['screened']; tags = ['pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line', 'gen3']
    M = np.array([[t[r][j][0] for j in range(8)] for r in tags]); S = np.array([[t[r][j][1] for j in range(8)] for r in tags]); b = M.max(0)
    xs = np.array([ROWS[f] - ROWS[r] for r in tags[:5] for f in fams]); ys = (M[:5] / b).ravel()
    print(f'\n[{lev}] not tighter: mean {ys[xs <= 0].mean():.3f} min {ys[xs <= 0].min():.3f};  +1/+2/+3: ' + ' / '.join('%.3f' % ys[xs == g].mean() for g in (1, 2, 3)))
    print(f'  brush_line specialist relative: min {(M[4] / b).min():.3f};  pen_plane->brush_line {M[0, 7]:.3f}+-{S[0, 7]:.3f} (rel {M[0, 7] / b[7]:.3f}); brush_line spec {M[4, 7]:.3f}; gpm {t["ref_gpm"][7][0]:.3f}; gen3 {M[5, 7]:.3f}; face_plane spec on brush_line {M[3, 7]:.3f}')
    print('  gpm range %.3f-%.3f; min trained - gpm %.3f; specialists - gpm on own family: ' % (min(c[0] for c in t['ref_gpm']), max(c[0] for c in t['ref_gpm']), min(M[:, j].min() - t['ref_gpm'][j][0] for j in range(8)))
          + ' '.join('%.3f' % (M[i, fams.index(r)] - t['ref_gpm'][fams.index(r)][0]) for i, r in enumerate(tags[:5])))
    print('  largest seed std over the matrix: not tighter %.3f, tighter %.3f' % (S[:5].ravel()[xs <= 0].max(), S[:5].ravel()[xs > 0].max()), ' solvable %.2f-%.2f' % (min(d2 for d2 in json.load(open(f'compose/runs/transfer/{lev}/matrix.json'))['solvable'].values()), max(json.load(open(f'compose/runs/transfer/{lev}/matrix.json'))['solvable'].values())))
print('\nfine-tuning on brush_line (solvable tasks):', {k: (round(tab[k][7][0], 3), round(tab[k][7][1], 3)) for k in tab if k.startswith(('ft:', 'sc:'))})
print('pen_line vs pen_planes per policy:', {k: (round(tab[k][3][0], 3), round(tab[k][4][0], 3)) for k in ('pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line', 'gen3', 'e2e:gen3_tol20', 'atacom:gen3')})
print('ATACOM specialists to looser (min/max rel to own-interface best) and tighter:')
A = np.array([[tab['atacom:' + r][j][0] for j in range(8)] for r in ('pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line')])
xs = np.array([ROWS[f] - ROWS[r] for r in ('pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line') for f in fams]); a = A.ravel()
print('  looser (rows diff < 0): %.3f-%.3f mean %.3f;  tighter: %.3f-%.3f mean %.3f;  same: %.3f-%.3f' % (a[xs < 0].min(), a[xs < 0].max(), a[xs < 0].mean(), a[xs > 0].min(), a[xs > 0].max(), a[xs > 0].mean(), a[xs == 0].min(), a[xs == 0].max()))
Mp = np.array([[tab[r][j][0] for j in range(8)] for r in ('pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line')]).ravel()
print('  proposed looser: %.3f-%.3f mean %.3f;  tighter: %.3f-%.3f mean %.3f' % (Mp[xs < 0].min(), Mp[xs < 0].max(), Mp[xs < 0].mean(), Mp[xs > 0].min(), Mp[xs > 0].max(), Mp[xs > 0].mean()))
# mechanism probe, mean over seeds
for lev in ('std', 'hard'):
    acc = {}
    for sd in (0, 1, 2):
        for line in open(f'compose/runs/transfer/{lev}/mech_s{sd}.txt'):
            c = [x.strip() for x in line.strip().strip('|').split('|')]
            if len(c) >= 8 and c[0] == 'brush_line': acc.setdefault(c[1], []).append([float(x) for x in c[2:6]])
    print(f'mech {lev} brush_line (success, jl, keep, align):', {k: [round(float(x), 2) for x in np.mean(v, 0)] for k, v in acc.items()})
