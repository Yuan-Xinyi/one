"""Figures of the RSS draft (paper_rss/figs/*.pdf).  Plain matplotlib; run from Yuan/Qling as a script:
    python paper_rss/make_figs.py
Sources: rendered frames (reports/fig_textbook/frames, paper_rss/work), compose/runs/transfer/std/matrix.json,
compose/runs/transfer/std/mech_s*.txt, compose/runs/h3/matrix.txt, compose/runs/case_brush_line_{A,B}.npz.
"""
import json, os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
import bd_data

OUT = 'paper_rss/figs'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7.5, 'axes.unicode_minus': False, 'mathtext.fontset': 'cm', 'savefig.dpi': 300, 'savefig.bbox': 'tight',
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})  # RSS accepts only Type-1 or TrueType fonts in the PDF
C = dict(blue='#2b5d9b', red='#b8433a', green='#3a8a4a', orange='#d9822b', grey='#777777', purple='#7a4fa0')
NAME = dict(pen_plane='pen–plane', pen_sphere='pen–sphere', pen_cylinder='pen–cylinder', pen_line='pen–line', pen_planes='pen–two planes', brush_plane='brush–plane',
            face_plane='plate–plane', brush_line='brush–line', gen3='generalist', ref_gpm='GPM (no learning)')
ROWS = dict(pen_plane=1, pen_sphere=1, pen_cylinder=1, pen_line=2, pen_planes=2, brush_plane=2, face_plane=3, brush_line=4)


def crop(path, box):
    return np.asarray(Image.open(path).convert('RGB').crop(box))


# ---------------------------------------------------------------- Fig. 1: the grammar on the robot
def fig_grammar():
    F = 'reports/fig_textbook/frames/'
    panels = [(F + 'brush_plane_mid.png', (330, 40, 1010, 640), '(a) brush on a plane', '2 tool points on 1 plane\n2 rows, 5 free directions'),
              (F + 'pen_planes_mid.png', (300, 60, 980, 660), '(b) pen on two planes', '1 tool point on 2 planes (= a line)\n2 rows, 5 free directions'),
              (F + 'face_plane_mid.png', (200, 60, 880, 660), '(c) plate on a plane', '3 tool points on 1 plane\n3 rows, 4 free directions'),
              (F + 'brush_line_mid.png', (180, 0, 860, 600), '(d) brush on a line', '2 tool points on 1 line\n4 rows, 3 free directions')]
    fig, axs = plt.subplots(2, 2, figsize=(3.45, 3.95))
    for ax, (p, box, t, s) in zip(axs.ravel(), panels):
        ax.imshow(crop(p, box)); ax.axis('off'); ax.set_title(t, fontsize=7.5, pad=2)
        ax.text(0.5, -0.03, s, transform=ax.transAxes, ha='center', va='top', fontsize=6.2, color='#222222', linespacing=1.15)
    fig.subplots_adjust(wspace=0.05, hspace=0.33, left=0.01, right=0.99, top=0.955, bottom=0.2)
    ax = fig.add_axes([0.06, 0.005, 0.88, 0.105]); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.annotate('', xy=(0.98, 0.72), xytext=(0.02, 0.72), arrowprops=dict(arrowstyle='-|>', color=C['red'], lw=1.2))
    ax.annotate('', xy=(0.02, 0.22), xytext=(0.98, 0.22), arrowprops=dict(arrowstyle='-|>', color=C['green'], lw=1.2))
    ax.text(0.5, 0.80, 'trained on fewer rows, deployed on more rows: loses with every row', ha='center', va='bottom', fontsize=6.5, color=C['red'])
    ax.text(0.5, 0.14, 'trained on more rows, deployed on fewer rows: keeps its success', ha='center', va='top', fontsize=6.5, color=C['green'])
    fig.savefig(f'{OUT}/fig_grammar.pdf'); plt.close(fig); print('fig_grammar')


# ---------------------------------------------------------------- Fig. 1: one composed constraint and its basic constraints
def fig_motivation():
    """Stills of compose/render_seam.py (episode compose/runs/demo_seam.npz: brush-line specialist, no retraining, one full turn), all from the
    camera and at the frame of the schematic figures (paper_rss/fig_seam_schematic.py)."""
    F = 'reports/fig_seam/'
    fig = plt.figure(figsize=(3.45, 2.42))
    ax = fig.add_axes([0.0, 0.17, 0.645, 0.70]); ax.imshow(crop(F + 'main.png', (40, 190, 1560, 1130))); ax.axis('off')
    ax.set_title('(a) one constraint: weld a branch\npipe onto a main pipe', fontsize=7.5, pad=2, linespacing=1.1)
    for xy, xt, lab in (((968, 614), (1110, 830), 'torch'), ((867, 501), (900, 70), 'branch pipe'), ((1208, 506), (1330, 190), 'main pipe')):   # pixels of the crop
        ax.annotate(lab, xy=xy, xytext=xt, xycoords='data', fontsize=6.5, ha='center', va='center', bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85),
                    arrowprops=dict(arrowstyle='-', color='#222222', lw=0.5, shrinkA=1, shrinkB=0))
    for y0, f, box, lab in ((0.575, 'tip.png', (500, 360, 1180, 836), 'torch tip on 2 cylinders\n(the seam): 2 rows'),
                            (0.165, 'back.png', (480, 300, 1220, 818), '2nd torch point on 2 enlarged\ncylinders (torch angle): 2 rows')):
        a2 = fig.add_axes([0.66, y0 + 0.09, 0.335, 0.25]); a2.imshow(crop(F + f, box)); a2.axis('off')
        a2.text(0.5, -0.04, lab, transform=a2.transAxes, ha='center', va='top', fontsize=6.0, color='#222222', linespacing=1.15)
    fig.text(0.828, 0.955, '(b) its basic constraints', ha='center', va='center', fontsize=7.5)
    fig.text(0.828, 0.548, '+', ha='center', va='center', fontsize=10)
    fig.text(0.5, 0.105, 'stacked: 4 rows; the seam is followed for one full turn', ha='center', va='center', fontsize=6.8)
    fig.text(0.5, 0.035, 'executed by a policy trained on brush–line only, without retraining', ha='center', va='center', fontsize=6.8, color=C['green'])
    fig.savefig(f'{OUT}/fig_motivation.pdf'); plt.close(fig); print('fig_motivation')


# ---------------------------------------------------------------- Fig. 2: transfer matrix
def fig_transfer():
    d = json.load(open('compose/runs/transfer/std/matrix.json')); fams = d['fams']; tab = d['tables']['screened']
    rows = ['pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line', 'gen3', 'ref_gpm']
    M = np.array([[tab[r][j][0] for j in range(len(fams))] for r in rows]); nseed = int(tab['pen_plane'][0][2])
    best = np.nanmax(M[:6], 0); Rel = M / best
    cmap = LinearSegmentedColormap.from_list('rg', ['#c9463d', '#f1c9a5', '#f7f3d0', '#9fd08b', '#5aa85a'])
    fig = plt.figure(figsize=(7.1, 2.25)); ax = fig.add_axes([0.105, 0.26, 0.52, 0.65])
    ax.imshow(Rel, cmap=cmap, vmin=0.0, vmax=1.0, aspect='auto')
    for i in range(len(rows)):
        for j in range(len(fams)):
            ax.text(j, i, '%.2f' % M[i, j], ha='center', va='center', fontsize=7, color='k')
    # staircase: cells at or below the training strength
    for i, r in enumerate(rows[:5]):
        for j, f in enumerate(fams):
            if ROWS[f] > ROWS[r]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec='k', lw=0.9, ls=(0, (2, 1.5))))
    ax.set_xticks(range(len(fams))); ax.set_xticklabels(['%s\n(%d)' % (NAME[f].replace('–', '–\n'), ROWS[f]) for f in fams], fontsize=6.3)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(['%s%s' % (NAME[r], ' (%d)' % ROWS[r] if r in ROWS else '') for r in rows], fontsize=6.8)
    ax.axhline(4.5, color='k', lw=0.7); ax.axhline(5.5, color='k', lw=0.7)
    ax.set_xlabel('tested on (rows)', labelpad=1); ax.set_ylabel('trained on (rows)', labelpad=2)
    ax.set_title('(a) success on the solvable tasks, standard level (dashed: more rows at test)', fontsize=7, pad=3)
    # (b) relative success against the change of strength, standard level (filled) and hard level (open)
    ax2 = fig.add_axes([0.72, 0.25, 0.27, 0.66]); rng = np.random.default_rng(0)
    levels = [('std', 'standard', 'o', -0.17, '-')]
    if os.path.exists('compose/runs/transfer/hard/matrix.json'):
        levels.append(('hard', 'hard', 'D', 0.17, (0, (2, 1.2))))
    for lev, lab, mk, off, ls in levels:
        tb = json.load(open(f'compose/runs/transfer/{lev}/matrix.json'))['tables']['screened']
        bl = np.nanmax(np.array([[tb[r][j][0] for j in range(len(fams))] for r in rows[:6]]), 0)
        xs = np.array([ROWS[f] - ROWS[tag] for tag in rows[:5] for f in fams]); ys = np.array([tb[tag][j][0] / bl[j] for tag in rows[:5] for j in range(len(fams))])
        cols = [C['green'] if x <= 0 else C['red'] for x in xs]
        ax2.scatter(xs + off + rng.uniform(-0.09, 0.09, len(xs)), ys, s=11, marker=mk, facecolors=(cols if lev == 'std' else 'none'), edgecolors=('k' if lev == 'std' else cols),
                    alpha=0.9, lw=(0.3 if lev == 'std' else 0.8), zorder=3, label=lab)
        for g in sorted(set(xs)):
            ax2.plot([g + off - 0.16, g + off + 0.16], [ys[xs == g].mean()] * 2, color='k', lw=1.1, ls=ls, zorder=4)
        print('  rel', lev, {int(g): (round(float(ys[xs == g].mean()), 3), round(float(ys[xs == g].min()), 3)) for g in sorted(set(xs))},
              'not tighter: mean %.3f min %.3f' % (ys[xs <= 0].mean(), ys[xs <= 0].min()),
              'gpm %.3f-%.3f' % (min(tb['ref_gpm'][j][0] for j in range(len(fams))), max(tb['ref_gpm'][j][0] for j in range(len(fams)))))
    ax2.axvline(0.5, color='k', lw=0.5, ls=':'); ax2.set_xlim(-3.6, 3.6); ax2.set_ylim(0, 1.06)
    ax2.set_xlabel('rows at test − rows in training', labelpad=1); ax2.set_ylabel('success relative to the best policy', labelpad=2)
    ax2.text(-3.4, 0.06, 'looser test\nconstraint', fontsize=6.3, color=C['green']); ax2.text(1.15, 0.34, 'tighter test\nconstraint', fontsize=6.3, color=C['red'])
    leg = ax2.legend(fontsize=6, frameon=False, loc='center left', bbox_to_anchor=(0.0, 0.5), handletextpad=0.1, borderpad=0.1, title='difficulty', title_fontsize=6)
    for h in leg.legend_handles:
        h.set_edgecolor('k'); h.set_facecolor('#888888' if h.get_label() == 'standard' else 'none')
    ax2.set_title('(b) transfer vs. change of strength', fontsize=7, pad=3); ax2.spines[['top', 'right']].set_visible(False)
    fig.savefig(f'{OUT}/fig_transfer.pdf'); plt.close(fig); print('fig_transfer', 'seeds', nseed)
    return M, best, fams, rows, nseed


# ---------------------------------------------------------------- Fig. 3: case study and mechanism
def read_mech(path, fam):
    """Mechanism probe of one test family, averaged over the seed files matching path (a '{s}' placeholder)."""
    acc = {}
    for sd in (0, 1, 2):
        f = path.format(s=sd)
        if not os.path.exists(f): continue
        for line in open(f):
            c = [x.strip() for x in line.strip().strip('|').split('|')]
            if len(c) >= 8 and c[0] == fam:
                acc.setdefault(c[1], []).append([float(c[2]), float(c[3]), float(c[4]), float(c[5])])
    return {k: dict(zip(('success', 'jl', 'keep', 'align'), np.mean(v, 0))) for k, v in acc.items()}


def read_h3(path, screened=True):
    """Rows of compose/runs/h3/matrix.txt -> {label: [A, C, D]} (means over seeds)."""
    out = {}; on = False
    for line in open(path):
        if line.startswith('known-solvable tasks only'): on = screened
        elif line.startswith('all tasks'): on = not screened
        elif line.startswith('known-solvable fraction'): on = False
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        if on and len(c) == 4 and c[1][:1].isdigit():
            out[c[0]] = [float(x.split()[0]) for x in c[1:]]
    return out


def fig_case():
    W = 'paper_rss/work/'; A = np.load('compose/runs/case_brush_line_A.npz'); B = np.load('compose/runs/case_brush_line_B.npz')
    fig = plt.figure(figsize=(7.1, 2.15))
    box = (360, 150, 1060, 690)
    for k, (img, d, title, col) in enumerate(((W + 'case_A_last.png', A, '(a) trained on pen–plane\n(1 row): joint limit', C['red']), (W + 'case_B_last.png', B, '(b) trained on brush–line\n(4 rows): completes', C['green']))):
        ax = fig.add_axes([0.005 + 0.2 * k, 0.42, 0.195, 0.47]); ax.imshow(crop(img, box)); ax.axis('off'); ax.set_title(title, fontsize=6.6, pad=2, color=col)
        ax = fig.add_axes([0.035 + 0.2 * k, 0.13, 0.155, 0.25]); qn = d['qn']; pr = np.concatenate([[0.0], np.clip(d['progress'], 0, 1.02)])[:len(qn)]
        crit = int(np.argmax(np.abs(qn[-1] - 0.5)))
        for j in range(qn.shape[1]):
            ax.plot(pr, qn[:, j], color=(C['red'] if (j == crit and k == 0) else '#9a9a9a'), lw=(1.3 if (j == crit and k == 0) else 0.6))
        ax.axhline(0, color='k', lw=0.5, ls='--'); ax.axhline(1, color='k', lw=0.5, ls='--'); ax.set_xlim(0, 1.03); ax.set_ylim(-0.06, 1.06)
        ax.set_xlabel('progress along the line', labelpad=0.5, fontsize=6.3); ax.tick_params(labelsize=5.8, length=2, pad=1)
        if k == 0:
            ax.set_ylabel('norm. joint pos.', labelpad=1, fontsize=6.3); ax.text(pr[-1] - 0.02, 0.86 if qn[-1, crit] > 0.5 else 0.08, 'J%d' % (crit + 1), color=C['red'], fontsize=6.3, ha='right')
        else:
            ax.set_yticklabels([])
        ax.spines[['top', 'right']].set_visible(False)
    # (c) outcomes on brush-line by training constraint
    m = read_mech('compose/runs/transfer/std/mech_s{s}.txt', 'brush_line'); tags = ['pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line']
    ax = fig.add_axes([0.475, 0.2, 0.25, 0.68]); x = np.arange(len(tags) + 1)
    succ = [m[t]['success'] for t in tags] + [0.601]; jl = [m[t]['jl'] for t in tags] + [0.178]; rest = [1 - a - b for a, b in zip(succ, jl)]
    ax.bar(x, succ, 0.62, color=C['green'], label='completes'); ax.bar(x, jl, 0.62, bottom=succ, color=C['red'], label='joint limit'); ax.bar(x, rest, 0.62, bottom=np.add(succ, jl), color='#c8c8c8', label='stalls / other')
    ax.set_xticks(x); ax.set_xticklabels(['%s\n(%d)' % (NAME[t].replace('–', '–\n'), ROWS[t]) for t in tags] + ['GPM\n(no\nlearning)'], fontsize=5.8)
    ax.set_ylabel('fraction of brush–line tasks', labelpad=1.5); ax.set_ylim(0, 1); ax.legend(fontsize=5.8, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 0.985), ncol=3, columnspacing=0.8, handlelength=1.0, borderpad=0.1)
    ax.set_title('(c) outcome on brush–line by training constraint', fontsize=7, pad=13); ax.spines[['top', 'right']].set_visible(False); ax.set_xlabel('trained on (rows)', labelpad=1)
    # (d) alignment of the executed direction with the progress direction
    ax = fig.add_axes([0.8, 0.2, 0.19, 0.68])
    for fam, mk, col in (('brush_line', 'o', C['blue']), ('face_plane', 's', C['orange'])):
        mm = read_mech('compose/runs/transfer/std/mech_s{s}.txt', fam)
        tt = [t for t in tags if t in mm]
        ax.scatter([mm[t]['align'] for t in tt], [mm[t]['success'] for t in tt], s=20, marker=mk, color=col, ec='k', lw=0.3, zorder=3, label='tested on ' + NAME[fam])
        for t in tt:
            ax.annotate('%d' % ROWS[t], (mm[t]['align'], mm[t]['success']), xytext=(3, 2), textcoords='offset points', fontsize=5.8)
    ax.set_xlabel('alignment of the executed direction\nwith the progress direction', labelpad=1); ax.set_ylabel('success rate', labelpad=1.5); ax.set_xlim(0.15, 0.8); ax.set_ylim(0, 0.98); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.legend(fontsize=5.6, frameon=False, loc='upper left', borderpad=0.1, handletextpad=0.2); ax.set_title('(d) success vs. alignment', fontsize=7, pad=3); ax.spines[['top', 'right']].set_visible(False)
    ax.text(0.79, 0.03, 'labels: rows\nin training', fontsize=5.6, ha='right', color='#444444')
    fig.savefig(f'{OUT}/fig_case.pdf'); plt.close(fig); print('fig_case')


# ---------------------------------------------------------------- Fig. 4: invariance and inequality channels
def read_curve(name, every):
    """Success rate in the periodic evaluation of a training log; evaluation k is logged after the first update at which the step count reaches k * every."""
    upd = 4096 * 32
    v = [float(l.split('success=')[1].split()[0]) for l in open(f'compose/runs/{name}.log') if l.startswith('[eval]')]
    return np.array([int(np.ceil(k * every / upd)) * upd for k in range(1, len(v) + 1)]), np.array(v)


def learning_curve(tag, seeds=(0, 1, 2)):
    """Mean over seeds: evaluation after every update in the short runs (lc_*), every 4e6 steps in the main runs afterwards."""
    fine = [read_curve(f'lc_{tag}_s{s}', 4096 * 32) for s in seeds]; n = min(len(v) for _, v in fine)
    coarse = [read_curve(f'{tag}_s{s}', 4000000) for s in seeds]; m = min(len(v) for _, v in coarse)
    xf, yf = fine[0][0][:n], np.mean([v[:n] for _, v in fine], 0); xc, yc = coarse[0][0][:m], np.mean([v[:m] for _, v in coarse], 0)
    keep = xc > xf[-1]
    return np.concatenate([xf, xc[keep]]), np.concatenate([yf, yc[keep]])


def fig_inv(M, best, fams, rows):
    tab = json.load(open('compose/runs/transfer/std/matrix.json'))['tables']['screened']
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.75), gridspec_kw=dict(width_ratios=[1.2, 1.05, 1.1, 1.15]))
    # (a) success during training of the generalist under the four action interfaces
    ax = axs[0]
    for tag, lab, c, ls in (('tr_std_gen3', 'proposed', C['blue'], '-'), ('atacom_std_gen3', 'ATACOM mapping', C['purple'], (0, (3, 2))),
                            ('e2e_std_gen3_tol20', 'end-to-end, 20 mm', C['orange'], '-'), ('e2e_std_gen3_tol3', 'end-to-end, 3 mm', C['red'], '-'),
                            ('task_std_gen3_tol20', 'end-effector, 20 mm', C['green'], '-')):
        x, y = learning_curve(tag); ax.plot(x, y, color=c, ls=ls, lw=1.1, label=lab)
        print('  inv (a) %-20s first %.3f (%.2e steps)  at 1e6 %.3f  at 4e6 %.3f  last %.3f (%.2e steps)' % (tag, y[0], x[0], y[np.searchsorted(x, 1e6)], y[np.searchsorted(x, 4e6)], y[-1], x[-1]))
    ax.set_xscale('log'); ax.set_xlim(1e5, 4e7); ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.5, 1.0]); ax.set_xlabel('training steps', labelpad=0.5, fontsize=6.5); ax.set_ylabel('success rate', labelpad=1, fontsize=6.5)
    ax.legend(fontsize=5.8, frameon=False, loc='lower center', bbox_to_anchor=(0.45, -0.93), ncol=2, columnspacing=0.8, handlelength=1.4); ax.set_title('(a) success during training', fontsize=7, pad=3); ax.spines[['top', 'right']].set_visible(False)
    # (b) the same line written natively and as two planes: proposed interface vs end-to-end policy
    # and the two ablations (projected action with the raw rows observed, end-to-end action with the projector observed)
    ax = axs[1]; jl, jp = fams.index('pen_line'), fams.index('pen_planes'); w = 0.34
    runs, solv = bd_data.load('std'); sc = lambda g: bd_data.score(runs, solv, g)[0]
    vals = [(tab['gen3'][jl][0], tab['gen3'][jp][0])] + [(sc(g)[jl], sc(g)[jp]) for g in ('rowobs_std_gen3', 'e2e_std_gen3_tol20', 'e2ep_std_gen3_tol20')]
    for k, (v1, v2) in enumerate(vals):
        ax.bar(k - w / 2, v1, w, color=C['blue'], label='written as a line' if k == 0 else None); ax.bar(k + w / 2, v2, w, color='#9fb7d6', label='written as two planes' if k == 0 else None)
        if abs(v1 - v2) < 0.05: ax.text(k, max(v1, v2) + 0.02, '%.2f' % v1, ha='center', fontsize=5.6)  # one label when the two bars agree
        else: ax.text(k - w / 2, v1 + 0.02, '%.2f' % v1, ha='center', fontsize=5.6); ax.text(k + w / 2, v2 + 0.02, '%.2f' % v2, ha='center', fontsize=5.6)
    ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(['$P$', 'rows', 'rows', '$P$'], fontsize=6); ax.set_ylim(0, 1.13); ax.set_yticks([0, 0.5, 1.0])
    for xc, lab in ((0.5, 'projected\naction'), (2.5, 'end-to-end\naction')): ax.text(xc, -0.2, lab, ha='center', va='top', fontsize=6, linespacing=0.95, transform=ax.get_xaxis_transform())
    ax.plot([1.5, 1.5], [0, 1.1], color='#bbbbbb', lw=0.5, ls=':')
    ax.legend(fontsize=5.8, frameon=False, loc='lower center', bbox_to_anchor=(0.45, -0.93), ncol=1, handlelength=1.0); ax.set_title('(b) one line, two forms', fontsize=7, pad=3); ax.spines[['top', 'right']].set_visible(False)
    print('  inv (b)', [tuple(round(x, 3) for x in v) for v in vals])
    ax = axs[2]; unseen = ['pen_sphere', 'pen_cylinder', 'pen_planes', 'brush_plane']; x = np.arange(len(unseen)); w = 0.26
    gi = rows.index('gen3'); ri = rows.index('ref_gpm'); col = [fams.index(f) for f in unseen]
    ax.bar(x - w, [best[j] for j in col], w, color='#b9b9b9', label='best specialist'); ax.bar(x, [M[gi, j] for j in col], w, color=C['blue'], label='generalist')
    ax.bar(x + w, [M[ri, j] for j in col], w, color='#e6c9a1', label='GPM')
    ax.set_xticks(x); ax.set_xticklabels([NAME[f].replace('–', '–\n').replace('two planes', 'two\nplanes') for f in unseen], fontsize=5.6); ax.set_ylim(0.9, 1.0); ax.set_yticks([0.9, 0.95, 1.0])
    ax.legend(fontsize=5.8, frameon=False, loc='lower center', bbox_to_anchor=(0.4, -0.93), ncol=2, columnspacing=0.8, handlelength=1.0); ax.set_title('(c) unseen families', fontsize=7, pad=3); ax.spines[['top', 'right']].set_visible(False)
    print('  inv (c) best/gen/gpm', [(round(best[j], 3), round(M[gi, j], 3), round(M[ri, j], 3)) for j in col])
    ax = axs[3]; groups = ['training\nfamilies', '3–4 channels\ncomposed', 'unseen\ntypes']; h3 = read_h3('compose/runs/h3/matrix.txt')
    data = [('soft-minimum slot', h3['policy, soft-minimum channels'], C['blue']), ('one slot per type', h3['policy, one slot per type'], '#9fb7d6'),
            ('GPM + margin', h3['ref_gpm_margin'], '#e6c9a1'), ('GPM', h3['ref_gpm'], '#b9b9b9')]
    x = np.arange(3); w = 0.2
    for i, (lab, v, c) in enumerate(data):
        ax.bar(x + (i - 1.5) * w, v, w, color=c, label=lab); print('  inv (d)', lab, v)
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=5.8); ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.5, 1.0])
    ax.legend(fontsize=5.8, frameon=False, loc='lower center', bbox_to_anchor=(0.45, -0.93), ncol=2, columnspacing=0.8, handlelength=1.0); ax.set_title('(d) inequality constraints', fontsize=7, pad=3); ax.spines[['top', 'right']].set_visible(False)
    for ax in axs: ax.tick_params(length=2, pad=1.5); ax.tick_params(axis='y', labelsize=6)
    axs[0].tick_params(axis='x', labelsize=6)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.9, bottom=0.4, wspace=0.3); fig.savefig(f'{OUT}/fig_inv.pdf'); plt.close(fig); print('fig_inv')


if __name__ == '__main__':
    import sys
    if 'motivation' in sys.argv:
        fig_motivation(); sys.exit()
    fig_grammar(); fig_motivation(); M, best, fams, rows, nseed = fig_transfer(); fig_inv(M, best, fams, rows)
