"""Figures of the extended abstract in the lab's house style (doc-maker/scripts/figstyle.py): made at the exact size of a HALF or
FULL slide, every text item 18 pt in one typeface, every line 1.5 pt, text typeset by LaTeX.  Run from this folder:
    python make_figs.py [overview] [method] [results]          # -> ../imgs/overview_half.png, method_full.png, results_half.png
HALF figures go into one column of the paper, the FULL figure across both (the 18 pt text prints at about 10 pt).
Sources: ../imgs/fig_data.npz (python figdata.py), ../imgs/render_overview.png (render_overview.py), the stored results of the
formal runs under Yuan/Qling/augment/runs.  Nothing is run here.
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); QLING = os.path.abspath(os.path.join(HERE, '..', '..')); IMGS = os.path.join(HERE, '..', 'imgs'); RUNS = os.path.join(QLING, 'augment', 'runs')
sys.path.insert(0, QLING); sys.path.insert(0, os.environ.get('SKILL_SCRIPTS', '/home/lqin/ext/wan_skills/doc-maker/scripts'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Wedge, Rectangle
import figstyle

BLUE, ORANGE, INK, INK2, GRID, REACH, FOOT, TEAL = '#2a78d6', '#eb6834', '#1f1f1d', '#6b6b66', '#e3e3de', '#ecece7', '#9cc2ec', '#1b9e77'
RAMP = LinearSegmentedColormap.from_list('ramp', ['#dce9f8', '#9cc2ec', '#5a98dd', '#2a78d6', '#174a8c']); LW = figstyle.LINE_PT


def new(layout):
    figstyle.apply_matplotlib(); return plt.figure(figsize=figstyle.size_in(layout))


def ring(z):
    b = np.nonzero(z['has'].any(1))[0]; return b[0] * float(z['HR']), (b[-1] + 1) * float(z['HR'])


def top(ax, lim):
    """Empty top view: x of the robot upwards, y to the left."""
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def xy(P):
    return -P[:, 1], P[:, 0]


def skeleton(ax, j, col=INK2, z=6):
    ax.plot(-j[:, 1], j[:, 0], color=col, marker='o', ms=4.5, mfc='white', mec=col, zorder=z)


def overview():
    z = np.load(os.path.join(IMGS, 'fig_data.npz'), allow_pickle=True); r0, r1 = ring(z); im = plt.imread(os.path.join(IMGS, 'render_overview.png')); h, w = im.shape[:2]
    fig = new('half'); W, H = figstyle.size_in('half'); fr = (h / w) * W / H; ax = fig.add_axes([0.0, 1.0 - fr, 1.0, fr]); ax.imshow(im); ax.axis('off')
    def note(txt, xy_, xt, ha='left', col=INK):
        ax.annotate(txt, xy=xy_, xytext=xt, color=col, ha=ha, va='center', arrowprops=dict(arrowstyle='-', color=INK2, lw=LW, shrinkA=2, shrinkB=3))
    note('demonstration (7 cm)', (742, 590), (770, 700)); note('request, 56 cm', (884, 505), (1255, 590), ha='right', col=BLUE); note('selected start', (500, 330), (30, 120)); note('end of path', (850, 380), (960, 190), col=INK2)
    lab = [(1, 'moved left', 'verified, %.1f ms' % (1e3 * float(z['t1']))), (2, 'rotated', 'verified, %.1f ms' % (1e3 * float(z['t2']))), (3, 'moved outward', 'none, %.1f ms' % (1e3 * float(z['t3'])))]
    for n, (k, t1, t2) in enumerate(lab):
        a = fig.add_axes([0.01 + 0.33 * n, 0.0, 0.32, 0.27]); top(a, (-0.64, 0.64, -0.14, 0.90)); a.add_patch(Wedge((0, 0), r1, 0, 360, width=r1 - r0, color=REACH, lw=0, zorder=0)); a.add_patch(Circle((0, 0), 0.055, color=INK, zorder=3))
        P = z[f'P{k}']; ok = f'Q{k}' in z.files; col = BLUE if ok else ORANGE; a.plot(*xy(z['P0']), color=INK, zorder=4); a.plot(*xy(P), color=col, ls='-' if ok else (0, (2.2, 1.4)), zorder=5, solid_capstyle='round')
        if ok:
            skeleton(a, z[f'arm{k}'][0])
        a.plot(-P[0, 1], P[0, 0], 'o', ms=7, mfc=col, mec='white', zorder=7)
        a.text(0.5, 1.26, t1, transform=a.transAxes, ha='center', va='bottom', color=INK); a.text(0.5, 1.04, t2, transform=a.transAxes, ha='center', va='bottom', color=INK2 if ok else ORANGE)
    print('overview', figstyle.save(fig, os.path.join(IMGS, 'overview_half.png'))); plt.close(fig)


def method():
    z = np.load(os.path.join(IMGS, 'fig_data.npz'), allow_pickle=True); r0, r1 = ring(z); HR, HS, x0, y0 = float(z['HR']), float(z['HS']), float(z['x0']), float(z['y0']); has = z['has']; reached = z['reached']; margin = z['margin']
    fig = new('full'); W, H = figstyle.size_in('full'); lim = (-0.66, 0.66, -0.36, 0.96); pw = 0.3195; ph = pw * W / H; pb = 0.185; xs = x0 + HS * (np.arange(reached.shape[1]) + 0.5); ys = y0 + HS * (np.arange(reached.shape[2]) + 0.5)
    def panel(n, title):
        a = fig.add_axes([0.008 + 0.334 * n, pb, pw, ph]); top(a, lim); a.text(0.0, 1.02, title, transform=a.transAxes, color=INK, va='bottom'); s = fig.add_axes([0.008 + 0.334 * n, 0.02, pw, pb - 0.05]); s.set_xlim(0, 1); s.set_ylim(0, 1); s.axis('off'); return a, s
    # (a) existence table: number of configuration classes with a legal configuration at each radius
    a, s = panel(0, '(a) Existence table'); cnt = has.sum(1); cm = {1: '#dce9f8', 2: '#a9cbef', 3: '#6ba3e2', 4: '#2a78d6'}; b0 = 0
    for b in range(1, len(cnt) + 1):
        if b == len(cnt) or cnt[b] != cnt[b0]:
            if cnt[b0]:
                a.add_patch(Wedge((0, 0), b * HR, 0, 360, width=(b - b0) * HR, facecolor=cm[int(cnt[b0])], edgecolor='none', lw=0, zorder=1))
            b0 = b
    a.add_patch(Circle((0, 0), 0.055, color=INK, zorder=3)); box = dict(boxstyle='round,pad=0.2', fc='white', ec='none')
    for r, t, xt, ang in ((r0, '%.2f m' % r0, (-0.63, -0.27), 2.3), (r1, '%.2f m' % r1, (-0.63, 0.88), 0.62)):
        a.annotate(t, xy=(-r * np.sin(ang), r * np.cos(ang)), xytext=xt, color=INK, va='center', zorder=9, bbox=box, arrowprops=dict(arrowstyle='-', color=INK, lw=LW, shrinkB=1))
    present = sorted(set(int(c) for c in cnt if c)); s.text(0.0, 0.5, 'classes present', color=INK, va='center')
    for n, c in enumerate(present):
        s.add_patch(Rectangle((0.50 + 0.15 * n, 0.22), 0.07, 0.56, facecolor=cm[c], edgecolor='none')); s.text(0.585 + 0.15 * n, 0.5, '%d' % c, color=INK, va='center')
    # (b) one configuration family: its region with the stored margin, and its configurations at five cells
    b, s = panel(1, '(b) Configuration family'); f = int(z['fam2'][0]); m = np.where(reached[f], margin[f], np.nan); b.add_patch(Wedge((0, 0), r1, 0, 360, width=r1 - r0, color=REACH, lw=0, zorder=0))
    b.pcolormesh(-np.concatenate([ys - HS / 2, [ys[-1] + HS / 2]]), np.concatenate([xs - HS / 2, [xs[-1] + HS / 2]]), np.ma.masked_invalid(m), cmap=RAMP, vmin=0.0, vmax=1.0, zorder=1, rasterized=True)
    for j in z['fam_arms'][[1, 2, 3, 4, 5]]:
        skeleton(b, j, col=INK); b.plot(-j[-1, 1], j[-1, 0], 'o', ms=7, mfc=INK, mec='white', zorder=7)
    b.add_patch(Circle((0, 0), 0.055, color=INK, zorder=8)); s.text(0.0, 0.5, 'margin', color=INK, va='center'); s.text(0.27, 0.5, '0', color=INK, va='center'); s.text(0.84, 0.5, '1', color=INK, va='center')
    for n in range(40):
        s.add_patch(Rectangle((0.33 + 0.012 * n, 0.22), 0.0125, 0.56, facecolor=RAMP(n / 39), edgecolor='none'))
    # (c) query: footprint of a request and its start; a request with no solution
    c, s = panel(2, '(c) Query'); c.add_patch(Wedge((0, 0), r1, 0, 360, width=r1 - r0, color=REACH, lw=0, zorder=0)); k = 2; cells = z[f'cells{k}']; mv = margin[f][cells[:, 0], cells[:, 1]]
    for (i, j) in cells:
        c.add_patch(Rectangle((-(y0 + HS * (j + 1)), x0 + HS * i), HS, HS, facecolor=FOOT, edgecolor='none', zorder=2))
    P = z[f'P{k}']; c.plot(*xy(P), color=BLUE, zorder=5); skeleton(c, z[f'arm{k}'][0]); c.plot(-P[0, 1], P[0, 0], 'o', ms=8, mfc=BLUE, mec='white', zorder=7)
    Pn = z['P3']; rb = np.hypot(Pn[:, 0], Pn[:, 1]); bad = np.nonzero(rb >= r1)[0]; c.plot(*xy(Pn), color=ORANGE, ls=(0, (2.2, 1.4)), zorder=5); c.plot(-Pn[bad, 1], Pn[bad, 0], color=ORANGE, lw=3 * LW, zorder=5, solid_capstyle='butt')
    c.add_patch(Circle((0, 0), 0.055, color=INK, zorder=8)); c.annotate('start', xy=(-P[0, 1], P[0, 0]), xytext=(0.64, 0.12), color=INK, ha='right', va='center', arrowprops=dict(arrowstyle='-', color=INK2, lw=LW, shrinkB=4))
    kb = int(bad[len(bad) // 2]); c.annotate('no solution', xy=(-Pn[kb, 1], Pn[kb, 0]), xytext=(0.64, 0.70), color=ORANGE, ha='right', va='center', arrowprops=dict(arrowstyle='-', color=ORANGE, lw=LW, shrinkB=3))
    s.add_patch(Rectangle((0.0, 0.22), 0.07, 0.56, facecolor=FOOT, edgecolor='none')); s.text(0.095, 0.5, 'footprint', color=INK, va='center')
    print('method', figstyle.save(fig, os.path.join(IMGS, 'method_full.png')), '| family', f, 'smallest margin over the footprint %.2f' % float(mv.min()), '| classes present', present); plt.close(fig)


def results():
    import importlib
    os.environ['AUG_SET'] = 'e1'
    from augment import e1_stats as ES
    importlib.reload(ES); rq, known, src, cl, grp, M, zz = ES.load(); keys = list(M); tr = np.load(os.path.join(RUNS, 'e1', 'trial.npz')); a = np.array([r.a for r in rq]); scales = sorted(set(a))
    mg = np.load(os.path.join(RUNS, 'mg_official', 'e1_judged.npz'))['valid3']; cp = np.load(os.path.join(RUNS, 'e1', 'cpgen_kp.npz'))['valid']          # official MimicGen (simulation) and CP-Gen (per-step optimisation) on the same requests
    series = [('proposed', M[keys[1]][0], BLUE, 'D'), ('demonstrated posture', tr['src_valid'].astype(bool), INK2, 'o'), ('MimicGen', mg, TEAL, '^'), ('CP-Gen', cp, ORANGE, 's')]
    fig, (ax, bx) = figstyle.figure('half', nrows=2)
    for nm, v, col, mk in series:
        y = [100 * (v & known)[a == s].sum() / known[a == s].sum() for s in scales]; ax.plot(range(len(scales)), y, color=col, marker=mk, ms=7, mfc=col, mec='white', label=nm, zorder=3 if col == BLUE else 2, clip_on=False); print(nm, [round(t, 1) for t in y], int((v & known).sum()))
    ax.set_xticks(range(len(scales))); ax.set_xticklabels(['%g' % (100 * s * 0.07) for s in scales]); ax.set_ylim(0, 104); ax.set_yticks([0, 50, 100]); ax.set_xlabel('diameter of the path (cm)'); ax.set_ylabel(r'completed (\%)'); ax.legend(loc='lower left', frameon=False, handlelength=1.2, borderaxespad=0.2, labelspacing=0.2)
    e = json.load(open(os.path.join(RUNS, 'e1b', 'e4.json'))); kn = json.load(open(os.path.join(RUNS, 'e1b', 'stats_v3.json')))['known']
    for names, lab, col, mk in (([('try1', 1), ('try8', 8), ('try32', 32), ('try128', 128)], 'sequential trying', ORANGE, 's'), ([('full1', 1), ('k2', 2), ('k4', 4), ('full8', 8)], 'proposed', BLUE, 'D')):
        x = [1e3 * e[n]['t_sum'] / 3600 for n, _ in names]; y = [100 * e[n]['valid'] / kn for n, _ in names]; bx.plot(x, y, color=col, marker=mk, ms=7, mfc=col, mec='white', clip_on=False); print(lab, [(round(u, 2), round(v, 2)) for u, v in zip(x, y)])
        if col == ORANGE:
            for (n, K), u, v in zip(names, x, y):
                bx.annotate('%d' % K, (u, v), xytext={1: (9, 0), 8: (-9, 3)}.get(K, (0, -17)), textcoords='offset points', color=col, va='center', ha={1: 'left', 8: 'right'}.get(K, 'center'))
    bx.set_xscale('log'); bx.set_xlim(2.6, 75); bx.set_xticks([3, 10, 30]); bx.set_xticklabels(['3', '10', '30']); bx.minorticks_off(); bx.set_ylim(86, 100.6); bx.set_yticks([90, 95, 100]); bx.set_xlabel('time per request (ms)'); bx.set_ylabel(r'completed (\%)')
    bx.text(3.0, 96.0, 'proposed', color=BLUE, va='center'); bx.text(15.5, 90.4, 'sequential trying', color=ORANGE, va='center')
    for x_, t in ((ax, '(a)'), (bx, '(b)')):
        x_.grid(axis='y', color=GRID); x_.set_axisbelow(True); x_.text(0.985, 0.50 if t == '(a)' else 0.06, t, transform=x_.transAxes, ha='right', va='bottom', color=INK)
        for s in ('top', 'right'):
            x_.spines[s].set_visible(False)
    print('results', figstyle.save(fig, os.path.join(IMGS, 'results_half.png'))); plt.close(fig)


if __name__ == '__main__':
    for w in (sys.argv[1:] or ['overview', 'method', 'results']):
        dict(overview=overview, method=method, results=results)[w]()
