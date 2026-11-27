"""Figures of the extended abstract (paper_rss_aug/figs/*.pdf).  Run from Yuan/Qling:
    python -m paper_rss_aug.make_figs [overview] [method] [results]
Sources: figs/fig_data.npz (python -m paper_rss_aug.figdata), figs/render_x8_rot.png (paper_rss_aug.render_teaser), numbers.json
(python -m paper_rss_aug.paper_numbers), the stored results of the formal runs under augment/runs.  Nothing is run here.
Fonts are embedded as TrueType (RSS accepts Type-1 and embedded TrueType only).
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Circle, Wedge, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'figs'); RUNS = os.path.join(HERE, '..', 'augment', 'runs')
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 7.5, 'axes.unicode_minus': False, 'mathtext.fontset': 'stix', 'savefig.dpi': 400, 'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
BLUE, ORANGE, GREEN, INK, INK2, GRID, REACH = '#2a78d6', '#eb6834', '#1baf7a', '#1f1f1d', '#6b6b66', '#e3e3de', '#ecece7'
RAMP = LinearSegmentedColormap.from_list('ramp', ['#dce9f8', '#9cc2ec', '#5a98dd', '#2a78d6', '#174a8c'])


def top(ax, z, r0, r1, lim=(-0.64, 0.64, -0.17, 0.90)):
    """Empty top view: x of the robot upwards, y to the left; ring of the radii with a legal configuration, base."""
    ax.add_patch(Wedge((0, 0), r1, 0, 360, width=r1 - r0, color=REACH, lw=0, zorder=0)); ax.add_patch(Circle((0, 0), 0.055, color=INK, zorder=3))
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def ring(z):
    b = np.nonzero(z['has'].any(1))[0]; return b[0] * float(z['HR']), (b[-1] + 1) * float(z['HR'])


def xy(P):
    return -P[:, 1], P[:, 0]


def overview():
    z = np.load(os.path.join(OUT, 'fig_data.npz'), allow_pickle=True); r0, r1 = ring(z); im = plt.imread(os.path.join(OUT, 'render_x8_rot.png')); im = im[118:880, 400:1270]
    fig = plt.figure(figsize=(3.5, 3.56)); ax = fig.add_axes([0.0, 0.345, 1.0, 0.655]); ax.imshow(im); ax.axis('off'); h, w = im.shape[:2]
    def note(txt, xy_, xt, ha='left', col=INK):
        ax.annotate(txt, xy=xy_, xytext=xt, fontsize=7.2, color=col, ha=ha, va='center', arrowprops=dict(arrowstyle='-', color=INK2, lw=0.5, shrinkA=1, shrinkB=2))
    note('demonstration\n(7 cm)', (0.487 * w, 0.722 * h), (0.60 * w, 0.90 * h)); note(r'variant: scaled $\times 8$,' + '\nrotated 90$^\\circ$', (0.70 * w, 0.615 * h), (0.80 * w, 0.82 * h), col=BLUE)
    note('looked-up start\nconfiguration', (0.20 * w, 0.46 * h), (0.02 * w, 0.10 * h)); note('end of the path', (0.66 * w, 0.37 * h), (0.80 * w, 0.14 * h), col=INK2)
    lab = [(0, 'Demonstration', 'one, 7 cm'), (1, r'$\times 8$, moved left', 'verified, %.1f ms' % (1e3 * float(z['t1']))), (2, r'$\times 8$, rotated 90$^\circ$', 'verified, %.1f ms' % (1e3 * float(z['t2']))),
           (3, r'$\times 8$, moved outward', 'no solution, %.1f ms' % (1e3 * float(z['t3'])))]
    for n, (k, t1, t2) in enumerate(lab):
        a = fig.add_axes([0.005 + 0.25 * n, 0.0, 0.24, 0.255]); top(a, z, r0, r1); P = z[f'P{k}']; ok = f'Q{k}' in z.files; col = (INK if k == 0 else BLUE) if ok else ORANGE
        if k:
            a.plot(*xy(z['P0']), color=INK, lw=0.7, zorder=4)
        a.plot(*xy(P), color=col, lw=1.3, ls='-' if ok else (0, (2.2, 1.4)), zorder=5, solid_capstyle='round')
        if ok:
            j = z[f'arm{k}'][0]; a.plot(-j[:, 1], j[:, 0], color=INK2, lw=0.7, marker='o', ms=1.5, mfc='white', mec=INK2, mew=0.4, zorder=6)
        a.plot(-P[0, 1], P[0, 0], 'o', ms=2.8, mfc=col, mec='white', mew=0.5, zorder=7)
        a.text(0.5, 1.20, t1, transform=a.transAxes, ha='center', va='bottom', fontsize=7.2, color=INK); a.text(0.5, 1.03, t2, transform=a.transAxes, ha='center', va='bottom', fontsize=6.8, color=INK2 if ok else ORANGE)
    fig.savefig(os.path.join(OUT, 'fig_overview.pdf')); plt.close(fig); print('fig_overview')


def skeleton(ax, j, col=INK2, lw=0.7, ms=1.6, z=6):
    ax.plot(-j[:, 1], j[:, 0], color=col, lw=lw, marker='o', ms=ms, mfc='white', mec=col, mew=0.4, zorder=z)


def method():
    z = np.load(os.path.join(OUT, 'fig_data.npz'), allow_pickle=True); r0, r1 = ring(z); HR, HS, x0, y0 = float(z['HR']), float(z['HS']), float(z['x0']), float(z['y0']); has = z['has']; reached = z['reached']; margin = z['margin']
    fig = plt.figure(figsize=(7.16, 2.36)); lim = (-0.66, 0.66, -0.20, 0.96); W, H, B = 0.318, 0.80, 0.115; xs = x0 + HS * (np.arange(reached.shape[1]) + 0.5); ys = y0 + HS * (np.arange(reached.shape[2]) + 0.5)
    def panel(n, title):
        a = fig.add_axes([0.004 + 0.3365 * n, B, W, H]); a.set_xlim(lim[0], lim[1]); a.set_ylim(lim[2], lim[3]); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        a.text(0.0, 1.005, title, transform=a.transAxes, fontsize=8.0, color=INK, va='bottom'); return a
    def foot(n, txt, col=INK2):
        fig.text(0.004 + 0.3365 * n, B - 0.012, txt, fontsize=6.9, color=col, va='top', linespacing=1.18)
    # (a) existence table: number of configuration classes with a legal configuration at each radius
    a = panel(0, '(a) Existence table'); cnt = has.sum(1); cm = {1: '#dce9f8', 2: '#a9cbef', 3: '#6ba3e2', 4: '#2a78d6'}; b0 = 0
    for b in range(1, len(cnt) + 1):
        if b == len(cnt) or cnt[b] != cnt[b0]:
            if cnt[b0]:
                a.add_patch(Wedge((0, 0), b * HR, 0, 360, width=(b - b0) * HR, facecolor=cm[int(cnt[b0])], edgecolor='none', lw=0, zorder=1))
            b0 = b
    a.add_patch(Circle((0, 0), 0.055, color=INK, zorder=3))
    for r, t, xt in ((r0, 'inner radius %.2f m' % r0, (-0.63, -0.13)), (r1, 'outer radius %.2f m' % r1, (-0.63, 0.90))):
        a.annotate(t, xy=(-r * np.sin(0.55), r * np.cos(0.55)), xytext=xt, fontsize=6.9, color=INK, va='center', zorder=9, bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.92), arrowprops=dict(arrowstyle='-', color=INK, lw=0.5, shrinkB=1))
    present = sorted(set(int(c) for c in cnt if c))
    for n, c in enumerate(present):
        a.add_patch(Rectangle((0.30 + 0.10 * n, 0.875), 0.10, 0.05, facecolor=cm[c], edgecolor='none', zorder=5)); a.text(0.35 + 0.10 * n, 0.862, '%d' % c, fontsize=6.6, color=INK2, ha='center', va='top', zorder=5)
    a.text(0.30 + 0.05 * len(present), 0.935, 'classes present', fontsize=6.6, color=INK2, ha='center', va='bottom', zorder=5)
    foot(0, 'Existence of a legal configuration depends only on the\ndistance to the base axis: one entry per centimeter.')
    # (b) one configuration family: its region, its margin, and its configurations at a few cells
    b = panel(1, '(b) A configuration family'); f = int(z['fam2'][0]); m = np.where(reached[f], margin[f], np.nan); b.add_patch(Wedge((0, 0), r1, 0, 360, width=r1 - r0, color=REACH, lw=0, zorder=0))
    b.pcolormesh(-np.concatenate([ys - HS / 2, [ys[-1] + HS / 2]]), np.concatenate([xs - HS / 2, [xs[-1] + HS / 2]]), np.ma.masked_invalid(m), cmap=RAMP, vmin=0.0, vmax=1.0, zorder=1, rasterized=True)
    for j in z['fam_arms'][[1, 2, 3, 4, 5]]:
        skeleton(b, j, col=INK, lw=0.55, ms=1.4); b.plot(-j[-1, 1], j[-1, 0], 'o', ms=2.4, mfc=INK, mec='white', mew=0.4, zorder=7)
    b.add_patch(Circle((0, 0), 0.055, color=INK, zorder=8))
    for n in range(5):
        b.add_patch(Rectangle((0.30 + 0.06 * n, 0.875), 0.06, 0.05, facecolor=RAMP(n / 4), edgecolor='none', zorder=5))
    b.text(0.30, 0.862, '0', fontsize=6.6, color=INK2, ha='center', va='top'); b.text(0.60, 0.862, '1', fontsize=6.6, color=INK2, ha='center', va='top'); b.text(0.45, 0.935, 'margin', fontsize=6.6, color=INK2, ha='center', va='bottom')
    foot(1, 'One configuration per 2 cm cell, grown from an anchor by\nthe local controller; %d overlapping families are stored.' % int(z['n_fam']))
    # (c) query: footprint of a request, the family with the largest smallest margin, its start; a request with no solution
    c = panel(2, '(c) Query'); c.add_patch(Wedge((0, 0), r1, 0, 360, width=r1 - r0, color=REACH, lw=0, zorder=0)); k = 2; cells = z[f'cells{k}']; mv = margin[f][cells[:, 0], cells[:, 1]]
    for (i, j) in cells:
        c.add_patch(Rectangle((-(y0 + HS * (j + 1)), x0 + HS * i), HS, HS, facecolor='#9cc2ec', edgecolor='none', zorder=2))
    P = z[f'P{k}']; c.plot(*xy(P), color=BLUE, lw=1.1, zorder=5); skeleton(c, z[f'arm{k}'][0], lw=0.8, ms=1.8); c.plot(-P[0, 1], P[0, 0], 'o', ms=3.4, mfc=BLUE, mec='white', mew=0.5, zorder=7)
    Pn = z['P3']; rb = np.hypot(Pn[:, 0], Pn[:, 1]); bad = np.nonzero(rb >= r1)[0]; c.plot(*xy(Pn), color=ORANGE, lw=1.0, ls=(0, (2.2, 1.4)), zorder=5); c.plot(-Pn[bad, 1], Pn[bad, 0], color=ORANGE, lw=2.2, zorder=5, solid_capstyle='butt')
    c.add_patch(Circle((0, 0), 0.055, color=INK, zorder=8))
    c.annotate('start: family with\nthe largest smallest\nmargin over the\nfootprint (%.2f)' % float(mv.min()), xy=(-P[0, 1], P[0, 0]), xytext=(0.655, 0.17), fontsize=6.9, color=INK, ha='right', va='top', linespacing=1.15, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.5, shrinkB=2.5))
    kb = int(bad[len(bad) // 2]); c.annotate('footprint leaves the\nradii with a legal\nconfiguration', xy=(-Pn[kb, 1], Pn[kb, 0]), xytext=(0.655, 0.93), fontsize=6.9, color=ORANGE, ha='right', va='top', linespacing=1.15, arrowprops=dict(arrowstyle='-', color=ORANGE, lw=0.5, shrinkB=2))
    foot(2, 'Blue: one run of the local controller from the looked-up\nstart. Orange: answered as no solution without a trial.')
    fig.savefig(os.path.join(OUT, 'fig_method.pdf')); plt.close(fig); print('fig_method', 'family', f, 'min margin over the footprint', float(mv.min()), 'classes present', present)


def results():
    import importlib
    os.environ['AUG_SET'] = 'e1'
    from augment import e1_stats as ES
    importlib.reload(ES); rq, known, src, cl, grp, M, zz = ES.load(); keys = list(M); tr = np.load(os.path.join(RUNS, 'e1', 'trial.npz')); a = np.array([r.a for r in rq]); scales = sorted(set(a))
    series = [('demonstrated\nposture', tr['src_valid'].astype(bool), INK2, 'o'), ('one sampled\nstart', tr['valid'][:, 0].astype(bool), ORANGE, 's'), ('proposed,\nfirst start', M[keys[1]][0], BLUE, 'D')]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.5, 1.66), gridspec_kw=dict(width_ratios=[1.12, 1.0]))
    for nm, v, col, mk in series:
        y = [100 * (v & known)[a == s].sum() / known[a == s].sum() for s in scales]; ax.plot(range(len(scales)), y, color=col, lw=1.2, marker=mk, ms=2.8, mfc=col, mec='white', mew=0.4, zorder=3 if col == BLUE else 2, clip_on=False); print(nm.replace('\n', ' '), [round(t, 1) for t in y], int((v & known).sum()))
        ax.text(5.22, y[-1], nm, fontsize=6.4, color=col, va='center', ha='left', linespacing=1.05)
    ax.set_xlim(-0.25, 7.6); ax.set_xticks(range(len(scales))); ax.set_xticklabels(['%g' % s for s in scales]); ax.set_ylim(0, 103); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xlabel('scale of the variant', labelpad=1.5, x=0.36); ax.set_ylabel('completed (%)', labelpad=1.5)
    e = json.load(open(os.path.join(RUNS, 'e1b', 'e4.json'))); kn = json.load(open(os.path.join(RUNS, 'e1b', 'stats_v3.json')))['known']
    for names, lab, col, mk in (([('try1', 1), ('try8', 8), ('try32', 32), ('try128', 128)], 'sequential trying', ORANGE, 's'), ([('full1', 1), ('k2', 2), ('k4', 4), ('full8', 8)], 'proposed', BLUE, 'D')):
        x = [1e3 * e[n]['t_sum'] / 3600 for n, _ in names]; y = [100 * e[n]['valid'] / kn for n, _ in names]; bx.plot(x, y, color=col, lw=1.2, marker=mk, ms=2.8, mfc=col, mec='white', mew=0.4); print(lab, [(round(u, 2), round(v, 2)) for u, v in zip(x, y)])
        for (n, K), u, v in zip(names, x, y):
            if col == ORANGE:
                bx.annotate('%d' % K, (u, v), xytext=(3.5, -5.5) if K > 1 else (4, 0), textcoords='offset points', fontsize=6.3, color=col, va='center')
            elif K in (1, 8):
                bx.annotate('%d' % K, (u, v), xytext=(-4.5, 0) if K == 1 else (0, 4.5), textcoords='offset points', fontsize=6.3, color=col, va='center' if K == 1 else 'bottom', ha='right' if K == 1 else 'center')
    bx.set_xscale('log'); bx.set_xlim(2.6, 70); bx.set_xticks([3, 5, 10, 20, 50]); bx.set_xticklabels(['3', '5', '10', '20', '50']); bx.minorticks_off(); bx.set_ylim(86.5, 100.3); bx.set_yticks([88, 92, 96, 100]); bx.set_xlabel('time per request (ms)', labelpad=1.5)
    bx.text(3.0, 96.6, 'proposed', fontsize=6.4, color=BLUE, va='center'); bx.text(14.0, 93.3, 'sequential trying\n(number of starts)', fontsize=6.4, color=ORANGE, va='center', linespacing=1.1)
    for x_, t, pos in ((ax, '(a)', 0.03), (bx, '(b)', 0.985)):
        x_.grid(axis='y', color=GRID, lw=0.5); x_.set_axisbelow(True); x_.tick_params(length=2, pad=1.5, labelsize=6.8); x_.text(pos, 0.04, t, transform=x_.transAxes, ha='left' if pos < 0.5 else 'right', va='bottom', fontsize=7.5, color=INK)
        for s in ('top', 'right'):
            x_.spines[s].set_visible(False)
    fig.subplots_adjust(left=0.105, right=0.995, top=0.975, bottom=0.192, wspace=0.2); fig.savefig(os.path.join(OUT, 'fig_results.pdf')); plt.close(fig); print('fig_results')


if __name__ == '__main__':
    which = sys.argv[1:] or ['overview', 'method', 'results']
    for w in which:
        dict(overview=overview, method=method, results=results)[w]()
