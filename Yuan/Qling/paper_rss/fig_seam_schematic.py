"""Schematic figures of the saddle-seam constraint (reports/fig_seam/schematic/*.png, *.pdf): the composed constraint and its
four basic constraints, one figure each.  The geometry is the one of compose/demo_seam.py (pipe radii, offset of the second
torch point, torch poses solved from the four constraints); the pipes are ray-cast with exact occlusion and the annotations
are drawn on top.  Plain numpy + matplotlib; run from Yuan/Qling:
    python paper_rss/fig_seam_schematic.py                      # annotated figures
    python paper_rss/fig_seam_schematic.py clean <dir>          # geometry only: no text, no arrows, transparent background
    python paper_rss/fig_seam_schematic.py guides <dir>         # as clean, with the pipe axis and the radial segment of the row
"""
import math, os, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

MODE = sys.argv[1] if len(sys.argv) > 1 else 'full'                     # full | guides | clean
OUT = sys.argv[2] if len(sys.argv) > 2 else 'reports/fig_seam/schematic'; os.makedirs(OUT, exist_ok=True)
LW = 1.5                                                                # scale of all line widths
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 15, 'savefig.dpi': 300, 'pdf.fonttype': 42})
RM, RB, LB = 0.110, 0.057, 0.10                       # main pipe, branch pipe, distance of the second torch point from the tip [m]
DELTA = LB * math.cos(math.radians(20)) / math.sqrt(2)
HALF, STUB = 0.25, 0.15                               # drawn main pipe (half length), branch pipe beyond the main surface
EX, EY, EZ = np.eye(3)                                # main axis X, branch axis Z, both through the origin
C = dict(r1='#c8374f', r2='#e0a021', r3='#157f8c', r4='#6a62b4', seam='#e8641b', pipe='#cdd6da', cap='#5b6260', ink='#1c1c1c', green='#2e9a57')

unit = lambda x: np.asarray(x, float) / np.linalg.norm(x)
# view from the side of the joint (main pipe across, branch pipe downwards), so that a torch in a corner of the joint is seen in profile
V = unit([-0.18, 0.88, 0.40]); RIGHT = unit(np.cross(-EZ, V)); UP = np.cross(V, RIGHT)     # view direction (towards the viewer), screen axes
WIN = (-0.31, 0.31, -0.335, 0.205); PPM = 4000                                             # screen window [m], pixels per metre before 2x downsampling
proj = lambda P: np.stack([np.asarray(P) @ RIGHT, np.asarray(P) @ UP], -1)


def seam(psi, rm=RM, rb=RB):
    psi = np.asarray(psi, float)
    return np.stack([rb * np.cos(psi), rb * np.sin(psi), np.sqrt(rm ** 2 - (rb * np.sin(psi)) ** 2)], -1)


def torch(psi, side=1.0):
    """Tip p1 on the seam at psi and second point p2 on the curve of the two enlarged cylinders at the distance LB (bisection)."""
    p1 = seam(psi); lo, hi = 0.0, 1.2
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if np.linalg.norm(seam(psi + side * mid, RM + DELTA, RB + DELTA) - p1) > LB else (mid, hi)
    return p1, seam(psi + side * 0.5 * (lo + hi), RM + DELTA, RB + DELTA)


def cast(cyls, caps=True):
    """Orthographic ray casting of solid cylinders (c, a, R, s0, s1): depth along V (larger = nearer), object index, 0 side / 1 cap."""
    nx, ny = int((WIN[1] - WIN[0]) * PPM), int((WIN[3] - WIN[2]) * PPM)
    sx = WIN[0] + (np.arange(nx) + 0.5) / PPM; sy = WIN[3] - (np.arange(ny) + 0.5) / PPM
    O = sx[None, :, None] * RIGHT + sy[:, None, None] * UP
    tau = np.full((ny, nx), -np.inf); idx = np.full((ny, nx), -1); kind = np.zeros((ny, nx), int)
    for k, (c, a, R, s0, s1) in enumerate(cyls):
        w = O - c; wa = w @ a; va = V @ a; wp = w - wa[..., None] * a; dp = V - va * a
        A = dp @ dp; B = wp @ dp; Cq = (wp * wp).sum(-1) - R ** 2; disc = B ** 2 - A * Cq
        t = (-B + np.sqrt(np.clip(disc, 0, None))) / A; s = wa + t * va
        hit = (disc >= 0) & (s >= s0) & (s <= s1) & (t > tau)
        tau[hit] = t[hit]; idx[hit] = k; kind[hit] = 0
        if caps:
            for sk in (s0, s1):
                tc = (sk - wa) / va; hit = (((wp + tc[..., None] * dp) ** 2).sum(-1) <= R ** 2) & (tc > tau)
                tau[hit] = tc[hit]; idx[hit] = k; kind[hit] = 1
    return tau, idx, kind


def render(highlight=None, shell=None):
    """RGBA image of the two pipes (transparent where nothing is drawn).  highlight = (object index, colour): tinted surface and coloured outline.
    shell = (cylinder, colour): a translucent coaxial cylinder blended where it lies in front."""
    cyls = [(np.zeros(3), EX, RM, -HALF, HALF), (np.zeros(3), EZ, RB, 0.0, RM + STUB)]
    tau, idx, kind = cast(cyls)
    rgb = lambda h: np.array(matplotlib.colors.to_rgb(h))
    img = np.ones(tau.shape + (3,)); side = [rgb(C['pipe']), rgb('#dbe2e5')]
    for k in range(2):
        col = side[k]
        if highlight and highlight[0] == k:
            col = 0.45 * rgb(highlight[1]) + 0.55 * np.ones(3)
        img[(idx == k) & (kind == 0)] = col; img[(idx == k) & (kind == 1)] = rgb(C['cap'])
    alpha = (idx >= 0).astype(float)
    if shell:
        ts, _, _ = cast([shell[0]], caps=False); m = ts > tau + 1e-4
        img[m & (idx >= 0)] = 0.72 * img[m & (idx >= 0)] + 0.28 * rgb(shell[1])
        img[m & (idx < 0)] = rgb(shell[1]); alpha[m & (idx < 0)] = 0.28
    code = idx * 2 + kind; edge = np.zeros(tau.shape, bool); hl = np.zeros(tau.shape, bool)
    for ax in (0, 1):
        d = np.diff(code, axis=ax) != 0
        e = np.zeros(tau.shape, bool); (e[:-1] if ax == 0 else e[:, :-1])[d] = True; (e[1:] if ax == 0 else e[:, 1:])[d] = True; edge |= e
    if highlight:
        obj = idx == highlight[0]; grow = obj.copy()
        for sh in range(1, 4):
            for ax in (0, 1):
                grow |= np.roll(obj, sh, ax) | np.roll(obj, -sh, ax)
        hl = edge & grow
    thick = edge.copy(); thl = hl.copy()
    for sh in range(1, int(round(2.5 * LW)) + 1):
        for ax in (0, 1):
            thick |= np.roll(edge, sh, ax) | np.roll(edge, -sh, ax); thl |= np.roll(hl, sh, ax) | np.roll(hl, -sh, ax)
    img[thick] = rgb(C['ink']); alpha[thick] = 1.0
    if highlight:
        for sh in range(int(round(2.5 * LW)) + 1, int(round(2.5 * LW)) + 3):
            for ax in (0, 1):
                thl |= np.roll(hl, sh, ax) | np.roll(hl, -sh, ax)
        img[thl] = rgb(highlight[1]); alpha[thl] = 1.0
    ny, nx = tau.shape
    pre = np.concatenate([img * alpha[..., None], alpha[..., None]], -1).reshape(ny // 2, 2, nx // 2, 2, 4).mean((1, 3))     # premultiplied, 2x downsampling
    pre[..., :3] = np.where(pre[..., 3:] > 1e-6, pre[..., :3] / np.clip(pre[..., 3:], 1e-6, None), 1.0)
    return np.clip(pre, 0, 1), tau


def visible(P, tau):
    P = np.atleast_2d(P); s = proj(P)
    ix = np.clip(((s[:, 0] - WIN[0]) * PPM).astype(int), 0, tau.shape[1] - 1); iy = np.clip(((WIN[3] - s[:, 1]) * PPM).astype(int), 0, tau.shape[0] - 1)
    return P @ V > tau[iy, ix] - 0.004


def curve(ax, P, tau, color, lw, ls='-', hidden=0.38, z=5):
    """Polyline with its occluded parts faded."""
    vis = visible(P, tau); s = proj(P); i = 0
    while i < len(P) - 1:
        j = i
        while j < len(P) - 1 and vis[j + 1] == vis[i]:
            j += 1
        seg = s[i:min(j + 2, len(P))]
        ax.plot(seg[:, 0], seg[:, 1], color=color, lw=LW * (lw if vis[i] else lw * 0.75), ls=ls if vis[i] else (0, (2.5, 2)), alpha=1.0 if vis[i] else hidden,
                solid_capstyle='round', zorder=z if vis[i] else z - 1)
        i = j + 1


def hull_outline(ax, c, a, R, s0, s1, color):
    th = np.linspace(0, 2 * np.pi, 181); e1 = unit(np.cross(a, [0.3, 0.5, 0.8])); e2 = np.cross(a, e1)
    ring = R * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
    pts = proj(np.concatenate([c + s0 * a + ring, c + s1 * a + ring])); h = ConvexHull(pts).vertices
    ax.plot(*pts[np.append(h, h[0])].T, color=color, lw=1.8 * LW, ls=(0, (5, 3)), zorder=6)
    front = s1 if a @ V > 0 else s0; rim = proj(c + front * a + ring)
    ax.plot(rim[:, 0], rim[:, 1], color=color, lw=1.2 * LW, ls=(0, (5, 3)), alpha=0.8, zorder=6)


def draw_torch(ax, p1, p2, alpha=1.0, dots=True):
    d = unit(p2 - p1); s = proj(np.array([p1, p1 + 0.21 * d]))
    ax.plot(s[:, 0], s[:, 1], color=C['ink'], lw=6.5 * LW, solid_capstyle='round', alpha=alpha, zorder=8)
    if dots:
        for p in (p1, p2):
            ax.plot(*proj(p), 'o', ms=8 * LW, mfc='white', mec=C['ink'], mew=1.8 * LW, zorder=9, alpha=alpha)


def label(ax, P, text, off, color=C['ink'], size=17, box=True):
    if MODE != 'full':
        return
    s = proj(P)
    ax.text(s[0] + off[0], s[1] + off[1], text, color=color, fontsize=size, ha='center', va='center', zorder=12,
            bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.88) if box else None)


def arrow(ax, P, d, length, color):
    if MODE != 'full':
        return
    a, b = proj(P), proj(P + length * unit(d))
    ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='-|>', color=color, lw=2.6, mutation_scale=20, shrinkA=4, shrinkB=0), zorder=10)


def canvas(img):
    if MODE == 'full':
        fig = plt.figure(figsize=(7.2, 7.9)); ax = fig.add_axes([0.0, 0.105, 1.0, 0.795])
    else:                       # the drawing alone, on a transparent page
        fig = plt.figure(figsize=(7.2, 7.2 * (WIN[3] - WIN[2]) / (WIN[1] - WIN[0]))); ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(img, extent=WIN, interpolation='bilinear', zorder=0); ax.set_xlim(WIN[0], WIN[1]); ax.set_ylim(WIN[2], WIN[3]); ax.axis('off')
    return fig, ax


def header(fig, chip, color, formula, sub):
    if MODE != 'full':
        return
    if chip:
        fig.text(0.035, 0.962, chip, fontsize=19, color='white', fontweight='bold', va='center', bbox=dict(boxstyle='round,pad=0.25', fc=color, ec='none'))
        fig.text(0.175, 0.962, formula, fontsize=21, color=color, va='center')
    else:
        fig.text(0.035, 0.962, formula, fontsize=21, color=C['ink'], fontweight='bold', va='center')
    fig.text(0.035, 0.914, sub, fontsize=16, color='#333333', va='center')


def axis_line(ax, a, s0, s1, name, at, off):
    if MODE == 'clean':
        return
    s = proj(np.array([s0 * a, s1 * a])); ax.plot(s[:, 0], s[:, 1], color='#333333', lw=1.1 * LW, ls=(0, (7, 2.5, 1.5, 2.5)), zorder=6)
    label(ax, at * a, name, off, color='#333333', size=16)


PSI = math.radians(168)                 # the torch pose shown in all five figures (left corner of the joint)
P1, P2 = torch(PSI, 1.0)
PSIS = np.linspace(0, 2 * np.pi, 721)


def fig_row(k):
    main = k in (1, 3); pt = P1 if k <= 2 else P2; a = EX if main else EZ; col = C[f'r{k}']
    R = (RM if main else RB) + (DELTA if k >= 3 else 0.0)
    shell = None
    if k == 3:
        shell = ((np.zeros(3), EX, R, -0.21, 0.21), col)
    if k == 4:
        shell = ((np.zeros(3), EZ, R, 0.02, RM + STUB - 0.02), col)
    img, tau = render(highlight=(0 if main else 1, col) if k <= 2 else None, shell=shell)
    fig, ax = canvas(img)
    if shell:
        hull_outline(ax, shell[0][0], shell[0][1], R, shell[0][3], shell[0][4], col)
    axis_line(ax, a, *((-HALF - 0.03, HALF + 0.03, '$a_m$', HALF + 0.03, (0.018, 0.012)) if main else (-0.02, RM + STUB + 0.05, '$a_b$', RM + STUB + 0.05, (0.016, -0.012))))
    foot = (pt @ a) * a; n = unit(pt - foot)
    if MODE != 'clean':
        s = proj(np.array([foot, pt])); ax.plot(s[:, 0], s[:, 1], color=col, lw=2.0 * LW, ls=(0, (4, 2)), zorder=7)
        ax.plot(*proj(foot), 'o', ms=6 * LW, color=col, zorder=7)
    draw_torch(ax, P1, P2)
    arrow(ax, pt, n, 0.075, col)
    side = unit(np.cross(n, V)); so = proj(side) * 0.0   # label offsets are given in screen coordinates
    label(ax, pt + 0.075 * n, f'$n_{k}$', (0.022, 0.010), col, 19)
    label(ax, 0.5 * (foot + pt), f'$d_{k}$', (-0.020, 0.004) if main else (0.004, -0.022), col, 17)
    label(ax, P1, '$p_1$', (-0.026, -0.008), size=17); label(ax, P2, '$p_2$', (-0.004, 0.028) if k != 3 else (-0.028, 0.012), size=17)
    Rs = dict([(1, 'R_m'), (2, 'R_b'), (3, r'R_m{+}\delta'), (4, r'R_b{+}\delta')])[k]
    header(fig, f'row {k}', col, rf'$p_{1 if k <= 2 else 2}\in\mathcal{{C}}(a_{"m" if main else "b"},\,{Rs})$',
           {1: 'torch tip on the main pipe', 2: 'torch tip on the branch pipe', 3: r'second torch point at the height $\delta$ above the main pipe',
            4: r'second torch point at the distance $\delta$ from the branch pipe'}[k])
    Rr = dict([(1, 'R_m'), (2, 'R_b'), (3, r'R_m-\delta'), (4, r'R_b-\delta')])[k]
    if MODE == 'full':
        fig.text(0.965, 0.05, rf'row of $A$:  $n_{k}^{{\top}}J_{{p_{1 if k <= 2 else 2}}}$        residual:  $d_{k}-{Rr}$', fontsize=17, color=col, ha='right', va='center')
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/row{k}.{ext}', transparent=MODE != 'full')
    plt.close(fig); print(f'row{k}')


def fig_total():
    img, tau = render(); fig, ax = canvas(img)
    locus = seam(PSIS, RM + DELTA, RB + DELTA)
    curve(ax, locus, tau, C['r3'], 2.2, ls=(0, (4, 2.5)), hidden=0.45, z=6)
    curve(ax, seam(PSIS), tau, C['seam'], 4.5, z=7)
    for psi, sd in ((math.radians(12), -1.0),):
        q1, q2 = torch(psi, sd); draw_torch(ax, q1, q2, alpha=0.55)
    draw_torch(ax, P1, P2)
    label(ax, P1, '$p_1$', (-0.028, -0.008), size=19); label(ax, P2, '$p_2$', (-0.006, 0.030), size=19)
    header(fig, None, None, 'The composed constraint: four rows together', 'neither the seam nor the torch direction is written; both follow from the rows')
    if MODE == 'full':
        fig.text(0.035, 0.094, r'saddle seam  =  rows 1 $\cap$ 2   (path of $p_1$)', fontsize=17, color=C['seam'], va='center')
        fig.text(0.035, 0.056, r'path of $p_2$  =  rows 3 $\cap$ 4   (offset $\delta$)', fontsize=17, color=C['r3'], va='center')
        fig.text(0.035, 0.018, r'torch direction $p_1\!\to p_2$:  all four rows and $|p_1p_2|=L$', fontsize=17, color=C['ink'], va='center')
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/total.{ext}', transparent=MODE != 'full')
    plt.close(fig); print('total')


if __name__ == '__main__':
    fig_total()
    for k in (1, 2, 3, 4):
        fig_row(k)
