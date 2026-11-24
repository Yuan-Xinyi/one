"""Schematic figures of the saddle-seam constraint (reports/fig_seam/schematic/*.png, *.pdf): the composed constraint and its
four basic constraints, one figure each.  The workpiece is seen from the camera of the rendered figure (Fig. 1(a) of the paper)
and the torch is the one of the recorded episode at the frame FRAME, both read from reports/fig_seam/view7_pose.json
(written by compose/render_seam.py ... pose).  The pipes are ray-cast with exact occlusion (orthographic) and the
annotations are drawn on top.  Plain numpy + matplotlib; run from Yuan/Qling:
    python paper_rss/fig_seam_schematic.py                      # annotated figures
    python paper_rss/fig_seam_schematic.py clean <dir>          # geometry only: no text, no arrows, transparent background
    python paper_rss/fig_seam_schematic.py guides <dir>         # as clean, with the pipe axis and the radial segment of the row
    python paper_rss/fig_seam_schematic.py slide <dir> [width in cm, default 5] [height in cm, default 3]
        # for slides: p_1, p_2 and n_k only, in 16 pt (no box) at the natural size of the picture; two dotted lines per figure
        # (rows: the pipe axis and the normal through the tool point; total: the paths of p_1 and p_2); transparent background
"""
import json, math, os, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

MODE = sys.argv[1] if len(sys.argv) > 1 else 'full'                     # full | guides | clean | slide
SLIDE = MODE == 'slide'
FIGW = (float(sys.argv[3]) if len(sys.argv) > 3 else 5.0) / 2.54 if SLIDE else 7.2      # width of the figure [in]
FIGH = (float(sys.argv[4]) if len(sys.argv) > 4 else 3.0) / 2.54 if SLIDE else None     # height of the figure [in] (slide mode: the window is padded to this shape)
OUT = sys.argv[2] if len(sys.argv) > 2 else 'reports/fig_seam/schematic'; os.makedirs(OUT, exist_ok=True)
LW = 2.0                                                                # scale of all line widths
LWM = LW * FIGW / 7.2                                                   # the same for lines drawn in points (they keep their share of the drawing)
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'cm' if SLIDE else 'stix', 'font.size': 15, 'savefig.dpi': 1200 if SLIDE else 300, 'pdf.fonttype': 42})
C = dict(r1='#c8374f', r2='#e0a021', r3='#157f8c', r4='#6a62b4', seam='#e8641b', pipe='#cdd6da', cap='#5b6260', ink='#1c1c1c', green='#2e9a57')
unit = lambda x: np.asarray(x, float) / np.linalg.norm(x)
EX, EY, EZ = np.eye(3)                                # frame of the joint: main axis X, branch axis Z, both through the origin

POSE = json.load(open('reports/fig_seam/view7_pose.json'))
RM, RB, LB = POSE['r_main'], POSE['r_branch'], POSE['l_back']           # main pipe, branch pipe, distance of the second torch point from the tip [m]
DELTA = LB * math.cos(math.radians(20)) / math.sqrt(2)                  # offset of the two enlarged cylinders (compose/demo_seam.py)
HALF, STUB = POSE['main_half'], POSE['branch_len']                      # drawn main pipe (half length), branch pipe beyond the main surface
_am, _ab, _c0 = (np.array(POSE[k]) for k in ('a_m', 'a_b', 'c0')); Q = np.stack([_am, np.cross(_ab, _am), _ab], 1)     # joint frame -> world
V = unit(Q.T @ np.array(POSE['cam_dir'])); RIGHT = unit(np.cross(Q.T @ np.array(POSE['up']), V)); UP = np.cross(V, RIGHT)   # towards the viewer, screen axes
TIP = (np.array(POSE['tip']) - _c0) @ Q; BACK = (np.array(POSE['back']) - _c0) @ Q                                    # torch points of every frame, joint frame
FRAME, GHOST = 102, (54,)             # frame shown in all figures (tip on the side of the viewer, torch in profile); further frame of the total figure
P1, P2 = TIP[FRAME], BACK[FRAME]
proj = lambda P: np.stack([np.asarray(P) @ RIGHT, np.asarray(P) @ UP], -1)


def ring(c, a, R, s):
    th = np.linspace(0, 2 * np.pi, 181); e1 = unit(np.cross(a, [0.3, 0.5, 0.8])); e2 = np.cross(a, e1)
    return c + s * a + R * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)


def row_geo(k):
    """Tool point, axis, foot of the tool point on the axis and unit normal of the basic constraint k."""
    pt = P1 if k <= 2 else P2; a = EX if k in (1, 3) else EZ; foot = (pt @ a) * a
    return pt, a, foot, unit(pt - foot)


def normal_end(k, page=0.11):
    """End of the drawn normal: `page` metres on the page beyond the tool point (the 3-D length makes up for the foreshortening)."""
    pt, _, _, n = row_geo(k)
    return pt + n * page / max(np.linalg.norm(proj(n)), 0.3)


def window():
    """Screen window that holds the pipes, the enlarged cylinders and the torches of all figures (one window: the figures overlay)."""
    pts = [ring(0, EX, RM + DELTA, s) for s in (-HALF, HALF)] + [ring(0, EZ, RB + DELTA, RM + STUB)]
    pts += [np.array([TIP[j], TIP[j] + 0.21 * unit(BACK[j] - TIP[j])]) for j in (FRAME,) + GHOST]
    if SLIDE:                   # the heads of the four normals
        pts += [np.array([normal_end(k) for k in (1, 2, 3, 4)])]
    s = proj(np.concatenate(pts)); m = 0.02
    x0, x1, y0, y1 = s[:, 0].min() - m, s[:, 0].max() + m, s[:, 1].min() - m, s[:, 1].max() + m
    if SLIDE:                   # padded to the shape of the picture
        w, h = x1 - x0, y1 - y0; r = FIGW / FIGH
        if w / h < r:
            x0, x1 = 0.5 * (x0 + x1) - 0.5 * h * r, 0.5 * (x0 + x1) + 0.5 * h * r
        else:
            y0, y1 = 0.5 * (y0 + y1) - 0.5 * w / r, 0.5 * (y0 + y1) + 0.5 * w / r
    return (x0, x1, y0, y1)


WIN = window()
PPM = int(2 * FIGW * 1200 / (WIN[1] - WIN[0])) if SLIDE else 4000       # pixels per metre before the 2x downsampling


def seam(psi, rm=RM, rb=RB):
    psi = np.asarray(psi, float)
    return np.stack([rb * np.cos(psi), rb * np.sin(psi), np.sqrt(rm ** 2 - (rb * np.sin(psi)) ** 2)], -1)


def cast(cyls, caps=True):
    """Orthographic ray casting of solid cylinders (c, a, R, s0, s1): depth along V (larger = nearer), object index, 0 side / 1 cap."""
    nx, ny = 2 * (int((WIN[1] - WIN[0]) * PPM) // 2), 2 * (int((WIN[3] - WIN[2]) * PPM) // 2)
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
    thick = edge.copy(); thl = hl.copy(); n_e = int(round(2.5 * LW * PPM / 4000))
    for sh in range(1, n_e + 1):
        for ax in (0, 1):
            thick |= np.roll(edge, sh, ax) | np.roll(edge, -sh, ax); thl |= np.roll(hl, sh, ax) | np.roll(hl, -sh, ax)
    img[thick] = rgb(C['ink']); alpha[thick] = 1.0
    if highlight:
        for sh in range(n_e + 1, n_e + 3):
            for ax in (0, 1):
                thl |= np.roll(hl, sh, ax) | np.roll(hl, -sh, ax)
        img[thl] = rgb(highlight[1]); alpha[thl] = 1.0
    ny, nx = tau.shape
    pre = np.concatenate([img * alpha[..., None], alpha[..., None]], -1).reshape(ny // 2, 2, nx // 2, 2, 4).mean((1, 3))     # premultiplied, 2x downsampling
    pre[..., :3] = np.where(pre[..., 3:] > 1e-6, pre[..., :3] / np.clip(pre[..., 3:], 1e-6, None), 1.0)
    return np.clip(pre, 0, 1), tau


def visible(P, tau, tol=0.004):
    P = np.atleast_2d(P); s = proj(P)
    ix = np.clip(((s[:, 0] - WIN[0]) * PPM).astype(int), 0, tau.shape[1] - 1); iy = np.clip(((WIN[3] - s[:, 1]) * PPM).astype(int), 0, tau.shape[0] - 1)
    return P @ V > tau[iy, ix] - tol


def curve(ax, P, tau, color, lw, ls='-', hidden=0.38, z=5, cap='round', alpha=1.0, hide_ls=(0, (2.5, 2))):
    """Polyline with its occluded parts faded (hidden = 0: not drawn)."""
    vis = visible(P, tau); s = proj(P); i = 0
    while i < len(P) - 1:
        j = i
        while j < len(P) - 1 and vis[j + 1] == vis[i]:
            j += 1
        seg = s[i:min(j + 2, len(P))]
        if vis[i] or hidden > 0:
            ax.plot(seg[:, 0], seg[:, 1], color=color, lw=LWM * (lw if vis[i] else lw * 0.75), ls=ls if vis[i] else hide_ls, alpha=alpha if vis[i] else hidden * alpha,
                    solid_capstyle=cap, dash_capstyle='round' if (ls if vis[i] else hide_ls) == DOTS else 'butt', zorder=z if vis[i] else z - 1)
        i = j + 1


def hull_outline(ax, c, a, R, s0, s1, color):
    pts = proj(np.concatenate([ring(c, a, R, s0), ring(c, a, R, s1)])); h = ConvexHull(pts).vertices
    ls = '-' if SLIDE else (0, (5, 3))          # slide mode keeps dotted lines for the axis and the normal only
    ax.plot(*pts[np.append(h, h[0])].T, color=color, lw=(1.3 if SLIDE else 1.8) * LWM, ls=ls, zorder=6)
    rim = proj(ring(c, a, R, s1 if a @ V > 0 else s0))
    ax.plot(rim[:, 0], rim[:, 1], color=color, lw=(1.0 if SLIDE else 1.2) * LWM, ls=ls, alpha=0.8, zorder=6)


def draw_torch(ax, tau, p1, p2, alpha=1.0):
    """Torch from the tip p1 through p2, with the parts behind the pipes left out, and the two tool points."""
    d = unit(p2 - p1); P = p1 + np.linspace(0.0, 0.21, 80)[:, None] * d
    curve(ax, P, tau, C['ink'], 6.5, hidden=0.0, z=8, alpha=alpha, cap='round')
    for p in (p1, p2):
        v = bool(visible(p, tau, tol=0.012)[0])
        ax.plot(*proj(p), 'o', ms=8 * LWM, mfc='white', mec=C['ink'], mew=1.8 * LWM, zorder=9, alpha=alpha if v else 0.35 * alpha)


def label(ax, P, text, away, color=C['ink'], size=17, dist=0.026):
    """Text beside the point P, displaced on the page away from the point `away`."""
    if MODE != 'full':
        return
    s = proj(P); o = s - proj(away); o = o / (np.linalg.norm(o) + 1e-9) * dist
    ax.text(s[0] + o[0], s[1] + o[1], text, color=color, fontsize=size, ha='center', va='center', zorder=12,
            bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.88))


def arrow(ax, P, d, length, color):
    if MODE != 'full':
        return
    a, b = proj(P), proj(P + length * unit(d))
    ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='-|>', color=color, lw=1.6 * LW, mutation_scale=20, shrinkA=4, shrinkB=0), zorder=10)


def canvas(img):
    w = FIGW; h = w * (WIN[3] - WIN[2]) / (WIN[1] - WIN[0])
    if MODE == 'full':          # bands of 0.85 in for the header and for the footer
        fig = plt.figure(figsize=(w, h + 1.7)); ax = fig.add_axes([0.0, 0.85 / (h + 1.7), 1.0, h / (h + 1.7)])
    else:                       # the drawing alone, on a transparent page
        fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(img, extent=WIN, interpolation='bilinear', zorder=0); ax.set_xlim(WIN[0], WIN[1]); ax.set_ylim(WIN[2], WIN[3]); ax.axis('off')
    return fig, ax


def header(fig, chip, color, formula, sub):
    if MODE != 'full':
        return
    H = fig.get_figheight(); y1, y2 = 1 - 0.28 / H, 1 - 0.66 / H
    if chip:
        fig.text(0.035, y1, chip, fontsize=19, color='white', fontweight='bold', va='center', bbox=dict(boxstyle='round,pad=0.25', fc=color, ec='none'))
        fig.text(0.175, y1, formula, fontsize=21, color=color, va='center')
    else:
        fig.text(0.035, y1, formula, fontsize=21, color=C['ink'], fontweight='bold', va='center')
    fig.text(0.035, y2, sub, fontsize=16, color='#333333', va='center')


def footer(fig, lines):
    """Lines of text (text, colour) in the lower band, the last one lowest."""
    if MODE != 'full':
        return
    H = fig.get_figheight()
    for i, (t, col) in enumerate(lines):
        fig.text(0.035, (0.16 + 0.27 * (len(lines) - 1 - i)) / H, t, fontsize=17, color=col, va='center')


def axis_line(ax, a, s0, s1, name):
    if MODE == 'clean':
        return
    s = proj(np.array([s0 * a, s1 * a]))
    if SLIDE:
        ax.plot(s[:, 0], s[:, 1], color=C['ink'], lw=1.7 * LWM, ls=DOTS, dash_capstyle='round', zorder=6); return
    ax.plot(s[:, 0], s[:, 1], color='#333333', lw=1.1 * LW, ls=(0, (7, 2.5, 1.5, 2.5)), zorder=6)
    label(ax, s1 * a, name, (s1 - 0.1) * a, color='#333333', size=16, dist=0.02)


PSIS = np.linspace(0, 2 * np.pi, 721)
DOTS = (0, (0.05, 2.1))            # round dots


def outline_pts(a, R, s0, s1, step):
    """Points every `step` along the outline on the page of the cylinder about the axis a (through the origin)."""
    pts = proj(np.concatenate([ring(0, a, R, s0), ring(0, a, R, s1)])); h = ConvexHull(pts).vertices; poly = pts[np.append(h, h[0])]
    out = [poly[i] + np.linspace(0, 1, max(int(np.linalg.norm(poly[i + 1] - poly[i]) / step), 1), endpoint=False)[:, None] * (poly[i + 1] - poly[i]) for i in range(len(poly) - 1)]
    return np.concatenate(out)


def place_tags(ax, items, obstacles, shell=None):
    """Slide mode: 16 pt labels.  items: (anchor point, text, preferred direction on the page); every label goes to the place around
    its anchor that is clear of the labels set before, of the obstacle points (page coordinates), of the dark end faces and of the border."""
    rr = np.sqrt(np.linspace(0.02, 1, 12))[:, None]; th = np.linspace(0, 2 * np.pi, 24, endpoint=False)[None]      # points on the two visible end faces
    caps = []
    for a, R, sv in ((EX, RM, HALF * np.sign(EX @ V)), (EZ, RB, RM + STUB)):
        e1 = unit(np.cross(a, [0.3, 0.5, 0.8])); e2 = np.cross(a, e1)
        caps.append(proj(sv * a + R * ((rr * np.cos(th)).reshape(-1, 1) * e1 + (rr * np.sin(th)).reshape(-1, 1) * e2)))
    PT = (WIN[1] - WIN[0]) / (FIGW * 72)                # one point on the page [m]
    lines = [outline_pts(EX, RM, -HALF, HALF, 4 * PT), outline_pts(EZ, RB, RM * 0.9, RM + STUB, 4 * PT)]      # the outlines of the pipes and of the enlarged cylinder
    if shell:
        lines.append(outline_pts(shell[1], shell[2], shell[3], shell[4], 4 * PT))
    obstacles = np.concatenate([obstacles] + caps); soft = np.concatenate(lines)        # outlines count less than the torch, the dotted lines and the dark faces
    bw, bh = 8 * PT, 7 * PT; placed = []                # half size of a label
    for P, text, pref in items:
        c0 = proj(P); best = None
        for dist in (14 * PT, 18 * PT, 23 * PT):           # a label stays next to its point
            for ang in np.radians(np.arange(0, 360, 15)):
                d = np.array([np.cos(ang), np.sin(ang)]); c = c0 + dist * d * np.array([1.0, 0.8])
                cost = 1000.0 * sum(abs(c[0] - q[0]) < 2 * bw + PT and abs(c[1] - q[1]) < 2 * bh + PT for q in placed)
                cost += 8.0 * np.sum((np.abs(obstacles[:, 0] - c[0]) < bw + 2 * PT) & (np.abs(obstacles[:, 1] - c[1]) < bh + 2 * PT))
                cost += 1.5 * np.sum((np.abs(soft[:, 0] - c[0]) < bw) & (np.abs(soft[:, 1] - c[1]) < bh))
                cost += 3000.0 * (c[0] - bw < WIN[0] or c[0] + bw > WIN[1] or c[1] - bh - 3 * PT < WIN[2] or c[1] + bh + 2 * PT > WIN[3])
                cost += 4.0 * (1 - d @ pref) + 3.0 * dist / (14 * PT)
                if best is None or cost < best[0]:
                    best = (cost, c)
        c = best[1]; placed.append(c)
        ax.text(c[0], c[1], text, color=C['ink'], fontsize=16, ha='center', va='center', zorder=12)       # no box: the text alone on the drawing


def torch_items():
    """The labels of the two tool points (preferred on the side of the torch away from the joint) and the torch as an obstacle."""
    d = unit(P2 - P1); side = proj(np.cross(d, V)); side = side / np.linalg.norm(side)
    side = side if side @ (proj(P1) - proj([0, 0, RM])) > 0 else -side
    return [(P1, '$p_1$', side), (P2, '$p_2$', side)], proj(P1 + np.linspace(0, 0.21, 30)[:, None] * d)


def fig_row(k):
    main = k in (1, 3); pt = P1 if k <= 2 else P2; a = EX if main else EZ; col = C[f'r{k}']
    R = (RM if main else RB) + (DELTA if k >= 3 else 0.0)
    shell = None
    if k == 3:
        shell = ((np.zeros(3), EX, R, -(HALF - 0.05), HALF - 0.05), col)
    if k == 4:
        shell = ((np.zeros(3), EZ, R, 0.02, RM + STUB - 0.02), col)
    img, tau = render(highlight=(0 if main else 1, col) if k <= 2 else None, shell=shell)
    fig, ax = canvas(img)
    if shell:
        hull_outline(ax, shell[0][0], shell[0][1], R, shell[0][3], shell[0][4], col)
    axis_line(ax, a, *((-HALF - 0.03, HALF + 0.03, '$a_m$') if main else (-0.02, RM + STUB + 0.05, '$a_b$')))
    foot = (pt @ a) * a; n = unit(pt - foot)
    if MODE in ('full', 'guides'):
        s = proj(np.array([foot, pt])); ax.plot(s[:, 0], s[:, 1], color=col, lw=2.0 * LW, ls=(0, (4, 2)), zorder=7)
        ax.plot(*proj(foot), 'o', ms=6 * LW, color=col, zorder=7)
    if SLIDE:                   # the normal: a dotted line from the axis through the tool point, with an open arrow head and its name
        end = normal_end(k); e2 = proj(end); dn = unit(e2 - proj(pt)); s = np.array([proj(foot), e2 - 0.012 * dn])
        ax.plot(s[:, 0], s[:, 1], color=col, lw=1.7 * LWM, ls=DOTS, dash_capstyle='round', zorder=7)
        ax.annotate('', xy=e2, xytext=e2 - 0.02 * dn, arrowprops=dict(arrowstyle='->', color=col, lw=1.5 * LWM, mutation_scale=22 * LWM, shrinkA=0, shrinkB=0), zorder=10)
    draw_torch(ax, tau, P1, P2)
    if SLIDE:
        items, obs = torch_items(); line = proj(foot) + np.linspace(0, 1, 40)[:, None] * (e2 - proj(foot))
        keep = np.repeat(np.concatenate([proj(np.array([P1, P2])), e2[None]]), 15, axis=0)        # the tool points and the arrow head stay clear
        s0, s1 = (-HALF - 0.03, HALF + 0.03) if main else (-0.02, RM + STUB + 0.05); axis = proj(np.linspace(s0, s1, 80)[:, None] * a)      # the dotted axis
        place_tags(ax, [(end, f'$n_{k}$', dn)] + items, np.concatenate([obs, line, keep, axis]), shell=shell[0] if shell else None)
    arrow(ax, pt, n, 0.075, col)
    label(ax, pt + 0.075 * n, f'$n_{k}$', pt, col, 19, dist=0.022)
    mid = foot + 0.35 * (pt - foot); label(ax, mid, f'$d_{k}$', mid + np.cross(n, V) * 0.05, col, 17, dist=0.022)
    side = np.cross(unit(P2 - P1), V) * 0.05
    label(ax, P1, '$p_1$', P1 + side, size=17); label(ax, P2, '$p_2$', P2 + side, size=17)
    Rs = dict([(1, 'R_m'), (2, 'R_b'), (3, r'R_m{+}\delta'), (4, r'R_b{+}\delta')])[k]
    header(fig, f'row {k}', col, rf'$p_{1 if k <= 2 else 2}\in\mathcal{{C}}(a_{"m" if main else "b"},\,{Rs})$',
           {1: 'torch tip on the main pipe', 2: 'torch tip on the branch pipe', 3: r'second torch point at the height $\delta$ above the main pipe',
            4: r'second torch point at the distance $\delta$ from the branch pipe'}[k])
    Rr = dict([(1, 'R_m'), (2, 'R_b'), (3, r'R_m-\delta'), (4, r'R_b-\delta')])[k]
    footer(fig, [(rf'row of $A$:  $n_{k}^{{\top}}J_{{p_{1 if k <= 2 else 2}}}$        residual:  $d_{k}-{Rr}$', col)])
    for ext in ('png',) if SLIDE else ('png', 'pdf'):
        fig.savefig(f'{OUT}/row{k}.{ext}', transparent=MODE != 'full')
    plt.close(fig); print(f'row{k}')


def fig_total(solid_seam=False):
    img, tau = render(); fig, ax = canvas(img)
    if SLIDE:                   # the two paths as dotted lines (solid_seam: the seam as a solid line)
        curve(ax, seam(PSIS, RM + DELTA, RB + DELTA), tau, C['r3'], 1.9, ls=DOTS, hidden=0.45, z=6, hide_ls=DOTS)
        curve(ax, seam(PSIS), tau, C['seam'], 4.5 if solid_seam else 2.8, ls='-' if solid_seam else DOTS, z=7, hide_ls=DOTS)
    else:
        curve(ax, seam(PSIS, RM + DELTA, RB + DELTA), tau, C['r3'], 2.2, ls=(0, (4, 2.5)), hidden=0.45, z=6)
        curve(ax, seam(PSIS), tau, C['seam'], 4.5, z=7)
        for j in GHOST:
            draw_torch(ax, tau, TIP[j], BACK[j], alpha=0.5)
    draw_torch(ax, tau, P1, P2)
    if SLIDE:
        items, obs = torch_items(); keep = np.repeat(proj(np.array([P1, P2])), 15, axis=0)
        place_tags(ax, items, np.concatenate([obs, keep, proj(seam(PSIS[::8])), proj(seam(PSIS[::8], RM + DELTA, RB + DELTA))]))
    side = np.cross(unit(P2 - P1), V) * 0.05
    label(ax, P1, '$p_1$', P1 + side, size=19); label(ax, P2, '$p_2$', P2 + side, size=19)
    header(fig, None, None, 'The composed constraint: four rows together', 'neither the seam nor the torch direction is written; both follow from the rows')
    footer(fig, [(r'saddle seam  =  rows 1 $\cap$ 2   (path of $p_1$)', C['seam']), (r'path of $p_2$  =  rows 3 $\cap$ 4   (offset $\delta$)', C['r3']),
                 (r'torch direction $p_1\!\to p_2$:  all four rows and $|p_1p_2|=L$', C['ink'])])
    name = 'total_solid_seam' if solid_seam else 'total'
    for ext in ('png',) if SLIDE else ('png', 'pdf'):
        fig.savefig(f'{OUT}/{name}.{ext}', transparent=MODE != 'full')
    plt.close(fig); print(name)


if __name__ == '__main__':
    fig_total()
    if SLIDE:
        fig_total(solid_seam=True)
    for k in (1, 2, 3, 4):
        fig_row(k)
