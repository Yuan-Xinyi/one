"""The four basic geometric sets and the eight constraint families of the paper as schematics in the format of the motivation
figure (flat grey sets with a dark outline as the pipes there, black tools with white tool points, dotted normals, 16 pt labels without a box,
dashed panels with a title card).  One sheet as wide as a 16:9 slide (33.87 cm) and every picture alone on a transparent page.
Plain numpy + matplotlib (orthographic view, painter's order); run from Yuan/Qling:
    python paper_rss/fig_family_schematic.py <dir> [width of the sheet in cm, default 33.867]
"""
import math, os, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.spatial import ConvexHull

OUT = sys.argv[1] if len(sys.argv) > 1 else 'reports/fig_family'; os.makedirs(f'{OUT}/panels', exist_ok=True)
SHEET_W = (float(sys.argv[2]) if len(sys.argv) > 2 else 33.867) / 2.54        # width of the sheet [in]
PW, PH = 2.02, 1.34                                 # one picture [in]
WIN_W = 0.43; WIN_H = WIN_W * PH / PW               # its window [m]
LWM = 2.0 * PW / 7.2                                # line-width scale of fig_seam_schematic.py (slide mode) at this picture width
SERIF = 'Tinos'                                     # metric-compatible with Times New Roman
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42})
SET = '#587683'                                     # base of the grey of all geometric sets: tint(SET) is the grey of the pipes of the motivation figure
C = dict(plane=SET, plane2=SET, sphere=SET, cyl=SET, line='#1c1c1c', cap='#5b6260', ink='#1c1c1c')
DOTS = (0, (0.05, 2.1))                             # round dots
unit = lambda x: np.asarray(x, float) / np.linalg.norm(x)
EX, EY, EZ = np.eye(3)
V = unit([0.35, -0.80, 0.50]); RIGHT = unit(np.cross(EZ, V)); UP = np.cross(V, RIGHT)       # towards the viewer, screen axes
proj = lambda P: np.stack([np.asarray(P) @ RIGHT, np.asarray(P) @ UP], -1)
tint = lambda h, w=0.30: tuple(w * np.array(matplotlib.colors.to_rgb(h)) + (1 - w) * np.ones(3))


# ---- primitives -------------------------------------------------------------------------------------------------------------
def poly(ax, P, fc, ec, z, lw=1.5):
    ax.fill(*proj(np.asarray(P)).T, fc=fc, ec=ec, lw=lw * LWM * 1.6, joinstyle='round', zorder=z)


def patch(c, e1, e2, h1, h2, lo=-1.0, hi=1.0):
    """Corners of a parallelogram about c; lo, hi cut it along e2 (in units of h2)."""
    return [c + s1 * h1 * e1 + s2 * h2 * e2 for s1, s2 in ((-1, lo), (1, lo), (1, hi), (-1, hi))]


def plane(ax, col, z=2, half=(0.165, 0.105)):
    poly(ax, patch(np.zeros(3), EX, EY, *half), tint(col), C['ink'], z)


def ring(c, a, R, s, n=181):
    th = np.linspace(0, 2 * np.pi, n); e1 = unit(np.cross(a, [0.3, 0.5, 0.8])); e2 = np.cross(a, e1)
    return c + s * a + R * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)


def cylinder(ax, a, R, half, col, z=2):
    pts = proj(np.concatenate([ring(0, a, R, -half), ring(0, a, R, half)])); h = ConvexHull(pts).vertices
    ax.fill(*pts[h].T, fc=tint(col), ec=C['ink'], lw=1.5 * LWM * 1.6, joinstyle='round', zorder=z)
    cap = proj(ring(0, a, R, half if a @ V > 0 else -half))
    ax.fill(*cap.T, fc=C['cap'], ec=C['ink'], lw=1.5 * LWM * 1.6, zorder=z + 0.1)
    s = proj(np.array([-(half + 0.035) * a, (half + 0.035) * a]))
    ax.plot(s[:, 0], s[:, 1], color=C['ink'], lw=1.9 * LWM * 1.6, ls=DOTS, dash_capstyle='round', zorder=z + 0.2)


def sphere(ax, c, R, col, z=2):
    th = np.linspace(0, 2 * np.pi, 181); s = proj(c)
    ax.fill(s[0] + R * np.cos(th), s[1] + R * np.sin(th), fc=tint(col), ec=C['ink'], lw=1.5 * LWM * 1.6, zorder=z)
    eq = ring(c, EZ, R, 0.0); front = (eq - c) @ V >= 0; q = proj(eq)             # the equator: front half solid, back half faint
    for m, al in ((front, 0.9), (~front, 0.3)):
        qq = np.where(m[:, None], q, np.nan); ax.plot(qq[:, 0], qq[:, 1], color=C['ink'], lw=1.0 * LWM * 1.6, alpha=0.75 * al, zorder=z + 0.1)
    ax.plot(*s, 'o', ms=3.2 * LWM * 1.6, color=C['ink'], zorder=z + 0.2)


def line(ax, d, half=0.20, z=3):
    s = proj(np.array([-half * d, half * d])); ax.plot(s[:, 0], s[:, 1], color=C['line'], lw=3.2 * LWM * 1.6, solid_capstyle='butt', zorder=z)


def normal(ax, A, B, col, z=6):
    """Dotted line from A to B with an open arrow head at B (page coordinates of 3-D points)."""
    a, b = proj(A), proj(B); d = unit(b - a); col = C['ink']        # all normals in the dark of the outlines
    ax.plot([a[0], b[0] - 0.008 * d[0]], [a[1], b[1] - 0.008 * d[1]], color=col, lw=1.9 * LWM * 1.6, ls=DOTS, dash_capstyle='round', zorder=z)
    ax.annotate('', xy=b, xytext=b - 0.02 * d, arrowprops=dict(arrowstyle='->', color=col, lw=1.6 * LWM * 1.6, mutation_scale=24 * LWM, shrinkA=0, shrinkB=0), zorder=z)


def dot(ax, P, z=9):
    ax.plot(*proj(P), 'o', ms=8.5 * LWM * 1.6, mfc='white', mec=C['ink'], mew=1.8 * LWM * 1.6, zorder=z)


def pen(ax, tip, d, L=0.19, z=8):
    s = proj(np.array([tip, tip + L * unit(d)])); ax.plot(s[:, 0], s[:, 1], color=C['ink'], lw=6.5 * LWM * 1.6, solid_capstyle='round', zorder=z)
    dot(ax, tip)


def box(ax, c, e, half, color, z):
    """Visible faces of an oriented box (centre c, unit axes e[0..2], half sizes)."""
    for i in range(3):
        for sg in (-1.0, 1.0):
            if sg * (e[i] @ V) <= 1e-6:
                continue
            j, k = [m for m in range(3) if m != i]
            poly(ax, [c + sg * half[i] * e[i] + sj * half[j] * e[j] + sk * half[k] * e[k] for sj, sk in ((-1, -1), (1, -1), (1, 1), (-1, 1))], color, C['ink'], z, lw=0.9)


def brush(ax, o, a, h, H=0.05):
    """Brush with the centre of its edge at o, the edge along a and the handle along h (perpendicular to a); returns the two tool points."""
    t = np.cross(a, h); e = (a, h, t)
    box(ax, o + 0.022 * h, e, (H, 0.022, 0.007), '#f3f3f1', 7)                 # bristles: their lower edge is the constrained edge
    box(ax, o + 0.053 * h, e, (H * 0.96, 0.009, 0.009), '#8c9498', 7)           # ferrule
    s = proj(np.array([o + 0.066 * h, o + 0.165 * h])); ax.plot(s[:, 0], s[:, 1], color=C['ink'], lw=6.5 * LWM * 1.6, solid_capstyle='round', zorder=8)
    p1, p2 = o - H * a, o + H * a; dot(ax, p1); dot(ax, p2)
    return p1, p2


def plate(ax, a, o):
    """Plate lying on the plane z = 0 about o with its long side along a; three tool points on its lower face."""
    b = np.cross(EZ, a); T = 0.004; e = (a, b, EZ); hx, hy = 0.085, 0.075          # thin: the points drawn on its upper face stand for the points of its lower face
    box(ax, o + T * EZ, e, (hx, hy, T), '#98a0a4', 7)
    s = proj(np.array([o + 2 * T * EZ, o + 2 * T * EZ + 0.15 * unit([0.1, 0.1, 1.0])])); ax.plot(s[:, 0], s[:, 1], color=C['ink'], lw=6.5 * LWM * 1.6, solid_capstyle='round', zorder=8)
    pts = [o + 2 * T * EZ + u * hx * a + v * hy * b for u, v in ((-0.70, -0.35), (0.70, -0.35), (-0.45, 0.35))]
    for p in pts:
        dot(ax, p)
    return pts


def tag(ax, P, text, dx, dy):
    """16 pt label at the offset (dx, dy) in points from the point P."""
    ax.annotate(text, xy=proj(P), xytext=(dx, dy), textcoords='offset points', fontsize=16, color=C['ink'], ha='center', va='center', zorder=12)


# ---- the twelve pictures ----------------------------------------------------------------------------------------------------
A_CYL = unit(0.86 * RIGHT + 0.50 * V - 0.10 * UP); R_CYL, H_CYL = 0.066, 0.17        # nearly level on the page, one end face towards the viewer
P_CYL = -0.04 * A_CYL + R_CYL * unit(np.cross(A_CYL, np.cross(0.55 * V + UP, A_CYL)))        # point on the visible side
C_SPH, R_SPH = np.zeros(3), 0.082
P_SPH = C_SPH + R_SPH * unit(0.50 * RIGHT + 0.62 * UP + 0.60 * V)
D_LINE = unit([1.0, 0.22, 0.0])
PEN = unit([0.30, -0.10, 1.0])
W_WALL = unit([0.0, 0.30, 1.0])                     # the second plane holds EX and W_WALL


def two_planes(ax, c1=C['plane'], c2=C['plane2'], w1=0.19, w2=0.37, as_line=False):
    """Two planes through the X axis (the first level, the second leaning back).  as_line: their intersection as the thick line of the line set."""
    h1, hf, hw = 0.15, 0.105, 0.095           # the near half of the level plane is deeper (room for the labels)
    poly(ax, patch(np.zeros(3), EX, W_WALL, h1, hw, -0.60, 0.0), tint(c2, w2), C['ink'], 2.0)     # lower half of the second plane
    poly(ax, patch(np.zeros(3), EX, EY, h1, hf, 0.0, 1.0), tint(c1, w1), C['ink'], 2.1)           # far half of the first plane
    poly(ax, patch(np.zeros(3), EX, W_WALL, h1, hw, 0.0, 1.0), tint(c2, w2), C['ink'], 2.2)       # upper half of the second plane
    poly(ax, patch(np.zeros(3), EX, EY, h1, hf, -1.5, 0.0), tint(c1, w1), C['ink'], 2.3)          # near half of the first plane
    s = proj(np.array([-h1 * EX, h1 * EX]))
    if as_line:
        ax.plot(s[:, 0], s[:, 1], color=C['line'], lw=3.2 * LWM * 1.6, solid_capstyle='butt', zorder=2.4)
    else:
        ax.plot(s[:, 0], s[:, 1], color=C['ink'], lw=1.4 * LWM * 1.6, zorder=2.4)


def line_set(ax):
    """The line as the intersection of two planes."""
    two_planes(ax, as_line=True)


N_WALL = unit(np.cross(EX, W_WALL))                 # normal of the second plane, on the side of the viewer


def g_plane(ax):
    plane(ax, C['plane']); p = np.array([-0.02, -0.01, 0.0]); normal(ax, p, p + 0.135 * EZ, C['plane']); dot(ax, p)
    tag(ax, p, '$p$', -16, -8); tag(ax, p + 0.135 * EZ, '$n$', 15, -5)


def g_sphere(ax):
    sphere(ax, C_SPH, R_SPH, C['sphere']); n = unit(P_SPH - C_SPH); normal(ax, C_SPH, P_SPH + 0.085 * n, C['sphere']); dot(ax, P_SPH)
    tag(ax, P_SPH, '$p$', -15, -5); tag(ax, P_SPH + 0.085 * n, '$n$', 15, -6)


def g_cyl(ax):
    cylinder(ax, A_CYL, R_CYL, H_CYL, C['cyl']); foot = (P_CYL @ A_CYL) * A_CYL; n = unit(P_CYL - foot)
    normal(ax, foot, P_CYL + 0.10 * n, C['cyl']); dot(ax, P_CYL)
    tag(ax, P_CYL, '$p$', -16, 0); tag(ax, P_CYL + 0.10 * n, '$n$', 15, -5)


def g_line(ax):
    line_set(ax); p = np.array([0.02, 0.0, 0.0])
    normal(ax, p, p + 0.075 * EZ, C['line']); normal(ax, p, p + 0.15 * N_WALL, C['line']); dot(ax, p)
    tag(ax, p, '$p$', 15, -12); tag(ax, p + 0.075 * EZ, '$n_1$', 18, -6); tag(ax, p + 0.15 * N_WALL, '$n_2$', -17, 2)


def f_pen_plane(ax):
    plane(ax, C['plane']); p = np.array([-0.03, -0.02, 0.0]); pen(ax, p, PEN); tag(ax, p, '$p_1$', -19, -5)


def f_pen_sphere(ax):
    sphere(ax, C_SPH, R_SPH, C['sphere']); n = unit(P_SPH - C_SPH); pen(ax, P_SPH, unit(n + 0.6 * EZ), L=0.15); tag(ax, P_SPH, '$p_1$', -17, -5)


def f_pen_cyl(ax):
    cylinder(ax, A_CYL, R_CYL, H_CYL, C['cyl']); n = unit(P_CYL - (P_CYL @ A_CYL) * A_CYL); pen(ax, P_CYL, unit(n + 0.45 * EZ + 0.45 * RIGHT), L=0.115)
    tag(ax, P_CYL, '$p_1$', -19, 1)


def f_pen_line(ax):
    line(ax, EX, half=0.165); p = np.array([-0.02, 0.0, 0.0]); pen(ax, p, unit([0.35, -0.45, 1.0]), L=0.18); tag(ax, p, '$p_1$', -4, -17)     # the line itself: apart from pen-two planes


def f_pen_two_planes(ax):
    two_planes(ax); p = np.array([-0.03, 0.0, 0.0]); pen(ax, p, unit([0.35, -0.45, 1.0]), L=0.18); tag(ax, p, '$p_1$', -18, -9)


def f_brush_plane(ax):
    plane(ax, C['plane'])                           # the brush edge parallel to the long side of the plane, the handle upright
    p1, p2 = brush(ax, np.array([0.0, 0.0, 0.0]), EX, EZ); tag(ax, p1, '$p_1$', -18, -3); tag(ax, p2, '$p_2$', 18, -6)


def f_plate_plane(ax):
    plane(ax, C['plane'], half=(0.165, 0.115)); p = plate(ax, EX, np.array([0.0, 0.035, 0.0]))       # the plate parallel to the sides of the plane
    tag(ax, p[0], '$p_1$', -21, 3); tag(ax, p[1], '$p_2$', 21, -3); tag(ax, p[2], '$p_3$', -4, 21)


def f_brush_line(ax):
    line_set(ax); p1, p2 = brush(ax, -0.01 * EX, EX, EZ)
    tag(ax, p1, '$p_1$', -10, -14); tag(ax, p2, '$p_2$', 8, -14)


# name, function, centre of the window on the page [m], rows
BASIC = [('Plane', g_plane, (0.0, 0.04), 1), ('Sphere', g_sphere, (0.02, 0.035), 1), ('Cylinder', g_cyl, (0.0, 0.035), 1), ('Line', g_line, (-0.0105, 0.0), 2)]
FAMILY = [('Pen–Plane', f_pen_plane, (0.0, 0.05), 1), ('Pen–Sphere', f_pen_sphere, (0.007, 0.05), 1), ('Pen–Cylinder', f_pen_cyl, (0.0, 0.046), 1), ('Pen–Line', f_pen_line, (0.0, 0.055), 2),
          ('Pen–Two Planes', f_pen_two_planes, (-0.0105, 0.01), 2), ('Brush–Plane', f_brush_plane, (0.0, 0.035), 2), ('Plate–Plane', f_plate_plane, (0.0, 0.047), 3), ('Brush–Line', f_brush_line, (-0.0105, 0.03), 4)]


def setup(ax, centre):
    ax.set_xlim(centre[0] - WIN_W / 2, centre[0] + WIN_W / 2); ax.set_ylim(centre[1] - WIN_H / 2, centre[1] + WIN_H / 2); ax.set_aspect('equal'); ax.axis('off')


def panels():
    """Every picture alone: transparent page, natural size PW x PH, 1200 dpi."""
    for name, fn, centre, _ in BASIC + FAMILY:
        fig = plt.figure(figsize=(PW, PH)); ax = fig.add_axes([0, 0, 1, 1]); setup(ax, centre); fn(ax)
        fig.savefig(f'{OUT}/panels/{name.lower().replace("–", "_").replace(" ", "_")}.png', dpi=1200, transparent=True); plt.close(fig)


def sheet():
    """All pictures in two dashed panels with title cards, as wide as the slide."""
    M, GAP, PAD, TOP, CAPH = 0.08, 0.16, 0.10, 0.50, 0.30           # outer margin, gap between the panels, inner padding, room of the title card, name line [in]
    cell_w = (SHEET_W - 2 * M - GAP - 4 * PAD) / 6; cell_h = PH * cell_w / PW + CAPH
    box_h = TOP + 2 * cell_h + PAD; H = box_h + 2 * M + 0.16
    fig = plt.figure(figsize=(SHEET_W, H)); bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, SHEET_W); bg.set_ylim(0, H); bg.axis('off')
    x0 = M
    for title, items, ncol, fc in (('Basic Geometric Sets', BASIC, 2, '#f1f1f1'), ('Constraint Families', FAMILY, 4, '#fdf3ec')):
        bw = ncol * cell_w + 2 * PAD
        bg.add_patch(Rectangle((x0, M), bw, box_h, fc=fc, ec='black', lw=1.6, ls=(0, (4.5, 3)), zorder=1))
        t = bg.text(x0 + 0.34, M + box_h, title, fontfamily=SERIF, fontweight='bold', fontsize=21, ha='left', va='center', zorder=4)
        fig.canvas.draw(); bb = t.get_window_extent().transformed(bg.transData.inverted())
        for off, col, zz in ((0.035, '#cfcfcf', 2), (0.0, 'white', 3)):               # the card of the title with its shadow
            bg.add_patch(FancyBboxPatch((bb.x0 - 0.12 + off, bb.y0 - 0.07 - off), bb.width + 0.24, bb.height + 0.14, boxstyle='square,pad=0', fc=col, ec='none', zorder=zz))
        for i, (name, fn, centre, rows) in enumerate(items):
            r, c = divmod(i, ncol); cx = x0 + PAD + c * cell_w; cy = M + PAD + (1 - r) * cell_h
            ax = fig.add_axes([cx / SHEET_W, cy / H, cell_w / SHEET_W, (cell_h - CAPH) / H]); setup(ax, centre); fn(ax)
            bg.text(cx + cell_w / 2, cy + cell_h - CAPH / 2 - 0.02, f'{name} ({rows} row{"s" if rows > 1 else ""})', fontfamily=SERIF, fontsize=14, ha='center', va='center', zorder=4)
        x0 += bw + GAP
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/sets_and_families.{ext}', dpi=600)
    fig.savefig(f'{OUT}/sets_and_families_transparent.png', dpi=600, transparent=True)
    print(f'sheet {SHEET_W * 2.54:.2f} cm x {H * 2.54:.2f} cm'); plt.close(fig)


if __name__ == '__main__':
    sheet(); panels()
