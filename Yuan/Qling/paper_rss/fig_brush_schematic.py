"""Schematic of the training constraint brush-line in the style of fig_seam_schematic.py: both end points of the brush edge
(8 cm, as in the environment) on one straight line, 2 rows each.  A second, transparent brush further along the line and
rolled about it shows the two motions that the constraint leaves to the tool.  Same view, modes and line widths as the seam figures.
    python paper_rss/fig_brush_schematic.py [full|guides|clean] [dir]
"""
import math, numpy as np
import fig_seam_schematic as F
from fig_seam_schematic import C, LW, MODE, OUT, EX, EZ, proj, unit, plt

# the brush has its own view (the line across the page, the handle in profile) and a closer window than the pipes
F.V = V = unit([-0.18, 0.88, 0.40]); F.RIGHT = unit(np.cross(-EZ, V)); F.UP = UP = np.cross(V, F.RIGHT)
F.WIN = (-0.21, 0.21, -0.055, 0.215)
H = 0.04                                       # half length of the brush edge [m]
BLUE = '#2a62b8'
A_DIR = EX                                     # direction of the line (through the origin)
U0 = unit(UP - (UP @ A_DIR) * A_DIR)           # handle direction at zero roll: perpendicular to the line, upwards on the page


def box(ax, c, e, half, color, alpha, z):
    """Visible faces of an oriented box (centre c, unit axes e[0..2], half sizes) as filled polygons."""
    for i in range(3):
        for sg in (-1.0, 1.0):
            if sg * (e[i] @ V) <= 1e-6:
                continue
            j, k = [m for m in range(3) if m != i]
            quad = np.array([c + sg * half[i] * e[i] + sj * half[j] * e[j] + sk * half[k] * e[k] for sj, sk in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            ax.fill(*proj(quad).T, fc=color, ec=C['ink'], lw=1.1 * LW, alpha=alpha, joinstyle='round', zorder=z)


def brush(ax, x0, roll, alpha=1.0):
    """Brush with its edge on the line: edge centre at x0 on the line, rolled about the line by `roll`."""
    h = math.cos(roll) * U0 + math.sin(roll) * np.cross(A_DIR, U0); t = np.cross(A_DIR, h); o = x0 * A_DIR; e = (A_DIR, h, t)
    box(ax, o + 0.019 * h, e, (H, 0.019, 0.006), '#ecd9a6', alpha, 7)             # bristles: their lower edge is the constrained edge
    box(ax, o + 0.046 * h, e, (H * 0.96, 0.008, 0.0075), '#aab1b5', alpha, 7)      # ferrule
    s = proj(np.array([o + 0.056 * h, o + 0.20 * h]))
    ax.plot(s[:, 0], s[:, 1], color=C['ink'], lw=6.5 * LW, solid_capstyle='round', alpha=alpha, zorder=8)
    p1, p2 = o - H * A_DIR, o + H * A_DIR
    for p in (p1, p2):
        ax.plot(*proj(p), 'o', ms=8 * LW, mfc='white', mec=C['ink'], mew=1.8 * LW, zorder=9, alpha=alpha)
    return p1, p2


if __name__ == '__main__':
    ny = int(round(100 * (F.WIN[3] - F.WIN[2]) / (F.WIN[1] - F.WIN[0])))
    fig, ax = F.canvas(np.zeros((ny, 100, 4)))
    s = proj(np.array([-0.26 * A_DIR, 0.26 * A_DIR])); ax.plot(s[:, 0], s[:, 1], color=BLUE, lw=3.0 * LW, solid_capstyle='butt', zorder=5)
    brush(ax, 0.105, math.radians(52), alpha=0.5)
    p1, p2 = brush(ax, -0.075, math.radians(-8))
    F.label(ax, p1, '$p_1$', p1 + 0.05 * U0, size=19); F.label(ax, p2, '$p_2$', p2 + 0.05 * U0, size=19)
    F.label(ax, 0.2 * A_DIR, '$a$', 0.2 * A_DIR - 0.05 * U0, color=BLUE, size=19)
    if MODE == 'full':
        fig.text(0.035, 0.962, 'brush–line', fontsize=19, color='white', fontweight='bold', va='center', bbox=dict(boxstyle='round,pad=0.25', fc=BLUE, ec='none'))
        fig.text(0.245, 0.962, r'$p_1,\,p_2\in\mathcal{L}(c,\,a)$', fontsize=21, color=BLUE, va='center')
        fig.text(0.035, 0.914, 'training constraint: both ends of the brush edge on one straight line', fontsize=16, color='#333333', va='center')
        fig.text(0.035, 0.075, r'rows of $A$:  $e_1^{\top}J_{p_i},\ e_2^{\top}J_{p_i}$  with $e_1, e_2\perp a$,  $i=1,2$   (4 rows)', fontsize=17, color=BLUE, va='center')
        fig.text(0.035, 0.028, 'left to the brush: sliding along the line and rolling about it', fontsize=17, color=C['ink'], va='center')
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/brush_line.{ext}', transparent=MODE != 'full')
    plt.close(fig); print('brush_line')
