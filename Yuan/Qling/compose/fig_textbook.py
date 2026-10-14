"""Figures of the textbook-style report (reports/fig_textbook/*.png).  Plain matplotlib; run as a script
(not through the compose package, which imports torch):  python compose/fig_textbook.py
"""
import os, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle, Circle, Wedge, FancyBboxPatch, Arc
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from PIL import Image

OUT = 'reports/fig_textbook'
plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'font.size': 10, 'axes.unicode_minus': False,
                     'mathtext.fontset': 'cm', 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
C = dict(blue='#2b5d9b', red='#b8433a', green='#3a8a4a', orange='#d9822b', purple='#7a4fa0', grey='#666666', light='#dfe7f2')


def arrow(ax, a, b, color='k', lw=1.6, ms=12, ls='-', z=3):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw, linestyle=ls, zorder=z))


def save(fig, name):
    path = os.path.join(OUT, name); fig.savefig(path); plt.close(fig)
    # trim white borders (3-D axes leave a lot of empty space), keep a small margin
    im = Image.open(path).convert('RGB'); a = np.asarray(im).astype(int)
    ink = (np.abs(a - 255).sum(-1) > 30); ys, xs = np.nonzero(ink)
    if len(xs):
        pad = 12; im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, a.shape[1]), min(ys.max() + pad, a.shape[0]))).save(path)
    print('wrote', name)


# ------------------------------------------------------------------ 1 tool point and point Jacobian
def fig_tool_point():
    fig, ax = plt.subplots(figsize=(7.2, 4.0)); ax.set_aspect('equal'); ax.axis('off')
    O = np.array([0.0, 0.0]); p = np.array([2.2, 2.6])
    d = np.array([1.0, -0.62]); d /= np.linalg.norm(d); nrm = np.array([-d[1], d[0]])
    # world frame
    arrow(ax, O, O + [0.7, 0], C['grey'], 1.2); arrow(ax, O, O + [0, 0.7], C['grey'], 1.2)
    ax.text(-0.2, -0.35, '$O$：世界坐标系的原点', color=C['grey'], fontsize=9)
    # last link of the arm, flange at p
    ax.plot([0.7, p[0]], [3.5, p[1]], color='#999999', lw=10, solid_capstyle='round', zorder=1)
    ax.text(0.55, 3.75, '机械臂的末端连杆', color=C['grey'], fontsize=8.5)
    # tool (a pen) from the flange along d
    tip = p + 2.1 * d
    ax.plot(*zip(p, tip), color='#8a5a2b', lw=7, solid_capstyle='butt', zorder=2)
    ax.text(*(p + 1.05 * d + 0.22 * nrm), '工具（笔）', color='#8a5a2b', fontsize=8.5, rotation=np.rad2deg(np.arctan2(d[1], d[0])), ha='center')
    ax.plot(*tip, 'o', color=C['red'], ms=8, zorder=5); ax.plot(*p, 'o', color='k', ms=4, zorder=5)
    # position vectors
    arrow(ax, O, p, C['blue'], 1.4); ax.text(*(0.5 * p + [-0.35, 0.05]), '$p$', color=C['blue'], fontsize=14)
    ax.text(*(p + [-0.15, 0.25]), '法兰', fontsize=8.5)
    arrow(ax, p, tip, C['orange'], 1.3, ls='--', z=4); ax.text(*(p + 0.6 * d - 0.42 * nrm), '$R\\,r$', color=C['orange'], fontsize=14)
    ax.text(*(tip + [-0.2, -0.45]), '$x = p + R\\,r$', color=C['red'], fontsize=13)
    # flange velocities
    arrow(ax, p, p + [0.75, 0.55], C['blue'], 1.6); ax.text(*(p + [0.8, 0.55]), '$v$', color=C['blue'], fontsize=14)
    ax.add_patch(Arc(p, 0.8, 0.8, theta1=120, theta2=400, color=C['green'], lw=1.3))
    a_end = p + 0.4 * np.array([np.cos(np.deg2rad(40)), np.sin(np.deg2rad(40))])
    arrow(ax, a_end + [0.05, -0.06], a_end + [0.0, 0.0], C['green'], 1.3, 10); ax.text(*(p + [-0.62, 0.42]), '$\\omega$', color=C['green'], fontsize=14)
    # velocity of the tool point = v + omega x (R r)
    b1 = tip + np.array([0.75, 0.55]); b2 = b1 + 0.8 * nrm
    arrow(ax, tip, b1, C['blue'], 1.2, ls='--'); ax.text(*(b1 + [0.08, -0.15]), '$v$', color=C['blue'], fontsize=12)
    arrow(ax, b1, b2, C['green'], 1.2, ls='--'); ax.text(*(b2 + [0.1, -0.05]), '$\\omega\\times(R\\,r)$', color=C['green'], fontsize=12)
    arrow(ax, tip, b2, C['red'], 2.0); ax.text(*(0.5 * (tip + b2) + [-0.45, 0.1]), '$\\dot x$', color=C['red'], fontsize=14)
    ax.set_xlim(-0.6, 6.6); ax.set_ylim(-0.7, 4.0)
    save(fig, 'fig01_tool_point.png')


# ------------------------------------------------------------------ 2 renders: same basic constraint on 1, 2, 3 points
def crop(name, box):
    im = Image.open(os.path.join(OUT, 'frames', name)); return np.asarray(im.crop(box))


def fig_tools():
    panels = [('pen_planes_last.png', (380, 40, 880, 690), '(a) 笔尖在两个平面上（等于在交线上）\n一个点、两行约束，剩 5 个自由度'),
              ('brush_plane_last.png', (330, 130, 830, 720), '(b) 刷边贴在平面上\n两个点各一行，剩 5 个自由度'),
              ('brush_line_last.png', (230, 0, 760, 610), '(c) 刷边压在直线上\n两个点各两行，剩 3 个自由度'),
              ('face_plane_last.png', (400, 120, 880, 700), '(d) 平板贴在平面上\n三个点各一行，剩 4 个自由度')]
    fig, axs = plt.subplots(1, 4, figsize=(12.6, 3.9))
    for ax, (f, box, t) in zip(axs, panels):
        ax.imshow(crop(f, box)); ax.set_title(t, fontsize=9.5); ax.axis('off')
    fig.tight_layout(); save(fig, 'fig02_tools.png')


# ------------------------------------------------------------------ 3 sets and rows
def plane_patch(ax, c, n, s=1.0, color=C['blue'], alpha=0.18):
    n = n / np.linalg.norm(n); a = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0]); a /= np.linalg.norm(a); b = np.cross(n, a)
    u, v = np.meshgrid([-s, s], [-s, s]); X = c[0] + u * a[0] + v * b[0]; Y = c[1] + u * a[1] + v * b[1]; Z = c[2] + u * a[2] + v * b[2]
    ax.plot_surface(X, Y, Z, color=color, alpha=alpha, linewidth=0, shade=False)


def ax3(ax, lim=1.1):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim); ax.set_box_aspect((1, 1, 1))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.grid(False)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_visible(False); a.line.set_color((0, 0, 0, 0))
    ax.view_init(elev=22, azim=-58)


def q3(ax, a, b, color, lw=2.0, label=None, lpos=None):
    ax.quiver(*a, *(np.asarray(b) - np.asarray(a)), color=color, lw=lw, arrow_length_ratio=0.18)
    if label:
        ax.text(*(lpos if lpos is not None else b), label, color=color, fontsize=12)


def fig_sets():
    fig = plt.figure(figsize=(11.5, 3.4))
    x = np.array([0.0, 0.0, 0.0])
    ax = fig.add_subplot(131, projection='3d'); ax3(ax)
    plane_patch(ax, x, np.array([0, 0, 1.0])); ax.scatter(*x, color=C['red'], s=30)
    q3(ax, x, [0, 0, 0.9], C['blue'], label='$n$', lpos=[0.05, 0.05, 0.95]); ax.set_title('平面：一个法向，1 行\n$n^{T}J_x\\,\\dot q = 0$', fontsize=10)
    ax = fig.add_subplot(132, projection='3d'); ax3(ax)
    ax.plot([-1, 1], [0, 0], [0, 0], color='k', lw=2.2); ax.scatter(*x, color=C['red'], s=30)
    q3(ax, x, [0, 0.9, 0], C['blue'], label='$n_1$'); q3(ax, x, [0, 0, 0.9], C['blue'], label='$n_2$')
    ax.set_title('直线：两个法向，2 行\n$n_1^{T}J_x\\,\\dot q = 0,\\ \\ n_2^{T}J_x\\,\\dot q = 0$', fontsize=10)
    ax = fig.add_subplot(133, projection='3d'); ax3(ax, 1.2)
    u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:16j]; R = 0.8; c = np.array([0, 0, -0.2])
    ax.plot_surface(c[0] + R * np.cos(u) * np.sin(v), c[1] + R * np.sin(u) * np.sin(v), c[2] + R * np.cos(v), color=C['blue'], alpha=0.15, linewidth=0)
    e = np.array([0.75, 0.0, 0.66]); e /= np.linalg.norm(e); xs = c + R * e; ax.scatter(*xs, color=C['red'], s=30, depthshade=False)
    q3(ax, xs, xs + 0.75 * e, C['blue'], label='$n$', lpos=xs + 0.8 * e + [0.05, 0, 0.05]); ax.set_title('球面：法向沿半径，随位置变化，1 行\n$n(x)^{T}J_x\\,\\dot q = 0$', fontsize=10)
    fig.tight_layout(); save(fig, 'fig03_sets.png')


# ------------------------------------------------------------------ 4 composition and equivalence
def fig_compose():
    fig = plt.figure(figsize=(10.5, 4.2))
    ax = fig.add_subplot(121, projection='3d'); ax3(ax)
    n1 = np.array([0, 1.0, 0.25]); n2 = np.array([0, -0.45, 1.0])
    plane_patch(ax, np.zeros(3), n1, color=C['green'], alpha=0.22); plane_patch(ax, np.zeros(3), n2, color=C['orange'], alpha=0.22)
    ax.plot([-1.1, 1.1], [0, 0], [0, 0], color='k', lw=2.5)
    q3(ax, np.zeros(3), 0.8 * n1 / np.linalg.norm(n1), C['green'], label='$n_a$'); q3(ax, np.zeros(3), 0.8 * n2 / np.linalg.norm(n2), C['orange'], label='$n_b$')
    ax.set_title('(a) 两个平面的交是一条直线：\n允许的速度 = 两个零空间的交', fontsize=10)
    ax = fig.add_subplot(122, projection='3d'); ax3(ax)
    ax.plot([-1.1, 1.1], [0, 0], [0, 0], color='k', lw=2.5); ax.text(1.0, 0.05, 0.08, '直线方向 $d$', fontsize=9)
    th = np.linspace(0, 2 * np.pi, 80); ax.plot(0 * th, 0.85 * np.cos(th), 0.85 * np.sin(th), color=C['grey'], lw=0.8, ls='--')
    ax.text(0, 0.6, -0.95, '垂直于 $d$ 的平面', color=C['grey'], fontsize=9)
    for (a_deg, b_deg), col, lab in (((0, 90), C['blue'], ('$n_1$', '$n_2$')), ((40, 150), C['red'], ("$n'_1$", "$n'_2$"))):
        a = np.deg2rad(a_deg); b = np.deg2rad(b_deg)
        q3(ax, np.zeros(3), 0.8 * np.array([0, np.cos(a), np.sin(a)]), col, label=lab[0]); q3(ax, np.zeros(3), 0.8 * np.array([0, np.cos(b), np.sin(b)]), col, label=lab[1])
    ax.set_title("(b) 同一条直线的两种写法：两组法向\n张成同一个平面，$N' = T\\,N$，零空间相同", fontsize=10)
    fig.tight_layout(); save(fig, 'fig04_compose.png')


# ------------------------------------------------------------------ 5 null-space projection (toy 3-D joint velocity space)
def fig_projection():
    fig = plt.figure(figsize=(5.6, 4.6)); ax = fig.add_subplot(111, projection='3d'); ax3(ax)
    a = np.array([0.25, -0.2, 1.0]); a /= np.linalg.norm(a)
    plane_patch(ax, np.zeros(3), a, s=0.95, color=C['green'], alpha=0.2)
    u = np.array([0.55, 0.45, 0.75]); Pu = u - (u @ a) * a
    q3(ax, np.zeros(3), 0.7 * a, C['blue'], label='$a$：约束行  ', lpos=0.75 * a + [-0.75, -0.2, 0.05])
    q3(ax, np.zeros(3), u, C['orange'], label='  $u$  候选速度')
    q3(ax, np.zeros(3), Pu, C['red'], label='  $P\\,u$  投影后', lpos=Pu + [0.05, 0.05, -0.12])
    ax.plot(*zip(u, Pu), color=C['grey'], ls='--', lw=1)
    ax.text(-0.9, -0.8, -0.05, '$\\ker A$：允许的关节速度', color=C['green'], fontsize=10)
    ax.set_title('关节速度空间中的投影（示意：取 3 个关节）', fontsize=10)
    save(fig, 'fig05_projection.png')


# ------------------------------------------------------------------ 6 degeneracy: three collinear points
def fig_degenerate():
    fig = plt.figure(figsize=(10.0, 3.9))
    for k, pts in enumerate((((-0.5, -0.4), (0.6, -0.3), (0.0, 0.5)), ((-0.6, 0.0), (0.0, 0.0), (0.6, 0.0)))):
        ax = fig.add_subplot(1, 2, k + 1, projection='3d'); ax3(ax, 1.0)
        plane_patch(ax, np.zeros(3), np.array([0, 0, 1.0]), s=0.95)
        P3 = np.array([[x, y, 0.0] for x, y in pts]); ax.scatter(*P3.T, color=C['red'], s=40, depthshade=False)
        if k == 0:
            ax.add_collection3d(__import__('mpl_toolkits.mplot3d.art3d', fromlist=['Poly3DCollection']).Poly3DCollection([P3], color='#8a5a2b', alpha=0.5))
            ax.set_title('三个点不共线：3 行，秩 3\n平板只能在平面内滑动与转动（3 个自由度）', fontsize=10)
        else:
            ax.plot(*P3[[0, 2]].T, color='#8a5a2b', lw=5)
            th = np.linspace(0.3, 2 * np.pi - 0.3, 60); ax.plot(0.75 + 0 * th, 0.18 * np.cos(th), 0.18 * np.sin(th) + 0.02, color=C['green'], lw=1.5)
            ax.text(0.8, 0.0, 0.3, '绕连线的转动\n不受约束', color=C['green'], fontsize=9)
            ax.set_title('三个点共线：3 行，但秩只有 2\n第三个点的位置由前两个点决定', fontsize=10)
    fig.tight_layout(); save(fig, 'fig06_degenerate.png')


# ------------------------------------------------------------------ 7 equivalence verification (data)
def fig_equivalence():
    d = np.load(os.path.join(OUT, 'data.npz'))
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.4))
    ax = axs[0]; bins = np.logspace(-9, -2, 36)
    ax.hist(np.clip(d['dP'], 1e-9, None), bins=bins, color=C['blue'], alpha=0.75, label='投影算子之差')
    ax.hist(np.clip(d['da'], 1e-9, None), bins=bins, color=C['orange'], alpha=0.6, label='策略输出之差')
    ax.set_xscale('log'); ax.set_xlabel('两种写法之差（最大元素绝对值）'); ax.set_ylabel('位形个数'); ax.legend(fontsize=8.5, frameon=False)
    ax.set_title('(a) 同一位形下两种写法的差（2048 个位形）', fontsize=9.5)
    ax = axs[1]; ax.scatter(d['dih'], np.clip(d['dP'], 1e-9, None), s=3, color=C['blue'], alpha=0.5)
    ax.set_yscale('log'); ax.set_xlabel('两个平面的二面角 [度]'); ax.set_ylabel('投影算子之差'); ax.set_title('(b) 二面角越小，差越大（阻尼伪逆）', fontsize=9.5)
    ax = axs[2]; ax.loglog(d['angles'], np.clip(d['exact'], 1e-12, None), 'o-', ms=3, color=C['green'], label='精确伪逆')
    ax.loglog(d['angles'], np.clip(d['damped'], 1e-12, None), 's-', ms=3, color=C['red'], label='阻尼伪逆（$\\varepsilon=10^{-6}$）')
    ax.axvline(33, color=C['grey'], ls='--', lw=0.8); ax.text(36, 2e-9, '实验中的\n最小二面角', fontsize=8, color=C['grey'])
    ax.set_xlabel('两行约束之间的夹角 [度]'); ax.set_ylabel('与正交化写法的投影之差（中位数）'); ax.legend(fontsize=8.5, frameon=False)
    ax.set_title('(c) 同一零空间，换一组几乎平行的行', fontsize=9.5)
    fig.tight_layout(); save(fig, 'fig07_equivalence.png')


# ------------------------------------------------------------------ 8 margins
def fig_margins():
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.6))
    ax = axs[0]; ax.set_aspect('equal'); ax.axis('off')
    ax.add_patch(Rectangle((-2, -0.6), 4, 1.2, color=C['purple'], alpha=0.12)); ax.plot([-2, 2], [0, 0], color='k', lw=2)
    ax.plot([-2, 2], [0.6, 0.6], color=C['purple'], lw=1, ls='--'); ax.plot([-2, 2], [-0.6, -0.6], color=C['purple'], lw=1, ls='--')
    x = np.array([0.6, 0.35]); ax.plot(*x, 'o', color=C['red']); ax.annotate('', xy=(0.6, 0), xytext=x, arrowprops=dict(arrowstyle='<->', color=C['blue']))
    ax.text(0.68, 0.12, '距离', color=C['blue'], fontsize=9); ax.annotate('', xy=(-1.2, 0.6), xytext=(-1.2, 0), arrowprops=dict(arrowstyle='<->', color=C['purple']))
    ax.text(-1.15, 0.22, '$r_0$', color=C['purple'], fontsize=12); ax.text(-1.95, -1.05, '$m = r_0 - \\mathrm{dist}(x, S)$', fontsize=11)
    ax.text(1.55, 0.06, '$S$', fontsize=12); ax.text(0.68, 0.42, '$x$', color=C['red'], fontsize=12)
    ax.set_title('(a) 点在直线附近（带状区域）', fontsize=10); ax.set_xlim(-2.1, 2.1); ax.set_ylim(-1.3, 1.1)
    ax = axs[1]; ax.set_aspect('equal'); ax.axis('off')
    ax.add_patch(Circle((0, 0), 0.6, color=C['orange'], alpha=0.85)); ax.add_patch(Circle((0, 0), 0.9, fill=False, ls='--', color=C['orange']))
    x = np.array([1.35, 0.75]); ax.plot(*x, 'o', color=C['red']); s = 0.6 * x / np.linalg.norm(x)
    ax.annotate('', xy=s, xytext=x, arrowprops=dict(arrowstyle='<->', color=C['blue'])); ax.text(1.05, 0.25, '距离', color=C['blue'], fontsize=9)
    ax.text(-0.15, -0.08, '$B$', fontsize=12); ax.text(-1.5, -1.25, '$m = \\mathrm{dist}(x, B) - r_0$', fontsize=11)
    ax.text(-0.95, 0.75, '虚线：$r_0$ 处的边界', color=C['orange'], fontsize=8.5); ax.text(1.42, 0.82, '$x$', color=C['red'], fontsize=12)
    ax.set_title('(b) 点与障碍物保持距离', fontsize=10); ax.set_xlim(-1.6, 1.9); ax.set_ylim(-1.4, 1.2)
    ax = axs[2]; ax.set_aspect('equal'); ax.axis('off')
    th = np.deg2rad(25); ax.add_patch(Wedge((0, 0), 1.6, 90 - 25, 90 + 25, color=C['blue'], alpha=0.15))
    arrow(ax, (0, 0), (0, 1.6), C['blue'], 1.4); ax.text(0.05, 1.62, '$c$  锥轴', color=C['blue'], fontsize=11)
    phi = np.deg2rad(12); arrow(ax, (0, 0), (1.4 * np.sin(phi), 1.4 * np.cos(phi)), C['red'], 2.0); ax.text(0.33, 1.3, '$z$  工具轴', color=C['red'], fontsize=11)
    ax.add_patch(Arc((0, 0), 0.9, 0.9, theta1=90 - 12, theta2=90, color=C['red'])); ax.text(0.05, 0.5, '$\\varphi$', color=C['red'], fontsize=11)
    ax.add_patch(Arc((0, 0), 1.4, 1.4, theta1=90, theta2=90 + 25, color=C['blue'])); ax.text(-0.42, 0.72, '$\\theta_{\\max}$', color=C['blue'], fontsize=11)
    ax.text(-1.25, -0.4, '$m = (\\theta_{\\max} - \\varphi)/\\theta_{\\max}$', fontsize=11)
    ax.set_title('(c) 工具轴在容差锥内', fontsize=10); ax.set_xlim(-1.4, 1.4); ax.set_ylim(-0.6, 1.85)
    fig.tight_layout(); save(fig, 'fig08_margins.png')


# ------------------------------------------------------------------ 9 renders with inequality constraints
def fig_ineq_render():
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.3))
    box = (300, 90, 960, 540); im = crop('pen_plane_cone_obs_wall_band_mid.png', box); ax = axs[0]; ax.imshow(im); ax.axis('off')
    def ann(xy, txt, xyt, col):
        ax.annotate(txt, xy=(xy[0] - box[0], xy[1] - box[1]), xytext=(xyt[0] - box[0], xyt[1] - box[1]), color=col, fontsize=9.5,
                    arrowprops=dict(arrowstyle='->', color=col, lw=1.1), bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
    ann((735, 262), '墙（半空间）', (800, 150), C['red'])
    ann((640, 470), '障碍球', (480, 525), C['orange'])
    ann((620, 307), '带状区域的边界', (360, 200), C['purple'])
    ann((735, 344), '容差锥的轴', (820, 420), C['blue'])
    ann((690, 440), '笔所在的平面', (740, 520), C['grey'])
    ax.set_title('(a) 笔尖在平面上，同时有容差锥、障碍球、墙和带状区域', fontsize=10)
    ax = axs[1]; ax.imshow(crop('brush_line_dyn_mid.png', (180, 60, 780, 520))); ax.axis('off')
    ax.set_title('(b) 刷边压在直线上，障碍球横穿路线（运动的障碍物）', fontsize=10)
    fig.tight_layout(); save(fig, 'fig09_ineq_render.png')


# ------------------------------------------------------------------ 10 ascent width, positive linear dependence
def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def hull_dist(G):
    """distance from the origin to the convex hull of the rows of G (projected gradient on the simplex)"""
    k = len(G); lam = np.ones(k) / k
    for _ in range(2000):
        s = lam @ G; lam = lam - 0.1 * (G @ s); lam = np.maximum(lam, 0); lam = lam / lam.sum() if lam.sum() > 0 else np.ones(k) / k
    return lam @ G


def fig_ascent():
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 4.0))
    cases = [([unit([0.3, 1]), unit([1, 0.15])], None, '(a) 两个约束：存在共同改善的方向\n$w > 0$'),
             ([unit([0, 1]), unit([0, -1])], None, '(b) 两侧的墙同时贴上：梯度相反\n$w = 0$（正线性相关）'),
             ([unit([0.3, 1]), unit([1, 0.15])], unit([-1, -0.8]), '(c) 加入进度方向：三者无共同改善方向\n$w_{\\Phi} = 0$（局部驻点）')]
    for ax, (gs, psi, title) in zip(axs, cases):
        ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45)
        ax.add_patch(Circle((0, 0), 1, fill=False, color='#cccccc', lw=0.8)); ax.plot(0, 0, 'k+', ms=8)
        G = np.array(gs + ([psi] if psi is not None else []))
        if len(G) == 2 and abs(G[0] @ G[1] + 1) > 1e-6:
            # common ascent cone {v : g_i . v > 0}
            a1 = np.arctan2(G[0][1], G[0][0]) - np.pi / 2; a2 = np.arctan2(G[1][1], G[1][0]) + np.pi / 2
            ax.add_patch(Wedge((0, 0), 1.35, np.rad2deg(a1), np.rad2deg(a2), color=C['green'], alpha=0.15))
            ax.text(0.55, 0.62, '共同改善的\n方向', color=C['green'], fontsize=9)
        if len(G) >= 2:
            ax.add_patch(Polygon(G, closed=True, fill=len(G) > 2, color=C['grey'], alpha=0.12 if len(G) > 2 else 1, lw=1.2, ls='--'))
            if len(G) == 2:
                ax.plot(*G.T, color=C['grey'], ls='--', lw=1.2)
        for i, g in enumerate(gs):
            arrow(ax, (0, 0), g, C['blue'], 1.8); ax.text(*(1.12 * g + [0.02, 0.02]), f'$\\hat g_{i + 1}$', color=C['blue'], fontsize=12)
        if psi is not None:
            arrow(ax, (0, 0), psi, C['red'], 1.8); ax.text(*(1.15 * psi + [-0.1, -0.1]), '$\\hat\\psi$', color=C['red'], fontsize=12)
        s = hull_dist(G)
        if np.linalg.norm(s) > 1e-3:
            ax.annotate('', xy=s, xytext=(0, 0), arrowprops=dict(arrowstyle='<->', color=C['orange'])); ax.text(*(0.5 * s + [0.06, -0.16]), '$w$', color=C['orange'], fontsize=12)
        ax.set_title(title, fontsize=10)
    fig.text(0.5, -0.02, '虚线围成的是各单位梯度的凸包；$w$ 是原点到凸包的距离。原点落在凸包内，就不存在同时改善所有量的方向（Gordan 定理）。', ha='center', fontsize=9.5)
    fig.tight_layout(); save(fig, 'fig10_ascent_width.png')


# ------------------------------------------------------------------ 11 the quadratic-program correction
def fig_qp():
    fig, ax = plt.subplots(figsize=(5.6, 4.6)); ax.set_aspect('equal'); ax.set_xlim(-1.6, 1.8); ax.set_ylim(-1.4, 1.8)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('零空间中的速度分量 1'); ax.set_ylabel('零空间中的速度分量 2')
    gs = [unit([0.2, 1]), unit([-1, 0.35])]; bs = [-0.15, -0.35]
    # feasible region: intersection of half-planes g.v >= b, drawn on a grid
    X, Y = np.meshgrid(np.linspace(-1.6, 1.8, 400), np.linspace(-1.4, 1.8, 400)); ok = np.ones_like(X, bool)
    for g, b in zip(gs, bs):
        ok &= g[0] * X + g[1] * Y >= b
    ax.contourf(X, Y, ok.astype(float), levels=[0.5, 1.5], colors=[C['green']], alpha=0.15)
    for g, b, lab in zip(gs, bs, ('约束 1 的边界', '约束 2 的边界')):
        t = np.array([-g[1], g[0]]); p0 = b * g; ax.plot(*np.array([p0 - 3 * t, p0 + 3 * t]).T, color=C['blue'], lw=1.2)
        arrow(ax, p0 + 0.9 * t * (1 if lab.endswith('1 的边界') else -1), p0 + 0.9 * t * (1 if lab.endswith('1 的边界') else -1) + 0.35 * g, C['blue'], 1.2, 9)
    ax.text(-0.2, 1.3, '允许的速度\n（各半平面的交）', color=C['green'], fontsize=9.5)
    v = np.array([1.3, -0.9]); ax.plot(*v, 'o', color=C['red']); ax.text(*(v + [0.06, -0.15]), '$v_{\\mathrm{cmd}}$', color=C['red'], fontsize=12)
    # nearest feasible point (brute force on the grid)
    pts = np.stack([X[ok], Y[ok]], 1); vs = pts[np.argmin(((pts - v) ** 2).sum(1))]
    ax.plot(*vs, 'o', color=C['orange']); ax.text(*(vs + [0.08, 0.05]), '$v$（修正后）', color=C['orange'], fontsize=11)
    arrow(ax, v, vs, C['orange'], 1.4, 10); ax.add_patch(Circle(v, np.linalg.norm(vs - v), fill=False, ls=':', color=C['grey']))
    ax.text(0.95, -1.3, '离 $v_{\\mathrm{cmd}}$ 最近的允许速度', color=C['grey'], fontsize=8.5)
    ax.text(-1.5, 1.6, '蓝色小箭头：裕度梯度的方向 $P g_i$', color=C['blue'], fontsize=8.5)
    save(fig, 'fig11_qp.png')


# ------------------------------------------------------------------ 12 cosine vs angle margin
def fig_cone_param():
    th = np.deg2rad(5.0); phi = np.deg2rad(np.linspace(0, 6, 300))
    mc = (np.cos(phi) - np.cos(th)) / (1 - np.cos(th)); ma = (th - phi) / th
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.5))
    ax = axs[0]; ax.plot(np.rad2deg(phi), mc, color=C['red'], label='余弦形式 $(\\cos\\varphi-\\cos\\theta_{\\max})/(1-\\cos\\theta_{\\max})$')
    ax.plot(np.rad2deg(phi), ma, color=C['blue'], label='角度形式 $(\\theta_{\\max}-\\varphi)/\\theta_{\\max}$')
    p0 = np.deg2rad(2.0); dp = np.deg2rad(3.0)
    slope = -np.sin(p0) / (1 - np.cos(th)); m0 = (np.cos(p0) - np.cos(th)) / (1 - np.cos(th))
    ax.plot(np.rad2deg([p0, p0 + dp]), [m0, m0 + slope * dp], color=C['red'], ls='--', lw=1)
    ax.plot(np.rad2deg(p0 + dp), (np.cos(p0 + dp) - np.cos(th)) / (1 - np.cos(th)), 'o', color=C['red'], ms=4)
    ax.annotate('', xy=(5.0, 0.0), xytext=(5.0, m0 + slope * dp), arrowprops=dict(arrowstyle='<->', color=C['red'], lw=1.0))
    ax.text(5.08, 0.16, '一阶预测比\n真实值高 %.2f' % (m0 + slope * dp), color=C['red'], fontsize=8.5)
    ax.axhline(0, color='k', lw=0.6); ax.axvline(5, color=C['grey'], lw=0.6, ls=':')
    ax.set_xlabel('工具轴与锥轴的夹角 $\\varphi$ [度]（容差 $\\theta_{\\max}=5^{\\circ}$）'); ax.set_ylabel('裕度 $m$'); ax.legend(fontsize=8, frameon=False, loc='lower left')
    ax.set_title('(a) 两种裕度参数化；虚线：从 2° 处走一步 3° 的一阶预测', fontsize=9.5)
    ax = axs[1]; ax.plot(np.rad2deg(phi), np.abs(np.sin(phi) / (1 - np.cos(th))) * np.deg2rad(1), color=C['red'], label='余弦形式')
    ax.plot(np.rad2deg(phi), np.ones_like(phi) / np.rad2deg(th), color=C['blue'], label='角度形式')
    ax.set_xlabel('$\\varphi$ [度]'); ax.set_ylabel('$|dm/d\\varphi|$ [每度]'); ax.legend(fontsize=8.5, frameon=False)
    ax.set_title('(b) 梯度大小：余弦形式在锥中心为零，向边界线性增大', fontsize=9.5)
    fig.tight_layout(); save(fig, 'fig12_cone_param.png')


# ------------------------------------------------------------------ 13 short-task results
def fig_results_short():
    groups = ['训练族', '两两组合', '三四个约束', '未见过的约束种类']
    rows = [('进度律，不处理不等式', [0.486, 0.245, 0.126, 0.287], '#bbbbbb'),
            ('进度律加裕度上升，不修正', [0.527, 0.481, 0.331, 0.443], '#8c8c8c'),
            ('控制器自己处理（按种类分配输入）', [0.658, 0.529, 0.385, 0.318], '#e3a46b'),
            ('控制器自己处理（软最小值合成）', [0.675, 0.565, 0.410, 0.547], C['orange']),
            ('进度律 + 环境一侧修正', [0.712, 0.646, 0.547, 0.674], '#7fa7d6'),
            ('训练出来的策略 + 环境一侧修正', [0.716, 0.657, 0.571, 0.677], C['blue'])]
    fig, ax = plt.subplots(figsize=(10.5, 3.6)); w = 0.13; x = np.arange(4)
    for i, (lab, v, col) in enumerate(rows):
        ax.bar(x + (i - 2.5) * w, v, w, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylabel('成功率（组平均）'); ax.set_ylim(0, 0.8)
    ax.legend(fontsize=8.5, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.12)); ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'fig13_results_short.png')


# ------------------------------------------------------------------ 14 failure decomposition
def fig_failures():
    fams = ['笔/平面\n+锥+障碍', '笔/平面\n+四种约束', '刷边/直线\n+四种约束', '笔/平面\n+墙+带状区域']
    law = dict(succ=[0.660, 0.456, 0.511, 0.745], stall=[532, 801, 751, 467], half=[78, 143, 56, 17], move=[84, 168, 191, 39])
    pol = dict(succ=[0.683, 0.518, 0.512, 0.739], stall=[40, 269, 40, 11], half=[20, 83, 67, 9], move=[588, 635, 893, 511])
    fig, ax = plt.subplots(figsize=(10.0, 3.6)); y = np.arange(4)
    for k, (d, lab, dy) in enumerate(((law, '进度律 + 修正', 0.2), (pol, '训练出来的策略 + 修正', -0.2))):
        s = np.array(d['succ']); a = np.array(d['stall']) / 2048; b = np.array(d['half']) / 2048; c = np.array(d['move']) / 2048
        left = np.zeros(4)
        for val, col, name in ((s, C['green'], '成功'), (a, C['red'], '停住超过一半的步数'), (b, '#e8a39c', '停住 10% 到 50% 的步数'), (c, C['orange'], '一直在动但没有走完')):
            ax.barh(y + dy, val, 0.36, left=left, color=col, label=name if k == 0 else None); left += val
        for yy in y:
            ax.text(-0.01, yy + dy, lab, ha='right', va='center', fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels(fams, fontsize=8.5); ax.tick_params(axis='y', pad=105); ax.set_xlim(0, 1.0); ax.set_xlabel('回合比例')
    ax.legend(fontsize=8, frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.15)); ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'fig14_failures.png')


# ------------------------------------------------------------------ 15 long path render
def fig_longpath_render():
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.0))
    for ax, (f, t) in zip(axs, (('longpath_mid.png', '(a) 行至路径中段'), ('longpath_last.png', '(b) 走完整条路径（1.62 米，8.2 秒）'))):
        ax.imshow(crop(f, (300, 60, 1040, 640))); ax.axis('off'); ax.set_title(t, fontsize=10)
    fig.tight_layout(); save(fig, 'fig15_longpath.png')


# ------------------------------------------------------------------ 16 long-path results
def fig_results_long():
    rows = [('论文：经典零空间控制律', 5.0, 44.5, '#bbbbbb'), ('论文：可操作度梯度法', 3.0, 41.8, '#bbbbbb'),
            ('零空间不动', 2.0, 40.9, '#dddddd'), ('裕度上升律', 52.0, 73.4, '#8c8c8c'),
            ('本接口上的策略（不修正）', 77.0, 90.9, '#9db8de'), ('论文：专门训练的策略', 87.0, 95.7, C['orange']),
            ('本接口上的策略 + 修正', 90.0, 95.7, C['blue']), ('裕度上升律，论文的环境与接口', 91.0, 96.6, '#555555'),
            ('裕度上升律 + 修正', 97.0, 99.1, '#222222')]
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.8), sharey=True); y = np.arange(len(rows))
    for ax, j, name in ((axs[0], 1, '严格成功率 [%]'), (axs[1], 2, '行程比均值 [%]')):
        ax.barh(y, [r[j] for r in rows], color=[r[3] for r in rows]); ax.set_xlim(0, 100); ax.set_xlabel(name)
        for yy, r in zip(y, rows):
            ax.text(r[j] + 1, yy, f'{r[j]:.1f}', va='center', fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_yticks(y); axs[0].set_yticklabels([r[0] for r in rows], fontsize=8.5)
    fig.tight_layout(); save(fig, 'fig16_results_long.png')


# ------------------------------------------------------------------ 0 overview block diagram
def fig_overview():
    fig, ax = plt.subplots(figsize=(11.0, 3.4)); ax.axis('off'); ax.set_xlim(0, 11); ax.set_ylim(0, 3.4)
    def box(x, y, w, h, txt, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=col, ec='#444444', lw=1)); ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=9)
    box(0.2, 1.3, 1.9, 1.0, '控制器\n（训练出来的策略\n或解析控制律）', '#f3e3d0')
    box(2.9, 1.3, 2.1, 1.0, '等式约束：\n投影到零空间\n$\\dot q = P\\,u$', C['light'])
    box(5.8, 1.3, 2.3, 1.0, '不等式约束：\n活动约束集上的\n二次规划修正', '#dcefdc')
    box(8.9, 1.3, 1.8, 1.0, '机械臂\n（关节速度）', '#eeeeee')
    arrow(ax, (2.1, 1.8), (2.9, 1.8)); ax.text(2.15, 2.0, '方向 $u$\n速度比例', fontsize=8)
    arrow(ax, (5.0, 1.8), (5.8, 1.8)); arrow(ax, (8.1, 1.8), (8.9, 1.8)); ax.text(8.15, 2.0, '$\\dot q$', fontsize=10)
    ax.plot([9.8, 9.8, 1.15, 1.15], [1.3, 0.35, 0.35, 1.3], color='#444444', lw=1); arrow(ax, (1.15, 0.6), (1.15, 1.3))
    ax.text(3.0, 0.05, '观测：关节位形、关节裕度、投影算子 $P$、投影后的进度梯度、各不等式约束的裕度与投影梯度（与约束种类无关）', fontsize=8.5)
    ax.text(2.9, 2.75, '约束的几何形式只在这两块里出现', fontsize=8.5, color='#444444'); ax.plot([2.9, 8.1], [2.65, 2.65], color='#888888', lw=0.8)
    save(fig, 'fig00_overview.png')


if __name__ == '__main__':
    for f in (fig_overview, fig_tool_point, fig_tools, fig_sets, fig_compose, fig_projection, fig_degenerate, fig_equivalence, fig_margins,
              fig_ineq_render, fig_ascent, fig_qp, fig_cone_param, fig_results_short, fig_failures, fig_longpath_render, fig_results_long):
        f()
