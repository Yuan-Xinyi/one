"""Figures of the RA-L improvement report (reports/fig_ral/*.png).  Plain matplotlib; run as a script
(not through the compose package, which imports torch):  python compose/fig_ral.py
Data: reports/fig_ral/trace_*.npz written by  python -m compose.ral_bench ... --trace  (per-control-step
joint configurations, margins, tool point and axis); the summary numbers are copied from
compose/runs/ral_matrix.log, ral_smooth.log, eval_smooth*.log.
"""
import os, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle, Wedge, FancyBboxPatch, Arc, Polygon
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from PIL import Image

OUT = 'reports/fig_ral'
plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'font.size': 10, 'axes.unicode_minus': False,
                     'mathtext.fontset': 'cm', 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
C = dict(blue='#2b5d9b', red='#b8433a', green='#3a8a4a', orange='#d9822b', purple='#7a4fa0', grey='#666666', light='#dfe7f2')
ROBOTS = ['xArm7', 'FR3', 'Cobotta', 'Luna']
# strict success S, mean ratio R, 10th percentile p10 (percent), from ral_matrix.log / ral_smooth.log
S = {'旗舰（论文记录）': [87, 95, 87, 93], '旗舰 + 修正层': [95, 96, 94, 98], '裕度上升律（满幅值）': [65, 94, 99, 1],
     '裕度上升律 + 修正层': [98, 98, 99, 97], '压幅值低通的裕度上升律 + 修正层': [99, 100, 100, 100]}
P10 = {'旗舰（论文记录）': [88.9, 100, 82.6, 100], '旗舰 + 修正层': [100, 100, 100, 100], '裕度上升律（满幅值）': [20, 100, 100, 1],
       '裕度上升律 + 修正层': [100, 100, 100, 100], '压幅值低通的裕度上升律 + 修正层': [100, 100, 100, 100]}
REV = {'旗舰（论文记录）': [0.097, 0.093, 0.000, 0.100], '旗舰 + 修正层': [0.098, 0.090, 0.000, 0.108],
       '裕度上升律 + 修正层': [1.292, 0.916, 0.552, 7.792], '压幅值低通的裕度上升律 + 修正层': [0.704, 0.398, 0.000, 1.678]}
TERMS = {'xArm7': ({'cone': 6, 'jl': 7}, {'cone': 3, 'jl': 2}), 'FR3': ({'cone': 2, 'jl': 3}, {'cone': 4}),
         'Cobotta': ({'cone': 11, 'jl': 2}, {'cone': 4, 'jl': 2}), 'Luna': ({'collision': 4, 'cone': 3}, {'collision': 2})}
COLS = {'旗舰（论文记录）': '#9a9a9a', '旗舰 + 修正层': C['blue'], '裕度上升律（满幅值）': '#e7c3a0', '裕度上升律 + 修正层': C['orange'],
        '压幅值低通的裕度上升律 + 修正层': C['green']}
TERM_NAME = {2: '自碰撞', 3: '出锥', 4: '关节限位', 6: '横向偏差'}
M_SAFE = 0.1


def arrow(ax, a, b, color='k', lw=1.6, ms=12, ls='-', z=3):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw, linestyle=ls, zorder=z))


def save(fig, name):
    path = os.path.join(OUT, name); fig.savefig(path); plt.close(fig)
    im = Image.open(path).convert('RGB'); a = np.asarray(im).astype(int)
    ink = (np.abs(a - 255).sum(-1) > 30); ys, xs = np.nonzero(ink)
    if len(xs):
        pad = 12; im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, a.shape[1]), min(ys.max() + pad, a.shape[0]))).save(path)
    print('wrote', name)


def load(name):
    return np.load(os.path.join(OUT, name))


# ------------------------------------------------------------------ 0 pipeline of the paper, with and without the layer
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11.5, 5.0)); ax.axis('off'); ax.set_xlim(0, 11.5); ax.set_ylim(0, 5.0)

    def box(x, y, w, h, txt, col, fs=9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=col, ec='#444444', lw=1)); ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs)
    # row 1: the paper
    y1 = 3.3; ax.text(0.1, 4.55, '(a) 论文的控制周期（每 50 毫秒一次）', fontsize=10.5)
    box(0.2, y1, 1.9, 0.9, '策略网络\n$u = \\pi(o)$', '#f3e3d0')
    box(2.6, y1, 2.2, 0.9, '投影到零空间\n$\\hat\\xi = P_N u / \\|P_N u\\|$', C['light'])
    box(5.3, y1, 2.3, 0.9, '按关节速度上限定幅值\n$\\xi = \\rho\\,\\alpha_{\\mathrm{feas}}\\,\\hat\\xi$', C['light'])
    box(8.1, y1, 1.6, 0.9, '合成\n$\\dot q = \\dot q_{\\mathrm{task}} + \\xi$', '#eeeeee')
    box(10.1, y1, 1.2, 0.9, '机械臂', '#eeeeee')
    for a, b in ((2.1, 2.6), (4.8, 5.3), (7.6, 8.1), (9.7, 10.1)):
        arrow(ax, (a, y1 + 0.45), (b, y1 + 0.45))
    # row 2: with the layer
    y2 = 1.2; ax.text(0.1, 2.45, '(b) 加入活动约束修正层之后（策略、投影、幅值规则都不变）', fontsize=10.5)
    box(0.2, y2, 1.9, 0.9, '策略网络\n$u = \\pi(o)$', '#f3e3d0')
    box(2.6, y2, 2.2, 0.9, '投影到零空间\n$\\hat\\xi = P_N u / \\|P_N u\\|$', C['light'])
    box(5.3, y2, 2.3, 0.9, '按关节速度上限定幅值\n$\\xi = \\rho\\,\\alpha_{\\mathrm{feas}}\\,\\hat\\xi$', C['light'])
    box(8.1, y2 - 0.05, 1.6, 1.0, '修正层\n$\\xi \\to \\xi\'$\n（二次规划）', '#dcefdc', 9.5)
    box(10.1, y2, 1.2, 0.9, '机械臂', '#eeeeee')
    for a, b in ((2.1, 2.6), (4.8, 5.3), (7.6, 8.1), (9.7, 10.1)):
        arrow(ax, (a, y2 + 0.45), (b, y2 + 0.45))
    ax.text(8.9, y2 - 0.62, '输入：$\\xi$、四类裕度 $m_i$ 及梯度 $g_i$、漂移 $d_i$\n输出：$\\xi\'$，再合成 $\\dot q = \\dot q_{\\mathrm{task}} + \\xi\'$', ha='center', fontsize=8.2, color='#2f5f2f')
    ax.add_patch(Rectangle((8.0, y2 - 0.15), 1.8, 1.3, fill=False, ec=C['green'], lw=1.2, ls='--'))
    ax.text(0.2, 0.05, '观测 $o$（关节位形、任务向量、四个裕度、上一步执行的运动）在两种情形下完全相同；修正层不出现在训练里，只在部署时加。', fontsize=8.5, color='#444444')
    save(fig, 'fig00_pipeline.png')


# ------------------------------------------------------------------ 1 the four margins of the paper's constraints
def fig_margins4():
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.4))
    ax = axs[0]; ax.set_aspect('equal'); ax.axis('off')
    ax.add_patch(Wedge((0, 0), 1.6, 60, 120, color=C['blue'], alpha=0.15)); arrow(ax, (0, 0), (0, 1.6), C['blue'], 1.4); ax.text(0.05, 1.62, '$n$  锥轴', color=C['blue'], fontsize=10)
    phi = np.deg2rad(18); arrow(ax, (0, 0), (1.4 * np.sin(phi), 1.4 * np.cos(phi)), C['red'], 2.0); ax.text(0.5, 1.3, '$z(q)$  工具轴', color=C['red'], fontsize=10)
    ax.add_patch(Arc((0, 0), 0.9, 0.9, theta1=90 - 18, theta2=90, color=C['red'])); ax.text(0.08, 0.5, '$\\varphi$', color=C['red'], fontsize=11)
    ax.add_patch(Arc((0, 0), 1.4, 1.4, theta1=90, theta2=120, color=C['blue'])); ax.text(-0.5, 0.75, '$\\theta_{\\max}$', color=C['blue'], fontsize=11)
    ax.text(-1.35, -0.45, '$m_{\\mathrm{cone}} = (\\theta_{\\max}-\\varphi)/\\theta_{\\max}$', fontsize=10)
    ax.set_title('(a) 姿态锥', fontsize=10); ax.set_xlim(-1.5, 1.5); ax.set_ylim(-0.6, 1.85)
    ax = axs[1]; ax.set_aspect('equal'); ax.axis('off')
    s = np.linspace(-1.8, 1.8, 100); yc = 0.25 * np.sin(1.2 * s)
    ax.fill_between(s, yc - 0.5, yc + 0.5, color=C['purple'], alpha=0.12); ax.plot(s, yc, color='k', lw=2); ax.plot(s, yc + 0.5, color=C['purple'], ls='--', lw=1); ax.plot(s, yc - 0.5, color=C['purple'], ls='--', lw=1)
    x0 = 0.4; y0 = 0.25 * np.sin(1.2 * x0); ax.plot(x0, y0 + 0.3, 'o', color=C['red']); ax.annotate('', xy=(x0, y0), xytext=(x0, y0 + 0.3), arrowprops=dict(arrowstyle='<->', color=C['blue']))
    ax.text(x0 + 0.08, y0 + 0.1, '横向偏差', color=C['blue'], fontsize=9); ax.text(x0 + 0.1, y0 + 0.36, '$p(q)$', color=C['red'], fontsize=10)
    ax.annotate('', xy=(-1.3, 0.25 * np.sin(-1.56) + 0.5), xytext=(-1.3, 0.25 * np.sin(-1.56)), arrowprops=dict(arrowstyle='<->', color=C['purple'])); ax.text(-1.25, 0.05, '2 cm', color=C['purple'], fontsize=9)
    ax.text(1.5, 0.45, '路径', fontsize=10); ax.text(-1.8, -1.0, '$m_{\\mathrm{lat}} = (2\\,\\mathrm{cm} - $横向偏差$)/2\\,\\mathrm{cm}$', fontsize=10)
    ax.set_title('(b) 横向安全网', fontsize=10); ax.set_xlim(-1.9, 1.9); ax.set_ylim(-1.2, 1.0)
    ax = axs[2]; ax.set_aspect('equal'); ax.axis('off')
    for (a, b, col) in (((-1.2, -0.3), (0.2, 0.9), '#999999'), ((0.1, -0.9), (1.3, -0.1), '#999999')):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=22, solid_capstyle='round', alpha=0.55)
    ax.annotate('', xy=(0.05, 0.42), xytext=(0.55, -0.42), arrowprops=dict(arrowstyle='<->', color=C['blue'])); ax.text(0.45, 0.1, '最小间隙', color=C['blue'], fontsize=9)
    ax.text(-1.5, 0.95, '连杆 $i$', fontsize=9); ax.text(1.0, -0.75, '连杆 $j$', fontsize=9)
    ax.text(-1.6, -1.35, '$m_{\\mathrm{coll}} = $最小间隙$/5\\,\\mathrm{cm}$', fontsize=10)
    ax.set_title('(c) 连杆自碰撞', fontsize=10); ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.5, 1.2)
    ax = axs[3]; ax.axis('off')
    ax.add_patch(Rectangle((-1.5, -0.25), 3.0, 0.5, fc='#eeeeee', ec='#444444')); ax.add_patch(Rectangle((-1.5, -0.25), 0.3, 0.5, fc=C['red'], alpha=0.25)); ax.add_patch(Rectangle((1.2, -0.25), 0.3, 0.5, fc=C['red'], alpha=0.25))
    ax.plot(0.85, 0, 'o', color=C['red']); ax.text(0.78, 0.33, '$q_j$', color=C['red'], fontsize=10)
    ax.text(-1.55, -0.6, '$q_{\\min,j}$', fontsize=9); ax.text(1.25, -0.6, '$q_{\\max,j}$', fontsize=9); ax.text(-0.1, -0.6, '$q_{\\mathrm{mid}}$', fontsize=9); ax.plot([0, 0], [-0.25, 0.25], color='#444444', lw=0.8)
    ax.annotate('', xy=(1.5, 0.12), xytext=(0.85, 0.12), arrowprops=dict(arrowstyle='<->', color=C['blue'])); ax.text(0.95, 0.15, '到边界', color=C['blue'], fontsize=8)
    ax.text(-1.55, 0.6, '阴影：行程的 10%，裕度在这里降到 1 以下', fontsize=8, color=C['red'])
    ax.text(-1.6, -1.2, '$m_{\\mathrm{jl},j} = \\frac{1-|q_j-q_{\\mathrm{mid}}|/q_{\\mathrm{half}}}{0.1}$', fontsize=10)
    ax.set_title('(d) 关节运动范围（每个关节一行）', fontsize=10); ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.5, 1.0)
    fig.tight_layout(); save(fig, 'fig01_margins4.png')


# ------------------------------------------------------------------ 2 the correction as a projection in the null space
def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def fig_qp():
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.4))
    for k, ax in enumerate(axs):
        ax.set_aspect('equal'); ax.set_xlim(-1.6, 1.8); ax.set_ylim(-1.4, 1.8); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel('零空间中的速度分量 1'); ax.set_ylabel('零空间中的速度分量 2' if k == 0 else '')
    # (a) far from every boundary: the box is the only constraint, nothing changes
    ax = axs[0]
    ax.add_patch(Polygon([(-1.3, -1.1), (1.5, -1.1), (1.5, 1.4), (-1.3, 1.4)], closed=True, fc=C['light'], ec=C['blue'], lw=1.2, alpha=0.6))
    ax.text(-1.2, 1.45, '论文的容许集 $U(q)$：关节速度上限给出的多面体', color=C['blue'], fontsize=8.5)
    v = np.array([0.9, -0.5]); ax.plot(*v, 'o', color=C['red']); ax.text(*(v + [0.06, -0.2]), '$\\xi$', color=C['red'], fontsize=12); arrow(ax, (0, 0), v, C['red'], 1.3, 10)
    ax.text(-1.4, -1.32, '(a) 离各个约束边界都远：四个裕度条件都不起作用，$\\xi\'=\\xi$', fontsize=9)
    # (b) two margins small: two half-planes cut the polytope; the command is projected onto the cut set
    ax = axs[1]
    ax.add_patch(Polygon([(-1.3, -1.1), (1.5, -1.1), (1.5, 1.4), (-1.3, 1.4)], closed=True, fc='none', ec=C['blue'], lw=1.2, ls=':'))
    gs = [unit([0.2, 1]), unit([-1, 0.35])]; bs = [-0.15, -0.35]
    X, Y = np.meshgrid(np.linspace(-1.6, 1.8, 400), np.linspace(-1.4, 1.8, 400)); ok = (X > -1.3) & (X < 1.5) & (Y > -1.1) & (Y < 1.4)
    for g, b in zip(gs, bs):
        ok &= g[0] * X + g[1] * Y >= b
    ax.contourf(X, Y, ok.astype(float), levels=[0.5, 1.5], colors=[C['green']], alpha=0.18)
    for g, b, sgn, lab in zip(gs, bs, (1, -1), ('锥裕度的条件', '限位裕度的条件')):
        t = np.array([-g[1], g[0]]); p0 = b * g; ax.plot(*np.array([p0 - 3 * t, p0 + 3 * t]).T, color=C['green'], lw=1.3)
        q0 = p0 + 0.9 * t * sgn; arrow(ax, q0, q0 + 0.35 * g, C['green'], 1.2, 9); ax.text(*(q0 + 0.4 * g + [0.02, 0.02]), lab, color=C['green'], fontsize=8.5)
    v = np.array([1.3, -0.9]); ax.plot(*v, 'o', color=C['red']); ax.text(*(v + [-0.25, 0.1]), '$\\xi$', color=C['red'], fontsize=12)
    pts = np.stack([X[ok], Y[ok]], 1); vs = pts[np.argmin(((pts - v) ** 2).sum(1))]
    ax.plot(*vs, 'o', color=C['orange']); ax.text(*(vs + [0.08, 0.05]), '$\\xi\'$', color=C['orange'], fontsize=12)
    arrow(ax, v, vs, C['orange'], 1.4, 10); ax.add_patch(Circle(v, np.linalg.norm(vs - v), fill=False, ls=':', color=C['grey']))
    ax.text(-1.45, 1.45, '绿色：满足 $g_i^{T}(\\dot q_{\\mathrm{task}}+\\xi) + d_i \\geq -\\alpha(m_i - m_{\\mathrm{safe}})$ 的部分', color=C['green'], fontsize=8.5)
    ax.text(-1.4, -1.32, '(b) 两个裕度接近安全值：各加一个半平面，$\\xi\'$ 是离 $\\xi$ 最近的允许速度', fontsize=9)
    fig.tight_layout(); save(fig, 'fig02_qp.png')


# ------------------------------------------------------------------ 3 the cone axis turns along a curved path: external drift
def fig_drift():
    d = load('trace_xarm7.npz'); Lr = d['L']; pn = d['path_nrm']; pp = d['path_pts']
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.8))
    ax = axs[0]; ax.set_aspect('equal'); ax.axis('off')
    s = np.linspace(0, 1, 200); cx = 2.6 * s - 1.3; cy = 0.9 * np.sin(2.4 * s) - 0.3
    ax.plot(cx, cy, color='k', lw=2); ax.text(1.2, 0.35, '路径', fontsize=10)
    for si, col in ((0.3, '#8aa6c8'), (0.62, C['blue'])):
        i = int(si * 199); tx, ty = cx[i + 1] - cx[i - 1], cy[i + 1] - cy[i - 1]; nn = unit([-ty, tx]); c = np.array([cx[i], cy[i]])
        ax.add_patch(Wedge(c, 1.0, np.degrees(np.arctan2(nn[1], nn[0])) - 30, np.degrees(np.arctan2(nn[1], nn[0])) + 30, color=col, alpha=0.15))
        arrow(ax, c, c + 0.95 * nn, col, 1.4); ax.plot(*c, 'o', color='k', ms=4)
        z = unit([0.05, 1.0]); arrow(ax, c, c + 0.85 * z, C['red'], 1.8)
    ax.text(-0.95, 1.05, '$n(s_1)$', color='#8aa6c8', fontsize=10); ax.text(0.55, 0.9, '$n(s_2)$', color=C['blue'], fontsize=10); ax.text(-0.25, 1.2, '$z$（工具轴不动）', color=C['red'], fontsize=10)
    ax.text(-1.5, -1.5, '手臂不动，工具轴 $z$ 不变；沿路径前进时锥轴 $n(s)$ 转动，夹角 $\\varphi$ 和锥裕度仍在变。', fontsize=9)
    ax.set_xlim(-1.5, 1.6); ax.set_ylim(-1.6, 1.4); ax.set_title('(a) 锥轴随弧长转动', fontsize=10)
    ax = axs[1]
    rates = []
    for k in range(pn.shape[0]):
        n = pn[k]; m = int(min(Lr[k] / 0.01, n.shape[0] - 2)); c = np.clip((n[1:m + 1] * n[:m]).sum(-1), -1, 1); rates.append(np.degrees(np.arccos(c)) / 0.01 * 0.2)
    allr = np.concatenate(rates); ax.hist(allr, bins=60, range=(0, 60), color=C['blue'], alpha=0.8)
    ax.set_xlabel('锥轴的转动角速率 [度/秒]（路径以 0.2 m/s 走过，xArm7 的 100 条关节游走路径）'); ax.set_ylabel('路径样点数')
    ax.set_title('(b) 真实路径上的转动速率；中位数 %.1f 度/秒，第 90 百分位 %.1f 度/秒' % (np.median(allr), np.percentile(allr, 90)), fontsize=9.5)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); save(fig, 'fig03_drift.png')


# ------------------------------------------------------------------ 4 margins along one task: flagship exits the cone, the layer holds it
def pick_task(d, a='flagship', b='flagship+clip', reason=3):
    ta, tb = d[a + '/term'], d[b + '/term']; idx = np.nonzero((ta == reason) & (tb < 0))[0]
    if len(idx) == 0:
        idx = np.nonzero((ta >= 0) & (tb < 0))[0]
    # the one where the flagship got furthest (long common prefix)
    return int(idx[np.argmax(d[a + '/stroke'][idx])])


def series(d, key, k):
    m = d[key + '/m'][k]; al = d[key + '/alive'][k]; T = int(al.sum()) + 1
    return m[:T], T


def fig_trace():
    d = load('trace_xarm7.npz'); k = pick_task(d); dt = float(d['dt'])
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9), sharey=True)
    for ax, key, title in zip(axs, ('flagship', 'flagship+clip'), ('(a) 旗舰策略：', '(b) 旗舰策略 + 修正层：')):
        m, T = series(d, key, k); t = np.arange(T) * dt
        ax.plot(t, m[:, 0], color=C['blue'], lw=1.6, label='锥 $m_{\\mathrm{cone}}$'); ax.plot(t, m[:, 1], color=C['purple'], lw=1.2, label='横向安全网 $m_{\\mathrm{lat}}$')
        ax.plot(t, m[:, 2], color=C['grey'], lw=1.2, label='自碰撞 $m_{\\mathrm{coll}}$'); ax.plot(t, m[:, 3:].min(1), color=C['red'], lw=1.6, label='最小的关节限位裕度 $\\min_j m_{\\mathrm{jl},j}$')
        ax.axhline(M_SAFE, color='k', ls='--', lw=0.8); ax.axhline(0, color='k', lw=0.8); ax.text(t[-1] * 0.02, M_SAFE + 0.03, '$m_{\\mathrm{safe}}=0.1$', fontsize=8.5)
        term = int(d[key + '/term'][k]); st = float(d[key + '/stroke'][k]); L = float(d['L'][k])
        ax.set_title(title + ('走完 %.2f m 的路径' % L if term < 0 else '%.2f 秒时%s终止，走了 %.2f / %.2f m' % (t[-1], TERM_NAME.get(term, '?'), st, L)), fontsize=10)
        ax.set_xlabel('时间 [秒]'); ax.set_ylim(-0.1, 1.6); ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('裕度（1 = 远离边界，0 = 边界）'); axs[1].legend(fontsize=8, frameon=False, loc='upper right')
    fig.tight_layout(); save(fig, 'fig04_trace.png')
    return k


# ------------------------------------------------------------------ 5 the same task in 3-D: path, tool axis, cone axis
def fig_task3d(k):
    d = load('trace_xarm7.npz'); dt = float(d['dt']); L = float(d['L'][k]); pp = d['path_pts'][k]; n_pts = int(min(L / 0.01, pp.shape[0] - 1))
    fig = plt.figure(figsize=(11.5, 4.6))
    for i, (key, title) in enumerate((('flagship', '(a) 旗舰策略'), ('flagship+clip', '(b) 旗舰策略 + 修正层'))):
        ax = fig.add_subplot(1, 2, i + 1, projection='3d'); al = d[key + '/alive'][k]; T = int(al.sum()) + 1
        p = d[key + '/p'][k][:T]; z = d[key + '/z'][k][:T]; n = d[key + '/n'][k][:T]
        ax.plot(pp[:n_pts, 0], pp[:n_pts, 1], pp[:n_pts, 2], color='k', lw=1.2, label='路径')
        step = max(1, T // 14); sc = 0.06
        for j in range(0, T, step):
            ax.quiver(*p[j], *(sc * n[j]), color=C['blue'], lw=1.0, arrow_length_ratio=0.25)
            ax.quiver(*p[j], *(sc * z[j]), color=C['red'], lw=1.4, arrow_length_ratio=0.25)
        ax.plot(p[:, 0], p[:, 1], p[:, 2], color=C['orange'], lw=0.8, alpha=0.8)
        term = int(d[key + '/term'][k])
        if term >= 0:
            ax.scatter(*p[-1], color=C['red'], s=40, marker='x'); ax.text(*p[-1], '  %s终止' % TERM_NAME.get(term, ''), color=C['red'], fontsize=9)
        ax.set_title(title, fontsize=10); ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]'); ax.set_zlabel('z [m]')
        lo = pp[:n_pts].min(0) - 0.08; hi = pp[:n_pts].max(0) + 0.08; c = (lo + hi) / 2; r = (hi - lo).max() / 2
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r); ax.view_init(elev=22, azim=-55)
    fig.text(0.5, 0.01, '黑线：规定的路径；蓝色箭头：锥轴 $n(s)$（任务给定）；红色箭头：工具轴 $z(q)$（手臂的姿态）；两者夹角超过 $\\theta_{\\max}=30^{\\circ}$ 即出锥。', ha='center', fontsize=9)
    save(fig, 'fig05_task3d.png')


# ------------------------------------------------------------------ 6 the four-robot matrix
def fig_matrix():
    keys = list(S); fig, axs = plt.subplots(1, 2, figsize=(12.5, 3.8)); x = np.arange(4); w = 0.16
    for ax, D, lab, lo in zip(axs, (S, P10), ('严格成功率 S [%]', '行程比第 10 百分位 [%]'), (0, 0)):
        for i, kk in enumerate(keys):
            b = ax.bar(x + (i - 2) * w, D[kk], w, color=COLS[kk], label=kk)
            for xi, v in zip(x + (i - 2) * w, D[kk]):
                ax.text(xi, v + 1, '%g' % v, ha='center', fontsize=6.5, rotation=90 if v < 30 else 0)
        ax.set_xticks(x); ax.set_xticklabels(ROBOTS); ax.set_ylabel(lab); ax.set_ylim(lo, 112); ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_title('(a) 走完整条路径的任务比例', fontsize=10); axs[1].set_title('(b) 最差的 10% 任务走完的比例', fontsize=10)
    axs[0].legend(fontsize=8, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(1.05, -0.12))
    save(fig, 'fig06_matrix.png')


# ------------------------------------------------------------------ 7 termination reasons, flagship vs flagship + layer
def fig_terms():
    fig, ax = plt.subplots(figsize=(9.5, 3.2)); x = np.arange(4); w = 0.34
    cols = {'cone': C['blue'], 'jl': C['red'], 'collision': C['grey']}; names = {'cone': '出锥', 'jl': '关节限位', 'collision': '自碰撞'}
    seen = set()
    for i, (lab, off) in enumerate((('旗舰', -w / 2 - 0.02), ('旗舰 + 修正层', w / 2 + 0.02))):
        for xi, r in enumerate(ROBOTS):
            bot = 0
            for kk, v in TERMS[r][i].items():
                ax.bar(xi + off, v, w, bottom=bot, color=cols[kk], label=names[kk] if kk not in seen else None, alpha=1.0 if i else 0.45); seen.add(kk); bot += v
            ax.text(xi + off, bot + 0.3, '%d' % bot, ha='center', fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(ROBOTS); ax.set_ylabel('未走完的任务数（共 100）'); ax.set_ylim(0, 16)
    ax.text(-0.45, 14.8, '每组左柱（淡色）：旗舰；右柱（深色）：旗舰 + 修正层', fontsize=9); ax.legend(fontsize=9, frameon=False, loc='upper right'); ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'fig07_terms.png')


# ------------------------------------------------------------------ 8 success vs smoothness
def fig_scatter():
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); mk = ['o', 's', '^', 'D']
    for kk in REV:
        for r in range(4):
            ax.scatter(REV[kk][r], S[kk][r], color=COLS[kk], marker=mk[r], s=55, edgecolor='k', lw=0.5, zorder=3, label=kk if r == 0 else None)
    learned = [(2.443, 90, '无动作观测、无惩罚'), (0.81, 88, '权重 0.5'), (0.738, 83, '权重 0.5，3 亿步、宽 2048'), (0.415, 77, '权重 1.0'), (0.24, 63, '权重 2.0')]
    for rv, s, lab in learned:
        ax.scatter(rv, s, color='white', marker='o', s=45, edgecolor=C['purple'], lw=1.3, zorder=3)
    ax.scatter([], [], color='white', marker='o', s=45, edgecolor=C['purple'], lw=1.3, label='新接口上训练的策略 + 修正层（xArm7，一亿步）')
    for rv, s, lab in learned:
        ax.annotate(lab, (rv, s), xytext=(5, -3), textcoords='offset points', fontsize=7, color=C['purple'])
    ax.scatter(0.0, 5, color='#444444', marker='o', s=40, zorder=3); ax.annotate('论文的经典零空间律（xArm7）', (0.0, 5), xytext=(6, 2), textcoords='offset points', fontsize=7.5, color='#444444')
    ax.set_xscale('symlog', linthresh=0.05); ax.set_xlim(-0.01, 12); ax.set_ylim(0, 105)
    ax.set_xlabel('抖动：关节速度每秒反向次数（每关节，0.1 秒采样；越小越平滑）'); ax.set_ylabel('严格成功率 S [%]')
    ax.text(0.06, 30, '标记形状：○ xArm7  □ FR3  △ Cobotta  ◇ Luna', fontsize=8.5)
    ax.legend(fontsize=7.5, frameon=False, loc='lower right'); ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'fig08_scatter.png')


# ------------------------------------------------------------------ 9 joint velocity of one joint: flagship vs margin law
def fig_qdot(k):
    d = load('trace_xarm7.npz'); ds = load('trace_xarm7_smooth.npz'); dt = float(d['dt'])
    fig, axs = plt.subplots(3, 1, figsize=(10.5, 5.4), sharex=True)
    rows = ((d, 'flagship+clip', '旗舰 + 修正层'), (d, 'margin+clip', '裕度上升律 + 修正层（满幅值）'), (ds, 'margin+clip cap0.3 lp0.8', '压幅值到 0.3、低通 0.8 的裕度上升律 + 修正层'))
    for ax, (dd, key, lab) in zip(axs, rows):
        q = dd[key + '/q'][k]; al = dd[key + '/alive'][k]; T = int(al.sum()); qd = np.diff(q[:T + 1], axis=0) / dt; t = np.arange(len(qd)) * dt
        tmax = min(6.0, t[-1]); sel = t <= tmax; j = int(np.argmax(np.abs(qd[sel]).mean(0)))
        for jj in range(q.shape[1]):
            ax.plot(t[sel], qd[sel, jj], color='#bbbbbb', lw=0.6)
        ax.plot(t[sel], qd[sel, j], color=C['blue'] if 'flagship' in key else C['orange'], lw=1.3)
        ax.axhline(0, color='k', lw=0.5); ax.set_ylabel('$\\dot q$ [rad/s]'); ax.set_title(lab + '（彩色：动得最多的关节 %d）' % (j + 1), fontsize=9.5, loc='left'); ax.spines[['top', 'right']].set_visible(False)
    axs[-1].set_xlabel('时间 [秒]（同一条任务的前 6 秒；灰色：其余关节）')
    fig.tight_layout(); save(fig, 'fig09_qdot.png')


# ------------------------------------------------------------------ 10 why the classical law fails: the gate and the centering pull
def fig_gate():
    phi = np.linspace(0, 40, 400); gate = np.clip((phi - 30) / 8, 0, 1)
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.5))
    ax = axs[0]; ax.plot(phi, gate, color=C['red'], lw=1.8, label='论文经典律的门限 $g(\\varphi)=\\mathrm{clip}((\\varphi-\\theta_{\\max})/8^{\\circ},0,1)$')
    mc = np.clip((30 - phi) / 30, 0, None); tau = 0.1; others = np.array([0.6, 0.8, 0.9])
    w = np.exp(-mc / tau) / (np.exp(-mc / tau) + np.exp(-others / tau).sum()); ax.plot(phi, w, color=C['blue'], lw=1.8, label='最差裕度上升律里锥项的权重（软最小值，$\\tau=0.1$；其余裕度 0.6/0.8/0.9）')
    ax.axvspan(30, 40, color=C['red'], alpha=0.08); ax.text(30.5, 0.5, '出锥，\n已经终止', color=C['red'], fontsize=9); ax.axvline(30, color='k', lw=0.8, ls='--')
    ax.set_xlabel('工具轴与锥轴的夹角 $\\varphi$ [度]'); ax.set_ylabel('该项的权重'); ax.set_ylim(-0.03, 1.05); ax.legend(fontsize=7.5, frameon=False, loc='upper left'); ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('(a) 姿态项什么时候起作用', fontsize=10)
    ax = axs[1]; qb = np.linspace(-1, 1, 400)
    ax.plot(qb, -0.4 * qb / 2, color=C['red'], lw=1.8, label='论文经典律：$-k_{\\mathrm{jl}}(q-q_{\\mathrm{mid}})/(q_{\\max}-q_{\\min})$，处处线性')
    m = np.clip((1 - np.abs(qb)) / 0.1, 0, None); w = np.exp(-m / 0.1) / (np.exp(-m / 0.1) + np.exp(-np.array([0.6, 0.8, 0.9]) / 0.1).sum())
    ax.plot(qb, -np.sign(qb) * w, color=C['blue'], lw=1.8, label='最差裕度上升律：只在离边界 10% 行程内才被软最小值选中')
    ax.axvspan(-1, -0.9, color=C['red'], alpha=0.08); ax.axvspan(0.9, 1, color=C['red'], alpha=0.08)
    ax.set_xlabel('归一化关节角 $(q-q_{\\mathrm{mid}})/q_{\\mathrm{half}}$（±1 是限位）'); ax.set_ylabel('回拉的强度（示意）'); ax.legend(fontsize=7.5, frameon=False, loc='upper right'); ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('(b) 关节限位项的形状', fontsize=10); ax.set_ylim(-1.15, 1.35)
    fig.tight_layout(); save(fig, 'fig10_gate.png')


# ------------------------------------------------------------------ 11 per-task ratio before / after the layer
def fig_pertask():
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, name, rob in zip(axs, ('trace_xarm7.npz', 'trace_cobotta.npz'), ('xArm7', 'Cobotta')):
        d = load(name); L = d['L']; a = np.minimum(d['flagship/stroke'] / L, 1) * 100; b = np.minimum(d['flagship+clip/stroke'] / L, 1) * 100
        ax.plot([0, 100], [0, 100], color='#999999', lw=0.8); ax.scatter(a, b, s=22, color=C['blue'], alpha=0.75, edgecolor='k', lw=0.3)
        up = int((b > a + 0.5).sum()); dn = int((a > b + 0.5).sum())
        ax.set_xlabel('旗舰：行程比 [%]'); ax.set_ylabel('旗舰 + 修正层：行程比 [%]'); ax.set_title('%s：%d 条任务变好，%d 条变差' % (rob, up, dn), fontsize=10)
        ax.set_xlim(0, 103); ax.set_ylim(0, 103); ax.set_aspect('equal'); ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); save(fig, 'fig11_pertask.png')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for f in (fig_pipeline, fig_margins4, fig_qp, fig_matrix, fig_terms, fig_scatter, fig_gate):
        f()
    if os.path.exists(os.path.join(OUT, 'trace_xarm7.npz')):
        fig_drift(); k = fig_trace(); fig_task3d(k); fig_pertask()
        if os.path.exists(os.path.join(OUT, 'trace_xarm7_smooth.npz')):
            fig_qdot(k)
        print('task used for the trace figures:', k)
