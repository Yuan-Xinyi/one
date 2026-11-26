"""One source demonstration and a handful of its augmentation requests, drawn from above (an illustration for reports, not a
result table).  Every panel is the task plane seen from above with the robot base at the bottom: the area where the plane table
(augment/plane.py, cone 15 deg) has a legal configuration, the requested path, and the outcome of the table pipeline with one
attempt (augment/planepipe.py) next to the outcome of sequential trying (augment/fastpipe.py).
    python -m augment.example_fig          # -> reports/figs/example_s_curve.png, augment/runs/example_s_curve.npz
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from . import task as T, scene as SC, fast as F, fastver as FV, fastpipe as FP, planepipe as PP, plane as PL, verify as V

HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, '..', 'reports', 'figs'); L = SC.L_REACH; CONE = 15.0
INK, INK2, SURF, AREA, BLUE, ORANGE = '#1f1f1d', '#6b6b66', '#fcfcfb', '#e6e6e1', '#2a78d6', '#eb6834'
REQS = [('源示范', 1, (0.55, 0.0), 0), ('平移到远处', 1, (0.85, 0.40), 0), ('放大 2 倍，旋转 90°', 2, (0.40, -0.40), 90), ('放大 4 倍', 4, (0.55, 0.20), 0), ('放大 8 倍，偏左', 8, (0.55, 0.20), 0), ('放大 8 倍，旋转 90°', 8, (0.55, 0.0), 90),
        ('放大 8 倍，不旋转', 8, (0.55, 0.0), 0), ('放大 8 倍，放到外侧', 8, (0.85, 0.0), 0), ('放大 4 倍，靠近基座', 4, (0.25, 0.0), 0)]


def compute():
    f = F.Fast(); fv = FV.FastVer(); PL.load(CONE); PP.SH.load(CONE); out = []
    PP.solve(f, T.Request('s_curve', 0, 1.0, T.SRC_CENTRE, CONE, 0, 'dev'), k_max=1, sheets=True, ret='point', verifier=fv)          # warm-up
    for nm, a, c, psi in REQS:
        r = T.Request('s_curve', 0, a, (c[0] * L, c[1] * L), CONE, psi, 'dev'); o = PP.solve(f, r, k_max=1, sheets=True, ret='point', verifier=fv); s = FP.solve(f, r, verifier=fv, ik_iters=50); P = r.at(r.sample())[0]
        out.append(dict(name=nm, a=a, c=c, psi=psi, P=P, length=r.length, verdict=o['verdict'], t=o['t_total'], Q=o['path'][1] if o['valid'] else None, seq_valid=s['valid'], seq_attempts=s['attempts'], seq_t=s['t_total']))
    return out


def arm_xy(q):
    """Joint origins of the arm and the tool point, for the top view."""
    Tl = V.fk(np.asarray(q)[None])[0]; p = [Tl[i, :3, 3] for i in range(Tl.shape[0])]; tip = Tl[-1, :3, 3] + Tl[-1, :3, :3] @ np.asarray(SC.TOOLS['marker']['tip']); return np.array(p + [tip])


def main():
    os.makedirs(FIG, exist_ok=True); res = compute(); pl = PL.load(CONE); has = pl.has.any(-1)
    for cand in ('Noto Sans CJK SC', 'Noto Sans CJK JP'):
        if any(x.name == cand for x in fm.fontManager.ttflist):
            plt.rcParams['font.family'] = cand; break
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(3, 3, figsize=(11.4, 10.6), facecolor=SURF); ext = (-(pl.y0 + pl.ny * pl.h), -pl.y0, pl.x0, pl.x0 + pl.nx * pl.h)
    img = np.where(has, 1.0, np.nan)[:, ::-1]          # plotted as (-y, x): y to the left, x up
    for ax, d in zip(axes.ravel(), res):
        ax.set_facecolor(SURF); ax.imshow(np.ma.masked_invalid(img), extent=ext, origin='lower', cmap=matplotlib.colors.ListedColormap([AREA]), interpolation='nearest', zorder=0)
        ax.add_patch(plt.Circle((0, 0), 0.06, color=INK, zorder=3)); src = res[0]['P']; ok = d['verdict'] == 'valid'; col = BLUE if ok else ORANGE
        if d is not res[0]:
            ax.plot(-src[:, 1], src[:, 0], color=INK2, lw=1.2, zorder=4)
        if ok:
            j = arm_xy(d['Q'][0]); ax.plot(-j[:, 1], j[:, 0], color=INK2, lw=1.4, marker='o', ms=3.2, mfc=SURF, mec=INK2, zorder=5, solid_capstyle='round')
        ax.plot(-d['P'][:, 1], d['P'][:, 0], color=col, lw=2.4 if d is not res[0] else 2.0, ls='-' if ok else (0, (4, 2)), zorder=6, solid_capstyle='round')
        ax.plot(-d['P'][0, 1], d['P'][0, 0], 'o', ms=6.5, mfc=col, mec=SURF, mew=1.4, zorder=7)
        if ok:
            line = f"能做 · 查表后只走 1 次，{1e3 * d['t']:.0f} ms"
        elif d['verdict'] == 'no start class':
            line = f"做不了 · 查表直接返回，{1e3 * d['t']:.1f} ms\n（一条一条试：" + (f"{d['seq_attempts']} 次后放弃" if d['seq_attempts'] else '起笔处找不到合法姿态') + f"，{1e3 * d['seq_t']:.0f} ms）"
        else:
            line = f"没走通 · 试 1 次后放弃，{1e3 * d['t']:.0f} ms\n（一条一条试：{d['seq_attempts']} 次后也没走通，{1e3 * d['seq_t']:.0f} ms）"
        ax.set_title(d['name'], loc='left', fontsize=12.5, color=INK, fontweight='bold', pad=40 if '\n' in line else 22); ax.text(0.0, 1.015, line, transform=ax.transAxes, fontsize=9.6, color=col if not ok else INK2, va='bottom', ha='left', linespacing=1.35)
        ax.set_xlim(-0.60, 0.60); ax.set_ylim(-0.14, 0.92); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    a0 = axes[0, 0]; a0.annotate('基座', (0, 0), (0.13, -0.08), fontsize=9.5, color=INK2, va='center', arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8)); a0.text(-0.57, 0.80, '灰色：工具点能放到的位置', fontsize=9.5, color=INK2, bbox=dict(fc=SURF, ec='none', pad=1.5))
    s0 = res[0]['P']; a0.annotate('示范的图案（7 cm）', (-s0[:, 1].mean(), s0[:, 0].max()), (-0.57, 0.62), fontsize=9.5, color=INK2, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
    a0.plot([0.30, 0.50], [-0.10, -0.10], color=INK, lw=2); a0.text(0.40, -0.075, '20 cm', fontsize=9, color=INK2, ha='center', va='bottom')
    fig.suptitle('一条 S 曲线示范和它的 8 个增广请求（工具轴容差 15°，从上往下看）', x=0.012, y=0.995, ha='left', fontsize=14.5, color=INK, fontweight='bold')
    fig.text(0.012, 0.955, '每一格是从上往下看的桌面，黑色圆是机械臂基座。粗线是要画的图案，圆点是起笔的位置，灰色细线是示范原来的位置，带小圆圈的折线是机械臂起笔时的姿态。', fontsize=10, color=INK2, ha='left', va='top')
    fig.subplots_adjust(left=0.012, right=0.988, top=0.875, bottom=0.01, wspace=0.04, hspace=0.34); fig.savefig(f'{FIG}/example_s_curve.png', dpi=150, facecolor=SURF)
    np.savez_compressed(os.path.join(HERE, 'runs', 'example_s_curve.npz'), names=np.array([d['name'] for d in res]), verdict=np.array([d['verdict'] for d in res]), t=np.array([d['t'] for d in res]), seq_valid=np.array([d['seq_valid'] for d in res]),
                        seq_attempts=np.array([d['seq_attempts'] for d in res]), seq_t=np.array([d['seq_t'] for d in res]), **{f'P{i}': d['P'] for i, d in enumerate(res)}, **{f'Q{i}': d['Q'] for i, d in enumerate(res) if d['Q'] is not None})
    for d in res:
        print(f"{d['name']:14s} {d['verdict']:14s} {1e3 * d['t']:6.2f} ms | sequential: {'valid' if d['seq_valid'] else 'none'}, {d['seq_attempts']} attempts, {1e3 * d['seq_t']:.0f} ms")


if __name__ == '__main__':
    main()
