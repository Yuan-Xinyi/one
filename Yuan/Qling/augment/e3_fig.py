"""Figure of E3 (plan, section 13): valid outputs against wall time, four processes, with and without the build of the tables.
    python -m augment.e3_fig          # -> reports/figs/e3_speed.png          (AUG_E3_SPLIT=dev: the development records)
Left: cumulative valid outputs of the equal-time runs (60 s, stream seed 0); the table pipeline also shifted by the build time
of its tables, and the moment the shifted curve passes sequential trying.  Right: the fixed queue of 10,000 requests, valid
outputs per second with one and with four processes (median of the repetitions).
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from . import e3 as E

INK, INK2, SURF, GRID, BLUE, ORANGE = '#1f1f1d', '#6b6b66', '#fcfcfb', '#e3e3de', '#2a78d6', '#eb6834'
P = [('try', '顺序尝试（至多 128 个候选）', ORANGE, '-'), ('v3k8', '查表，至多 8 次', BLUE, (0, (4, 2))), ('v3k1', '查表，只试一次', BLUE, '-')]


def main():
    for cand in ('Noto Sans CJK SC', 'Noto Sans CJK JP'):
        if any(f.name == cand for f in fm.fontManager.ttflist):
            plt.rcParams['font.family'] = cand; break
    plt.rcParams['axes.unicode_minus'] = False
    B = [json.load(open(f)) for f in sorted(glob.glob(f'{E.OUT}/build_4_r*.json'))]; tb = float(np.median([b['total'] for b in B])) if B else 0.0
    T = sorted({json.load(open(f))['budget'] for f in glob.glob(f'{E.OUT}/timed_*_s0.json')}); bud = 60.0 if 60.0 in T else T[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 4.8), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.35, 1.0])); curves = {}
    for pipe, lab, col, ls in P:
        f = f'{E.OUT}/timed_{pipe}_4_{bud:g}_s0.npz'
        if not os.path.exists(f):
            continue
        z = np.load(f); t = np.sort(z['done'][z['valid']]); n = np.arange(1, len(t) + 1); curves[pipe] = (t, n); a.plot(t, n, color=col, lw=2, ls=ls, label=lab)
        if pipe != 'try' and tb > 0:
            a.plot(t + tb, n, color=col, lw=1.3, ls=ls, alpha=0.55)
    if 'try' in curves and 'v3k1' in curves and tb > 0:
        ts, ns = curves['try']; tt, nt = curves['v3k1']; grid = np.linspace(tb, bud, 2000); d = np.interp(grid - tb, tt, nt, left=0) - np.interp(grid, ts, ns); k = np.argmax(d > 0)
        if d[k] > 0:
            x, y = grid[k], np.interp(grid[k], ts, ns); a.plot([x], [y], 'o', ms=7, mfc=SURF, mec=INK, mew=1.6, zorder=5)
            a.annotate(f'含建表：开工 {x:.0f} 秒后追平\n（约 {100 * round(y / 100):.0f} 条有效输出）', (x, y), (0.70 * bud, 0.035 * a.get_ylim()[1]), fontsize=9.5, color=INK, ha='left', va='bottom', arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
        a.plot([], [], color=BLUE, lw=1.3, alpha=0.55, label=f'细线：同一条曲线右移 {tb:.0f} 秒（建表）')
    a.set_xlim(0, bud); a.set_ylim(0, None); a.set_xlabel('墙钟时间 (s)，4 个进程', color=INK2); a.set_title('累计有效输出（同一条请求流）', loc='left', fontsize=12.5, color=INK, fontweight='bold', pad=10); a.legend(loc='upper left', frameon=False, fontsize=9.5, labelcolor=INK)
    Q = {}
    for f in sorted(glob.glob(f'{E.OUT}/queue_*_r*.json')):
        d = json.load(open(f)); Q.setdefault((d['pipe'], d['workers']), []).append(d['valid'] / d['wall'])
    y = 0; ticks = []; labs = []
    for pipe, lab, col, ls in P[::-1]:
        for nw in (4, 1):
            if (pipe, nw) in Q:
                v = float(np.median(Q[(pipe, nw)])); b.barh(y, v, height=0.6, color=col, alpha=1.0 if nw == 4 else 0.55, edgecolor=SURF, linewidth=2); b.text(v + 8, y, f'{v:.0f}', va='center', fontsize=10, color=INK); ticks.append(y); labs.append(f"{lab.split('（')[0]}，{nw} 个进程"); y += 1
        y += 0.5
    b.set_yticks(ticks); b.set_yticklabels(labs, color=INK, fontsize=9.5); b.invert_yaxis(); b.set_xlabel('每秒有效输出（固定队列 10000 个请求）', color=INK2); b.set_title('吞吐', loc='left', fontsize=12.5, color=INK, fontweight='bold', pad=10); b.set_xlim(0, (max(max(v) for v in Q.values()) if Q else 1) * 1.15)
    for ax in (a, b):
        ax.set_facecolor(SURF); ax.tick_params(colors=INK2, length=0); ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
    a.grid(color=GRID, lw=1); b.grid(axis='x', color=GRID, lw=1)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.9, bottom=0.115, wspace=0.42); FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'reports', 'figs'); os.makedirs(FIG, exist_ok=True)
    f = f"{FIG}/e3_speed{'' if E.SPLIT == 'test' else '_dev'}.png"; fig.savefig(f, dpi=150, facecolor=SURF); print(f)


if __name__ == '__main__':
    main()
