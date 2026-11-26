"""Figure: time per request of the table pipeline against sequential trying, from the per-request records of augment/e4.py.
    AUG_SET=e1b python -m augment.e1_fig_speed          # -> reports/figs/speed_<set>.png
Left: requests with a verified path inside a time per request (share of the known feasible requests).  Right: where the total
time of the set goes (requests that end with a valid path, requests that end without one).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

SET = os.environ.get('AUG_SET', 'e1b'); HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'runs', SET); FIG = os.path.join(HERE, '..', 'reports', 'figs')
INK, INK2, SURF, GRID, BLUE, ORANGE, GREY = '#1f1f1d', '#6b6b66', '#fcfcfb', '#e3e3de', '#2a78d6', '#eb6834', '#b9b9b2'
LINES = [('try128', '顺序尝试，至多 128 个候选', ORANGE, '-'), ('try8', '顺序尝试，至多 8 个', ORANGE, (0, (4, 2))), ('full8', '查表，至多 8 次', BLUE, (0, (4, 2))), ('full1', '查表，只试一次', BLUE, '-')]
BARS = [('try128', '顺序尝试 128'), ('try32', '顺序尝试 32'), ('try8', '顺序尝试 8'), ('try1', '顺序尝试 1'), ('full8', '查表 至多 8 次'), ('full1', '查表 只试一次')]


def main():
    os.makedirs(FIG, exist_ok=True); z = np.load(f'{OUT}/e4.npz'); R = json.load(open(f'{OUT}/e4.json')); known = z['known']; nk = int(known.sum())
    for cand in ('Noto Sans CJK SC', 'Noto Sans CJK JP'):
        if any(x.name == cand for x in fm.fontManager.ttflist):
            plt.rcParams['font.family'] = cand; break
    plt.rcParams['axes.unicode_minus'] = False
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.9), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.15, 1.0]))
    xs = np.logspace(np.log10(0.0008), 0, 400); ends = []
    for nm, lab, col, ls in LINES:
        v, t = z[f'{nm}_valid'], z[f'{nm}_t']; y = np.array([100.0 * (v & (t <= x)).sum() / nk for x in xs]); a.plot(xs, y, color=col, lw=2.0, ls=ls, solid_capstyle='round'); ends.append((y[-1], lab, col, ls))
    a.set_xscale('log'); a.set_xlim(0.0008, 1.0); a.set_ylim(0, 103); a.set_xticks([0.001, 0.01, 0.1, 1.0]); a.set_xticklabels(['1 ms', '10 ms', '0.1 s', '1 s'], color=INK2)
    a.set_xlabel('单请求耗时（单线程，含验证）', color=INK2); a.set_ylabel(f'这个时间内已拿到有效路径的请求（%，分母是已知可行的 {nk} 个）', color=INK2, fontsize=9.5)
    a.set_title('同样的时间内谁解出的请求多', loc='left', color=INK, fontsize=12.5, fontweight='bold', pad=10)
    a.legend(handles=[plt.Line2D([], [], color=c, lw=2, ls=ls, label=f'{lab}（最终 {y:.1f}%）') for y, lab, c, ls in ends], loc='lower right', frameon=False, fontsize=9.5, labelcolor=INK)
    yb = np.arange(len(BARS))[::-1]
    for k, (nm, lab) in zip(yb, BARS):
        v, t = z[f'{nm}_valid'], z[f'{nm}_t']; tv, tn = float(t[v].sum()), float(t[~v].sum()); col = BLUE if nm.startswith('full') else ORANGE
        b.barh(k, tv, height=0.52, color=col, edgecolor=SURF, linewidth=2); b.barh(k, tn, left=tv, height=0.52, color=GREY, edgecolor=SURF, linewidth=2)
        b.text(tv + tn + 2.0, k, f'{tv + tn:.0f} s，有效 {int(v.sum())}（{100 * (v & known).sum() / nk:.1f}%）', va='center', ha='left', fontsize=9.5, color=INK)
    b.set_yticks(yb); b.set_yticklabels([lab for _, lab in BARS], color=INK, fontsize=10); b.set_xlim(0, 330); b.set_xlabel(f'{len(known)} 个请求的总时间 (s)', color=INK2)
    b.set_title('时间花在哪：拿到路径的请求，和没拿到的', loc='left', color=INK, fontsize=12.5, fontweight='bold', pad=10)
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE, label='拿到有效路径的请求（顺序尝试）'), plt.Rectangle((0, 0), 1, 1, color=BLUE, label='拿到有效路径的请求（查表）'), plt.Rectangle((0, 0), 1, 1, color=GREY, label='没有路径的请求')],
             loc='lower right', frameon=False, fontsize=9.5, labelcolor=INK)
    for ax in (a, b):
        ax.set_facecolor(SURF); ax.tick_params(colors=INK2, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    a.grid(axis='y', color=GRID, lw=1); a.grid(axis='x', color=GRID, lw=1); b.grid(axis='x', color=GRID, lw=1); a.set_axisbelow(True); b.set_axisbelow(True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.9, bottom=0.115, wspace=0.34); fig.savefig(f'{FIG}/speed_{SET}.png', dpi=150, facecolor=SURF); print(f'{FIG}/speed_{SET}.png')


if __name__ == '__main__':
    main()
