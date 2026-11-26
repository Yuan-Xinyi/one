"""Figure of E2 (plan, section 12): what changes when one more independent geometric requirement is added (C1 -> C4): requests
with a valid path, total time, complete attempts, and the worst margins of the returned paths.
    python -m augment.e2_fig          # -> reports/figs/e2_levels.png          (AUG_E2_SPLIT=dev: the development transforms)
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from . import e2 as E, plate as PT

INK, INK2, SURF, GRID, BLUE, ORANGE, GREY = '#1f1f1d', '#6b6b66', '#fcfcfb', '#e3e3de', '#2a78d6', '#eb6834', '#8a8a84'
M = [('seq', '顺序尝试（至多 128 个候选）', ORANGE, '-', 'o'), ('k1', '查表，只试一次', BLUE, '-', 'o'), ('k8', '查表，至多 8 次', BLUE, (0, (4, 2)), 's')]


def main():
    RF = os.path.join(os.path.dirname(E.OUT), 'e2dev') if E.DEV else E.OUT; lv = [x for x in PT.LEVELS if os.path.exists(f'{E.OUT}/run_{x}.npz') and os.path.exists(f'{RF}/{x}.npz')]; x = np.arange(len(lv))
    for cand in ('Noto Sans CJK SC', 'Noto Sans CJK JP'):
        if any(f.name == cand for f in fm.fontManager.ttflist):
            plt.rcParams['font.family'] = cand; break
    plt.rcParams['axes.unicode_minus'] = False
    R = {l: np.load(f'{E.OUT}/run_{l}.npz', allow_pickle=True) for l in lv}; J = {l: json.load(open(f'{E.OUT}/run_{l}.json')) for l in lv}; Z = {l: np.load(f'{RF}/{l}.npz') for l in lv}; n = len(R[lv[0]]['cls'])
    vk = dict(seq='seq_valid', k1='valid1', k8='valid8'); tk = dict(seq='seq_t', k1='t1', k8='t8'); jk = dict(seq='sequential', k1='k1', k8='k8')
    known = {l: (Z[l]['first'] >= 0) | Z[l]['ext'] | Z[l]['beam'] | R[l]['seq_valid'] | (R[l]['valid1'] | R[l]['valid8'] if 'valid1' in R[l].files else False) for l in lv}
    fig, ax = plt.subplots(1, 4, figsize=(15.0, 4.7), facecolor=SURF)
    ax[0].plot(x, [known[l].sum() for l in lv], color=GREY, lw=2, marker='D', ms=6, mfc=SURF, mec=GREY, mew=1.6, label='已知可行')
    for key, lab, col, ls, mk in M:
        have = [l for l in lv if vk[key] in R[l].files]; xi = [lv.index(l) for l in have]
        if not have:
            continue
        ax[0].plot(xi, [R[l][vk[key]].sum() for l in have], color=col, lw=2, ls=ls, marker=mk, ms=6.5, mfc=col, mec=SURF, mew=1.6, label=lab)
        ax[1].plot(xi, [R[l][tk[key]].sum() for l in have], color=col, lw=2, ls=ls, marker=mk, ms=6.5, mfc=col, mec=SURF, mew=1.6)
        ax[2].plot(xi, [J[l][jk[key]]['attempts_sum'] for l in have], color=col, lw=2, ls=ls, marker=mk, ms=6.5, mfc=col, mec=SURF, mew=1.6)
        pre = 'seq' if key == 'seq' else key
        ax[3].plot(xi, [1e3 * np.nanpercentile(np.minimum(R[l][f'{pre}_min_pair_clear'], R[l][f'{pre}_min_table_clear']), 10) for l in have], color=col, lw=2, ls=ls, marker=mk, ms=6.5, mfc=col, mec=SURF, mew=1.6)
    NA = {l: np.load(f'{E.OUT}/run_{l}_noascent.npz', allow_pickle=True) for l in lv if os.path.exists(f'{E.OUT}/run_{l}_noascent.npz')}
    if len(NA) == len(lv):          # the run without the stepper's margin rule: one attempt, in the first panel only
        ax[0].plot(x, [NA[l]['valid1'].sum() for l in lv], color=BLUE, lw=1.6, ls=(0, (1, 2)), marker='o', ms=6.5, mfc=SURF, mec=BLUE, mew=1.6, label='查表，只试一次，去掉裕度上升律')
    for l in lv:          # direct labels of the two extreme methods in the time panel
        i = lv.index(l); ax[1].annotate(f"{R[l]['seq_t'].sum():.1f}", (i, R[l]['seq_t'].sum()), (0, 8), textcoords='offset points', ha='center', fontsize=9, color=INK)
        if 't1' in R[l].files:
            ax[1].annotate(f"{R[l]['t1'].sum():.1f}", (i, R[l]['t1'].sum()), (0, -15), textcoords='offset points', ha='center', fontsize=9, color=INK)
    ttl = [f'有有效路径的请求（共 {n} 个）', f'{n} 个请求的总时间（秒，含验证）', '完整尝试次数', '有效路径的最小间距（mm，较差的 10%）']
    for a, t in zip(ax, ttl):
        a.set_facecolor(SURF); a.set_title(t, loc='left', fontsize=11, color=INK, fontweight='bold', pad=9); a.set_xticks(x); a.set_xticklabels([f'{l}\n{PT.NROW[l]} 行' for l in lv], color=INK2); a.tick_params(colors=INK2, length=0); a.grid(axis='y', color=GRID, lw=1); a.set_axisbelow(True); a.set_xlim(-0.35, len(lv) - 0.65)
        for s in a.spines.values():
            s.set_visible(False)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    for a, tk_ in ((ax[1], [0.3, 1, 3, 10, 30]), (ax[2], [100, 300, 1000, 3000, 10000])):
        a.set_yscale('log'); lo, hi = a.get_ylim(); a.set_ylim(lo / 1.5, hi * 1.5); a.yaxis.set_major_locator(FixedLocator(tk_)); a.yaxis.set_minor_locator(NullLocator()); a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax[0].set_ylim(0.75 * min(known[l].sum() for l in lv), n * 1.02); ax[3].set_ylim(0, None)
    h, lb = ax[0].get_legend_handles_labels(); fig.legend(h, lb, loc='lower center', ncol=5, frameon=False, fontsize=10, labelcolor=INK, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('同一把平板工具、同一批变换，约束从 3 行加到 6 行（C1 角点跟踪路径，C2 再加一条边贴平面，C3 整个面贴平面，C4 再固定面内朝向）', x=0.008, y=0.995, ha='left', fontsize=11.5, color=INK2)
    fig.subplots_adjust(left=0.035, right=0.995, top=0.85, bottom=0.2, wspace=0.2); FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'reports', 'figs'); os.makedirs(FIG, exist_ok=True)
    f = f"{FIG}/e2_levels{'_dev' if E.DEV else ''}.png"; fig.savefig(f, dpi=150, facecolor=SURF); print(f)


if __name__ == '__main__':
    main()
