"""Figure for the dead-end warning-window pilot (reports/fig_ral/deadend.npz -> reports/fig_ral/fig12_deadend.png).
Run as a script (plain matplotlib):  python compose/fig_deadend.py
"""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'font.size': 10, 'axes.unicode_minus': False, 'mathtext.fontset': 'cm', 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
C = dict(blue='#2b5d9b', red='#b8433a', green='#3a8a4a', orange='#d9822b', grey='#666666')
d = np.load('reports/fig_ral/deadend.npz')
fams = sorted({k.split('/')[0] for k in d.files})
names = {'pen_plane_cone_obs': '笔–平面 + 锥 + 障碍球', 'pen_plane_cone_obs_wall_band': '笔–平面 + 锥 + 障碍球 + 墙 + 带',
         'brush_line_cone_obs_wall': '刷–直线 + 锥 + 障碍球 + 墙', 'brush_line_cone_obs_wall_band': '刷–直线 + 锥 + 障碍球 + 墙 + 带'}
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0))
ax = axs[0]
for fam, col in zip(fams, (C['blue'], C['red'], C['green'], C['orange'])):
    W, T, succ, stalled, lead = d[fam + '/W'], d[fam + '/T'], d[fam + '/succ'], d[fam + '/stalled'], d[fam + '/lead']
    fail_idx = np.nonzero(~succ)[0]; rows = []
    for i, st, ld in zip(fail_idx, stalled, lead):
        if st <= 0.8 or ld <= 0:
            continue
        n = int(T[i]); start = n - ld                        # first step of the terminal dead end
        seg = W[i, max(0, start - 40):start + 1]
        rows.append(np.pad(seg, (41 - len(seg), 0), constant_values=np.nan))
    if not rows:
        continue
    R = np.array(rows); t = (np.arange(41) - 40) * 0.05
    med = np.nanmedian(R, 0); lo = np.nanpercentile(R, 25, 0); hi = np.nanpercentile(R, 75, 0)
    ax.plot(t, med, color=col, lw=1.8, label='%s（%d 条停住的失败）' % (names.get(fam, fam), len(rows))); ax.fill_between(t, lo, hi, color=col, alpha=0.12)
ax.axhline(0.05, color='k', ls='--', lw=0.8); ax.text(-1.95, 0.07, '死胡同阈值 $w_\\Phi<0.05$', fontsize=8.5)
ax.set_xlabel('到终端死胡同开始的时间 [秒]（0 = 死胡同开始）'); ax.set_ylabel('含进度方向的上升宽度 $w_\\Phi$'); ax.set_ylim(-0.02, 0.8)
ax.legend(fontsize=7.5, frameon=False, loc='upper right'); ax.spines[['top', 'right']].set_visible(False); ax.set_title('(a) 停住之前上升宽度怎样下降（中位数与四分位带）', fontsize=10)
ax = axs[1]
for fam, col in zip(fams, (C['blue'], C['red'], C['green'], C['orange'])):
    tr = d[fam + '/trans'] * 0.05
    if tr.size:
        ax.hist(tr, bins=np.arange(0, 4.05, 0.1), color=col, alpha=0.45, label='%s：中位数 %.2f 秒' % (names.get(fam, fam), np.median(tr)))
ax.set_xlabel('从健康（$w_\\Phi\\geq0.2$）到死胡同（$w_\\Phi<0.05$）的过渡时间 [秒]'); ax.set_ylabel('失败数'); ax.legend(fontsize=7.5, frameon=False); ax.spines[['top', 'right']].set_visible(False)
ax.set_title('(b) 预警窗口的长度', fontsize=10)
fig.tight_layout(); fig.savefig('reports/fig_ral/fig12_deadend.png'); print('wrote fig12_deadend.png')
