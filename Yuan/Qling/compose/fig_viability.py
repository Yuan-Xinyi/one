"""Figure of the planar viability study (reports/fig_ral/viability_planar.npz -> fig13_viability.png).
    python compose/fig_viability.py
"""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'font.size': 10, 'axes.unicode_minus': False, 'mathtext.fontset': 'cm', 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
d = np.load('reports/fig_ral/viability_planar.npz', allow_pickle=True)
cases = sorted({k.split('/')[0] for k in d.files})
order = [c for c in ('A', 'T') if c in cases] + [c for c in cases if c not in ('A', 'T')][:1]
titles = {'A': '(a) 无障碍：锥以 60°/m 转动', 'T': '(b) 快转：锥以 120°/m 转动', 'O': '(c) 小障碍物'}
PSI = np.degrees(np.radians(np.arange(-180.0, 180.0, 0.25)))
fig, axs = plt.subplots(1, len(order), figsize=(4.2 * len(order), 4.2), sharey=True)
axs = np.atleast_1d(axs)
for ax, c in zip(axs, order):
    S = d[c + '/S']; F = d[c + '/F']; K = d[c + '/K']; w0 = d[c + '/w0']; cn = d[c + '/c_neg']
    img = np.full(F.shape, np.nan); img[F] = 0; img[K] = 1
    lo, hi = np.nonzero(F.any(0))[0][[0, -1]]
    ax.imshow(img[:, lo:hi + 1].T, origin='lower', aspect='auto', extent=[S[0], S[-1], PSI[lo], PSI[hi]], cmap=matplotlib.colors.ListedColormap(['#f2c9c2', '#cfe3cf']), vmin=0, vmax=1, interpolation='nearest')
    ys, xs = np.nonzero(w0 & F); ax.scatter(S[ys], PSI[xs], s=3, color='#7a4fa0', label='$w=0$（Gordan 判据）')
    ys, xs = np.nonzero(cn & F & ~w0); ax.scatter(S[ys], PSI[xs], s=1.5, color='#2b5d9b', alpha=0.6, label='$c<0$（含漂移与速度界的相容性裕度）')
    # a few margin-law trajectories are not stored; mark the start partition instead
    starts = d[c + '/starts']; inK0 = d[c + '/inK0']; succ = d[c + '/succ']
    ax.scatter(np.zeros((~inK0).sum()) - 0.005, PSI[starts[~inK0]], s=4, color='#b8433a', marker='s', label='不可生存的起点')
    ax.scatter(np.zeros((inK0 & ~succ).sum()) - 0.012, PSI[starts[inK0 & ~succ]], s=6, color='k', marker='x', label='可生存起点、裕度律失败')
    ax.set_xlabel('沿路径的弧长 $s$ [m]'); ax.set_title(titles.get(c[0], c), fontsize=10)
    ax.set_xlim(-0.02, S[-1])
axs[0].set_ylabel('工具角 $\\psi$ [度]')
axs[0].text(0.02, 0.97, '绿色：可生存核 $K(s)$；红色：可行但不可生存', transform=axs[0].transAxes, fontsize=8.5, va='top')
axs[-1].legend(fontsize=7.5, frameon=False, loc='lower left')
fig.tight_layout(); fig.savefig('reports/fig_ral/fig13_viability.png'); print('wrote fig13_viability.png')
