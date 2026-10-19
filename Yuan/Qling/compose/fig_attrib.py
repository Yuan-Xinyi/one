"""Attribution figure for the four-robot joint-walk benchmark (reports/fig_ral/fig14_attrib.png):
start attribution from the paper's 512-candidate records (random start / critic pick / ground-truth start /
best of 512) and control attribution at the ground-truth start (flagship / + correction / margin law + correction /
smoothed margin law + correction).      python compose/fig_attrib.py
"""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'font.size': 10, 'axes.unicode_minus': False, 'mathtext.fontset': 'cm', 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
R = '/home/lqin/sustained-line-following/runs/eval_records'; robots = ['xarm7', 'fr3', 'cobotta', 'luna']; names = ['xArm7', 'FR3', 'Cobotta', 'Luna']
start = {k: [] for k in ('random', 'critic', 'gt', 'best')}
for r in robots:
    res = json.load(open(f'{R}/initsel/{r}_jointwalk/result.json')); A = np.load(f'{R}/initsel/{r}_jointwalk/all_cands.npz'); B = np.load(f'{R}/jw100/{r}_jointwalk_gtstart/bound.npz')
    succ = A['stroke'] >= B['L_lo'][:, None] - 1e-6
    start['random'].append(res['random']['S']); start['critic'].append(res['ours']['S']); start['gt'].append(res['gt_start']['S']); start['best'].append(100 * succ.any(1).mean())
ctrl = {'旗舰（论文记录）': [87, 95, 87, 93], '旗舰 + 修正层': [95, 96, 94, 98], '裕度上升律 + 修正层': [98, 98, 99, 97], '压幅值低通的裕度律 + 修正层': [99, 100, 100, 100]}
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8)); x = np.arange(4)
ax = axs[0]; w = 0.2
for i, (k, lab, col) in enumerate((('random', '随机起点', '#c8c8c8'), ('critic', '论文的评价网络选起点', '#9fb7d6'), ('gt', '真值起点', '#2b5d9b'), ('best', '512 个候选起点里最好的', '#3a8a4a'))):
    ax.bar(x + (i - 1.5) * w, start[k], w, color=col, label=lab)
    for xi, v in zip(x + (i - 1.5) * w, start[k]): ax.text(xi, v + 1, '%.0f' % v, ha='center', fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel('严格成功率 [%]'); ax.set_ylim(0, 112); ax.set_title('(a) 起点归因：同一旗舰策略、不同起点（论文仓库的记录，无修正层）', fontsize=9.5)
ax.legend(fontsize=7.5, frameon=False, loc='lower left'); ax.spines[['top', 'right']].set_visible(False)
ax = axs[1]
for i, (k, col) in enumerate(zip(ctrl, ('#9a9a9a', '#2b5d9b', '#d9822b', '#3a8a4a'))):
    ax.bar(x + (i - 1.5) * w, ctrl[k], w, color=col, label=k)
    for xi, v in zip(x + (i - 1.5) * w, ctrl[k]): ax.text(xi, v + 1, '%g' % v, ha='center', fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 112); ax.set_title('(b) 控制归因：同一真值起点、不同控制律', fontsize=9.5)
ax.legend(fontsize=7.5, frameon=False, loc='lower left'); ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('reports/fig_ral/fig14_attrib.png'); print('wrote fig14_attrib.png')
