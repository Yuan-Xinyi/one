"""Tables of part A (500 new paths per robot): python -m compose.exp0_a_table"""
import json, os, numpy as np
R = ('xarm7', 'cobotta', 'luna'); RN = dict(xarm7='xArm7', cobotta='Cobotta', luna='Luna'); D = 'compose/runs/exp0'; rng = np.random.default_rng(0)
ROWS = [('ours', '上一篇的策略'), ('ours+layer', '策略 + 修正层'), ('wq+layer', 'GPM + 修正层'), ('margin+layer', '裕度上升律 + 修正层'), ('margin+layer@shared', '裕度上升律 + 修正层，共用一组参数'),
        ('margin', '裕度上升律，无修正层'), ('task+layer', '零空间不动 + 修正层')]
Z = {(r, c): np.load(f'{D}/a_{r}_c{c}.npz') for r in R for c in (30, 5) if os.path.exists(f'{D}/a_{r}_c{c}.npz')}
cells = [(r, c) for r in R for c in (30, 5) if (r, c) in Z and all(f'{m}/ok' in Z[(r, c)].files for m, _ in ROWS)]
ci = lambda x: tuple(np.percentile(np.asarray(x, float)[rng.integers(0, len(x), (4000, len(x)))].mean(1) * 100, [2.5, 97.5]))
hdr = '| 控制器 | ' + ' | '.join(f'{RN[r]} {c}°' for r, c in cells) + ' |\n|---|' + '---|' * len(cells)
print(f'**表 A1　500 条新路径：完成率 S（%）[95% 区间]，真实违反约束才算终止**（每格任务数：' + '，'.join(f'{RN[r]} {c}° {len(Z[(r, c)]["L"])}' for r, c in cells) + '）\n\n' + hdr)
for m, lab in ROWS:
    print(f'| {lab} | ' + ' | '.join('{:.1f} [{:.1f}, {:.1f}]'.format(Z[k][f'{m}/ok'].mean() * 100, *ci(Z[k][f'{m}/ok'])) for k in cells) + ' |')
print('\n**表 A2　平均存活进度（m）**\n\n' + hdr)
for m, lab in ROWS:
    print(f'| {lab} | ' + ' | '.join(f'{Z[k][f"{m}/stroke"].mean():.3f}' for k in cells) + ' |')
print('\n**表 A3　逐任务配对：对上一篇的策略的完成率之差（百分点）[95% 区间]；括号内：该行走完而策略没走完的条数 / 反过来的条数**\n\n' + hdr)
for m, lab in ROWS[1:]:
    line = []
    for k in cells:
        a, b = Z[k]['ours/ok'].astype(float), Z[k][f'{m}/ok'].astype(float); lo, hi = ci(b - a); line.append(f'{(b - a).mean() * 100:+.1f} [{lo:+.1f}, {hi:+.1f}]（{int(((b == 1) & (a == 0)).sum())} / {int(((b == 0) & (a == 1)).sum())}）')
    print(f'| {lab} | ' + ' | '.join(line) + ' |')
print('\n**表 A4　"修正层无解记为终止"的口径：完成率 S（%）**\n\n' + hdr)
for m, lab in ROWS[1:5] + ROWS[6:]:
    print(f'| {lab} | ' + ' | '.join(f'{(np.minimum(Z[k][f"{m}/stroke"], Z[k][f"{m}/lay_arc"]) >= Z[k]["L"] - 1e-6).mean() * 100:.1f}' for k in cells) + ' |')
print('\n**表 A5　修正层无解的子步（速度和加速度上限内有保持任务速度的解，加上其余硬约束后无解；此时执行只满足速度和加速度上限的解）**\n每格：出现过无解子步的路径比例；无解子步占全部子步的比例；其中放弃姿态锥条件 / 碰撞倾覆条件 / 带制动距离的关节限位的子步占比；放弃量的中位数（逐路径最大值；前两项的单位是每秒的归一化裕度，第三项是 rad/s）\n\n' + hdr)
for m, lab in ROWS[1:5] + ROWS[6:]:
    line = []
    for k in cells:
        z = Z[k]; n, cnt, mx, st = z[f'{m}/lay_n'], z[f'{m}/lay_cnt'], z[f'{m}/lay_max'], z[f'{m}/lay_steps']
        tot = max(n.sum(), 1); med = [np.median(mx[:, j][cnt[:, j] > 0]) if (cnt[:, j] > 0).any() else 0 for j in range(3)]
        line.append(f'{(n > 0).mean() * 100:.0f}%；{n.sum() / st.sum() * 100:.2f}%；{cnt[:, 0].sum() / tot * 100:.0f} / {cnt[:, 1].sum() / tot * 100:.0f} / {cnt[:, 2].sum() / tot * 100:.0f}%；{med[0]:.2f} / {med[1]:.2f} / {med[2]:.2f}')
    print(f'| {lab} | ' + ' | '.join(line) + ' |')
print('\n**表 A6　裕度上升律 + 修正层：每个参数单独取 0.5 倍和 1.5 倍时的完成率 S（%）**\n')
sens = {(r, c): json.load(open(f'{D}/a_sens_{r}_c{c}.json')) for r in R for c in (30, 5) if os.path.exists(f'{D}/a_sens_{r}_c{c}.json')}
if sens:
    ks = list(sens); print('| 参数 | ' + ' | '.join(f'{RN[r]} {c}°（{sens[(r, c)]["basex1"]["n"]} 条）' for r, c in ks) + ' |\n|---|' + '---|' * len(ks))
    for key, lab in (('basex1', '选定值'), ('alphax0.5', 'α × 0.5'), ('alphax1.5', 'α × 1.5'), ('m_safex0.5', 'm_safe × 0.5'), ('m_safex1.5', 'm_safe × 1.5'), ('speedx0.5', '零空间速度 × 0.5'), ('speedx1.5', '零空间速度 × 1.5'), ('taux0.5', 'τ × 0.5'), ('taux1.5', 'τ × 1.5')):
        print(f'| {lab} | ' + ' | '.join((f'{sens[k][key]["S"]:.1f}' if key in sens[k] else '…') for k in ks) + ' |')
