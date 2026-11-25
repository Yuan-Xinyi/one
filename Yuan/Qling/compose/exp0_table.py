"""Markdown tables of experiment 0 from compose/runs/exp0/final_<robot>.json (python -m compose.exp0_table)."""
import json, os
R = ('xarm7', 'cobotta', 'luna'); RN = {'xarm7': 'xArm7', 'cobotta': 'Cobotta', 'luna': 'Luna'}
import glob
J = {r: {} for r in R}
for r in R:          # the split runs write final_<robot>_<suffix>.json; later files override
    for f in sorted(glob.glob(f'compose/runs/exp0/final_{r}*.json'), key=os.path.getmtime):
        J[r].update(json.load(open(f)))
T = {r: json.load(open(f'compose/runs/exp0/tune_{r}.json')).get('best', {}) for r in R}
SLF = '/home/lqin/sustained-line-following/runs/eval_records/jw100'
ROWS = [('ours', '上一篇的策略'), ('ours+layer', '上一篇的策略 + 修正层'), ('task+layer', '零空间不动 + 修正层'), ('wq+layer', '可操作度梯度（GPM）+ 修正层'),
        ('nullspace+layer', '经典律（可操作度 + 居中项 + 锥边界项）+ 修正层'), ('margin+layer', '裕度上升律 + 修正层'),
        ('task', '零空间不动，无修正层'), ('wq', '可操作度梯度（GPM），无修正层'), ('nullspace', '经典律，无修正层'), ('margin', '裕度上升律，无修正层')]
g = lambda r, k: J.get(r, {}).get(k)
print('**表 A　关节游走测试集（各 100 条路径），完成率 S（%）/ 平均存活进度（m）**\n')
print('| 控制器 | ' + ' | '.join(f'{RN[r]} {c}°' for r in R for c in (30, 5)) + ' |\n|---|' + '---|' * 6)
for m, lab in ROWS:
    print(f'| {lab} | ' + ' | '.join((f'{v["S"]:.0f} / {v["stroke"]:.2f}' if (v := g(r, f'jw|c{c}|{m}')) else '—') for r in R for c in (30, 5)) + ' |')
rec = {r: json.load(open(f'{SLF}/{r}_jointwalk_gtstart/metrics.json'))['methods'] for r in R}
print('| 上一篇记录的 GPM / 经典律（基坐标接口，无加速度上限） | ' + ' | '.join((f'{rec[r]["wq"]["S_strict"]:.0f} / {rec[r]["nullspace"]["S_strict"]:.0f}' if c == 30 else '—') for r in R for c in (30, 5)) + ' |')
print('\n**表 B　带修正层的控制器：失败原因（次数），以及出现过"修正层无解"子步的路径比例（%）**\n')
print('| 控制器 | ' + ' | '.join(f'{RN[r]} {c}°' for r in R for c in (30, 5)) + ' |\n|---|' + '---|' * 6)
zh = {'cone': '出锥', 'jl': '限位', 'collision': '碰撞', 'tipover': '倾覆', 'lateral': '横向', 'truncated': '超时'}
for m, lab in ROWS[1:6]:
    print(f'| {lab} | ' + ' | '.join(((' '.join(f'{zh.get(k, k)} {n}' for k, n in sorted(v['terms'].items())) or '无') + f'；无解 {v["no_sol"]:.0f}%' if (v := g(r, f'jw|c{c}|{m}')) else '—') for r in R for c in (30, 5)) + ' |')
print('\n**表 C　一步规则 + 修正层失败的路径，在失败点之前 d 处改由上一篇的策略从静止接手，走完剩余路径的比例（%，括号内为条数）**\n')
print('| 失败的控制器 | 机器人，锥 | ' + ' | '.join(f'd = {int(d * 100)} cm' for d in (0.02, 0.05, 0.1, 0.2, 0.4)) + ' |\n|---|---|' + '---|' * 5)
for m, lab in ROWS[2:6]:
    for r in R:
        for c in (30, 5):
            v = g(r, f'recover|c{c}|{m}')
            if v:
                print(f'| {lab} | {RN[r]} {c}° | ' + ' | '.join((f'{v[d][0]:.0f} ({v[d][1]})' if d in v else '—') for d in ('0.02', '0.05', '0.1', '0.2', '0.4')) + ' |')
print('\n**表 D　直线任务（500 条，只比长度）：平均存活进度（m）**\n')
print('| 控制器 | ' + ' | '.join(f'{RN[r]} {c}°' for r in R for c in (30, 5)) + ' |\n|---|' + '---|' * 6)
for m, lab in ROWS[:6]:
    print(f'| {lab} | ' + ' | '.join((f'{v["stroke"]:.3f}' if (v := g(r, f'straight|c{c}|{m}')) else '—') for r in R for c in (30, 5)) + ' |')
print('\n**验证集上选出的参数**（障碍函数速率 α / 安全带 m_safe；可操作度梯度增益；经典律增益；裕度上升律的零空间速度 rad/s）\n')
for r in R:
    for c in ('30', '5'):
        if c in T[r]:
            b = T[r][c]; print(f'- {RN[r]} {c}°：α {b["layer"]["alpha"]:g}，m_safe {b["layer"]["m_safe"]:g}；{b["wq"]:g}；{b["nullspace"]:g}；{b["margin"]:g}')
