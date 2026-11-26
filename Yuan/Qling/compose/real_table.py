"""Tables of the real-motion measurement (python -m compose.real_table > compose/runs/real/tables.md): the decisive conditions
with every one-step method, the paired comparison with the base rule, the other tolerances, the unsuccessful episodes, the
sensitivity to the robot model, the auxiliary conditions with the classes of the rows without a hindsight motion, the settings
of the RelaxedIK / RangedIK solver, and the failures of the posture pull on the recorded placement one by one.
Intervals: 95 %, bootstrap over episodes (the rows of one episode stay together), 2000 resamples."""
import os
import numpy as np
import compose.real_replay as rr

D = 'compose/runs/real/'; RULES = list(rr.RULES); RIK = ['relaxedik', 'relaxedik@240', 'rangedik', 'rangedik@240']; BASE = 'margin+layer'; rng = np.random.default_rng(0)
LAB = {'pinv': '最小范数', 'pull': '向复位姿态回拉', 'zero03': '向零位回拉，离限位 0.3 rad', 'margin': '裕度上升', 'pull+layer': '回拉 + 硬约束', 'margin+layer': '裕度上升 + 硬约束（基础规则）',
       'relaxedik': 'RelaxedIK（30 Hz 调用）', 'relaxedik@240': 'RelaxedIK（240 Hz 调用）', 'rangedik': 'RangedIK（30 Hz 调用）', 'rangedik@240': 'RangedIK（240 Hz 调用）'}
z = np.load(D + 'droid_part0.npz'); model = np.load(D + 'part0_model.npz')['model']


def load(n):
    """A measurement run with the solver methods of compose/real_rik.py merged in (False where a row was not run)."""
    if not os.path.exists(D + f'measure_{n}.npz'):
        return None
    d = dict(np.load(D + f'measure_{n}.npz')); N = len(d['ep']); d['rik'] = np.zeros(N, bool)
    if os.path.exists(D + f'rik_{n}.npz'):
        k = np.load(D + f'rik_{n}.npz'); r = k['row']; assert (d['ep'][r] == k['ep']).all() and (d['cond'][r] == k['cond']).all() and np.abs(d['q0'][r] - k['q0']).max() == 0
        d['rik'][r] = True
        for key in k.files:
            if '/' in key:
                full = np.zeros((N,) + k[key].shape[1:], k[key].dtype); full[r] = k[key]; d[key] = full
    return d


def cat(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a if k in b}


def methods(d, sel):
    return RULES + [m for m in RIK if f'{m}/ok2' in d and d['rik'][sel].all()]


def hind(d, t):
    """Rows with a feasible motion: the beam, or the completed run of any method under the same limits."""
    h = d[f'hind{t}'].copy()
    if t == 2 and 'hind2_wide' in d:
        h |= d['hind2_wide']
    for m in RIK:
        if f'{m}/ok{t}' in d:
            h |= d[f'{m}/ok{t}']
    return h


def stat(d, sel, num, den=None):
    """100 * sum(num) / sum(den) over the rows sel (den = 1: a mean) with its interval."""
    ep = d['ep'][sel]; u, inv = np.unique(ep, return_inverse=True); den = np.ones(len(sel)) if den is None else den
    a = np.bincount(inv, num[sel].astype(float), len(u)); b = np.bincount(inv, den[sel].astype(float), len(u)); draw = rng.integers(0, len(u), (2000, len(u)))
    v = 100 * a[draw].sum(1) / np.maximum(b[draw].sum(1), 1e-9)
    return 100 * a.sum() / max(b.sum(), 1e-9), np.percentile(v, 2.5), np.percentile(v, 97.5)


cell = lambda s: f'{s[0]:.1f} [{s[1]:.1f}, {s[2]:.1f}]'


def best(d, sel, t):
    ms = methods(d, sel); comp = {m: d[f'{m}/ok{t}'][sel].mean() for m in ms}
    return max(comp, key=comp.get)


def regret(d, sel, t, m=None):
    """Share of the rows with a feasible motion that the method (default: the best one of the condition) does not complete."""
    h = hind(d, t); m = m or best(d, sel, t)
    return stat(d, sel, h & ~d[f'{m}/ok{t}'], h), m


def none_ok(d, sel, t):
    """Share of the rows with a feasible motion that no one-step method completes."""
    h = hind(d, t); anyok = np.any([d[f'{m}/ok{t}'] for m in methods(d, sel)], 0)
    return stat(d, sel, h & ~anyok, h)


P, F, FE, X = load('panda'), load('fr3'), load('fr3_either'), load('xarm7')
FR = cat(P, F)                       # Franka: Panda limits for the Panda and undetermined sites, FR3 limits for the FR3 sites
FS = cat({k: v[model[P['ep']] == 'panda'] for k, v in P.items()}, cat(F, FE))          # sensitivity: the undetermined sites with the FR3 limits
S = lambda d, c, succ=True: (d['cond'] == c) & (d['success'] == succ)
COND = [('Franka，换起点（判定条件 1）', FR, 'start'), ('xArm7，原位置（判定条件 2）', X, '0'), ('xArm7，向基座平移 10 cm（次要）', X, 'x-10'), ('Franka，原样（辅助）', FR, 'rec')]

for t, tn in ((2, '主容差 2 cm / 5°'), (1, '1 cm / 5°'), (5, '5 cm / 5°')):
    print(f'\n### 表 {dict([(2, 1), (1, 3), (5, 4)])[t]}　成功的轨迹，{tn}：完成率 %［95% 区间］\n')
    print('| 方法 | ' + ' | '.join(n for n, _, _ in COND) + ' |\n|---|' + '---|' * len(COND))
    print('| 轨迹数 / 行数 | ' + ' | '.join(f'{len(np.unique(d["ep"][S(d, c)]))} / {int(S(d, c).sum())}' for _, d, c in COND) + ' |')
    for m in RULES + RIK:
        if t == 1 and m.startswith('rangedik'):
            print(f'| {LAB[m]} | ' + ' | '.join('不适用（容差 1.1 cm 大于判据）' for _ in COND) + ' |'); continue
        print(f'| {LAB[m]} | ' + ' | '.join(cell(stat(d, S(d, c), d[f'{m}/ok{t}'])) if m in methods(d, S(d, c)) else '—' for _, d, c in COND) + ' |')
    print('| 事后最优（存在可行运动的行） | ' + ' | '.join(cell(stat(d, S(d, c), hind(d, t))) for _, d, c in COND) + ' |')
    rg = [regret(d, S(d, c), t) for _, d, c in COND]
    print('| **主要的量**：最好的一步方法在可行行里走不完的比例 | ' + ' | '.join(f'**{cell(r)}**（{LAB[m].split("（")[0]}）' for r, m in rg) + ' |')
    print('| 基础规则在可行行里走不完的比例 | ' + ' | '.join(cell(regret(d, S(d, c), t, BASE)[0]) for _, d, c in COND) + ' |')
    print('| 所有一步方法都走不完的可行行占比 | ' + ' | '.join(cell(none_ok(d, S(d, c), t)) for _, d, c in COND) + ' |')
    if t == 2:
        print('\n### 表 2　成功的轨迹，2 cm：各方法减基础规则的完成率差（百分点，逐行配对）［95% 区间］\n')
        print('| 方法 | ' + ' | '.join(n for n, _, _ in COND) + ' |\n|---|' + '---|' * len(COND))
        for m in RULES + RIK:
            if m != BASE:
                print(f'| {LAB[m]} | ' + ' | '.join(cell(stat(d, S(d, c), d[f'{m}/ok2'].astype(float) - d[f'{BASE}/ok2'])).replace('[', '［').replace(']', '］') if m in methods(d, S(d, c)) else '—' for _, d, c in COND) + ' |')
        print('| 事后最优 | ' + ' | '.join(cell(stat(d, S(d, c), hind(d, 2).astype(float) - d[f'{BASE}/ok2'])).replace('[', '［').replace(']', '］') for _, d, c in COND) + ' |')

print('\n### 表 5　失败的轨迹（173 条里长度够的），2 cm：完成率 %［95% 区间］\n')
print('| 方法 | ' + ' | '.join(n for n, _, _ in COND) + ' |\n|---|' + '---|' * len(COND))
print('| 轨迹数 / 行数 | ' + ' | '.join(f'{len(np.unique(d["ep"][S(d, c, False)]))} / {int(S(d, c, False).sum())}' for _, d, c in COND) + ' |')
for m in (BASE, 'pull+layer', 'relaxedik'):
    print(f'| {LAB[m]} | ' + ' | '.join(cell(stat(d, S(d, c, False), d[f'{m}/ok2'])) for _, d, c in COND) + ' |')
print('| 事后最优 | ' + ' | '.join(cell(stat(d, S(d, c, False), hind(d, 2))) for _, d, c in COND) + ' |')
print('| 最好的一步方法在可行行里走不完的比例 | ' + ' | '.join(f'{cell(r)}（{LAB[m].split("（")[0]}）' for r, m in [regret(d, S(d, c, False), 2) for _, d, c in COND]) + ' |')

print('\n### 表 6　Franka 换起点对型号的敏感性，成功的轨迹，2 cm\n')
print('| 轨迹的归属和所用限制 | 轨迹 / 行 | 基础规则 | 回拉 + 硬约束 | RelaxedIK（30 Hz） | 事后最优 | 最好的一步方法在可行行里走不完的比例 |\n|---|---|---|---|---|---|---|')
for name, d, sel in (('全部（主结果）：Panda 和未定场所按 Panda，FR3 场所按 FR3', FR, S(FR, 'start')),
                     ('Panda 场所，Panda 限制', P, S(P, 'start') & (model[P['ep']] == 'panda')), ('未定场所，Panda 限制', P, S(P, 'start') & (model[P['ep']] == 'either')),
                     ('未定场所，FR3 限制', FE, S(FE, 'start')), ('FR3 场所，FR3 限制', F, S(F, 'start')), ('全部，未定场所改按 FR3', FS, S(FS, 'start'))):
    r, m = regret(d, sel, 2)
    print(f'| {name} | {len(np.unique(d["ep"][sel]))} / {int(sel.sum())} | ' + ' | '.join(cell(stat(d, sel, d[f"{k}/ok2"])) for k in (BASE, 'pull+layer', 'relaxedik')) + f' | {cell(stat(d, sel, hind(d, 2)))} | {cell(r)}（{LAB[m].split("（")[0]}） |')

print('\n### 表 7　辅助条件，成功的轨迹，2 cm：没有事后最优运动的行分类\n')
print('| 条件 | 轨迹 / 行 | 最好的规则 | 事后最优 | 走不完的可行行占比 | 某一帧没有逆解 | 每帧有逆解、束 128 仍没找到 | 束加宽后找到 |\n|---|---|---|---|---|---|---|---|')
for d, rn, conds in ((FR, 'Franka', ['rec', 'start'] + [s for s in rr.SHIFTS if s != '0']), (X, 'xArm7', list(rr.SHIFTS))):
    for c in conds:
        sel = S(d, c); r, m = regret(d, sel, 2); w = d.get('hind2_wide', np.zeros(len(sel), bool)); h = hind(d, 2)
        print(f'| {rn} {c} | {len(np.unique(d["ep"][sel]))} / {int(sel.sum())} | {d[f"{m}/ok2"][sel].mean() * 100:.1f}（{LAB[m].split("（")[0]}） | {h[sel].mean() * 100:.1f} | {cell(r)} | '
              f'{int(((d["class"] == 1) & sel & ~h).sum())} | {int(((d["class"] == 2) & sel & ~h).sum())} | {int((w & sel).sum())} |')

print('\n### 表 8　RelaxedIK / RangedIK 的设置，成功的轨迹：完成率 %（关节指令在速度和加速度上限内执行 / 把指令直接当作运动）\n')
print('| 设置 | ' + ' | '.join(f'{n}，2 cm | 1 cm | 5 cm | 被上限截过的行 %' for n, _, _ in COND[:2]) + ' |\n|---|' + '---|' * (4 * 2))
for m in RIK:
    row = []
    for _, d, c in COND[:2]:
        sel = S(d, c); row += [f'{d[f"{m}/ok{t}"][sel].mean() * 100:.1f} / {d[f"{m}/ideal/ok{t}"][sel].mean() * 100:.1f}' for t in (2, 1, 5)] + [f'{(d[f"{m}/n_clip"][sel] > 0).mean() * 100:.1f}']
    print(f'| {LAB[m]} | ' + ' | '.join(row) + ' |')
why = {1: '关节出限位', 2: '自碰撞', 3: '位置落后', 4: '姿态落后超过 5°'}
print('\n失败原因（判定条件 1 / 判定条件 2，占该条件行数的 %，按 5 cm 停止时的原因）：\n')
print('| 方法 | ' + ' | '.join(f'{n}：{" / ".join(why.values())}' for n, _, _ in COND[:2]) + ' |\n|---|---|---|')
for m in [BASE, 'pull+layer'] + RIK:
    print(f'| {LAB[m]} | ' + ' | '.join(' / '.join(f'{(d[f"{m}/reason"][S(d, c)] == k).mean() * 100:.1f}' for k in why) for _, d, c in COND[:2]) + ' |')

# the failures of the posture pull on the recorded placement, one by one
d = FR; sel = np.nonzero((d['cond'] == 'rec') & ~d['pull/ok2'])[0]; why = {1: '关节出限位', 2: '自碰撞', 3: '位置落后超过 5 cm', 4: '姿态落后超过 5°', 0: '位置落后超过 2 cm（未到 5 cm）'}
q = z['q'].astype(np.float64); x = z['x'].astype(np.float64); first, length = z['first'], z['length']
print(f'\n### 表 9　原样回放时"向复位姿态回拉"走不完的 {len(sel)} 条轨迹（共 {int((d["cond"] == "rec").sum())} 条）\n')
print('| 轨迹 | 是否成功 | 型号 | 失败的帧 / 总帧数 | 原因 | 该帧附近工具每帧走的路程 [mm] | 该帧附近记录的关节速度占上限的最大比例 | 规则全程最小可操作度 | 基础规则 | RelaxedIK | 事后最优 |\n|---|---|---|---|---|---|---|---|---|---|---|')
for r in sel:
    e = d['ep'][r]; s, l = first[e], length[e]; k = int(d['pull/kfail'][r]) if d['pull/kfail'][r] >= 0 else int(d['pull/t_lag'][r][1]); k = max(min(k, l - 2), 0)
    lim = np.array(rr.LIMITS['fr3' if model[e] == 'fr3' else 'panda'][2]); a, b = max(k - 3, 0), min(k + 4, l - 1)
    stepmm = np.linalg.norm(np.diff(x[s + a:s + b + 1, :3], axis=0), axis=1).max() * 1e3; vr = (np.abs(np.diff(q[s + a:s + b + 1], axis=0)) * 15 / lim).max(); yn = lambda v: '走完' if v else '走不完'
    print(f'| {e} | {"是" if d["success"][r] else "否"} | {model[e]} | {k} / {l} | {why[int(d["pull/reason"][r])]} | {stepmm:.0f} | {vr:.2f} | {d["pull/min_w"][r]:.4f} | {yn(d[BASE + "/ok2"][r])} | {yn(d["relaxedik/ok2"][r])} | {"有" if hind(d, 2)[r] else "无"} |')
