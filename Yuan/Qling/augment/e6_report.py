"""Pooled tables of the formal E6 run (three test sources, three seeds) and the count of the comparisons fixed beforehand
(settings: reports/augment_e6_cpgen_settings_1127_zh.md, section 5).
    AUG_E6_SPLIT=test python -m augment.e6_report          # -> runs/e6_test/pooled.md, pooled.json
"""
import json, os
from . import e6 as E

SRC = ('s_curve0', 'spiral0', 'round_rect0') if E.SPLIT == 'test' else ('arc0', 'switchback0'); ROWS = [('src', 500), ('conv', 100), ('conv', 500), ('seq', 100), ('seq', 500), ('tab', 100), ('tab', 500), ('tabc', 100), ('tabc', 500)]
ZH = dict(src='只有源示范', conv='常规范围', seq='极端，顺序尝试', tab='极端，查表', tabc='极端，查表固定次序（变体）'); TZ = dict(A='协议 A（IKLink 给起点）', C='协议 C（训练集里最近变换的起点）', B='协议 B（回归网络给起点）')


def main():
    R = {s: json.load(open(f'{E.OUT}/{s}/eval.json')) for s in SRC}; out = []; P = {}
    def cell(src, g, size, k, proto, j):
        v = [R[src][f'{g}_{size}_s{s}'].get(f'{k}_{proto}') for s in E.SEEDS]; return (0, 0, 0) if v[0] is None else (sum(x['ok'][j] for x in v), sum(x['n'] for x in v), sum(x['start_legal'] for x in v))
    for proto in ('A', 'C', 'B'):
        for j, tol in enumerate(E.TOLS):
            out += [f'**{TZ[proto]}，位置容差 {1e3 * tol:g} mm**（三条源示范、三个种子相加：走完并通过验证的请求数 / 请求数）', '', '| 训练数据 | 条数 | 范围内 | 留出的一侧 | 留出的组合 | 留出的尺度 |' + (' 起点合法 |' if proto != 'A' else ''), '|---|---|---|---|---|---|' + ('---|' if proto != 'A' else '')]
            for g, size in ROWS:
                row = []; leg = [0, 0]
                for k in E.TESTS:
                    c = [cell(s, g, size, k, proto, j) for s in SRC]; a, b = sum(x[0] for x in c), sum(x[1] for x in c); row.append(f'{a} / {b}（{100 * a / max(b, 1):.0f}%）'); leg[0] += sum(x[2] for x in c); leg[1] += b; P[f'{proto}_{tol}_{g}_{size}_{k}'] = [a, b]
                out.append(f"| {ZH[g]} | {1 if g == 'src' else size} | " + ' | '.join(row) + (f' | {leg[0]} / {leg[1]} |' if proto != 'A' else ' |'))
            out.append('')
    # the comparisons fixed beforehand: extreme-500 against conventional-500, 5 mm, protocols A and C, three held-out groups, every source
    hold = []; n = 0
    for proto in ('A', 'C'):
        for g in ('seq', 'tab'):
            for s in SRC:
                for k in ('side', 'combo', 'scale'):
                    a = cell(s, g, 500, k, proto, 1)[0]; b = cell(s, 'conv', 500, k, proto, 1)[0]; n += 1
                    if a > b:
                        hold.append((proto, g, s, k))
                    else:
                        out.append(f'不成立：协议 {proto}，{ZH[g]}，{s}，{k}：{a} 对常规范围的 {b}')
    out.append(f'事先写下的 {n} 个比较里成立 {len(hold)} 个。'); P['criterion'] = [len(hold), n]
    open(f'{E.OUT}/pooled.md', 'w').write('\n'.join(out)); json.dump(P, open(f'{E.OUT}/pooled.json', 'w'), indent=1); print('\n'.join(out))


if __name__ == '__main__':
    main()
