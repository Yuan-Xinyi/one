"""Development question after E0: the margin ascent does not change which requests are solved; does it change the quality of the
returned path?  The 432 E0 requests through the lean pipeline (first valid path of each request, projection cap 50) with the
rule at 2.5 rad/m, at 10 rad/m and without it; quality from the verifier: smallest joint margin, smallest pair clearance,
smallest arm-table clearance, largest tilt relative to the cone, joint travel per metre of path.
    python -m augment.rule_quality          # -> augment/runs/e0/rule_quality.md
"""
import os
import numpy as np
from . import task as T, fast as F, fastpipe as FP, fastver as FV

OUT = os.path.join(os.path.dirname(__file__), 'runs', 'e0')


def main():
    rq = T.e0_requests(); f = F.Fast(); fv = FV.FastVer(); res = {}
    for name, par in (('不用裕度上升律', dict(rule='none')), ('2.5 rad/m（主设定）', {}), ('10 rad/m', dict(ks=10.0))):
        res[name] = [FP.solve(f, r, verifier=fv, ik_iters=50, **par) for r in rq]
    ok = np.all([[o['valid'] for o in v] for v in res.values()], 0); rows = []
    for name, v in res.items():
        st = [o['stats'] for o, k in zip(v, ok) if k]; g = lambda key: np.array([s[key] for s in st]); L = np.array([r.length for r, k in zip(rq, ok) if k]); cone = np.array([r.cone for r, k in zip(rq, ok) if k])
        rows.append(f"| {name} | {sum(o['valid'] for o in v)} | {np.mean([o['attempts'] for o, k in zip(v, ok) if k]):.2f} | {np.median(g('min_joint_margin')):.3f} / {np.percentile(g('min_joint_margin'), 10):.3f} | {1e3 * np.median(g('min_pair_clear')):.0f} / {1e3 * np.percentile(g('min_pair_clear'), 10):.0f} | "
                    f"{1e3 * np.median(g('min_table_clear')):.0f} / {1e3 * np.percentile(g('min_table_clear'), 10):.0f} | {np.median(g('max_cone_deg') / cone):.2f} / {np.percentile(g('max_cone_deg') / cone, 90):.2f} | {np.median(g('joint_travel') / L):.1f} / {np.percentile(g('joint_travel') / L, 90):.1f} |")
    out = f'三种设定都有解的请求 {int(ok.sum())} 个；每格是这些请求上的中位数 / 较差一侧的 10% 分位（最大倾角和关节行程是 90% 分位）。\n\n| 设定 | 有解的请求 | 平均尝试次数 | 最小关节余量（占关节范围） | 最小连杆间距 (mm，上限 100) | 手臂离桌面最小间距 (mm) | 最大倾角 / 锥半角 | 关节行程 (rad / 每米路径) |\n|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows) + '\n'
    open(f'{OUT}/rule_quality.md', 'w').write(out); print(out)


if __name__ == '__main__':
    main()
