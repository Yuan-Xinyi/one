"""Do the two reference routes produce valid witnesses?  Twelve requests (easy to extreme), next to the stepper from 128 starts.
    python -m augment.ref_trial          # -> augment/runs/ref_trial.md
Every count is of paths that passed the common verifier.
"""
import os, time
import numpy as np, torch
from . import gen as G, task as T, starts as ST, run as R, scene as SC, verify as V, refopt as RO, iklink_ref as IK

SPEC = [('s_curve', 1, (0.55, 0), 5), ('spiral', 4, (0.55, 0), 30), ('spiral', 6, (0.55, 0), 5), ('spiral', 8, (0.55, 0), 5), ('spiral', 8, (0.55, 0), 30), ('spiral', 2, (0.25, 0), 5), ('spiral', 2, (0.25, 0), 30),
        ('spiral', 6, (0.85, 0), 5), ('loops', 6, (0.55, 0), 5), ('loops', 8, (0.85, 0), 30), ('spiral', 4, (0.55, 0.4), 5), ('round_rect', 8, (0.55, 0), 30)]


def main():
    m = G.Model(); L = SC.L_REACH; print(IK.setup(m).splitlines()[-1])
    reqs = [T.Request(f, 0, a, (c[0] * L, c[1] * L), cone) for f, a, c, cone in SPEC]; cands, stats = ST.pools(m, reqs); starts = [c[np.isfinite(c[:, 0])] for c in cands]
    out = R.trials(m, reqs, starts); jobs = [(reqs[i], *o['paths'][j]) for i, o in enumerate(out) for j in o['paths']]; vr = iter(R.verify_many(jobs)); n_step = [sum(next(vr)['status'] == 'valid' for _ in o['paths']) for o in out]
    opt = []
    for r, st in zip(reqs, starts):
        sols, info = RO.solve(m, r, st); opt.append((sum(V.verify(r, S, Q)['status'] == 'valid' for S, Q in sols), info))
    ik = {}
    for ns in (100, 300):
        res = IK.run(reqs, f'trial{ns}', samples=ns, proc=12); ik[ns] = []
        for r, x in zip(reqs, res):
            ok = x is not None and not x.get('first') and x['reconfig'] == 0 and not x['truncated']; v = V.verify(r, *IK.refine(m, r, x['S'], x['Q']))['status'] == 'valid' if ok else False
            ik[ns].append((v, x))
    f = lambda v, x: '没有结果' if x is None else ('首点没有构型' if x.get('first') else (('有效' if v else ('未通过验证' if x['reconfig'] == 0 and not x['truncated'] else ('中断' if x['truncated'] else f"重构 {x['reconfig']} 次"))) + f"，{x['time_s']:.0f} s"))
    with open(os.path.join(os.path.dirname(__file__), 'runs', 'ref_trial.md'), 'w') as fh:
        fh.write('| 请求 | 路径长 (m) | 候选池 | 步进器：128 个起点里有效的条数 | 全路径优化：32 条初始路径里有效的条数，耗时 | IKLink 每点 100 个样本 | IKLink 每点 300 个样本 |\n|---|---|---|---|---|---|---|\n')
        for i, r in enumerate(reqs):
            fh.write(f"| {r.id[4:]} | {r.length:.2f} | {len(starts[i])} | {n_step[i]} | {opt[i][0]}，{opt[i][1]['t']:.1f} s | {f(*ik[100][i])} | {f(*ik[300][i])} |\n")
    print(open(os.path.join(os.path.dirname(__file__), 'runs', 'ref_trial.md')).read())


if __name__ == '__main__':
    main()
