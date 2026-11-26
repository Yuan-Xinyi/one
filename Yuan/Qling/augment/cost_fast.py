"""Measured cost of the single-request pipeline on the lean core (augment/fastpipe.py), one CPU thread, on the twelve
representative requests of augment/cost.py and with the same split of the time.
    python -m augment.cost_fast          # -> augment/runs/cost_fast.json, cost_fast.md
"""
import json, os, time
import numpy as np
from . import task as T, fast as F, fastpipe as FP, fastver as FV, cost as C

OUT = os.path.join(os.path.dirname(__file__), 'runs')


def main():
    f = F.Fast(); fv = FV.FastVer(); reqs = [T.Request(fam, 0, a, c, cone) for fam, a, c, cone in C.REQS]; FP.solve(f, reqs[0]); FP.solve(f, reqs[0], verifier=fv); rows = []
    for r in reqs:
        d = dict(id=r.id, length=r.length, samples=len(r.sample())); S = r.sample(); P = r.at(S)[0]
        # the whole request, five times (median); then every candidate of the pool once, for the per-trial figures
        runs2 = [FP.solve(f, r, verifier=fv) for _ in range(5)]; d['t_verify_c'] = float(np.median([x['t_verify'] for x in runs2])); d['t_total_c'] = float(np.median([x['t_total'] for x in runs2])); assert runs2[0]['valid'] == FP.solve(f, r)['valid']
        runs = [FP.solve(f, r) for _ in range(5)]; o = runs[0]; d.update(valid=o['valid'], attempts=o['attempts'], projections=o['projections'], **{k: float(np.median([x[k] for x in runs])) for k in ('t_seed', 't_project', 't_trial', 't_verify', 't_total')})
        sd, zz, p0 = FP.seeds(r); t0 = time.perf_counter(); q, ok = f.project(sd, p0, zz, r.cone); d['t_project1024'] = time.perf_counter() - t0; d['legal'] = int(ok.sum()); tr = []
        for j in np.nonzero(ok)[0][:128]:
            t0 = time.perf_counter(); t, so, qo, st = f.rollout(S, P, r.cone, q[j]); tr.append((time.perf_counter() - t0, t == 0, st[0], st[1]))
        tr = np.array(tr, float)
        if len(tr):
            okm = tr[:, 1] > 0; d['n_ok'], d['n_bad'] = int(okm.sum()), int((~okm).sum()); d['us_step'] = float(1e6 * tr[:, 0].sum() / tr[:, 2].sum())
            d['t_ok'] = float(tr[okm, 0].mean()) if okm.any() else None; d['t_bad'] = float(tr[~okm, 0].mean()) if (~okm).any() else None; d['t_all128'] = float(tr[:, 0].sum())
        rows.append(d); print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)
    json.dump(rows, open(f'{OUT}/cost_fast.json', 'w'), indent=1); ms = lambda x, n=1: '—' if x is None else f'{1e3 * x:.{n}f}'
    with open(f'{OUT}/cost_fast.md', 'w') as fh:
        fh.write('| 请求 | 路径长 (m) | 路径采样点 | 1024 次投影 (ms) | 走完的试走 (ms) | 失败的试走 (ms) | 每步 (µs) | 池内 128 个候选全部试一遍 (ms) | 整个请求：试了几个 | 投影 (ms) | 试走 (ms) | 验证，参考实现 (ms) | 验证，编译版 (ms) | 合计，参考验证 (ms) | 合计，编译版验证 (ms) |\n|' + '---|' * 15 + '\n')
        for d in rows:
            g = d.get
            fh.write(f"| {d['id'][4:]} | {d['length']:.2f} | {d['samples']} | {ms(g('t_project1024'))} | {ms(g('t_ok'))}（{g('n_ok', 0)} 次） | {ms(g('t_bad'))}（{g('n_bad', 0)} 次） | {g('us_step', 0):.1f} | {ms(g('t_all128'), 0)} | "
                     f"{g('attempts')}{'' if g('valid') else '（没有有效路径）'} | {ms(g('t_seed') + g('t_project'))} | {ms(g('t_trial'))} | {ms(g('t_verify'))} | {ms(g('t_verify_c'))} | {ms(g('t_total'))} | {ms(g('t_total_c'))} |\n")
    print(open(f'{OUT}/cost_fast.md').read())


if __name__ == '__main__':
    main()
