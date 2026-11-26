"""Measured cost of the reference pipeline on representative requests (plan, section 0, item 2), split into candidate
generation, trial runs that fail, trial runs that complete (with the share of the correction layer) and full verification,
by path length and number of path samples.
    python -m augment.cost          # -> augment/runs/cost.json, cost.md
CPU columns: 4 threads (torch.set_num_threads(4)); the layer's per-row solves and the verifier are single-threaded numpy / scipy.
GPU columns: one RTX 4090, synchronised, one batch.  The machine was shared with other jobs while this ran.
"""
import json, os, time
import numpy as np, torch
from . import gen as G, task as T, starts as ST, run as R, verify as V, scene as SC

OUT = os.path.join(os.path.dirname(__file__), 'runs'); L = SC.L_REACH; MID, LEFT = (0.55 * L, 0.0), (0.55 * L, 0.40 * L)
REQS = [('s_curve', 1, MID, 30), ('s_curve', 4, MID, 30), ('s_curve', 8, MID, 30), ('round_rect', 1, MID, 30), ('round_rect', 4, MID, 30), ('round_rect', 8, MID, 30),
        ('spiral', 1, MID, 30), ('spiral', 4, MID, 30), ('spiral', 8, MID, 30), ('spiral', 4, LEFT, 5), ('spiral', 6, LEFT, 30), ('loops', 8, LEFT, 30)]


def main():
    torch.set_num_threads(4); mc, mg = G.Model(device='cpu'), G.Model(device='cuda'); rows = []
    reqs = [T.Request(f, 0, a, c, cone) for f, a, c, cone in REQS]; ST.pools(mg, reqs[:1]); ST.pools(mc, reqs[:1], n_seed=64, n_dir=8)          # warm-up (table, CUDA)
    for r in reqs:
        d = dict(id=r.id, length=r.length, samples=len(r.sample()))
        for name, m, kw in (('cpu1024', mc, {}), ('cpu128', mc, dict(n_seed=128, n_dir=8)), ('gpu1024', mg, {})):
            t0 = time.perf_counter(); cands, st = ST.pools(m, [r], **kw); torch.cuda.synchronize(); d[f'pool_{name}'] = time.perf_counter() - t0; d[f'pool_{name}_n'] = st[0]['legal']
        cands, st = ST.pools(mg, [r]); starts = cands[0][np.isfinite(cands[0][:, 0])]; d['pool'] = len(starts)
        # single trials on the CPU: the first 8 candidates, one at a time
        tr = []
        for j in range(min(8, len(starts))):
            tm = {}; t0 = time.perf_counter(); o = R.trials(mc, [r], [starts[j:j + 1]], timing=tm)[0]; dt = time.perf_counter() - t0
            tr.append(dict(t=dt, ok=bool(o['term'][0] == 0), s=float(o['s'][0]), it=tm['n_iter'], model=tm['model'], step=tm['step'], layer=tm['layer'], solves=tm['n_solve'], path=o['paths'].get(0)))
        ok = [x for x in tr if x['ok']]; bad = [x for x in tr if not x['ok']]; d['n_ok8'], d['n_bad8'] = len(ok), len(bad)
        for key, grp in (('ok', ok), ('bad', bad)):
            if grp:
                d[f't_{key}'] = float(np.mean([x['t'] for x in grp])); d[f'it_{key}'] = float(np.mean([x['it'] for x in grp])); d[f'layer_{key}'] = float(np.mean([x['layer'] for x in grp]))
                d[f'model_{key}'] = float(np.mean([x['model'] for x in grp])); d[f'solve_frac_{key}'] = float(np.mean([x['solves'] / max(x['it'], 1) for x in grp]))
        if bad:
            d['bad_progress'] = float(np.mean([x['s'] for x in bad]) / r.length)
        # the first 8 as one batch on the CPU; all on the GPU
        if len(starts):
            t0 = time.perf_counter(); R.trials(mc, [r], [starts[:8]]); d['t_batch8_cpu'] = time.perf_counter() - t0
            tm = {}; t0 = time.perf_counter(); o = R.trials(mg, [r], [starts], timing=tm)[0]; torch.cuda.synchronize(); d['t_gpu_all'] = time.perf_counter() - t0; d['gpu_rows'] = len(starts); d['gpu_ok'] = int((o['term'] == 0).sum())
            first = next((x for x in tr if x['ok']), None); p = first['path'] if first else (next(iter(o['paths'].values())) if o['paths'] else None)
            if p is not None:
                v = V.verify(r, *p); d['t_verify'] = v['t_verify']; d['n_checked'] = v['n_checked']; d['valid'] = v['status'] == 'valid'
            # sequential Try-K with early stop on the CPU: pool of 128 projections, trials in order until the first complete path, verification
            if first:
                k = tr.index(first); d['try_k'] = k + 1; d['t_first'] = d['pool_cpu128'] + sum(x['t'] for x in tr[:k + 1]) + d.get('t_verify', 0.0)
        rows.append(d); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)
    json.dump(rows, open(f'{OUT}/cost.json', 'w'), indent=1)
    f = lambda x, k=1e3, n=0: '—' if x is None else f'{k * x:.{n}f}'
    with open(f'{OUT}/cost.md', 'w') as fh:
        fh.write('| 请求 | 路径长 (m) | 路径采样点 | 候选生成 1024 次投影，CPU / GPU (ms) | 候选生成 128 次投影，CPU (ms) | 走完的试走，CPU (ms) | 其中修正层 (ms) | 每步耗时 (ms) | 失败的试走，CPU (ms) | 失败时平均走到 | 完整验证 (ms) | 验证点数 | GPU 一批：行数 / 总耗时 (s) / 每行 (ms) | 顺序试到首个有效解，CPU (s)：试了几个 |\n|' + '---|' * 14 + '\n')
        for d in rows:
            g = d.get
            fh.write(f"| {d['id'][4:]} | {d['length']:.2f} | {d['samples']} | {f(g('pool_cpu1024'))} / {f(g('pool_gpu1024'))} | {f(g('pool_cpu128'))} | {f(g('t_ok'))}（{d['n_ok8']} 次） | {f(g('layer_ok'))} | {f(g('t_ok') / g('it_ok'), n=2) if g('t_ok') else '—'} | "
                     f"{f(g('t_bad'))}（{d['n_bad8']} 次） | {f(g('bad_progress'), 100) + ' %' if g('bad_progress') is not None else '—'} | {f(g('t_verify'))} | {g('n_checked', '—')} | "
                     f"{g('gpu_rows', 0)} / {f(g('t_gpu_all'), 1, 1)} / {f(g('t_gpu_all') / g('gpu_rows')) if g('gpu_rows') else '—'} | {f(g('t_first'), 1, 2) + '：' + str(g('try_k')) if g('t_first') else '—'} |\n")
    print(open(f'{OUT}/cost.md').read())


if __name__ == '__main__':
    main()
