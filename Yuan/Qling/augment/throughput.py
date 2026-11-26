"""Throughput of the single-request pipeline on the lean core, development sources (a first look at plan section 13; the formal
E3 uses test sources and the baselines).  Request stream of augment.task.stream: four classes in equal shares, continuous
parameters, cone 15 deg.  A request is solved by sequential Try-K with early stop (at most 128 candidates of one block of 1024
projections) and its path is checked by the compiled copy of the verifier inside the measured time; afterwards a sample of the
valid paths is checked again by the reference verifier.
    python -m augment.throughput [n] [workers] [pipe]   # -> augment/runs/throughput_<n>_<workers>[_<pipe>].json, .md
pipe: 'try' (default; sequential Try-K, augment/fastpipe.py) | 'table1' | 'table8' | 'sheet1' | 'sheet8' | 'sheet1p' | 'sheet8p' (start read from the plane table, or from the sheets first, at most 1 or 8; a trailing p: the pointwise rule for returning a request without a trial;
attempts, augment/planepipe.py; in the split of the time "seed" is then the table lookup and "projection" the carrying of the
stored configurations onto the first path point).
Workers are processes with one thread each.  Reported: wall time of the queue with the workers started beforehand, valid
outputs, attempts, the split of the time, per-request latency; process start and library load are reported apart.
"""
import json, multiprocessing as mp, os, sys, time
import numpy as np
from . import task as T, fast as F, fastpipe as FP, fastver as FV, verify as V, planepipe as PP, plane as PL

OUT = os.path.join(os.path.dirname(__file__), 'runs'); SOURCES = [('s_curve', 0), ('round_rect', 0), ('switchback', 0), ('loops', 0)]; CLASSES = ('温和', '仅大尺度', '仅远位置', '联合极端')
_S = {}


PIPE = sys.argv[3] if len(sys.argv) > 3 else 'try'


def _solve(r):
    if PIPE == 'try':
        return FP.solve(_S['f'], r, verifier=_S['v'], ik_iters=50)
    o = PP.solve(_S['f'], r, k_max=int(PIPE[5:].rstrip('p')), sheets=PIPE.startswith('sheet'), ret='point' if PIPE.endswith('p') else 'class', verifier=_S['v']); o.update(t_seed=o['t_lookup'], t_project=o['t_start'], candidates=o['starts'], projections=0); return o


def _init():
    _S['f'] = F.Fast(); _S['v'] = FV.FastVer(); FP.table()
    if PIPE != 'try':
        PP.RD.load(15.0) if PP.TABLE == 'radial' else PL.load(15.0)
    if PIPE.startswith('sheet'):
        PP.SH.load(15.0, src=PP.TABLE)
    _solve(T.Request('s_curve', 0, 1.0, T.SRC_CENTRE, 15.0))          # load and warm up


def _one(job):
    i, sp = job; r = T.Request(sp['family'], sp['inst'], sp['a'], (sp['cx'], sp['cy']), sp['cone'], sp['psi'], sp['split'], sp['tool'], uid=sp['uid'])          # the pattern table is built once per process, not sent with every request
    t0 = time.perf_counter(); o = _solve(r)
    return dict(i=i, verdict=o.get('verdict', 'valid' if o['valid'] else 'failed'), valid=o['valid'], attempts=o['attempts'], candidates=o['candidates'], projections=o['projections'], t=time.perf_counter() - t0, t_seed=o['t_seed'], t_project=o['t_project'], t_trial=o['t_trial'], t_verify=o['t_verify'],
                n_out=0 if o['path'] is None else len(o['path'][0]), path=o['path'] if o['valid'] and i % 50 == 0 else None, done=time.time())


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 1; reqs, cls = T.stream(n, SOURCES); jobs = [(i, dict(r.spec(), uid=r.uid)) for i, r in enumerate(reqs)]; t0 = time.time()
    if nw == 1:
        _init(); t_load = time.time() - t0; t1 = time.time(); res = [_one(j) for j in jobs]
    else:
        pool = mp.get_context('spawn').Pool(nw, initializer=_init); pool.map(abs, range(4 * nw)); t_load = time.time() - t0; t1 = time.time(); res = pool.map(_one, jobs, chunksize=8); pool.close()
    wall = time.time() - t1; res.sort(key=lambda d: d['i']); valid = np.array([d['valid'] for d in res]); att = np.array([d['attempts'] for d in res]); lat = np.array([d['t'] for d in res]); done = np.array([d['done'] for d in res]) - t1
    # the reference verifier on the sampled valid paths
    chk = [(reqs[d['i']], *d['path']) for d in res if d['path'] is not None]; agree = sum(V.verify(*c)['status'] == 'valid' for c in chk)
    S = dict(n=n, workers=nw, t_load=t_load, wall=wall, valid=int(valid.sum()), attempts=int(att.sum()), per_s=valid.sum() / wall, req_per_s=n / wall, recheck=[agree, len(chk)],
             split={k: float(sum(d[k] for d in res)) for k in ('t_seed', 't_project', 't_trial', 't_verify')}, cpu=float(lat.sum()),
             lat_valid=[float(np.percentile(lat[valid], p)) for p in (50, 95, 99, 100)] if valid.any() else None, lat_all=[float(np.percentile(lat, p)) for p in (50, 95, 99, 100)],
             by_class={c: dict(n=int((cls == k).sum()), valid=int(valid[cls == k].sum()), attempts=float(att[cls == k].mean()), lat50=float(np.median(lat[cls == k])), lat95=float(np.percentile(lat[cls == k], 95)), cpu=float(lat[cls == k].sum()),
                                 length=float(np.mean([reqs[i].length for i in np.nonzero(cls == k)[0]]))) for k, c in enumerate(CLASSES)},
             prefix={str(m): dict(t=float(np.max(done[:m])), valid=int(valid[:m].sum())) for m in (1, 10, 100, 1000, 10000) if m <= n} if nw == 1 else None)
    tag = ('' if PIPE == 'try' else f'_{PIPE}' + ('_radial' if PP.TABLE == 'radial' else '')) + F.VTAG; S['pipe'] = PIPE; np.savez_compressed(f'{OUT}/throughput_{n}_{nw}{tag}.npz', valid=valid, attempts=att, t=lat, cls=cls, verdict=np.array([d['verdict'] for d in res])); json.dump(S, open(f'{OUT}/throughput_{n}_{nw}{tag}.json', 'w'), indent=1, ensure_ascii=False); ms = lambda x: f'{1e3 * x:.1f}'
    with open(f'{OUT}/throughput_{n}_{nw}{tag}.md', 'w') as fh:
        fh.write(f'{n} 个请求，{nw} 个进程（每个 1 个线程）。加载和预热 {t_load:.2f} 秒（不计入下面的时间）。队列墙钟 {wall:.2f} 秒：有效输出 {valid.sum()} 条，每秒 {valid.sum() / wall:.0f} 条有效输出、{n / wall:.0f} 个请求；'
                 f'完整尝试 {att.sum()} 次，接受率（有效 / 尝试）{100 * valid.sum() / max(att.sum(), 1):.1f}%。抽查的 {len(chk)} 条有效路径在参考验证器里通过 {agree} 条。\n\n')
        sp = S['split']; tot = sum(sp.values())
        fh.write(f'时间分解（各进程 CPU 时间之和 {S["cpu"]:.2f} 秒）：近邻种子 {100 * sp["t_seed"] / S["cpu"]:.0f}%，首点投影 {100 * sp["t_project"] / S["cpu"]:.0f}%，试走 {100 * sp["t_trial"] / S["cpu"]:.0f}%，验证 {100 * sp["t_verify"] / S["cpu"]:.0f}%，其余（路径采样等）{100 * (S["cpu"] - tot) / S["cpu"]:.0f}%。\n\n')
        fh.write('| 类别 | 请求 | 平均路径长 (m) | 有效 | 平均尝试次数 | 单请求耗时中位数 (ms) | 95% 分位 (ms) | 占总 CPU 时间 |\n|---|---|---|---|---|---|---|---|\n')
        for c, b in S['by_class'].items():
            fh.write(f"| {c} | {b['n']} | {b['length']:.2f} | {b['valid']}（{100 * b['valid'] / max(b['n'], 1):.0f}%） | {b['attempts']:.1f} | {ms(b['lat50'])} | {ms(b['lat95'])} | {100 * b['cpu'] / S['cpu']:.0f}% |\n")
        fh.write(f"\n单请求耗时（全部请求）：中位数 {ms(S['lat_all'][0])} ms，95% 分位 {ms(S['lat_all'][1])} ms，99% 分位 {ms(S['lat_all'][2])} ms，最大 {ms(S['lat_all'][3])} ms。\n")
        if S['prefix']:
            fh.write('\n| 队列前缀 | ' + ' | '.join(S['prefix']) + ' |\n|---|' + '---|' * len(S['prefix']) + '\n| 累计时间 (s) | ' + ' | '.join(f"{v['t']:.3f}" for v in S['prefix'].values()) + ' |\n| 累计有效数 | ' + ' | '.join(str(v['valid']) for v in S['prefix'].values()) + ' |\n')
    print(open(f'{OUT}/throughput_{n}_{nw}{tag}.md').read())


if __name__ == '__main__':
    main()
