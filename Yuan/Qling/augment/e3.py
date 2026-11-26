"""E3 (plan, section 13): generation speed on test sources.  Four test sources (open: s_curve 0, closed: round_rect 0, back and
forth: switchback 0, self-crossing: loops 0; formal test set), request stream of augment.task.stream (four classes in equal
shares, continuous parameters, cone 15 deg, random order).  Workers are processes with one thread each; the verification by the
compiled copy of the verifier is inside the measured time; the load of libraries and tables and one warm-up request per worker
are outside it and reported apart, as is the build of the tables.
    python -m augment.e3 queue <pipe> <workers> [rep]            # fixed queue of 10,000 (stream seed 0)   -> runs/e3/queue_<pipe>_<workers>_r<rep>.json, .npz
    python -m augment.e3 timed <pipe> <workers> <budget> [seed]  # equal time: valid outputs finished within <budget> s -> runs/e3/timed_<pipe>_<workers>_<budget>_s<seed>.json
    python -m augment.e3 cold <pipe>                             # one fresh process: imports, load, first request (no warm-up)
    python -m augment.e3 build <workers>                         # build of the third version's tables for the marker at 15 deg with <workers> processes
    python -m augment.e3 dup                                     # near-duplicate rate of the stream
    python -m augment.e3 table                                   # -> runs/e3/tables.md
pipe: try (sequential Try-K, at most 128 candidates, projection cap 50) | v3k1 | v3k8 (table pipeline, third version, at most 1 / 8
attempts) | v2k1 | v2k8 (second version: tables over the whole plane).
"""
import json, multiprocessing as mp, os, sys, time
import numpy as np
from . import task as T, scene as SC

SPLIT = os.environ.get('AUG_E3_SPLIT', 'test')          # 'dev': the same four families on development sources, for trying the script out (-> runs/e3_dev)
OUT = os.path.join(os.path.dirname(__file__), 'runs', 'e3' if SPLIT == 'test' else 'e3_dev'); os.makedirs(OUT, exist_ok=True)
SOURCES = [('s_curve', 0), ('round_rect', 0), ('switchback', 0), ('loops', 0)]; CLASSES = ('温和', '仅大尺度', '仅远位置', '联合极端'); NQ = 10000
_S = {}


def _solve(r):
    from . import fastpipe as FP, planepipe as PP
    pipe = _S['pipe']
    if pipe == 'try':
        return FP.solve(_S['f'], r, verifier=_S['v'], ik_iters=50)
    o = PP.solve(_S['f'], r, k_max=int(pipe[3:]), sheets=True, ret='point', verifier=_S['v'], table='radial' if pipe.startswith('v3') else 'plane'); o.update(t_seed=o['t_lookup'], t_project=o['t_start'], candidates=o['starts'], projections=0); return o


def _init(pipe, warm=True):
    from . import fast as F, fastpipe as FP, fastver as FV, planepipe as PP, plane as PL
    _S['pipe'] = pipe; _S['f'] = F.Fast(); _S['v'] = FV.FastVer(); FP.table()
    if pipe.startswith('v3'):
        PP.RD.load(15.0); PP.SH.load(15.0, src='radial')
    elif pipe.startswith('v2'):
        PL.load(15.0); PP.SH.load(15.0)
    if warm:
        _solve(T.Request('s_curve', 0, 1.0, T.SRC_CENTRE, 15.0, split=SPLIT))


def _one(job):
    i, sp = job; r = T.Request(sp['family'], sp['inst'], sp['a'], (sp['cx'], sp['cy']), sp['cone'], sp['psi'], sp['split'], sp['tool'], uid=sp['uid'])
    t0 = time.perf_counter(); o = _solve(r); dt = time.perf_counter() - t0
    return dict(i=i, verdict=o.get('verdict', 'valid' if o['valid'] else 'failed'), valid=o['valid'], attempts=o['attempts'], t=dt, t_seed=o['t_seed'], t_project=o['t_project'], t_trial=o['t_trial'], t_verify=o['t_verify'],
                n_out=0 if o['path'] is None else len(o['path'][0]), path=o['path'] if o['valid'] and i % 50 == 0 else None, done=time.time())


def stream(n, seed=0):
    reqs, cls = T.stream(n, SOURCES, seed=seed, split=SPLIT); return reqs, cls


def queue(pipe, nw, rep):
    from . import verify as V
    reqs, cls = stream(NQ); jobs = [(i, dict(r.spec(), uid=r.uid)) for i, r in enumerate(reqs)]; t0 = time.time()
    if nw == 1:
        _init(pipe); t_load = time.time() - t0; t1 = time.time(); res = [_one(j) for j in jobs]
    else:
        pool = mp.get_context('spawn').Pool(nw, initializer=_init, initargs=(pipe,)); pool.map(abs, range(4 * nw)); t_load = time.time() - t0; t1 = time.time(); res = pool.map(_one, jobs, chunksize=8); pool.close()
    wall = time.time() - t1; res.sort(key=lambda d: d['i']); valid = np.array([d['valid'] for d in res]); att = np.array([d['attempts'] for d in res]); lat = np.array([d['t'] for d in res]); done = np.array([d['done'] for d in res]) - t1
    chk = [(reqs[d['i']], *d['path']) for d in res if d['path'] is not None]; agree = sum(V.verify(*c)['status'] == 'valid' for c in chk) if rep == 0 else None          # the reference verifier on every 50th valid path (first repetition)
    ln = np.array([r.length for r in reqs]); nout = np.array([d['n_out'] for d in res])
    S = dict(pipe=pipe, n=NQ, workers=nw, rep=rep, t_load=t_load, wall=wall, valid=int(valid.sum()), attempts=int(att.sum()), per_s=float(valid.sum() / wall), req_per_s=NQ / wall, recheck=[agree, len(chk)],
             split={k: float(sum(d[k] for d in res)) for k in ('t_seed', 't_project', 't_trial', 't_verify')}, cpu=float(lat.sum()), lat_valid=[float(np.percentile(lat[valid], p)) for p in (50, 95, 99, 100)], lat_all=[float(np.percentile(lat, p)) for p in (50, 95, 99, 100)],
             lat_unsolved=[float(np.percentile(lat[~valid], p)) for p in (50, 95, 99, 100)] if (~valid).any() else None, length_valid=float(ln[valid].sum()), waypoints_valid=int(nout[valid].sum()),
             by_class={c: dict(n=int((cls == k).sum()), valid=int(valid[cls == k].sum()), attempts=float(att[cls == k].mean()), lat50=float(np.median(lat[cls == k])), lat95=float(np.percentile(lat[cls == k], 95)), cpu=float(lat[cls == k].sum()), length=float(ln[cls == k].mean())) for k, c in enumerate(CLASSES)},
             prefix={str(m): dict(t=float(np.max(done[:m])), valid=int(valid[:m].sum())) for m in (1, 10, 100, 1000, 10000)} if nw == 1 else None)
    tag = f'queue_{pipe}_{nw}_r{rep}'; json.dump(S, open(f'{OUT}/{tag}.json', 'w'), indent=1, ensure_ascii=False)
    if rep == 0:
        np.savez_compressed(f'{OUT}/{tag}.npz', valid=valid, attempts=att, t=lat, cls=cls, verdict=np.array([d['verdict'] for d in res]), done=done, length=ln, n_out=nout)
    print(f"{tag}: load {t_load:.2f} s, wall {wall:.2f} s, valid {valid.sum()}, attempts {att.sum()}, {valid.sum() / wall:.0f} valid/s, cpu {lat.sum():.1f} s, latency all {[round(1e3 * x, 1) for x in S['lat_all']]} ms, recheck {agree} of {len(chk)}", flush=True)


def timed(pipe, nw, budget, seed):
    n = int(budget * (65 * nw if pipe == 'try' else 230 * nw) * 1.3) + 2000; reqs, cls = stream(n, seed); jobs = [(i, dict(r.spec(), uid=r.uid)) for i, r in enumerate(reqs)]; t0 = time.time()          # n: upper guesses of requests per second and worker, only to size the stream (a run that uses it up is marked)
    pool = mp.get_context('spawn').Pool(nw, initializer=_init, initargs=(pipe,)); pool.map(abs, range(4 * nw)); t_load = time.time() - t0; t1 = time.time(); res = []
    for d in pool.imap_unordered(_one, jobs, chunksize=8):
        d['path'] = None; res.append(d)
        if d['done'] > t1 + budget + 0.5:
            break
    pool.terminate(); res = [d for d in res if d['done'] <= t1 + budget]; idx = np.array([d['i'] for d in res]); valid = np.array([d['valid'] for d in res]); done = np.array([d['done'] for d in res]) - t1; att = np.array([d['attempts'] for d in res])
    S = dict(pipe=pipe, workers=nw, budget=budget, seed=seed, stream=n, t_load=t_load, processed=len(res), valid=int(valid.sum()), attempts=int(att.sum()), exhausted=bool(len(res) >= n - 8 * nw),
             by_class={c: dict(processed=int((cls[idx] == k).sum()), valid=int(valid[cls[idx] == k].sum())) for k, c in enumerate(CLASSES)},
             valid_by={str(b): int((valid & (done <= b)).sum()) for b in sorted({budget, *[x for x in (1, 5, 10, 14, 30, 60, 120, 300, 554, 600) if x <= budget]})})
    json.dump(S, open(f'{OUT}/timed_{pipe}_{nw}_{budget:g}_s{seed}.json', 'w'), indent=1, ensure_ascii=False); np.savez_compressed(f'{OUT}/timed_{pipe}_{nw}_{budget:g}_s{seed}.npz', i=idx, valid=valid, done=done)
    print(f'timed {pipe} {nw} workers {budget:g} s seed {seed}: processed {len(res)}, valid {valid.sum()}, attempts {att.sum()}, stream {n}{" (EXHAUSTED)" if S["exhausted"] else ""}', flush=True)


def cold(pipe):
    t0 = time.perf_counter(); from . import fast, fastpipe, fastver, planepipe          # noqa: F401
    t1 = time.perf_counter(); _init(pipe, warm=False); t2 = time.perf_counter(); r = stream(8)[0][0]; o = _solve(r); t3 = time.perf_counter(); o2 = _solve(r); t4 = time.perf_counter()
    print(json.dumps(dict(pipe=pipe, t_import=t1 - t0, t_load=t2 - t1, t_first=t3 - t2, t_second=t4 - t3, valid=bool(o['valid']))), flush=True)


def build(nw, rep=0):
    from . import radial as RD, sheets as SH
    t0 = time.time(); RD.build(15.0, proc=nw, out=f'{OUT}/build_radial.npz'); t1 = time.time(); SH.build(15.0, proc=nw, src='radial', out=f'{OUT}/build_sheets.npz'); t2 = time.time()          # written apart: the tables in use are not touched
    S = dict(workers=nw, rep=rep, radial=t1 - t0, sheets=t2 - t1, total=t2 - t0); json.dump(S, open(f'{OUT}/build_{nw}_r{rep}.json', 'w'), indent=1); print(json.dumps(S), flush=True)


def dup():
    reqs, cls = stream(NQ); src = np.array([SOURCES.index((r.family, r.inst)) for r in reqs]); a = np.array([r.a for r in reqs]); c = np.array([r.c for r in reqs]); psi = np.array([r.psi for r in reqs]); n_dup = 0; near = np.full(NQ, np.inf)
    for s in range(len(SOURCES)):
        m = np.nonzero(src == s)[0]; da = np.abs(np.log(a[m][:, None] / a[m][None])); dc = np.linalg.norm(c[m][:, None] - c[m][None], axis=-1); dp = np.abs((psi[m][:, None] - psi[m][None] + 180.0) % 360.0 - 180.0)
        d = (da < 0.02) & (dc < 0.005) & (dp < 2.0); np.fill_diagonal(d, False); n_dup += int(d.any(1).sum()); dist = np.maximum(np.maximum(da / 0.02, dc / 0.005), dp / 2.0); np.fill_diagonal(dist, np.inf); near[m] = dist.min(1)
    S = dict(n=NQ, rule='same source, scale within 2 %, centre within 5 mm, rotation within 2 deg', near_duplicates=n_dup, nearest_in_units_of_the_rule=[float(np.percentile(near, p)) for p in (0, 1, 50)], by_class={c: int((cls == k).sum()) for k, c in enumerate(CLASSES)})
    json.dump(S, open(f'{OUT}/dup.json', 'w'), indent=1, ensure_ascii=False); print(json.dumps(S, ensure_ascii=False))


def table():
    import glob
    NAME = dict(try_='顺序尝试', v3k1='查表只试一次', v3k8='查表至多 8 次', v2k1='第二版只试一次'); nm = lambda p: NAME['try_' if p == 'try' else p]; W = []; S = {}
    Q = {}
    for f in sorted(glob.glob(f'{OUT}/queue_*_r*.json')):
        d = json.load(open(f)); Q.setdefault((d['pipe'], d['workers']), []).append(d)
    if Q:
        W += ['### 固定队列（10000 个请求）', '', '| 流水线 | 进程 | 重复 | 有效输出 | 完整尝试 | 接受率 | 队列墙钟 (s)：中位数（最小–最大）| 每秒有效输出 | 每秒请求 | 单请求耗时 中位数 / 95% / 99% / 最大 (ms) | 加载和预热 (s) |', '|' + '---|' * 11]
        for (pipe, nw), L in sorted(Q.items(), key=lambda x: (['try', 'v3k1', 'v3k8', 'v2k1'].index(x[0][0]), x[0][1])):
            w = np.array([d['wall'] for d in L]); d0 = sorted(L, key=lambda d: d['rep'])[0]; la = d0['lat_all']; S[f'queue_{pipe}_{nw}'] = dict(wall=float(np.median(w)), wall_min=float(w.min()), wall_max=float(w.max()), valid=d0['valid'], attempts=d0['attempts'], per_s=d0['valid'] / float(np.median(w)), reps=len(L), cpu=d0['cpu'])
            W.append(f"| {nm(pipe)} | {nw} | {len(L)} | {d0['valid']} | {d0['attempts']} | {100 * d0['valid'] / max(d0['attempts'], 1):.1f}% | {np.median(w):.2f}（{w.min():.2f}–{w.max():.2f}）| {d0['valid'] / np.median(w):.0f} | {NQ / np.median(w):.0f} | {1e3 * la[0]:.1f} / {1e3 * la[1]:.1f} / {1e3 * la[2]:.1f} / {1e3 * la[3]:.1f} | {np.median([d['t_load'] for d in L]):.2f} |")
        W += ['', '| 流水线（1 个进程）| 类别 | 请求 | 平均路径长 (m) | 有效 | 平均尝试次数 | 单请求耗时 中位数 / 95% (ms) | 占总 CPU 时间 |', '|' + '---|' * 8]
        for pipe in ('try', 'v3k1', 'v3k8'):
            if (pipe, 1) in Q:
                d0 = sorted(Q[(pipe, 1)], key=lambda d: d['rep'])[0]
                for c, b_ in d0['by_class'].items():
                    W.append(f"| {nm(pipe)} | {c} | {b_['n']} | {b_['length']:.2f} | {b_['valid']}（{100 * b_['valid'] / b_['n']:.1f}%）| {b_['attempts']:.2f} | {1e3 * b_['lat50']:.1f} / {1e3 * b_['lat95']:.1f} | {100 * b_['cpu'] / d0['cpu']:.0f}% |")
        W += ['', '| 队列前缀（1 个进程，5 次重复的中位数）| ' + ' | '.join(str(m_) for m_ in (1, 10, 100, 1000, 10000)) + ' |', '|---|' + '---|' * 5]
        for pipe in ('try', 'v3k1', 'v3k8'):
            if (pipe, 1) in Q:
                L = Q[(pipe, 1)]; W.append(f"| {nm(pipe)}：累计时间 (s) | " + ' | '.join(f"{np.median([d['prefix'][str(m_)]['t'] for d in L]):.3f}" for m_ in (1, 10, 100, 1000, 10000)) + ' |'); W.append(f"| {nm(pipe)}：累计有效数 | " + ' | '.join(str(L[0]['prefix'][str(m_)]['valid']) for m_ in (1, 10, 100, 1000, 10000)) + ' |')
        d0 = {p_: sorted(Q[(p_, 1)], key=lambda d: d['rep'])[0] for p_ in ('try', 'v3k1', 'v3k8') if (p_, 1) in Q}
        W += ['', '| 时间分解（1 个进程，占各自 CPU 时间）| 种子或查表 | 首点投影 | 试走 | 验证 | 其余 | 有效路径总长 (m) | 有效路径的点数 |', '|' + '---|' * 8]
        for p_, d in d0.items():
            sp = d['split']; tot = sum(sp.values()); W.append(f"| {nm(p_)}（{d['cpu']:.1f} s）| {100 * sp['t_seed'] / d['cpu']:.0f}% | {100 * sp['t_project'] / d['cpu']:.0f}% | {100 * sp['t_trial'] / d['cpu']:.0f}% | {100 * sp['t_verify'] / d['cpu']:.0f}% | {100 * (d['cpu'] - tot) / d['cpu']:.0f}% | {d['length_valid']:.0f} | {d['waypoints_valid']} |")
    B = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/build_4_r*.json'))]; tb = float(np.median([b_['total'] for b_ in B])) if B else None
    if B:
        S['build'] = dict(total=tb, radial=float(np.median([b_['radial'] for b_ in B])), sheets=float(np.median([b_['sheets'] for b_ in B])), all=[b_['total'] for b_ in B])
        W += ['', f"### 建表（第三版，笔，15°，4 个进程，{len(B)} 次）", '', f"径向表 {S['build']['radial']:.1f} 秒，锚点采样和构型族 {S['build']['sheets']:.1f} 秒，合计 {tb:.1f} 秒（各次：" + '、'.join(f"{x:.1f}" for x in S['build']['all']) + '）。']
    TM = {}
    for f in sorted(glob.glob(f'{OUT}/timed_*.json')):
        d = json.load(open(f)); TM.setdefault((d['pipe'], d['budget']), []).append(d)
    if TM:
        W += ['', '### 等时间产量（4 个进程）', '', '| 流水线 | 预算 (s) | 流种子 | 处理的请求 | 有效输出 | 每秒有效输出 | 把建表时间从预算里扣掉后的有效输出 |', '|' + '---|' * 7]
        for (pipe, bud), L in sorted(TM.items(), key=lambda x: (x[0][1], ['try', 'v3k1', 'v3k8'].index(x[0][0]))):
            for d in sorted(L, key=lambda d: d['seed']):
                z = np.load(f"{OUT}/timed_{pipe}_{d['workers']}_{bud:g}_s{d['seed']}.npz"); wb = int((z['valid'] & (z['done'] <= bud - tb)).sum()) if (tb is not None and pipe != 'try' and bud > tb) else None
                S[f"timed_{pipe}_{bud:g}_s{d['seed']}"] = dict(processed=d['processed'], valid=d['valid'], with_build=wb, exhausted=d['exhausted'])
                W.append(f"| {nm(pipe)} | {bud:g} | {d['seed']} | {d['processed']}{'（流用完）' if d['exhausted'] else ''} | {d['valid']} | {d['valid'] / bud:.0f} | {'—' if pipe == 'try' else ('建表超过预算' if wb is None else wb)} |")
        if ('try', 60.0) in TM and ('v3k1', 60.0) in TM and tb is not None:          # requests after which the table pipeline with its build has produced more valid outputs than sequential trying
            rs = np.mean([d['valid'] for d in TM[('try', 60.0)]]) / 60.0
            for pipe in ('v3k1', 'v3k8'):
                if (pipe, 60.0) in TM:
                    rt = np.mean([d['valid'] for d in TM[(pipe, 60.0)]]) / 60.0; t_even = tb / (1 - rs / rt); S[f'even_{pipe}'] = dict(rate_seq=float(rs), rate_tab=float(rt), t=float(t_even), valid=float(rs * t_even))
                    W += ['', f"{nm(pipe)}：每秒 {rt:.0f} 条有效输出，顺序尝试每秒 {rs:.0f} 条；算上 {tb:.1f} 秒建表，开工后 {t_even:.1f} 秒、约 {rs * t_even:.0f} 条有效输出时两者持平，之后查表领先。"]
    if os.path.exists(f'{OUT}/cold.log'):
        C = {}
        for ln in open(f'{OUT}/cold.log'):
            if ln.startswith('{'):
                d = json.loads(ln); C.setdefault(d['pipe'], []).append(d)
        W += ['', '### 冷启动（全新进程，各 5 次的中位数）', '', '| 流水线 | 导入 (s) | 加载库和表 (s) | 第一个请求 (ms) | 第二次同一请求 (ms) |', '|---|---|---|---|---|']
        for pipe, L in C.items():
            W.append(f"| {nm(pipe)} | {np.median([d['t_import'] for d in L]):.2f} | {np.median([d['t_load'] for d in L]):.2f} | {1e3 * np.median([d['t_first'] for d in L]):.1f} | {1e3 * np.median([d['t_second'] for d in L]):.1f} |"); S[f'cold_{pipe}'] = dict(t_import=float(np.median([d['t_import'] for d in L])), t_load=float(np.median([d['t_load'] for d in L])), t_first=float(np.median([d['t_first'] for d in L])))
    if os.path.exists(f'{OUT}/dup.json'):
        d = json.load(open(f'{OUT}/dup.json')); W += ['', f"请求流的近重复：10000 个请求里有 {d['near_duplicates']} 个在同一条源上有一个尺度相差 2% 以内、中心相差 5 mm 以内、旋转相差 2° 以内的邻居。"]; S['dup'] = d['near_duplicates']
    json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1, ensure_ascii=False); open(f'{OUT}/tables.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))


if __name__ == '__main__':
    m = sys.argv[1]
    if m == 'queue':
        queue(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    elif m == 'timed':
        timed(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 0)
    elif m == 'cold':
        cold(sys.argv[2])
    elif m == 'build':
        build(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    elif m == 'dup':
        dup()
    elif m == 'table':
        table()
