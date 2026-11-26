"""E2 (plan, section 12): the constraint levels C1-C4 on test sources.  8 test sources (S-curve, spiral, rounded rectangle and
self-crossing loops, instances 0 and 1 of the formal test set) x 40 transforms (10 per class: mild, large scale, far, both; with
rotation; drawn once below) x 4 levels = 1280 requests per method, plate tool, cone 15 deg, one contact rule for all levels.
    python -m augment.e2 ref [levels]      # GPU, reference witnesses per level (reference implementation: 128 candidates, 1024 for the
                                           # unsolved, beam search)                      -> augment/runs/e2/<level>.npz
    python -m augment.e2 run [levels]      # CPU, one thread: sequential trying on the lean core and the table pipeline (third version;
                                           # one attempt, at most 8), compiled level verifier inside the measured time; afterwards every
                                           # valid path is checked again by the reference level verifier -> augment/runs/e2/run_<level>.json, .npz
    python -m augment.e2 table             # -> augment/runs/e2/tables.md
The request list is fixed here before any method is run on it (settings: reports/augment_overnight_settings_1127_zh.md).
"""
import json, math, os, sys, time
import numpy as np
from . import task as T, scene as SC, plate as PT

DEV = os.environ.get('AUG_E2_SPLIT', 'test') == 'dev'          # the development transforms of augment/e2dev.py, for trying the script out (-> runs/e2_dev; references from runs/e2dev)
OUT = os.path.join(os.path.dirname(__file__), 'runs', 'e2_dev' if DEV else 'e2'); os.makedirs(OUT, exist_ok=True)
SOURCES = tuple((f, i) for f in ('s_curve', 'spiral', 'round_rect', 'loops') for i in (0, 1)); CLASSES = ('温和', '仅大尺度', '仅远位置', '联合极端'); NP = 128


def transforms():
    """(family, instance, class, scale, centre, rotation) of the 320 transforms: fixed draws (numpy default_rng(20261129)), the same
    for every level.  Classes as in the throughput stream: mild = scale 0.8-1.2 and centre within 0.10 L of the source centre,
    large = scale 4-8, far = centre in the main rectangle at least 0.30 L from the source centre, both; rotation uniform over the turn."""
    rng = np.random.default_rng(20261129); L = SC.L_REACH; out = []
    for f, inst in SOURCES:
        for c in range(4):
            for _ in range(10):
                a = rng.uniform(4.0, 8.0) if c in (1, 3) else rng.uniform(0.8, 1.2)
                if c in (2, 3):
                    while True:
                        ctr = (rng.uniform(T.GRID_X[0], T.GRID_X[-1]) * L, rng.uniform(T.GRID_Y[0], T.GRID_Y[-1]) * L)
                        if math.hypot(ctr[0] - T.SRC_CENTRE[0], ctr[1] - T.SRC_CENTRE[1]) >= 0.30 * L:
                            break
                else:
                    r, th = 0.10 * L * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi); ctr = (T.SRC_CENTRE[0] + r * math.cos(th), T.SRC_CENTRE[1] + r * math.sin(th))
                out.append((f, inst, c, a, ctr, rng.uniform(-180.0, 180.0)))
    return out


def requests(level):
    if DEV:
        from . import e2dev as E2D
        return E2D.requests(level)
    return [PT.LRequest(f, inst, a, ctr, 15.0, level=level, psi=psi, split='test', uid=f'e2-{i:03d}-{level}') for i, (f, inst, c, a, ctr, psi) in enumerate(transforms())]


def ref(levels):
    import torch          # noqa: F401
    from . import levels as LV, e2dev as E2D
    tr = transforms()
    for lv in levels:
        t0 = time.time(); m = LV.LModel(level=lv); rq = requests(lv); cands, st = LV.pools(m, rq, n_pool=NP); starts = [c[np.isfinite(c[:, 0])] for c in cands]; res = E2D.run_verified(m, rq, starts)
        first = np.array([d['first'] for d in res]); term = np.full((len(rq), NP), -1, np.int8); rej = sum(d['rejected'] for d in res)
        for i, d in enumerate(res):
            term[i, :len(d['term'])] = d['term']
        print(f'{lv}: pools and trials {time.time() - t0:.0f} s; pool empty {sum(len(s) == 0 for s in starts)}; requests with a valid path {int((first >= 0).sum())} of {len(rq)}; complete trials {int((term == 0).sum())} of {int((term >= 0).sum())}; complete paths rejected by the verifier {rej}', flush=True)
        todo = np.nonzero(first < 0)[0]; ext = np.zeros(len(rq), bool)
        if len(todo):
            c2, _ = LV.pools(m, [rq[i] for i in todo], n_pool=1024, n_block=8); r2 = E2D.run_verified(m, [rq[i] for i in todo], [c[np.isfinite(c[:, 0])][len(starts[i]):] for c, i in zip(c2, todo)]); ext[todo] = [d['first'] >= 0 for d in r2]
        t1 = time.time(); fl, _ = LV.pools(m, rq, n_pool=512, n_block=4, seed=1); bm = np.zeros(len(rq), bool); breach = np.zeros(len(rq))
        for i, r in enumerate(rq):
            sols, info = LV.beam(m, r, fl[i][np.isfinite(fl[i][:, 0])]); breach[i] = info['reached'] / r.length; bm[i] = any(LV.verify(r, S, Q)['status'] == 'valid' for S, Q in sols[:4])
        ok = first >= 0; print(f'   1024 candidates recover {int(ext.sum())} of {len(todo)}; beam search {time.time() - t1:.0f} s: witnesses {int(bm.sum())}; beam only {int((bm & ~ok & ~ext).sum())}, pipeline only {int(((ok | ext) & ~bm).sum())}', flush=True)
        np.savez_compressed(f'{OUT}/{lv}.npz', first=first, term=term, n=np.array([len(s) for s in starts]), ext=ext, beam=bm, beam_reach=breach, cls=np.array([t[2] for t in tr]), src=np.array([SOURCES.index((t[0], t[1])) for t in tr]))


def beam_again(levels):
    """The beam search of the reference witnesses once more, alone on the GPU.  Its budget is 10 s of wall time per request; the first
    run shared the GPU with two other jobs and found fewer witnesses (C2: 270 of 320 requests against 297 for the 128-candidate
    pipeline; on the development transforms, alone on the GPU, the beam search found every one).  A witness of either run counts."""
    import torch          # noqa: F401
    from . import levels as LV
    for lv in levels:
        z = dict(np.load(f'{OUT}/{lv}.npz')); m = LV.LModel(level=lv); rq = requests(lv); t1 = time.time(); fl, _ = LV.pools(m, rq, n_pool=512, n_block=4, seed=1); bm = np.zeros(len(rq), bool); breach = np.zeros(len(rq))
        for i, r in enumerate(rq):
            sols, info = LV.beam(m, r, fl[i][np.isfinite(fl[i][:, 0])]); breach[i] = info['reached'] / r.length; bm[i] = any(LV.verify(r, S, Q)['status'] == 'valid' for S, Q in sols[:4])
        print(f"{lv}: beam search again {time.time() - t1:.0f} s: witnesses {int(bm.sum())} (first run {int(z['beam'].sum())}, either {int((bm | z['beam']).sum())})", flush=True)
        z['beam_first'] = z['beam'].copy(); z['beam_second'] = bm; z['beam'] = z['beam'] | bm; z['beam_reach'] = np.maximum(z['beam_reach'], breach); np.savez_compressed(f'{OUT}/{lv}.npz', **z)


STAT = ('max_pos_err', 'max_cone_deg', 'min_joint_margin', 'min_pair_clear', 'min_table_clear', 'min_tool_table', 'joint_travel', 'max_plane_res', 'max_heading_deg')


def run(levels):
    from . import fast as F, fastver as FV, planepipe as PP, levels as LV, plane_e2 as PE
    cls = np.load(os.path.join(os.path.dirname(OUT), 'e2dev', 'C1.npz'))['cls'] if DEV else np.array([t[2] for t in transforms()]); PP.TABLE = 'radial'
    for lv in levels:
        rq = requests(lv); f = F.Fast('plate', lv); fv = FV.FastVer('plate', lv); has_tab = lv != 'C4' or os.path.exists(os.path.join(PP.PL.OUT, f'polar_plate_C4_c15{F.VTAG}.npz')); S = dict(level=lv, n=len(rq), table=has_tab); keep = dict(cls=cls)
        if has_tab and lv != 'C4':
            PP.RD.load(15.0, 'plate', lv); PP.SH.load(15.0, 'plate', lv, 'radial')
        ASC = os.environ.get('AUG_E2_ASCENT', '1') == '1'; step = {} if ASC else dict(rule='none'); tag = ('' if ASC else '_noascent') + F.VTAG          # AUG_E2_ASCENT=0: every pipeline with the stepper's margin rule switched off (-> run_<level>_noascent)
        solve = (lambda r, k: PP.solve(f, r, k_max=k, sheets=True, ret='point', verifier=fv, table='radial', ascent=ASC))
        if lv == 'C4' and has_tab:
            from . import polar as PO
            PO.load(15.0); solve = (lambda r, k: PO.solve(f, r, k_max=k, verifier=fv, **step))
        PE.seq_solve(f, rq[0], verifier=fv, **step); paths = {}
        if has_tab:
            solve(rq[0], 1)
        t0 = time.perf_counter(); sq = [PE.seq_solve(f, r, verifier=fv, **step) for r in rq]; wall = time.perf_counter() - t0; sv = np.array([o['valid'] for o in sq]); tt = np.array([o['t_gen'] + o['t_verify'] for o in sq]); paths['seq'] = [o['path'] for o in sq]
        keep.update(seq_valid=sv, seq_attempts=np.array([o['attempts'] for o in sq]), seq_candidates=np.array([o['candidates'] for o in sq]), seq_t=tt, seq_t_verify=np.array([o['t_verify'] for o in sq]))
        S['sequential'] = dict(valid=int(sv.sum()), wall=wall, t_sum=float(tt.sum()), attempts_sum=int(keep['seq_attempts'].sum()), attempts_mean_valid=float(keep['seq_attempts'][sv].mean()), t_valid_ms=[1e3 * float(np.percentile(tt[sv], p)) for p in (50, 95, 100)],
                               t_unsolved_ms=[1e3 * float(np.percentile(tt[~sv], p)) for p in (50, 95, 100)] if (~sv).any() else None, t_verify_sum=float(keep['seq_t_verify'].sum()), rejected=int(sum(o['rejected'] for o in sq)))
        print(lv, 'sequential (lean):', json.dumps(S['sequential']), flush=True)
        for k in (1, 8) if has_tab else ():
            t0 = time.perf_counter(); res = [solve(r, k) for r in rq]; wall = time.perf_counter() - t0; ok = np.array([o['valid'] for o in res]); rej = np.array([o['verdict'] == 'no start class' for o in res]); tt = np.array([o['t_total'] for o in res]); att = np.array([o['attempts'] for o in res]); paths[f'k{k}'] = [o['path'] for o in res]
            keep.update({f'valid{k}': ok, f'returned{k}': rej, f't{k}': tt, f'attempts{k}': att, f't_verify{k}': np.array([o['t_verify'] for o in res]), f'verdict{k}': np.array([o['verdict'] for o in res])}); vd = {}
            for o in res:
                vd[o['verdict']] = vd.get(o['verdict'], 0) + 1
            S[f'k{k}'] = dict(valid=int(ok.sum()), wall=wall, verdicts=vd, returned_without_trial=int(rej.sum()), attempts_sum=int(att.sum()), attempts_mean_valid=float(att[ok].mean()), t_sum=float(tt.sum()), t_valid_ms=[1e3 * float(np.percentile(tt[ok], p)) for p in (50, 95, 100)],
                             t_returned_ms=[1e3 * float(np.percentile(tt[rej], p)) for p in (50, 95, 100)] if rej.any() else None, t_failed_ms=[1e3 * float(np.percentile(tt[~ok & ~rej], p)) for p in (50, 95, 100)] if (~ok & ~rej).any() else None,
                             t_verify_sum=float(keep[f't_verify{k}'].sum()), rejected_by_verifier=int(sum(o['complete_invalid'] for o in res)), only_sequential=int((sv & ~ok).sum()), only_table=int((ok & ~sv).sum()))
            print(f'   k_max {k}:', json.dumps(S[f'k{k}'], ensure_ascii=False), flush=True)
        # every valid path again in the reference level verifier (outside the measured time); its extreme values are the path statistics
        for nm, pp in paths.items():
            st = {k: np.full(len(rq), np.nan) for k in STAT}; agree = n = 0; ln = np.zeros(len(rq)); nw = np.zeros(len(rq), int)
            for i, p in enumerate(pp):
                if p is None:
                    continue
                v = LV.verify(rq[i], *p); n += 1; agree += v['status'] == 'valid'; ln[i] = rq[i].length; nw[i] = len(p[0])
                for k in STAT:
                    st[k][i] = v.get(k, np.nan)
            S.setdefault('recheck', {})[nm] = [int(agree), int(n)]; keep.update({f'{nm}_{k}': v for k, v in st.items()}); keep[f'{nm}_n_out'] = nw
            print(f'   {nm}: {agree} of {n} valid paths pass the reference level verifier', flush=True)
        keep['length'] = np.array([r.length for r in rq]); json.dump(S, open(f'{OUT}/run_{lv}{tag}.json', 'w'), indent=1, ensure_ascii=False); np.savez_compressed(f'{OUT}/run_{lv}{tag}.npz', **keep)


def table():
    """Tables of every level that has its reference file and its run file; with the run without the margin rule (run_<level>_noascent)
    when it exists.  Known feasible: a verified path from any source (reference routes, every pipeline of both runs)."""
    W = ['| 层级 | 等式行数 | 组 | 请求 | 已知可行 | 参考：128 个候选 | 加到 1024 个 | 束搜索 | 顺序尝试 | 查表只试一次 | 查表至多 8 次 | 未试走就返回 | 其中已知可行 |', '|' + '---|' * 13]
    T2 = ['| 层级 | 方法 | 有效 | 占已知可行 | 完整尝试次数 | 总时间 (s) | 其中验证 (s) | 有效请求耗时 中位数 / 95% / 最大 (ms) | 其余请求耗时中位数 (ms) | 有效路径的最小关节余量：中位数 / 较差的 10% | 最小间距 (mm)：中位数 / 较差的 10% |', '|' + '---|' * 11]
    T3 = ['| 层级 | 已知可行 | 带裕度上升律：顺序尝试 / 只试一次 / 至多 8 次 | 去掉：顺序尝试 / 只试一次 / 至多 8 次 | 总时间 (s)，带：顺序 / 一次 / 8 次 | 总时间 (s)，去掉 |', '|---|---|---|---|---|---|']; S = {}
    for lv in PT.LEVELS:
        RF = os.path.join(os.path.dirname(OUT), 'e2dev') if DEV else OUT
        if not (os.path.exists(f'{RF}/{lv}.npz') and os.path.exists(f'{OUT}/run_{lv}.npz')):
            continue
        z = np.load(f'{RF}/{lv}.npz'); r = np.load(f'{OUT}/run_{lv}.npz', allow_pickle=True); J = json.load(open(f'{OUT}/run_{lv}.json')); cls = r['cls']; ok = z['first'] >= 0
        na = np.load(f'{OUT}/run_{lv}_noascent.npz', allow_pickle=True) if os.path.exists(f'{OUT}/run_{lv}_noascent.npz') else None
        known = ok | z['ext'] | z['beam'] | r['seq_valid'] | r['valid1'] | r['valid8']
        import glob
        for g in glob.glob(f'{OUT}/run_{lv}_*.npz'):          # every other run on these requests (without the margin rule, other stepper versions): a verified path counts
            w = np.load(g, allow_pickle=True); known = known | w['seq_valid'] | w['valid1'] | w['valid8']
        S[lv] = dict(known=int(known.sum()), ref128=int(ok.sum()), ref1024=int((ok | z['ext']).sum()), beam=int(z['beam'].sum()), seq=int(r['seq_valid'].sum()), one=int(r['valid1'].sum()), up8=int(r['valid8'].sum()), returned=int(r['returned1'].sum()), returned_of_known=int((r['returned1'] & known).sum()),
                     t=[float(r['seq_t'].sum()), float(r['t1'].sum()), float(r['t8'].sum())])
        for name, m in [(c, cls == k) for k, c in enumerate(CLASSES)] + [('全部', np.ones(len(cls), bool))]:
            W.append(f"| {lv} | {PT.NROW[lv]} | {name} | {m.sum()} | {(m & known).sum()} | {(m & ok).sum()} | {(m & (ok | z['ext'])).sum()} | {(m & z['beam']).sum()} | {(m & r['seq_valid']).sum()} | {(m & r['valid1']).sum()} | {(m & r['valid8']).sum()} | {(m & r['returned1']).sum()} | {(m & r['returned1'] & known).sum()} |")
        for nm, key, vk, tk in [('顺序尝试', 'sequential', 'seq_valid', 'seq_t'), ('查表只试一次', 'k1', 'valid1', 't1'), ('查表至多 8 次', 'k8', 'valid8', 't8')]:
            v = r[vk]; t = r[tk]; pre = 'seq' if key == 'sequential' else key; jm = r[f'{pre}_min_joint_margin'][v]; cl = 1e3 * np.minimum(r[f'{pre}_min_pair_clear'], r[f'{pre}_min_table_clear'])[v]
            T2.append(f"| {lv} | {nm} | {v.sum()} | {100 * (v & known).sum() / known.sum():.1f}% | {J[key]['attempts_sum']} | {t.sum():.2f} | {J[key]['t_verify_sum']:.2f} | {1e3 * np.median(t[v]):.1f} / {1e3 * np.percentile(t[v], 95):.1f} / {1e3 * t[v].max():.1f} | " + (f'{1e3 * np.median(t[~v]):.1f}' if (~v).any() else '—')
                      + f' | {np.median(jm):.3f} / {np.percentile(jm, 10):.3f} | {np.median(cl):.0f} / {np.percentile(cl, 10):.0f} |')
        if na is not None:
            S[lv]['noascent'] = dict(seq=int(na['seq_valid'].sum()), one=int(na['valid1'].sum()), up8=int(na['valid8'].sum()), returned_of_known=int((na['returned1'] & known).sum()), t=[float(na['seq_t'].sum()), float(na['t1'].sum()), float(na['t8'].sum())])
            T3.append(f"| {lv} | {known.sum()} | {r['seq_valid'].sum()} / {r['valid1'].sum()} / {r['valid8'].sum()} | {na['seq_valid'].sum()} / {na['valid1'].sum()} / {na['valid8'].sum()} | {r['seq_t'].sum():.2f} / {r['t1'].sum():.2f} / {r['t8'].sum():.2f} | {na['seq_t'].sum():.2f} / {na['t1'].sum():.2f} / {na['t8'].sum():.2f} |")
    json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1, ensure_ascii=False); txt = '\n'.join(W) + '\n\n' + '\n'.join(T2) + '\n' + ('\n' + '\n'.join(T3) + '\n' if len(T3) > 2 else ''); open(f'{OUT}/tables.md', 'w').write(txt); print(txt)


if __name__ == '__main__':
    lv = sys.argv[2].split(',') if len(sys.argv) > 2 else list(PT.LEVELS)
    {'ref': lambda: ref(lv), 'beam': lambda: beam_again(lv), 'run': lambda: run(lv), 'table': table}[sys.argv[1]]()
