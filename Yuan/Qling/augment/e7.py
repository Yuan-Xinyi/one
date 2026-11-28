"""E7: augmentation that changes the constraint as well as the pattern.  Plate tool, constraint levels C1-C4 (the composition by
stacked rows of augment/levels.py: point contact with a cone, edge contact, face contact, face contact with heading).  A request
is a transform (scale, centre, rotation) AND a target level; the demonstration was given at a source level that may differ.
Settings fixed beforehand: reports/augment_e7_settings_1128_zh.md.

Requests: the 320 transforms of E2 (8 test patterns x 40) at each of the four target levels (E2's request list, unchanged).
Source demonstrations: for each of the 8 patterns and each of the four levels one verified joint path at the source pose
(scale 1, source centre, no rotation, cone 15 deg): the first verified path of sequential trying.
Methods that copy the demonstrated tool motion produce one joint path per (pattern, source level, transform); that path is
judged at every target level.  The table pipeline takes the level from the request and never sees the demonstration's joint
path: its results are E2's (runs/e2/run_<level>.npz).
    python -m augment.e7 sources                 # -> runs/e7/sources.npz, sources.json
    python -m augment.e7 replay [proc]           # MimicGen-style replay (kinematic, version osc)      -> runs/e7/replay.npz
    python -m augment.e7 cpgen [proc]            # CP-Gen's official per-step keypoint optimisation    -> runs/e7/cpgen.npz
    python -m augment.e7 table                   # -> runs/e7/tables.md, tables.json
"""
import glob, json, math, os, sys, time, zlib
import numpy as np
from . import task as T, scene as SC, plate as PT, e2 as E2

OUT = os.path.join(os.path.dirname(__file__), 'runs', 'e7'); os.makedirs(OUT, exist_ok=True); LEVELS = PT.LEVELS; SOURCES = E2.SOURCES
PTS = np.asarray(SC.TOOLS['plate']['pts'], float)[:3]; _W = {}          # the three face corners r0, r1, r2 in the flange frame


def src_request(f, inst, lv):
    return PT.LRequest(f, inst, 1.0, T.SRC_CENTRE, 15.0, level=lv, heading=90.0, psi=0.0, split='test', uid=f'e7src-{f}{inst}-{lv}')


def sources():
    from . import fast as F, fastver as FV, plane_e2 as PE
    arr, info = {}, {}
    for lv in LEVELS:
        f = F.Fast('plate', lv); fv = FV.FastVer('plate', lv)
        for fam, inst in SOURCES:
            o = PE.seq_solve(f, src_request(fam, inst, lv), verifier=fv); key = f'{fam}{inst}/{lv}'; info[key] = dict(valid=bool(o['valid']), attempts=int(o['attempts']))
            if o['valid']:
                arr[key + '/S'], arr[key + '/Q'] = o['path']
            print(key, info[key], flush=True)
    np.savez_compressed(f'{OUT}/sources.npz', **arr); json.dump(info, open(f'{OUT}/sources.json', 'w'), indent=1)


def load_sources():
    z = np.load(f'{OUT}/sources.npz'); return {(fam, inst, lv): dict(S=z[f'{fam}{inst}/{lv}/S'], Q=z[f'{fam}{inst}/{lv}/Q']) for fam, inst in SOURCES for lv in LEVELS if f'{fam}{inst}/{lv}/S' in z.files}


def _init():
    from . import fastver as FV
    if 'fv' not in _W:
        _W['fv'] = {lv: FV.FastVer('plate', lv) for lv in LEVELS}; _W['rq'] = {lv: E2.requests(lv) for lv in LEVELS}; _W['src'] = load_sources()


def _judge(i, S, Q):
    """The path at every target level.  A level's verifier judges the corners the level leaves free by the penetration test
    (1e-6 m) and the corners it puts on the plane by the row's residual (3 mm); a face lying on the plane therefore passes C3 and
    can fail C1 by a few micrometres.  Rule of E7: a path is valid at a level when it passes that level's verifier or the
    verifier of a tighter level (C4 implies C3 implies C2 implies C1: the tool may touch the table).  The raw verdict is kept."""
    raw = []
    for lv in LEVELS:
        v = _W['fv'][lv].verify(_W['rq'][lv][i], S, Q); raw.append((v['status'] == 'valid', '' if v['status'] == 'valid' else str(v['reason']), float(v['fail_s']) / _W['rq'][lv][i].length))
    return [(any(r[0] for r in raw[k:]), '' if any(r[0] for r in raw[k:]) else raw[k][1], raw[k][2], raw[k][0]) for k in range(4)]


def _replay(job):
    from . import mimic_replay as MR
    i, s = job; _init(); r = _W['rq'][LEVELS[s]][i]; src = _W['src'].get((r.family, r.inst, LEVELS[s]))
    if src is None:
        return [(False, 'no source', 0.0, False)] * 4, 0.0
    o = MR.solve(r, src, 'osc', _W['fv'][LEVELS[s]], tip=PTS[0]); return _judge(i, *o['path']), o['t_gen']


class Conf:
    """What CP-Gen's official function needs of a robot configuration (augment/cpgen_kp.py), with the plate's three face corners as keypoints."""

    def __init__(self):
        self.q = None; self.robot_idxs = np.arange(7)

    def update(self, q):
        from . import verify as V
        self.q = np.asarray(q, float); Tf = V.fk(self.q[None])[0][-1]; self.kp = Tf[:3, 3][None] + PTS @ Tf[:3, :3].T

    def get_keypoints(self):
        return self.kp


def cpgen_path(i, s):
    """CP-Gen's official per-step optimisation for transform i from the demonstration at level s: (S, Q, time), or (None, error, time)."""
    from . import cpgen_kp as CK, verify as V
    _init(); r = _W['rq'][LEVELS[s]][i]; src = _W['src'].get((r.family, r.inst, LEVELS[s]))
    if src is None:
        return None, 'no source', 0.0
    fn = CK.official('kp'); np.random.seed(zlib.crc32(f'{r.id}-{s}'.encode()) % (2 ** 32)); t0 = time.perf_counter(); S = r.sample(); P = r.at(S)[0]; Tf = V.fk(np.asarray(src['Q'], float))[:, -1]; us = np.asarray(src['S'], float) / src['S'][-1]
    k = np.clip(np.searchsorted(us, S / S[-1]), 0, len(us) - 1); Rz = np.eye(3); Rz[:2, :2] = r.R2; Rt = Rz[None] @ Tf[k][:, :3, :3]; tg = P[:, None, :] + np.einsum('nij,kj->nki', Rt, PTS - PTS[0])          # the three corners: r0 on the path, the others from the source's orientation
    cf = Conf(); kw = dict(verbose=False, constraint_gripper_symmetry=False, qmin=CK.LO, qmax=CK.UP); q = np.asarray(src['Q'][0], float).copy(); Q = np.zeros((len(S), 7))
    try:
        for _ in range(2):
            q = fn(cf, tg[0], q, max_iter=CK.MAX_ITER + 100, **kw)
        for j in range(len(S)):
            q = fn(cf, tg[j], q, max_iter=CK.MAX_ITER, global_opt=False, **kw); Q[j] = q
    except Exception as e:
        return None, 'optimiser: ' + type(e).__name__, time.perf_counter() - t0
    return S, Q, time.perf_counter() - t0


def _cpgen(job):
    i, s = job; S, Q, t = cpgen_path(i, s)
    return ([(False, Q, 0.0, False)] * 4, t) if S is None else (_judge(i, S, Q), t)


def run(name, proc=8):
    import multiprocessing as mp
    jobs = [(i, s) for s in range(4) for i in range(320)]; t0 = time.time()
    with mp.get_context('spawn').Pool(proc) as pool:
        res = pool.map(_replay if name == 'replay' else _cpgen, jobs, chunksize=4)
    valid = np.zeros((4, 4, 320), bool); raw = np.zeros((4, 4, 320), bool); reason = np.zeros((4, 4, 320), dtype='U24'); frac = np.zeros((4, 4, 320)); t = np.zeros((4, 320))
    for (i, s), (jd, tt) in zip(jobs, res):
        t[s, i] = tt
        for k, (v, why, fr, rw) in enumerate(jd):
            valid[s, k, i], reason[s, k, i], frac[s, k, i], raw[s, k, i] = v, why, fr, rw
    np.savez_compressed(f'{OUT}/{name}.npz', valid=valid, raw=raw, reason=reason, fail_frac=frac, t=t); print(name, 'wall', round(time.time() - t0), 's; valid by (source level, target level):', valid.sum(2).tolist(), flush=True)


def known(lv):
    """Known feasible requests of a target level, as in augment.e2.table: a verified path from any route or pipeline run on E2."""
    z = np.load(f'{E2.OUT}/{lv}.npz'); r = np.load(f'{E2.OUT}/run_{lv}.npz', allow_pickle=True); kn = (z['first'] >= 0) | z['ext'] | z['beam'] | r['seq_valid'] | r['valid1'] | r['valid8']
    for g in glob.glob(f'{E2.OUT}/run_{lv}_*.npz'):
        w = np.load(g, allow_pickle=True); kn = kn | w['seq_valid'] | w['valid1'] | w['valid8']
    return kn, r


def table():
    K = {}; ours = {}; W = ['# E7：约束也变化的扩增（平板，C1 到 C4；320 个变换 × 4 个目标层级）', '']; S = dict(known={}, ours={})
    for lv in LEVELS:
        K[lv], r = known(lv); ours[lv] = (r['valid1'], r['valid8']); S['known'][lv] = int(K[lv].sum()); S['ours'][lv] = [int((r['valid1'] & K[lv]).sum()), int((r['valid8'] & K[lv]).sum())]
    W += ['**查表（约束层级是请求的一部分，不用示范的关节路径）**', '', '| 目标层级 | 已知可行 | 第一个起点 | 至多 8 个起点 |', '|---|---|---|---|']
    W += [f"| {lv} | {S['known'][lv]} | {S['ours'][lv][0]}，{100 * S['ours'][lv][0] / S['known'][lv]:.1f}% | {S['ours'][lv][1]}，{100 * S['ours'][lv][1] / S['known'][lv]:.1f}% |" for lv in LEVELS]
    for name, lab in (('replay', 'MimicGen 式重放（运动学版本）'), ('cpgen', 'CP-Gen 官方逐时刻关键点优化')):
        if not os.path.exists(f'{OUT}/{name}.npz'):
            continue
        z = np.load(f'{OUT}/{name}.npz'); v = z['valid']; M = np.array([[int((v[s, k] & K[LEVELS[k]]).sum()) for k in range(4)] for s in range(4)]); extra = int(sum((v[s, k] & ~K[LEVELS[k]]).sum() for s in range(4) for k in range(4))); S[name] = dict(valid_known=M.tolist(), valid_not_known=extra, t_median=float(np.median(z['t'])))
        W += ['', f'**{lab}：行是示范的层级，列是目标层级；已知可行请求里通过验证的个数和比例**', '', '| 示范 \\ 目标 | ' + ' | '.join(LEVELS) + ' |', '|---|---|---|---|---|']
        W += [f'| {LEVELS[s]} | ' + ' | '.join(f"{M[s, k]}，{100 * M[s, k] / S['known'][LEVELS[k]]:.1f}%" for k in range(4)) + ' |' for s in range(4)]
        rs = {}
        for s in range(4):
            for k in range(4):
                u, c = np.unique(z['reason'][s, k][K[LEVELS[k]] & ~v[s, k]], return_counts=True); rs[f'{LEVELS[s]}->{LEVELS[k]}'] = {str(a): int(b) for a, b in zip(u, c)}
        S[name]['reasons'] = rs; W += ['', f'通过验证但不在已知可行里的：{extra} 个。每个请求的生成时间中位数 {S[name]["t_median"]:.2f} 秒。']
    open(f'{OUT}/tables.md', 'w').write('\n'.join(W) + '\n'); json.dump(S, open(f'{OUT}/tables.json', 'w'), indent=1, ensure_ascii=False); print('\n'.join(W))


if __name__ == '__main__':
    c = sys.argv[1]
    sources() if c == 'sources' else table() if c == 'table' else run(c, int(sys.argv[2]) if len(sys.argv) > 2 else 8)
