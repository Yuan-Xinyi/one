"""Three-dimensional supplement (plan, section 6): requests on task planes other than the table.  Twelve frames fixed below:
tilt 0 / 15 / 30 deg x height 0.10 / 0.25 m above the table x two places (in front of the base; turned 40 deg about the base
axis).  A tilted plane faces the base (its normal leans toward the base axis).  The pattern lies in the plane with its centre
at the frame origin; the tool axis stays inside the cone about the plane normal (pointing into the plane).

What the plane is here: a geometric reference only.  The collision world is unchanged (the table at z = 0 and the arm itself);
no board is modelled, so nothing keeps the arm from crossing the plane behind the pattern.  This is the geometric form of the
supplement; with a physical board the board has to enter the collision world of the generator and of the verifier.

A rotation about the base axis no longer maps the task onto itself point by point, so there is no radial table: every frame
has its own table and sheets over its plane (the second version's layout, cells of 2 cm for both the return rule and the
anchors), built with the lean core whose cone axis is the frame's.  Verification: the reference verifier (numpy) with the
request's own axis; its time is reported apart from the generation time (no compiled copy for frames).
    python -m augment.frames build [proc]          # tables and sheets of the 12 frames -> augment/runs/frames/table_f<k>.npz
    python -m augment.frames run dev|test          # sequential trying and the table pipeline -> augment/runs/frames/run_<split>.json, .npz, .md
Requests: sources x scales 1 / 4 / 8 x the 12 frames, cone 15 deg.  dev: instance 0 of the six families (216 requests);
test: instances 0 and 1 of the formal test set (432 requests).
"""
import json, math, multiprocessing as mp, os, sys, time, zlib
from collections import deque
import numpy as np
from . import scene as SC, task as T, fast as F, fastpipe as FP, plane as PL, sheets as SH, verify as V

OUT = os.path.join(PL.OUT, 'frames'); HU = 0.02; U = 0.40; NU = int(round(2 * U / HU)); N_DIR, K_NN, M, CAP = 32, 32, 16, 50; A, E, NJ = 6, 2, 64; CONE = 15.0; SCALES = (1.0, 4.0, 8.0); ORDER = (3, 1, 2, 0); _S = {}


def frames():
    """The 12 frames: origin o, in-plane axes e1 (up the slope, away from the base) and e2, normal n."""
    L = SC.L_REACH; ez = np.array([0.0, 0.0, 1.0]); out = []
    for tilt in (0.0, 15.0, 30.0):
        for h in (0.10, 0.25):
            for rx, az in ((0.50, 0.0), (0.53, 40.0)):
                t, ph = math.radians(tilt), math.radians(az); ur = np.array([math.cos(ph), math.sin(ph), 0.0]); e1 = math.cos(t) * ur + math.sin(t) * ez; n = -math.sin(t) * ur + math.cos(t) * ez
                out.append(dict(o=rx * L * ur + h * ez, e1=e1, e2=np.cross(n, e1), n=n, tilt=tilt, height=h, azimuth=az))
    return out


class FRequest(T.Request):
    """A request on frame kf: the pattern in the frame's plane, centre at the frame origin, no in-plane rotation."""

    def __init__(self, family, inst, a, kf, cone=CONE, split='test'):
        super().__init__(family, inst, a, (0.0, 0.0), cone, split=split); self.kf = int(kf); fr = frames()[self.kf]; self.o, self.e1, self.e2, self.n = fr['o'], fr['e1'], fr['e2'], fr['n']; self.axis_t = -self.n

    @property
    def id(self):
        return f'{self.split}-{self.family}{self.inst}-a{self.a:g}-f{self.kf}-c{self.cone:g}'

    def at(self, s):
        xy, t = self.pat.at(np.asarray(s, float) / self.k); u = self.k * xy
        return self.o[None] + u[:, :1] * self.e1[None] + u[:, 1:] * self.e2[None], t[:, :1] * self.e1[None] + t[:, 1:] * self.e2[None]


def requests(split):
    src = [(f, 0) for f in T.FAMILIES] if split == 'dev' else [(f, i) for f in T.FAMILIES for i in (0, 1)]
    return [FRequest(f, i, a, kf, split=split) for f, i in src for a in SCALES for kf in range(12)]


def model(kf):
    if ('m', kf) not in _S:
        _S[('m', kf)] = F.Fast('marker', axis_t=-frames()[kf]['n'])
    return _S[('m', kf)]


def centre(fr, i, j):
    return fr['o'] + (-U + (i + 0.5) * HU) * fr['e1'] + (-U + (j + 0.5) * HU) * fr['e2']


def fname(kf, cone=CONE):
    return f'{OUT}/table_f{kf}_c{cone:g}.npz'


# ------------------------------------------------------------------ build: table and sheets of one frame
def _init(kf):
    _S['kf'] = kf; _S['fr'] = frames()[kf]; _S['f'] = model(kf); PL._S['f'] = _S['f']; FP.table()          # PL._carry uses the plane module's model


def _cell(job):
    k, p, cone, seed = job; f = _S['f']; Tq, tree = FP.table(); rng = np.random.default_rng([seed, _S['kf'], k]); d = FP._cone_dirs(-_S['fr']['n'], 0.9 * cone, N_DIR, rng)
    _, ids = tree.query(np.concatenate([np.repeat(p[None] * FP.POS_SCALE, N_DIR, 0), d], 1).astype(np.float32), k=K_NN); q, ok = f.project(Tq[ids.reshape(-1)], p, np.repeat(d, K_NN, 0), cone, max_iters=CAP); q = q[ok]; cnt = np.zeros(4, int); ent = np.full((4, M, 7), np.nan)
    if len(q):
        _, ui = np.unique(np.round(q, 3), axis=0, return_index=True); q = q[np.sort(ui)]; c = PL.cls_of(q)
        for a in range(4):
            qa = q[c == a]; cnt[a] = len(qa); ent[a, :min(M, len(qa))] = qa[:M]
    return k, cnt, ent


def _sheet(job):
    sid, q0, i0, j0, cone = job; f = _S['f']; fr = _S['fr']; reached = np.zeros((NU, NU), bool); Q = np.full((NU, NU, 7), np.nan); mg = np.full((NU, NU), -np.inf, np.float32)
    reached[i0, j0] = True; Q[i0, j0] = q0; mg[i0, j0] = SH.margin(f, q0, cone); dq = deque([(i0, j0)]); S = np.linspace(0.0, HU, 11); w = (S / HU)[:, None]; n_try = 0
    while dq:
        i, j = dq.popleft(); pa = centre(fr, i, j)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if not (0 <= a < NU and 0 <= b < NU) or reached[a, b]:
                continue
            pb = centre(fr, a, b); t, so, qo, st = f.rollout(S, pa + (pb - pa) * w, cone, Q[i, j]); n_try += 1
            if t == 0:
                reached[a, b] = True; Q[a, b] = qo[-1]; mg[a, b] = SH.margin(f, qo[-1], cone); dq.append((a, b))
    return sid, reached, Q.astype(np.float32), mg, n_try


def build_one(kf, proc=16, cone=CONE, seed=0):
    fr = frames()[kf]; n = NU * NU; P = np.stack([centre(fr, k // NU, k % NU) for k in range(n)]); pool = mp.get_context('spawn').Pool(proc, initializer=_init, initargs=(kf,)); pool.map(abs, range(4 * proc)); t0 = time.time()
    cnt = np.zeros((n, 4), int); ent = np.full((n, 4, M, 7), np.nan)
    for k, c, e in pool.imap_unordered(_cell, [(k, P[k], cone, seed) for k in range(n)], chunksize=8):
        cnt[k] = c; ent[k] = e
    t1 = time.time(); rounds = 0; carried = 0
    while True:
        has = (cnt > 0).reshape(NU, NU, 4); jobs = []
        for k in range(n):
            i, j = divmod(k, NU); need = [a for a in range(4) if not has[i, j, a]]
            if not need:
                continue
            qn = [ent[(i + di) * NU + j + dj, a] for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di or dj) and 0 <= i + di < NU and 0 <= j + dj < NU for a in need if has[i + di, j + dj, a]]
            if qn:
                qn = np.concatenate(qn); jobs.append((k, P[k], cone, qn[np.isfinite(qn[:, 0])]))
        new = 0
        for k, c, e in pool.imap_unordered(PL._carry, jobs, chunksize=8):
            for a in range(4):
                if c[a] and cnt[k, a] == 0:
                    cnt[k, a] = c[a]; ent[k, a] = e[a]; new += 1
        rounds += 1; carried += new
        if new == 0 or rounds >= 200:
            break
    t2 = time.time(); eg = ent.reshape(NU, NU, 4, M, 7); jobs = []
    for i in range(A // 2, NU, A):
        for j in range(A // 2, NU, A):
            for a in range(4):
                e = eg[i, j, a]; e = e[np.isfinite(e[:, 0])][:E]
                for q in e:
                    jobs.append((len(jobs), q.astype(np.float64), i, j, cone))
    ns = len(jobs); reached = np.zeros((ns, NU, NU), bool); Q = np.zeros((ns, NU, NU, 7), np.float32); mg = np.zeros((ns, NU, NU), np.float32); tries = 0
    for sid, r, q, m, nt in pool.imap_unordered(_sheet, jobs, chunksize=2):
        reached[sid] = r; Q[sid] = q; mg[sid] = m; tries += nt
    pool.close(); t3 = time.time(); os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(fname(kf, cone), cnt=cnt.reshape(NU, NU, 4), ent=eg.astype(np.float32), reached=reached, Q=Q, margin=mg, t_sample=t1 - t0, t_carry=t2 - t1, t_sheets=t3 - t2, proc=proc)
    area = reached.reshape(ns, -1).sum(1) if ns else np.zeros(1)
    print(f"frame {kf} (tilt {fr['tilt']:g} deg, height {fr['height']:g} m, azimuth {fr['azimuth']:g} deg): {n} cells; sampling {t1 - t0:.1f} s, continuation {t2 - t1:.1f} s ({carried} cell-classes added), {ns} sheets {t3 - t2:.1f} s ({tries} short paths) with {proc} processes; "
          f"cells with a legal configuration {int((cnt > 0).any(1).sum())}, per class {(cnt > 0).sum(0).tolist()}; cells reached per sheet: median {int(np.median(area))}; cells reached by some sheet {int(reached.any(0).sum()) if ns else 0}", flush=True)


# ------------------------------------------------------------------ query and pipelines
class FTable:
    def __init__(self, kf, cone=CONE):
        z = np.load(fname(kf, cone)); self.fr = frames()[kf]; self.has = z['cnt'] > 0; self.ent = z['ent']; R = z['reached']; n = len(R); Q4 = z['Q']; self.R = R.reshape(n, -1); self.Q = Q4.reshape(n, -1, 7); self.M = z['margin'].reshape(n, -1)
        a = self.has.any(-1); self.any1 = PL._grow(self.has, 1).any(-1).reshape(-1); self.any0 = a.reshape(-1); self.has1 = PL._grow(self.has, 1).reshape(-1, 4); self.has0 = self.has.reshape(-1, 4)
        J = np.zeros(R.shape, np.float32)
        if n:
            d = np.abs(Q4[:, 1:] - Q4[:, :-1]).max(-1) * (R[:, 1:] & R[:, :-1]); J[:, 1:] = np.maximum(J[:, 1:], d); J[:, :-1] = np.maximum(J[:, :-1], d)
            d = np.abs(Q4[:, :, 1:] - Q4[:, :, :-1]).max(-1) * (R[:, :, 1:] & R[:, :, :-1]); J[:, :, 1:] = np.maximum(J[:, :, 1:], d); J[:, :, :-1] = np.maximum(J[:, :, :-1], d)
        self.J = np.nan_to_num(J).reshape(n, -1)

    def cells(self, P):
        d = P - self.fr['o'][None]; i = np.floor((d @ self.fr['e1'] + U) / HU).astype(int); j = np.floor((d @ self.fr['e2'] + U) / HU).astype(int); inside = (i >= 0) & (i < NU) & (j >= 0) & (j < NU)
        return np.clip(i, 0, NU - 1) * NU + np.clip(j, 0, NU - 1), inside

    def query(self, c, k):
        u = np.unique(c); Ru = self.R[:, u]; cov = np.nonzero(Ru.all(1))[0]
        if len(cov):
            s = self.M[np.ix_(cov, u)].min(1); o = np.argsort(-s)[:NJ]; o = o[np.argsort(self.J[np.ix_(cov[o], u)].max(1), kind='stable')][:k]; return self.Q[cov[o], c[0]].astype(np.float64)
        cand = np.nonzero(self.R[:, c[0]])[0]
        if len(cand) == 0:
            return np.zeros((0, 7))
        share = Ru[cand].mean(1); mm = np.where(Ru[cand], self.M[np.ix_(cand, u)], np.inf).min(1); o = np.lexsort((-mm, -share))[:k]; return self.Q[cand[o], c[0]].astype(np.float64)


def table(kf):
    if ('t', kf) not in _S:
        _S[('t', kf)] = FTable(kf)
    return _S[('t', kf)]


def solve(req, k_max=1):
    """The table pipeline on a frame (as augment.planepipe.solve with the sheets and the pointwise return rule, one cell of tolerance)."""
    t0 = time.perf_counter(); f = model(req.kf); tb = table(req.kf); S = req.sample(); P = req.at(S)[0]; out = dict(valid=False, verdict='failed', attempts=0, path=None, complete_invalid=0, t_verify=0.0, stats=None); c, inside = tb.cells(P); u = np.unique(c)
    if not inside.all():
        out.update(verdict='outside', t_total=time.perf_counter() - t0); return out
    if not tb.any1[u].all():
        out.update(verdict='no start class', t_total=time.perf_counter() - t0); return out
    qs = tb.query(c, 1 if k_max == 1 else 64); q0 = np.zeros((0, 7))
    if len(qs) > 1:
        keep = [0]
        for a in range(1, len(qs)):
            if len(keep) < k_max and np.abs(qs[keep] - qs[a]).max(1).min() > 0.1:
                keep.append(a)
        qs = qs[keep]
    if len(qs):
        z = np.stack([f.pack(x)['z'] for x in qs]); q, ok = f.project(qs, P[0], z, req.cone, max_iters=50); q0 = q[ok]
    if len(q0) < k_max:          # class starts from the table at the first cell
        hv = tb.has0[u]; com = hv.all(0); share = hv.mean(0); order = [a for a in ORDER if com[a]] if com.any() else [int(a) for a in np.argsort(-share) if share[a] > 0]; i0, j0 = divmod(int(c[0]), NU)
        for a in order:
            e = tb.ent[i0, j0, a]; e = e[np.isfinite(e[:, 0])].astype(np.float64)
            if len(e):
                z = np.stack([f.pack(x)['z'] for x in e]); q, ok = f.project(e, P[0], z, req.cone, max_iters=50); q = q[ok]
                if len(q):
                    q0 = np.concatenate([q0, q[np.argsort(q[:, 3])]])
    if len(q0) == 0:
        out.update(verdict='no start', t_total=time.perf_counter() - t0); return out
    for q in q0[:k_max]:
        t, so, qo, st = f.rollout(S, P, req.cone, q); out['attempts'] += 1
        if t == 0:
            ta = time.perf_counter(); v = V.verify(req, so, qo); out['t_verify'] += time.perf_counter() - ta
            if v['status'] == 'valid':
                out.update(valid=True, verdict='valid', path=(so, qo), stats=v, t_total=time.perf_counter() - t0); return out
            out['complete_invalid'] += 1
    out['t_total'] = time.perf_counter() - t0; return out


def seq_solve(req, k_max=128, cap=50):
    """Sequential trying on a frame (as augment.fastpipe.solve: one block of 1024 projections, at most k_max candidates)."""
    t0 = time.perf_counter(); f = model(req.kf); S = req.sample(); P = req.at(S)[0]; Tq, tree = FP.table(); k = FP.N_SEED // FP.N_DIR; rng = np.random.default_rng([0, zlib.crc32(req.id.encode())]); p0 = P[0]
    d = FP._cone_dirs(req.axis_t, 0.9 * req.cone, FP.N_DIR, rng); _, ids = tree.query(np.concatenate([np.repeat(p0[None] * FP.POS_SCALE, FP.N_DIR, 0), d], 1).astype(np.float32), k=k); perm = rng.permutation(FP.N_SEED); sd = Tq[ids.reshape(-1)][perm]; zz = np.repeat(d, k, 0)[perm]
    out = dict(valid=False, attempts=0, candidates=0, path=None, complete_invalid=0, t_verify=0.0, stats=None); seen = set()
    for a in range(0, FP.N_SEED, FP.CHUNK):
        q, ok = f.project(sd[a:a + FP.CHUNK], p0, zz[a:a + FP.CHUNK], req.cone, max_iters=cap)
        for j in np.nonzero(ok)[0]:
            key = tuple(np.round(q[j], 3))
            if key in seen:
                continue
            seen.add(key); out['candidates'] += 1; t, so, qo, st = f.rollout(S, P, req.cone, q[j]); out['attempts'] += 1
            if t == 0:
                ta = time.perf_counter(); v = V.verify(req, so, qo); out['t_verify'] += time.perf_counter() - ta
                if v['status'] == 'valid':
                    out.update(valid=True, path=(so, qo), stats=v, t_total=time.perf_counter() - t0); return out
                out['complete_invalid'] += 1
            if out['candidates'] >= k_max:
                out['t_total'] = time.perf_counter() - t0; return out
    out['t_total'] = time.perf_counter() - t0; return out


def run(split):
    rq = requests(split); fr = frames(); n = len(rq); kf = np.array([r.kf for r in rq]); sc = np.array([r.a for r in rq]); S = dict(split=split, n=n); keep = dict(frame=kf, scale=sc); FP.table(); [(model(k), table(k)) for k in range(12)]; seq_solve(rq[0]); solve(rq[0])          # models and tables loaded before the measured runs
    res = {'seq': [seq_solve(r) for r in rq], 'k1': [solve(r, 1) for r in rq], 'k8': [solve(r, 8) for r in rq]}
    for nm, L in res.items():
        v = np.array([o['valid'] for o in L]); tg = np.array([o['t_total'] - o['t_verify'] for o in L]); att = np.array([o['attempts'] for o in L]); keep.update({f'{nm}_valid': v, f'{nm}_t_gen': tg, f'{nm}_attempts': att, f'{nm}_t_verify': np.array([o['t_verify'] for o in L])})
        S[nm] = dict(valid=int(v.sum()), attempts=int(att.sum()), t_gen=float(tg.sum()), t_verify=float(keep[f'{nm}_t_verify'].sum()), rejected_by_verifier=int(sum(o['complete_invalid'] for o in L)), t_gen_valid_ms=[1e3 * float(np.percentile(tg[v], p)) for p in (50, 95, 100)] if v.any() else None,
                     t_gen_not_valid_ms=[1e3 * float(np.percentile(tg[~v], p)) for p in (50, 95, 100)] if (~v).any() else None)
        if nm != 'seq':
            ret = np.array([o['verdict'] == 'no start class' for o in L]); keep[f'{nm}_returned'] = ret; S[nm]['returned'] = int(ret.sum()); vd = {}
            for o in L:
                vd[o['verdict']] = vd.get(o['verdict'], 0) + 1
            S[nm]['verdicts'] = vd
        print(nm, json.dumps(S[nm], ensure_ascii=False), flush=True)
    known = keep['seq_valid'] | keep['k1_valid'] | keep['k8_valid']; keep['known'] = known; S['known'] = int(known.sum()); S['returned_of_known'] = int((keep['k1_returned'] & known).sum())
    json.dump(S, open(f'{OUT}/run_{split}.json', 'w'), indent=1, ensure_ascii=False); np.savez_compressed(f'{OUT}/run_{split}.npz', **keep)
    W = [f"请求 {n} 个；已知可行（三种做法里任一种有通过验证的路径）{known.sum()} 个；未试走就返回 {S['k1']['returned']} 个，其中已知可行 {S['returned_of_known']} 个。时间只算生成，不含验证（验证用参考验证器，慢）。", '',
         '| 做法 | 有效 | 完整尝试次数 | 生成时间合计 (s) | 有效请求的生成时间 中位数 / 95% (ms) | 其余请求的生成时间中位数 (ms) | 走完但被验证器拒绝 |', '|---|---|---|---|---|---|---|']
    for nm, lab in (('seq', '顺序尝试（至多 128 个候选）'), ('k1', '查表只试一次'), ('k8', '查表至多 8 次')):
        s = S[nm]; W.append(f"| {lab} | {s['valid']} | {s['attempts']} | {s['t_gen']:.2f} | {s['t_gen_valid_ms'][0]:.1f} / {s['t_gen_valid_ms'][1]:.1f} | " + (f"{s['t_gen_not_valid_ms'][0]:.1f}" if s['t_gen_not_valid_ms'] else '—') + f" | {s['rejected_by_verifier']} |")
    W += ['', '| 倾斜 (°) | 高度 (m) | 方位 (°) | 请求 | 已知可行 | 顺序尝试 | 查表只试一次 | 查表至多 8 次 | 未试走就返回 |', '|' + '---|' * 9]
    for k in range(12):
        m = kf == k; W.append(f"| {fr[k]['tilt']:g} | {fr[k]['height']:g} | {fr[k]['azimuth']:g} | {m.sum()} | {known[m].sum()} | {keep['seq_valid'][m].sum()} | {keep['k1_valid'][m].sum()} | {keep['k8_valid'][m].sum()} | {keep['k1_returned'][m].sum()} |")
    W += ['', '| 尺度 | 请求 | 已知可行 | 顺序尝试 | 查表只试一次 | 查表至多 8 次 |', '|---|---|---|---|---|---|'] + [f"| {a:g} | {(sc == a).sum()} | {known[sc == a].sum()} | {keep['seq_valid'][sc == a].sum()} | {keep['k1_valid'][sc == a].sum()} | {keep['k8_valid'][sc == a].sum()} |" for a in SCALES]
    open(f'{OUT}/run_{split}.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        for kf in range(12):
            build_one(kf, proc=int(sys.argv[2]) if len(sys.argv) > 2 else 16)
    else:
        run(sys.argv[2])
