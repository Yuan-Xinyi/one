"""Development probe (2026-11-28): how much does the start matter when the task plane is anywhere in the workspace?
No table, no training.  For requests on planes of any height and orientation, the first K legal start candidates of sequential
trying (the candidate sequence of augment/fastpipe.py: seeds of the configuration table nearest to the first path point, in
random order) are ALL run by the path controller and judged by the reference verifier.  This gives, per request, the share of
legal starts that work, and for the whole set the one-attempt validity of a random legal start against trying up to 8 / up
to K.  The per-candidate outcomes are stored: they are the form of data a start model would be trained on.

Settings (fixed here before the run; development patterns only, nothing here is a test set):
  requests   N = 800, numpy default_rng(20261128); pattern: instance 0 of the six development families, uniform;
             scale uniform among 1 / 2 / 4 / 6; in-plane rotation uniform over the full turn; cone 15 deg; tool: marker.
  plane      origin: distance to the base axis uniform in 0.25 .. 0.85 L_REACH, polar angle uniform over the full turn, height
             uniform in 0.05 .. 0.60 m.  Normal: tilt from the vertical uniform in 0 .. 120 deg (0: a horizontal plane facing
             up, 90: a wall, above 90: facing down), the direction of the tilt relative to the radial direction uniform over
             the full turn.  The pattern's centre is the origin; the tool axis stays in the cone about the inward normal.
  world      as augment/frames.py: the plane is a geometric reference only; the collision world is the table z = 0 and the arm.
  candidates K = 64 distinct legal starts at most (one block of 1024 projections, cap 50 iterations, as frames.seq_solve).
  known feasible: some candidate of the K gives a verified path.
    python -m augment.space_probe run [proc] [n]     # -> augment/runs/space/probe_dev.npz
    python -m augment.space_probe stats              # -> augment/runs/space/probe_dev.md, .json
"""
import json, math, multiprocessing as mp, os, sys, time, zlib
import numpy as np
from . import scene as SC, task as T

OUT = os.path.join(os.path.dirname(__file__), 'runs', 'space'); N, K, CONE, CAP, SEED = 800, 64, 15.0, 50, 20261128
SCALES = (1.0, 2.0, 4.0, 6.0); R_RANGE = (0.25, 0.85); Z_RANGE = (0.05, 0.60); TILT_MAX = 120.0


def frame(r, az, z, tilt, rel):
    """Origin o, in-plane axes e1, e2 and normal n of the plane (angles in deg; rel: direction of the tilt relative to the radial direction)."""
    a, t, b = math.radians(az), math.radians(tilt), math.radians(rel); ur = np.array([math.cos(a), math.sin(a), 0.0]); ut = np.array([-math.sin(a), math.cos(a), 0.0]); ez = np.array([0.0, 0.0, 1.0])
    n = math.cos(t) * ez + math.sin(t) * (math.cos(b) * ur + math.sin(b) * ut); e1 = ur - (ur @ n) * n
    if np.linalg.norm(e1) < 1e-6:
        e1 = ut - (ut @ n) * n
    e1 = e1 / np.linalg.norm(e1); return r * ur + z * ez, e1, np.cross(n, e1), n


class SRequest(T.Request):
    """A request on a plane anywhere in the workspace: the pattern in the plane, centre at the plane's origin, rotated in the plane by psi."""

    def __init__(self, family, inst, a, fr, psi=0.0, cone=CONE, split='dev', uid=None):
        super().__init__(family, inst, a, (0.0, 0.0), cone, psi=psi, split=split, uid=uid); self.fr = tuple(float(x) for x in fr); self.o, self.e1, self.e2, self.n = frame(*self.fr); self.axis_t = -self.n

    def at(self, s):
        xy, t = self.pat.at(np.asarray(s, float) / self.k); u = self.k * xy @ self.R2.T; t = t @ self.R2.T
        return self.o[None] + u[:, :1] * self.e1[None] + u[:, 1:] * self.e2[None], t[:, :1] * self.e1[None] + t[:, 1:] * self.e2[None]


def requests(n=N):
    rng = np.random.default_rng(SEED); L = SC.L_REACH; out = []
    for i in range(n):
        f = T.FAMILIES[rng.integers(len(T.FAMILIES))]; a = SCALES[rng.integers(len(SCALES))]
        fr = (rng.uniform(*R_RANGE) * L, rng.uniform(-180.0, 180.0), rng.uniform(*Z_RANGE), rng.uniform(0.0, TILT_MAX), rng.uniform(-180.0, 180.0))
        out.append(SRequest(f, 0, a, fr, psi=rng.uniform(-180.0, 180.0), uid=f'space-dev-{i:05d}'))
    return out


def _work(i):
    from . import fast as F, fastpipe as FP, verify as V, sheets as SH
    r = requests(i + 1)[i] if '_rq' not in globals() else globals()['_rq'][i]; f = F.Fast('marker', axis_t=r.axis_t); S = r.sample(); P = r.at(S)[0]; Tq, tree = FP.table(); k = FP.N_SEED // FP.N_DIR
    rng = np.random.default_rng([0, zlib.crc32(r.id.encode())]); d = FP._cone_dirs(r.axis_t, 0.9 * r.cone, FP.N_DIR, rng)
    _, ids = tree.query(np.concatenate([np.repeat(P[:1] * FP.POS_SCALE, FP.N_DIR, 0), d], 1).astype(np.float32), k=k); perm = rng.permutation(FP.N_SEED); sd = Tq[ids.reshape(-1)][perm]; zz = np.repeat(d, k, 0)[perm]
    q0 = np.zeros((K, 7), np.float32); valid = np.zeros(K, bool); term = np.full(K, -1, np.int8); prog = np.zeros(K, np.float32); marg = np.zeros(K, np.float32); seen = set(); m = 0
    for a in range(0, FP.N_SEED, FP.CHUNK):
        q, ok = f.project(sd[a:a + FP.CHUNK], P[0], zz[a:a + FP.CHUNK], r.cone, max_iters=CAP)
        for j in np.nonzero(ok)[0]:
            key = tuple(np.round(q[j], 3))
            if key in seen or m >= K:
                continue
            seen.add(key); t, so, qo, st = f.rollout(S, P, r.cone, q[j]); q0[m] = q[j]; term[m] = t; prog[m] = st[3]; marg[m] = SH.margin(f, q[j], r.cone)
            if t == 0:
                valid[m] = V.verify(r, so, qo)['status'] == 'valid'; term[m] = 0 if valid[m] else 6          # 6: complete, rejected by the verifier
            m += 1
        if m >= K:
            break
    return i, m, q0, valid, term, prog, marg


def _init(n):
    globals()['_rq'] = requests(n)


def run(proc=8, n=N):
    rq = requests(n); os.makedirs(OUT, exist_ok=True); t0 = time.time(); ncand = np.zeros(n, int); q0 = np.zeros((n, K, 7), np.float32); valid = np.zeros((n, K), bool); term = np.full((n, K), -1, np.int8); prog = np.zeros((n, K), np.float32); marg = np.zeros((n, K), np.float32)
    with mp.get_context('spawn').Pool(proc, initializer=_init, initargs=(n,)) as pool:
        for i, m, a, b, c, d, e in pool.imap_unordered(_work, range(n), chunksize=4):
            ncand[i], q0[i], valid[i], term[i], prog[i], marg[i] = m, a, b, c, d, e
    np.savez_compressed(f'{OUT}/probe_dev.npz', fr=np.array([r.fr for r in rq]), scale=np.array([r.a for r in rq]), psi=np.array([r.psi for r in rq]), family=np.array([T.FAMILIES.index(r.family) for r in rq]),
                        ncand=ncand, q0=q0, valid=valid, term=term, prog=prog, marg=marg, wall=time.time() - t0, proc=proc)
    print(f'{n} requests, {int(ncand.sum())} candidates run, wall {time.time() - t0:.0f} s with {proc} processes', flush=True); stats()


def stats():
    z = np.load(f'{OUT}/probe_dev.npz'); v, nc, mg = z['valid'], z['ncand'], z['marg']; n = len(nc); used = np.arange(K)[None] < nc[:, None]; known = v.any(1); share = v.sum(1) / np.maximum(nc, 1)
    best = np.where(used, mg, -np.inf).argmax(1); S = dict(n=n, no_legal_start=int((nc == 0).sum()), known=int(known.sum()))

    def row(m):
        m = m & known; d = max(int(m.sum()), 1)
        return dict(known=int(m.sum()), random_one=float(share[m].sum() / d), first=float(v[m, 0].sum() / d), largest_margin=float(v[m, best[m]].sum() / d), try8=float(v[m, :8].any(1).sum() / d),
                    half_or_fewer=float((share[m] <= 0.5).sum() / d), tenth_or_fewer=float((share[m] <= 0.1).sum() / d))

    S['all'] = row(np.ones(n, bool)); tilt = z['fr'][:, 3]; S['tilt'] = {f'{a}-{a + 30}': row((tilt >= a) & (tilt < a + 30)) for a in (0, 30, 60, 90)}; S['scale'] = {f'{a:g}': row(z['scale'] == a) for a in SCALES}
    hd = '| 请求 | 已知可行 | 随机一个合法起点 | 间隔最大的起点 | 至多 8 个 | 至多 64 个 | 合法起点里至多一半能走通的请求 | 至多一成能走通的请求 |'; fm = lambda lab, r: f"| {lab} | {r['known']} | {100 * r['random_one']:.1f}% | {100 * r['largest_margin']:.1f}% | {100 * r['try8']:.1f}% | 100% | {100 * r['half_or_fewer']:.1f}% | {100 * r['tenth_or_fewer']:.1f}% |"
    W = [f"# 任意平面上起点的作用（开发图案，{n} 个请求；第一个路径点没有合法起点的 {S['no_legal_start']} 个；已知可行 {S['known']} 个）", '', '比例都以已知可行的请求为分母。"随机一个合法起点"是每个请求里能走通并通过验证的起点所占比例的平均。', '', hd, '|' + '---|' * 8, fm('全部', S['all'])]
    W += [fm(f'倾角 {k}°', r) for k, r in S['tilt'].items()] + [fm(f'尺度 {k}', r) for k, r in S['scale'].items()]
    open(f'{OUT}/probe_dev.md', 'w').write('\n'.join(W) + '\n'); json.dump(S, open(f'{OUT}/probe_dev.json', 'w'), indent=1, ensure_ascii=False); print('\n'.join(W))


if __name__ == '__main__':
    run(int(sys.argv[2]) if len(sys.argv) > 2 else 8, int(sys.argv[3]) if len(sys.argv) > 3 else N) if sys.argv[1] == 'run' else stats()
