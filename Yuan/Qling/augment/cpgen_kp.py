"""CP-Gen-style generation on our requests: the per-step keypoint optimisation of the official CP-Gen code, executed unchanged
(the function `optimize_robot_configuration_kp` is cut out of /home/lqin/ext/cpgen/demo_aug/generate.py and run as it is), with
our xArm7 + marker kinematics behind it.  Settings fixed beforehand: reports/augment_e6_cpgen_settings_1127_zh.md, section 1.
  version 'kp'   official objective: distance of two keypoints (pen tip; a point 0.10 m up the pen body) to their targets, the
                 targets taken from the tool axis of the source demonstration at the same progress (rotated with the request);
  version 'mod'  one line of the official function replaced: distance of the pen tip to the target point plus 0.1 m times the
                 tilt (rad) beyond 0.9 of the cone half-angle; solver, bounds, regulariser and call order unchanged.
Call order of the official loop: at the first step two rounds of global (dual annealing) + local optimisation with
max_iter = 200, then at every step the local optimisation from the previous step's solution.  First initial value: the source
demonstration's first configuration.  No collision handling (there is none in the official objective); the common verifier
decides.  The global optimiser draws from numpy's global random state, which is seeded per request (crc32 of the request id).
    python -m augment.cpgen_kp smoke                         # a few development requests, both versions
    AUG_SET=e1 python -m augment.cpgen_kp run <kp|mod> [proc]  # every request of the set once -> runs/<set>/cpgen_<version>.npz, .json
"""
import ast, json, logging, math, os, sys, time, zlib
from typing import Optional
import numpy as np
from scipy.optimize import dual_annealing, minimize
from . import task as T, scene as SC, verify as V, sources as SRC

HERE = os.path.dirname(os.path.abspath(__file__)); CPGEN = os.environ.get('CPGEN_SRC', '/home/lqin/ext/cpgen/demo_aug/generate.py'); NAME = 'optimize_robot_configuration_kp'
TIP = np.asarray(SC.TOOLS['marker']['tip'], float); AX = np.asarray(SC.TOOLS['marker']['axis'], float); BODY = 0.10; MAX_ITER = 100          # MAX_ITER: default of the official class (self.max_iter = 100)
LO, UP = np.asarray(SC.LMT_LO, float), np.asarray(SC.LMT_UP, float); W_TILT = 0.1; CONE_IN = 0.9
OLD = '        distance = np.linalg.norm(target_keypoints - curr_keypoints)\n'; NEW = '        distance = configuration.task_distance(target_keypoints)\n'
_F = {}


def official(version='kp'):
    """The official function, unchanged ('kp'), or with the one distance line replaced ('mod')."""
    if version not in _F:
        src = open(CPGEN).read(); node = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == NAME); code = ast.get_source_segment(src, node)
        if version == 'mod':
            assert code.count(OLD) == 1; code = code.replace(OLD, NEW)
        ns = dict(np=np, minimize=minimize, dual_annealing=dual_annealing, logging=logging, Optional=Optional, IndexedConfiguration=object); exec(compile(code, CPGEN, 'exec'), ns); _F[version] = ns[NAME]
    return _F[version]


class Conf:
    """What the official function needs of a robot configuration: update(q), get_keypoints(), q, robot_idxs."""

    def __init__(self, cone_deg):
        self.q = None; self.robot_idxs = np.arange(len(LO)); self.th = math.radians(cone_deg); self.nt = np.asarray(SC.AXIS_T, float)

    def update(self, q):
        self.q = np.asarray(q, float); Tf = V.fk(self.q[None])[0][-1]; self.axis = Tf[:3, :3] @ AX; self.tip = Tf[:3, 3] + Tf[:3, :3] @ TIP

    def get_keypoints(self):
        return np.stack([self.tip, self.tip - BODY * self.axis])

    def task_distance(self, target):          # version 'mod': tip distance and the tilt beyond the inner cone
        tilt = math.acos(float(np.clip(self.axis @ self.nt, -1.0, 1.0))); return float(np.linalg.norm(target[0] - self.tip)) + W_TILT * max(0.0, tilt - CONE_IN * self.th)


def targets(req, src):
    """Path samples of the request and the target keypoints (n,2,3): tip on the path, body point from the source's tool axis."""
    S = req.sample(); P = req.at(S)[0]; Tf = V.fk(np.asarray(src['Q'], float))[:, -1]; zs = Tf[:, :3, :3] @ AX; us = np.asarray(src['S'], float) / src['S'][-1]
    k = np.clip(np.searchsorted(us, S / S[-1]), 0, len(us) - 1); z = zs[k].copy(); z[:, :2] = z[:, :2] @ req.R2.T; return S, P, np.stack([P, P - BODY * z], 1)


def solve(req, src, version='kp', verifier=None, tol_pos=0.003):
    fn = official(version); np.random.seed(zlib.crc32(req.id.encode()) % (2 ** 32)); t0 = time.perf_counter(); S, P, tg = targets(req, src); cf = Conf(req.cone); kw = dict(verbose=False, constraint_gripper_symmetry=False, qmin=LO, qmax=UP)
    q = np.asarray(src['Q'][0], float).copy(); out = dict(valid=False, reason='', t_first=0.0)
    try:
        for _ in range(2):          # first step: two rounds of global + local, as in the official loop
            q = fn(cf, tg[0], q, max_iter=MAX_ITER + 100, **kw)
        out['t_first'] = time.perf_counter() - t0; Q = np.zeros((len(S), len(LO)))
        for k in range(len(S)):
            q = fn(cf, tg[k], q, max_iter=MAX_ITER, global_opt=False, **kw); Q[k] = q
    except Exception as e:          # the official code logs and gives up when the optimisation fails
        out.update(reason='optimiser: ' + type(e).__name__, t_gen=time.perf_counter() - t0, t_total=time.perf_counter() - t0); return out
    out['t_gen'] = time.perf_counter() - t0; v = (V.verify if verifier is None else verifier.verify)(req, S, Q, tol_pos=tol_pos); out.update(valid=v['status'] == 'valid', reason='' if v['status'] == 'valid' else str(v.get('reason', v['status'])), t_total=time.perf_counter() - t0, path=(S, Q))
    return out


def _work(a):
    spec, version = a; from . import fastver as FV
    if 'fv' not in _F:
        _F['fv'] = FV.FastVer(); _F['src'] = {}
    r = T.Request(spec['family'], spec['inst'], spec['a'], (spec['cx'], spec['cy']), spec['cone'], spec['psi'], spec['split'])
    if r.split not in _F['src']:
        _F['src'][r.split] = SRC.load({'test2': 'test', 'test3': 'test'}.get(r.split, r.split) if not os.path.exists(f'{SRC.OUT}/sources_{r.split}.npz') else r.split)
    key = (r.family, r.inst); o = solve(r, _F['src'][r.split][key], version, _F['fv']) if key in _F['src'][r.split] else dict(valid=False, reason='no source', t_first=0.0, t_gen=0.0, t_total=0.0)
    return bool(o['valid']), o['reason'], float(o['t_first']), float(o['t_gen']), float(o['t_total'])


def run(version, proc=8):
    import multiprocessing as mp
    from . import e1_stats as ES
    rq = ES.reqs(); specs = [(r.spec(), version) for r in rq]; t0 = time.time()
    with mp.get_context('spawn').Pool(proc) as pool:
        res = pool.map(_work, specs, chunksize=4)
    ok = np.array([x[0] for x in res]); t = np.array([x[4] for x in res]); a = np.array([r.a for r in rq]); out = f'{ES.OUT}/cpgen_{version}'
    np.savez_compressed(out + '.npz', valid=ok, reason=np.array([x[1] for x in res]), t_first=np.array([x[2] for x in res]), t_gen=np.array([x[3] for x in res]), t=t)
    S = dict(set=ES.SET, version=version, n=len(rq), valid=int(ok.sum()), wall=time.time() - t0, proc=proc, t_sum=float(t.sum()), t_median=float(np.median(t)), max_iter=MAX_ITER, by_scale={f'{s:g}': int(ok[a == s].sum()) for s in sorted(set(a))},
             reasons={k: int(v) for k, v in zip(*np.unique([x[1].split(':')[0] for x in res], return_counts=True))})
    json.dump(S, open(out + '.json', 'w'), indent=1); print(json.dumps(S))


def smoke():
    from . import fastver as FV
    fv = FV.FastVer(); src = SRC.load('dev'); L = SC.L_REACH
    for a, c in ((1.0, (0.55, 0.0)), (2.0, (0.40, 0.20)), (4.0, (0.55, 0.20)), (8.0, (0.55, 0.20))):
        r = T.Request('s_curve', 0, a, (c[0] * L, c[1] * L), 15.0)
        for version in ('kp', 'mod'):
            o = solve(r, src[('s_curve', 0)], version, fv); print(f"scale {a:g} centre {c} {version}: valid {o['valid']} {o['reason'][:40]} first step {o['t_first']:.2f} s, generation {o['t_gen']:.2f} s, samples {len(r.sample())}", flush=True)


if __name__ == '__main__':
    smoke() if sys.argv[1] == 'smoke' else run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
