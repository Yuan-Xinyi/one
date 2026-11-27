"""MimicGen-style replay on our requests: the transformed end-effector trajectory of the source demonstration is replayed by an
operational-space controller from the reset configuration, with no choice of the arm's configuration per variant.
Settings fixed beforehand: reports/augment_mimic_settings_1128_zh.md.

What is replayed (MimicGen, section 4: the source segment's end-effector poses, transformed with the object frame, are the
controller's targets): tool point on the request's path, tool orientation of the source demonstration at the same progress,
rotated with the request.  The scale acts on positions only (MimicGen itself does not scale).
How it is executed: kinematic limit of an operational-space pose controller (robosuite OSC_POSE: task-space PD on the full
6-D pose error plus a null-space posture term towards the initial joint configuration).  Per target the pose error is removed
by damped least-squares steps; the null-space term moves the posture towards the reset configuration at the rate KN per metre
of tool travel; a joint that reaches its range stops there (the simulator's joint range).  No dynamics: the local xArm7 model
has no measured inertial parameters, and perfect torque tracking is the favourable case for the replay.
Before the segment the tool goes from the reset pose to the first target on a straight line (positions linear, orientations
on the geodesic), as MimicGen's interpolation segment.  That part is executed and not verified.
  version 'osc'   with the null-space posture term (KN > 0);
  version 'min'   without it (minimum-norm steps), to show that the result does not hang on the posture gain.
    python -m augment.mimic_replay smoke                          # development requests, both versions
    AUG_SET=e1 python -m augment.mimic_replay run <osc|min> [proc]  # every request of the set once -> runs/<set>/mimic_<version>.npz, .json
"""
import json, math, os, sys, time
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from . import task as T, scene as SC, verify as V, sources as SRC

TIP = np.asarray(SC.TOOLS['marker']['tip'], float); LO, UP = np.asarray(SC.LMT_LO, float), np.asarray(SC.LMT_UP, float)
KN = 16.0          # null-space posture rate [1/m]: robosuite's default null-space stiffness 10 (critically damped, 3.16 rad/s) at a tool speed of 0.2 m/s
N_IT = 5; LAM = 1e-6; DQ_STEP = 0.05; EPS_P = 1e-5; EPS_R = 1e-4          # per target: at most N_IT damped least-squares steps, joint step at most DQ_STEP [rad]
DS_APP = 0.002; DR_APP = math.radians(0.5)          # approach: one target every 2 mm or 0.5 deg, whichever is denser
_A = [(math.cos(al), math.sin(al), a, d) for al, a, d in SC.MDH]; _W = {}


def fkj(q, tip=None):
    """Tool point (3,), flange rotation (3,3) and the 6x7 Jacobian of (tool point, rotation) at q (modified DH table of the scene).
    tip: the tool point in the flange frame (default: the marker's tip)."""
    tip = TIP if tip is None else tip
    Tc = np.eye(4); z = np.zeros((7, 3)); o = np.zeros((7, 3))
    for i, (ca, sa, a, d) in enumerate(_A):
        c, s = math.cos(q[i]), math.sin(q[i]); Tc = Tc @ np.array([[c, -s, 0.0, a], [s * ca, c * ca, -sa, -sa * d], [s * sa, c * sa, ca, ca * d], [0.0, 0.0, 0.0, 1.0]]); z[i] = Tc[:3, 2]; o[i] = Tc[:3, 3]
    R = Tc[:3, :3]; p = Tc[:3, 3] + R @ tip; J = np.zeros((6, 7)); J[:3] = np.cross(z, p - o).T; J[3:] = z.T
    return p, R, J


def track(q, pt, Rt, q0, kn_ds, tip=None):
    """One target: the null-space posture step (once), then damped least-squares steps on the pose error; joints stop at their range."""
    for it in range(N_IT):
        p, R, J = fkj(q, tip); e = np.concatenate([pt - p, Rot.from_matrix(Rt @ R.T).as_rotvec()])
        if it and np.linalg.norm(e[:3]) < EPS_P and np.linalg.norm(e[3:]) < EPS_R:
            break
        Jp = J.T @ np.linalg.inv(J @ J.T + LAM * np.eye(6)); dq = Jp @ e
        if it == 0 and kn_ds > 0.0:
            dq = dq + (np.eye(7) - Jp @ J) @ (min(kn_ds, 1.0) * (q0 - q))
        m = np.abs(dq).max(); q = np.clip(q + (dq if m <= DQ_STEP else dq * (DQ_STEP / m)), LO, UP)
    return q


def targets(req, src):
    """Path samples of the request, tool points (n,3) and target flange rotations (n,3,3): the source's rotation at the same progress, rotated with the request."""
    S = req.sample(); P = req.at(S)[0]; Rs = V.fk(np.asarray(src['Q'], float))[:, -1, :3, :3]; us = np.asarray(src['S'], float) / src['S'][-1]
    k = np.clip(np.searchsorted(us, S / S[-1]), 0, len(us) - 1); Rz = np.eye(3); Rz[:2, :2] = req.R2; return S, P, Rz[None] @ Rs[k]


def solve(req, src, version='osc', verifier=None, tol_pos=0.003, tip=None):
    """tip: tool point of another tool in the flange frame (the plate's reference corner in augment/e7.py); the request's own tool otherwise."""
    t0 = time.perf_counter(); kn = KN if version == 'osc' else 0.0; S, P, Rt = targets(req, src); q0 = np.asarray(src['Q'][0], float).copy(); q = q0.copy()
    p0, R0, _ = fkj(q, tip); ang = np.linalg.norm(Rot.from_matrix(Rt[0] @ R0.T).as_rotvec()); dist = float(np.linalg.norm(P[0] - p0)); n = int(max(1, math.ceil(dist / DS_APP), math.ceil(ang / DR_APP)))
    sl = Slerp([0.0, 1.0], Rot.from_matrix(np.stack([R0, Rt[0]])))
    for u in np.arange(1, n + 1) / n:          # approach: from the reset pose to the first target
        q = track(q, p0 + u * (P[0] - p0), sl([u]).as_matrix()[0], q0, kn * dist / n, tip)
    Q = np.zeros((len(S), 7)); Q[0] = q; ds = np.diff(S)
    for k in range(1, len(S)):
        q = track(q, P[k], Rt[k], q0, kn * ds[k - 1], tip); Q[k] = q
    out = dict(t_gen=time.perf_counter() - t0, n=len(S), n_app=n, start_err=float(np.linalg.norm(fkj(Q[0], tip)[0] - P[0])))
    v = (V.verify if verifier is None else verifier.verify)(req, S, Q, tol_pos=tol_pos); out.update(valid=v['status'] == 'valid', reason='' if v['status'] == 'valid' else str(v.get('reason', v['status'])), fail_s=float(v.get('fail_s', 0.0)), t_total=time.perf_counter() - t0, path=(S, Q))
    return out


def _work(a):
    spec, version = a; from . import fastver as FV
    if 'fv' not in _W:
        _W['fv'] = FV.FastVer(); _W['src'] = {}
    r = T.Request(spec['family'], spec['inst'], spec['a'], (spec['cx'], spec['cy']), spec['cone'], spec['psi'], spec['split'])
    if r.split not in _W['src']:
        _W['src'][r.split] = SRC.load({'test2': 'test', 'test3': 'test'}.get(r.split, r.split) if not os.path.exists(f'{SRC.OUT}/sources_{r.split}.npz') else r.split)
    key = (r.family, r.inst)
    if key not in _W['src'][r.split]:
        return False, 'no source', 0.0, 0.0, 0.0, 0.0
    o = solve(r, _W['src'][r.split][key], version, _W['fv']); return bool(o['valid']), o['reason'], float(o['t_gen']), float(o['t_total']), float(o['fail_s'] / max(r.length, 1e-9)), float(o['start_err'])


def run(version, proc=8):
    import multiprocessing as mp
    from . import e1_stats as ES
    rq = ES.reqs(); specs = [(r.spec(), version) for r in rq]; t0 = time.time()
    with mp.get_context('spawn').Pool(proc) as pool:
        res = pool.map(_work, specs, chunksize=4)
    ok = np.array([x[0] for x in res]); t = np.array([x[3] for x in res]); a = np.array([r.a for r in rq]); out = f'{ES.OUT}/mimic_{version}'
    np.savez_compressed(out + '.npz', valid=ok, reason=np.array([x[1] for x in res]), t_gen=np.array([x[2] for x in res]), t=t, fail_frac=np.array([x[4] for x in res]), start_err=np.array([x[5] for x in res]))
    S = dict(set=ES.SET, version=version, n=len(rq), valid=int(ok.sum()), wall=time.time() - t0, proc=proc, t_sum=float(t.sum()), t_median=float(np.median(t)), kn=KN if version == 'osc' else 0.0, by_scale={f'{s:g}': int(ok[a == s].sum()) for s in sorted(set(a))},
             reasons={k: int(v) for k, v in zip(*np.unique([x[1] for x in res], return_counts=True))})
    json.dump(S, open(out + '.json', 'w'), indent=1); print(json.dumps(S))


def smoke():
    from . import fastver as FV
    fv = FV.FastVer(); src = SRC.load('dev'); L = SC.L_REACH; q = np.array([0.3, 0.5, -0.4, 1.2, 0.2, 0.9, -0.3]); p, R, J = fkj(q); Tn = V.fk(q[None])[0][-1]; Jn = np.zeros((6, 7)); h = 1e-6
    for i in range(7):          # the Jacobian against central differences of the verifier's forward kinematics
        dq = np.zeros(7); dq[i] = h; Ta, Tb = V.fk((q + dq)[None])[0][-1], V.fk((q - dq)[None])[0][-1]; Jn[:3, i] = ((Ta[:3, 3] + Ta[:3, :3] @ TIP) - (Tb[:3, 3] + Tb[:3, :3] @ TIP)) / (2 * h); Jn[3:, i] = Rot.from_matrix(Ta[:3, :3] @ Tb[:3, :3].T).as_rotvec() / (2 * h)
    print(f'kinematics check: tool point {np.abs(p - (Tn[:3, 3] + Tn[:3, :3] @ TIP)).max():.1e}, Jacobian {np.abs(J - Jn).max():.1e}', flush=True)
    for a, c in ((1.0, (T.SRC_CENTRE[0] / L, 0.0)), (1.0, (0.40, 0.20)), (2.0, (0.40, 0.20)), (4.0, (0.55, 0.20)), (8.0, (0.55, 0.20))):
        r = T.Request('s_curve', 0, a, (c[0] * L, c[1] * L), 15.0)
        for version in ('osc', 'min'):
            o = solve(r, src[('s_curve', 0)], version, fv); print(f"scale {a:g} centre {c} {version}: valid {o['valid']} {o['reason'][:30]} at {o['fail_s'] / r.length:.2f} of the path, start error {1e3 * o['start_err']:.2f} mm, generation {o['t_gen']:.2f} s, samples {o['n']}, approach targets {o['n_app']}", flush=True)


if __name__ == '__main__':
    smoke() if sys.argv[1] == 'smoke' else run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
