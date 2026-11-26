"""RelaxedIK and RangedIK as two more one-step methods of the real-motion measurement (compose/real_measure.py).

The solver is the official one: uwgraphics/relaxed_ik_core, branch ranged-ik (commit 1c48d2a), cloned to
compose/runs/real/ext/rik_ranged-ik and built unchanged (cargo build --release); it is called through the C interface that the
official Python wrapper uses (relaxed_ik_new, reset, solve_position).  Nothing of the solver is tuned: objectives, weights,
iteration limit and tolerance are those of the repository.
  relaxedik   all six tolerances zero: the per-instant optimisation of RelaxedIK (pose matching, joint limits, minimum velocity /
              acceleration / jerk, manipulability, self-collision) in the maintained code base
  rangedik    tolerances +-1.1 cm on each position axis and +-2.5 deg on each rotation axis of the goal frame: a box inside the
              failure criterion of the measurement (2 cm, 5 deg).  The official code treats a tolerance of 1 cm or less as zero,
              so the position tolerance is just above it.
Robot description: a URDF written from the kinematics of the measurement (joint origins, flange as the end link, joint ranges of
the model); compose/runs/real/rik_work/configs/urdfs/<robot>.urdf with its settings file.  check() compares the two forward
kinematics.

The rows are those of the measurement (same episodes, conditions, start configurations, target poses).  For every row the solver
is reset to the start configuration and called once per sub-step (30 Hz) with the target pose of that sub-step; it keeps its own
state from call to call, as in the official wrappers.  Its output is a joint position command; the arm follows it inside the same
velocity-acceleration box as every rule and the run is judged by the same criteria (Rollout.follow of compose/real_replay.py).
Also recorded: the result when the command is taken as the motion itself ('ideal': no box), and the number of sub-steps cut by
the box.

    python -m compose.real_rik <npz> --robot panda --models panda,either --conds rec,start --out panda
Methods: 'relaxedik', 'rangedik' (one solver call per sub-step, 30 Hz) and 'relaxedik@240', 'rangedik@240' (eight calls per sub-step
on interpolated targets; the command is still issued at 30 Hz).
Record: compose/runs/real/rik_<out>.npz (row = index into measure_<out>.npz); commands kept (single precision, for inspection
only) in rik_<out>_<method>_cmd.npz.
"""
import argparse, ctypes, math, os, time
import multiprocessing as mp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = f'{ROOT}/compose/runs/real/rik_work'; LIB = f'{ROOT}/compose/runs/real/ext/rik_ranged-ik/target/release/librelaxed_ik_lib.so'
TOL = dict(relaxedik=[0.0] * 6, rangedik=[0.011] * 3 + [math.radians(2.5)] * 3)
# method name -> (tolerances, solver calls per sub-step of the replay).  With more than one call the target is interpolated between
# the sub-step targets (positions linearly, rotations on the geodesic) and the answer of the last call is the command.
METHODS = {'relaxedik': ('relaxedik', 1), 'rangedik': ('rangedik', 1), 'relaxedik@240': ('relaxedik', 8), 'rangedik@240': ('rangedik', 8)}


def write_config(rob, name):
    """URDF and settings of the solver from the kinematics of the measurement (rr.Robot)."""
    from scipy.spatial.transform import Rotation as Rot
    os.makedirs(f'{WORK}/configs/urdfs', exist_ok=True); kin = rob.kin; n = 7
    axes = np.array([np.asarray(a_.cpu()) for a_ in kin.axes]) if hasattr(kin, 'axes') else np.tile([0.0, 0.0, 1.0], (n, 1))
    tfs = kin.zero_tfs.cpu().numpy(); lo, hi, qd = rob.lo.cpu().numpy(), rob.hi.cpu().numpy(), rob.qd.cpu().numpy()
    fmt = lambda v: ' '.join(f'{x:.12g}' for x in v)
    s = [f'<?xml version="1.0"?>\n<robot name="{name}">\n  <link name="base"/>']
    for i in range(n):
        ax = np.round(axes[i]); assert np.abs(ax - axes[i]).max() < 1e-9 and np.abs(ax).sum() == 1
        s.append(f'  <link name="link{i + 1}"/>\n  <joint name="joint{i + 1}" type="revolute">\n    <parent link="{"base" if i == 0 else f"link{i}"}"/>\n    <child link="link{i + 1}"/>\n'
                 f'    <origin xyz="{fmt(tfs[i, :3, 3])}" rpy="{fmt(Rot.from_matrix(tfs[i, :3, :3]).as_euler("xyz"))}"/>\n    <axis xyz="{fmt(ax)}"/>\n'
                 f'    <limit lower="{lo[i]:.12g}" upper="{hi[i]:.12g}" effort="100" velocity="{qd[i]:.6g}"/>\n  </joint>')
    s.append(f'  <link name="ee"/>\n  <joint name="joint_ee" type="fixed">\n    <parent link="link{n}"/>\n    <child link="ee"/>\n'
             f'    <origin xyz="{fmt(kin.flange_p.cpu().numpy())}" rpy="{fmt(Rot.from_matrix(kin.flange_R.cpu().numpy()).as_euler("xyz"))}"/>\n  </joint>\n</robot>\n')
    open(f'{WORK}/configs/urdfs/{name}.urdf', 'w').write('\n'.join(s))
    open(f'{WORK}/{name}.yaml', 'w').write(f'urdf: {name}.urdf\nlink_radius: 0.05\nbase_links:\n  - base\nee_links:\n  - ee\nstarting_config: [{", ".join(f"{x:.6f}" for x in rob.home.cpu().numpy())}]\n')


class Opt(ctypes.Structure):
    _fields_ = [('data', ctypes.POINTER(ctypes.c_double)), ('length', ctypes.c_int)]


class Solver:
    """The official library through its C interface (as wrappers/python_wrapper.py of the repository)."""

    def __init__(self, name):
        os.chdir(WORK)                    # the library looks for configs/urdfs/ under the working directory
        lib = ctypes.cdll.LoadLibrary(LIB); lib.relaxed_ik_new.restype = ctypes.c_void_p; lib.relaxed_ik_new.argtypes = [ctypes.c_char_p]
        dp = ctypes.POINTER(ctypes.c_double); lib.solve_position.argtypes = [ctypes.c_void_p, dp, ctypes.c_int, dp, ctypes.c_int, dp, ctypes.c_int]; lib.solve_position.restype = Opt
        lib.reset.argtypes = [ctypes.c_void_p, dp, ctypes.c_int]; lib.reset.restype = None
        self.lib = lib; self.obj = lib.relaxed_ik_new(f'{WORK}/{name}.yaml'.encode())

    def reset(self, q):
        a = (ctypes.c_double * 7)(*q); self.lib.reset(self.obj, a, 7)

    def solve(self, p, quat, tol):
        o = self.lib.solve_position(self.obj, (ctypes.c_double * 3)(*p), 3, (ctypes.c_double * 4)(*quat), 4, (ctypes.c_double * 6)(*tol), 6)
        return o.data[:o.length]


_S = {}


def _work(job):
    """One row: joint commands (N, 7) for the targets pos (N + 1, 3), quat (N + 1, 4; x y z w) (the first is the pose at the start) from q0."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    name, method, q0, pos, quat = job
    if name not in _S:
        null = os.open(os.devnull, os.O_WRONLY); os.dup2(null, 1)          # the library prints to the standard output
        _S[name] = Solver(name)
    s = _S[name]; s.reset(q0.tolist()); tol = TOL[METHODS[method][0]]; K = METHODS[method][1]; N = len(pos) - 1; out = np.zeros((N, 7))
    if K > 1:
        t = (np.arange(N * K) + 1) / K; i0 = np.minimum(t.astype(int), N - 1); f = (t - i0)[:, None]
        pos = np.concatenate([pos[:1], pos[i0] + f * (pos[i0 + 1] - pos[i0])]); quat = np.concatenate([quat[:1], Slerp(np.arange(N + 1), Rot.from_quat(quat))(t).as_quat()])
    for i in range(N * K):
        x = s.solve(pos[i + 1].tolist(), quat[i + 1].tolist(), tol)
        if (i + 1) % K == 0:
            out[i // K] = x
    return out


def commands(pool, rob, name, method, P, Rm, ln, q0, chunk=400):
    """Commands of every row, (n, (Tm - 1) * SUB, 7), NaN after the end of a row."""
    import torch
    from scipy.spatial.transform import Rotation as Rot
    import compose.real_replay as rr
    n = len(ln); Tm = P.shape[1]; lnn = ln.cpu().numpy(); out = np.full((n, (Tm - 1) * rr.SUB, 7), np.nan); t0 = time.time(); nsolve = 0
    for a in range(0, n, chunk):
        sl = slice(a, min(n, a + chunk)); ro = rr.Rollout(rob, P[sl], Rm[sl], ln[sl], rr.T(q0[sl])); tp, tq = [], []
        for k in range(int(lnn[sl].max()) - 1):
            p_, R_ = ro.targets(k); tp.append(p_.cpu().numpy()); tq.append(Rot.from_matrix(R_.reshape(-1, 3, 3).cpu().numpy()).as_quat().reshape(R_.shape[0], rr.SUB, 4))
        p_0 = P[sl, 0].to(rr.F64).cpu().numpy()[:, None]; q_0 = Rot.from_matrix(Rm[sl, 0].to(rr.F64).cpu().numpy()).as_quat()[:, None]
        tp = np.concatenate([p_0] + tp, 1); tq = np.concatenate([q_0] + tq, 1)                    # (b, 1 + (T - 1) * SUB, .)
        jobs = [(name, method, q0[a + r], tp[r, :1 + (lnn[a + r] - 1) * rr.SUB], tq[r, :1 + (lnn[a + r] - 1) * rr.SUB]) for r in range(tp.shape[0])]
        for r, qc in enumerate(pool.imap(_work, jobs, chunksize=4)):
            out[a + r, :len(qc)] = qc; nsolve += len(qc) * METHODS[method][1]
    return out, nsolve, time.time() - t0


def score(rob, P, Rm, ln, q0, Qc, ideal=False, chunk=1500):
    """The commands followed inside the box (or, ideal, taken as the motion) under the criteria of the measurement."""
    import torch
    import compose.real_replay as rr
    res = {}; n = len(ln); keys = ('ok', 'reason', 'kfail', 't_lag', 'max_lag', 'n_clip', 'min_res', 'min_w')
    for a in range(0, n, chunk):
        sl = slice(a, min(n, a + chunk)); ro = rr.Rollout(rob, P[sl], Rm[sl], ln[sl], rr.T(q0[sl]), 0.05); qc = torch.as_tensor(Qc[sl], device=rr.dev).to(rr.F64)
        if ideal:
            big = rr.T([1e9] * 7); keep = rob.qd, rob.qdd; rob.qd, rob.qdd = big, big
        with torch.no_grad():
            for k in range(int(ln[sl].max()) - 1):
                if not ro.follow(k, torch.nan_to_num(qc[:, k * rr.SUB:(k + 1) * rr.SUB])):
                    break
        if ideal:
            rob.qd, rob.qdd = keep
        ro.done |= ro.alive
        d = dict(ok=ro.alive, reason=ro.reason, kfail=ro.kfail, t_lag=ro.t_lag, max_lag=ro.max_lag, n_clip=ro.n_clip, min_res=ro.min_res, min_w=ro.min_w)
        for k_ in keys:
            res.setdefault(k_, []).append(d[k_].cpu().numpy())
    res = {k_: np.concatenate(v) for k_, v in res.items()}
    for t in (0.01, 0.02, 0.05):
        res[f'ok{int(t * 100)}'] = res['ok'] if t == 0.05 else res['ok'] & (res['t_lag'][:, rr.TAUS.index(t)] < 0)
    return res


def check(rob, name, n=200, seed=0):
    """The solver's kinematics against the measurement's.  (1) Position: the solver's own end-link position of 20 random
    configurations (read back through get_ee_positions of a solver created at that configuration).  (2) Pose: the solver is asked for
    the measurement's pose of a random configuration, starting from that configuration; its answer must reproduce the pose under the
    measurement's kinematics and stay near the configuration (a different frame convention would show as an offset).
    Returns the largest differences: position of (1) [m], position [m] and rotation [rad] of (2), joint motion of (2) [rad]."""
    import torch
    from scipy.spatial.transform import Rotation as Rot
    import compose.real_replay as rr
    g = torch.Generator(device=rr.dev); g.manual_seed(seed); q = rob.mid + 0.8 * rob.half * (2 * torch.rand((n, 7), device=rr.dev, dtype=rr.F64, generator=g) - 1)
    p, R, _, _ = rob.kin.tcp_fk_jac(q); quat = Rot.from_matrix(R.cpu().numpy()).as_quat(); cwd = os.getcwd(); base = open(f'{WORK}/{name}.yaml').read().split('starting_config')[0]; d0 = 0.0
    for i in range(20):
        open(f'{WORK}/_check.yaml', 'w').write(base + f'starting_config: [{", ".join(f"{x:.12f}" for x in q[i].tolist())}]\n')
        s = Solver('_check'); s.lib.get_ee_positions.argtypes = [ctypes.c_void_p]; s.lib.get_ee_positions.restype = Opt; o = s.lib.get_ee_positions(s.obj)
        d0 = max(d0, float(np.abs(np.array(o.data[:3]) - p[i].cpu().numpy()).max()))
    os.remove(f'{WORK}/_check.yaml'); s = Solver(name); os.chdir(cwd); out = np.zeros((n, 7))
    for i in range(n):
        s.reset(q[i].tolist())
        for _ in range(3):
            out[i] = s.solve(p[i].tolist(), quat[i].tolist(), [0.0] * 6)
    p2, R2, _, _ = rob.kin.tcp_fk_jac(rr.T(out))
    return d0, float((p2 - p).norm(dim=1).max()), float(rr.so3_log(R2 @ R.transpose(1, 2)).norm(dim=1).max()), float(np.abs(out - q.cpu().numpy()).max())


def main():
    import torch
    import compose.real_replay as rr, compose.real_measure as rm
    ap = argparse.ArgumentParser(); ap.add_argument('npz'); ap.add_argument('--robot', default='panda'); ap.add_argument('--models', default='panda,either')
    ap.add_argument('--conds', default='rec,start'); ap.add_argument('--out', default='panda'); ap.add_argument('--n', type=int, default=0); ap.add_argument('--proc', type=int, default=16)
    ap.add_argument('--methods', default=','.join(METHODS)); ap.add_argument('--mconds', default='rec,start,shifts', help='the --conds of the measurement run whose rows are used'); ap.add_argument('--check', action='store_true')
    a = ap.parse_args(); z = np.load(a.npz); model = np.load(a.npz.replace('droid_', '').replace('.npz', '_model.npz'))['model']; franka = a.robot in rr.LIMITS; rob = rr.Robot(a.robot)
    eps = [i for i in range(len(z['first'])) if z['length'][i] >= 30 and (not franka or model[i] in a.models.split(','))]; eps = eps[:a.n] if a.n else eps
    write_config(rob, a.robot); d0, dp, dr, dq = check(rob, a.robot)
    print(f'{a.robot}: solver kinematics against the measurement: end-link position of 20 configurations within {d0 * 1e6:.3f} um; asked for the pose of 200 configurations from '
          f'themselves, the answer is within {dp * 1e3:.3f} mm, {math.degrees(dr):.3f} deg of it and moves the joints by at most {dq:.4f} rad', flush=True)
    if a.check:
        return
    full = []                              # the rows of the measurement run, in its order (row = index into measure_<out>.npz)
    for c in a.mconds.split(','):
        full += [s for s in rr.SHIFTS if franka and s != '0' or not franka] if c == 'shifts' else [c]
    rows = rm.build(rob, z, eps, full, franka); conds = a.conds.split(','); use = np.nonzero(np.isin(rows['cond'], conds))[0]; ut = torch.as_tensor(use, device=rr.dev)
    P, Rm, ln, q0 = rows['P'][ut], rows['Rm'][ut], rows['ln'][ut], rows['q0'][use]; n = len(use)
    print(f'{a.robot} ({a.models}): {n} rows; ' + ', '.join(f'{c} {int((rows["cond"][use] == c).sum())}' for c in conds), flush=True)
    out = dict(row=use, ep=rows['ep'][use], cond=rows['cond'][use], q0=q0, length=ln.cpu().numpy(), success=z['success'][rows['ep'][use]])
    if os.path.exists(f'{ROOT}/compose/runs/real/rik_{a.out}.npz'):          # methods are added to an existing record of the same rows
        old = np.load(f'{ROOT}/compose/runs/real/rik_{a.out}.npz')
        if len(old['row']) == n and (old['row'] == use).all() and np.abs(old['q0'] - q0).max() == 0:
            out.update({k_: old[k_] for k_ in old.files})
    with mp.get_context('spawn').Pool(a.proc) as pool:
        for method in a.methods.split(','):
            Qc, ns, sec = commands(pool, rob, a.robot, method, P, Rm, ln, q0); np.savez_compressed(f'{ROOT}/compose/runs/real/rik_{a.out}_{method}_cmd.npz', Qc=Qc.astype(np.float32), row=use)
            for tag, ideal in (('', False), ('ideal/', True)):
                r = score(rob, P, Rm, ln, q0, Qc, ideal)
                for k_, v_ in r.items():
                    out[f'{method}/{tag}{k_}'] = v_
            line = ' '.join(f'{c} {out[f"{method}/ok2"][rows["cond"][use] == c].mean() * 100:.1f} (ideal {out[f"{method}/ideal/ok2"][rows["cond"][use] == c].mean() * 100:.1f})' for c in conds)
            print(f'  {method}: {line} | {ns} solves, {sec:.0f} s wall, {sec * a.proc / ns * 1e3:.2f} ms per solve', flush=True)
            np.savez_compressed(f'{ROOT}/compose/runs/real/rik_{a.out}.npz', **out)


if __name__ == '__main__':
    main()
