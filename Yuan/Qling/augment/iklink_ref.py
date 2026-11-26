"""Reference route 1 for feasibility witnesses: IKLink (Wang, Sifferman, Gleicher, ICRA 2024; anytime code base of Wang &
Gleicher, RA-L 2025) as built for the line-following paper: upstream commit and the disclosed changes are in
<line-following repository>/emg/eval/iklink (true-cone acceptance test, collision-aware acceptance from an exported sphere
model, batch driver).  The existing binary is run unchanged from a working directory of this study that holds this study's
robot description; nothing is written into the IKLink directory.

What is set here:
  robot       the same chain with the marker tip (0.132 m) as the end link (the pen URDF of that integration with the tool offset
              replaced; its joint limits are 1 mrad inside the model's)
  collision   the arm's sphere pairs and the table (links >= 2) with the threshold CLEAR; the tool spheres are exported with their
              radius reduced by CLEAR, which makes their table test "no penetration" (the contact rule) and their pair test
              weaker than the verifier's (the verifier decides)
  start       free (no .start file): the first layer is sampled like every other layer
  waypoints   every WP of the path, time stamps s / V_NOM: IKLink links two consecutive solutions when no joint moves more than
              its URDF speed limit times the time step, here 3.14 rad/s x WP / V_NOM = 0.0785 rad per waypoint.  This is a
              numerical linking criterion; time has no other role.
  witness     only a plan with zero reconfigurations (every consecutive pair linked) that is not truncated; it is refined to the
              path samples (linear interpolation between the waypoints, Newton projection onto every sample) and handed to the
              common verifier.
"""
import csv, json, os, re, shutil, subprocess, time
import numpy as np, torch
from . import gen as G, scene as SC

HERE = os.path.dirname(os.path.abspath(__file__)); WORK = os.path.join(HERE, 'runs', 'iklink_work')
BIN = '/home/lqin/ext/IKLink/target_coll/release/slf_tracing'; SRC_URDF = f'{G.SLF}/emg/eval/iklink/xarm7_pen.urdf'
ROBOT = 'xarm7m'; WP = 0.005; V_NOM = 0.2


def setup(model, tool='marker'):
    """Robot description, settings and collision data of this study in the working directory."""
    os.makedirs(f'{WORK}/configs/urdfs', exist_ok=True); os.makedirs(f'{WORK}/configs/example_settings', exist_ok=True)
    u = open(SRC_URDF).read(); a = '<origin rpy="0 0 0" xyz="0 0 0.10"/>'; assert u.count(a) == 1
    tip = SC.TOOLS[tool]['tip']; open(f'{WORK}/configs/urdfs/xarm7_marker.urdf', 'w').write(u.replace(a, f'<origin rpy="0 0 0" xyz="{tip[0]} {tip[1]} {tip[2]}"/>'))
    open(f'{WORK}/configs/example_settings/{ROBOT}.yaml', 'w').write('urdf: xarm7_marker.urdf\nlink_radius: 0.05\nbase_links:\n  - link_base\nee_links:\n  - tool_tip\nstarting_config: [ 0.0, 0.0, 0.0, 1.5, 0.0, 1.5, 0.0 ]\nobstacles:\n')
    f64 = lambda t: t.detach().double().cpu().numpy(); kin = model.kin; rad = f64(model.r).copy(); it = f64(model.it).astype(int); rad[it] -= SC.CLEAR
    cen, li, pi, pj = f64(model.c), f64(model.link).astype(int), f64(model.pi).astype(int), f64(model.pj).astype(int)
    rng = np.random.default_rng(0); q = rng.uniform(SC.LMT_LO, SC.LMT_UP, (500, 7))
    with torch.no_grad():
        links = kin.link_transforms(torch.as_tensor(q, device=model.dev, dtype=model.dt)).cpu().numpy()
    x = np.einsum('nkij,kj->nki', links[:, li][:, :, :3, :3], cen) + links[:, li][:, :, :3, 3]
    mg = np.minimum((np.linalg.norm(x[:, pi] - x[:, pj], axis=-1) - rad[pi] - rad[pj]).min(1), (x[:, li >= SC.GROUND_FROM_LINK, 2] - rad[li >= SC.GROUND_FROM_LINK] - SC.PLANE_Z).min(1))
    out = dict(robot=ROBOT, n=7, zero_tfs=f64(kin.zero_tfs).reshape(7, 16).tolist(), axes=f64(kin.axes).tolist(), centers=cen.tolist(), radii=rad.tolist(), link_idx=li.tolist(),
               pair_i=pi.tolist(), pair_j=pj.tolist(), coll_thr=SC.CLEAR, ground=dict(z=SC.PLANE_Z, from_link=SC.GROUND_FROM_LINK), com=None, test=dict(q=q.tolist(), margin=mg.tolist()))
    json.dump(out, open(f'{WORK}/coll_{ROBOT}.json', 'w'))
    r = subprocess.run([BIN, ROBOT, 'x', 'x', '300', '30'], cwd=WORK, env=dict(os.environ, SLF_COLL=f'{WORK}/coll_{ROBOT}.json', SLF_COLL_TEST='1'), capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def export(reqs, name):
    """Input trajectories of the requests: <WORK>/in_<name>/<index>.csv (time, position, orientation x y z w).  The orientation
    has its z axis on the nominal tool axis and a fixed reference x axis (the rotation about z is free within +-pi of it)."""
    d = f'{WORK}/in_{name}'; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); z = np.asarray(SC.AXIS_T, float); x = np.array([1.0, 0.0, 0.0]); y = np.cross(z, x)
    from scipy.spatial.transform import Rotation
    qt = Rotation.from_matrix(np.stack([x, y, z], 1)).as_quat()
    for i, r in enumerate(reqs):
        n = max(2, int(np.ceil(r.length / WP)) + 1); s = np.linspace(0.0, r.length, n); P = r.at(s)[0]
        with open(f'{d}/{i:05d}.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['time', 'target-POS_X', 'target-POS_Y', 'target-POS_Z', 'target-ROT_X', 'target-ROT_Y', 'target-ROT_Z', 'target-ROT_W'])
            for k in range(n):
                w.writerow([f'{s[k] / V_NOM:.8f}', *[f'{v:.8f}' for v in P[k]], *[f'{v:.8f}' for v in qt]])
    return d


def run(reqs, name, samples=100, proc=16, timeout=None):
    """IKLink on the requests (cone of each request), one process per request, `proc` at a time.  Returns per request a dict:
    reconfig, truncated, time_s, S, Q (the plan at its waypoints), or dict(first=True) when the planner found no configuration at
    the first waypoint (its table is empty and the released dynamic programme stops with an index error), or None (no result)."""
    from concurrent.futures import ThreadPoolExecutor
    res = [None] * len(reqs)
    for cone in sorted({r.cone for r in reqs}):
        ids = [i for i, r in enumerate(reqs) if r.cone == cone]; sub = [reqs[i] for i in ids]; tag = f'{name}_c{cone:g}'; d_in = export(sub, tag); d_out = f'{WORK}/out_{tag}'; shutil.rmtree(d_out, ignore_errors=True)
        d_log = f'{WORK}/log_{tag}'; shutil.rmtree(d_log, ignore_errors=True); os.makedirs(d_log); env = dict(os.environ, SLF_COLL=f'{WORK}/coll_{ROBOT}.json')

        def one(j):
            log = f'{d_log}/{j:05d}.txt'
            with open(log, 'w') as fh:
                try:
                    subprocess.run([BIN, ROBOT, d_in, d_out, str(samples), f'{cone:g}'], cwd=WORK, env=dict(env, SLF_SHARD=f'{j}/{len(sub)}'), stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
                except subprocess.TimeoutExpired:
                    return None
            txt = open(log).read(); m = re.search(r'RESULT (\d+) waypoints (\d+) reconfig (\d+) time_ms (\d+) capped (\d+) truncated_at (-?\d+)', txt)
            if m:
                assert int(m.group(1)) == j; a = np.loadtxt(f'{d_out}/{j:05d}.csv', delimiter=',', skiprows=1, ndmin=2)
                return dict(reconfig=int(m.group(3)), truncated=int(m.group(6)) >= 0, truncated_at=int(m.group(6)), time_s=int(m.group(4)) / 1e3, waypoints=int(m.group(2)), S=a[:, 0] * V_NOM, Q=a[:, 1:8])
            return dict(first=True) if 'index out of bounds: the len is 0' in txt else None
        with ThreadPoolExecutor(proc) as ex:
            for j, x in enumerate(ex.map(one, range(len(sub)))):
                res[ids[j]] = x
    return res


@torch.no_grad()
def refine(model, req, S, Q):
    """The plan at its waypoints -> the path samples: linear interpolation in the progress, Newton projection onto every sample."""
    ss = req.sample(); TT = lambda x: torch.as_tensor(np.asarray(x), device=model.dev, dtype=model.dt); S = np.asarray(S).copy(); S[-1] = req.length
    q = TT(np.stack([np.interp(ss, S, Q[:, j]) for j in range(7)], 1)); p = TT(req.at(ss)[0])
    for _ in range(3):
        pp, _, J, _ = model.kin.tcp_fk_jac(q); Jp = J[:, :3]; q = q + (Jp.transpose(1, 2) @ torch.linalg.solve(Jp @ Jp.transpose(1, 2) + 1e-10 * torch.eye(3, device=model.dev, dtype=model.dt), (p - pp).unsqueeze(-1))).squeeze(-1)
    return ss, q.cpu().numpy()
