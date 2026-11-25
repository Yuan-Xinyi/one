"""Plan v3, experiment 2: data for the survival predictor (simulation only).  Base-rule rollouts on the training and
validation paths of the xArm7, 64 starts per path, each under one of five scenarios drawn at random:
  base (cone 30 deg) | X (cone 5 deg) | Y (cone 30 deg + wall) | base -> X on the way | base -> Y on the way
X /\\ Y never appears.  For the changes, the change point is uniform in 30-70 % of the path and the base rule is told 0.5 s
or 2 s ahead (drawn per rollout): from then on it treats the coming block as active.  Starts: cone-IK candidates of the
first path point (the paper's generator, 64 inside 30 deg and 64 inside 5 deg per path; the 5 deg ones for X).
    python -m compose.v3_exp2_data cands <train|val>      # walls and candidates
    python -m compose.v3_exp2_data jobs <train|val>       # job tables e2_<set>_c30 / e2_<set>_c5 (states at every 10 % kept)
"""
import os, sys
import numpy as np
import compose.v3_env as v
import compose.v3_jobs as J

rec = v.rec; KINDS = ('base', 'X', 'Y', 'toX', 'toY'); K = 64


def cands(name):
    spec, q0, L = J.taskset(name); z = np.load(f'{J.D}/jw_{name}/xarm7_tasks.npz'); N = len(L); rec.log = lambda s: None
    wn, wd, gap = v.make_walls('xarm7', z['q_gt'], L, seed=dict(train=1, val=2)[name]); np.savez(f'{J.D}/{name}_xarm7_walls.npz', wall_n=wn, wall_d=wd, gap=gap)
    for cone in (30, 5):
        f = f'{J.D}/{name}_xarm7_cands_c{cone}.npz'
        if not os.path.exists(f):
            c, nf = rec.build_candidates('xarm7', spec, spec['p0'], spec['path_nrm'], N, K, n_dirs=24, cone_deg=float(cone)); np.savez_compressed(f, cands=c, n_found=nf)
            print(f'{name} cone {cone}: candidates per path median {int(np.median(np.isfinite(c[:, :, 0]).sum(1)))}, paths without any {int((nf == 0).sum())}', flush=True)


def jobs(name):
    spec, q0, L = J.taskset(name); N = len(L); W = np.load(f'{J.D}/{name}_xarm7_walls.npz'); rng = np.random.default_rng(dict(train=11, val=12)[name])
    C = {c: np.load(f'{J.D}/{name}_xarm7_cands_c{c}.npz')['cands'] for c in (30, 5)}
    kind = rng.integers(0, len(KINDS), (N, K)); sc = (rng.uniform(0.3, 0.7, (N, K)) * L[:, None]).astype(np.float32); d = rng.choice([0.1, 0.4], (N, K)).astype(np.float32)
    for cone in (30, 5):
        m = (kind == 1) if cone == 5 else (kind != 1); m &= np.isfinite(C[cone][:, :, 0]); t, j = np.nonzero(m); k = kind[t, j]; n = len(t)
        wall = np.isin(k, (2, 4)); inf = np.full(n, np.inf, np.float32)
        s = dict(wall_n=np.where(wall[:, None], W['wall_n'][t], 0).astype(np.float32), wall_d=np.where(wall, W['wall_d'][t], -9.0).astype(np.float32),
                 wall_from=np.where(k == 2, 0.0, np.where(k == 4, sc[t, j], inf)).astype(np.float32), know_wall=np.where(k == 4, np.maximum(sc[t, j] - d[t, j], 0), inf).astype(np.float32),
                 cone_tight=np.full(n, 5.0, np.float32), cone_from=np.where(k == 3, sc[t, j], inf).astype(np.float32), know_cone=np.where(k == 3, np.maximum(sc[t, j] - d[t, j], 0), inf).astype(np.float32))
        J.save_job(f'e2_{name}_c{cone}', name, 'margin+layer', cone, t, C[cone][t, j], traj=2, kind=k, cand=j, **s)
        print(f'e2_{name}_c{cone}: {n} rollouts; scenarios ' + ', '.join(f'{KINDS[i]} {int((k == i).sum())}' for i in range(5)), flush=True)


if __name__ == '__main__':
    dict(cands=cands, jobs=jobs)[sys.argv[1]](sys.argv[2])
