"""Static upper bound on task-1 success vs a task parameter: a task is
"arc-feasible" if some grasp candidate has, at every tilt of the flip
arc (0..180 deg, 10 deg steps, a few pivot offsets), an IK posture
that clears the table and holds the plate within the torque budget
(moment-free statics, resting). Path continuity between postures is
ignored, so this bounds what any policy in this action space can do.

    python -m drag.arc_feasibility --config drag/config_task1_flip.yaml \
        --axis mass --values 2.5 4 6 8 10 12 14 16 --n 256
"""
import matplotlib  # noqa: F401
import argparse
import math

import torch
import yaml

from .slab_manifold_env import SlabManifoldEnv, SlabManifoldConfig, Y0, HL_
from .robust_sweep import apply_axis

PHIS = [10.0 * k for k in range(19)]
DELTAS = (-0.10, -0.05, 0.0, 0.05)


def arc_bound(env, restarts=12):
    cfg = env.cfg
    dev = env.device
    NB, Gn = cfg.n_bank, env.n_g
    HL = env.b_meta[:, HL_]
    y_p = env.b_meta[:, Y0] + HL
    hz = cfg.bar_hz
    task = torch.arange(NB, device=dev).repeat_interleave(Gn * len(PHIS))
    grasp = torch.arange(Gn, device=dev).repeat(NB).repeat_interleave(len(PHIS))
    phi = -torch.tensor(PHIS, device=dev).deg2rad().repeat(NB * Gn)
    B = task.shape[0]
    feas_state = torch.zeros(B, dtype=torch.bool, device=dev)
    for d in DELTAS:
        a = phi.abs()
        y = y_p[task] - HL[task] * torch.cos(a) + hz * torch.sin(a) + d
        p_d, R_d, _ = env._ee_pose(task, grasp, y, phi)
        F, feas, _, _, _, _, _ = env._statics(
            task, grasp, y, phi, torch.zeros((B, 2), device=dev))
        W6 = env._arm_wrench(F)
        found = torch.zeros(B, dtype=torch.bool, device=dev)
        for r in range(restarts):
            q, ok, J = env._ik(p_d, R_d)
            ok &= env._clearance_ok(q, env._terr(task), env._xr(task)) & feas
            tau = env._tau(J, W6)
            ok &= (tau.abs() <= env._tau_max(task)).all(dim=1)
            found |= ok
            if bool(found.all()):
                break
        feas_state |= found
    fs = feas_state.view(NB, Gn, len(PHIS))
    per_phi = fs.any(dim=1).float().mean(dim=0)          # (n_phi,) tasks with some grasp
    arc_ok = fs.all(dim=2)                                # (NB, Gn)
    return float(arc_ok.any(dim=1).float().mean()), per_phi.cpu().numpy(), \
        float(arc_ok.float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--axis', default='mass')
    ap.add_argument('--values', nargs='+', type=float, required=True)
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--tasks-seed', type=int, default=4242)
    args = ap.parse_args()
    base = yaml.safe_load(open(args.config))['env']
    base.pop('kind', None)
    base.update(start_mode='wp0', n_envs=8, n_bank=args.n,
                seed=args.tasks_seed)
    base.setdefault('table_z', 0.0)
    base.setdefault('pivot_y', float('nan'))
    base.setdefault('x0_lo', -0.15)
    base.setdefault('x0_hi', 0.15)
    print(f'axis {args.axis}: static arc bound (tasks with an all-arc feasible grasp), '
          f'pair fraction, and the weakest tilt')
    for v in args.values:
        kw = apply_axis(base, base, args.axis, v)
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            env = SlabManifoldEnv(SlabManifoldConfig(**kw))
        bound, per_phi, pairs = arc_bound(env)
        k = int(per_phi.argmin())
        print(f'{args.axis} {v:>6.3f}  bound {bound:.3f}  (task,grasp) pairs {pairs:.3f}  '
              f'weakest tilt {PHIS[k]:.0f} deg ({per_phi[k]:.2f});  '
              f'per-tilt: ' + ' '.join(f'{x:.2f}' for x in per_phi), flush=True)


if __name__ == '__main__':
    main()
