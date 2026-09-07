"""Quantify where the real difficulty sits in the 512 eval tasks, and
pick a genuinely hard showcase episode.

Per task (policy rollout): joint travel per joint, non-J1 travel share,
net object yaw change, radius span (max-min distance of the object from
the base axis), plus the greedy outcome on the same task. A task whose
solution is a pure base sweep has non-J1 share ~0, yaw change ~0 and
radius span ~0 -- the boring kind. The showcase is chosen among
policy-success & greedy-failed tasks by maximum hardness =
non-J1 share weighted by radius span and yaw usage.

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.analyze_hardness \
        drag/runs/v0_5M/agent.pt
"""
import matplotlib  # noqa: F401
import sys

import numpy as np
import torch

from .drag_env import DragEnvConfig, Nova2DragEnv
from .eval_final import greedy_act, policy_act, rollout
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402


OUT = 'drag/runs/v0_5M/showcase_hard_traj.npz'
SEED = 42
N = 512


def main():
    env = Nova2DragEnv(DragEnvConfig(n_envs=N, seed=SEED, device='cpu'))
    agent = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
                  init_log_std=-0.5, squashed_entropy=True)
    agent.load_state_dict(torch.load(sys.argv[1], map_location="cpu"))
    agent.eval()

    # greedy outcomes on the shared tasks
    _, placed_g, _, _ = rollout(env, greedy_act)

    # policy rollout, recording per-step q and object xy for all envs
    env.gen.manual_seed(SEED)
    obs = env.reset()
    qs, xys = [env.q.clone()], []
    success_ever = torch.zeros(N, dtype=torch.bool)
    with torch.no_grad():
        for _ in range(env.cfg.max_steps):
            obs, r, term, trunc, info = env.step(agent.actor_mean(obs),
                                                 auto_reset=False)
            success_ever |= info['success'] & ~env.done_persistent
            qs.append(env.q.clone())
            p, _, _, z = env._frames(env.q)
            xys.append(p[:, :2].clone())
            if env.done_persistent.all():
                break
    qs = torch.stack(qs)                     # (T+1, N, 6)
    xys = torch.stack(xys)                   # (T, N, 2)

    dq = (qs[1:] - qs[:-1]).abs()            # per-step joint travel
    travel = dq.sum(dim=0)                   # (N, 6)
    non_j1_share = travel[:, 1:].sum(1) / travel.sum(1).clamp_min(1e-9)
    yaw = qs[:, :, 5]                        # J6 carries the object yaw
    yaw_span = (yaw.max(dim=0).values - yaw.min(dim=0).values)
    radius = xys.norm(dim=-1)                # (T, N)
    radius_span = radius.max(dim=0).values - radius.min(dim=0).values

    hard_pool = success_ever & ~placed_g
    print(f'policy success {int(success_ever.sum())}/{N}, '
          f'of which greedy failed {int(hard_pool.sum())}')
    for name, v in (('non-J1 travel share', non_j1_share),
                    ('radius span (m)', radius_span),
                    ('J6/yaw span (rad)', yaw_span)):
        s = v[success_ever]
        print(f'{name:>22s}: mean {s.mean():.3f}  p50 {s.median():.3f}  '
              f'p90 {s.quantile(0.9):.3f}  max {s.max():.3f}')
    trivial = success_ever & (non_j1_share < 0.35) & (radius_span < 0.08)
    print(f'"pure base sweep"-like among successes: '
          f'{int(trivial.sum())}/{int(success_ever.sum())}')

    hardness = (non_j1_share + radius_span / 0.3 + yaw_span / 3.0)
    hardness[~hard_pool] = -1e9
    idx = int(hardness.argmax())
    print(f'showcase env {idx}: L0={env.L0[idx]:.3f}  '
          f'nonJ1={non_j1_share[idx]:.3f}  rspan={radius_span[idx]:.3f}  '
          f'yawspan={yaw_span[idx]:.3f}')

    # re-run and record link transforms for the chosen env
    env.gen.manual_seed(SEED)
    obs = env.reset()
    link_tfs, tcp = [], []
    success_step = -1
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            link_tfs.append(
                env.kin.link_transforms(env.q[idx:idx + 1])[0].numpy())
            p, _, _, _ = env._frames(env.q[idx:idx + 1])
            tcp.append(p[0].numpy())
            obs, r, term, trunc, info = env.step(agent.actor_mean(obs),
                                                 auto_reset=False)
            if success_step < 0 and bool(info['success'][idx]):
                success_step = t + 1
            if bool(env.done_persistent[idx]) or (
                    success_step > 0 and t > success_step + 40):
                break
    np.savez(OUT, link_tfs=np.stack(link_tfs), tcp=np.stack(tcp),
             goal=env.goal_xy[idx].numpy(), start=env.start_xy[idx].numpy(),
             z_ref=float(env.z_ref[idx]), success_step=success_step)
    print(f'wrote {OUT}: {len(tcp)} frames, success at step {success_step}')


if __name__ == '__main__':
    main()
