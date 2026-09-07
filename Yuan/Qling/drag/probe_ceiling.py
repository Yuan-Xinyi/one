"""Heavy stochastic probe of the last never-solved-but-goal-exists tasks.

If K=64 rollouts with inflated exploration noise still solve none of
them, the likely explanation is leaf disconnection (the goal
configuration exists but on a component unreachable without regrasp),
i.e. the current single-drag method is AT its feasibility ceiling.

Saves per-task arrays to drag/runs/v0_5M/ceiling_probe.npz so no probe
ever needs re-running for follow-up analysis.

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.probe_ceiling \
        drag/runs/v0_5M/agent.pt
"""
import matplotlib  # noqa: F401
import sys

import numpy as np
import torch

from .drag_env import DragEnvConfig, Nova2DragEnv
from .analyze_failures import goal_pose_exists
from .eval_final import rollout, policy_act
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402


SEED = 42
N = 512
K = 64
EXTRA_NOISE = 0.25


def noisy_act(agent):
    def f(env, obs):
        with torch.no_grad():
            z, *_ = agent.get_action_and_value(obs)
        return torch.tanh(z + EXTRA_NOISE * torch.randn_like(z))
    return f


def main():
    env = Nova2DragEnv(DragEnvConfig(n_envs=N, seed=SEED, device='cpu'))
    agent = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
                  init_log_std=-0.5, squashed_entropy=True)
    agent.load_state_dict(torch.load(sys.argv[1], map_location="cpu"))
    agent.eval()

    # deterministic pass + task geometry
    _, _, succ_det, _ = rollout(env, policy_act(agent))
    env.gen.manual_seed(SEED)
    env.reset()
    goal, z_ref = env.goal_xy.clone(), env.z_ref.clone()
    L0 = env.L0.clone()

    # goal-pose existence for every task (cache it once, for good)
    pool = env.q0_pool
    pool_p, _, _, _ = env._frames(pool)
    exists = torch.zeros(N, dtype=torch.bool)
    for i in range(N):
        near = (pool_p[:, :2] - goal[i]).norm(dim=1).argsort()[:24]
        exists[i] = goal_pose_exists(env, goal[i], float(z_ref[i]),
                                     pool[near])
    print(f'goal configuration exists: {int(exists.sum())}/{N}')

    solved_any = succ_det.clone()
    n_solves = succ_det.long().clone()
    for k in range(K):
        _, _, s, _ = rollout(env, noisy_act(agent))
        solved_any |= s
        n_solves += s.long()
        if (k + 1) % 8 == 0:
            print(f'  after {k + 1} noisy retries: '
                  f'{int(solved_any.sum())}/{N} '
                  f'(feasible never-solved: '
                  f'{int((exists & ~solved_any).sum())})')

    np.savez('drag/runs/v0_5M/ceiling_probe.npz',
             succ_det=succ_det.numpy(), solved_any=solved_any.numpy(),
             n_solves=n_solves.numpy(), exists=exists.numpy(),
             goal=goal.numpy(), L0=L0.numpy())
    fns = (exists & ~solved_any).nonzero().squeeze(1).tolist()
    print(f'FINAL: det {int(succ_det.sum())}/{N}, '
          f'best-of-{K + 16}-ish {int(solved_any.sum())}/{N}, '
          f'goal-exists {int(exists.sum())}/{N}, '
          f'feasible-but-never-solved {len(fns)}: {fns}')


if __name__ == '__main__':
    main()
