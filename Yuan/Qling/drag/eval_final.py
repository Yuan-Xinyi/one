"""Paired final evaluation: trained policy vs greedy baseline on the
identical held-out task set (eval seed).

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.eval_final \
        drag/runs/v0_5M/agent.pt
"""
import matplotlib  # noqa: F401
import sys

import torch

from .drag_env import DragEnvConfig, Nova2DragEnv
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

SEED = 42
N = 512


def rollout(env, act_fn):
    env.gen.manual_seed(SEED)
    obs = env.reset()
    L0 = env.L0.clone()
    deaths = dict(jl=0, coll=0, ws=0)
    success_ever = torch.zeros(env.n_envs, dtype=torch.bool)
    with torch.no_grad():
        for _ in range(env.cfg.max_steps):
            obs, r, term, trunc, info = env.step(act_fn(env, obs),
                                                 auto_reset=False)
            alive_success = info['success'] & ~env.done_persistent
            success_ever |= alive_success
            for k, key in (('jl', 'died_jl'), ('coll', 'died_coll'),
                           ('ws', 'died_ws')):
                deaths[k] += int(info[key].sum())
            if env.done_persistent.all():
                break
    p, _, _, _ = env._frames(env.q)
    d_end = (env.goal_xy - p[:, :2]).norm(dim=1)
    prog = (L0 - d_end) / L0
    placed = d_end <= env.cfg.goal_eps
    return prog, placed, success_ever, deaths


def policy_act(agent):
    def f(env, obs):
        return agent.actor_mean(obs)
    return f


def greedy_act(env, obs):
    p, R, J, z_g = env._frames(env.q)
    to_goal = env.goal_xy - p[:, :2]
    u_goal = to_goal / to_goal.norm(dim=1, keepdim=True).clamp_min(1e-6)
    twist = torch.zeros((env.n_envs, 6))
    twist[:, :2] = u_goal
    JJt = J @ J.transpose(-1, -2) + 1e-6 * torch.eye(6)
    qdot_des = (J.transpose(-1, -2)
                @ torch.linalg.solve(JJt, twist.unsqueeze(-1))).squeeze(-1)
    nrm = qdot_des.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return torch.cat([qdot_des / nrm, torch.ones(env.n_envs, 1)], dim=1)


def report(name, prog, placed, success, deaths):
    print(f'{name:>8s}: progress mean {prog.mean():.4f} '
          f'median {prog.median():.4f} | placed {placed.float().mean():.4f} '
          f'| success(placed&static) {success.float().mean():.4f} '
          f'| deaths {deaths}')


def main():
    ckpt = sys.argv[1]
    env = Nova2DragEnv(DragEnvConfig(n_envs=N, seed=SEED, device='cpu'))
    agent = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
                  init_log_std=-0.5, squashed_entropy=True)
    agent.load_state_dict(torch.load(ckpt, map_location='cpu'))
    agent.eval()

    prog_p, placed_p, succ_p, deaths_p = rollout(env, policy_act(agent))
    prog_g, placed_g, succ_g, deaths_g = rollout(env, greedy_act)

    report('policy', prog_p, placed_p, succ_p, deaths_p)
    report('greedy', prog_g, placed_g, succ_g, deaths_g)
    dif = prog_p - prog_g
    both = (placed_p & placed_g).float().mean()
    only_p = (placed_p & ~placed_g).float().mean()
    only_g = (~placed_p & placed_g).float().mean()
    print(f'paired progress delta: mean {dif.mean():+.4f}, '
          f'policy wins {(dif > 0.02).float().mean():.3f} / '
          f'ties {(dif.abs() <= 0.02).float().mean():.3f} / '
          f'loses {(dif < -0.02).float().mean():.3f}')
    print(f'placed both {both:.3f} | only policy {only_p:.3f} '
          f'| only greedy {only_g:.3f}')


if __name__ == '__main__':
    main()
