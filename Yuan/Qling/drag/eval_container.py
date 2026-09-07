"""Final evaluation of the container-turnaround policy + showcase
recording in the render_container.py npz format.

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.eval_container \
        drag/runs/cont_v2_10M/agent.pt
"""
import matplotlib  # noqa: F401
import math
import sys

import numpy as np
import torch

from .drag_env import DragEnvConfig
from .container_env import ContainerDragEnv
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

CKPT = sys.argv[1]
N = 256
SEED = 42


def main():
    env = ContainerDragEnv(DragEnvConfig(
        n_envs=N, seed=SEED, max_steps=900, margin_speed_scale=0.03,
        start_mode='wp0'))
    agent = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
                  init_log_std=-0.5, squashed_entropy=True)
    agent.load_state_dict(torch.load(CKPT, map_location='cpu'))
    agent.eval()

    env.gen.manual_seed(SEED)
    obs = env.reset()
    gi = env.grasp_idx.clone()
    first_succ = torch.full((N,), -1, dtype=torch.long)
    qs = [env.q.clone()]
    deaths = dict(jl=0, coll=0, ws=0)
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            obs, r, term, trunc, info = env.step(agent.actor_mean(obs),
                                                 auto_reset=False)
            qs.append(env.q.clone())
            newly = info['success'] & (first_succ < 0) \
                & ~env.done_persistent
            first_succ[newly] = t + 1
            for k, key in (('jl', 'died_jl'), ('coll', 'died_coll'),
                           ('ws', 'died_ws')):
                deaths[k] += int(info[key].sum())
            if env.done_persistent.all():
                break
    qs = torch.stack(qs)
    succ = first_succ > 0
    ts = first_succ[succ].float()
    print(f'success {int(succ.sum())}/{N} = {succ.float().mean():.3f}   '
          f'deaths {deaths}')
    print(f'time-to-success (steps @20Hz): median {ts.median():.0f}  '
          f'p10 {ts.quantile(0.1):.0f}  p90 {ts.quantile(0.9):.0f}  '
          f'(= {ts.median()/20:.1f} s median)')
    for g in range(env.n_grasps):
        m = gi == g
        if m.any():
            print(f'  grasp {g:>2d}: {succ[m].float().mean():.2f} '
                  f'({int(m.sum())} eps)', end='')
    print()

    # showcase: median-time successful episode
    order = ts.argsort()
    med_idx = succ.nonzero().squeeze(1)[order[len(order) // 2]]
    i = int(med_idx)
    cut = int(first_succ[i]) + 60
    q_i = qs[:cut + 1, i]
    np.savez('drag/runs/cont_v2_10M/showcase_rl_traj.npz',
             q=q_i.numpy(), grasp_pt=env.g_pt[gi[i]].numpy(),
             grasp_yaw=float(env.g_yaw[gi[i]]), dense=1)
    print(f'showcase env {i}: grasp {int(gi[i])}, success at step '
          f'{int(first_succ[i])} ({int(first_succ[i])/20:.1f} s), '
          f'{cut + 1} frames -> showcase_rl_traj.npz')


if __name__ == '__main__':
    main()
