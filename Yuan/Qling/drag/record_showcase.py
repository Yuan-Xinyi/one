"""Pick a showcase episode (policy succeeds, greedy fails) and record the
full link-pose trajectory for offline rendering with the `one` viewer.

Saves drag/runs/v0_5M/showcase_traj.npz:
    link_tfs (T, 7, 4, 4)  world transforms of base + links 1..6
    tcp      (T, 3)        grasp center
    goal     (2,), start   (2,), z_ref  float
    success_step           first step where success held

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.record_showcase \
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


OUT = 'drag/runs/v0_5M/showcase_traj.npz'
SEED = 42
N = 256


def main():
    env = Nova2DragEnv(DragEnvConfig(n_envs=N, seed=SEED, device='cpu'))
    agent = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
                  init_log_std=-0.5, squashed_entropy=True)
    agent.load_state_dict(torch.load(sys.argv[1], map_location="cpu"))
    agent.eval()

    # identify showcase candidates on the shared task set
    _, placed_p, succ_p, _ = rollout(env, policy_act(agent))
    _, placed_g, _, _ = rollout(env, greedy_act)
    cand = (succ_p & ~placed_g).nonzero().squeeze(1)
    print(f'candidates (policy success, greedy not placed): {len(cand)}')

    # re-run the policy rollout, recording the chosen env's trajectory
    env.gen.manual_seed(SEED)
    obs = env.reset()
    # choose the candidate with the longest start-goal distance (most
    # interesting drag)
    idx = cand[env.L0[cand].argmax()].item()
    print(f'showcase env {idx}: L0={env.L0[idx]:.3f} m, '
          f'start={env.start_xy[idx].tolist()}, '
          f'goal={env.goal_xy[idx].tolist()}')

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
                break   # keep ~2 s of settled tail, then cut

    np.savez(OUT,
             link_tfs=np.stack(link_tfs), tcp=np.stack(tcp),
             goal=env.goal_xy[idx].numpy(), start=env.start_xy[idx].numpy(),
             z_ref=float(env.z_ref[idx]), success_step=success_step)
    print(f'wrote {OUT}: {len(tcp)} frames, success at step {success_step}')


if __name__ == '__main__':
    main()
