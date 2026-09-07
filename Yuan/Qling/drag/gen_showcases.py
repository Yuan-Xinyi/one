"""Select and record several impressive showcase episodes of the 30M
policy, one npz per criterion, ready for render_showcase.py.

Criteria:
  conquered  solved by 30M but failed by 5M, smallest goal radius
             (the inner-region endgame the extra training bought)
  yaw        largest J6 span among successes (object-rotation management)
  detour     largest executed-path / straight-line ratio (L0 >= 0.3)
  longdrag   longest start-goal distance among successes where greedy
             fails by collision

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.gen_showcases \
        drag/runs/v0_30M/agent.pt
"""
import matplotlib  # noqa: F401
import sys

import numpy as np
import torch

from .drag_env import DragEnvConfig, Nova2DragEnv
from .eval_final import greedy_act, rollout
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

SEED = 42
N = 512


def main():
    env = Nova2DragEnv(DragEnvConfig(n_envs=N, seed=SEED, device='cpu'))
    agent = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
                  init_log_std=-0.5, squashed_entropy=True)
    agent.load_state_dict(torch.load(sys.argv[1], map_location='cpu'))
    agent.eval()

    _, placed_g, _, _ = rollout(env, greedy_act)

    # recorded deterministic rollout
    env.gen.manual_seed(SEED)
    obs = env.reset()
    goal, L0 = env.goal_xy.clone(), env.L0.clone()
    qs = [env.q.clone()]
    success_step = torch.full((N,), -1, dtype=torch.long)
    end_step = torch.full((N,), 0, dtype=torch.long)
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            obs, r, term, trunc, info = env.step(agent.actor_mean(obs),
                                                 auto_reset=False)
            qs.append(env.q.clone())
            newly = info['success'] & (success_step < 0)
            success_step[newly] = t + 1
            end_step[~env.done_persistent] = t + 1
            if env.done_persistent.all():
                break
    qs = torch.stack(qs)                              # (T+1, N, 6)
    success = success_step > 0

    # per-task motion metrics
    ps = []
    for t in range(qs.shape[0]):
        p, _, _, _ = env._frames(qs[t])
        ps.append(p[:, :2])
    ps = torch.stack(ps)                              # (T+1, N, 2)
    path_len = (ps[1:] - ps[:-1]).norm(dim=-1).sum(0)
    detour = path_len / L0
    yaw_span = (qs[:, :, 5].max(0).values - qs[:, :, 5].min(0).values)
    goal_r = goal.norm(dim=1)

    det5 = torch.as_tensor(
        np.load('drag/runs/v0_5M/ceiling_probe.npz')['succ_det'])

    picks = {}
    conq = success & ~det5
    if conq.any():
        picks['conquered'] = int(goal_r.masked_fill(~conq, 1e9).argmin())
    picks['yaw'] = int(yaw_span.masked_fill(~success, -1e9).argmax())
    picks['detour'] = int(
        detour.masked_fill(~success | (L0 < 0.3), -1e9).argmax())
    lng = success & ~placed_g
    picks['longdrag'] = int(L0.masked_fill(~lng, -1e9).argmax())

    for name, i in picks.items():
        cut = int(success_step[i] + 40 if success[i] else end_step[i])
        cut = min(cut, qs.shape[0] - 1)
        tfs, tcp = [], []
        for t in range(cut + 1):
            tfs.append(env.kin.link_transforms(qs[t, i:i + 1])[0].numpy())
            p, _, _, _ = env._frames(qs[t, i:i + 1])
            tcp.append(p[0].numpy())
        out = f'drag/runs/v0_30M/showcase_{name}.npz'
        np.savez(out, link_tfs=np.stack(tfs), tcp=np.stack(tcp),
                 goal=goal[i].numpy(), start=ps[0, i].numpy(),
                 z_ref=float(env.z_ref[i]),
                 success_step=int(success_step[i]))
        print(f'{name:>10s}: task {i:>3d}  L0={L0[i]:.3f}  '
              f'goal_r={goal_r[i]:.3f}  detour={detour[i]:.2f}  '
              f'yaw_span={yaw_span[i]:.2f}  frames={cut + 1}  -> {out}')


if __name__ == '__main__':
    main()
