"""Record two showcase episodes of the regrasp policy for rendering:
  switch  -- a successful episode that performs the grasp switch
  single  -- a successful single-grasp episode (the off-plan solution
             the waypoint feasibility study deemed impossible)

Saves render_container-format npzs with per-frame grasp params.

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.record_regrasp_showcases \
        drag/runs/rg45_8k_v2/agent.pt drag/config_regrasp_45.yaml \
        drag/runs/rg45_8k_v2
"""
import matplotlib  # noqa: F401
import json
import sys

import numpy as np
import torch
import yaml

from .drag_env import DragEnvConfig
from .regrasp_env import RegraspContainerEnv
from .container_scenario import ContainerScenario
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

N = 512
SEED = 23


def main():
    ckpt, cfg_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg = yaml.safe_load(open(cfg_path))
    sc_kwargs = cfg['env']['scenario']
    sc = ContainerScenario(**sc_kwargs)
    env = RegraspContainerEnv(
        DragEnvConfig(n_envs=N, seed=SEED, device='cpu',
                      max_steps=cfg['env']['max_steps'],
                      margin_speed_scale=0.03, start_mode='wp0'),
        scenario=sc)
    agent = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
                  init_log_std=-0.5, squashed_entropy=True)
    agent.load_state_dict(torch.load(ckpt, map_location='cpu'))
    agent.eval()

    env.gen.manual_seed(SEED)
    obs = env.reset()
    qs = [env.q.clone()]
    gis = [env.grasp_idx.clone()]
    first_succ = torch.full((N,), -1, dtype=torch.long)
    switched = torch.zeros(N, dtype=torch.bool)
    path_len = torch.zeros(N)
    prev_c = None
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            obs, r, term, trunc, info = env.step(agent.actor_mean(obs),
                                                 auto_reset=False)
            qs.append(env.q.clone())
            gis.append(env.grasp_idx.clone())
            switched |= info['switched']
            newly = info['success'] & (first_succ < 0) \
                & ~env.done_persistent
            first_succ[newly] = t + 1
            p, R, _, _ = env._frames(env.q)
            c, th = env._container_pose_idx(p, R, env.grasp_idx)
            if prev_c is not None:
                alive = ~env.done_persistent
                path_len[alive] += (c - prev_c).norm(dim=1)[alive]
            prev_c = c
            if env.done_persistent.all():
                break
    qs = torch.stack(qs)          # (T+1, N, 6)
    gis = torch.stack(gis)        # (T+1, N)
    succ = first_succ > 0

    picks = {}
    sw = (succ & switched).nonzero().squeeze(1)
    ts = first_succ[sw].float()
    picks['switch'] = int(sw[ts.argsort()[len(sw) // 2]])
    sg = (succ & ~switched).nonzero().squeeze(1)
    if len(sg):
        picks['single'] = int(sg[path_len[sg].argmax()])
    else:
        print('no single-grasp successes from true starts '
              '(consistent with the strict feasibility verdict)')

    for name, i in picks.items():
        cut = min(int(first_succ[i]) + 50, qs.shape[0] - 1)
        gi_t = gis[:cut + 1, i]
        np.savez(f'{out_dir}/showcase_{name}.npz',
                 q=qs[:cut + 1, i].numpy(), dense=1,
                 grasp_pt_t=env.g_pt[gi_t].numpy(),
                 grasp_yaw_t=env.g_yaw[gi_t].numpy(),
                 sc_json=json.dumps(sc_kwargs))
        sw_step = int((gi_t[1:] > gi_t[:-1]).nonzero().squeeze(1)[0]) \
            if name == 'switch' else -1
        print(f'{name}: env {i}, success@{int(first_succ[i])} '
              f'({int(first_succ[i]) / 20:.1f} s), path {path_len[i]:.2f} m'
              + (f', switch@{sw_step}' if sw_step >= 0 else ''))


if __name__ == '__main__':
    main()
