"""Final evaluation + failure-composition autopsy for a regrasp policy.

Answers, on wp0 (true-start) tasks:
  1. success rate, and the success x switched cross-table
  2. commit rate of release presses (vs the 5.9% pre-fix baseline)
  3. failure composition: death cause / stall phase / final yaw error /
     final distance-to-switch-window
  4. d_win at the moments release is pressed (is the policy pressing
     inside the window now?)

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.autopsy_regrasp \
        drag/runs/rg45_8k_v2/agent.pt drag/config_regrasp_45.yaml
"""
import matplotlib  # noqa: F401
import math
import sys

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
    ckpt, cfg_path = sys.argv[1], sys.argv[2]
    cfg = yaml.safe_load(open(cfg_path))
    sc = ContainerScenario(**cfg['env']['scenario'])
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
    succ = torch.zeros(N, dtype=torch.bool)
    switched = torch.zeros(N, dtype=torch.bool)
    presses = commits = 0
    dwin_at_press = []
    cause = torch.zeros(N, dtype=torch.long)   # 0 stall, 1 jl, 2 coll, 3 ws
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            a = agent.actor_mean(obs)
            press = (a[:, 7] > 0) & ~env.done_persistent \
                & (env.grasp_idx < env.n_grasps - 1)
            dwin_at_press.append(obs[press, -1])
            presses += int(press.sum())
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            commits += int(info['switched'].sum())
            switched |= info['switched']
            succ |= info['success'] & ~env.done_persistent
            for code, key in ((1, 'died_jl'), (2, 'died_coll'),
                              (3, 'died_ws')):
                cause[info[key]] = code
            if env.done_persistent.all():
                break
    dwin_at_press = torch.cat(dwin_at_press)

    print(f'success: {succ.float().mean():.3f}   '
          f'switched-ever: {switched.float().mean():.3f}   '
          f'commit rate: {commits}/{presses} = {commits / max(presses, 1):.3f}')
    for s in (True, False):
        for w in (True, False):
            m = (succ == s) & (switched == w)
            print(f'  succ={int(s)} switched={int(w)}: {int(m.sum()):>4d}'
                  f'  ({m.float().mean():.3f})')
    fail = ~succ
    p, R, _, _ = env._frames(env.q)
    c, th = env._container_pose_idx(p, R, env.grasp_idx)
    yaw_err = ((th - env.goal_yaw + math.pi).remainder(2 * math.pi)
               - math.pi).abs()
    d_pos = (c - env.goal_xy).norm(dim=1)
    print(f'failures ({int(fail.sum())}):')
    for code, name in ((0, 'stall@truncation'), (1, 'joint-limit'),
                       (2, 'collision'), (3, 'workspace')):
        m = fail & (cause == code)
        if m.any():
            ph = torch.bincount(env.grasp_idx[m],
                                minlength=env.n_grasps).tolist()
            print(f'  {name:>16s}: {int(m.sum()):>4d}  phase {ph}  '
                  f'|yaw_err| med {math.degrees(float(yaw_err[m].median())):.0f}deg  '
                  f'd_pos med {float(d_pos[m].median()):.3f}')
    print(f'd_win when pressing release: med {dwin_at_press.median():.3f}  '
          f'p10 {dwin_at_press.quantile(0.1):.3f}  '
          f'(0 = inside window, 1 = >=0.3 away)')


if __name__ == '__main__':
    main()
