"""Fresh-seed rollouts of the terrain generalist; dump the hardest
successes (folds crossed x height change x yaw change) as render npz
files for render_bottle_slope.py (which draws per-episode `knots`).

Usage:
    python -m drag.record_terrain_showcase <ckpt> <cfg> [bank] [n_out]
"""
import matplotlib  # noqa: F401
import math
import sys

import numpy as np
import torch
import yaml

from .drag_env import DragEnvConfig
from .bottle_terrain_env import BottleTerrainEnv
from .bottle_terrain_blind import BottleTerrainBlindEnv
from .bottle_terrain_mem import BottleTerrainMemEnv
from .bottle_terrain_scan import BottleTerrainScanEnv
from .bottle_terrain2_env import BottleTerrain2Env
from .bottle_contact_env import BottleContactEnv
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

import os
SEED, DEV = 123, 'cuda'
N = int(os.environ.get('QLING_REC_N', 512))


def main():
    ckpt, cfg_path = sys.argv[1], sys.argv[2]
    bank = sys.argv[3] if len(sys.argv) > 3 else None
    n_out = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    cfg = yaml.safe_load(open(cfg_path))
    kw = {k: v for k, v in cfg['env'].items()
          if k not in ('kind', 'scenario')}
    if bank:
        kw['terrain_bank'] = bank
    kw.update(n_envs=N, seed=SEED, device=DEV, start_mode='wp0')
    kinds = {'bottle_terrain': BottleTerrainEnv,
             'bottle_terrain_blind': BottleTerrainBlindEnv,
             'bottle_terrain_mem': BottleTerrainMemEnv,
             'bottle_terrain_scan': BottleTerrainScanEnv,
             'bottle_terrain2': BottleTerrain2Env,
             'bottle_contact': BottleContactEnv}
    env = kinds[cfg['env'].get('kind', 'bottle_terrain')](
        DragEnvConfig(**kw))
    agent = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
                  init_log_std=-0.5, squashed_entropy=True).to(DEV)
    agent.load_state_dict(torch.load(ckpt, map_location=DEV))
    agent.eval()

    def vfn(o):
        with torch.no_grad():
            return agent.get_value(o)
    env.set_value_fn(vfn)
    env.gen.manual_seed(SEED)
    obs = env.reset()
    p, R, _, _ = env._frames(env.q)
    c0, hd0 = env._center(p, R)
    dz0, _, _, _ = env._fields(c0[:, 1], hd0)
    L = env.BOTTLE_L
    ax_y = torch.cos(env.goal_phi) * torch.sin(env.goal_yaw)
    gy = env.goal_xy[:, 1] + (L / 2) * ax_y
    dzg, _, _, _ = env._fields(gy, env.goal_yaw)
    ky = torch.tensor(env.bank_knots_y[env.terrain_id.cpu().numpy()],
                      device=DEV, dtype=torch.float32)
    nk = torch.tensor(env.bank_n_knots[env.terrain_id.cpu().numpy()],
                      device=DEV)
    idx = torch.arange(ky.shape[1], device=DEV).unsqueeze(0)
    interior = (idx >= 1) & (idx < (nk - 1).unsqueeze(1))
    lo = torch.minimum(c0[:, 1], gy).unsqueeze(1)
    hi = torch.maximum(c0[:, 1], gy).unsqueeze(1)
    folds = ((ky > lo) & (ky < hi) & interior).sum(dim=1)

    succ = torch.zeros(N, dtype=torch.bool, device=DEV)
    t_succ = torch.full((N,), -1, dtype=torch.long, device=DEV)
    qs = [env.q.clone()]
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            a = agent.actor_mean(obs)
            alive = ~env.done_persistent
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            qs.append(env.q.clone())
            newly = info['success'] & alive & (t_succ < 0)
            t_succ[newly] = t + 1
            succ |= info['success'] & alive
            if env.done_persistent.all():
                break
    qs = torch.stack(qs).cpu()
    dyaw = (torch.remainder(env.goal_yaw - hd0 + math.pi, 2 * math.pi)
            - math.pi).abs()
    hardness = (folds.float() + 10.0 * (dzg - dz0).abs()
                + dyaw / math.pi)
    hardness[~succ] = -1e9
    order = hardness.argsort(descending=True)
    print(f'success {float(succ.float().mean()):.3f}; recording top '
          f'{n_out} hardest successes (distinct terrains)')
    picks, seen_t = [], set()
    for i in order.tolist():
        if hardness[i] < -1e8:
            break
        if int(env.terrain_id[i]) not in seen_t:
            picks.append(i)
            seen_t.add(int(env.terrain_id[i]))
        if len(picks) == n_out:
            break
    for rank, i in enumerate(picks):
        tid = int(env.terrain_id[i])
        n = int(env.bank_n_knots[tid])
        knots = np.stack([env.bank_knots_y[tid][:n],
                          env.bank_knots_z[tid][:n]], axis=1)
        gi = int(env.grasp_idx[i])
        cut = min(int(t_succ[i]) + 40, qs.shape[0] - 1)
        gyaw = env.goal_yaw[i:i + 1]
        gphi = env.goal_phi[i:i + 1]
        if hasattr(env, 'gamma'):
            env._pose_rows = torch.tensor([i], device=DEV)
        Rg = env._pose_R(gyaw, gphi)[0].cpu()
        if hasattr(env, 'gamma'):
            env._pose_rows = None
        axis = Rg[:, 2]
        ox, oy = float(env.goal_xy[i, 0]), float(env.goal_xy[i, 1])
        cy = oy + (L / 2) * float(axis[1])
        cx = ox + (L / 2) * float(axis[0])
        rr = torch.tensor([i], device=DEV)
        if hasattr(env, 'gamma'):
            (dz, _, _, _), _ = env._fields2(
                torch.tensor([cx], device=DEV),
                torch.tensor([cy], device=DEV), gyaw.to(DEV), rows=rr)
            extra = dict(gamma_deg=math.degrees(
                float(env.gamma[tid])))
        else:
            dz, _, _, _ = env._fields(torch.tensor([cy], device=DEV),
                                      gyaw.to(DEV), rows=rr)
            extra = {}
        oz = env._zc_flat + float(dz[0]) - (L / 2) * float(axis[2])
        out = f'drag/runs/terrain_show_{rank}.npz'
        np.savez(out, q=qs[:cut + 1, i].numpy(), theta_deg=45.0,
                 g_p=env.g_p[gi].cpu().numpy(),
                 g_R=env.g_R[gi].cpu().numpy(), jaw=0.038,
                 goal_p=np.array([ox, oy, oz]), goal_R=Rg.numpy(),
                 knots=knots, **extra)
        print(f'  {out}: env {i} terrain #{tid} folds {int(folds[i])} '
              f'dh {float((dzg - dz0)[i])*100:+.1f}cm '
              f'dyaw {math.degrees(float(dyaw[i])):.0f}deg '
              f'@{float(t_succ[i])/20:.1f}s')


if __name__ == '__main__':
    main()
