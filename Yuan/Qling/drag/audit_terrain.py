"""Final eval + physics audit for the generalist terrain policy.

Same five standing checks as audit_slope, with terrain-bank dispatch:
penetration is measured against each env's OWN bank profile, and the
breakdown is by terrain difficulty (folds crossed between start and
goal, height change) instead of the flat/slope quadrants.

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.audit_terrain \
        <ckpt.pt> <config.yaml> [n_envs seed bank_override.npz]
"""
import matplotlib  # noqa: F401
import math
import sys

import numpy as np
import torch
import yaml

from .drag_env import DragEnvConfig
from .bottle_terrain_env import BottleTerrainEnv
from .bottle_terrain_fixeda import BottleTerrainFixedAEnv
from .bottle_terrain_blind import BottleTerrainBlindEnv
from .bottle_terrain_mem import BottleTerrainMemEnv
from .bottle_terrain_scan import BottleTerrainScanEnv
from .bottle_terrain2_env import BottleTerrain2Env
from .bottle_contact_env import BottleContactEnv
from .bottle_terrain2_g5 import BottleTerrain2G5Env
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402


def main():
    ckpt, cfg_path = sys.argv[1], sys.argv[2]
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 512
    SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 91
    DEV = 'cuda'
    cfg = yaml.safe_load(open(cfg_path))
    kw = {k: v for k, v in cfg['env'].items()
          if k not in ('kind', 'scenario')}
    kw.update(n_envs=N, seed=SEED, device=DEV, start_mode='wp0')
    if len(sys.argv) > 5:
        kw['terrain_bank'] = sys.argv[5]
        if kw.get('contact_bank'):
            # keep the contact tables paired with the terrain bank
            kw['contact_bank'] = sys.argv[5].replace('bank_',
                                                     'contact_')
    kinds = {'bottle_terrain': BottleTerrainEnv,
             'bottle_terrain_fixeda': BottleTerrainFixedAEnv,
             'bottle_terrain_blind': BottleTerrainBlindEnv,
             'bottle_terrain_mem': BottleTerrainMemEnv,
             'bottle_terrain_scan': BottleTerrainScanEnv,
             'bottle_terrain2': BottleTerrain2Env,
             'bottle_contact': BottleContactEnv,
             'bottle_terrain2_g5': BottleTerrain2G5Env}
    env = kinds[cfg['env'].get('kind', 'bottle_terrain')](
        DragEnvConfig(**kw))
    print(f'bank {kw["terrain_bank"]}  T={env.tab_dz.shape[0]}')

    def surf_at(yv, xv=None):
        tid = env.terrain_id
        if hasattr(env, 'gamma') and xv is not None:
            sg, cg = env._axes_of(env.gamma)
            yv = env._u_of(xv, yv, sg.unsqueeze(1), cg.unsqueeze(1))
        y = yv.clamp(float(env.prof_y[0]), float(env.prof_y[-1]))
        i = torch.bucketize(y, env.prof_y).clamp(1, len(env.prof_y) - 1)
        w = (y - env.prof_y[i - 1]) / (env.prof_y[i] - env.prof_y[i - 1])
        hz = env.prof_z[tid]
        return hz.gather(1, i - 1) * (1 - w) + hz.gather(1, i) * w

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
    R_, L_ = env.BOTTLE_R, env.BOTTLE_L
    corners = torch.tensor([[sx, sy, sz] for sx in (-R_, R_)
                            for sy in (-R_, R_) for sz in (0.0, L_)],
                           device=DEV)
    p, R, _, _ = env._frames(env.q)
    c0, ps0 = env._center(p, R)
    ax_y = torch.cos(env.goal_phi) * torch.sin(env.goal_yaw)
    ax_x = torch.cos(env.goal_phi) * torch.cos(env.goal_yaw)
    gy = env.goal_xy[:, 1] + (L_ / 2) * ax_y
    gx = env.goal_xy[:, 0] + (L_ / 2) * ax_x
    if isinstance(env, BottleTerrain2Env):
        sg0, cg0 = env._axes_of(env.gamma)
        u0 = env._u_of(c0[:, 0], c0[:, 1], sg0, cg0)
        ug = env._u_of(gx, gy, sg0, cg0)
        (dz0, _, _, _), _ = env._fields2(c0[:, 0], c0[:, 1], ps0)
        (dzg, _, _, _), _ = env._fields2(gx, gy, env.goal_yaw)
    else:
        u0, ug = c0[:, 1], gy
        dz0, _, _, _ = env._fields(c0[:, 1], ps0)
        dzg, _, _, _ = env._fields(gy, env.goal_yaw)
    dh = (dzg - dz0).abs()
    # folds crossed: count bank knots strictly between start/goal
    # SLOPE-DIRECTION coordinates
    ky = torch.tensor(env.bank_knots_y[env.terrain_id.cpu().numpy()],
                      device=DEV, dtype=torch.float32)
    nk = torch.tensor(env.bank_n_knots[env.terrain_id.cpu().numpy()],
                      device=DEV)
    idx = torch.arange(ky.shape[1], device=DEV).unsqueeze(0)
    interior = (idx >= 1) & (idx < (nk - 1).unsqueeze(1))
    lo = torch.minimum(u0, ug).unsqueeze(1)
    hi = torch.maximum(u0, ug).unsqueeze(1)
    folds = ((ky > lo) & (ky < hi) & interior).sum(dim=1)

    succ = torch.zeros(N, dtype=torch.bool, device=DEV)
    pen_all, roll_all, qd_viol, dq_max, marg_min = [], [], 0, 0.0, 1.0
    pen_worst = {}                       # terrain -> worst frame pen
    hov_all = []                         # two-sided: min corner
    #                                      clearance ABOVE the surface
    #                                      (levitation, the descent-side
    #                                      violation penetration misses)
    q_prev = env.q.clone()
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            a = agent.actor_mean(obs)
            alive = ~env.done_persistent
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            succ |= info['success'] & alive
            if alive.any():
                pp, RR, _, _ = env._frames(env.q)
                Rg = env.g_R[env.grasp_idx]
                R_obj = RR @ Rg.transpose(-1, -2)
                p_obj = pp - (R_obj @ env.g_p[env.grasp_idx]
                              .unsqueeze(-1)).squeeze(-1)
                cw = (torch.einsum('bij,cj->bci', R_obj, corners)
                      + p_obj.unsqueeze(1))
                surf = surf_at(cw[..., 1], cw[..., 0])
                clear = (cw[..., 2] - surf).amin(dim=1)
                pen = -clear
                pen_all += pen[alive].tolist()
                hov_all += clear.clamp(min=0)[alive].tolist()
                for i in (pen > 0.002).nonzero().squeeze(1).tolist():
                    if alive[i]:
                        t_i = int(env.terrain_id[i])
                        pen_worst[t_i] = max(pen_worst.get(t_i, 0.0),
                                             float(pen[i]))
                cc, ps = env._center(pp, RR)
                u_b = R_obj[:, :, 1]
                if isinstance(env, BottleContactEnv):
                    # pitch is a free DOF here: the family violation
                    # is roll alone
                    roll = u_b[:, 0].abs()
                elif isinstance(env, BottleTerrain2Env):
                    (_, phi, _, _), (sg, cg) = env._fields2(
                        cc[:, 0], cc[:, 1], ps)
                    n = env._normal(phi, sg, cg)
                    roll = torch.cross(u_b, n, dim=1).norm(dim=1)
                else:
                    _, phi, _, _ = env._fields(cc[:, 1], ps)
                    n = torch.stack([torch.zeros_like(phi),
                                     -torch.sin(phi),
                                     torch.cos(phi)], dim=1)
                    roll = torch.cross(u_b, n, dim=1).norm(dim=1)
                roll_all += roll[alive].tolist()
                qd_viol += int(((env.qdot.abs() > env.qd_limit * 1.001)
                                .any(dim=1) & alive).sum())
                dq = (env.q - q_prev).abs().amax(dim=1)
                dq_max = max(dq_max, float(dq[alive].max()))
                marg_min = min(marg_min,
                               float(env._coll_margin[alive].min()))
            q_prev = env.q.clone()
            if env.done_persistent.all():
                break
    pen_all = np.array(pen_all)
    roll_all = np.degrees(np.arcsin(np.clip(np.array(roll_all), 0, 1)))
    pp, RR, _, _ = env._frames(env.q)
    Rg = env.g_R[env.grasp_idx]
    R_obj = RR @ Rg.transpose(-1, -2)
    p_obj = pp - (R_obj @ env.g_p[env.grasp_idx].unsqueeze(-1)).squeeze(-1)
    hd = torch.atan2(R_obj[:, 1, 2], R_obj[:, 0, 2])
    d_end = (p_obj[:, :2] - env.goal_xy).norm(dim=1)
    y_end = (torch.remainder(hd - env.goal_yaw + math.pi, 2 * math.pi)
             - math.pi).abs()

    print(f'success {float(succ.float().mean()):.4f} '
          f'({int(succ.sum())}/{N})')
    for nm, m in (('0 folds', folds == 0), ('1 fold ', folds == 1),
                  ('2 folds', folds == 2), ('3+     ', folds >= 3)):
        if m.any():
            print(f'  {nm}: n {int(m.sum()):>3d} succ '
                  f'{float(succ[m].float().mean()):.3f}')
    for nm, m in (('dh<2cm ', dh < 0.02), ('2-6cm  ', (dh >= 0.02) & (dh < 0.06)),
                  ('>=6cm  ', dh >= 0.06)):
        if m.any():
            print(f'  {nm}: n {int(m.sum()):>3d} succ '
                  f'{float(succ[m].float().mean()):.3f}')
    per_t = {}
    for i in range(N):
        per_t.setdefault(int(env.terrain_id[i]), []).append(bool(succ[i]))
    worst = sorted(((np.mean(v), t, len(v)) for t, v in per_t.items()))[:5]
    print('  worst terrains: '
          + '  '.join(f'#{t} {s:.2f}(n{n})' for s, t, n in worst))
    print(f'[1] penetration: max {pen_all.max()*1000:.2f}mm  '
          f'p99 {np.percentile(pen_all, 99)*1000:.3f}mm  '
          f'med {np.median(pen_all)*1000:.4f}mm')
    if pen_worst:
        top = sorted(pen_worst.items(), key=lambda x: -x[1])[:5]
        print('    >2mm frames on terrains: '
              + '  '.join(f'#{t} {v*1000:.1f}mm' for t, v in top))
    hov_all = np.array(hov_all)
    print(f'[1b] levitation (corner gap above surface): max '
          f'{hov_all.max()*1000:.2f}mm  '
          f'p99 {np.percentile(hov_all, 99)*1000:.3f}mm  '
          f'med {np.median(hov_all)*1000:.4f}mm')
    print(f'[2] body-attitude dev: max {roll_all.max():.2f}deg  '
          f'p99 {np.percentile(roll_all, 99):.3f}deg')
    if succ.any():
        print(f'[3] final precision (successes): pos med '
              f'{float(d_end[succ].median())*1000:.1f}mm '
              f'p90 {float(d_end[succ].quantile(0.9))*1000:.1f}mm '
              f'| yaw med '
              f'{math.degrees(float(y_end[succ].median())):.2f}deg '
              f'p90 {math.degrees(float(y_end[succ].quantile(0.9))):.2f}deg '
              f'(tol {env.cfg.goal_eps*1000:.0f}mm/'
              f'{math.degrees(env.yaw_tol):.0f}deg)')
    print(f'[4] qdot-limit violations: {qd_viol} frames  '
          f'max per-step joint jump {math.degrees(dq_max):.2f}deg')
    print(f'[5] min collision margin over run: {marg_min*1000:.2f}mm')


if __name__ == '__main__':
    main()
