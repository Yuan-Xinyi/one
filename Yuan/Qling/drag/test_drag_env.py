"""Sanity checks for the Nova2 drag environment.

Run from Yuan/Qling with the `one` conda env:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.test_drag_env

Checks:
  1. chain FK vs WRS ground truth (drag/data/nova2_truth.npz)
  2. Jacobian vs finite differences
  3. constraint holding under a random policy (z / tilt drift)
  4. velocity limits never exceeded; alpha_feas >= 0
  5. reward unit properties (monotone place term, success override)
  6. greedy drag baseline: net progress under a scripted goal-seeking
     direction proposal -- functional proof that planar translation
     lives in ker J_c and the projection executes it.
"""
import math
import os

import numpy as np
import torch

from .drag_env import DragEnvConfig, Nova2DragEnv

DATA = os.path.join(os.path.dirname(__file__), 'data', 'nova2_truth.npz')


def check(name, cond, detail=''):
    status = 'PASS' if cond else 'FAIL'
    print(f'[{status}] {name}  {detail}')
    return bool(cond)


def main():
    torch.manual_seed(0)
    results = []

    # ---- 1. FK vs WRS ------------------------------------------------
    truth = np.load(DATA)
    from .ijrr_root import add_ijrr_path
    add_ijrr_path()
    from Yuan.IJRR.kinematics.batched_chain_kin import BatchedChainKinematics
    from .nova2_spec import NOVA2, GRIPPER_TCP_OFFSET
    kin64 = BatchedChainKinematics(NOVA2, device='cpu',
                                   dtype=torch.float64,
                                   tcp_offset=GRIPPER_TCP_OFFSET)
    q = torch.tensor(truth['q_samples'], dtype=torch.float64)
    p_tcp, R_tcp, J, T_last = kin64.tcp_fk_jac(q)
    flange_p = T_last[:, :3, 3].numpy()
    err_fp = np.abs(flange_p - truth['flange_pos']).max()
    err_fR = np.abs(T_last[:, :3, :3].numpy()
                    - truth['flange_rotmat']).max()
    err_tcp = np.abs(p_tcp.numpy() - truth['tcp_pos']).max()
    results.append(check('FK flange position vs WRS', err_fp < 1e-9,
                         f'max err {err_fp:.2e}'))
    results.append(check('FK flange rotation vs WRS', err_fR < 1e-9,
                         f'max err {err_fR:.2e}'))
    results.append(check('FK TCP (grasp center) vs WRS', err_tcp < 1e-9,
                         f'max err {err_tcp:.2e}'))

    # ---- 2. Jacobian vs finite differences ---------------------------
    q0 = q[:8]
    eps = 1e-7
    p0, R0, J0, _ = kin64.tcp_fk_jac(q0)
    err_v = err_w = 0.0
    for j in range(6):
        dq = torch.zeros_like(q0)
        dq[:, j] = eps
        p1, R1, _, _ = kin64.tcp_fk_jac(q0 + dq)
        v_fd = (p1 - p0) / eps
        err_v = max(err_v, (v_fd - J0[:, :3, j]).abs().max().item())
        dR = (R1 - R0) / eps
        W = dR @ R0.transpose(-1, -2)     # skew(omega)
        w_fd = torch.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], dim=1)
        err_w = max(err_w, (w_fd - J0[:, 3:, j]).abs().max().item())
    results.append(check('Jacobian linear rows vs FD', err_v < 1e-5,
                         f'max err {err_v:.2e}'))
    results.append(check('Jacobian angular rows vs FD', err_w < 1e-5,
                         f'max err {err_w:.2e}'))

    # ---- 3/4. random-policy rollout: drift + velocity limits ---------
    cfg = DragEnvConfig(n_envs=256, device='cpu', seed=1)
    env = Nova2DragEnv(cfg)
    obs = env.reset()
    print(f'start pool size: {env.q0_pool.shape[0]}')
    max_z, max_tilt, max_vel_frac, min_alpha = 0.0, 0.0, 0.0, 1e9
    n_alive_end = 0
    deaths = dict(jl=0, coll=0, ws=0, drift=0)
    for t in range(200):
        a = torch.rand((cfg.n_envs, env.ACT_DIM)) * 2.0 - 1.0
        obs, r, term, trunc, info = env.step(a, auto_reset=False)
        for k, key in (('jl', 'died_jl'), ('coll', 'died_coll'),
                       ('ws', 'died_ws'), ('drift', 'died_drift')):
            deaths[k] += int(info[key].sum())
        alive = ~env.done_persistent
        if alive.any():
            max_z = max(max_z, info['z_drift'][alive].abs().max().item())
            max_tilt = max(max_tilt, info['tilt'][alive].max().item())
            vel_frac = (env.qdot[alive] / env.qd_limit).abs().max().item()
            max_vel_frac = max(max_vel_frac, vel_frac)
            min_alpha = min(min_alpha,
                            info['alpha_feas'][alive].min().item())
        n_alive_end = int(alive.sum())
    print(f'random-policy death causes: {deaths}')
    results.append(check('z drift stays inside eps_z under random policy',
                         max_z < cfg.eps_z, f'max {max_z*1000:.3f} mm'))
    results.append(check('tilt drift stays inside eps_tilt',
                         max_tilt < math.radians(cfg.eps_tilt_deg),
                         f'max {math.degrees(max_tilt):.3f} deg'))
    results.append(check('joint velocity limits never exceeded',
                         max_vel_frac <= 1.0 + 1e-4,
                         f'max |qdot|/limit {max_vel_frac:.4f}'))
    results.append(check('alpha_feas nonnegative', min_alpha >= 0.0,
                         f'min {min_alpha:.4f}'))
    print(f'random policy: {n_alive_end}/{cfg.n_envs} alive after 200 steps')

    # ---- 5. reward unit properties -----------------------------------
    B = env.cfg.n_envs
    env.goal_xy = torch.zeros((B, 2))
    d_vals = torch.linspace(0.0, 1.0, B)
    obj_xy = torch.stack([d_vals, torch.zeros(B)], dim=1)
    qdot = torch.zeros((B, 6))
    rew, ri = env._reward_info(obj_xy, qdot)
    mono = (rew[1:] <= rew[:-1] + 1e-9).all()
    results.append(check('place reward monotone in goal distance', mono))
    results.append(check('success override = success_reward (normalized 1)',
                         abs(rew[0].item() - 1.0) < 1e-6,
                         f'r(d=0,static)={rew[0].item():.4f}'))
    qdot_fast = torch.ones((B, 6)) * env.qd_limit
    rew_f, ri_f = env._reward_info(obj_xy, qdot_fast)
    results.append(check('moving fast at goal is not success',
                         not ri_f['success'][0].item()))

    # ---- 6. greedy drag baseline -------------------------------------
    cfg = DragEnvConfig(n_envs=256, device='cpu', seed=2)
    env = Nova2DragEnv(cfg)
    obs = env.reset()
    L0 = env.L0.clone()
    d_start = (env.goal_xy - env.start_xy).norm(dim=1)
    gdeaths = dict(jl=0, coll=0, ws=0, drift=0)
    for t in range(cfg.max_steps):
        p, R, J, z_g = env._frames(env.q)
        to_goal = env.goal_xy - p[:, :2]
        u_goal = to_goal / to_goal.norm(dim=1, keepdim=True).clamp_min(1e-6)
        twist = torch.zeros((cfg.n_envs, 6))
        twist[:, :2] = u_goal                 # translate toward goal
        JJt = J @ J.transpose(-1, -2) + 1e-6 * torch.eye(6)
        qdot_des = (J.transpose(-1, -2)
                    @ torch.linalg.solve(JJt, twist.unsqueeze(-1))
                    ).squeeze(-1)
        nrm = qdot_des.norm(dim=1, keepdim=True).clamp_min(1e-6)
        a = torch.cat([qdot_des / nrm,
                       torch.ones(cfg.n_envs, 1)], dim=1)
        obs, r, term, trunc, info = env.step(a, auto_reset=False)
        for k, key in (('jl', 'died_jl'), ('coll', 'died_coll'),
                       ('ws', 'died_ws'), ('drift', 'died_drift')):
            gdeaths[k] += int(info[key].sum())
        if env.done_persistent.all():
            break
    print(f'greedy death causes: {gdeaths}')
    p, _, _, _ = env._frames(env.q)
    d_end = (env.goal_xy - p[:, :2]).norm(dim=1)
    progress = ((d_start - d_end) / L0).clamp(min=-1.0)
    placed = (d_end <= cfg.goal_eps).float().mean().item()
    print(f'greedy baseline: mean progress {progress.mean():.3f}, '
          f'median {progress.median():.3f}, placed {placed*100:.1f}%, '
          f'terminated {int(env.done_persistent.sum())}/{cfg.n_envs} '
          f'(steps run {t+1})')
    results.append(check('greedy makes substantial mean progress',
                         progress.mean().item() > 0.3,
                         f'{progress.mean():.3f}'))

    n_fail = len(results) - sum(results)
    print(f'\n{sum(results)}/{len(results)} checks passed'
          + (f', {n_fail} FAILED' if n_fail else ''))
    return n_fail


if __name__ == '__main__':
    raise SystemExit(main())
