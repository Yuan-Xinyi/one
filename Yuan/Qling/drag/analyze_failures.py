"""Failure autopsy + ceiling probes for the current drag policy.

Three questions about the ~8% of eval tasks the deterministic policy
does not solve:
  1. WHAT kills them (death cause, geometry, how close they get)?
  2. Does BEST-OF-K stochastic retry solve them (policy-distribution
     ceiling vs deterministic-rollout performance)?
  3. Does a goal configuration even EXIST (5-dim Newton projection of
     many seeds onto "object at goal, flat, at height"; if no seed from
     any yaw / any pool branch converges collision-free, the task is
     almost certainly infeasible from ANY approach and belongs to the
     ceiling, not to the method's shortfall). Connectivity from the
     start leaf is NOT certified -- stated as such.

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.analyze_failures \
        drag/runs/v0_5M/agent.pt
"""
import matplotlib  # noqa: F401
import math
import sys

import torch

from .drag_env import DragEnvConfig, Nova2DragEnv
from .eval_final import policy_act, rollout
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402
from Yuan.IJRR.env.env import damped_pinv    # noqa: E402


SEED = 42
N = 512
K_RETRY = 16


def stochastic_act(agent):
    def f(env, obs):
        with torch.no_grad():
            z, *_ = agent.get_action_and_value(obs)
        return torch.tanh(z)
    return f


def goal_pose_exists(env, goal_xy, z_ref, seeds, iters=40):
    """Try to Newton-project seed configs onto the 5-dim constraint
    {object at goal xy, z = z_ref, no tilt}; returns True if any seed
    converges to a collision-free, in-limits configuration."""
    B = seeds.shape[0]
    tgt = torch.tensor([goal_xy[0], goal_xy[1], z_ref])
    z_down = torch.tensor([0.0, 0.0, -1.0]).expand(B, 3)
    q = seeds.clone()
    for _ in range(iters):
        p, R, J, z_g = env._frames(q)
        e_p = tgt.unsqueeze(0) - p
        e_rot = torch.cross(z_g, z_down, dim=1)
        res = torch.cat([e_p, e_rot[:, :2]], dim=1)          # (B, 5)
        J_c = J[:, [0, 1, 2, 3, 4], :]
        JJt = J_c @ J_c.transpose(-1, -2) + 1e-6 * torch.eye(5)
        dq = (J_c.transpose(-1, -2)
              @ torch.linalg.solve(JJt, res.unsqueeze(-1))).squeeze(-1)
        q = q + dq.clamp(-0.2, 0.2)
    p, R, J, z_g = env._frames(q)
    ok = ((p[:, :2] - tgt[:2]).norm(dim=1) < 2e-3)
    ok &= (p[:, 2] - tgt[2]).abs() < 2e-3
    ok &= (-z_g[:, 2]) > math.cos(math.radians(0.5))
    ok &= ((q > env.lmt_lo) & (q < env.lmt_up)).all(dim=1)
    if not ok.any():
        return False
    return bool((env._collision_margin(q[ok]) > 0.0).any())


def main():
    env = Nova2DragEnv(DragEnvConfig(n_envs=N, seed=SEED, device='cpu'))
    agent = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
                  init_log_std=-0.5, squashed_entropy=True)
    agent.load_state_dict(torch.load(sys.argv[1], map_location="cpu"))
    agent.eval()

    # --- deterministic rollout with per-task forensics -----------------
    env.gen.manual_seed(SEED)
    obs = env.reset()
    L0 = env.L0.clone()
    goal = env.goal_xy.clone()
    start = env.start_xy.clone()
    z_ref = env.z_ref.clone()
    success = torch.zeros(N, dtype=torch.bool)
    cause = torch.zeros(N, dtype=torch.long)       # 0 alive,1 jl,2 coll,3 ws
    min_d = torch.full((N,), 1e9)
    final_q = env.q.clone()
    with torch.no_grad():
        for _ in range(env.cfg.max_steps):
            act = agent.actor_mean(obs)
            obs, r, term, trunc, info = env.step(act, auto_reset=False)
            success |= info['success'] & ~env.done_persistent
            for code, key in ((1, 'died_jl'), (2, 'died_coll'),
                              (3, 'died_ws')):
                cause[info[key]] = code
            alive = ~env.done_persistent
            min_d = torch.minimum(min_d, info['d_goal'])
            final_q[alive] = env.q[alive]
            if env.done_persistent.all():
                break
    fail = ~success
    nf = int(fail.sum())
    print(f'deterministic: success {int(success.sum())}/{N}, fail {nf}')
    for code, name in ((0, 'alive@truncation'), (1, 'joint-limit'),
                       (2, 'collision'), (3, 'workspace')):
        m = fail & (cause == code)
        if m.any():
            print(f'  fail cause {name:>16s}: {int(m.sum()):>3d}  '
                  f'closest-approach d: mean {min_d[m].mean():.3f} '
                  f'max {min_d[m].max():.3f}')
    gr = goal.norm(dim=1)
    print(f'  goal radius: fail mean {gr[fail].mean():.3f} '
          f'vs success mean {gr[success].mean():.3f}')
    print(f'  start-goal dist: fail mean {L0[fail].mean():.3f} '
          f'vs success {L0[success].mean():.3f}')

    # --- best-of-K stochastic retry ------------------------------------
    solved_any = success.clone()
    for k in range(K_RETRY):
        _, _, succ_k, _ = rollout(env, stochastic_act(agent))
        solved_any |= succ_k
        print(f'  best-of-{k + 1}: {int(solved_any.sum())}/{N}', end='\r')
    print()
    hard_fail = ~solved_any
    print(f'best-of-{K_RETRY}: success {int(solved_any.sum())}/{N} '
          f'(+{int(solved_any.sum()) - int(success.sum())} over '
          f'deterministic), never solved: {int(hard_fail.sum())}')

    # --- goal-pose existence on never-solved tasks ---------------------
    pool = env.q0_pool
    pool_p, _, _, _ = env._frames(pool)
    n_exist = 0
    infeasible = []
    for i in hard_fail.nonzero().squeeze(1).tolist():
        near = (pool_p[:, :2] - goal[i]).norm(dim=1).argsort()[:24]
        seeds = torch.cat([final_q[i:i + 1], pool[near]], dim=0)
        if goal_pose_exists(env, goal[i], float(z_ref[i]), seeds):
            n_exist += 1
        else:
            infeasible.append(i)
    print(f'never-solved tasks with an EXISTING goal configuration: '
          f'{n_exist}/{int(hard_fail.sum())}')
    print(f'no goal configuration found (likely infeasible): '
          f'{len(infeasible)}  -> ceiling estimate '
          f'{(N - len(infeasible)) / N * 100:.1f}% '
          f'(connectivity not certified)')
    if infeasible:
        for i in infeasible[:8]:
            print(f'    task {i}: goal r={gr[i]:.3f} '
                  f'goal={goal[i].tolist()}')


if __name__ == '__main__':
    main()
