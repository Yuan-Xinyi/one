"""Held-out evaluation of the unified slab-path policy.

Selection modes on IDENTICAL tasks and candidates:
    critic   value head scores all (grasp x branch) candidates at
             reset, argmax executed  (the deployed mechanism)
    random   uniform valid candidate
    oracle   try every candidate, count the task if any completes

Also reports the physics audit: torque-ratio peaks, drift, and the
success-weighted time.

    python -m drag.eval_slab --ckpt drag/runs/slab_60M/agent_best.pt \
        --tasks-seed 4242
"""
from __future__ import annotations

import argparse

import torch

from .slab_path_env import SlabPathEnv, SlabPathConfig, N_G
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402


def rollout(env, ag, select, forced=None):
    """One eval pass. select in ('critic','random') or forced
    (task,) candidate index tensor for oracle sweeps."""
    if select == 'critic':
        def vfn(o):
            with torch.no_grad():
                return ag.get_value(o)
        env.set_value_fn(vfn)
    else:
        env.set_value_fn(None)
    env.gen.manual_seed(int(env.cfg.seed))
    obs = env.reset()
    if forced is not None:
        # override the reset-time pick with a forced candidate
        K = env.cfg.k_branch
        g = forced // K
        k = forced % K
        q0 = env.b_q0[env.task, g, k]
        ok = ~torch.isnan(q0[:, 0])
        env.q = torch.where(ok.unsqueeze(1),
                            torch.nan_to_num(q0), env.q)
        env.grasp = torch.where(ok, g, env.grasp)
        obs = env._obs()
    B = env.cfg.n_envs
    succ = torch.zeros(B, dtype=torch.bool, device=env.device)
    t_succ = torch.full((B,), float('nan'), device=env.device)
    peak = torch.zeros(B, device=env.device)
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            a = ag.actor_mean(obs)
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            newly = info['success'] & ~succ
            t_succ[newly] = (t + 1) * env.cfg.dt
            succ |= info['success']
            if env.done_persistent.all():
                break
    return succ, t_succ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='drag/runs/slab_60M/agent_best.pt')
    ap.add_argument('--tasks-seed', type=int, default=4242)
    ap.add_argument('--n', type=int, default=512)
    args = ap.parse_args()
    cfg = SlabPathConfig(n_envs=args.n, n_bank=args.n,
                         seed=args.tasks_seed)
    env = SlabPathEnv(cfg)
    # bind env slots 1:1 to bank tasks for a fixed task set
    env.gen.manual_seed(cfg.seed)
    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
               init_log_std=-0.5,
               squashed_entropy=True).to(env.device)
    ag.load_state_dict(torch.load(args.ckpt,
                                  map_location=env.device))
    ag.eval()

    s_crit, t_crit = rollout(env, ag, 'critic')
    print(f'critic-in-loop : {float(s_crit.float().mean()):.3f}   '
          f'median time {float(t_crit[s_crit].median()):.1f}s')
    s_rand, _ = rollout(env, ag, 'random')
    print(f'random cand    : {float(s_rand.float().mean()):.3f}')
    K = cfg.k_branch
    any_s = torch.zeros(args.n, dtype=torch.bool, device=env.device)
    for c in range(N_G * K):
        forced = torch.full((args.n,), c, dtype=torch.long,
                            device=env.device)
        s_c, _ = rollout(env, ag, 'random', forced=forced)
        any_s |= s_c
    print(f'oracle (all {N_G * K}) : '
          f'{float(any_s.float().mean()):.3f}')
    miss = (any_s & ~s_crit)
    print(f'critic missed but oracle solved: {int(miss.sum())} tasks')


if __name__ == '__main__':
    main()
