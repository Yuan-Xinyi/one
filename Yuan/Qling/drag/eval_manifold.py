"""Held-out evaluation of the contact-manifold policy, with episode
recording for the renderer.

    python -m drag.eval_manifold --ckpt drag/runs/mf_150M/agent_best.pt \
        --tasks-seed 4242 --n 2048
    python -m drag.eval_manifold --ckpt ... --record drag/runs/mf_demo \
        --n 64 --mass 24 --drop 0.12 --tau 0.8

Selection modes on identical tasks: critic (value head at reset,
the deployed mechanism), random candidate, oracle (all candidates).
The recorded episode is the successful one with the highest peak
torque ratio (the closest shave); the npz carries q, bar pose
(y, z, phi) per step and the task geometry for render_manifold.py.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .slab_manifold_env import SlabManifoldEnv, SlabManifoldConfig
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402


def rollout(env, ag, select, forced=None, record=False):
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
        K = env.cfg.k_branch
        g = forced // K
        k = forced % K
        q0 = env.b_q0[env.task, g, k]
        ok = ~torch.isnan(q0[:, 0])
        env.q = torch.where(ok.unsqueeze(1), torch.nan_to_num(q0), env.q)
        env.grasp = torch.where(ok, g, env.grasp)
        obs = env._obs()
    B = env.cfg.n_envs
    succ = torch.zeros(B, dtype=torch.bool, device=env.device)
    t_succ = torch.full((B,), float('nan'), device=env.device)
    peak = torch.zeros(B, device=env.device)
    phimax = torch.zeros(B, device=env.device)
    traj = [] if record else None
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            if record:
                traj.append(torch.cat([env.q, env.y.unsqueeze(1),
                                       env.z.unsqueeze(1),
                                       env.phi.unsqueeze(1)], 1).clone())
            # resting torque ratio at the current pose (audit)
            o = env._obs()
            peak = torch.maximum(peak, o[:, 14:21].amax(dim=1))
            a = ag.actor_mean(obs)
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            newly = info['success'] & ~succ
            t_succ[newly] = (t + 1) * env.cfg.dt
            succ |= info['success']
            phimax = torch.maximum(phimax, env.phi.abs())
            if env.done_persistent.all():
                break
    if record:
        traj.append(torch.cat([env.q, env.y.unsqueeze(1),
                               env.z.unsqueeze(1),
                               env.phi.unsqueeze(1)], 1).clone())
        return succ, t_succ, peak, phimax, torch.stack(traj)
    return succ, t_succ, peak, phimax, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='drag/runs/mf_150M/agent_best.pt')
    ap.add_argument('--tasks-seed', type=int, default=4242)
    ap.add_argument('--n', type=int, default=512)
    ap.add_argument('--record', default=None)
    ap.add_argument('--mass', type=float, default=None)
    ap.add_argument('--drop', type=float, default=None)
    ap.add_argument('--tau', type=float, default=None)
    ap.add_argument('--no-oracle', action='store_true')
    ap.add_argument('--config', default=None,
                    help='training yaml; its env section defines the task')
    args = ap.parse_args()
    kw = {}
    if args.config:
        import yaml
        kw = yaml.safe_load(open(args.config))['env']
        kw.pop('kind', None)
        kw['start_mode'] = 'wp0'
    kw.update(n_envs=args.n, n_bank=args.n, seed=args.tasks_seed)
    if args.mass is not None:
        kw.update(mass_lo=args.mass, mass_hi=args.mass)
    if args.drop is not None:
        kw.update(drop_lo=args.drop, drop_hi=args.drop)
    if args.tau is not None:
        kw.update(tau_lo=args.tau, tau_hi=args.tau)
    env = SlabManifoldEnv(SlabManifoldConfig(**kw))
    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
               init_log_std=-0.5, squashed_entropy=True).to(env.device)
    ag.load_state_dict(torch.load(args.ckpt, map_location=env.device))
    ag.eval()

    s_c, t_c, peak, phimax, traj = rollout(env, ag, 'critic',
                                           record=args.record is not None)
    print(f'critic-in-loop : {float(s_c.float().mean()):.3f}   '
          f'median time {float(t_c[s_c].median()) if s_c.any() else float("nan"):.1f}s   '
          f'|phi|max median {float(torch.rad2deg(phimax[s_c]).median()) if s_c.any() else float("nan"):.0f} deg')
    if args.record is not None:
        if not s_c.any():
            print('no successful episode to record')
        else:
            idx = s_c.nonzero().squeeze(1)
            i = int(idx[int(peak[idx].argmax())])
            tid = int(env.task[i])
            T = traj[:, i]
            done_t = int(t_c[i] / env.cfg.dt) + 10
            T = T[:min(done_t, T.shape[0])]
            gp = env.b_gp[tid, int(env.grasp[i])].cpu().numpy()
            np.savez(f'{args.record}.npz',
                     q=T[:, :7].cpu().numpy(), y=T[:, 7].cpu().numpy(),
                     z=T[:, 8].cpu().numpy(), phi=T[:, 9].cpu().numpy(),
                     x0=float(env.b_meta[tid, 0]),
                     drop=float(env.b_meta[tid, 1]),
                     mass=float(env.b_meta[tid, 2]),
                     tau=float(env.b_meta[tid, 3]),
                     HL=float(env.b_meta[tid, 6]),
                     terr=env._terr(torch.tensor([tid], device=env.device)
                                    )[0].cpu().numpy(),
                     xr=env._xr(torch.tensor([tid], device=env.device)
                                )[0].cpu().numpy(),
                     hz=float(env.cfg.bar_hz),
                     width=float(env.cfg.plate_w if env.cfg.grasp == 'edge'
                                 else env.cfg.bar_w),
                     grasp_kind=env.cfg.grasp, gp=gp,
                     jaw=float(2 * env.cfg.bar_hz if env.cfg.grasp == 'edge'
                               else env.cfg.bar_w),
                     peak=float(peak[i]))
            print(f'recorded env {i}: mass {float(env.b_meta[tid, 2]):.1f} '
                  f'kg, peak torque ratio {float(peak[i]):.2f}, '
                  f'{T.shape[0]} frames -> {args.record}.npz')
    s_r, _, _, _, _ = rollout(env, ag, 'random')
    print(f'random cand    : {float(s_r.float().mean()):.3f}')
    if not args.no_oracle:
        K = env.cfg.k_branch
        any_s = torch.zeros(args.n, dtype=torch.bool, device=env.device)
        for c in range(env.n_g * K):
            forced = torch.full((args.n,), c, dtype=torch.long,
                                device=env.device)
            s_f, _, _, _, _ = rollout(env, ag, 'random', forced=forced)
            any_s |= s_f
        print(f'oracle (all {env.n_g * K}) : {float(any_s.float().mean()):.3f}')
        print(f'critic missed but oracle solved: '
              f'{int((any_s & ~s_c).sum())} tasks')


if __name__ == '__main__':
    main()
