"""Held-out evaluation of a 3-D plate policy: critic-in-loop, random
candidate, oracle over candidates; episode recording for render_plate3d.

    python -m drag.eval_plate3d --config drag/config_task1_flip3d.yaml \
        --ckpt drag/runs/task1_flip3d/agent_best.pt --n 1024
    python -m drag.eval_plate3d --config ... --ckpt ... --record out --n 256
    python -m drag.eval_plate3d --config ... --script lift --record out   # scripted lift, no policy
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch
import yaml

from .plate3d_env import Plate3DEnv, Plate3DConfig
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402


def rollout(env, ag, select, forced=None, record=False, script=None):
    if select == 'critic' and ag is not None:
        def vfn(o):
            with torch.no_grad():
                return ag.get_value(o)
        env.set_value_fn(vfn)
    else:
        env.set_value_fn(None)
    env.gen.manual_seed(int(env.cfg.seed))
    obs = env.reset()
    if forced is not None:
        env.force_candidate(forced)
        obs = env._obs()
    B = env.cfg.n_envs
    succ = torch.zeros(B, dtype=torch.bool, device=env.device)
    t_succ = torch.full((B,), float('nan'), device=env.device)
    peak = torch.zeros(B, device=env.device)
    traj = [] if record else None

    def snap():
        return torch.cat([env.q, env.pc, env.pR.reshape(B, 9), env.psi.unsqueeze(1)], 1).clone()
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            if record:
                traj.append(snap())
            peak = torch.maximum(peak, env.ratio.amax(dim=1))
            if script in ('lift', 'arc'):
                p, R, J, _ = env._fk(env.q)
                d = torch.zeros((B, 6), device=env.device)
                if script == 'lift':
                    d[:, 2] = 1.0; d[:, 0] = 0.6
                else:   # hand on the planar pivot arc about the line x = pivot_x, z = table_z
                    d[:, 0] = p[:, 2] - env.cfg.table_z
                    d[:, 2] = -(p[:, 0] - env.cfg.pivot_x)
                    d[:, :3] = d[:, :3] / d[:, :3].norm(dim=1, keepdim=True).clamp_min(1e-6)
                u = (torch.linalg.pinv(J) @ d.unsqueeze(-1)).squeeze(-1)
                a = torch.cat([u / u.abs().amax(dim=1, keepdim=True).clamp_min(1e-6),
                               torch.full((B, 1), -0.4, device=env.device)], 1)
            else:
                a = ag.actor_mean(obs)
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            newly = info['success'] & ~succ
            t_succ[newly] = (t + 1) * env.cfg.dt
            succ |= info['success']
            if env.done_persistent.all():
                break
    if record:
        traj.append(snap())
        return succ, t_succ, peak, torch.stack(traj)
    return succ, t_succ, peak, None


def save_episode(env, traj, i, t_end, path):
    tid = int(env.task[i])
    T = traj[:t_end, i]
    cfg = env.cfg
    np.savez(path + '.npz', q=T[:, :7].cpu().numpy(), c=T[:, 7:10].cpu().numpy(),
             R=T[:, 10:19].reshape(-1, 3, 3).cpu().numpy(), psi=T[:, 19].cpu().numpy(),
             mass=float(env.b_meta[tid, 0]), tau=float(env.b_meta[tid, 1]),
             grasp_d=float(cfg.grasp_d[int(env.grasp[i])]),
             half=np.array([cfg.a, cfg.b, cfg.c]), table_z=cfg.table_z, drop=cfg.drop,
             table_xy=np.array([cfg.tx_lo, cfg.tx_hi, cfg.ty_lo, cfg.ty_hi]))
    print(f'recorded env {i}: {T.shape[0]} frames -> {path}.npz')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--config', required=True)
    ap.add_argument('--tasks-seed', type=int, default=4242)
    ap.add_argument('--n', type=int, default=512)
    ap.add_argument('--record', default=None)
    ap.add_argument('--mass', type=float, default=None)
    ap.add_argument('--no-oracle', action='store_true')
    ap.add_argument('--script', default=None, help='lift: scripted straight lift instead of a policy')
    ap.add_argument('--record-any', action='store_true', help='record the episode with the largest flip progress even if none succeeds')
    args = ap.parse_args()
    kw = yaml.safe_load(open(args.config))['env']
    kw.pop('kind', None)
    kw['start_mode'] = 'wp0'
    kw.update(n_envs=args.n, n_bank=args.n, seed=args.tasks_seed)
    if args.mass is not None:
        kw.update(mass_lo=args.mass, mass_hi=args.mass)
    env = Plate3DEnv(Plate3DConfig(**kw))
    ag = None
    if args.ckpt:
        ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5,
                   squashed_entropy=True).to(env.device)
        ag.load_state_dict(torch.load(args.ckpt, map_location=env.device))
        ag.eval()
    if args.script:
        succ, t_succ, peak, traj = rollout(env, None, 'random', record=True, script=args.script)
        i = 0
        n_end = int(min(env.cfg.max_steps, (env.steps[i] + 1)))
        print(f'scripted {args.script}: success {float(succ.float().mean()):.3f}; env 0 lasted {int(env.steps[i])} steps')
        if args.record:
            save_episode(env, traj, i, n_end, args.record)
        return
    s_c, t_c, peak, traj = rollout(env, ag, 'critic', record=args.record is not None)
    print(f'critic-in-loop : {float(s_c.float().mean()):.3f}   median time '
          f'{float(t_c[s_c].median()) if s_c.any() else float("nan"):.1f}s')
    if args.record is not None:
        if s_c.any():
            idx = s_c.nonzero().squeeze(1)
            i = int(idx[int(peak[idx].argmax())])
            save_episode(env, traj, i, int(t_c[i] / env.cfg.dt) + 10, args.record)
        elif args.record_any:
            theta = torch.acos(traj[:, :, 18].clamp(-1, 1))          # R[2,2] over time
            prog = theta.amax(0)
            i = int(prog.argmax())
            n_end = int(env.steps[i]) + 1
            print(f'no success; recording env {i}: max tilt {math.degrees(float(prog[i])):.0f} deg over {n_end} steps')
            save_episode(env, traj, i, n_end + 5, args.record)
        else:
            print('no successful episode to record')
    s_r, _, _, _ = rollout(env, ag, 'random')
    print(f'random cand    : {float(s_r.float().mean()):.3f}')
    if not args.no_oracle:
        K = env.cfg.k_branch
        any_s = torch.zeros(args.n, dtype=torch.bool, device=env.device)
        for c in range(env.n_g * K):
            forced = torch.full((args.n,), c, dtype=torch.long, device=env.device)
            s_f, _, _, _ = rollout(env, ag, 'random', forced=forced)
            any_s |= s_f
        print(f'oracle (all {env.n_g * K}) : {float(any_s.float().mean()):.3f}')


if __name__ == '__main__':
    main()
