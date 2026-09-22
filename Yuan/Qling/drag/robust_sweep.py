"""Robustness / generalization sweeps of a contact-manifold policy.

One task-parameter (or noise level) is varied at a time around the
task yaml; every cell is evaluated on the same held-out task seed with
critic-in-the-loop candidate selection and with a random candidate
(and, optionally, the all-candidate oracle). Deaths and a few
behaviour statistics of the successful episodes are recorded so that
the failure mode -- not only the rate -- is visible.

    python -m drag.robust_sweep --ckpt drag/runs/task1_flip_v4/agent_best.pt \
        --config drag/config_task1_flip.yaml --n 1024 \
        --sweep mass:2.5,4,6,8,10,12 --sweep mu:0.1,0.2,0.3,0.45,0.6 \
        --out drag/runs/sweeps/v4.csv

Sweep axes (value semantics):
    mass      absolute plate mass (kg)          tau      torque budget fraction
    mu        friction coefficient (unobserved)  hz       plate half-thickness (m)
    table_z   DELTA of the table level (m)       pivot    DELTA of the pivot line (m)
    x0        DELTA of the lateral offset (m)    clear    clearance (m)
    mass_bias bias of the OBSERVED mass (kg)     obs_noise / act_noise  Gaussian sigma
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time

import torch
import yaml

from .slab_manifold_env import SlabManifoldEnv, SlabManifoldConfig
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

# observation layout (see SlabManifoldEnv._obs)
I_RATIO = slice(14, 21)
I_NC2 = 25
I_F = slice(30, 32)

ENV_AXES = ('mass', 'tau', 'mu', 'hz', 'table_z', 'pivot', 'x0', 'clear',
            'mass_bias')
LOOP_AXES = ('obs_noise', 'act_noise')


def apply_axis(kw, base, axis, v):
    kw = dict(kw)
    if axis == 'mass':
        kw.update(mass_lo=v, mass_hi=v)
    elif axis == 'tau':
        kw.update(tau_lo=v, tau_hi=v)
    elif axis == 'mu':
        kw['mu'] = v
    elif axis == 'hz':
        kw['bar_hz'] = v
    elif axis == 'table_z':
        kw['table_z'] = base['table_z'] + v
    elif axis == 'pivot':
        kw['pivot_y'] = base['pivot_y'] + v
    elif axis == 'x0':
        kw.update(x0_lo=base['x0_lo'] + v, x0_hi=base['x0_hi'] + v)
    elif axis == 'clear':
        kw['clearance'] = v
    elif axis == 'mass_bias':
        kw['obs_mass_bias'] = v
    else:
        raise ValueError(axis)
    return kw


def rollout(env, ag, select, obs_noise=0.0, act_noise=0.0, forced=None,
            gen=None):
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
        q0 = env.b_q0[env.task, forced // K, forced % K]
        ok = ~torch.isnan(q0[:, 0])
        env.q = torch.where(ok.unsqueeze(1), torch.nan_to_num(q0), env.q)
        env.grasp = torch.where(ok, forced // K, env.grasp)
        obs = env._obs()
    B = env.cfg.n_envs
    dev = env.device
    succ = torch.zeros(B, dtype=torch.bool, device=dev)
    t_succ = torch.full((B,), float('nan'), device=dev)
    peakF = torch.zeros(B, device=dev)
    peakR = torch.zeros(B, device=dev)
    nc2 = torch.zeros(B, device=dev)
    steps = torch.zeros(B, device=dev)
    deaths = {k: torch.zeros(B, dtype=torch.bool, device=dev)
              for k in ('died_ws', 'died_jl', 'died_coll', 'died_drift')}
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            live = ~env.done_persistent & ~succ
            o = env._obs()
            peakF = torch.where(live, torch.maximum(
                peakF, o[:, I_F].norm(dim=1)), peakF)
            peakR = torch.where(live, torch.maximum(
                peakR, o[:, I_RATIO].amax(dim=1)), peakR)
            nc2 += live.float() * o[:, I_NC2]
            steps += live.float()
            o_in = obs
            if obs_noise > 0:
                o_in = obs + obs_noise * torch.randn(
                    obs.shape, generator=gen, device=dev)
            a = ag.actor_mean(o_in)
            if act_noise > 0:
                a = a + act_noise * torch.randn(a.shape, generator=gen,
                                                device=dev)
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            newly = info['success'] & ~succ
            t_succ[newly] = (t + 1) * env.cfg.dt
            succ |= info['success']
            for k in deaths:
                deaths[k] |= info[k]
            if env.done_persistent.all():
                break
    n = float(B)
    out = dict(success=float(succ.float().mean()),
               med_t=float(t_succ[succ].median()) if succ.any() else float('nan'),
               d_tau=float(deaths['died_ws'].float().mean()),
               d_jl=float(deaths['died_jl'].float().mean()),
               d_coll=float(deaths['died_coll'].float().mean()),
               d_drift=float(deaths['died_drift'].float().mean()),
               timeout=float((~succ & ~env.done_persistent).float().mean()
                             + (~succ & env.done_persistent
                                & ~(deaths['died_ws'] | deaths['died_jl']
                                    | deaths['died_coll']
                                    | deaths['died_drift'])).float().mean()),
               peakF=float(peakF[succ].mean()) if succ.any() else float('nan'),
               peakR=float(peakR[succ].mean()) if succ.any() else float('nan'),
               nc2=float((nc2[succ] / steps[succ].clamp_min(1)).mean())
               if succ.any() else float('nan'))
    return out, succ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--n', type=int, default=1024)
    ap.add_argument('--tasks-seed', type=int, default=4242)
    ap.add_argument('--sweep', action='append', default=[],
                    help='axis:v1,v2,...  (repeatable)')
    ap.add_argument('--oracle', action='store_true')
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    base = yaml.safe_load(open(args.config))['env']
    base.pop('kind', None)
    base['start_mode'] = 'wp0'
    base.update(n_envs=args.n, n_bank=args.n, seed=args.tasks_seed)
    base.setdefault('table_z', 0.0)
    base.setdefault('pivot_y', float('nan'))
    base.setdefault('x0_lo', -0.15)
    base.setdefault('x0_hi', 0.15)

    cells = [('nominal', 0.0)]
    for s in args.sweep:
        axis, vals = s.split(':')
        cells += [(axis, float(v)) for v in vals.split(',')]

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    new = not os.path.exists(args.out)
    f = open(args.out, 'a', newline='')
    cols = ['tag', 'axis', 'value', 'mode', 'success', 'med_t', 'd_tau',
            'd_jl', 'd_coll', 'd_drift', 'timeout', 'peakF', 'peakR',
            'nc2', 'n', 'seconds']
    w = csv.DictWriter(f, fieldnames=cols)
    if new:
        w.writeheader()

    ag = None
    env_cache = {}

    def get_env(kw):
        key = tuple(sorted((k, str(v)) for k, v in kw.items()))
        if key not in env_cache:
            env_cache.clear()
            env_cache[key] = SlabManifoldEnv(SlabManifoldConfig(**kw))
        return env_cache[key]

    for axis, v in cells:
        t0 = time.time()
        kw = dict(base)
        on, an = 0.0, 0.0
        if axis in ENV_AXES:
            kw = apply_axis(kw, base, axis, v)
        elif axis == 'obs_noise':
            on = v
        elif axis == 'act_noise':
            an = v
        elif axis != 'nominal':
            raise ValueError(axis)
        env = get_env(kw)
        if ag is None:
            ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
                       init_log_std=-0.5, squashed_entropy=True
                       ).to(env.device)
            ag.load_state_dict(torch.load(args.ckpt,
                                          map_location=env.device))
            ag.eval()
        gen = torch.Generator(device=env.device).manual_seed(1234)
        rows = []
        r_c, s_c = rollout(env, ag, 'critic', on, an, gen=gen)
        rows.append(('critic', r_c))
        r_r, _ = rollout(env, ag, 'random', on, an, gen=gen)
        rows.append(('random', r_r))
        if args.oracle:
            any_s = torch.zeros_like(s_c)
            for c in range(env.n_g * env.cfg.k_branch):
                forced = torch.full((args.n,), c, dtype=torch.long,
                                    device=env.device)
                _, s_f = rollout(env, ag, 'random', on, an, forced=forced,
                                 gen=gen)
                any_s |= s_f
            rows.append(('oracle', dict(success=float(any_s.float().mean()))))
        for mode, r in rows:
            row = dict(tag=args.tag, axis=axis, value=v, mode=mode, n=args.n,
                       seconds=round(time.time() - t0, 1))
            row.update({k: (round(x, 4) if isinstance(x, float) else x)
                        for k, x in r.items()})
            w.writerow(row)
        f.flush()
        print(f'{axis:>10s} {v:>7.3f}  critic {r_c["success"]:.3f}  '
              f'random {r_r["success"]:.3f}'
              + (f'  oracle {rows[-1][1]["success"]:.3f}' if args.oracle else '')
              + f'  | tau-death {r_c["d_tau"]:.3f} coll {r_c["d_coll"]:.3f} '
              f'timeout {r_c["timeout"]:.3f}  t {r_c["med_t"]:.1f}s  '
              f'F/mg {r_c["peakF"]:.2f}  ratio {r_c["peakR"]:.2f}  '
              f'nc2 {r_c["nc2"]:.2f}  ({time.time() - t0:.0f}s)', flush=True)
    f.close()


if __name__ == '__main__':
    main()
