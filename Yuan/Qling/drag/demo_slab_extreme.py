"""Find the extreme feasible corner of the trained slab policy and
export a demo episode there.

Scans a (mass, drop, tau-scale) grid with narrow-range task banks;
each cell is evaluated with critic-in-loop selection. The demo cell
is the most extreme one (highest mass, tightest budget, deepest drop)
whose success stays above a floor; one episode is recorded and saved
in the render_takatsuru npz format.

    python -m drag.demo_slab_extreme --ckpt drag/runs/slab_r2/agent_best.pt
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .slab_path_env import SlabPathEnv, SlabPathConfig
from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402


def cell_env(mass, drop, tau, n, seed=9911):
    cfg = SlabPathConfig(n_envs=n, n_bank=n, seed=seed,
                         mass_lo=mass, mass_hi=mass,
                         drop_lo=drop, drop_hi=drop,
                         tau_lo=tau, tau_hi=tau)
    return SlabPathEnv(cfg)


def run_cell(ag, env, record=False):
    def vfn(o):
        with torch.no_grad():
            return ag.get_value(o)
    env.set_value_fn(vfn)
    env.gen.manual_seed(env.cfg.seed)
    obs = env.reset()
    B = env.cfg.n_envs
    succ = torch.zeros(B, dtype=torch.bool, device=env.device)
    peak = torch.zeros(B, device=env.device)
    qs = [env.q.clone()] if record else None
    ss = [env.s.clone()] if record else None
    from .torque_corridor import TAU_RATED
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            a = ag.actor_mean(obs)
            p, R, J, _ = env.kin.tcp_fk_jac(env.q)
            W6 = env._wrench()
            tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
            peak = torch.maximum(peak, (tau.abs()
                                        / env._tau_max()).amax(dim=1))
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            succ |= info['success']
            if record:
                qs.append(env.q.clone())
                ss.append(env.s.clone())
            if env.done_persistent.all():
                break
    if record:
        return succ, peak, torch.stack(qs), torch.stack(ss)
    return succ, peak, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='drag/runs/slab_r2/agent_best.pt')
    ap.add_argument('--out', default='drag/runs/slab_extreme')
    args = ap.parse_args()
    dev = 'cuda'
    ag = None
    print(f'{"mass":>5s} {"drop":>5s} {"tau":>4s} {"succ":>6s} '
          f'{"peak tau":>8s}')
    results = []
    for mass in (12.0, 16.0, 20.0, 24.0):
        for drop in (0.12, 0.16, 0.20):
            for tau in (0.8, 0.6):
                env = cell_env(mass, drop, tau, n=64)
                if ag is None:
                    ag = Agent(env.obs_dim, env.act_dim,
                               hidden_dim=512, init_log_std=-0.5,
                               squashed_entropy=True).to(dev)
                    ag.load_state_dict(torch.load(args.ckpt,
                                                  map_location=dev))
                    ag.eval()
                succ, peak, _, _ = run_cell(ag, env)
                sr = float(succ.float().mean())
                results.append((mass, drop, tau, sr))
                print(f'{mass:5.0f} {drop:5.2f} {tau:4.1f} {sr:6.2f} '
                      f'{float(peak[succ].median()) if succ.any() else float("nan"):8.2f}')
                del env
                torch.cuda.empty_cache()
    # extreme = max (mass / tau) * drop among cells with succ >= 0.7
    good = [r for r in results if r[3] >= 0.7]
    good.sort(key=lambda r: (r[0] / r[2]) * (1 + r[1]))
    m, d, tsc, sr = good[-1]
    print(f'\nextreme feasible cell: {m:.0f} kg, drop {d:.2f} m, '
          f'tau x{tsc}, success {sr:.2f}')
    env = cell_env(m, d, tsc, n=64)
    succ, peak, qs, ss = run_cell(ag, env, record=True)
    idx = succ.nonzero().squeeze(1)
    i = int(idx[int(peak[idx].argmax())])       # closest shave
    n_wp = env.cfg.n_wp
    tid = env.task[i]
    # cut at success
    s_i = ss[:, i]
    t_end = int((s_i >= n_wp - 1.5).nonzero()[0]) + 10 \
        if bool((s_i >= n_wp - 1.5).any()) else s_i.shape[0] - 1
    np.savez(f'{args.out}.npz',
             q=qs[:t_end + 1, i].cpu().numpy(),
             s=ss[:t_end + 1, i].cpu().numpy(),
             over_at=-1,
             yc=env.b_yc[tid].cpu().numpy(),
             zc=env.b_zc[tid].cpu().numpy(),
             ph=env.b_ph[tid].cpu().numpy(),
             x0=float(env.b_meta[tid, 0]),
             drop=float(d), mass=float(m), tau=float(tsc),
             peak=float(peak[i]))
    print(f'demo episode: env {i}, peak torque ratio '
          f'{float(peak[i]):.2f}, {t_end + 1} frames '
          f'-> {args.out}.npz')


if __name__ == '__main__':
    main()
