"""Behaviour per grasp position along the short edge: the critic is
restricted to one grasp (its IK branches only) and the successful
episodes are profiled as in trend_stats.

    python -m drag.vis_grasp --ckpt drag/runs/task1_flip_mass/agent_best.pt \
        --config drag/config_task1_flip.yaml --mass 2.5 --out drag/runs/trend/grasp_2.5
"""
import matplotlib  # noqa: F401
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from .slab_manifold_env import SlabManifoldEnv, SlabManifoldConfig  # noqa: E402
from .eval_manifold import rollout  # noqa: E402
from .trend_stats import profiles, BINS  # noqa: E402
from .ijrr_root import add_ijrr_path  # noqa: E402
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--mass', type=float, default=2.5)
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--tasks-seed', type=int, default=4242)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    base = yaml.safe_load(open(args.config))['env']
    base.pop('kind', None)
    base.update(start_mode='wp0', n_envs=args.n, n_bank=args.n, seed=args.tasks_seed,
                mass_lo=args.mass, mass_hi=args.mass)
    env = SlabManifoldEnv(SlabManifoldConfig(**base))
    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5,
               squashed_entropy=True).to(env.device)
    ag.load_state_dict(torch.load(args.ckpt, map_location=env.device)); ag.eval()
    q0_all = env.b_q0.clone()
    HL = float(env.b_meta[0, 6])
    # free choice first (which grasp does the critic pick?)
    succ, t_succ, _, _, traj = rollout(env, ag, 'critic', record=True)
    pick = env.grasp.cpu().numpy()
    free_sr = float(succ.float().mean())
    fig, axs = plt.subplots(1, 4, figsize=(18, 4))
    x = 0.5 * (BINS[1:] + BINS[:-1])
    lines = [f'| grasp | distance from pivot (m) | reachable tasks | success (critic within this grasp) | chosen by the free critic | median duration (s) | median peak F/mg | median peak torque ratio | median pivot excursion (m) | slide > 0.3 m |',
             '|---|---|---|---|---|---|---|---|---|---|']
    bars = []
    for g in range(env.n_g):
        sg = float(env.b_gp[0, g, 1])
        dist = HL - sg
        env.b_q0 = q0_all.clone()
        mask = torch.ones(env.n_g, dtype=torch.bool, device=env.device); mask[g] = False
        env.b_q0[:, mask] = float('nan')
        reach = float((~torch.isnan(q0_all[:, g, :, 0])).any(1).float().mean())
        succ, t_succ, _, _, traj = rollout(env, ag, 'critic', record=True)
        sr = float(succ.float().mean())
        chosen = float((pick == g).mean())
        if not succ.any():
            lines.append(f'| {g} | {dist:.2f} | {reach:.2f} | {sr:.3f} | {chosen:.2f} | - | - | - | - | - |')
            continue
        st = profiles(env, traj, succ, t_succ)
        lab = f'grasp {g}: {dist:.2f} m from pivot (n={int(succ.sum())})'
        for key, a in (('rate', axs[0]), ('F', axs[1]), ('ratio', axs[2])):
            a.plot(x, np.nanmedian(st[key], axis=0), 'o-', ms=3, label=lab)
        bars.append((f'{dist:.2f}', np.median(st['slide']), np.percentile(st['slide'], 25),
                     np.percentile(st['slide'], 75)))
        lines.append(f'| {g} | {dist:.2f} | {reach:.2f} | {sr:.3f} | {chosen:.2f} | {np.median(st["dur"]):.2f} | '
                     f'{np.median(np.nanmax(st["F"], axis=1)):.2f} | {np.median(np.nanmax(st["ratio"], axis=1)):.2f} | '
                     f'{np.median(st["slide"]):.2f} | {np.mean(st["slide"] > 0.3):.2f} |')
        print(lines[-1], flush=True)
    env.b_q0 = q0_all
    axs[0].set_ylabel('tilt rate (deg/s), median'); axs[1].set_ylabel('resting hand force / weight')
    axs[2].set_ylabel('peak joint torque ratio'); axs[2].axhline(1.0, color='k', lw=0.8, ls='--')
    for a in axs[:3]:
        a.set_xlabel('|tilt| (deg)'); a.grid(alpha=0.3)
    if bars:
        xs = np.arange(len(bars)); med = np.array([b[1] for b in bars])
        lo = np.array([b[2] for b in bars]); hi = np.array([b[3] for b in bars])
        axs[3].bar(xs, med, yerr=[med - lo, hi - med], capsize=4, color='tab:gray')
        axs[3].set_xticks(xs); axs[3].set_xticklabels([b[0] for b in bars])
        axs[3].set_xlabel('grasp distance from pivot (m)'); axs[3].set_ylabel('pivot corner excursion (m), median + IQR')
        axs[3].grid(alpha=0.3, axis='y')
    axs[0].legend(fontsize=7)
    fig.suptitle(f'Task 1 flip at {args.mass:g} kg: behaviour per grasp position along the short edge '
                 f'(free critic success {free_sr:.3f})')
    fig.tight_layout(); fig.savefig(args.out + '.png', dpi=130)
    open(args.out + '.md', 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
