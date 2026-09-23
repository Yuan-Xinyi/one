"""Behaviour vs plate mass over ALL successful held-out episodes (not
just the recorded closest shave): per mass, the median tilt-rate,
hand-force/weight and joint-torque-ratio profiles against |tilt|,
plus per-episode summaries (duration, slowest phase, grasp distance).

    python -m drag.trend_stats --ckpt drag/runs/task1_flip_mass/agent_best.pt \
        --config drag/config_task1_flip.yaml --masses 2.5 4 6 8 10 \
        --n 256 --out drag/runs/trend/stats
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
from .robust_sweep import apply_axis  # noqa: E402
from .ijrr_root import add_ijrr_path  # noqa: E402
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

BINS = np.arange(0, 181, 10)


def profiles(env, traj, succ, t_succ):
    """traj (T+1, B, 10) -> per-episode arrays over the successful ones."""
    dev = env.device
    T1, B, _ = traj.shape
    n_end = (t_succ / env.cfg.dt).round().long().clamp(max=T1 - 1)
    task, grasp = env.task, env.grasp
    F_all, R_all, C_all, N_all = [], [], [], []
    with torch.no_grad():
        for t in range(int(n_end[succ].max()) + 1):
            y, phi = traj[t, :, 7], traj[t, :, 9]
            F, feas, cpts, nrms, nc, Zs, ctr = env._statics(
                task, grasp, y, phi, torch.zeros((B, 2), device=dev))
            p, R, J, _ = env._fk(traj[t, :, :env.n])
            tau = env._tau(J, env._arm_wrench(F))
            F_all.append((F.norm(dim=1) / (env.b_meta[task, 2] * 9.81)))
            R_all.append((tau.abs() / env._tau_max(task)).amax(dim=1))
            C_all.append(cpts[:, 0, 0])                # pivot contact y
            N_all.append(nc)
    F_all = torch.stack(F_all).cpu().numpy()          # (T, B)
    R_all = torch.stack(R_all).cpu().numpy()
    C_all = torch.stack(C_all).cpu().numpy()
    N_all = torch.stack(N_all).cpu().numpy()
    phi = np.degrees(np.abs(traj[:, :, 9].cpu().numpy()))
    rate = np.abs(np.gradient(phi, env.cfg.dt, axis=0))
    out = dict(rate=[], F=[], ratio=[], dur=[], slow_at=[], slow_rate=[],
               gdist=[], slide=[])
    sg = env.b_gp[task, grasp, 1].cpu().numpy()       # grasp along the width
    HL = env.b_meta[task, 6].cpu().numpy()
    for i in np.nonzero(succ.cpu().numpy())[0]:
        n = int(n_end[i])
        a = phi[:n + 1, i]
        prof = np.full((3, len(BINS) - 1), np.nan)
        for k in range(len(BINS) - 1):
            sel = (a >= BINS[k]) & (a < BINS[k + 1])
            sel[-1] = False
            if sel.any():
                prof[0, k] = np.median(rate[:n + 1, i][sel])
                prof[1, k] = np.median(F_all[:n + 1, i][sel])
                prof[2, k] = np.median(R_all[:n + 1, i][sel])
        out['rate'].append(prof[0]); out['F'].append(prof[1])
        out['ratio'].append(prof[2])
        out['dur'].append(n * env.cfg.dt)
        mid = (a[:-1] > 20) & (a[:-1] < 170)
        r = np.where(mid, rate[:n, i], np.inf)
        j = int(np.argmin(r))
        out['slow_at'].append(a[j]); out['slow_rate'].append(float(r[j]))
        # pivot edge is at +HL in the object frame: distance from it
        out['gdist'].append(float(HL[i] - sg[i]))
        # excursion of the pivot corner (max - min of its position); a
        # summed |increment| would accumulate contact-point jitter over
        # long slow episodes
        piv = traj[:n + 1, i, 7].cpu().numpy() + HL[i] * np.cos(np.radians(a)) \
            - env.cfg.bar_hz * np.sin(np.radians(a))
        out['slide'].append(float(piv.max() - piv.min()))
    return {k: np.array(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--masses', nargs='+', type=float, default=None)
    ap.add_argument('--axis', default='mass', help='mass | mu | tau | ...')
    ap.add_argument('--values', nargs='+', type=float, default=None)
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--tasks-seed', type=int, default=4242)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    base = yaml.safe_load(open(args.config))['env']
    base.pop('kind', None)
    base.update(start_mode='wp0', n_envs=args.n, n_bank=args.n,
                seed=args.tasks_seed)
    ag = None
    axis = 'mass' if args.masses else args.axis
    values = args.masses if args.masses else args.values
    base.setdefault('table_z', 0.0); base.setdefault('pivot_y', float('nan'))
    base.setdefault('x0_lo', -0.15); base.setdefault('x0_hi', 0.15)
    unit = {'mass': 'kg', 'mu': '', 'tau': ''}.get(axis, '')
    fig, axs = plt.subplots(1, 4, figsize=(18, 4))
    x = 0.5 * (BINS[1:] + BINS[:-1])
    lines = [f'| {axis} | success | median duration (s) | slowest phase at (deg, median) | rate there (deg/s) | median grasp distance from pivot (m) | median peak torque ratio | median max F/mg | median pivot excursion (m) |',
             '|---|---|---|---|---|---|---|---|---|']
    bars = []
    for m in values:
        kw = apply_axis(base, base, axis, m)
        env = SlabManifoldEnv(SlabManifoldConfig(**kw))
        if ag is None:
            ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
                       init_log_std=-0.5, squashed_entropy=True).to(env.device)
            ag.load_state_dict(torch.load(args.ckpt, map_location=env.device))
            ag.eval()
        succ, t_succ, peak, phimax, traj = rollout(env, ag, 'critic',
                                                   record=True)
        sr = float(succ.float().mean())
        if not succ.any():
            lines.append(f'| {m:g} | {sr:.3f} | - | - | - | - | - | - | - |')
            continue
        st = profiles(env, traj, succ, t_succ)
        lab = f'{axis}={m:g}{unit} (n={int(succ.sum())})'
        for k, (key, a) in enumerate((('rate', axs[0]), ('F', axs[1]),
                                      ('ratio', axs[2]))):
            med = np.nanmedian(st[key], axis=0)
            lo = np.nanpercentile(st[key], 25, axis=0)
            hi = np.nanpercentile(st[key], 75, axis=0)
            a.plot(x, med, 'o-', ms=3, label=lab)
            a.fill_between(x, lo, hi, alpha=0.15)
        lines.append(f'| {m:g} | {sr:.3f} | {np.median(st["dur"]):.2f} | '
                     f'{np.median(st["slow_at"]):.0f} | {np.median(st["slow_rate"]):.0f} | '
                     f'{np.median(st["gdist"]):.2f} | '
                     f'{np.median(np.nanmax(st["ratio"], axis=1)):.2f} | '
                     f'{np.median(np.nanmax(st["F"], axis=1)):.2f} | '
                     f'{np.median(st["slide"]):.3f} |')
        bars.append((f'{m:g}', np.median(st['slide']),
                     np.percentile(st['slide'], 25), np.percentile(st['slide'], 75)))
        print(lines[-1], flush=True)
    axs[0].set_ylabel('tilt rate (deg/s), median + IQR')
    axs[1].set_ylabel('resting hand force / weight')
    axs[2].set_ylabel('peak joint torque ratio')
    axs[2].axhline(1.0, color='k', lw=0.8, ls='--')
    for a in axs[:3]:
        a.set_xlabel('|tilt| (deg)')
        a.grid(alpha=0.3)
    if bars:
        xs = np.arange(len(bars))
        med = np.array([b[1] for b in bars]); lo = np.array([b[2] for b in bars]); hi = np.array([b[3] for b in bars])
        axs[3].bar(xs, med, yerr=[med - lo, hi - med], capsize=4, color='tab:gray')
        axs[3].set_xticks(xs); axs[3].set_xticklabels([b[0] for b in bars])
        axs[3].set_xlabel(f'{axis} {unit}'.strip()); axs[3].set_ylabel('pivot corner excursion per episode (m), median + IQR')
        axs[3].grid(alpha=0.3, axis='y')
    axs[0].legend(fontsize=8)
    fig.suptitle(f'Task 1 flip, successful held-out episodes: behaviour vs {axis}')
    fig.tight_layout()
    fig.savefig(args.out + '.png', dpi=130)
    open(args.out + '.md', 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
