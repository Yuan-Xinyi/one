"""Stroboscopic side view in the plane of motion (table length x height):
the plate's cross-section drawn every `--every` seconds, coloured by
time, with the pivot-corner track, for one representative successful
episode per condition; plus, over ALL successful episodes, the pivot
corner position against tilt and the net centre displacement.

    python -m drag.vis_strobe --ckpt drag/runs/task1_flip_mass/agent_best.pt \
        --config drag/config_task1_flip.yaml --axis mass --values 2.5 6 10 \
        --out drag/runs/trend/strobe_mass
"""
import matplotlib  # noqa: F401
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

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


def plate_poly(y, z, phi, HL, hz):
    c, s = np.cos(phi), np.sin(phi)
    u = np.array([c, s]) * HL          # along the plate
    v = np.array([-s, c]) * hz         # normal
    ctr = np.array([y, z])
    return np.array([ctr - u - v, ctr + u - v, ctr + u + v, ctr - u + v])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--axis', default='mass')
    ap.add_argument('--values', nargs='+', type=float, required=True)
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--tasks-seed', type=int, default=4242)
    ap.add_argument('--every', type=float, default=0.15)
    ap.add_argument('--pick', default='median',
                    help='median | minslide | maxslide  (which successful episode to draw)')
    ap.add_argument('--mass', type=float, default=None, help='fix the mass (used with --axis grasp)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    base = yaml.safe_load(open(args.config))['env']
    base.pop('kind', None)
    base.update(start_mode='wp0', n_envs=args.n, n_bank=args.n, seed=args.tasks_seed)
    base.setdefault('table_z', 0.0); base.setdefault('pivot_y', float('nan'))
    base.setdefault('x0_lo', -0.15); base.setdefault('x0_hi', 0.15)
    unit = {'mass': 'kg'}.get(args.axis, '')
    if args.mass is not None:
        base.update(mass_lo=args.mass, mass_hi=args.mass)
    env_shared = None
    K = len(args.values)
    fig, axs = plt.subplots(2, K, figsize=(5.2 * K, 7.2),
                            gridspec_kw=dict(height_ratios=[1.15, 1]))
    axs = np.atleast_2d(axs)
    if K == 1:
        axs = axs.reshape(2, 1)
    ag = None
    summary = []
    for k, v in enumerate(args.values):
        if args.axis == 'grasp':           # restrict the critic to one grasp position
            if env_shared is None:
                env_shared = SlabManifoldEnv(SlabManifoldConfig(**base))
                q0_all = env_shared.b_q0.clone()
            env = env_shared
            env.b_q0 = q0_all.clone()
            mask = torch.ones(env.n_g, dtype=torch.bool, device=env.device); mask[int(v)] = False
            env.b_q0[:, mask] = float('nan')
        else:
            env = SlabManifoldEnv(SlabManifoldConfig(**apply_axis(base, base, args.axis, v)))
        if ag is None:
            ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5,
                       squashed_entropy=True).to(env.device)
            ag.load_state_dict(torch.load(args.ckpt, map_location=env.device)); ag.eval()
        succ, t_succ, _, _, traj = rollout(env, ag, 'critic', record=True)
        T = traj.cpu().numpy(); s = succ.cpu().numpy()
        n_end = (t_succ / env.cfg.dt).round().long().cpu().numpy()
        HL = float(env.b_meta[0, 6]); hz = env.cfg.bar_hz
        z_top = float(env.b_meta[0, 7])          # table level (base frame)
        ye = float(env.cfg.y_edge); yn = ye - env.cfg.table_len
        idx = np.nonzero(s)[0]
        # per-episode pivot-corner track (bottom corner nearest the pivot line)
        tracks, disp = [], []
        for i in idx:
            n = int(n_end[i]); y = T[:n + 1, i, 7]; phi = T[:n + 1, i, 9]
            a = np.abs(phi)
            piv = y + HL * np.cos(a) - hz * np.sin(a)     # bottom-front corner y
            tracks.append((np.degrees(a), piv))
            disp.append(y[-1] - y[0])
        disp = np.array(disp)
        exc = np.array([t[1].max() - t[1].min() for t in tracks])
        if args.pick == 'median':
            j = idx[int(np.argsort(disp)[len(disp) // 2])]
        elif args.pick == 'minslide':
            j = idx[int(np.argmin(exc))]
        else:
            j = idx[int(np.argmax(exc))]
        # ---- top: strobe of episode j
        a0 = axs[0, k]
        n = int(n_end[j]); step = max(1, int(round(args.every / env.cfg.dt)))
        frames = list(range(0, n + 1, step))
        if frames[-1] != n:
            frames.append(n)
        cmap = plt.get_cmap('viridis')
        a0.fill_between([yn, ye], z_top - 0.05, z_top, color='0.8')       # table top slab
        a0.plot([yn, ye], [z_top, z_top], color='0.4', lw=1)
        for q, f in enumerate(frames):
            col = cmap(q / max(1, len(frames) - 1))
            poly = plate_poly(T[f, j, 7], T[f, j, 8], T[f, j, 9], HL, hz)
            a0.add_patch(Polygon(poly, closed=True, facecolor=col, edgecolor=col,
                                 alpha=0.55, lw=1))
        # hand point and the resting hand force (moment-free statics) at each outline
        tj = torch.full((len(frames),), int(env.task[j]), device=env.device)
        gj = torch.full((len(frames),), int(env.grasp[j]), device=env.device)
        yy = torch.tensor(T[frames, j, 7], device=env.device); pp = torch.tensor(T[frames, j, 9], device=env.device)
        with torch.no_grad():
            p_h, _, _ = env._ee_pose(tj, gj, yy, pp)
            Fh, _, _, _, _, _, _ = env._statics(tj, gj, yy, pp, torch.zeros((len(frames), 2), device=env.device))
        mg = float(env.b_meta[int(env.task[j]), 2]) * 9.81
        p_h = p_h[:, 1:3].cpu().numpy(); Fh = Fh.cpu().numpy() / mg * 0.35     # 0.35 m per weight
        for q in range(len(frames)):
            col = cmap(q / max(1, len(frames) - 1))
            a0.plot(p_h[q, 0], p_h[q, 1], 'o', color=col, ms=4, mec='k', mew=0.5)
            if np.linalg.norm(Fh[q]) > 0.02:
                a0.annotate('', xy=(p_h[q, 0] + Fh[q, 0], p_h[q, 1] + Fh[q, 1]), xytext=(p_h[q, 0], p_h[q, 1]),
                            arrowprops=dict(arrowstyle='->', color=col, lw=1.4))
        y = T[:n + 1, j, 7]; a = np.abs(T[:n + 1, j, 9])
        piv = y + HL * np.cos(a) - hz * np.sin(a)
        a0.plot(piv, np.full_like(piv, z_top + 0.01), 'r.', ms=3)
        a0.plot([piv[0]], [z_top + 0.01], 'r|', ms=14, mew=2)
        a0.plot([piv[-1]], [z_top + 0.01], 'r|', ms=14, mew=2)
        a0.set_xlim(yn - 0.05, ye + 0.05); a0.set_ylim(z_top - 0.1, z_top + 1.05)
        a0.set_aspect('equal')
        ttl = (f'grasp {HL - float(env.b_gp[0, int(v), 1]):.2f} m from the pivot' if args.axis == 'grasp'
               else f'{args.axis}={v:g}{unit}')
        a0.set_title(f'{ttl}: typical episode, one outline every {args.every:g} s\n'
                     f'(takes {n * env.cfg.dt:.1f} s; pivot corner moved {piv.max() - piv.min():.2f} m; '
                     f'arrows = hand force, 0.35 m per weight)', fontsize=9)
        a0.set_xlabel('along the table length (m)'); a0.set_ylabel('height above arm base (m)')
        # ---- bottom: all successes, pivot corner y vs tilt
        a1 = axs[1, k]
        for (ang, pv) in tracks:
            a1.plot(ang, pv, color='tab:blue', alpha=0.15, lw=0.8)
        a1.axhline(0.0, color='k', lw=0.6, ls='--')
        a1.set_xlim(0, 180); a1.set_ylim(-0.9, 0.5)
        a1.set_xlabel('|tilt| (deg)'); a1.set_ylabel('pivot corner position (m)')
        a1.set_title(f'all {len(idx)} successes: pivot corner vs tilt', fontsize=9)
        a1.text(0.03, 0.05, f'centre moved {np.median(disp):+.2f} m (median; pure pivot +{2 * HL:.2f})\n'
                f'pivot excursion {np.median(exc):.2f} m (median)\n'
                f'{100 * np.mean(exc > 0.3):.0f}% of episodes slide > 0.3 m',
                transform=a1.transAxes, fontsize=8, va='bottom',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
        a1.grid(alpha=0.3)
        summary.append((v, len(idx), float(np.median(disp)), float(np.percentile(disp, 25)),
                        float(np.percentile(disp, 75)), float(np.median(exc)),
                        float(np.mean(exc > 0.3))))
    fig.suptitle('Task 1 flip in the plane of motion (side view along the pivot line)')
    fig.tight_layout()
    fig.savefig(args.out + '.png', dpi=130)
    with open(args.out + '.md', 'w') as fh:
        fh.write(f'| {args.axis} | successes | net centre displacement median (m) | IQR | pivot excursion median (m) | share of episodes with pivot excursion > 0.3 m |\n|---|---|---|---|---|---|\n')
        for r in summary:
            fh.write(f'| {r[0]:g} | {r[1]} | {r[2]:+.2f} | {r[3]:+.2f}..{r[4]:+.2f} | {r[5]:.2f} | {r[6]:.2f} |\n')
    print(open(args.out + '.md').read())


if __name__ == '__main__':
    main()
