"""Behaviour vs plate mass from the recorded episodes
(drag/runs/trend/mass_*.npz, written by eval_manifold --record):
per frame the tilt, tilt rate, resting hand force / weight, peak joint
torque ratio and contact count are recomputed with the env's statics.

    python -m drag.trend_analysis --config drag/config_task1_flip.yaml \
        --files drag/runs/trend/mass_2.5.npz ... --out drag/runs/trend/trend
"""
import matplotlib  # noqa: F401
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import argparse  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from .slab_manifold_env import (SlabManifoldEnv, SlabManifoldConfig,  # noqa: E402
                                TERR_COLS, MASS)


def analyse(env, d):
    dev = env.device
    T = d['q'].shape[0]
    # patch task 0 with the recorded geometry / mass / grasp point
    env.b_meta[0, TERR_COLS] = torch.tensor(d['terr'], dtype=torch.float32,
                                            device=dev)
    env.b_meta[0, MASS] = float(d['mass'])
    env.b_gp[0, 0] = torch.tensor(d['gp'], dtype=torch.float32, device=dev)
    task = torch.zeros(T, dtype=torch.long, device=dev)
    grasp = torch.zeros(T, dtype=torch.long, device=dev)
    q = torch.tensor(d['q'], dtype=torch.float32, device=dev)
    if q.shape[1] < env.n:
        q = torch.cat([q, torch.zeros(T, env.n - q.shape[1], device=dev)], 1)
    y = torch.tensor(d['y'], dtype=torch.float32, device=dev)
    phi = torch.tensor(d['phi'], dtype=torch.float32, device=dev)
    with torch.no_grad():
        F, feas, cpts, nrms, nc, Zs, ctr = env._statics(
            task, grasp, y, phi, torch.zeros((T, 2), device=dev))
        p, R, J, _ = env._fk(q)
        tau = env._tau(J, env._arm_wrench(F))
        ratio = (tau.abs() / env._tau_max(task)).amax(dim=1)
    mg = float(d['mass']) * 9.81
    t = np.arange(T) * env.cfg.dt
    phi_deg = np.degrees(d['phi'])
    rate = np.gradient(np.abs(phi_deg), env.cfg.dt)
    return dict(t=t, phi=phi_deg, rate=rate,
                F=(F.norm(dim=1) / mg).cpu().numpy(),
                ratio=ratio.cpu().numpy(), nc=nc.cpu().numpy(),
                feas=feas.cpu().numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--files', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    kw = yaml.safe_load(open(args.config))['env']
    kw.pop('kind', None)
    kw.update(n_envs=1, n_bank=1, start_mode='wp0', seed=1)
    env = SlabManifoldEnv(SlabManifoldConfig(**kw))

    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    rows = []
    for f in args.files:
        d = np.load(f)
        r = analyse(env, d)
        m = float(d['mass'])
        lab = f'{m:g} kg'
        axs[0, 0].plot(r['t'], r['phi'], label=lab)
        axs[0, 1].plot(np.abs(r['phi']), r['rate'], label=lab)
        axs[1, 0].plot(np.abs(r['phi']), r['F'], label=lab)
        axs[1, 1].plot(np.abs(r['phi']), r['ratio'], label=lab)
        # where the arm is slowest (torque-bound region)
        a = np.abs(r['phi'])
        mid = (a > 20) & (a < 160)
        i_slow = int(np.argmin(np.where(mid, r['rate'], np.inf)))
        i_peak = int(np.argmax(r['ratio']))
        rows.append((m, r['t'][-1], float(np.mean(r['rate'][mid])),
                     a[i_slow], float(r['rate'][i_slow]),
                     a[i_peak], float(r['ratio'][i_peak]),
                     float(r['F'].max()), float((r['nc'] == 2).mean())))
    axs[0, 0].set_xlabel('time (s)'); axs[0, 0].set_ylabel('tilt (deg)')
    axs[0, 1].set_xlabel('|tilt| (deg)'); axs[0, 1].set_ylabel('tilt rate (deg/s)')
    axs[1, 0].set_xlabel('|tilt| (deg)'); axs[1, 0].set_ylabel('resting hand force / weight')
    axs[1, 1].set_xlabel('|tilt| (deg)'); axs[1, 1].set_ylabel('peak joint torque ratio')
    axs[1, 1].axhline(1.0, color='k', lw=0.8, ls='--')
    for a in axs.flatten():
        a.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=8)
    fig.suptitle('Task 1 flip: recorded episodes of the mass-family policy vs plate mass')
    fig.tight_layout()
    fig.savefig(args.out + '.png', dpi=130)
    with open(args.out + '.md', 'w') as fh:
        fh.write('| mass (kg) | duration (s) | mean rate 20-160 deg (deg/s) | slowest at (deg) | rate there | peak torque ratio at (deg) | peak ratio | max F/mg | two-contact share |\n|---|---|---|---|---|---|---|---|---|\n')
        for r in rows:
            fh.write('| ' + ' | '.join(f'{x:.2f}' if isinstance(x, float) else str(x) for x in r) + ' |\n')
    print(open(args.out + '.md').read())


if __name__ == '__main__':
    main()
