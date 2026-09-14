"""Demo: the critic picks the start configuration that survives the
torque corridor, on tasks where a randomly chosen branch does not.

Rolls the held-out tasks with every candidate seed, scores the seeds
with the trained critic, and exports the most contrastive episodes
(critic-picked completes, first/random branch fails) as npz + a
torque-margin figure.

Usage:
    python -m drag.demo_seed_critic --critic drag/runs/critic_best.pt \
        --tasks 200 --seed 90001 --out drag/runs/demo_critic
"""
from __future__ import annotations

import argparse

import matplotlib                                    # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import torch

from .torque_corridor import (Rig, make_tasks, ee_pose, pose_error,
                              TAU_RATED, DEV)
from .gen_seed_dataset import task_features, seed_features
from .seed_critic import Critic


def rollout_record(rig, q0, tau_scale):
    """Rollout keeping the joint trajectory and per-step torque
    ratio. q0: (B,7) with B = T*K."""
    B = q0.shape[0]
    q = q0.clone()
    alive = torch.ones(B, dtype=torch.bool, device=DEV)
    lo, hi = rig.kin.lmt_lo.to(DEV), rig.kin.lmt_up.to(DEV)
    tau_max = TAU_RATED.to(DEV) * tau_scale
    rep = B // rig.T
    tid = torch.arange(B, device=DEV) // rep
    qs = [q.clone()]
    ratios = []
    frac = torch.zeros(B, device=DEV)
    for w in range(rig.n_wp_max - 1):
        p_d, R_d = ee_pose(rig.xs[tid], rig.ug[tid, w + 1],
                           rig.zc[tid, w + 1], rig.ph[tid, w + 1], DEV)
        p, R, J = rig._fk(q)
        e = pose_error(p, R, p_d, R_d)
        dq = (torch.linalg.pinv(J) @ e.unsqueeze(-1)).squeeze(-1)
        q_new = (q + dq.clamp(-0.15, 0.15)).clamp(lo, hi)
        W6 = torch.zeros((B, 6), device=DEV)
        W6[:, :3] = rig.wrench(w)[tid]
        p2, R2, J2 = rig._fk(q_new)
        tau = (J2.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
        r = (tau.abs() / tau_max).amax(dim=1)
        over = r > 1.0
        e2 = pose_error(p2, R2, p_d, R_d)
        lost = e2.norm(dim=1) > 0.02
        fail = (over | lost) & alive & (w < rig.n_wp[tid] - 1)
        alive = alive & ~fail
        prog = ((w + 1) / (rig.n_wp[tid] - 1).clamp(min=1)
                ).clamp(max=1.0).float()
        frac = torch.where(alive, prog, frac)
        q = torch.where(alive.unsqueeze(1), q_new, q)
        qs.append(q.clone())
        ratios.append(torch.where(alive, r, torch.full_like(r,
                                                            float('nan'))))
    return (torch.stack(qs), torch.stack(ratios), frac,
            frac >= 0.999)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--critic', default='drag/runs/critic_best.pt')
    ap.add_argument('--tasks', type=int, default=200)
    ap.add_argument('--seed', type=int, default=90001)
    ap.add_argument('--mass', type=float, default=10.0)
    ap.add_argument('--scale', type=float, default=0.8)
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--out', default='drag/runs/demo_critic')
    ap.add_argument('--n-demo', type=int, default=2)
    args = ap.parse_args()

    ck = torch.load(args.critic, map_location=DEV)
    model = Critic(ck['d_task'], ck['d_seed']).to(DEV)
    model.load_state_dict(ck['sd'])
    model.eval()

    trajs, nw = make_tasks(args.tasks, seed=args.seed)
    rig = Rig(trajs, nw, k_seeds=args.k)
    rig.mass = args.mass
    sols, n_found = rig.ik_seeds()
    q0 = torch.nan_to_num(sols.reshape(-1, 7), nan=0.0)
    valid = ~torch.isnan(sols[:, :, 0]).reshape(-1)

    ft = task_features(rig).repeat_interleave(args.k, dim=0)
    fs = seed_features(rig, q0, args.scale)
    ftn = (ft - ck['mu_t']) / ck['sd_t']
    fsn = (fs - ck['mu_s']) / ck['sd_s']
    with torch.no_grad():
        logit, _ = model(ftn, fsn)
    logit = torch.where(valid, logit, torch.full_like(logit, -1e9))

    qs, ratios, frac, comp = rollout_record(rig, q0, args.scale)
    T, K = rig.T, args.k
    comp_k = comp.view(T, K)
    frac_k = frac.view(T, K)
    pick = logit.view(T, K).argmax(dim=1)
    ar = torch.arange(T, device=DEV)
    first_ok = comp_k[:, 0]
    critic_ok = comp_k[ar, pick]
    print(f'held-out {T} tasks | first-seed '
          f'{float(first_ok.float().mean()):.3f}  random '
          f'{float(comp_k.float().mean()):.3f}  critic '
          f'{float(critic_ok.float().mean()):.3f}  oracle '
          f'{float(comp_k.any(1).float().mean()):.3f}')

    # contrastive demos: critic completes, branch 0 fails MIDWAY --
    # an immediate failure looks like a bad IK solution rather than a
    # corridor, so prefer runs that look fine and then hit the wall
    mid = 1.0 - (frac_k[:, 0] - 0.45).abs()
    score = torch.where(critic_ok & ~first_ok, mid,
                        torch.full_like(frac, -1e9)[:T])
    order = score.argsort(descending=True)
    seen = set()
    picks = []
    for i in order.tolist():
        if score[i] < -1e8:
            break
        picks.append(i)
        if len(picks) >= args.n_demo:
            break
    prog = np.linspace(0, 1, rig.n_wp_max - 1)
    for r_, i in enumerate(picks):
        kc = int(pick[i])
        row_c = i * K + kc
        row_r = i * K + 0
        n_wp = int(rig.n_wp[i])
        np.savez(f'{args.out}_{r_}.npz',
                 q_critic=qs[:n_wp, row_c].cpu().numpy(),
                 q_random=qs[:n_wp, row_r].cpu().numpy(),
                 ratio_critic=ratios[:n_wp - 1, row_c].cpu().numpy(),
                 ratio_random=ratios[:n_wp - 1, row_r].cpu().numpy(),
                 ug=rig.ug[i, :n_wp].cpu().numpy(),
                 zc=rig.zc[i, :n_wp].cpu().numpy(),
                 ph=rig.ph[i, :n_wp].cpu().numpy(),
                 x=float(rig.xs[i]), mass=args.mass,
                 scale=args.scale,
                 knots=np.stack([trajs[i]['ug'], trajs[i]['dz']],
                                axis=1),
                 terr_knots=trajs[i]['terr_knots'],
                 frac_random=float(frac_k[i, 0]))
        fig, ax = plt.subplots(figsize=(7, 3.6))
        pr = np.linspace(0, 1, n_wp - 1)
        ax.axhline(1.0, color='k', ls='--', lw=1.2,
                   label='joint torque limit')
        ax.plot(pr, ratios[:n_wp - 1, row_c].cpu().numpy(),
                color='tab:blue', lw=2,
                label='critic-selected start configuration')
        rr = ratios[:n_wp - 1, row_r].cpu().numpy()
        ax.plot(pr, rr, color='tab:red', lw=2,
                label='default (first) branch')
        bad = np.where(~np.isfinite(rr))[0]
        if len(bad):
            ax.axvline(pr[bad[0]], color='tab:red', ls=':', lw=1.5)
            ax.text(pr[bad[0]], 1.15, ' fails here', color='tab:red',
                    fontsize=9, va='bottom')
        ax.set_xlabel('fraction of the object path')
        ax.set_ylabel('peak joint torque / limit')
        ax.set_ylim(0, 1.6)
        ax.set_title(f'{args.mass:.0f} kg drag, torque margin '
                     f'(task {i})', fontsize=11)
        ax.legend(fontsize=8, loc='lower right')
        fig.tight_layout()
        fig.savefig(f'{args.out}_{r_}_torque.png', dpi=170)
        plt.close(fig)
        print(f'  demo{r_}: task {i} critic-branch {kc} completes; '
              f'branch 0 stops at {float(frac_k[i,0]):.2f} '
              f'-> {args.out}_{r_}.npz + _torque.png')


if __name__ == '__main__':
    main()
