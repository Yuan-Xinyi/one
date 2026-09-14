"""Export a contrastive table-edge unloading episode: the grasp the
reference pipeline tries first (sequential order) versus the one our
critic selects, on the same task.

    python -m drag.takatsuru_demo --seed 70001 --tasks 60
"""
from __future__ import annotations

import argparse

import matplotlib                                    # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import torch

from .takatsuru_rig import Scene, sample_tasks, N_WP, DEV
from .torque_corridor import TAU_RATED, pose_error
from .seed_critic import Critic


def trace(scene, q_start, ti, gi):
    """Track one candidate, recording q and the torque ratio."""
    kin = scene.kin
    lo, hi = kin.lmt_lo.to(DEV), kin.lmt_up.to(DEV)
    tau_max = TAU_RATED.to(DEV) * scene.tau_scale
    q = q_start.clone().unsqueeze(0)
    qs, rs = [q[0].cpu().numpy()], []
    over_at = -1
    for w in range(N_WP - 1):
        p_d = scene.p_ee[ti, gi, w + 1].unsqueeze(0)
        R_d = scene.R_ee[ti, gi, w + 1].unsqueeze(0)
        p, R, J, _ = kin.tcp_fk_jac(q)
        e = pose_error(p, R, p_d, R_d)
        q_new = (q + (torch.linalg.pinv(J) @ e.unsqueeze(-1)
                      ).squeeze(-1).clamp(-0.15, 0.15)).clamp(lo, hi)
        W6 = torch.zeros((1, 6), device=DEV)
        W6[:, :3] = scene.F_hand[ti, w].unsqueeze(0)
        p2, R2, J2, _ = kin.tcp_fk_jac(q_new)
        tau = (J2.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
        r = float((tau.abs() / tau_max).amax())
        lost = float(pose_error(p2, R2, p_d, R_d).norm()) > 0.02
        rs.append(r)
        if (r > 1.0 or lost) and over_at < 0:
            over_at = len(qs)
            break
        q = q_new
        qs.append(q[0].cpu().numpy())
    return np.array(qs), np.array(rs), over_at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=int, default=60)
    ap.add_argument('--seed', type=int, default=70001)
    ap.add_argument('--critic', default='drag/runs/tk_critic_best.pt')
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--out', default='drag/runs/tk_demo')
    args = ap.parse_args()

    tasks = sample_tasks(args.tasks, args.seed)
    scene = Scene(tasks, k_branch=args.k)
    q0, cnt = scene.ik_branches()
    ck = torch.load(args.critic, map_location=DEV)
    model = Critic(ck['d_task'], ck['d_seed']).to(DEV)
    model.load_state_dict(ck['sd'])
    model.eval()
    C = scene.G * scene.K
    ft = scene.task_feats().repeat_interleave(C, dim=0)
    fs = scene.cand_feats(q0)
    with torch.no_grad():
        logit, _ = model((ft - ck['mu_t']) / ck['sd_t'],
                         (fs - ck['mu_s']) / ck['sd_s'])
    valid = ~torch.isnan(q0.reshape(-1, 7)[:, 0])
    logit = torch.where(valid, logit, torch.full_like(logit, -1e9))
    frac, _ = scene.rollout(q0)
    comp = (frac.reshape(scene.T, C) >= 0.999)
    pick = logit.view(scene.T, C).argmax(dim=1)
    ar = torch.arange(scene.T, device=DEV)
    # sequential-trial candidate = grasp 0, branch 0 (index 0)
    seq_ok = comp[:, 0]
    critic_ok = comp[ar, pick]
    frac_k = frac.reshape(scene.T, C)
    cand = (critic_ok & ~seq_ok)
    if not bool(cand.any()):
        print('no contrastive task found')
        return
    # prefer the sequential attempt getting furthest before failing
    sc_score = torch.where(cand, frac_k[:, 0],
                           torch.full_like(frac_k[:, 0], -1.0))
    i = int(sc_score.argmax())
    kc = int(pick[i])
    print(f'task {i}: critic picks candidate {kc} '
          f'(grasp {kc // scene.K}, branch {kc % scene.K}); '
          f'sequential first candidate stops at '
          f'{float(frac_k[i, 0]):.2f}')
    for tag, c in (('critic', kc), ('sequential', 0)):
        gi, bi = c // scene.K, c % scene.K
        qs, rs, over = trace(scene, q0[i, gi, bi], i, gi)
        np.savez(f'{args.out}_{tag}.npz', q=qs, ratio=rs,
                 over_at=over, yc=scene.yc[i].cpu().numpy(),
                 zc=scene.zc[i].cpu().numpy(),
                 ph=scene.ph[i].cpu().numpy(),
                 x0=float(scene.x0[i]), grasp=gi, branch=bi)
        print(f'  {tag}: grasp {gi} branch {bi}, {len(qs)} frames, '
              f'over_at {over}')
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for tag, col, lab in (('critic', 'tab:blue',
                           'critic-selected grasp + branch'),
                          ('sequential', 'tab:red',
                           'sequential trial, first candidate')):
        d = np.load(f'{args.out}_{tag}.npz')
        r = d['ratio']
        ax.plot(np.linspace(0, len(r) / (N_WP - 1), len(r)), r,
                color=col, lw=2, label=lab)
        if int(d['over_at']) >= 0:
            ax.axvline(len(r) / (N_WP - 1), color=col, ls=':', lw=1.5)
    ax.axhline(1.0, color='k', ls='--', lw=1.2, label='torque limit')
    ax.set_xlabel('fraction of the push / pivot / settle motion')
    ax.set_ylabel('peak joint torque / limit')
    ax.set_ylim(0, 1.6)
    ax.set_xlim(0, 1.02)
    ax.set_title('table-edge unloading, 10 kg slab', fontsize=11)
    ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(f'{args.out}_torque.png', dpi=170)
    print(f'wrote {args.out}_torque.png')


if __name__ == '__main__':
    main()
