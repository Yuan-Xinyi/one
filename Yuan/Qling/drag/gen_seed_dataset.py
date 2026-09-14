"""Dataset for the seed-selection critic.

One sample = (task, seed) -> outcome under the FIXED classical
controller. Features are strictly decision-time quantities: no
rollout, no peeking at the future of the episode.

TASK features (arm-independent, all closed form):
    - sampled tilt profile phi(u) along the path (P points)
    - required hand-force magnitude profile |F_h(u)| / F_ref
    - terrain height profile z(u) relative to the start
    - path length, folds crossed, plan-x of the path

SEED features (at the start configuration q0 only):
    - q0 normalized to joint range, plus sin/cos
    - per-joint torque ratio |tau_j| / tau_max_j at waypoint 0
    - manipulability (log det J J^T) and min singular value
    - joint-limit margin

LABELS:
    - completed (bool): the classical controller tracked the whole
      path without a torque violation or tracking loss
    - realized fraction (float)

Usage:
    python -m drag.gen_seed_dataset --out drag/data/seeds_train.npz \
        --tasks 1200 --seed 11 --mass 10 --scale 0.8
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .torque_corridor import (Rig, make_tasks, ee_pose, pose_error,
                              TAU_RATED, DEV, BODY_R)
from . import force_model as fm

P_PROF = 12                 # profile samples along the path
F_REF = 60.0                # force normalizer (N)


def task_features(rig):
    """(T, 3*P + 3) decision-time task descriptor."""
    T = rig.T
    idx = torch.linspace(0, 1, P_PROF, device=DEV)
    wp = (idx.view(1, -1) * (rig.n_wp.view(-1, 1) - 1)).long()
    ar = torch.arange(T, device=DEV).view(-1, 1)
    phi = rig.ph[ar, wp]                              # (T, P)
    zc = rig.zc[ar, wp]
    zrel = zc - zc[:, :1]
    zeros = torch.zeros_like(phi)
    ones = torch.ones_like(phi)
    d_up = fm.inplane_dirs(phi.reshape(-1), zeros.reshape(-1),
                           ones.reshape(-1), [0.0])[:, 0]
    f = fm.drag_force(rig.mass, phi.reshape(-1), zeros.reshape(-1),
                      ones.reshape(-1), d_up, fm.MU_DEFAULT)
    f = f.view(T, P_PROF) / F_REF
    extra = torch.stack([
        (rig.ug[:, -1] - rig.ug[:, 0]).abs() / 0.4,
        rig.folds.to(DEV).float() / 3.0,
        rig.xs / 0.25], dim=1)
    return torch.cat([phi / 0.8, zrel / 0.1, f, extra], dim=1)


def seed_features(rig, q0, tau_scale):
    """(B, 7*3 + 3) start-configuration descriptor."""
    B = q0.shape[0]
    lo = rig.kin.lmt_lo.to(DEV)
    hi = rig.kin.lmt_up.to(DEV)
    qn = (2 * (q0 - lo) / (hi - lo) - 1).clamp(-1, 1)
    p, R, J = rig._fk(q0)
    rep = B // rig.T
    tid = torch.arange(B, device=DEV) // rep
    W6 = torch.zeros((B, 6), device=DEV)
    W6[:, :3] = rig.wrench(0)[tid]
    tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
    ratio = tau.abs() / (TAU_RATED.to(DEV) * tau_scale)
    JJt = J @ J.transpose(-1, -2)
    logdet = torch.logdet(JJt + 1e-9 * torch.eye(6, device=DEV)
                          ).nan_to_num(-20.0)
    svals = torch.linalg.svdvals(J)
    jl = (1 - qn.abs()).amin(dim=1)
    return torch.cat([qn, torch.sin(q0), ratio.clamp(max=3.0),
                      torch.stack([logdet / 10.0, svals[:, -1],
                                   jl], dim=1)], dim=1)


def build(n_tasks, seed, mass, scale, k_seeds, chunk=200):
    feats_t, feats_s, lab_c, lab_f, tids = [], [], [], [], []
    base = 0
    for c0 in range(0, n_tasks, chunk):
        n = min(chunk, n_tasks - c0)
        trajs, nw = make_tasks(n, seed=seed + c0)
        rig = Rig(trajs, nw, k_seeds=k_seeds)
        rig.mass = mass
        sols, n_found = rig.ik_seeds()
        q0 = sols.reshape(-1, 7)
        valid = ~torch.isnan(q0[:, 0])
        q0f = torch.nan_to_num(q0, nan=0.0)
        frac, vj = rig.rollout(q0f, 'minq', scale)
        ft = task_features(rig)                      # (T, Ft)
        fs = seed_features(rig, q0f, scale)          # (T*K, Fs)
        ft_rep = ft.repeat_interleave(k_seeds, dim=0)
        keep = valid
        feats_t.append(ft_rep[keep].cpu().numpy())
        feats_s.append(fs[keep].cpu().numpy())
        lab_f.append(frac[keep].cpu().numpy())
        lab_c.append((frac[keep] >= 0.999).cpu().numpy())
        tid = (torch.arange(q0.shape[0], device=DEV) // k_seeds
               + base)
        tids.append(tid[keep].cpu().numpy())
        base += n
        print(f'  chunk {c0}..{c0+n}: kept {int(keep.sum())}/'
              f'{q0.shape[0]}, complete '
              f'{float((frac[keep] >= 0.999).float().mean()):.3f}')
    return (np.concatenate(feats_t), np.concatenate(feats_s),
            np.concatenate(lab_c), np.concatenate(lab_f),
            np.concatenate(tids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--tasks', type=int, default=1200)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--mass', type=float, default=10.0)
    ap.add_argument('--scale', type=float, default=0.8)
    ap.add_argument('--k', type=int, default=8)
    args = ap.parse_args()
    ft, fs, lc, lf, tid = build(args.tasks, args.seed, args.mass,
                                args.scale, args.k)
    np.savez_compressed(args.out, task_feat=ft, seed_feat=fs,
                        complete=lc, frac=lf, task_id=tid,
                        mass=args.mass, scale=args.scale, k=args.k)
    print(f'{len(lc)} samples over {tid.max()+1} tasks -> {args.out}')
    print(f'  positive rate {lc.mean():.3f}; per-task any-success '
          f'{np.mean([lc[tid == t].any() for t in np.unique(tid)]):.3f}')


if __name__ == '__main__':
    main()
