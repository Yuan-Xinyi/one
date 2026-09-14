"""Critic dataset for the table-edge unloading scenario.

One sample = (task, candidate) with candidate = grasp x IK branch,
labelled by whether our tracking controller completes the push /
pivot / settle motion from it.

    python -m drag.takatsuru_dataset --out drag/data/tk_train.npz \
        --tasks 600 --seed 21
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .takatsuru_rig import Scene, sample_tasks


def build(n_tasks, seed, k_branch, chunk=60):
    FT, FS, LC, LF, TID = [], [], [], [], []
    base = 0
    for c0 in range(0, n_tasks, chunk):
        n = min(chunk, n_tasks - c0)
        tasks = sample_tasks(n, seed + c0)
        sc_ = Scene(tasks, k_branch=k_branch)
        q0, cnt = sc_.ik_branches()
        frac, peak = sc_.rollout(q0)
        T, G, K = sc_.T, sc_.G, sc_.K
        ft = sc_.task_feats().repeat_interleave(G * K, dim=0)
        fs = sc_.cand_feats(q0)
        valid = ~torch.isnan(q0.reshape(-1, 7)[:, 0])
        comp = (frac.reshape(-1) >= 0.999)
        tid = (torch.arange(T * G * K, device=frac.device)
               // (G * K)) + base
        FT.append(ft[valid].cpu().numpy())
        FS.append(fs[valid].cpu().numpy())
        LC.append(comp[valid].cpu().numpy())
        LF.append(frac.reshape(-1)[valid].cpu().numpy())
        TID.append(tid[valid].cpu().numpy())
        base += n
        print(f'  {c0}..{c0+n}: {int(valid.sum())} cands, '
              f'complete {float(comp[valid].float().mean()):.3f}, '
              f'per-task any '
              f'{float((frac >= 0.999).view(T, -1).any(1).float().mean()):.3f}')
    return (np.concatenate(FT), np.concatenate(FS),
            np.concatenate(LC), np.concatenate(LF),
            np.concatenate(TID))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--tasks', type=int, default=600)
    ap.add_argument('--seed', type=int, default=21)
    ap.add_argument('--k', type=int, default=3)
    args = ap.parse_args()
    ft, fs, lc, lf, tid = build(args.tasks, args.seed, args.k)
    np.savez_compressed(args.out, task_feat=ft, seed_feat=fs,
                        complete=lc, frac=lf, task_id=tid)
    print(f'{len(lc)} samples over {tid.max()+1} tasks -> {args.out}')


if __name__ == '__main__':
    main()
