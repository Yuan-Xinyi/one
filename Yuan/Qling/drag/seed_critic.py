"""Critic for start-configuration (seed) selection.

Trains a scorer f(task_feat, seed_feat) -> P(the classical controller
completes the path from this seed). At deployment the K candidate
seeds of a task are scored in one forward pass and the argmax is
executed -- the same interface the drag line uses when its value head
picks a grasp at reset, but supervised by REALIZED OUTCOMES instead of
bootstrapped values (the drag line's initial-value selector captured
only a sixth of its oracle gap; outcome supervision is the fix).

Two heads, jointly trained:
    - completion logit (BCE), the deployment score
    - realized fraction (MSE), an auxiliary that densifies the signal
      on tasks where nothing completes

Listwise refinement: within each task the logits are additionally
trained with a softmax cross-entropy against the set of successful
seeds, which directly optimizes "the argmax is a good seed" rather
than per-sample calibration.

Usage:
    python -m drag.seed_critic --train drag/data/seeds_train.npz \
        --eval drag/data/seeds_eval.npz --out drag/runs/critic
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn


class Critic(nn.Module):
    def __init__(self, d_task, d_seed, hidden=256):
        super().__init__()
        self.task = nn.Sequential(
            nn.Linear(d_task, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU())
        self.seed = nn.Sequential(
            nn.Linear(d_seed, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2))

    def forward(self, ft, fs):
        h = torch.cat([self.task(ft), self.seed(fs)], dim=1)
        out = self.head(h)
        return out[:, 0], out[:, 1]          # logit, frac


def load(path, dev):
    d = np.load(path)
    return (torch.tensor(d['task_feat'], dtype=torch.float32,
                         device=dev),
            torch.tensor(d['seed_feat'], dtype=torch.float32,
                         device=dev),
            torch.tensor(d['complete'], dtype=torch.float32,
                         device=dev),
            torch.tensor(d['frac'], dtype=torch.float32, device=dev),
            torch.tensor(d['task_id'], dtype=torch.long, device=dev))


def group_index(tid):
    """Rows grouped by task id -> (n_tasks, max_k) index + mask."""
    uniq, inv = torch.unique(tid, return_inverse=True)
    counts = torch.bincount(inv)
    K = int(counts.max())
    idx = torch.zeros((len(uniq), K), dtype=torch.long,
                      device=tid.device)
    mask = torch.zeros((len(uniq), K), dtype=torch.bool,
                       device=tid.device)
    fill = torch.zeros(len(uniq), dtype=torch.long, device=tid.device)
    order = torch.arange(len(tid), device=tid.device)
    for r, g in zip(order.tolist(), inv.tolist()):
        k = int(fill[g])
        idx[g, k] = r
        mask[g, k] = True
        fill[g] += 1
    return idx, mask


def evaluate(model, ft, fs, comp, tid, tag=''):
    model.eval()
    with torch.no_grad():
        logit, _ = model(ft, fs)
    idx, mask = group_index(tid)
    c = comp[idx] * mask
    s = torch.where(mask, logit[idx], torch.full_like(logit[idx],
                                                      -1e9))
    pick = s.argmax(dim=1)
    ar = torch.arange(idx.shape[0], device=ft.device)
    critic = c[ar, pick].mean()
    rand = (c.sum(dim=1) / mask.sum(dim=1)).mean()
    oracle = (c.sum(dim=1) > 0).float().mean()
    first = c[:, 0].mean()
    print(f'{tag}first-seed {first:.3f}  random {rand:.3f}  '
          f'critic {critic:.3f}  oracle {oracle:.3f}  '
          f'captured {(critic - rand) / (oracle - rand + 1e-9):.3f}')
    model.train()
    return float(critic), float(rand), float(oracle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--eval', required=True)
    ap.add_argument('--out', default='drag/runs/critic')
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--w-list', type=float, default=1.0)
    ap.add_argument('--w-frac', type=float, default=0.5)
    args = ap.parse_args()
    dev = 'cuda'
    ft, fs, comp, frac, tid = load(args.train, dev)
    eft, efs, ecomp, efrac, etid = load(args.eval, dev)
    # normalize features on the training split
    mu_t, sd_t = ft.mean(0), ft.std(0).clamp_min(1e-6)
    mu_s, sd_s = fs.mean(0), fs.std(0).clamp_min(1e-6)
    ftn, fsn = (ft - mu_t) / sd_t, (fs - mu_s) / sd_s
    eftn, efsn = (eft - mu_t) / sd_t, (efs - mu_s) / sd_s
    model = Critic(ft.shape[1], fs.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs)
    idx, mask = group_index(tid)
    bce = nn.BCEWithLogitsLoss()
    best = -1.0
    for ep in range(args.epochs):
        logit, pf = model(ftn, fsn)
        loss = bce(logit, comp) + args.w_frac * ((pf - frac) ** 2).mean()
        if args.w_list > 0:
            lg = torch.where(mask, logit[idx],
                             torch.full_like(logit[idx], -1e9))
            tgt = comp[idx] * mask
            has = tgt.sum(dim=1) > 0
            if has.any():
                logp = torch.log_softmax(lg[has], dim=1)
                p = tgt[has] / tgt[has].sum(dim=1, keepdim=True)
                loss = loss + args.w_list * (-(p * logp).sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (ep + 1) % 50 == 0:
            print(f'ep {ep+1:4d} loss {float(loss):.4f}   ', end='')
            c, r, o = evaluate(model, eftn, efsn, ecomp, etid,
                               tag='eval: ')
            if c > best:
                best = c
                torch.save(dict(sd=model.state_dict(),
                                mu_t=mu_t, sd_t=sd_t, mu_s=mu_s,
                                sd_s=sd_s,
                                d_task=ft.shape[1],
                                d_seed=fs.shape[1]),
                           args.out + '_best.pt')
    print(f'best eval critic success {best:.3f} -> {args.out}_best.pt')


if __name__ == '__main__':
    main()
