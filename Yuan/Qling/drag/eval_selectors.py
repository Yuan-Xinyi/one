"""Selector ablation on held-out tasks.

Compares, on identical tasks and identical candidate seeds:
    first / random      no selection
    min-torque          lowest peak |tau|/tau_max at the START pose
                        (the obvious closed-form heuristic; if the
                        critic only matched this, it would add nothing)
    max-manip           highest manipulability at the start pose
    max-jl              largest joint-limit margin at the start pose
    prefix-rollout      simulate 25% of the path, pick the survivor
                        with the lowest peak torque (costs K partial
                        rollouts at deployment)
    critic              one forward pass, no simulation
    oracle              best of K (upper bound of any selector)

Usage:
    python -m drag.eval_selectors --critic drag/runs/critic_best.pt \
        --tasks 400 --seed 90001
"""
from __future__ import annotations

import argparse

import torch

from .torque_corridor import Rig, make_tasks, DEV
from .gen_seed_dataset import task_features, seed_features
from .seed_critic import Critic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--critic', default='drag/runs/critic_best.pt')
    ap.add_argument('--tasks', type=int, default=400)
    ap.add_argument('--seed', type=int, default=90001)
    ap.add_argument('--mass', type=float, default=10.0)
    ap.add_argument('--scale', type=float, default=0.8)
    ap.add_argument('--k', type=int, default=8)
    args = ap.parse_args()

    trajs, nw = make_tasks(args.tasks, seed=args.seed)
    rig = Rig(trajs, nw, k_seeds=args.k)
    rig.mass = args.mass
    sols, _ = rig.ik_seeds()
    q0 = torch.nan_to_num(sols.reshape(-1, 7), nan=0.0)
    valid = ~torch.isnan(sols[:, :, 0]).reshape(-1)
    T, K = rig.T, args.k

    frac, _ = rig.rollout(q0, 'minq', args.scale)
    comp = (frac >= 0.999) & valid
    comp_k = comp.view(T, K).float()

    fs = seed_features(rig, q0, args.scale)
    # seed_features layout: [qn(7), sin q(7), ratio(7), logdet,
    #                        smin, jl]
    ratio_peak = fs[:, 14:21].amax(dim=1)
    logdet = fs[:, 21]
    jl = fs[:, 23]

    rand = float(comp_k.mean())
    orc = float((comp_k.sum(1) > 0).float().mean())

    def report(name, score):
        s = torch.where(valid, score, torch.full_like(score, -1e9))
        pick = s.view(T, K).argmax(dim=1)
        ar = torch.arange(T, device=DEV)
        v = float(comp_k[ar, pick].mean())
        cap = (v - rand) / (orc - rand + 1e-9)
        print(f'{name:16s} {v:.3f}   captured {cap:+.3f}')
        return v

    print(f'held-out {T} tasks, mass {args.mass} kg, '
          f'tau scale {args.scale}')
    print(f'{"first-seed":16s} {float(comp_k[:, 0].mean()):.3f}')
    print(f'{"random":16s} {rand:.3f}')
    report('min-torque', -ratio_peak)
    report('max-manip', logdet)
    report('max-jl-margin', jl)
    _, alive_p, peak = rig.rollout_scored(q0, 'minq', args.scale)
    report('prefix-rollout', torch.where(alive_p, -peak,
                                         torch.full_like(peak, -1e9)))
    ck = torch.load(args.critic, map_location=DEV)
    model = Critic(ck['d_task'], ck['d_seed']).to(DEV)
    model.load_state_dict(ck['sd'])
    model.eval()
    ft = task_features(rig).repeat_interleave(K, dim=0)
    with torch.no_grad():
        logit, _ = model((ft - ck['mu_t']) / ck['sd_t'],
                         (fs - ck['mu_s']) / ck['sd_s'])
    report('critic', logit)
    print(f'{"oracle (best-K)":16s} {orc:.3f}   captured  +1.000')


if __name__ == '__main__':
    main()
