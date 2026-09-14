"""Decompose the capability ceiling on the table-edge benchmark.

Four levels, each an upper bound on the one below:

  L3  POINTWISE  for some grasp, EVERY waypoint admits SOME arm
                 configuration satisfying pose + joint limits +
                 torque limits. Ignores whether those configurations
                 connect, so it bounds any controller that keeps the
                 grasp and the object path fixed.
  L2  CONNECTED  same, but the configurations must be reachable from
                 one another by a continuous branch: computed by
                 tracking from MANY starts per grasp (dense IK
                 restarts), i.e. the ceiling of our controller with an
                 unlimited candidate budget.
  L1  ORACLE     best of the deployed candidate set (10 grasps x 3
                 branches).
  L0  ACHIEVED   what the critic picks in one shot.

The gaps name the losses:
  L3 - L2  continuity loss  (feasible poses exist but the arm cannot
                             travel between them)
  L2 - L1  candidate-set loss (the deployed set misses the working
                             branch)
  L1 - L0  selection loss
  1  - L3  task infeasibility under this robot / torque limit /
           object path

    python -m drag.ceiling_analysis --tasks 100 --seed 70001
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .takatsuru_rig import Scene, sample_tasks, N_WP, DEV
from .torque_corridor import TAU_RATED, pose_error
from .seed_critic import Critic


def pointwise_bound(scene, restarts=30, stride=4):
    """L3: per (task, grasp), does every sampled waypoint admit a
    valid configuration? Returns (T, G) bool."""
    T, G = scene.T, scene.G
    lo, hi = scene.kin.lmt_lo.to(DEV), scene.kin.lmt_up.to(DEV)
    tau_max = TAU_RATED.to(DEV) * scene.tau_scale
    ws = list(range(0, N_WP, stride))
    ok_all = torch.ones((T, G), dtype=torch.bool, device=DEV)
    for w in ws:
        p_d = scene.p_ee[:, :, w].reshape(-1, 3)
        R_d = scene.R_ee[:, :, w].reshape(-1, 3, 3)
        B = p_d.shape[0]
        W6 = torch.zeros((B, 6), device=DEV)
        ti = torch.arange(B, device=DEV) // G
        W6[:, :3] = scene.F_hand[ti, w]
        found = torch.zeros(B, dtype=torch.bool, device=DEV)
        for r in range(restarts):
            q = lo + (hi - lo) * torch.rand((B, 7), device=DEV)
            for _ in range(90):
                p, R, J, _ = scene.kin.tcp_fk_jac(q)
                e = pose_error(p, R, p_d, R_d)
                q = (q + (torch.linalg.pinv(J) @ e.unsqueeze(-1)
                          ).squeeze(-1).clamp(-0.2, 0.2)).clamp(lo, hi)
            p, R, J, _ = scene.kin.tcp_fk_jac(q)
            reach = pose_error(p, R, p_d, R_d).norm(dim=1) < 1e-3
            tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
            found |= reach & (tau.abs() <= tau_max).all(dim=1)
            if bool(found.all()):
                break
        ok_all &= found.view(T, G)
    return ok_all


def connected_bound(scene, n_branch=16, chunk_g=None):
    """L2: track from many IK branches per grasp; a grasp counts as
    connected-feasible if ANY branch completes."""
    saveK = scene.K
    scene.K = n_branch
    q0, cnt = scene.ik_branches(restarts=90)
    frac, _ = scene.rollout(q0)
    ok = (frac >= 0.999).any(dim=2)            # (T, G)
    scene.K = saveK
    return ok, q0, frac


def _trace_self_motion(scene, q_seed, p_d, R_d, steps=40,
                       eps=0.05, reproj=6):
    """Trace the 1-D self-motion manifold through q_seed at a fixed
    end-effector pose.

    For a 7-DOF arm holding a 6-D pose the redundant motions form a
    curve; walking it enumerates every arm configuration that realises
    this waypoint. Returns (P, 2*steps+1, 7) with NaN where the walk
    left the joint limits."""
    P = q_seed.shape[0]
    lo, hi = scene.kin.lmt_lo.to(DEV), scene.kin.lmt_up.to(DEV)
    out = torch.full((P, 2 * steps + 1, 7), float('nan'), device=DEV)
    out[:, steps] = q_seed
    for sgn, base in ((1.0, steps), (-1.0, steps)):
        q = q_seed.clone()
        prev_n = None
        alive = ~torch.isnan(q[:, 0])
        for k in range(1, steps + 1):
            p, R, J, _ = scene.kin.tcp_fk_jac(q)
            V = torch.linalg.svd(J).Vh                 # (P, 7, 7)
            nvec = V[:, -1, :]
            if prev_n is not None:                     # keep the sign
                flip = ((nvec * prev_n).sum(dim=1) < 0)
                nvec = torch.where(flip.unsqueeze(1), -nvec, nvec)
            prev_n = nvec
            q = q + sgn * eps * nvec
            for _ in range(reproj):
                p, R, J, _ = scene.kin.tcp_fk_jac(q)
                e = pose_error(p, R, p_d, R_d)
                q = q + (torch.linalg.pinv(J) @ e.unsqueeze(-1)
                         ).squeeze(-1).clamp(-0.1, 0.1)
            inside = ((q >= lo) & (q <= hi)).all(dim=1)
            p, R, J, _ = scene.kin.tcp_fk_jac(q)
            held = pose_error(p, R, p_d, R_d).norm(dim=1) < 2e-3
            alive = alive & inside & held
            idx = base + int(sgn) * k
            out[:, idx] = torch.where(alive.unsqueeze(1), q,
                                      torch.full_like(q,
                                                      float('nan')))
            q = torch.where(alive.unsqueeze(1), q, q_seed)
    return out


def roadmap_bound(scene, ok3, q_seeds=None, stride=2, d_max=0.35,
                  steps=40, slide=3):
    """L2.5: the continuity-aware ceiling for a fixed grasp and object
    path.

    The self-motion manifold at waypoint 0 is traced into an ORDERED
    curve, then CONTINUED waypoint to waypoint (each point is
    re-projected onto the next pose), which keeps the branch
    correspondence -- tracing each layer from an independent random
    seed instead lands on different branches of the manifold, which
    never line up. A point stays reachable when it survives the joint
    limits and the torque limit and its parent moved no more than
    d_max; a controller may additionally slide along the manifold, so
    reachability spreads by `slide` indices per waypoint.

    The result bounds ANY controller holding this grasp on this object
    path, so L2.5 - L2 is controller deficiency and L3 - L2.5 is
    topological (feasible configurations exist but are not connected
    to the ones the path starts from)."""
    T, G = scene.T, scene.G
    lo, hi = scene.kin.lmt_lo.to(DEV), scene.kin.lmt_up.to(DEV)
    tau_max = TAU_RATED.to(DEV) * scene.tau_scale
    ws = list(range(0, N_WP, stride))
    pairs = ok3.nonzero()
    P = pairs.shape[0]
    if P == 0:
        return torch.zeros(T, dtype=torch.bool, device=DEV)
    ti, gi = pairs[:, 0], pairs[:, 1]
    M = 2 * steps + 1

    def torque_ok(curve, w):
        M = curve.shape[1]
        flat = torch.nan_to_num(curve.reshape(-1, 7))
        W6 = torch.zeros((P * M, 6), device=DEV)
        W6[:, :3] = scene.F_hand[ti, w].repeat_interleave(M, dim=0)
        _, _, J, _ = scene.kin.tcp_fk_jac(flat)
        tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
        return ((tau.abs() <= tau_max).all(dim=1).view(P, M)
                & ~torch.isnan(curve[:, :, 0]))


    # Seed from EVERY IK branch, not one: the self-motion manifold
    # has several disconnected components (elbow / wrist branches) and
    # a single traced curve covers only one of them -- with one seed
    # the bound came out BELOW what the tracker achieves, which is
    # impossible for an upper bound and was the tell.
    w0 = ws[0]
    p_d, R_d = scene.p_ee[ti, gi, w0], scene.R_ee[ti, gi, w0]
    if q_seeds is None:
        seeds = [None]
    else:
        seeds = [q_seeds[ti, gi, k] for k in range(q_seeds.shape[2])]
    curves, reaches = [], []
    for sd in seeds:
        if sd is None or bool(torch.isnan(sd[:, 0]).all()):
            continue
        c0 = _trace_self_motion(scene, torch.nan_to_num(sd), p_d, R_d,
                                steps=steps)
        curves.append(c0)
        reaches.append(torque_ok(c0, w0))
    if not curves:
        return torch.zeros(T, dtype=torch.bool, device=DEV)
    prev = torch.cat(curves, dim=1)
    reach = torch.cat(reaches, dim=1)
    M = prev.shape[1]

    for w in ws[1:]:
        p_d, R_d = scene.p_ee[ti, gi, w], scene.R_ee[ti, gi, w]
        cur = torch.nan_to_num(prev.clone()).reshape(-1, 7)
        pd = p_d.repeat_interleave(M, dim=0)
        Rd = R_d.repeat_interleave(M, dim=0)
        for _ in range(8):                      # continue the curve
            p, R, J, _ = scene.kin.tcp_fk_jac(cur)
            e = pose_error(p, R, pd, Rd)
            cur = cur + (torch.linalg.pinv(J) @ e.unsqueeze(-1)
                         ).squeeze(-1).clamp(-0.1, 0.1)
        p, R, J, _ = scene.kin.tcp_fk_jac(cur)
        held = pose_error(p, R, pd, Rd).norm(dim=1) < 2e-3
        inside = ((cur >= lo) & (cur <= hi)).all(dim=1)
        cur = torch.where((held & inside).unsqueeze(1), cur,
                          torch.full_like(cur, float('nan')))
        cur = cur.view(P, M, 7)
        moved = (cur - prev).abs().amax(dim=2)
        step_ok = (moved <= d_max) & ~torch.isnan(moved)
        # slide along the manifold: reachability spreads by `slide`
        spread = reach.float().unsqueeze(1)
        spread = torch.nn.functional.max_pool1d(
            spread, kernel_size=2 * slide + 1, stride=1,
            padding=slide).squeeze(1) > 0.5
        reach = spread & step_ok & torque_ok(cur, w)
        prev = cur
        if not bool(reach.any()):
            break
    ok = torch.zeros((T, G), dtype=torch.bool, device=DEV)
    ok[ti, gi] = reach.any(dim=1)
    return ok.any(dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=int, default=100)
    ap.add_argument('--seed', type=int, default=70001)
    ap.add_argument('--critic', default='drag/runs/tk_critic_best.pt')
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--branch-max', type=int, default=16)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    tasks = sample_tasks(args.tasks, args.seed)
    scene = Scene(tasks, k_branch=args.k)
    T, G = scene.T, scene.G

    # L0 / L1 on the deployed candidate set
    q0, cnt = scene.ik_branches()
    frac, _ = scene.rollout(q0)
    C = G * args.k
    comp = (frac.reshape(T, C) >= 0.999)
    ck = torch.load(args.critic, map_location=DEV)
    model = Critic(ck['d_task'], ck['d_seed']).to(DEV)
    model.load_state_dict(ck['sd'])
    model.eval()
    ft = scene.task_feats().repeat_interleave(C, dim=0)
    fs = scene.cand_feats(q0)
    with torch.no_grad():
        logit, _ = model((ft - ck['mu_t']) / ck['sd_t'],
                         (fs - ck['mu_s']) / ck['sd_s'])
    valid = ~torch.isnan(q0.reshape(-1, 7)[:, 0])
    logit = torch.where(valid, logit, torch.full_like(logit, -1e9))
    pick = logit.view(T, C).argmax(dim=1)
    ar = torch.arange(T, device=DEV)
    L0 = float(comp[ar, pick].float().mean())
    L1 = float(comp.any(dim=1).float().mean())

    # L2: unlimited branches per grasp
    ok2, q0b, fracb = connected_bound(scene, args.branch_max)
    L2 = float(ok2.any(dim=1).float().mean())

    # L3: pointwise feasibility
    ok3 = pointwise_bound(scene)
    L3 = float(ok3.any(dim=1).float().mean())

    okR = roadmap_bound(scene, ok3, q_seeds=q0b)
    LR = float(okR.float().mean())

    print(f'\n=== ceiling decomposition, {T} tasks ===')
    print(f'L0 achieved   (critic one shot)      {L0:.3f}')
    print(f'L1 oracle     (best of {C} cands)     {L1:.3f}')
    print(f'L2 connected  (best of {args.branch_max} branches/grasp) '
          f'{L2:.3f}')
    print(f'L2.5 roadmap  (connected chain exists) {LR:.3f}')
    print(f'L3 pointwise  (some config exists)   {L3:.3f}')
    print(f'\nlosses:')
    print(f'  selection      L1-L0 = {L1 - L0:+.3f}')
    print(f'  candidate set  L2-L1 = {L2 - L1:+.3f}')
    print(f'  CONTROLLER     L2.5-L2 = {LR - L2:+.3f}   '
          f'(a connected chain exists but our tracker misses it)')
    print(f'  topological    L3-L2.5 = {L3 - LR:+.3f}   '
          f'(configs exist but do not connect)')
    print(f'  infeasible     1 -L3 = {1 - L3:+.3f}')
    np.savez('drag/runs/ceiling.npz', comp=comp.cpu().numpy(),
             ok2=ok2.cpu().numpy(), ok3=ok3.cpu().numpy(),
             pick=pick.cpu().numpy(), okR=okR.cpu().numpy(),
             fracb=fracb.cpu().numpy())
    # which grasps carry the feasible tasks?
    per_g3 = ok3.float().mean(dim=0)
    per_g2 = ok2.float().mean(dim=0)
    print('\nper-grasp feasibility (pointwise / connected):')
    for g in range(G):
        print(f'  grasp {g}: {float(per_g3[g]):.2f} / '
              f'{float(per_g2[g]):.2f}')


if __name__ == '__main__':
    main()
