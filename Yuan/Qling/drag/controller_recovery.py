"""Can a stronger controller recover the continuity loss?

The ceiling decomposition says the deployed tracker leaves a few
percent on the table: a connected chain of valid configurations
exists but the minimum-norm tracker does not follow it. The tracker
currently ignores the arm's redundant degree of freedom entirely
(pure damped pseudo-inverse), so the obvious question is whether
using it helps -- and which law.

Laws compared (all on the SAME candidates, same tasks):
    minnorm    dq = J^+ e                       (deployed)
    torque     + null-space descent on ||tau/tau_max||^2
    jl         + null-space descent on joint-limit potential
    combo      + descent on the soft-min of both margins
    lookahead  + descent on the torque of the wrench K waypoints
               AHEAD (the corridor is known in advance, so the
               controller can reconfigure before the load rises)

`lookahead` is the one the framework actually motivates: the hand
force profile along the whole path is known in closed form at plan
time, so a controller can pre-position for a load it has not met yet.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .takatsuru_rig import Scene, sample_tasks, N_WP, DEV
from .torque_corridor import TAU_RATED, pose_error

LAWS = ('minnorm', 'torque', 'jl', 'combo', 'lookahead')


def rollout_law(scene, q0, law, gain=0.06, look=12):
    """Batched tracking with a null-space term. q0: (T,G,K,7)."""
    T, G, K = scene.T, scene.G, scene.K
    B = T * G * K
    q = torch.nan_to_num(q0.reshape(B, 7), nan=0.0).clone()
    alive = ~torch.isnan(q0.reshape(B, 7)[:, 0])
    lo, hi = scene.kin.lmt_lo.to(DEV), scene.kin.lmt_up.to(DEV)
    tau_max = TAU_RATED.to(DEV) * scene.tau_scale
    ti = torch.arange(B, device=DEV) // (G * K)
    gi = (torch.arange(B, device=DEV) // K) % G
    frac = torch.zeros(B, device=DEV)
    eye = torch.eye(7, device=DEV)

    def cost(qq, w):
        """Scalar objective whose negative gradient drives the null
        motion."""
        _, _, J, _ = scene.kin.tcp_fk_jac(qq)
        c = torch.zeros(qq.shape[0], device=DEV)
        if law in ('torque', 'combo', 'lookahead'):
            wl = min(w + look, N_WP - 1) if law == 'lookahead' else w
            W6 = torch.zeros((qq.shape[0], 6), device=DEV)
            W6[:, :3] = scene.F_hand[ti, wl]
            tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
            c = c + (tau / tau_max).pow(2).sum(dim=1)
        if law in ('jl', 'combo'):
            mid = 0.5 * (lo + hi)
            rng = 0.5 * (hi - lo)
            c = c + ((qq - mid) / rng).pow(2).sum(dim=1) * 0.5
        return c

    for w in range(N_WP - 1):
        p_d = scene.p_ee[ti, gi, w + 1]
        R_d = scene.R_ee[ti, gi, w + 1]
        p, R, J, _ = scene.kin.tcp_fk_jac(q)
        e = pose_error(p, R, p_d, R_d)
        Jp = torch.linalg.pinv(J)
        dq = (Jp @ e.unsqueeze(-1)).squeeze(-1).clamp(-0.15, 0.15)
        if law != 'minnorm':
            g = torch.zeros_like(q)
            base = cost(q, w)
            eps = 1e-3
            for j in range(7):
                qe = q.clone()
                qe[:, j] += eps
                g[:, j] = (cost(qe, w) - base) / eps
            Pn = eye.expand(q.shape[0], 7, 7) - Jp @ J
            zn = (Pn @ (-g).unsqueeze(-1)).squeeze(-1)
            zn = zn / zn.norm(dim=1, keepdim=True).clamp_min(1e-9)
            dq = dq + gain * zn
        q_new = (q + dq).clamp(lo, hi)
        # the null-space projector is a first-order approximation, so
        # the step drifts off the pose constraint near singularities
        # (measured: ~30% of candidates lost per step without this).
        # Two Newton corrections put it back; applied to EVERY law so
        # the comparison stays like-for-like.
        for _ in range(2):
            pc, Rc, Jc, _ = scene.kin.tcp_fk_jac(q_new)
            ec = pose_error(pc, Rc, p_d, R_d)
            q_new = (q_new + (torch.linalg.pinv(Jc)
                              @ ec.unsqueeze(-1)).squeeze(-1)
                     .clamp(-0.05, 0.05)).clamp(lo, hi)
        W6 = torch.zeros((B, 6), device=DEV)
        W6[:, :3] = scene.F_hand[ti, w]
        p2, R2, J2, _ = scene.kin.tcp_fk_jac(q_new)
        tau = (J2.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
        r = (tau.abs() / tau_max).amax(dim=1)
        lost = pose_error(p2, R2, p_d, R_d).norm(dim=1) > 0.02
        fail = ((r > 1.0) | lost) & alive
        alive = alive & ~fail
        frac = torch.where(alive,
                           torch.full_like(frac, (w + 1) / (N_WP - 1)),
                           frac)
        q = torch.where(alive.unsqueeze(1), q_new, q)
    return frac.view(T, G, K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=int, default=60)
    ap.add_argument('--seed', type=int, default=70001)
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--gain', type=float, default=0.06)
    ap.add_argument('--look', type=int, default=12)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    scene = Scene(sample_tasks(args.tasks, args.seed),
                  k_branch=args.k)
    q0, _ = scene.ik_branches()
    print(f'{scene.T} tasks, {scene.G}x{scene.K} candidates, '
          f'gain {args.gain}, lookahead {args.look} waypoints')
    print(f'{"law":10s} {"per-cand":>9s} {"per-task oracle":>16s}')
    for law in LAWS:
        frac = rollout_law(scene, q0, law, args.gain, args.look)
        comp = (frac >= 0.999)
        print(f'{law:10s} {float(comp.float().mean()):9.3f} '
              f'{float(comp.view(scene.T, -1).any(1).float().mean()):16.3f}')


if __name__ == '__main__':
    main()
