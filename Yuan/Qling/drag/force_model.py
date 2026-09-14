"""Quasi-static hand-force model for environment-supported dragging.

Setting (matches Nakazuru's assumptions: quasi-static, rigid
environment with unbounded support, known weight and friction): the
object rests on a local plane of tilt phi (from the contact family),
the hand may apply a free 3-D force F_h at the grasp, the surface
applies a normal force N >= 0 and friction f.

Everything is CLOSED FORM -- no per-state optimization program.

  HOLDING (static; friction free within the cone |f| <= mu_s N):
      minimize |F_h| s.t. the support carries -(W + F_h) inside its
      friction cone. Equals the distance from the load -W to the
      friction cone around the local normal: zero when gravity falls
      inside the cone (the shelf holds itself), else the cone
      distance.

  DRAGGING along in-plane unit direction d (kinetic friction opposes
      motion, f = -mu_k N d):
      F_h(N) = (0,0,mg) - N (n - mu_k d), quadratic in N >= 0;
      N* = max(0, <L, v>/|v|^2), v = n - mu_k d, L = (0,0,mg);
      F_h* = L - N* v.  Direction-DEPENDENT: uphill costs more than
      downhill -- this anisotropy is what enters the action layer.

Axis convention: local plane normal n = -sin(phi) u_hat
+ cos(phi) z_hat, slope direction u_hat = (sg, cg, 0); validated
against a brute-force numeric minimizer in the probe.
"""
from __future__ import annotations

import math

import torch

G = 9.81
MU_DEFAULT = 0.3


def _cone_distance(L, n, mu):
    """Distance from load vector L (B,3) to the friction cone of
    opening mu around unit normal n (B,3), push-only (N >= 0)."""
    ln = (L * n).sum(dim=1)
    lt = (L - ln.unsqueeze(1) * n).norm(dim=1)
    inside = (ln >= 0) & (lt <= mu * ln)
    c = 1.0 / math.sqrt(1.0 + mu * mu)
    s = mu * c
    t_proj = (ln + mu * lt) * c              # projection onto the
    d_ray = torch.sqrt(((ln - t_proj * c) ** 2   # boundary ray
                        + (lt - t_proj * s) ** 2).clamp_min(0.0))
    d_apex = torch.sqrt((ln ** 2 + lt ** 2).clamp_min(0.0))
    dist = torch.where(t_proj >= 0, d_ray, d_apex)
    return torch.where(inside, torch.zeros_like(dist), dist)


def local_normal(phi, sg, cg):
    sph, cph = torch.sin(phi), torch.cos(phi)
    return torch.stack([-sph * sg, -sph * cg, cph], dim=1)


def hold_force(m, phi, sg, cg, mu_s):
    """Min hand force (N, scalar per row) to HOLD at tilt phi."""
    B = phi.shape[0]
    L = torch.zeros((B, 3), device=phi.device)
    L[:, 2] = m * G
    return _cone_distance(L, local_normal(phi, sg, cg), mu_s)


def drag_force(m, phi, sg, cg, d, mu_k):
    """Min hand force (N) to DRAG along in-plane unit direction d
    (B,3) at tilt phi; kinetic friction opposes motion."""
    B = phi.shape[0]
    L = torch.zeros((B, 3), device=phi.device)
    L[:, 2] = m * G
    v = local_normal(phi, sg, cg) - mu_k * d
    N = ((L * v).sum(dim=1) / (v * v).sum(dim=1).clamp_min(1e-9)
         ).clamp_min(0.0)
    return (L - N.unsqueeze(1) * v).norm(dim=1)


def inplane_dirs(phi, sg, cg, angles):
    """Unit in-plane directions at tilt phi: angle 0 = up-slope,
    pi/2 = along-fold. Returns (B, K, 3)."""
    sph, cph = torch.sin(phi), torch.cos(phi)
    t1 = torch.stack([cph * sg, cph * cg, sph], dim=1)
    zt = torch.zeros_like(phi)
    t2 = torch.stack([cg, -sg, zt], dim=1)
    return torch.stack([math.cos(a) * t1 + math.sin(a) * t2
                        for a in angles], dim=1)
