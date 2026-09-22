"""Contact manifold of a rigid bar over the table-edge terrain, and the
force-only quasi-static hand model on it.

Sagittal plane: y along travel, z up. The bar is a rectangle of
half-length HL (its own Y axis) and half-height HZ. Its pose is
(y, z, phi) with z = Z(y, phi), the SUPPORT HEIGHT: the lowest
non-penetrating centre height, at which the bar touches the terrain at
one point or more. The contact manifold is the graph of Z over
(y, phi) -- one continuous 2-D surface that contains flat-on-table,
corner-tilted, face-on-edge (pivot) and flat-on-deck poses. The
prescribed contact path of the slab-path environment is a single
curve on it.

Statics (hand force only, no hand moment): the hand applies a force F
at the grasp point; each contact carries a normal force N_i >= 0 and
a tangential force r_i N_i with |r_i| <= mu. Force and moment balance
leave a 0-D or 1-D family in N; the minimum-|F| member is closed form
for fixed ratios r_i. Sliding fixes r_i = -mu sign(v_t,i); at rest
r_i is enumerated over {-mu, 0, mu} (an inner approximation of the
static cone: it can only over-estimate the required force). Poses
with no admissible solution cannot be held by a moment-free hand.

Terrain (per task): table top z = 0 for y < Y_EDGE, a descent of
`drop` over RUN, then the lower deck at z = -drop.
"""
from __future__ import annotations

import math

import torch

from . import takatsuru_scene as sc

Y_EDGE = sc.Y_EDGE
RUN = sc.RUN
N_EDGE_SAMP = 25
CONTACT_TOL = 1.5e-3          # m, slack below which a sample touches
SPLIT_TOL = 8e-3              # m, two contact extremes closer -> one
VERTEX_TOL = 3e-3             # m, sample at the convex edge vertex


def _edge_samples(device):
    """Unit-square boundary samples (S, 2) as (Y, Z) in [-1, 1]^2,
    their outward normals (S, 2) and a corner flag (S,)."""
    t = torch.linspace(-1.0, 1.0, N_EDGE_SAMP, device=device)
    one = torch.ones_like(t)
    pts = torch.cat([
        torch.stack([t, -one], 1),        # bottom
        torch.stack([t, one], 1),         # top
        torch.stack([-one, t], 1),        # rear
        torch.stack([one, t], 1),         # front
    ], 0)
    nrm = torch.cat([
        torch.stack([0 * t, -one], 1),
        torch.stack([0 * t, one], 1),
        torch.stack([-one, 0 * t], 1),
        torch.stack([one, 0 * t], 1),
    ], 0)
    corner = (pts.abs().amin(dim=1) > 1.0 - 1e-6)
    return pts, nrm, corner


N_TERR = 7


def _unpack(terr):
    """Terrain parameters. Either a plain `drop` tensor (the original
    table-edge descent) or a structured tensor with last dim N_TERR =
    (drop, z0, run, y_n, H_n, run_n, y_e):

        level z0 - H_n          for y < y_n           (near floor)
        rise to z0 over run_n   for y_n <= y < y_n + run_n
        level z0                                       (table top)
        descend by drop over run from y_e              (far edge)
        level z0 - drop         beyond                 (negative drop
                                                        = step up)
    H_n = 0 removes the near edge; y_e defaults to Y_EDGE."""
    if terr.dim() >= 2 and terr.shape[-1] == N_TERR:
        return tuple(terr[..., i] for i in range(N_TERR))
    z = torch.zeros_like(terr)
    return (terr, z, torch.full_like(terr, RUN), z - 10.0, z,
            torch.full_like(terr, 0.01), torch.full_like(terr, Y_EDGE))


def terrain_h(y, terr):
    """Terrain height at y (any shape), terr broadcastable to y."""
    drop, z0, run, y_n, H_n, run_n, y_e = _unpack(terr)
    top = z0 + 0 * y
    near = torch.where(y < y_n, top - H_n,
                       torch.where(y < y_n + run_n,
                                   top - H_n + H_n * (y - y_n) / run_n,
                                   top))
    far = torch.where(y < y_e + run, z0 - drop * (y - y_e) / run,
                      top - drop)
    return torch.where(y < y_e, near, far)


def terrain_normal(y, terr):
    """Unit outward (upward) normal (.., 2) as (n_y, n_z)."""
    drop, z0, run, y_n, H_n, run_n, y_e = _unpack(terr)
    on_far = (y >= y_e) & (y < y_e + run)
    on_near = (y >= y_n) & (y < y_n + run_n)
    ny = torch.where(on_far, drop / run + 0 * y,
                     torch.where(on_near, -H_n / run_n + 0 * y,
                                 torch.zeros_like(y)))
    nz = torch.ones_like(y)
    n = torch.stack([ny, nz], dim=-1)
    return n / n.norm(dim=-1, keepdim=True)


def convex_vertices(terr):
    """World (y, z) of the convex corners, (B, 2, 2): the far edge
    (top of the descent, or top of the step for negative drop) and
    the near edge (top of the near rise; pushed far away if absent)."""
    drop, z0, run, y_n, H_n, run_n, y_e = _unpack(terr)
    yf = torch.where(drop > 0, y_e, y_e + run)
    zf = torch.where(drop > 0, z0, z0 - drop)
    yn = torch.where(H_n > 0, y_n + run_n, torch.full_like(y_n, -100.0))
    zn = z0 + 0 * yn
    return torch.stack([torch.stack([yf, zf], -1),
                        torch.stack([yn, zn], -1)], dim=-2)


class BarManifold:
    """Batched support height, contacts and tangents for bars of
    per-row half-length HL (B,) and common half-height HZ."""

    def __init__(self, HZ, device):
        self.HZ = float(HZ)
        self.device = torch.device(device)
        self.pts, self.nrm, self.corner = _edge_samples(self.device)

    def _samples(self, y, phi, HL):
        c, s = torch.cos(phi), torch.sin(phi)
        Y = self.pts[:, 0].unsqueeze(0) * HL.unsqueeze(1)      # (B,S)
        Z = self.pts[:, 1].unsqueeze(0) * self.HZ
        y_w = y.unsqueeze(1) + Y * c.unsqueeze(1) - Z * s.unsqueeze(1)
        dz = Y * s.unsqueeze(1) + Z * c.unsqueeze(1)
        return y_w, dz

    def support(self, y, phi, HL, terr):
        """Support height Z(y, phi) (B,) and per-sample slack (B,S)."""
        y_w, dz = self._samples(y, phi, HL)
        cand = terrain_h(y_w, terr.unsqueeze(1)) - dz
        Zs = cand.amax(dim=1)
        return Zs, Zs.unsqueeze(1) - cand, y_w, dz

    def contacts(self, y, phi, HL, terr):
        """Up to two contact points with normals.

        Returns c (B,2,2) world (y,z), n (B,2,2) unit normals into
        the object, nc (B,) in {1,2}, and Z (B,). Contact with the
        convex corner is detected analytically (the corner lying on
        the bar's bottom face), so it does not depend on the boundary
        sampling."""
        Zs, slack, y_w, dz = self.support(y, phi, HL, terr)
        touch = slack < CONTACT_TOL
        big = 1e6
        y_lo = torch.where(touch, y_w, torch.full_like(y_w, big))
        y_hi = torch.where(touch, y_w, torch.full_like(y_w, -big))
        i_lo = y_lo.argmin(dim=1)
        i_hi = y_hi.argmax(dim=1)
        B = y.shape[0]
        ar = torch.arange(B, device=self.device)
        c, s = torch.cos(phi), torch.sin(phi)
        cs, ns = [], []
        for idx in (i_lo, i_hi):
            yw = y_w[ar, idx]
            zw = Zs + dz[ar, idx]
            cs.append(torch.stack([yw, zw], dim=1))
            n_terr = terrain_normal(yw, terr)
            ns.append(n_terr / n_terr.norm(dim=1, keepdim=True))
        cpts = torch.stack(cs, dim=1)                     # (B,2,2)
        nrms = torch.stack(ns, dim=1)
        # analytic convex-corner contacts: a corner lying on either
        # face of the bar (bottom face for the usual pivot, top face
        # when the bar has been flipped over)
        vs = convex_vertices(terr)                        # (B,2,2)
        for k in range(2):
            v = vs[:, k]
            ry = v[:, 0] - y
            rz = v[:, 1] - Zs
            vY = ry * c + rz * s
            vZ = -ry * s + rz * c
            bottom = (vZ + self.HZ).abs() < 4e-3
            top = (vZ - self.HZ).abs() < 4e-3
            on_face = (bottom | top) & (vY.abs() < HL)
            sgn = torch.where(bottom, torch.ones_like(s), -torch.ones_like(s))
            n_face = torch.stack([-s * sgn, c * sgn], dim=1)   # into bar
            d0 = (cpts[:, 0, 0] - v[:, 0]).abs()
            d1 = (cpts[:, 1, 0] - v[:, 0]).abs()
            rep1 = on_face & (d1 <= d0)
            rep0 = on_face & ~rep1
            cpts = torch.where(rep0.view(B, 1, 1),
                               torch.stack([v, cpts[:, 1]], 1), cpts)
            nrms = torch.where(rep0.view(B, 1, 1),
                               torch.stack([n_face, nrms[:, 1]], 1), nrms)
            cpts = torch.where(rep1.view(B, 1, 1),
                               torch.stack([cpts[:, 0], v], 1), cpts)
            nrms = torch.where(rep1.view(B, 1, 1),
                               torch.stack([nrms[:, 0], n_face], 1), nrms)
        nc = torch.where((cpts[:, 1, 0] - cpts[:, 0, 0]).abs()
                         < SPLIT_TOL, 1, 2)
        return cpts, nrms, nc, Zs

    def grasp_world(self, y, phi, HL, terr, sg, zg):
        """World (y, z) of the grasp point at object coords (sg, zg)."""
        Zs = self.support(y, phi, HL, terr)[0]
        c, s = torch.cos(phi), torch.sin(phi)
        return torch.stack([y + sg * c - zg * s,
                            Zs + sg * s + zg * c], dim=1), Zs

    def tangents(self, y, phi, HL, terr, sg, zg, dy=1e-3, dphi=1e-3):
        """Hand-twist basis of the manifold: V_y, V_phi (B,6) each
        (linear xyz, angular xyz); the hand frame is rigidly attached
        to the bar, rotation is about world x."""
        Zp = self.support(y + dy, phi, HL, terr)[0]
        Zm = self.support(y - dy, phi, HL, terr)[0]
        dZdy = (Zp - Zm) / (2 * dy)
        Zp = self.support(y, phi + dphi, HL, terr)[0]
        Zm = self.support(y, phi - dphi, HL, terr)[0]
        dZdphi = (Zp - Zm) / (2 * dphi)
        c, s = torch.cos(phi), torch.sin(phi)
        z0 = torch.zeros_like(y)
        o1 = torch.ones_like(y)
        Vy = torch.stack([z0, o1, dZdy, z0, z0, z0], dim=1)
        Vphi = torch.stack([z0, -sg * s - zg * c,
                            dZdphi + sg * c - zg * s, o1, z0, z0], dim=1)
        return Vy, Vphi


# ------------------------------------------------------------ statics
def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def min_hand_force(ctr, g, cpts, nrms, nc, W, r):
    """Minimum-norm hand force for fixed tangential ratios.

    ctr, g: (B,2) centre / grasp; cpts, nrms: (B,2,2); nc: (B,) 1|2;
    W: (B,2) weight vector; r: (B,2) tangential ratios (r_i N_i is
    the tangential contact force). Returns F (B,2) hand force ON the
    object, N (B,2) normal forces, feasible (B,) bool."""
    t = torch.stack([nrms[..., 1], -nrms[..., 0]], dim=-1)   # (B,2,2)
    d = nrms + r.unsqueeze(-1) * t
    a = _cross2(cpts - g.unsqueeze(1), d)                  # (B,2)
    b = _cross2(g - ctr, W)                                 # (B,)
    eps = 1e-6
    # ---- one contact
    a1 = a[:, 0]
    d1 = d[:, 0]
    N1_one = b / torch.where(a1.abs() < eps, torch.full_like(a1, eps),
                             a1)
    free = a1.abs() < eps
    N1_free = (-(W * d1).sum(1) / (d1 * d1).sum(1).clamp_min(eps)
               ).clamp_min(0.0)
    N1_one = torch.where(free, N1_free, N1_one)
    feas_one = torch.where(free, b.abs() < 1e-3, N1_one >= -1e-6)
    N_one = torch.stack([N1_one.clamp_min(0.0), torch.zeros_like(b)], 1)
    # ---- two contacts: a1 N1 + a2 N2 = b, N >= 0, min |W + N.d|
    a2 = a[:, 1]
    d2 = d[:, 1]
    swap = a1.abs() > a2.abs()          # parametrize by the smaller-a
    aa, ab = torch.where(swap, a2, a1), torch.where(swap, a1, a2)
    da = torch.where(swap.unsqueeze(1), d2, d1)
    db = torch.where(swap.unsqueeze(1), d1, d2)
    ab_s = torch.where(ab.abs() < eps, torch.full_like(ab, eps), ab)
    # N_b = (b - aa t)/ab ; F(t) = p + t v
    p = W + (b / ab_s).unsqueeze(1) * db
    v = da - (aa / ab_s).unsqueeze(1) * db
    t_star = -(p * v).sum(1) / (v * v).sum(1).clamp_min(eps)
    # feasibility interval for t: t >= 0 and (b - aa t)/ab >= 0
    ratio = aa / ab_s
    lim = b / ab_s
    # (b - aa t)/ab >= 0  <=>  lim - ratio t >= 0
    t_hi = torch.where(ratio > eps, lim / ratio.clamp_min(eps),
                       torch.full_like(b, 1e9))
    t_lo = torch.where(ratio < -eps, lim / ratio.clamp_max(-eps),
                       torch.zeros_like(b))
    t_lo = t_lo.clamp_min(0.0)
    both_zero = (aa.abs() < eps) & (ab.abs() < eps)
    ok_two = (t_hi >= t_lo - 1e-9) & ~both_zero
    # ratio ~ 0: constraint reduces to lim >= 0
    ok_two = ok_two & torch.where(ratio.abs() <= eps, lim >= -1e-6,
                                  torch.ones_like(ok_two))
    t_c = t_star.clamp(t_lo, t_hi)
    Na = t_c
    Nb = (lim - ratio * t_c).clamp_min(0.0)
    N_two = torch.where(swap.unsqueeze(1), torch.stack([Nb, Na], 1),
                        torch.stack([Na, Nb], 1))
    # both a ~ 0: b must vanish; unconstrained NNLS on 2 dirs -> try
    # the three closed-form candidates (N2=0, N1=0, both free)
    if bool(both_zero.any()):
        c1 = (-(W * d1).sum(1) / (d1 * d1).sum(1).clamp_min(eps)
              ).clamp_min(0)
        c2 = (-(W * d2).sum(1) / (d2 * d2).sum(1).clamp_min(eps)
              ).clamp_min(0)
        F1 = (W + c1.unsqueeze(1) * d1).norm(dim=1)
        F2 = (W + c2.unsqueeze(1) * d2).norm(dim=1)
        pick1 = F1 <= F2
        Nbz = torch.where(pick1.unsqueeze(1),
                          torch.stack([c1, 0 * c1], 1),
                          torch.stack([0 * c2, c2], 1))
        N_two = torch.where(both_zero.unsqueeze(1), Nbz, N_two)
        ok_two = ok_two | (both_zero & (b.abs() < 1e-3))
    two = nc == 2
    N = torch.where(two.unsqueeze(1), N_two, N_one)
    feas = torch.where(two, ok_two, feas_one)
    F = -(W + (N.unsqueeze(-1) * d).sum(1))
    return F, N, feas


def static_force_one(ctr, g, cpts, nrms, W, mu):
    """Exact minimum-norm hand force at REST with ONE contact: the
    tangential force is free inside the cone |T| <= mu N. The moment
    equation N a_n + T a_t = b is a line in (N, T); |F|^2 is a convex
    quadratic along it, so the minimiser is the clamp of the
    unconstrained line minimiser onto the cone interval."""
    n = nrms[:, 0]
    t = torch.stack([n[:, 1], -n[:, 0]], dim=1)
    c = cpts[:, 0]
    a_n = _cross2(c - g, n)
    a_t = _cross2(c - g, t)
    b = _cross2(g - ctr, W)
    eps = 1e-6
    by_N = a_t.abs() >= a_n.abs()          # parametrize by N (else T)
    # branch A: N = s, T = (b - s a_n)/a_t
    at_s = torch.where(a_t.abs() < eps, torch.full_like(a_t, eps), a_t)
    pA = -W - (b / at_s).unsqueeze(1) * t
    vA = -n + (a_n / at_s).unsqueeze(1) * t
    # cone: |b - s a_n| <= mu s |a_t|  ->  two linear bounds on s
    #   b - s a_n <=  mu s |a_t|  ->  s (a_n + mu|a_t|) >= b
    #   b - s a_n >= -mu s |a_t|  ->  s (a_n - mu|a_t|) <= b
    k1 = a_n + mu * a_t.abs()
    k2 = a_n - mu * a_t.abs()
    loA = torch.zeros_like(b)
    hiA = torch.full_like(b, 1e9)
    loA = torch.where(k1 > eps, torch.maximum(loA, b / k1.clamp_min(eps)), loA)
    hiA = torch.where(k1 < -eps, torch.minimum(hiA, b / k1.clamp_max(-eps)), hiA)
    okA = torch.where(k1.abs() <= eps, b <= 1e-6, torch.ones_like(by_N))
    hiA = torch.where(k2 > eps, torch.minimum(hiA, b / k2.clamp_min(eps)), hiA)
    loA = torch.where(k2 < -eps, torch.maximum(loA, b / k2.clamp_max(-eps)), loA)
    okA = okA & torch.where(k2.abs() <= eps, b >= -1e-6,
                            torch.ones_like(by_N))
    okA = okA & (hiA >= loA - 1e-9)
    sA = (-(pA * vA).sum(1) / (vA * vA).sum(1).clamp_min(eps)).clamp(loA, hiA)
    FA = pA + sA.unsqueeze(1) * vA
    NA = sA
    # branch B: T = s, N = (b - s a_t)/a_n
    an_s = torch.where(a_n.abs() < eps, torch.full_like(a_n, eps), a_n)
    pB = -W - (b / an_s).unsqueeze(1) * n
    vB = -t + (a_t / an_s).unsqueeze(1) * n
    # N >= 0 and |s| <= mu N  ->  |s| <= mu (b - s a_t)/a_n
    # solve on a fine grid of the admissible s range (robust, cheap)
    def Nof(s):
        if s.dim() == 2:
            return (b.unsqueeze(1) - s * a_t.unsqueeze(1)) / an_s.unsqueeze(1)
        return (b - s * a_t) / an_s
    s_lim = (mu * (b / an_s).abs() / (1 - mu * (a_t / an_s).abs()).clamp_min(1e-3)
             ).clamp_max(1e4)
    grid = torch.linspace(-1.0, 1.0, 401, device=W.device)
    sg = s_lim.unsqueeze(1) * grid.unsqueeze(0)               # (B,401)
    Ng = Nof(sg)
    okg = (Ng >= -1e-9) & (sg.abs() <= mu * Ng + 1e-9)
    Fg = (pB.unsqueeze(1) + sg.unsqueeze(2) * vB.unsqueeze(1)).norm(dim=2)
    Fg = torch.where(okg, Fg, torch.full_like(Fg, float('inf')))
    jB = Fg.argmin(dim=1)
    ar = torch.arange(W.shape[0], device=W.device)
    sB = sg[ar, jB]
    okB = okg[ar, jB]
    FB = pB + sB.unsqueeze(1) * vB
    NB = Nof(sB)
    F = torch.where(by_N.unsqueeze(1), FA, FB)
    N = torch.where(by_N, NA, NB)
    ok = torch.where(by_N, okA, okB)
    return F, N, ok


SLIDE_RATIO = 0.25            # below: resting (static cone)
SLIDE_FULL = 1.0              # above: fully sliding (kinetic mu)


def hand_force(ctr, g, cpts, nrms, nc, W, mu, v_t):
    """Required hand force with friction state from the contact
    tangential velocities v_t (B,2), given RELATIVE to the hand speed.
    Below SLIDE_RATIO a contact is at rest (static friction, free
    inside the cone); above SLIDE_FULL it slides with the full
    kinetic ratio opposing motion; in between the tangential ratio
    ramps linearly, so a slowly creeping pivot does not jump from the
    static optimum to a locked-direction slide (that cliff killed
    episodes just past vertical). A pure pivot about a corner counts
    as resting, as it should. Returns F (B,2), feasible (B,), N (B,2)."""
    moving = v_t.abs() > SLIDE_RATIO
    frac = ((v_t.abs() - SLIDE_RATIO) / (SLIDE_FULL - SLIDE_RATIO)
            ).clamp(0.0, 1.0)
    r_kin = -mu * frac * torch.sign(v_t)
    best_F = torch.zeros_like(W)
    best_n = torch.full((W.shape[0],), float('inf'), device=W.device)
    best_N = torch.zeros_like(W)
    feas_any = torch.zeros(W.shape[0], dtype=torch.bool, device=W.device)
    opts = (-mu, 0.0, mu)
    for r1 in opts:
        for r2 in opts:
            r = torch.stack([torch.where(moving[:, 0], r_kin[:, 0],
                                         torch.full_like(v_t[:, 0], r1)),
                             torch.where(moving[:, 1], r_kin[:, 1],
                                         torch.full_like(v_t[:, 1], r2))],
                            dim=1)
            F, N, feas = min_hand_force(ctr, g, cpts, nrms, nc, W, r)
            fn = torch.where(feas, F.norm(dim=1),
                             torch.full_like(best_n, float('inf')))
            better = fn < best_n
            best_n = torch.where(better, fn, best_n)
            best_F = torch.where(better.unsqueeze(1), F, best_F)
            best_N = torch.where(better.unsqueeze(1), N, best_N)
            feas_any |= feas
    # exact cone optimum for a resting single contact
    rest1 = (nc == 1) & ~moving[:, 0]
    if bool(rest1.any()):
        F1, N1, ok1 = static_force_one(ctr, g, cpts, nrms, W, mu)
        fn1 = torch.where(ok1, F1.norm(dim=1),
                          torch.full_like(best_n, float('inf')))
        better = rest1 & (fn1 < best_n)
        best_F = torch.where(better.unsqueeze(1), F1, best_F)
        best_N = torch.where(better.unsqueeze(1),
                             torch.stack([N1, 0 * N1], 1), best_N)
        feas_any |= rest1 & ok1
    return best_F, feas_any, best_N


# --------------------------------------------------------- validation
if __name__ == '__main__':
    import numpy as np
    from scipy.optimize import minimize

    torch.manual_seed(0)
    dev = 'cpu'
    B = 400
    mf = BarManifold(HZ=0.05, device=dev)
    HL = torch.rand(B) * 0.14 + 0.08
    drop = torch.rand(B) * 0.12 + 0.08
    y = torch.rand(B) * 0.5 + 0.2
    phi = (torch.rand(B) * 2 - 1) * math.radians(70)
    cpts, nrms, nc, Zs = mf.contacts(y, phi, HL, drop)
    # non-penetration of every sample and >= 1 touching sample
    _, slack, _, _ = mf.support(y, phi, HL, drop)
    assert float(slack.min()) >= -1e-6
    assert bool((slack.amin(dim=1) < CONTACT_TOL).all())
    print(f'contacts: {int((nc == 1).sum())} single, '
          f'{int((nc == 2).sum())} double')

    m = torch.rand(B) * 14 + 6
    W = torch.stack([torch.zeros(B), -m * 9.81], 1)
    ctr = torch.stack([y, Zs], 1)
    sg = -HL * (torch.rand(B) * 0.8 + 0.1)
    g, _ = mf.grasp_world(y, phi, HL, drop, sg, torch.full((B,), 0.02))
    mu = 0.3
    r = (torch.rand(B, 2) * 2 - 1) * mu
    F, N, feas = min_hand_force(ctr, g, cpts, nrms, nc, W, r)

    # brute force: min |F| over N >= 0 with equality constraints
    worst = 0.0
    n_chk = 0
    for i in range(B):
        k = int(nc[i])
        t = np.stack([nrms[i, :, 1].numpy(), -nrms[i, :, 0].numpy()], 1)
        d = nrms[i].numpy() + r[i].numpy()[:, None] * t
        Wi, gi, ci = W[i].numpy(), g[i].numpy(), ctr[i].numpy()
        cp = cpts[i].numpy()

        def Fof(Nv):
            return -(Wi + sum(Nv[j] * d[j] for j in range(k)))

        def obj(Nv):
            return float((Fof(Nv) ** 2).sum())

        def mom(Nv):
            Fv = Fof(Nv)
            tot = (gi - ci)[0] * Fv[1] - (gi - ci)[1] * Fv[0]
            for j in range(k):
                fj = Nv[j] * d[j]
                tot += (cp[j] - ci)[0] * fj[1] - (cp[j] - ci)[1] * fj[0]
            return tot
        best = None
        for x0 in (np.full(k, 1.0), np.full(k, 50.0), np.full(k, 200.0)):
            res = minimize(obj, x0, method='SLSQP',
                           bounds=[(0, None)] * k,
                           constraints=[{'type': 'eq', 'fun': mom}],
                           options={'ftol': 1e-12, 'maxiter': 500})
            if res.success and abs(mom(res.x)) < 1e-5:
                if best is None or res.fun < best:
                    best = res.fun
        if best is None:
            assert not bool(feas[i]) or float(F[i].norm()) > 1e4, \
                f'closed form feasible, brute force not: row {i}'
            continue
        if not bool(feas[i]):
            continue
        n_chk += 1
        worst = max(worst, abs(math.sqrt(best) - float(F[i].norm())))
    print(f'closed form vs SLSQP on {n_chk} feasible rows: '
          f'max |F| gap {worst:.2e} N')
    assert worst < 1e-2
    print('OK')
