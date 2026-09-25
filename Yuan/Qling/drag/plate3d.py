"""3-D contact geometry and quasi-statics of a rigid box (the plate)
resting on a finite table above a floor, held by a pinch on one edge.

Geometry (all batched over B environments, torch):
  * the box has half-extents (a, b, c) along its body axes and pose
    (centre `c`, rotation `R`, columns = body axes in the world);
  * the terrain is a table top z = z_t over the rectangle
    [x_lo, x_hi] x [y_lo, y_hi] and a floor z = z_f elsewhere;
  * the vertical gap between the box and the terrain is exact: the
    box's lower envelope z_low(x, y) is the max of three linear
    bounds (one per body axis), so its minimum over the terrain is
    attained at a box corner, at a crossing of a projected box edge
    with a table edge line, or at a table corner ("features");
  * the hand pinches one short edge; the box can rotate about the
    pinch line (hinge angle psi) and gravity turns it until it rests on
    the terrain: `rest_hinge` finds that angle by a ladder + bisection.

Statics (`hand_wrench`): the hand applies a force f and a small moment
m with no component about the pinch axis and |m| <= M_max (0 = pure
force); contacts push inside friction cones (or along the kinetic ray
when sliding); weight at the centre. Force and moment balance about the
grasp point are solved for the minimum-norm hand wrench by a batched
ADMM with closed-form projections. Infeasible -> the pose cannot be
held with the available contacts.
"""
from __future__ import annotations

import math

import torch

G = 9.81
N_FEAT = 8 + 48 + 4          # corners, edge x table-edge crossings, table corners
EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6),
         (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]


def rot_y(psi):
    c, s = torch.cos(psi), torch.sin(psi)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([torch.stack([c, z, s], -1),
                        torch.stack([z, o, z], -1),
                        torch.stack([-s, z, c], -1)], -2)


def skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([torch.stack([z, -v[..., 2], v[..., 1]], -1),
                        torch.stack([v[..., 2], z, -v[..., 0]], -1),
                        torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def box_corners(c, R, h):
    """(B,8,3): corner index bits = (sx, sy, sz) in {-,+}."""
    sgn = torch.tensor([[(-1.0) ** (1 - ((i >> 2) & 1)),
                         (-1.0) ** (1 - ((i >> 1) & 1)),
                         (-1.0) ** (1 - (i & 1))] for i in range(8)],
                       device=c.device)                    # (8,3)
    body = sgn * h                                          # (8,3)
    return c.unsqueeze(1) + torch.einsum('bij,kj->bki', R, body)


def lower_envelope(c, R, h, xy, return_bounds=False):
    """Lowest box point above (x, y): z_low (B,P) and validity (B,P).
    With return_bounds the per-axis lower bounds (B,P,3) are returned
    too (which slab of the box is lowest there)."""
    B, P, _ = xy.shape
    d = xy - c[:, None, :2]                                 # (B,P,2)
    z_lo = torch.full((B, P), -1e9, device=c.device)
    z_hi = torch.full((B, P), 1e9, device=c.device)
    ok = torch.ones((B, P), dtype=torch.bool, device=c.device)
    los = []
    for i in range(3):
        a = R[:, :, i]                                      # (B,3) body axis i
        s = d[..., 0] * a[:, None, 0] + d[..., 1] * a[:, None, 1]
        az = a[:, None, 2].expand(B, P)
        hi = h[i]
        flat = az.abs() < 1e-4
        az_s = torch.where(flat, torch.ones_like(az), az)
        lo_i = c[:, None, 2] + torch.where(az > 0, (-hi - s) / az_s, (hi - s) / az_s)
        hi_i = c[:, None, 2] + torch.where(az > 0, (hi - s) / az_s, (-hi - s) / az_s)
        lo_i = torch.where(flat, torch.full_like(lo_i, -1e9), lo_i)
        hi_i = torch.where(flat, torch.full_like(hi_i, 1e9), hi_i)
        ok &= ~flat | (s.abs() <= hi + 1e-4)          # 0.1 mm slack: a corner of a horizontal slab sits exactly on its bound
        z_lo = torch.maximum(z_lo, lo_i)
        z_hi = torch.minimum(z_hi, hi_i)
        los.append(lo_i)
    ok &= z_lo <= z_hi + 1e-4
    if return_bounds:
        return z_lo, ok, torch.stack(los, -1)
    return z_lo, ok


def terrain_h(xy, terr):
    """terr (B,7) = (x_lo, x_hi, y_lo, y_hi, z_t, z_f, _)."""
    x, y = xy[..., 0], xy[..., 1]
    on = ((x >= terr[:, None, 0]) & (x <= terr[:, None, 1])
          & (y >= terr[:, None, 2]) & (y <= terr[:, None, 3]))
    return torch.where(on, terr[:, None, 4], terr[:, None, 5])


def gap_features(c, R, h, terr):
    """Vertical gaps of the box over the terrain at every feature.

    Returns gap (B,F) (+inf for absent features), points (B,F,3) on the
    box's lower envelope, normals (B,F,3) of the terrain contact, and a
    flag (B,F) marking table-edge crossings."""
    B = c.shape[0]
    dev = c.device
    P = box_corners(c, R, h)                                # (B,8,3)
    pts = [P[..., :2]]
    kinds = [torch.zeros((B, 8), dtype=torch.long, device=dev)]
    valid = [torch.ones((B, 8), dtype=torch.bool, device=dev)]
    x_lo, x_hi, y_lo, y_hi = terr[:, 0], terr[:, 1], terr[:, 2], terr[:, 3]
    # crossings of the 12 projected box edges with the 4 table edge lines, all at once
    e_idx = torch.tensor(EDGES, device=dev)                                   # (12,2)
    p0 = P[:, e_idx[:, 0], :2]                                                # (B,12,2)
    p1 = P[:, e_idx[:, 1], :2]
    dlt = p1 - p0
    axis = torch.tensor([0, 0, 1, 1], device=dev)                             # x=x_lo, x=x_hi, y=y_lo, y=y_hi
    val = torch.stack([x_lo, x_hi, y_lo, y_hi], 1)                            # (B,4)
    lo = torch.stack([y_lo, y_lo, x_lo, x_lo], 1)
    hi = torch.stack([y_hi, y_hi, x_hi, x_hi], 1)
    den = dlt[:, :, axis]                                                     # (B,12,4)
    p0a = p0[:, :, axis]
    den_s = torch.where(den.abs() < 1e-9, torch.full_like(den, 1e-9), den)
    t = (val.unsqueeze(1) - p0a) / den_s                                      # (B,12,4)
    pt = p0.unsqueeze(2) + t.unsqueeze(-1) * dlt.unsqueeze(2)                 # (B,12,4,2)
    other = pt[..., 1 - axis]
    other = torch.where(axis.view(1, 1, 4) == 0, pt[..., 1], pt[..., 0])
    okc = ((den.abs() >= 1e-9) & (t >= -1e-6) & (t <= 1 + 1e-6)
           & (other >= lo.unsqueeze(1) - 1e-6) & (other <= hi.unsqueeze(1) + 1e-6))
    pts.append(pt.reshape(B, 48, 2))
    kinds.append(torch.ones((B, 48), dtype=torch.long, device=dev))
    valid.append(okc.reshape(B, 48))
    tc = torch.stack([torch.stack([x_lo, y_lo], 1), torch.stack([x_lo, y_hi], 1),
                      torch.stack([x_hi, y_lo], 1), torch.stack([x_hi, y_hi], 1)], 1)
    pts.append(tc)
    kinds.append(torch.full((B, 4), 2, dtype=torch.long, device=dev))
    valid.append(torch.ones((B, 4), dtype=torch.bool, device=dev))
    xy = torch.cat(pts, 1)                                  # (B,F,2)
    kind = torch.cat(kinds, 1)
    valid = torch.cat(valid, 1)
    z_low, ok, los = lower_envelope(c, R, h, xy, return_bounds=True)
    valid &= ok | (kind == 0)                               # a corner is always a point of the box
    own = torch.cat([P[..., 2], torch.zeros((B, xy.shape[1] - 8), device=dev)], 1)
    z_low = torch.where((kind == 0) & ~ok, own, z_low)     # ... use its own height where the envelope test failed
    hgt = torch.where(kind == 0, terrain_h(xy, terr), terr[:, None, 4].expand_as(z_low))
    gap = torch.where(valid, z_low - hgt, torch.full_like(z_low, float('inf')))
    # contact normals: the terrain's +z when the box touches with a
    # corner or an edge (two or more slabs lowest there, or a box
    # corner feature); the plate's face normal when a table edge or
    # corner presses on the interior of a box face (one slab lowest)
    up = torch.zeros((B, 3), device=dev); up[:, 2] = 1.0
    nz = R[:, :, 2]
    nplate = nz * torch.sign(nz[:, 2:3] + 1e-9)
    n_active = ((z_low.unsqueeze(-1) - los).abs() < 1e-4).sum(-1)
    face = (kind != 0) & (n_active == 1) & ((z_low - los[..., 2]).abs() < 1e-4)
    nrm = torch.where(face.unsqueeze(-1), nplate[:, None, :].expand(B, xy.shape[1], 3),
                      up[:, None, :].expand(B, xy.shape[1], 3))
    p3 = torch.cat([xy, z_low.unsqueeze(-1)], -1)
    return gap, p3, nrm, kind == 1


def plate_pose(p_h, R_h, psi, R_gb, g_b):
    """Plate pose from the hand pose and the hinge angle (about the
    hand's y axis = the pinch line)."""
    Rp = R_h @ rot_y(psi) @ R_gb.transpose(-1, -2)
    c = p_h - (Rp @ g_b.unsqueeze(-1)).squeeze(-1)
    return c, Rp


def rest_hinge(p_h, R_h, psi0, R_gb, g_b, h, terr, mass, step_deg=2.0,
               n_up=30, n_down=30, bisect=10, tol=1e-4, narrow=True):
    """Narrow sweep (+-20 deg) first; the wide sweep only where it found no rest."""
    if narrow and n_up > 10:
        psi, has, gap = _rest_hinge(p_h, R_h, psi0, R_gb, g_b, h, terr, mass, step_deg, 10, 10, bisect, tol)
        miss = ~has
        if bool(miss.any()):
            idx = miss.nonzero().squeeze(1)
            gb = g_b[idx] if g_b.dim() == 2 else g_b
            p2, h2, g2 = _rest_hinge(p_h[idx], R_h[idx], psi0[idx], R_gb, gb, h, terr[idx], mass,
                                     step_deg, n_up, n_down, bisect, tol)
            psi[idx], has[idx], gap[idx] = p2, h2, g2
        return psi, has, gap
    return _rest_hinge(p_h, R_h, psi0, R_gb, g_b, h, terr, mass, step_deg, n_up, n_down, bisect, tol)


def _rest_hinge(p_h, R_h, psi0, R_gb, g_b, h, terr, mass, step_deg, n_up, n_down, bisect, tol):
    """Hinge angle at which the plate, turning about the pinch line in
    the direction gravity pulls it, first rests on the terrain.

    Returns psi (B,), ok (B,) [a resting angle exists within the sweep
    and the current pose is not deeply penetrating], gap (B,)."""
    B = p_h.shape[0]
    dev = p_h.device
    # gravity direction of the hinge: sign of the weight's moment about the axis
    c0, R0 = plate_pose(p_h, R_h, psi0, R_gb, g_b)
    ahat = R_h[:, :, 1]
    W = torch.zeros((B, 3), device=dev); W[:, 2] = -mass * G
    M = torch.cross(c0 - p_h, W, dim=1)
    s = torch.sign((M * ahat).sum(1))
    s = torch.where(s == 0, torch.ones_like(s), s)
    ks = torch.arange(-n_up, n_down + 1, device=dev, dtype=torch.float32)
    psis = psi0.unsqueeze(1) + s.unsqueeze(1) * ks.unsqueeze(0) * math.radians(step_deg)  # (B,L)
    L = psis.shape[1]
    ph = p_h.unsqueeze(1).expand(B, L, 3).reshape(-1, 3)
    Rh = R_h.unsqueeze(1).expand(B, L, 3, 3).reshape(-1, 3, 3)
    gL = g_b.repeat_interleave(L, 0) if g_b.dim() == 2 else g_b
    cL, RL = plate_pose(ph, Rh, psis.reshape(-1), R_gb, gL)
    gap, _, _, _ = gap_features(cL, RL, h, terr.repeat_interleave(L, 0))
    Gm = gap.amin(1).view(B, L)                             # (B,L)
    pos = Gm >= -tol
    # first index k (in sweep order) with G < 0 preceded by G >= 0
    neg = ~pos
    prev_pos = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=dev), pos[:, :-1]], 1)
    cross = neg & prev_pos
    has = cross.any(1)
    k = torch.where(has, cross.float().argmax(1), torch.zeros_like(has, dtype=torch.long))
    lo = psis.gather(1, (k - 1).clamp_min(0).unsqueeze(1)).squeeze(1)
    hi = psis.gather(1, k.unsqueeze(1)).squeeze(1)
    for _ in range(bisect):
        mid = 0.5 * (lo + hi)
        cm, Rm = plate_pose(p_h, R_h, mid, R_gb, g_b)
        gm, _, _, _ = gap_features(cm, Rm, h, terr)
        gmin = gm.amin(1)
        good = gmin >= -tol
        lo = torch.where(good, mid, lo)
        hi = torch.where(good, hi, mid)
    psi = lo
    cf, Rf = plate_pose(p_h, R_h, psi, R_gb, g_b)
    gf, _, _, _ = gap_features(cf, Rf, h, terr)
    return psi, has, gf.amin(1)


def lowest_unique(gap, pts, nrm, k_max=4, tol=2e-3):
    """The k_max lowest DISTINCT features (duplicates in xy dropped)."""
    xy = pts[..., :2]
    same = ((xy.unsqueeze(2) - xy.unsqueeze(1)).abs().amax(-1) < 1e-5)   # (B,F,F)
    F = xy.shape[1]
    earlier = torch.tril(torch.ones((F, F), dtype=torch.bool, device=gap.device), diagonal=-1)
    fin = torch.isfinite(gap)
    dup = (same & earlier.unsqueeze(0) & fin.unsqueeze(1)).any(-1)
    gap = torch.where(dup, torch.full_like(gap, float('inf')), gap)
    order = gap.argsort(1)[:, :k_max]
    g_k = gap.gather(1, order)
    idx = order.unsqueeze(-1).expand(-1, -1, 3)
    active = g_k <= tol
    return pts.gather(1, idx), nrm.gather(1, idx), active, g_k


def contacts_at(c, R, h, terr, tol=2e-3, k_max=4):
    """Up to k_max contact points (lowest distinct gaps within tol): points
    (B,K,3), normals (B,K,3), active (B,K), count (B,), gaps (B,K)."""
    gap, pts, nrm, edge = gap_features(c, R, h, terr)
    pk, nk, active, g_k = lowest_unique(gap, pts, nrm, k_max, tol)
    return pk, nk, active, active.sum(1), g_k


def _proj_cone(v, n, mu):
    """Projection onto the second-order cone {|v_t| <= mu v_n} with axis n."""
    vn = (v * n).sum(-1, keepdim=True)
    vt = v - vn * n
    t = vt.norm(dim=-1, keepdim=True)
    inside = t <= mu * vn
    polar = mu * t + vn <= 0
    alpha = (vn + mu * t) / (1 + mu * mu)
    proj = alpha * n + alpha * mu * vt / t.clamp_min(1e-12)
    out = torch.where(inside, v, proj)
    out = torch.where(polar, torch.zeros_like(v), out)
    return out


def _proj_ray(v, d):
    lam = (v * d).sum(-1, keepdim=True).clamp_min(0.0)
    return lam * d


def hand_wrench(g, ahat, c, mass, pts, nrms, active, mu, M_max, slide_dir=None,
                slide_mu=None, iters=40, rho=1.0, w_m=1.0, eps_c=1e-3, hinge_free=True, bhat=None):
    """Minimum-norm hand wrench (force f, moment m with m.ahat = 0 and
    |m| <= M_max) balancing the plate's weight with the contacts.

    slide_dir (B,K,3) or None: for sliding contacts the force is
    lam * (n - mu t_hat) with t_hat the slip direction; pass the unit
    slip direction there and zeros (not sliding) elsewhere.

    Returns f (B,3), m (B,3), contact forces (B,K,3), feasible (B,),
    residual (B,) relative to the weight."""
    B, K, _ = pts.shape
    dev = g.device
    mg = mass * G
    if torch.is_tensor(mg):
        mg = mg.view(B, 1)
    W = torch.zeros((B, 3), device=dev); W[:, 2:3] = -mg if torch.is_tensor(mg) else torch.full((B, 1), -mg, device=dev)
    nx = 6 + 3 * K
    # equality rows E x = b, x = [f, m, c_1..c_K]
    E = torch.zeros((B, 6, nx), device=dev)
    E[:, :3, :3] = torch.eye(3, device=dev)
    E[:, 3:, 3:6] = torch.eye(3, device=dev)
    lever = pts - g.unsqueeze(1)                            # (B,K,3)
    for k in range(K):
        E[:, :3, 6 + 3 * k:9 + 3 * k] = torch.eye(3, device=dev)
        E[:, 3:, 6 + 3 * k:9 + 3 * k] = skew(lever[:, k])
    b = torch.cat([-W, -torch.cross(c - g, W, dim=1)], 1)   # (B,6)
    # objective weights
    qdiag = torch.cat([torch.ones(3, device=dev), w_m * torch.ones(3, device=dev),
                       eps_c * torch.ones(3 * K, device=dev)])
    Qr = torch.diag(qdiag + rho).unsqueeze(0).expand(B, nx, nx)
    KKT = torch.zeros((B, nx + 6, nx + 6), device=dev)
    KKT[:, :nx, :nx] = Qr
    KKT[:, :nx, nx:] = E.transpose(-1, -2)
    KKT[:, nx:, :nx] = E
    KKT_inv = torch.linalg.pinv(KKT)
    act3 = active.unsqueeze(-1).float()
    sliding = None
    if slide_dir is not None:
        sliding = slide_dir.norm(dim=-1) > 0.5
        mu_k = mu if slide_mu is None else slide_mu.unsqueeze(-1)
        d_ray = nrms - mu_k * slide_dir
        d_ray = d_ray / d_ray.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    z = torch.zeros((B, nx), device=dev)
    u = torch.zeros((B, nx), device=dev)
    for _ in range(iters):
        v = z - u
        rhs = torch.cat([rho * v, b], 1)
        sol = (KKT_inv @ rhs.unsqueeze(-1)).squeeze(-1)
        x = sol[:, :nx]
        w = x + u
        # projections
        zf = w[:, :3]
        zm = w[:, 3:6]
        if bhat is not None and isinstance(M_max, (tuple, list)):
            # anisotropic cap in the plate frame: |m.bhat| <= M_max[0] (roll about
            # the plate's long axis: pad pressure shift + friction couple through
            # the thickness), |m.nhat| <= M_max[1] (yaw about the plate normal:
            # pad friction only); the hinge component (about ahat) is free/zero
            nhat = torch.cross(ahat, bhat, dim=1)
            mb = (zm * bhat).sum(1, keepdim=True).clamp(-M_max[0], M_max[0])
            mn = (zm * nhat).sum(1, keepdim=True).clamp(-M_max[1], M_max[1])
            ma = torch.zeros_like(mb) if hinge_free else (zm * ahat).sum(1, keepdim=True)
            if not hinge_free and len(M_max) > 2:
                ma = ma.clamp(-M_max[2], M_max[2])           # pinch-line (hinge) capacity: pad pressure shift over the pad depth
            zm = mb * bhat + mn * nhat + ma * ahat
        else:
            if hinge_free:
                zm = zm - (zm * ahat).sum(1, keepdim=True) * ahat
            nm = zm.norm(dim=1, keepdim=True)
            zm = torch.where(nm > M_max, zm * (M_max / nm.clamp_min(1e-12)), zm)
        zc = w[:, 6:].view(B, K, 3)
        pc = _proj_cone(zc, nrms, mu)
        if sliding is not None:
            pr = _proj_ray(zc, d_ray)
            pc = torch.where(sliding.unsqueeze(-1), pr, pc)
        pc = pc * act3
        z = torch.cat([zf, zm, pc.reshape(B, -1)], 1)
        u = u + x - z
    f = z[:, :3]
    m = z[:, 3:6]
    cf = z[:, 6:].view(B, K, 3)
    resid = (torch.einsum('bij,bj->bi', E, z) - b)
    r = torch.cat([resid[:, :3] / mg, resid[:, 3:] / (mg * 0.5)], 1).norm(dim=1)   # mg (B,1) or float
    return f, m, cf, r < 0.03, r


# ---------------------------------------------------------------------
# Passive orientation (ball joint at the grasp point): the plate hangs
# from g and settles to a local minimum of its potential energy under
# the non-penetration constraint. Projected descent on SO(3): the
# descent direction (rotate the centre of mass downwards about g) is
# projected off the active contacts' constraint normals, then a
# backtracking line search keeps the gap non-negative.
def _log_so3(R):
    """Rotation vector (B,3) of R (B,3,3)."""
    cos = ((R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1) * 0.5).clamp(-1, 1)
    th = torch.acos(cos)
    w = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    s = torch.sin(th)
    fac = torch.where(s.abs() > 1e-6, th / (2 * s.clamp_min(1e-12)), torch.full_like(th, 0.5))
    return w * fac.unsqueeze(1)


def _exp_so3(d):
    th = d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    k = d / th
    K = skew(k)
    th = th.unsqueeze(-1)
    I = torch.eye(3, device=d.device).expand_as(K)
    return I + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def _project_cone(d0, A, act):
    """Exact projection of d0 (B,3) onto {d : a_i . d >= 0 for active i}
    with A (B,K,3), act (B,K): enumerate single constraints and pairs
    (3 variables, so at most 2 independent active constraints matter)."""
    B, K, _ = A.shape
    dev = d0.device
    best = d0.clone()
    viol0 = ((A * d0.unsqueeze(1)).sum(-1) < -1e-9) & act
    need = viol0.any(1)
    best_dist = torch.full((B,), float('inf'), device=dev)
    best = torch.where(need.unsqueeze(1), torch.zeros_like(d0), d0)
    best_dist = torch.where(need, d0.norm(dim=1) ** 2, torch.zeros_like(best_dist))
    An = A / A.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    cands = []
    for i in range(K):                          # single constraint i active
        ai = An[:, i]
        di = d0 - ((ai * d0).sum(1).clamp(max=0.0)).unsqueeze(1) * ai
        cands.append((di, act[:, i]))
    for i in range(K):
        for j in range(i + 1, K):               # pair (i, j): project onto their intersection line
            ai, aj = An[:, i], An[:, j]
            line = torch.cross(ai, aj, dim=1)
            ln = line.norm(dim=1, keepdim=True)
            line = line / ln.clamp_min(1e-9)
            dij = (line * d0).sum(1, keepdim=True) * line
            cands.append((dij, act[:, i] & act[:, j] & (ln.squeeze(1) > 1e-6)))
    for dc, ok in cands:
        feas = ((A * dc.unsqueeze(1)).sum(-1) >= -1e-9) | ~act
        feas = feas.all(1) & ok
        dist = (dc - d0).norm(dim=1) ** 2
        better = need & feas & (dist < best_dist)
        best = torch.where(better.unsqueeze(1), dc, best)
        best_dist = torch.where(better, dist, best_dist)
    return best


_DIRS = None


def _dirs(dev):
    global _DIRS
    if _DIRS is None or _DIRS.device != dev:
        d = torch.tensor([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                          if (i, j, k) != (0, 0, 0)], dtype=torch.float32, device=dev)
        _DIRS = d / d.norm(dim=1, keepdim=True)
    return _DIRS


def rest_orientation(g, R0, g_b, h, terr, iters=14, step_deg=4.0, tol=1e-4, min_step_deg=0.05, n_rand=38,
                     step_max_deg=None, fric=None, rot=None, **_):
    step_max_deg = step_deg if step_max_deg is None else step_max_deg
    """Rotation R (B,3,3) of the plate hanging from g (B,3) with body
    grasp point g_b (B,3), settled on the terrain from R0: derivative-
    free pattern search on the rotation vector (26 directions, step
    halved when no feasible improvement), minimising the centre height
    under gap >= -tol. Returns R, ok (B,) [contact reached], gap (B,).

    fric = (pb, Nf, p_prev, n_prev, mu) adds Coulomb dissipation to the
    objective (incremental potential): pb (B,K,3) body coordinates of the
    contact points of the previous step, Nf (B,K) their normal forces in
    units of the weight (0 = absent), p_prev (B,K,3) their world position,
    n_prev (B,K,3) their normals, mu the friction coefficient.  A candidate
    pose pays mu*Nf*|tangential displacement of the material point| (in
    metres of centre height), so a loaded contact sticks unless sliding
    lowers the centre by more than the friction work -- the plate can then
    roll about a sticking point instead of always sliding to the
    frictionless minimum."""
    B = g.shape[0]
    dev = g.device
    D0 = _dirs(dev)                                          # (26,3) fixed lattice
    nD = D0.shape[0] + n_rand + 12
    R = R0.clone()
    step = torch.full((B,), math.radians(step_deg), device=dev)
    gL = g.repeat_interleave(nD, 0)
    gbL = g_b.repeat_interleave(nD, 0) if g_b.dim() == 2 else g_b
    terrL = terr.repeat_interleave(nD, 0)
    ez = torch.zeros((B, 3), device=dev); ez[:, 2] = 1.0
    if fric is not None:
        pb, Nf, p_prev, n_prev, mu = fric
        wf = (Nf * mu).clamp_min(0.0)                          # (B,K) friction weight per contact
    if rot is not None:
        # slip-limited grasp: rotating the plate relative to the wrist frame R_H
        # (from its previous relative pose Q_prev) costs caps_i * |dtheta_i| per
        # body axis (caps in metres of centre height per radian = M_i / mg;
        # 0 about the free hinge axis) -- rotational Coulomb friction, so the
        # plate follows the wrist until the holding moment exceeds the cap
        R_H, Q_prev, caps = rot
        A_prev = R_H @ Q_prev                                  # (B,3,3): plate pose that costs nothing
        caps = caps.expand(B, 3) if caps.dim() == 2 else caps.view(1, 3).expand(B, 3)

    def rot_cost(Rc, rep):
        if rot is None:
            return torch.zeros(Rc.shape[0], device=dev)
        Ap = A_prev.repeat_interleave(rep, 0) if rep > 1 else A_prev
        cp = caps.repeat_interleave(rep, 0) if rep > 1 else caps
        th = _log_so3(Ap.transpose(-1, -2) @ Rc)               # relative rotation, in the plate frame
        return (cp * th.abs()).sum(1)

    def fric_cost(c, Rc, rep):
        if fric is None:
            return torch.zeros(c.shape[0], device=dev)
        pbr = pb.repeat_interleave(rep, 0) if rep > 1 else pb
        ppr = p_prev.repeat_interleave(rep, 0) if rep > 1 else p_prev
        nnr = n_prev.repeat_interleave(rep, 0) if rep > 1 else n_prev
        wfr = wf.repeat_interleave(rep, 0) if rep > 1 else wf
        pn = c.unsqueeze(1) + torch.einsum('bij,bkj->bki', Rc, pbr)
        d = pn - ppr
        d = d - (d * nnr).sum(-1, keepdim=True) * nnr
        return (wfr * d.norm(dim=-1)).sum(1)

    def eval_R(Rc):
        c = g - (Rc @ (g_b if g_b.dim() == 2 else g_b.expand(B, 3)).unsqueeze(-1)).squeeze(-1)
        gp, pts, _, _ = gap_features(c, Rc, h, terr)
        gmin, order = gp.topk(2, dim=1, largest=False)
        p2 = pts.gather(1, order.unsqueeze(-1).expand(-1, -1, 3))            # (B,2,3) two lowest features
        return c[:, 2] + fric_cost(c, Rc, 1) + rot_cost(Rc, 1), gmin[:, 0], p2

    def contact_dirs(p2):
        """Rotations that keep a resting feature fixed (about the axis g->p_i)
        and the one that keeps both lowest features at their height: the
        boundary directions of the feasible cone, which the fixed lattice
        misses (a single-contact plate must be able to roll on that point)."""
        r = p2 - g.unsqueeze(1)                                              # (B,2,3)
        r = r / r.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        w = torch.cross(torch.cross(r[:, 0], ez, dim=-1), torch.cross(r[:, 1], ez, dim=-1), dim=-1)
        w = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        Dc = torch.stack([r[:, 0], -r[:, 0], r[:, 1], -r[:, 1], w, -w], 1)   # (B,6,3)
        return Dc

    z_cur, g_cur, p2 = eval_R(R)

    def drop(R, g_cur):
        """A plate hanging free of the terrain (gap > tol) drops along the
        steepest-descent rotation until it touches (ladder + bisection): the
        pinch cannot hold the plate in the air, so a hovering pose is not a
        rest pose whatever the grasp friction says."""
        need = g_cur > tol
        if not need.any():
            return R
        c = g - (R @ (g_b if g_b.dim() == 2 else g_b.expand(B, 3)).unsqueeze(-1)).squeeze(-1)
        w = -torch.cross(c - g, ez, dim=-1)
        w = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        lo = torch.zeros(B, device=dev)
        hi = torch.full((B,), math.radians(max(step_deg, 1.0)), device=dev)

        def gap_at(alpha):
            Ra = _exp_so3((alpha.unsqueeze(1) * w)) @ R
            _, ga, _ = eval_R(Ra)
            return ga

        for _ in range(6):                        # ladder: grow until contact
            ga = gap_at(hi)
            grow = need & (ga > tol) & (hi < math.radians(45.0))
            lo = torch.where(grow, hi, lo)
            hi = torch.where(grow, hi * 2, hi)
        for _ in range(10):                       # bisection: largest feasible angle
            mid = (lo + hi) / 2
            ga = gap_at(mid)
            ok_mid = ga >= -tol
            lo = torch.where(ok_mid, mid, lo)
            hi = torch.where(ok_mid, hi, mid)
        Rd = _exp_so3((lo.unsqueeze(1) * w)) @ R
        return torch.where(need.view(B, 1, 1), Rd, R)

    # stage 0: start the pattern search from contact
    if (g_cur > tol).any():
        R = drop(R, g_cur)
        z_cur, g_cur, p2 = eval_R(R)
    for it in range(iters):
        Dr = torch.randn((B, n_rand, 3), device=dev)
        Dr = Dr / Dr.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        Db = torch.cat([R.transpose(-1, -2), -R.transpose(-1, -2)], 1)             # (B,6,3) +- body axes (hinge etc.)
        D = torch.cat([D0.unsqueeze(0).expand(B, -1, -1), Dr, contact_dirs(p2), Db], 1)   # (B,nD,3)
        delta = D * step.view(B, 1, 1)
        Rc = _exp_so3(delta.reshape(-1, 3)) @ R.repeat_interleave(nD, 0)     # (B*26,3,3)
        cc = gL - (Rc @ gbL.unsqueeze(-1)).squeeze(-1)
        gp, _, _, _ = gap_features(cc, Rc, h, terrL)
        gmin = gp.amin(1).view(B, nD)
        zc = (cc[:, 2] + fric_cost(cc, Rc, nD) + rot_cost(Rc, nD)).view(B, nD)
        pen = g_cur < -tol                                                   # currently penetrating: climb out
        score = torch.where(pen.unsqueeze(1), -gmin, zc)
        feas = torch.where(pen.unsqueeze(1), gmin > g_cur.unsqueeze(1), gmin >= -tol)
        score = torch.where(feas, score, torch.full_like(score, float('inf')))
        best = score.argmin(1)
        best_score = score.gather(1, best.unsqueeze(1)).squeeze(1)
        cur_score = torch.where(pen, -g_cur, z_cur)
        improve = best_score < cur_score - 1e-7
        Rb = Rc.view(B, nD, 3, 3)[torch.arange(B, device=dev), best]
        R = torch.where(improve.view(B, 1, 1), Rb, R)
        z_cur = torch.where(improve, zc.gather(1, best.unsqueeze(1)).squeeze(1), z_cur)
        g_cur = torch.where(improve, gmin.gather(1, best.unsqueeze(1)).squeeze(1), g_cur)
        step = torch.where(improve, torch.minimum(step * 1.5, torch.full_like(step, math.radians(step_max_deg))),
                           step * 0.5).clamp_min(math.radians(min_step_deg))
        if improve.any():
            _, _, p2 = eval_R(R)
    z_cur, g_cur, _ = eval_R(R)
    # stage 2: a search that ended hovering (e.g. after climbing out of a
    # penetration) is brought back to contact
    if (g_cur > tol).any():
        R = drop(R, g_cur)
        z_cur, g_cur, _ = eval_R(R)
    R = _orthonormalize(R)                                   # composed exponentials drift; keep R in SO(3)
    z_cur, g_cur, _ = eval_R(R)
    return R, g_cur <= 2e-3, g_cur


def _orthonormalize(R):
    U, _, Vh = torch.linalg.svd(R)
    Rn = U @ Vh
    det = torch.det(Rn)
    U2 = U.clone(); U2[:, :, 2] = U2[:, :, 2] * det.sign().unsqueeze(1)
    return torch.where((det < 0).view(-1, 1, 1), U2 @ Vh, Rn)
