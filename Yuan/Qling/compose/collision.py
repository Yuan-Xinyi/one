"""Collision margin of the arm (capsules) and tool points against spheres
and the floor, with its joint-space gradient: an inequality channel like
the cone.

Points are sampled along link capsules; each point is fixed in a link
frame, so its Jacobian column j is axis_j x (c - o_j) for the joints j
that move that link.  The margin is the minimum over (point, obstacle) of
distance - capsule radius; its gradient is that of the active pair.
"""
from __future__ import annotations

import torch

# (frame a, frame b, extension of b along its z, radius, link frame the points are fixed to)
CAPSULES = [(1, 2, 0.0, 0.09, 1), (2, 3, 0.0, 0.055, 2), (3, 4, 0.0, 0.055, 3), (4, 5, 0.0, 0.05, 4),
            (5, 6, 0.0, 0.045, 5), (6, 7, 0.0, 0.045, 6), (7, 7, 0.12, 0.045, 7)]   # gripper body: flange -> 12 cm along the tool axis
N_SAMP = 5


class ArmCollision:
    def __init__(self, kin, device, n_samp=N_SAMP):
        self.kin = kin; self.dev = device
        self.ts = torch.linspace(0, 1, n_samp, device=device).view(1, 1, -1, 1)
        self.link_of = torch.tensor([c[4] for c in CAPSULES], device=device).repeat_interleave(n_samp)   # (Np,)
        self.rad = torch.tensor([c[3] for c in CAPSULES], device=device).repeat_interleave(n_samp)       # (Np,)
        self.axes = kin.axes.to(device)

    def points(self, T, extra=None, extra_link=7, extra_rad=0.01):
        """Capsule sample points (B,Np,3), their link index (Np,), radius (Np,) and
        Jacobians (B,Np,3,7) from link transforms T (B,8,4,4).  extra: (B,K,3)
        world points fixed to frame `extra_link` (tool points)."""
        B = T.shape[0]
        pa = torch.stack([T[:, a, :3, 3] for a, b, e, r, l in CAPSULES], 1)                       # (B,Nc,3)
        pb = torch.stack([T[:, b, :3, 3] + e * T[:, b, :3, 2] for a, b, e, r, l in CAPSULES], 1)
        pts = (pa.unsqueeze(2) + self.ts * (pb - pa).unsqueeze(2)).reshape(B, -1, 3)             # (B,Nc*n,3)
        link = self.link_of; rad = self.rad
        if extra is not None:
            pts = torch.cat([pts, extra], 1)
            link = torch.cat([link, torch.full((extra.shape[1],), extra_link, device=self.dev)])
            rad = torch.cat([rad, torch.full((extra.shape[1],), extra_rad, device=self.dev)])
        # joint j (0-based) has its frame at index j+1 of T: origin o_j, axis R_j @ axes[j]
        o = T[:, 1:8, :3, 3]                                                                       # (B,7,3)
        ax = torch.einsum('bjik,jk->bji', T[:, 1:8, :3, :3], self.axes)                            # (B,7,3)
        r = pts.unsqueeze(2) - o.unsqueeze(1)                                                      # (B,Np,7,3)
        col = torch.cross(ax.unsqueeze(1).expand_as(r), r, dim=-1)                                 # (B,Np,7,3)
        moves = (torch.arange(7, device=self.dev).view(1, -1) + 1 <= link.view(-1, 1)).float()     # (Np,7)
        J = (col * moves.view(1, -1, 7, 1)).permute(0, 1, 3, 2)                                    # (B,Np,3,7)
        return pts, link, rad, J

    def margin(self, T, sph_c, sph_r, sph_act, floor_z, extra=None, sph_v=None):
        """Minimum margin (B,), its joint-space gradient (B,7) and, when the
        spheres move (sph_v (B,M,3)), the margin's external drift rate (B,)
        d m / d t at fixed q = -(n . v_sphere) of the active pair (0 for the floor).
        sph_c (B,M,3), sph_r (B,M), sph_act (B,M) bool; floor_z float."""
        pts, link, rad, J = self.points(T, extra)
        B, Np = pts.shape[:2]
        # spheres
        d = pts.unsqueeze(2) - sph_c.unsqueeze(1)                                                  # (B,Np,M,3)
        dist = d.norm(dim=-1) - sph_r.unsqueeze(1) - rad.view(1, -1, 1)                            # (B,Np,M)
        dist = torch.where(sph_act.unsqueeze(1), dist, torch.full_like(dist, 9.0))
        nrm = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        # floor
        dfl = pts[..., 2] - floor_z - rad.view(1, -1)                                               # (B,Np)
        nfl = torch.zeros_like(pts); nfl[..., 2] = 1.0
        all_d = torch.cat([dist.reshape(B, -1), dfl], 1)                                           # (B, Np*M + Np)
        all_n = torch.cat([nrm.reshape(B, -1, 3), nfl], 1)
        all_J = torch.cat([J.unsqueeze(2).expand(-1, -1, sph_c.shape[1], -1, -1).reshape(B, -1, 3, 7), J], 1)
        m, k = all_d.min(dim=1)
        n_k = all_n[torch.arange(B), k]                                                            # (B,3)
        J_k = all_J[torch.arange(B), k]                                                            # (B,3,7)
        g = (n_k.unsqueeze(1) @ J_k).squeeze(1)
        if sph_v is None:
            return m, g
        M = sph_c.shape[1]
        is_sph = k < Np * M
        v_k = sph_v[torch.arange(B), (k % M).clamp(max=M - 1)]                                    # (B,3)
        drift = torch.where(is_sph, -(n_k * v_k).sum(-1), torch.zeros_like(m))
        return m, g, drift

    def per_margins(self, T, sph_c, sph_r, sph_act, floor_z, extra=None, sph_v=None):
        """Per-obstacle margins: spheres (B,M) with gradients (B,M,7) and drifts
        (B,M) (= -(n . v_sphere) of the closest pair, 0 when sph_v is None),
        and the floor margin (B,) with its gradient (B,7).  Inactive spheres
        get margin 9 and zero gradient."""
        pts, link, rad, J = self.points(T, extra)
        B, Np = pts.shape[:2]; M = sph_c.shape[1]
        d = pts.unsqueeze(2) - sph_c.unsqueeze(1)                                                  # (B,Np,M,3)
        dist = d.norm(dim=-1) - sph_r.unsqueeze(1) - rad.view(1, -1, 1)                            # (B,Np,M)
        nrm = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        ms, k = dist.min(dim=1)                                                                    # (B,M)
        bi = torch.arange(B, device=self.dev).view(-1, 1); mi = torch.arange(M, device=self.dev).view(1, -1)
        n_k = nrm[bi, k, mi]                                                                       # (B,M,3)
        J_k = J[bi, k]                                                                             # (B,M,3,7)
        gs = (n_k.unsqueeze(-2) @ J_k).squeeze(-2)                                                 # (B,M,7)
        ds = -(n_k * sph_v).sum(-1) if sph_v is not None else torch.zeros_like(ms)
        ms = torch.where(sph_act, ms, torch.full_like(ms, 9.0))
        gs = gs * sph_act.unsqueeze(-1).float(); ds = ds * sph_act.float()
        dfl = pts[..., 2] - floor_z - rad.view(1, -1)                                               # (B,Np)
        mf, kf = dfl.min(dim=1)
        gf = J[torch.arange(B, device=self.dev), kf][:, 2, :]                                      # n = e_z
        return ms, gs, ds, mf, gf

    def halfspace(self, T, c, n, extra=None):
        """Margin (B,) of all points against the half-space (x - c) . n >= 0
        (c, n (B,3), n unit) and its gradient (B,7)."""
        pts, link, rad, J = self.points(T, extra)
        B = pts.shape[0]
        dd = ((pts - c.unsqueeze(1)) * n.unsqueeze(1)).sum(-1) - rad.view(1, -1)                   # (B,Np)
        m, k = dd.min(dim=1)
        g = (n.unsqueeze(1) @ J[torch.arange(B, device=self.dev), k]).squeeze(1)
        return m, g


if __name__ == '__main__':
    # checks: point Jacobian of the flange vs kin.fk_jac; margin gradient vs finite differences
    import sys
    sys.path.insert(0, '.')
    from drag.ijrr_root import add_ijrr_path
    add_ijrr_path()
    from Yuan.IJRR.kinematics.batched_chain_kin import BatchedChainKinematics
    dev = 'cpu'
    kin = BatchedChainKinematics('xarm7', device=dev, dtype=torch.float64, tcp_offset=0.0)
    col = ArmCollision(kin, dev)
    q = torch.rand((4, 7), dtype=torch.float64) * 1.0 - 0.5
    T = kin.link_transforms(q)
    p, R, J, _ = kin.fk_jac(q)
    pts, link, rad, Jp = col.points(T)
    # the last capsule starts at the flange: its first sample point is the flange
    i = (len(CAPSULES) - 1) * N_SAMP
    print('flange point error', float((pts[:, i] - p).abs().max()), ' Jacobian error', float((Jp[:, i] - J[:, :3]).abs().max()))
    sph_c = torch.tensor([[[0.3, 0.1, 0.4], [0.0, -0.4, 0.3]]], dtype=torch.float64).expand(4, -1, -1)
    sph_r = torch.full((4, 2), 0.05, dtype=torch.float64); act = torch.ones((4, 2), dtype=torch.bool)
    m, g = col.margin(T, sph_c, sph_r, act, -0.46)
    eps = 1e-6; g_fd = torch.zeros_like(g)
    for j in range(7):
        dq = torch.zeros_like(q); dq[:, j] = eps
        m2, _ = col.margin(kin.link_transforms(q + dq), sph_c, sph_r, act, -0.46)
        g_fd[:, j] = (m2 - m) / eps
    print('margins', m.numpy().round(3), ' gradient error vs finite differences', float((g - g_fd).abs().max()))
    ms, gs, ds, mf, gf = col.per_margins(T, sph_c, sph_r, act, -0.46)
    print('per-sphere min vs joint min', float((torch.minimum(ms.min(1).values, mf) - m).abs().max()))
    c = torch.tensor([[0.2, 0.3, 0.1]], dtype=torch.float64).expand(4, -1); nn = torch.tensor([[-0.6, -0.8, 0.0]], dtype=torch.float64).expand(4, -1)
    mh, gh = col.halfspace(T, c, nn); gh_fd = torch.zeros_like(gh)
    for j in range(7):
        dq = torch.zeros_like(q); dq[:, j] = eps
        m2, _ = col.halfspace(kin.link_transforms(q + dq), c, nn)
        gh_fd[:, j] = (m2 - mh) / eps
    print('half-space margins', mh.numpy().round(3), ' gradient error', float((gh - gh_fd).abs().max()))
