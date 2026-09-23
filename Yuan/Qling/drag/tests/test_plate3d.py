"""Checks for plate3d: exact gap vs brute-force sampling, hinge rest,
statics vs SLSQP, and the planar limit."""
import matplotlib  # noqa
import math
import numpy as np
import torch
from scipy.optimize import minimize

from drag import plate3d as P

torch.manual_seed(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
h = torch.tensor([0.41, 0.82, 0.015], device=dev)
terr = torch.tensor([[-0.9, 0.9, 0.70, 1.44, 0.295, 0.295 - 0.755, 0.0]], device=dev)


def rand_pose(B):
    c = torch.tensor([-0.41, 1.07, 0.5], device=dev) + 0.3 * torch.randn(B, 3, device=dev)
    ax = torch.randn(B, 3, device=dev); ax = ax / ax.norm(dim=1, keepdim=True)
    ang = 0.8 * torch.randn(B, device=dev)
    Kx = P.skew(ax)
    R = torch.eye(3, device=dev) + torch.sin(ang)[:, None, None] * Kx + (1 - torch.cos(ang))[:, None, None] * (Kx @ Kx)
    return c, R


def brute_gap(c, R, h, terr, n=160):
    """Min over a dense grid of the box's lower surface: sample body points on all faces."""
    B = c.shape[0]
    u = torch.linspace(-1, 1, n, device=dev)
    pts = []
    for face in range(3):
        for sgn in (-1.0, 1.0):
            gi, gj = torch.meshgrid(u, u, indexing='ij')
            p = torch.zeros((n * n, 3), device=dev)
            others = [k for k in range(3) if k != face]
            p[:, others[0]] = gi.flatten() * h[others[0]]
            p[:, others[1]] = gj.flatten() * h[others[1]]
            p[:, face] = sgn * h[face]
            pts.append(p)
    body = torch.cat(pts, 0)                                # (M,3)
    w = c.unsqueeze(1) + torch.einsum('bij,mj->bmi', R, body)
    hh = P.terrain_h(w[..., :2], terr.expand(B, -1))
    return (w[..., 2] - hh).amin(1)


def test_gap():
    B = 64
    c, R = rand_pose(B)
    gap, pts, nrm, _ = P.gap_features(c, R, h, terr.expand(B, -1))
    g_exact = gap.amin(1)
    g_brute = brute_gap(c, R, h, terr.expand(B, -1))
    err = (g_exact - g_brute).abs()
    print(f'gap: exact vs brute max |diff| {float(err.max()):.4f} m (brute is >= exact by sampling; '
          f'mean {float((g_brute - g_exact).mean()):+.4f})')
    assert bool((g_brute - g_exact >= -2e-3).all()), 'exact gap above a sampled point'
    assert float(err.max()) < 0.02


def test_hinge():
    B = 32
    R_gb = torch.tensor([[0., 1, 0], [0, 0, 1], [1, 0, 0]], device=dev)   # hand axes in body
    g_b = torch.tensor([0.0, -0.82 + 0.015, 0.0], device=dev)
    # plate flat on the table, hand at the near short edge: hinge should return ~0
    c0 = torch.tensor([-0.41, 1.07, 0.295 + 0.015], device=dev).expand(B, 3).clone()
    R0 = torch.eye(3, device=dev).expand(B, 3, 3).clone()
    g = c0 + (R0 @ g_b)
    R_h = R0 @ R_gb
    psi0 = 0.3 * torch.randn(B, device=dev)
    psi, ok, gap = P.rest_hinge(g, R_h, psi0, R_gb, g_b, h, terr.expand(B, -1), 2.5)
    print(f'hinge from flat: ok {float(ok.float().mean()):.2f}  |psi| max {float(psi.abs().max()):.4f} rad  gap max {float(gap.abs().max()):.5f}')
    assert bool(ok.all()) and float(psi.abs().max()) < 0.01
    # lift the hand 0.3 m: plate should rest on a table edge/corner with a positive hinge angle
    g2 = g.clone(); g2[:, 2] += 0.3
    psi2, ok2, gap2 = P.rest_hinge(g2, R_h, torch.zeros(B, device=dev), R_gb, g_b, h, terr.expand(B, -1), 2.5)
    c2, R2 = P.plate_pose(g2, R_h, psi2, R_gb, g_b)
    pts, nrm, act, nc, gk = P.contacts_at(c2, R2, h, terr.expand(B, -1))
    print(f'hand +0.3 m: psi {float(psi2[0]):.3f} rad ({math.degrees(float(psi2[0])):.1f} deg), contacts {int(nc[0])}, gap {float(gap2[0]):.5f}')
    assert bool(ok2.all()) and float(gap2.abs().max()) < 1e-3


def slsqp_wrench(g, ahat, c, mass, pts, nrms, active, mu, M_max):
    """Reference: minimise |f|^2 + |m|^2 s.t. balance and cones (SLSQP, one env)."""
    K = pts.shape[0]
    W = np.array([0, 0, -mass * P.G])
    idx = [k for k in range(K) if active[k]]

    def unpack(x):
        f, m = x[:3], x[3:6]
        cs = {k: x[6 + 3 * i:9 + 3 * i] for i, k in enumerate(idx)}
        return f, m, cs

    def obj(x):
        f, m, cs = unpack(x)
        return f @ f + m @ m + 1e-3 * sum(cc @ cc for cc in cs.values())

    cons = []
    def eq(x):
        f, m, cs = unpack(x)
        F = f + sum(cs.values()) + W
        Mo = m + sum(np.cross(pts[k] - g, cs[k]) for k in idx) + np.cross(c - g, W)
        return np.concatenate([F, Mo, [m @ ahat]])
    cons.append({'type': 'eq', 'fun': eq})
    for i, k in enumerate(idx):
        n = nrms[k]
        def cone(x, i=i, n=n):
            cc = x[6 + 3 * i:9 + 3 * i]
            vn = cc @ n; vt = cc - vn * n
            return np.array([vn, mu * vn - np.linalg.norm(vt) + 1e-9])
        cons.append({'type': 'ineq', 'fun': cone})
    cons.append({'type': 'ineq', 'fun': lambda x: M_max ** 2 - x[3:6] @ x[3:6]})
    x0 = np.zeros(6 + 3 * len(idx))
    res = minimize(obj, x0, constraints=cons, method='SLSQP', options=dict(maxiter=500, ftol=1e-10))
    return res


def test_statics():
    """Rest poses from random hand poses (lifted, rolled, yawed) with the end pinch;
    ADMM vs SLSQP on feasibility and hand force."""
    B = 32
    R_gb = torch.tensor([[0., 1, 0], [0, 0, 1], [1, 0, 0]], device=dev)
    g_b = torch.tensor([-0.1, -0.82 + 0.015, 0.0], device=dev)
    c0 = torch.tensor([-0.41, 1.07, 0.295 + 0.015], device=dev).expand(B, 3).clone()
    R0 = torch.eye(3, device=dev).expand(B, 3, 3).clone()
    g = c0 + (R0 @ g_b)
    g = g + torch.stack([0.1 * torch.randn(B, device=dev), 0.05 * torch.randn(B, device=dev),
                         0.35 * torch.rand(B, device=dev)], 1)
    roll = 0.3 * torch.randn(B, device=dev); yaw = 0.2 * torch.randn(B, device=dev)
    Rr = P.rot_y(roll)
    cz, sz = torch.cos(yaw), torch.sin(yaw); z0 = torch.zeros_like(cz); o = torch.ones_like(cz)
    Rz = torch.stack([torch.stack([cz, -sz, z0], -1), torch.stack([sz, cz, z0], -1), torch.stack([z0, z0, o], -1)], -2)
    R_h = Rz @ Rr @ R0 @ R_gb
    psi, ok, gap = P.rest_hinge(g, R_h, torch.zeros(B, device=dev), R_gb, g_b, h, terr.expand(B, -1), 2.5)
    c, R = P.plate_pose(g, R_h, psi, R_gb, g_b)
    ahat = R_h[:, :, 1]
    pts, nrm, act, nc, gk = P.contacts_at(c, R, h, terr.expand(B, -1), tol=3e-3)
    print(f'rest poses: hinge ok {float(ok.float().mean()):.2f}, contacts histogram {torch.bincount(nc, minlength=5).tolist()}')
    for M_max in (0.0, 2.0):
        f, m, cf, feas, r = P.hand_wrench(g, ahat, c, 2.5, pts, nrm, act, 0.3, M_max)
        n_ref, agree, maxdiff, both = 0, 0, 0.0, 0
        for i in range(min(B, 16)):
            if not bool(ok[i]):
                continue
            res = slsqp_wrench(g[i].cpu().numpy(), ahat[i].cpu().numpy(), c[i].cpu().numpy(), 2.5,
                               pts[i].cpu().numpy(), nrm[i].cpu().numpy(), act[i].cpu().numpy(), 0.3, M_max)
            n_ref += 1
            eqres = np.linalg.norm(res.x[:3] + sum(res.x[6 + 3 * j:9 + 3 * j] for j in range(int(act[i].sum()))) + np.array([0, 0, -2.5 * P.G])) / (2.5 * P.G)
            ref_feas = bool(res.success) and eqres < 0.03
            if ref_feas == bool(feas[i]):
                agree += 1
            if ref_feas and bool(feas[i]):
                both += 1
                maxdiff = max(maxdiff, float(np.linalg.norm(res.x[:3] - f[i].cpu().numpy())) / (2.5 * P.G))
        print(f'statics M_max={M_max}: ADMM feasible {float(feas[ok].float().mean()):.2f} of {int(ok.sum())}; vs SLSQP agreement {agree}/{n_ref}, '
              f'both feasible {both}, max |f| diff {maxdiff:.3f} mg; |f|/mg median {float((f.norm(dim=1)/(2.5*P.G))[feas].median()) if feas.any() else float("nan"):.2f}')


def test_lift_feasibility():
    """Straight lift of the end pinch (no hand roll): is the twisted rest pose holdable?"""
    R_gb = torch.tensor([[0., 1, 0], [0, 0, 1], [1, 0, 0]], device=dev)
    for d in (0.45, 0.61, 0.78):
        g_b = torch.tensor([0.41 - d, -0.82 + 0.015, 0.0], device=dev)
        zs = torch.arange(0.0, 0.61, 0.05, device=dev); B = zs.shape[0]
        c0 = torch.tensor([-0.41, 1.07, 0.295 + 0.015], device=dev).expand(B, 3).clone()
        R0 = torch.eye(3, device=dev).expand(B, 3, 3).clone()
        g = c0 + (R0 @ g_b); g[:, 2] += zs
        R_h = R0 @ R_gb
        psi, ok, gap = P.rest_hinge(g, R_h, torch.zeros(B, device=dev), R_gb, g_b, h, terr.expand(B, -1), 2.5)
        c, R = P.plate_pose(g, R_h, psi, R_gb, g_b)
        pts, nrm, act, nc, gk = P.contacts_at(c, R, h, terr.expand(B, -1), tol=3e-3)
        out = []
        for M_max in (0.0, 2.0):
            f, m, cf, feas, r = P.hand_wrench(g, R_h[:, :, 1], c, 2.5, pts, nrm, act, 0.3, M_max)
            out.append((feas, f.norm(dim=1) / (2.5 * P.G)))
        print(f'lift, grasp {d:.2f} m from pivot: z_hand +' + ' '.join(f'{float(z):.2f}' for z in zs))
        print(f'   hinge deg      : ' + ' '.join(f'{math.degrees(float(v)):5.1f}' for v in psi))
        print(f'   contacts       : ' + ' '.join(f'{int(v):5d}' for v in nc))
        print(f'   feasible M=0   : ' + ' '.join(f'{int(v):5d}' for v in out[0][0]) + '   |f|/mg ' + ' '.join(f'{float(v):.2f}' for v in out[0][1]))
        print(f'   feasible M=2Nm : ' + ' '.join(f'{int(v):5d}' for v in out[1][0]) + '   |f|/mg ' + ' '.join(f'{float(v):.2f}' for v in out[1][1]))


def test_planar_limit():
    """Hand on the lateral centre line (no lateral moment) must reproduce the 2-D law F_perp = mg cos(theta) HL/d."""
    b_small = torch.tensor([0.41, 0.05, 0.015], device=dev)
    R_gb = torch.tensor([[0., 1, 0], [0, 0, 1], [1, 0, 0]], device=dev)
    d = 0.61
    g_b = torch.tensor([0.41 - d, 0.0, 0.0], device=dev)   # hand on the lateral centre line: true planar limit
    B = 5
    ths = torch.tensor([10, 20, 30, 45, 60.], device=dev).deg2rad()
    c = torch.zeros((B, 3), device=dev); R = torch.zeros((B, 3, 3), device=dev)
    for i in range(B):
        Ry = P.rot_y(ths[i:i + 1])[0]; R[i] = Ry
        c[i] = torch.tensor([0.0, 1.07, 0.295], device=dev) + Ry @ torch.tensor([-0.41, 0.0, 0.015], device=dev)
    g = c + (R @ g_b); ahat = R[:, :, 0]
    pts, nrm, act, nc, gk = P.contacts_at(c, R, b_small, terr.expand(B, -1), tol=5e-3)
    f, m, cf, feas, r = P.hand_wrench(g, ahat, c, 2.5, pts, nrm, act, 0.3, 0.0)
    mg = 2.5 * P.G
    nz = R[:, :, 2]
    fperp = (f * nz).sum(1).abs() / mg
    pred = torch.cos(ths) * 0.41 / d
    print('planar limit: tilt ' + ' '.join(f'{math.degrees(float(t)):.0f}' for t in ths))
    print('  F_perp/mg 3-D : ' + ' '.join(f'{float(v):.3f}' for v in fperp) + f'   feasible {feas.tolist()}')
    print('  2-D moment law: ' + ' '.join(f'{float(v):.3f}' for v in pred))


if __name__ == '__main__':
    test_gap(); test_hinge(); test_statics(); test_planar_limit(); test_lift_feasibility()
    print('all checks done')
