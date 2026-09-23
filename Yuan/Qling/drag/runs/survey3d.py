"""Feasible rest states of the 3-D plate across the flip angle, for several hand moment caps."""
import matplotlib, math, torch
from drag import plate3d as P
dev='cuda'; h = torch.tensor([0.41, 0.82, 0.015], device=dev)
terr = torch.tensor([[-0.9, 0.9, 0.70, 1.44, 0.295, 0.295 - 0.755, 0.0]], device=dev)
R_gb = torch.tensor([[0., 1, 0], [0, 0, 1], [1, 0, 0]], device=dev)
torch.manual_seed(0)
B = 20000
d = torch.tensor([0.29, 0.37, 0.45, 0.53, 0.61, 0.70, 0.78], device=dev)[torch.randint(0, 7, (B,), device=dev)]
g_b = torch.stack([0.41 - d, torch.full_like(d, -0.805), torch.zeros_like(d)], 1)
# random hand poses: position in a box over the table near-side, orientation = random rotation
g = torch.stack([-0.9 + 1.2 * torch.rand(B, device=dev), 0.1 + 0.6 * torch.rand(B, device=dev), 0.30 + 0.9 * torch.rand(B, device=dev)], 1)
ax = torch.randn(B, 3, device=dev); ax = ax / ax.norm(dim=1, keepdim=True); ang = math.pi * torch.rand(B, device=dev)
K = P.skew(ax); R_h = torch.eye(3, device=dev) + torch.sin(ang)[:, None, None] * K + (1 - torch.cos(ang))[:, None, None] * (K @ K)
psi, ok, gap = P.rest_hinge(g, R_h, torch.zeros(B, device=dev), R_gb, g_b, h, terr.expand(B, -1), 2.5, n_up=45, n_down=45)
c, R = P.plate_pose(g, R_h, psi, R_gb, g_b)
pts, nrm, act, nc, gk = P.contacts_at(c, R, h, terr.expand(B, -1), tol=3e-3)
on = ok & (nc > 0) & (c[:, 0] > -1.2) & (c[:, 0] < 1.2) & (c[:, 1] > 0.3) & (c[:, 1] < 1.9)
theta = torch.rad2deg(torch.acos(R[:, 2, 2].clamp(-1, 1)))
bins = torch.arange(0, 181, 15.0, device=dev)
print(f'{int(on.sum())} resting states with contact; contacts histogram {torch.bincount(nc[on], minlength=5).tolist()}')
hdr = 'M_max  hinge   ' + ' '.join(f'{int(a):3d}-{int(b):<3d}' for a, b in zip(bins[:-1], bins[1:]))
print(hdr)
for hinge_free in (True, False):
    for M in (0.0, 2.0, 5.0, 10.0, 20.0):
        f, m, cf, feas, r = P.hand_wrench(g, R_h[:, :, 1], c, 2.5, pts, nrm, act, 0.3, M, hinge_free=hinge_free)
        row = []
        for a, b in zip(bins[:-1], bins[1:]):
            sel = on & (theta >= a) & (theta < b)
            row.append(f'{float(feas[sel].float().mean()) if sel.any() else float("nan"):7.2f}')
        print(f'{M:5.1f}  {"free " if hinge_free else "cap  "}  ' + ' '.join(row))
sel = on & (theta > 30) & (theta < 150)
f, m, cf, feas, r = P.hand_wrench(g, R_h[:, :, 1], c, 2.5, pts, nrm, act, 0.3, 2.0)
print('mid-flip (30-150 deg) feasible states with M_max=2, hinge free:', int((feas & sel).sum()), 'of', int(sel.sum()), '; contacts of those:', torch.bincount(nc[feas & sel], minlength=5).tolist())
