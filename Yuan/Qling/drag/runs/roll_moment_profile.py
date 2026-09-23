"""Hinge model (plate follows the wrist except about the pinch line):
hand fixed at a lift height, wrist rolled about the flip axis from 0 to
180 deg; the hinge angle is passive.  Prints the hand moment / force the
statics needs at each roll angle (M_max set high so the solver reports
the minimum-norm moment) -> the moment capacity a gripper needs for a
'lift, then roll' flip.

usage: python -m drag.runs.roll_moment_profile [--zh 0.30] [--d 0.78] [--shift 0.0]
"""
import argparse, math
import matplotlib  # noqa
import torch
from drag import plate3d as P

ap = argparse.ArgumentParser()
ap.add_argument('--zh', type=float, default=0.30)
ap.add_argument('--d', type=float, default=0.78)
ap.add_argument('--shift', type=float, default=0.0)
ap.add_argument('--mass', type=float, default=2.5)
ap.add_argument('--mu', type=float, default=0.3)
ap.add_argument('--M', type=float, default=50.0)
ap.add_argument('--gx', type=float, default=None, help='hand x during the roll (default: stays at the grasp x)')
ap.add_argument('--step', type=float, default=5.0)
args = ap.parse_args()
dev = 'cuda'
h = torch.tensor([0.41, 0.82, 0.015], device=dev)
tz = 0.295
terr = torch.tensor([[-0.9, 0.9, 0.70, 1.44, tz, tz - 0.755, 0.0]], device=dev)
R_gb = torch.tensor([[0., 1, 0], [0, 0, 1], [1, 0, 0]], device=dev)
mg = args.mass * 9.81
d = args.d
g_b = torch.tensor([[0.41 - d, -0.805, 0.0]], device=dev)
yc = 1.07 - args.shift
gx = -d if args.gx is None else args.gx
g = torch.tensor([[gx, yc - 0.805, tz + 0.015 + args.zh]], device=dev)
psi = torch.zeros(1, device=dev)
print(f'hand at ({gx:+.2f},{yc - 0.805:.2f},{tz + 0.015 + args.zh:.3f}), grasp d {d}, shift {args.shift}, mass {args.mass}, mu {args.mu}')
print(' roll  hinge  nc  feas   |f|/mg   |m|[Nm]  m/(mg m)  flip  nz    centre                contacts')
for k in range(int(180 / args.step) + 1):
    th = math.radians(k * args.step)
    Rp0 = P.rot_y(torch.tensor([th], device=dev))          # desired plate rotation (world y = flip axis)
    R_h = Rp0 @ R_gb                                        # wrist frame giving that plate pose at psi = 0
    psi, ok, gap = P.rest_hinge(g, R_h, psi, R_gb, g_b, h, terr, args.mass, narrow=False)
    c, R = P.plate_pose(g, R_h, psi, R_gb, g_b)
    pts, nrm, act, nc, gk = P.contacts_at(c, R, h, terr, tol=3e-3)
    f, m, cf, feas, resid = P.hand_wrench(g, R_h[:, :, 1], c, args.mass, pts, nrm, act, args.mu, args.M)
    flip = math.degrees(math.atan2(abs(float(R[0, 2, 0])), float(R[0, 0, 0])))
    cs = ' '.join(f'({p[0]:+.2f},{p[1]:.2f},{p[2]:.2f})' for p, a in zip(pts[0].tolist(), act[0].tolist()) if a)
    print(f'{k * args.step:5.0f} {math.degrees(float(psi[0])):6.1f} {int(nc[0]):3d} {int(feas[0]):5d} {float(f.norm()) / mg:8.2f} '
          f'{float(m.norm()):8.2f} {float(m.norm()) / mg:8.3f} {flip:5.1f} {float(R[0, 2, 2]):+.2f}  '
          f'({c[0,0]:+.2f},{c[0,1]:.2f},{c[0,2]:.2f})  {cs}' + ('' if ok[0] else '  [no rest]'))
