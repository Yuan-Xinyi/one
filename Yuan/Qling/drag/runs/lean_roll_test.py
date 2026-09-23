"""Physics probe: lift the near short edge into the lean (plate resting on the
far table edge), then push the hand sideways towards the pivot.  With
Coulomb stick at the far-edge contact the plate should roll about the axis
hand -> contact instead of sliding along the edge.  Prints the flip angle
along the way for several friction coefficients / grasps.

usage: python -m drag.runs.lean_roll_test [--M 2] [--mass 2.5]
"""
import argparse, math
import matplotlib  # noqa
import torch
from drag import plate3d as P

ap = argparse.ArgumentParser()
ap.add_argument('--M', type=float, default=2.0)
ap.add_argument('--mass', type=float, default=2.5)
ap.add_argument('--zh', type=float, default=0.50, help='lift height above the table before pushing')
ap.add_argument('--shift', type=float, default=0.0)
ap.add_argument('--mus', default='0.3,0.5,0.7')
ap.add_argument('--ds', default='0.61,0.78')
ap.add_argument('--push_x', type=float, default=0.9, help='lateral hand travel')
ap.add_argument('--push_z', type=float, default=0.0, help='vertical travel during the push (signed)')
ap.add_argument('--save', default='')
args = ap.parse_args()
dev = 'cuda'
torch.manual_seed(0)
h = torch.tensor([0.41, 0.82, 0.015], device=dev)
tz = 0.295
terr = torch.tensor([[-0.9, 0.9, 0.70, 1.44, tz, tz - 0.755, 0.0]], device=dev)
mg = args.mass * 9.81


def run(mu, d, verbose=True):
    g_b = torch.tensor([[0.41 - d, -0.805, 0.0]], device=dev)
    c0 = torch.tensor([-0.41, 1.07 - args.shift, tz + 0.015], device=dev)
    g0 = c0 + g_b[0]
    R = torch.eye(3, device=dev)[None].clone()
    fric = None
    n_up = int(round(args.zh / 0.01))
    n_push = int(round(args.push_x / 0.01))
    path = [g0 + torch.tensor([0, 0, 0.01 * t], device=dev) for t in range(n_up + 1)]
    top = path[-1]
    path += [top + torch.tensor([0.01 * t, 0, args.push_z * t / max(n_push, 1)], device=dev) for t in range(1, n_push + 1)]
    log = []
    best = 0.0
    for t, g in enumerate(path):
        g = g[None]
        R, ok, gap = P.rest_orientation(g, R, g_b, h, terr, iters=12, step_deg=0.5, step_max_deg=3.0, n_rand=14, fric=fric)
        c = g - (R @ g_b.unsqueeze(-1)).squeeze(-1)
        pts, nrm, act, nc, gk = P.contacts_at(c, R, h, terr, tol=3e-3)
        f, m, cf, feas, resid = P.hand_wrench(g, R[:, :, 0], c, args.mass, pts, nrm, act, mu, args.M)
        if ok[0] and not feas[0]:
            R2, ok2, _ = P.rest_orientation(g, R, g_b, h, terr, iters=30, step_deg=2.0, n_rand=38, fric=fric)
            c2 = g - (R2 @ g_b.unsqueeze(-1)).squeeze(-1)
            p2, n2, a2, nc2, _ = P.contacts_at(c2, R2, h, terr, tol=3e-3)
            f2, m2, cf2, feas2, r2 = P.hand_wrench(g, R2[:, :, 0], c2, args.mass, p2, n2, a2, mu, args.M)
            if feas2[0]:
                R, c, pts, nrm, act, nc, f, m, cf, feas = R2, c2, p2, n2, a2, nc2, f2, m2, cf2, feas2
        Nf = ((cf * nrm).sum(-1) / mg).clamp_min(0) * act.float()
        pb = torch.einsum('bji,bkj->bki', R, pts - c.unsqueeze(1))
        fric = (pb, Nf, pts.clone(), nrm.clone(), mu)
        flip = math.degrees(math.atan2(abs(float(R[0, 2, 0])), float(R[0, 0, 0])))
        normal = math.degrees(math.acos(float(R[0, 2, 2].clamp(-1, 1))))
        best = max(best, flip)
        alive = bool(ok[0] and feas[0] and nc[0] > 0)
        log.append((g[0].cpu(), R[0].cpu(), c[0].cpu(), int(nc[0]), alive, flip))
        if verbose and (t % 10 == 0 or not alive or t == len(path) - 1):
            print(f'  t{t:3d} g=({g[0,0]:+.2f},{g[0,1]:.2f},{g[0,2]:.2f}) flip {flip:6.1f} normal {normal:6.1f} nc {int(nc[0])} '
                  f'|f|/mg {float(f.norm()) / mg:.2f} f=({float(f[0,0])/mg:+.2f},{float(f[0,1])/mg:+.2f},{float(f[0,2])/mg:+.2f}) '
                  f'|m| {float(m.norm()):.2f} c=({c[0,0]:+.2f},{c[0,1]:.2f},{c[0,2]:.2f}) nz {float(R[0,2,2]):+.2f} alive {alive}')
        if not alive:
            break
    done = float(R[0, 2, 2]) < -0.985
    return best, done, log


results = {}
for mu in [float(x) for x in args.mus.split(',')]:
    for d in [float(x) for x in args.ds.split(',')]:
        print(f'mu {mu}, grasp d {d}, M {args.M}, mass {args.mass}, lift {args.zh}:')
        best, done, log = run(mu, d)
        print(f'  -> max flip {best:.1f} deg, flipped {done}, steps {len(log)}')
        results[(mu, d)] = (best, done, log)
if args.save:
    torch.save(results, args.save)
