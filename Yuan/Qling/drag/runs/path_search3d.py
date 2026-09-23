"""Random-shooting + CEM search over hand paths in the passive-plate model
(no arm): does ANY quasi-static hand trajectory flip the plate?

State: hand point g (ball joint at the pinch); the plate settles to a
potential minimum (rest_orientation, warm start); statics must be
feasible (hand_wrench, |m| <= M_max) at every step.  A path is a
piecewise-linear curve through K random waypoints, stepped at <= ds.

usage: python -m drag.runs.path_search3d [--shift 0.0] [--d 0.61] [--M 2]
"""
import argparse, math, time
import matplotlib  # noqa (import before torch)
import torch
from drag import plate3d as P

ap = argparse.ArgumentParser()
ap.add_argument('--shift', type=float, default=0.0, help='plate centre shift towards the robot [m]')
ap.add_argument('--d', type=float, default=0.61, help='grasp distance from the pivot long edge')
ap.add_argument('--M', type=float, default=2.0, help='hand moment cap [N m]')
ap.add_argument('--mass', type=float, default=2.5)
ap.add_argument('--mu', type=float, default=0.3)
ap.add_argument('--B', type=int, default=2048)
ap.add_argument('--T', type=int, default=90)
ap.add_argument('--K', type=int, default=4)
ap.add_argument('--ds', type=float, default=0.012)
ap.add_argument('--rounds', type=int, default=6)
ap.add_argument('--reach', type=float, default=0.78, help='hand within this radius of the base origin')
ap.add_argument('--zmax', type=float, default=0.75)
ap.add_argument('--free_ok', type=int, default=0, help='allow steps with no terrain contact')
ap.add_argument('--save', default='')
args = ap.parse_args()

dev = 'cuda'
torch.manual_seed(0)
h = torch.tensor([0.41, 0.82, 0.015], device=dev)
tz = 0.295
terr1 = torch.tensor([[-0.9, 0.9, 0.70, 1.44, tz, tz - 0.755, 0.0]], device=dev)
yc = 1.07 - args.shift
g_b1 = torch.tensor([[0.41 - args.d, -0.805, 0.0]], device=dev)
c0 = torch.tensor([-0.41, yc, tz + 0.015], device=dev)
g0 = c0 + g_b1[0]


def flip_angle(R):
    return torch.atan2(R[:, 2, 0].abs(), R[:, 0, 0])


def success(R, c, nc):
    over = (c[:, 0] > -0.9) & (c[:, 0] < 0.9) & (c[:, 1] > 0.70) & (c[:, 1] < 1.44)
    return (R[:, 2, 2] < -0.985) & (nc >= 3) & over


def make_paths(way):
    """way (B,K,3) waypoints -> (B,T,3) hand points, piecewise linear from g0, step <= ds."""
    B, K, _ = way.shape
    pts = torch.cat([g0.expand(B, 1, 3), way], 1)              # (B,K+1,3)
    seg = (pts[:, 1:] - pts[:, :-1])
    L = seg.norm(dim=-1)                                        # (B,K)
    cum = torch.cat([torch.zeros(B, 1, device=dev), L.cumsum(1)], 1)
    total = cum[:, -1:]
    s = torch.linspace(0, 1, args.T, device=dev).view(1, -1) * total   # (B,T) arc length
    k = (s.unsqueeze(-1) >= cum[:, 1:].unsqueeze(1)).sum(-1).clamp(max=K - 1)   # segment index
    s0 = torch.gather(cum, 1, k)
    Lk = torch.gather(L, 1, k).clamp_min(1e-9)
    t = ((s - s0) / Lk).clamp(0, 1).unsqueeze(-1)
    p0 = torch.gather(pts, 1, k.unsqueeze(-1).expand(-1, -1, 3))
    d = torch.gather(seg, 1, k.unsqueeze(-1).expand(-1, -1, 3))
    return p0 + t * d, total.squeeze(1)


def rollout(way, record=False):
    B = way.shape[0]
    path, total = make_paths(way)
    R = torch.eye(3, device=dev).expand(B, 3, 3).clone()
    alive = torch.ones(B, dtype=torch.bool, device=dev)
    best = torch.zeros(B, device=dev)
    succ = torch.zeros(B, dtype=torch.bool, device=dev)
    t_alive = torch.zeros(B, device=dev)
    g_b = g_b1.expand(B, 3); terr = terr1.expand(B, 7)
    Rs = []
    ds_ok = (total / (args.T - 1)) <= args.ds
    alive &= ds_ok
    for t in range(args.T):
        g = path[:, t]
        reach_ok = (g.norm(dim=1) <= args.reach) & (g[:, 2] <= args.zmax) & (g[:, 2] >= tz - 0.02)
        R, ok, gap = P.rest_orientation(g, R, g_b, h, terr, iters=10, step_deg=0.5, step_max_deg=3.0, n_rand=14)
        c = g - (R @ g_b.unsqueeze(-1)).squeeze(-1)
        pts, nrm, act, nc, gk = P.contacts_at(c, R, h, terr, tol=3e-3)
        f, m, cf, feas, resid = P.hand_wrench(g, R[:, :, 0], c, args.mass, pts, nrm, act, args.mu, args.M)
        # unbalanced but geometrically fine -> long search retry
        bad = ok & ~feas
        if bad.any():
            R2, ok2, _ = P.rest_orientation(g[bad], R[bad], g_b[bad], h, terr[bad], iters=30, step_deg=2.0, n_rand=38)
            c2 = g[bad] - (R2 @ g_b[bad].unsqueeze(-1)).squeeze(-1)
            p2, n2, a2, nc2, _ = P.contacts_at(c2, R2, h, terr[bad], tol=3e-3)
            f2, m2, cf2, feas2, _ = P.hand_wrench(g[bad], R2[:, :, 0], c2, args.mass, p2, n2, a2, args.mu, args.M)
            R[bad] = R2; c[bad] = c2; nc[bad] = nc2; feas[bad] = feas2; ok[bad] = ok2
        contact_ok = (nc > 0) | bool(args.free_ok)
        alive &= reach_ok & ok & feas & contact_ok
        fa = flip_angle(R)
        best = torch.where(alive, torch.maximum(best, fa), best)
        succ |= alive & success(R, c, nc)
        t_alive += alive.float()
        if record:
            Rs.append((g.clone(), R.clone(), c.clone(), nc.clone(), alive.clone(), f.clone()))
        if not alive.any():
            break
    return best, succ, t_alive, Rs


# --- search: waypoints are cumulative increments (each segment <= seg_max), so
# every path respects the step size and the total length T*ds
lo = torch.tensor([-0.95, g0[1].item() - 0.25, tz - 0.01], device=dev)
hi = torch.tensor([0.75, g0[1].item() + 0.45, tz + 0.5], device=dev)
seg_max = args.T * args.ds / args.K
mean = torch.zeros(args.K, 3, device=dev)
std = torch.full((args.K, 3), seg_max / 2, device=dev)
elite_n = max(32, args.B // 20)
t0 = time.time()
overall = None


def to_way(inc):
    inc = inc / (inc.norm(dim=-1, keepdim=True) / seg_max).clamp_min(1.0)   # cap each segment
    return (g0 + inc.cumsum(1)).clamp(lo, hi)


for r in range(args.rounds):
    inc = mean + std * torch.randn(args.B, args.K, 3, device=dev)
    way = to_way(inc)
    best, succ, ta, _ = rollout(way)
    score = best + 10 * succ.float()
    idx = score.argsort(descending=True)[:elite_n]
    mean = inc[idx].mean(0); std = inc[idx].std(0) + 0.005
    top = idx[0]
    print(f'round {r}: max flip {math.degrees(best.max()):5.1f} deg, success {int(succ.sum())}/{args.B}, '
          f'median flip {math.degrees(best.median()):4.1f}, mean alive {ta.mean():.0f}/{args.T} steps '
          f'[{time.time() - t0:.0f}s]', flush=True)
    if overall is None or score[top] > overall[0]:
        overall = (score[top].item(), way[top].clone())

sc, way = overall
best, succ, ta, Rs = rollout(way.unsqueeze(0), record=True)
print(f'best path: flip {math.degrees(best[0]):.1f} deg, success {bool(succ[0])}, alive {int(ta[0])} steps')
print('waypoints:', way.cpu().numpy().round(3).tolist())
for t, (g, R, c, nc, al, f) in enumerate(Rs):
    if t % 6 == 0 or not al[0]:
        fa = math.degrees(flip_angle(R)[0]); na = math.degrees(math.acos(float(R[0, 2, 2].clamp(-1, 1))))
        print(f'  t{t:3d} g=({g[0,0]:+.2f},{g[0,1]:.2f},{g[0,2]:.2f}) flip {fa:5.1f} normal {na:5.1f} nc {int(nc[0])} '
              f'|f|/mg {float(f[0].norm()) / (args.mass * 9.81):.2f} alive {bool(al[0])}')
    if not al[0]:
        break
if args.save:
    torch.save(dict(way=way.cpu(), traj=[(g.cpu(), R.cpu(), c.cpu()) for g, R, c, *_ in Rs], args=vars(args)), args.save)
