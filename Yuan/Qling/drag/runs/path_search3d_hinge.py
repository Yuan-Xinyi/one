"""CEM search over hand paths + wrist-roll schedules in the hinge model
(plate follows the wrist except about the pinch line; the hand moment is
capped anisotropically: M_roll about the plate's long axis, M_yaw about
its normal).  Answers: at which gripper moment capacity does a
quasi-static flip path exist, and what does it look like?

usage: python -m drag.runs.path_search3d_hinge --M_roll 4 --M_yaw 1.5 [--shift 0.25] [--d 0.78]
"""
import argparse, math, time
import matplotlib  # noqa (import before torch)
import torch
from drag import plate3d as P

ap = argparse.ArgumentParser()
ap.add_argument('--shift', type=float, default=0.0)
ap.add_argument('--d', type=float, default=0.61)
ap.add_argument('--M_roll', type=float, default=4.0)
ap.add_argument('--M_yaw', type=float, default=1.5)
ap.add_argument('--mass', type=float, default=2.5)
ap.add_argument('--mu', type=float, default=0.3)
ap.add_argument('--B', type=int, default=2048)
ap.add_argument('--T', type=int, default=120)
ap.add_argument('--K', type=int, default=5)
ap.add_argument('--Kr', type=int, default=5)
ap.add_argument('--ds', type=float, default=0.015)
ap.add_argument('--rounds', type=int, default=8)
ap.add_argument('--reach', type=float, default=0.92)
ap.add_argument('--zmax', type=float, default=0.90)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--save', default='')
args = ap.parse_args()

dev = 'cuda'
torch.manual_seed(args.seed)
h = torch.tensor([0.41, 0.82, 0.015], device=dev)
tz = 0.295
terr1 = torch.tensor([[-0.9, 0.9, 0.70, 1.44, tz, tz - 0.755, 0.0]], device=dev)
R_gb = torch.tensor([[0., 1, 0], [0, 0, 1], [1, 0, 0]], device=dev)
yc = 1.07 - args.shift
g_b1 = torch.tensor([[0.41 - args.d, -0.805, 0.0]], device=dev)
c0 = torch.tensor([-0.41, yc, tz + 0.015], device=dev)
g0 = c0 + g_b1[0]
M = (args.M_roll, args.M_yaw)


def flip_angle(R):
    return torch.atan2(R[:, 2, 0].abs(), R[:, 0, 0])


def success(R, c, nc):
    over = (c[:, 0] > -0.9) & (c[:, 0] < 0.9) & (c[:, 1] > 0.70) & (c[:, 1] < 1.44)
    return (R[:, 2, 2] < -0.985) & (nc >= 3) & over


def make_paths(way):
    B, K, _ = way.shape
    pts = torch.cat([g0.expand(B, 1, 3), way], 1)
    seg = pts[:, 1:] - pts[:, :-1]
    L = seg.norm(dim=-1)
    cum = torch.cat([torch.zeros(B, 1, device=dev), L.cumsum(1)], 1)
    total = cum[:, -1:]
    sfrac = torch.linspace(0, 1, args.T, device=dev).view(1, -1)
    s = sfrac * total
    k = (s.unsqueeze(-1) >= cum[:, 1:].unsqueeze(1)).sum(-1).clamp(max=K - 1)
    s0 = torch.gather(cum, 1, k)
    Lk = torch.gather(L, 1, k).clamp_min(1e-9)
    t = ((s - s0) / Lk).clamp(0, 1).unsqueeze(-1)
    p0 = torch.gather(pts, 1, k.unsqueeze(-1).expand(-1, -1, 3))
    dlt = torch.gather(seg, 1, k.unsqueeze(-1).expand(-1, -1, 3))
    return p0 + t * dlt, sfrac.expand(B, -1)


def roll_schedule(wr, sfrac):
    """wr (B,Kr) -> commanded roll (B,T) in rad: monotone piecewise-linear from 0 to pi."""
    w = wr.abs() + 1e-3
    knots = torch.cat([torch.zeros(w.shape[0], 1, device=dev), w.cumsum(1) / w.sum(1, keepdim=True)], 1)  # (B,Kr+1)
    Kr = w.shape[1]
    u = sfrac * Kr
    j = u.floor().long().clamp(max=Kr - 1)
    frac = u - j.float()
    th0 = torch.gather(knots, 1, j)
    th1 = torch.gather(knots, 1, j + 1)
    return math.pi * (th0 + frac * (th1 - th0))


def rollout(way, wr, record=False):
    B = way.shape[0]
    path, sfrac = make_paths(way)
    roll = roll_schedule(wr, sfrac)
    psi = torch.zeros(B, device=dev)
    alive = torch.ones(B, dtype=torch.bool, device=dev)
    best = torch.zeros(B, device=dev)
    succ = torch.zeros(B, dtype=torch.bool, device=dev)
    t_alive = torch.zeros(B, device=dev)
    g_b = g_b1.expand(B, 3); terr = terr1.expand(B, 7)
    rec = []
    for t in range(args.T):
        g = path[:, t]
        reach_ok = (g.norm(dim=1) <= args.reach) & (g[:, 2] <= args.zmax) & (g[:, 2] >= tz - 0.02)
        R_h = P.rot_y(roll[:, t]) @ R_gb
        psi, ok, gap = P.rest_hinge(g, R_h, psi, R_gb, g_b, h, terr, args.mass)
        c, R = P.plate_pose(g, R_h, psi, R_gb, g_b)
        pts, nrm, act, nc, gk = P.contacts_at(c, R, h, terr, tol=3e-3)
        f, m, cf, feas, resid = P.hand_wrench(g, R_h[:, :, 1], c, args.mass, pts, nrm, act, args.mu, M, bhat=R[:, :, 1])
        alive &= reach_ok & ok & feas & (nc > 0)
        fa = flip_angle(R)
        best = torch.where(alive, torch.maximum(best, fa), best)
        succ |= alive & success(R, c, nc)
        t_alive += alive.float()
        if record:
            rec.append((g.clone(), R.clone(), c.clone(), nc.clone(), alive.clone(), f.clone(), m.clone(), psi.clone(), roll[:, t].clone()))
        if not alive.any():
            break
    return best, succ, t_alive, rec


lo = torch.tensor([-0.95, g0[1].item() - 0.3, tz - 0.01], device=dev)
hi = torch.tensor([0.85, g0[1].item() + 0.5, tz + 0.6], device=dev)
seg_max = args.T * args.ds / args.K
mean = torch.zeros(args.K * 3 + args.Kr, device=dev)
std = torch.cat([torch.full((args.K * 3,), seg_max / 2, device=dev), torch.ones(args.Kr, device=dev)])
elite_n = max(32, args.B // 20)
t0 = time.time()
overall = None


def unpack(x):
    inc = x[:, :args.K * 3].view(-1, args.K, 3)
    inc = inc / (inc.norm(dim=-1, keepdim=True) / seg_max).clamp_min(1.0)
    way = (g0 + inc.cumsum(1)).clamp(lo, hi)
    return way, x[:, args.K * 3:]


for r in range(args.rounds):
    x = mean + std * torch.randn(args.B, mean.shape[0], device=dev)
    way, wr = unpack(x)
    best, succ, ta, _ = rollout(way, wr)
    score = best + 10 * succ.float() + 0.001 * ta
    idx = score.argsort(descending=True)[:elite_n]
    mean = x[idx].mean(0); std = x[idx].std(0) + 0.003
    top = idx[0]
    print(f'round {r}: max flip {math.degrees(best.max()):5.1f} deg, success {int(succ.sum())}/{args.B}, '
          f'median flip {math.degrees(best.median()):4.1f}, mean alive {ta.mean():.0f}/{args.T} [{time.time() - t0:.0f}s]', flush=True)
    if overall is None or score[top] > overall[0]:
        overall = (score[top].item(), x[top].clone())

sc, x = overall
way, wr = unpack(x.unsqueeze(0))
best, succ, ta, rec = rollout(way, wr, record=True)
print(f'best: flip {math.degrees(best[0]):.1f} deg, success {bool(succ[0])}, alive {int(ta[0])}/{args.T}')
for t, (g, R, c, nc, al, f, m, psi, ro) in enumerate(rec):
    if t % 8 == 0 or not al[0] or t == len(rec) - 1:
        fa = math.degrees(flip_angle(R)[0])
        print(f'  t{t:3d} g=({g[0,0]:+.2f},{g[0,1]:.2f},{g[0,2]:.2f}) |g| {float(g[0].norm()):.2f} roll_cmd {math.degrees(float(ro[0])):5.1f} '
              f'hinge {math.degrees(float(psi[0])):+5.1f} flip {fa:5.1f} nz {float(R[0,2,2]):+.2f} nc {int(nc[0])} '
              f'|f|/mg {float(f[0].norm()) / (args.mass * 9.81):.2f} |m| {float(m[0].norm()):.2f} alive {bool(al[0])}')
    if not al[0]:
        break
if args.save:
    torch.save(dict(x=x.cpu(), rec=[(g.cpu(), R.cpu(), c.cpu(), psi.cpu(), ro.cpu()) for g, R, c, nc, al, f, m, psi, ro in rec],
                    args=vars(args)), args.save)
