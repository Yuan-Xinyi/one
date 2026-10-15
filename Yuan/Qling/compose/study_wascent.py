"""Test 3 of the research plan: can an instantaneous law avoid dead ends by also keeping the ascent width up?
Candidate-sampling law: at each step sample K null-space directions around the progress gradient, evaluate each
one step ahead (progress gain and the ascent width w_phi at the trial configuration), pick
    argmax  progress_gain + lam * (w_phi_trial - w_phi_now),
and execute it through the same correction layer.  lam = 0 reproduces a sampled progress law (reference).
    python -m compose.study_wascent --fams brush_line_cone_obs_wall brush_line_cone_obs_wall_band --lams 0 0.5 2
"""
import argparse, math, numpy as np, torch
from compose.env import ComposeEnv, ComposeConfig
from compose.study_ineq import width   # noqa: E402
dev = 'cuda'
ap = argparse.ArgumentParser(); ap.add_argument('--fams', nargs='*', default=['brush_line_cone_obs_wall', 'brush_line_cone_obs_wall_band', 'pen_plane_cone_obs'])
ap.add_argument('--lams', nargs='*', type=float, default=[0.0, 0.5, 2.0]); ap.add_argument('--n', type=int, default=512); ap.add_argument('--K', type=int, default=16)
ap.add_argument('--eps', type=float, default=0.3); ap.add_argument('--theta', type=float, default=60.0)
args = ap.parse_args()


def unit(v):
    return v / v.norm(dim=1, keepdim=True).clamp_min(1e-6)


def wphi_at(env, q):
    """Ascent width with the progress direction at configuration q (env.q is set to q during the call)."""
    q_save = env.q; env.q = q
    p, R, J = env._fk(q); x, Jx = env._points(p, R, J); A, _ = env._eq_rows(x, Jx); P, _ = env._projector(A)
    m, g, _, act = env._channels(p, R, J); gphi, x0 = env._grad_phi(p, R, J)
    env.q = q_save
    near = act & (m < args.eps)
    gh = unit((P.unsqueeze(1) @ g.unsqueeze(-1)).squeeze(-1).flatten(0, 1)).view_as(g) * near.unsqueeze(-1).float()
    dphi = unit((P @ gphi.unsqueeze(-1)).squeeze(-1))
    mmin = torch.where(act, m, torch.full_like(m, 9.0)).min(1).values
    return width(torch.cat([gh, dphi.unsqueeze(1)], 1)), x0, mmin


for fam in args.fams:
    for lam in args.lams:
        env = ComposeEnv(ComposeConfig(n_envs=args.n, seed=4242, families=[fam], ineq_obs='topk', obs_drift=True, ineq_clip=True))
        env.gen.manual_seed(4242); env.reset(); cfg = env.cfg; B = args.n
        gen = torch.Generator(device=dev); gen.manual_seed(7)
        stalled_steps = torch.zeros(B, device=dev); prog_hist = []
        with torch.no_grad():
            for t in range(cfg.max_steps):
                P, Ap, A, res, x0, mc, gc, dc = env._cache
                p, R, J = env._fk(env.q); gphi, x0 = env._grad_phi(p, R, J)
                dphi = unit((P @ gphi.unsqueeze(-1)).squeeze(-1))
                w_now, _, _ = wphi_at(env, env.q); phi_now = env._phi_of(x0)
                best = torch.full((B,), -1e9, device=dev); best_dir = dphi.clone()
                for k in range(args.K):
                    if k == 0:
                        d = dphi
                    else:
                        r = unit((P @ torch.randn((B, 7), device=dev, generator=gen).unsqueeze(-1)).squeeze(-1))
                        th = torch.rand((B, 1), device=dev, generator=gen) * math.radians(args.theta)
                        d = unit((P @ (torch.cos(th) * dphi + torch.sin(th) * r).unsqueeze(-1)).squeeze(-1))
                    v = d / d.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) * cfg.qd_max
                    v = v - cfg.k_hold * (Ap @ res.unsqueeze(-1)).squeeze(-1)
                    v = env._clip(v, P, mc, gc, dc); v = v / (v.abs().amax(dim=1, keepdim=True) / cfg.qd_max).clamp_min(1.0)
                    q_try = (env.q + cfg.dt * v).clamp(env.lo, env.hi)
                    w_try, x0_try, mmin_try = wphi_at(env, q_try)
                    gain = (env._phi_of(x0_try) - phi_now) / (cfg.dt * cfg.qd_max)
                    score = gain + lam * (w_try - w_now); score = torch.where(mmin_try < 0, torch.full_like(score, -1e8), score)
                    better = score > best; best = torch.where(better, score, best); best_dir = torch.where(better.unsqueeze(1), d, best_dir)
                a = torch.cat([best_dir / best_dir.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((B, 1), device=dev)], 1)
                phi_before = env.phi.clone()
                env.step(a, auto_reset=False)
                alive = ~env.done_persistent & ~env.succ_latch
                stalled_steps += ((env.phi - phi_before).abs() < 1e-4).float() * alive.float()
                if env.done_persistent.all():
                    break
        succ = env.succ_latch; fail = ~succ
        stalled = fail & (stalled_steps > 10)
        print(f'{fam:32s} lam {lam:4.1f} K {args.K:2d}: success {succ.float().mean():.3f} | failures {int(fail.sum()):4d}, of which stalled (>10 no-progress steps) {int(stalled.sum()):4d}', flush=True)
