"""Composition of inequality constraints: the analytic part.

1. Tolerance -> equality: a band of half-width r -> 0 inside the plane has the
   projector of the line (both band sides active = one extra row).
2. Along progress-law trajectories (with the barrier clip): how many channels are
   simultaneously near-active, and the *ascent width* of the near-active set
   w = min over the simplex of |sum_i lambda_i gh_i|  (gh_i = unit projected gradients)
     = max over unit v in the null space of min_i gh_i . v
   w = 0 <=> the projected gradients are positively dependent (Gordan): no direction
   improves every near-active margin -> the inequality analogue of rank deficiency.
   The same width with the progress direction added says whether progress and all
   margins can improve together (dead end if 0).
3. Wendel's reference: k random directions in a d-dimensional null space have no
   common ascent direction with probability 1 - 2^(1-k) sum_{i<d} C(k-1, i).

    python -m compose.study_ineq
"""
import math, torch
from compose.env import ComposeEnv, ComposeConfig, NCH, CH_BANDP, CH_BANDM
dev = 'cuda'; torch.manual_seed(0)


def width(G):
    """Distance of the origin to the convex hull of the rows of G (B,k,n) (rows with zero
    norm are ignored): projected-gradient descent on the simplex, 60 iterations."""
    B, k, n = G.shape
    valid = G.norm(dim=-1) > 1e-6
    lam = valid.float() / valid.float().sum(1, keepdim=True).clamp_min(1)
    for _ in range(60):
        s = (lam.unsqueeze(-1) * G).sum(1)                       # (B,n)
        grad = (G @ s.unsqueeze(-1)).squeeze(-1) * valid.float()  # (B,k)
        lam = lam - 0.5 * grad
        # project onto the simplex restricted to valid rows
        lam = torch.where(valid, lam, torch.full_like(lam, -1e9))
        srt, _ = lam.sort(dim=1, descending=True)
        css = srt.cumsum(1) - 1
        ks = torch.arange(1, k + 1, device=G.device).view(1, -1).float()
        cond = srt - css / ks > 0
        rho = cond.float().cumsum(1).argmax(1)
        theta = css[torch.arange(B), rho] / (rho + 1).float()
        lam = (lam - theta.unsqueeze(1)).clamp_min(0) * valid.float()
    return (lam.unsqueeze(-1) * G).sum(1).norm(dim=-1)


def wendel(k, d):
    if k <= d:
        return 0.0
    return 1 - 2 ** (1 - k) * sum(math.comb(k - 1, i) for i in range(d))


# ---- 1. band -> line
env = ComposeEnv(ComposeConfig(n_envs=256, seed=1, families=['pen_plane_band'], ineq_obs='topk', obs_drift=True))
env.reset(); p, R, J = env._fk(env.q); x, Jx = env._points(p, R, J)
A, res = env._eq_rows(x, Jx); m, g, d, act = env._channels(p, R, J)
A_band = torch.cat([A, (g[:, CH_BANDP] * env.cfg.coll_scale).unsqueeze(1)], 1)         # plane row + the band side as a row
P_band, _ = env._projector(A_band)
line = ComposeEnv(ComposeConfig(n_envs=256, seed=1, families=['pen_line'], ineq_obs='topk', obs_drift=True))
line.reset(); line.q[:] = env.q; line.s_pt[:, 0] = x[:, 0]; line.s_dir[:, 0] = env.prog_dir
pl, Rl, Jl = line._fk(line.q); xl, Jxl = line._points(pl, Rl, Jl); A_line, _ = line._eq_rows(xl, Jxl); P_line, _ = line._projector(A_line)
print('1. band side as an active row on the plane vs the line through the same point: max |P_band - P_line| = %.1e  (rank plane+band %d, line %d)'
      % (float((P_band - P_line).abs().max()), int(torch.linalg.matrix_rank(A_band[0], atol=1e-5)), int(torch.linalg.matrix_rank(A_line[0], atol=1e-5))))

# ---- 2. near-active sets along clipped progress-law trajectories
EPS = 0.3
fams = ['pen_plane_cone', 'pen_plane_obs', 'pen_plane_wall', 'pen_plane_band', 'pen_plane_cone_obs', 'pen_plane_obs_wall', 'pen_plane_cone_wall',
        'pen_plane_cone_obs_wall_band', 'brush_line_cone', 'brush_line_obs_wall', 'brush_line_cone_obs_wall', 'brush_line_cone_obs_wall_band',
        'face_plane_cone_obs_wall_band']
print('\n2. near-active channels (m < %.1f) along clipped progress-law trajectories, 512 tasks per family' % EPS)
print('| family | null dim | states k>=1 | k>=2 | mean k (k>=1) | wedge P(w=0 \\| k>=2) | dead end: states / episodes | Wendel k=2 / 3 / 4 |')
print('|---|---|---|---|---|---|---|---|')
for fam in fams:
    env = ComposeEnv(ComposeConfig(n_envs=512, seed=4242, families=[fam], ineq_obs='topk', obs_drift=True, ineq_clip=True))
    env.gen.manual_seed(4242); obs = env.reset()
    ks = []; w0 = []; wphi0 = []; nd = None; hit = torch.zeros(512, dtype=torch.bool, device=dev)
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            P, Ap, A, res, x0, mc, gc, dc = env._cache
            alive = ~env.done_persistent & ~env.succ_latch
            if nd is None:
                nd = int(round(float(torch.diagonal(P[0]).sum())))
            near = env.ch_act & (mc < EPS)
            pg = (P.unsqueeze(1) @ gc.unsqueeze(-1)).squeeze(-1)
            gh = pg / pg.norm(dim=-1, keepdim=True).clamp_min(1e-6) * near.unsqueeze(-1).float()
            k = near.sum(1)
            p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J)
            dphi = (P @ gphi.unsqueeze(-1)).squeeze(-1); dphi = dphi / dphi.norm(dim=1, keepdim=True).clamp_min(1e-6)
            w = width(gh); wp = width(torch.cat([gh, dphi.unsqueeze(1)], 1))
            ks.append(k[alive]); w0.append((w < 0.05)[alive & (k >= 2)]); wphi0.append((wp < 0.05)[alive & (k >= 1)]); hit |= (wp < 0.05) & (k >= 1) & alive
            a = torch.cat([dphi / dphi.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((512, 1), device=dev)], 1)
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            if env.done_persistent.all():
                break
    ks = torch.cat(ks).float(); w0 = torch.cat(w0).float(); wphi0 = torch.cat(wphi0).float()
    print(f'| {fam} | {nd} | {(ks >= 1).float().mean():.2f} | {(ks >= 2).float().mean():.2f} | {ks[ks >= 1].mean() if (ks >= 1).any() else 0:.2f} | '
          f'{w0.mean() if w0.numel() else float("nan"):.3f} | {wphi0.mean() if wphi0.numel() else float("nan"):.3f} / {hit.float().mean():.3f} | '
          f'{wendel(2, nd):.2f} / {wendel(3, nd):.2f} / {wendel(4, nd):.2f} |', flush=True)
