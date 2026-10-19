"""Start attribution in the composition environment: alternative start configurations for the SAME task.

The task geometry (constraint sets, obstacles, progress origin) is kept; K alternative joint configurations are
found by numerical IK that places every active tool point back at its start position (so the progress origin and
the task length are unchanged) and satisfies joint limits and every inequality margin at the start.  The
controller is then run from every feasible alternative start.  A task that fails from the original start is a
  start failure       if it succeeds from some alternative start,
  infeasible (K)      if alternatives exist but none succeeds,
  no alternative      if the IK found no feasible alternative start.
    python -m compose.start_attrib --ckpt compose/runs/ineq_fb_b/agent_final.pt --config compose/configs/ineq_fb_b.yaml --n 1024 --K 12
"""
import argparse, numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig, MAXP
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='compose/runs/ineq_fb_b/agent_final.pt'); ap.add_argument('--config', default='compose/configs/ineq_fb_b.yaml')
ap.add_argument('--families', nargs='*', default=['pen_plane_cone_obs_wall', 'pen_plane_cone_obs_band', 'pen_plane_cone_wall_band', 'pen_plane_obs_wall_band', 'pen_plane_cone_obs_wall_band',
                                                  'brush_line_cone_obs_wall', 'brush_line_cone_obs_band', 'brush_line_cone_wall_band', 'brush_line_obs_wall_band', 'brush_line_cone_obs_wall_band'])
ap.add_argument('--n', type=int, default=1024); ap.add_argument('--K', type=int, default=8, help='feasible alternative starts rolled out per task'); ap.add_argument('--M', type=int, default=64, help='IK attempts per task'); ap.add_argument('--seed', type=int, default=4242)
ap.add_argument('--ik_iters', type=int, default=80); ap.add_argument('--tol', type=float, default=2e-3); ap.add_argument('--law', default=None, choices=[None, 'progress'], help='run the analytic progress law instead of the policy')
ap.add_argument('--out', default='compose/runs/start_attrib.npz')
args = ap.parse_args(); dev = 'cuda'
kw = yaml.safe_load(open(args.config))['env']; kw.pop('kind', None)


def snapshot(env):
    return {k: v.clone() for k, v in vars(env).items() if torch.is_tensor(v)}


def restore(env, snap):
    for k, v in snap.items():
        getattr(env, k).copy_(v)


def rollout(env, ag):
    """Run the controller from the current env state to the end; returns the success latch (B,)."""
    obs = env._obs(); B = env.cfg.n_envs
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            if ag is not None:
                a = ag.actor_mean(obs)
            else:
                P, Ap, A, res, x0 = env._cache[:5]; p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J)
                d = (P @ gphi.unsqueeze(-1)).squeeze(-1)
                a = torch.cat([d / d.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((B, 1), device=dev)], 1)
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            if env.done_persistent.all():
                break
    return env.succ_latch.clone()


def ik_starts(env, x_star, p_act, gen, seed_q, scale):
    """One batch of alternative starts: random initial guess (or a perturbation of seed_q), damped least squares on the
    active tool points, joint-limit clamping; returns q (B,7), feasible flag (B,)."""
    cfg = env.cfg; B = x_star.shape[0]
    if scale is None:
        u = torch.rand((B, 7), generator=gen, device=dev); q = env.lo + (env.hi - env.lo) * (cfg.jl_start_margin + (1 - 2 * cfg.jl_start_margin) * u)
    else:
        q = (seed_q + scale * torch.randn((B, 7), generator=gen, device=dev)).clamp(env.lo, env.hi)
    pa = p_act.float().unsqueeze(-1)
    for it in range(args.ik_iters):
        p, R, J = env._fk(q); x, Jx = env._points(p, R, J)
        r = ((x_star - x) * pa).reshape(B, -1); Jr = (Jx * pa.unsqueeze(-1)).reshape(B, -1, 7)
        JJt = Jr @ Jr.transpose(1, 2) + 1e-4 * torch.eye(Jr.shape[1], device=dev)
        dq = (Jr.transpose(1, 2) @ torch.linalg.solve(JJt, r.unsqueeze(-1))).squeeze(-1)
        q = (q + dq.clamp(-0.3, 0.3)).clamp(env.lo + 0.02, env.hi - 0.02)
    p, R, J = env._fk(q); x, Jx = env._points(p, R, J)
    err = (((x_star - x) * pa) ** 2).sum((1, 2)).sqrt()
    q_save = env.q; env.q = q
    m, g, d, act = env._channels(p, R, J)
    env.q = q_save
    mmin = torch.where(act, m, torch.ones_like(m)).min(1).values
    q_bar = (q - env.lo) / (env.hi - env.lo)
    feas = (err < args.tol) & (mmin > 0.02) & (q_bar > 0.01).all(1) & (q_bar < 0.99).all(1)
    return q, feas, err


out = {}
ag = None
for fam in args.families:
    env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=args.n, seed=args.seed, families=[fam])))
    if ag is None and args.law is None:
        ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
        ag.load_state_dict(torch.load(args.ckpt, map_location=dev)); ag.eval()
    env.gen.manual_seed(args.seed); env.reset()
    snap = snapshot(env); q_orig = env.q.clone()
    p, R, J = env._fk(env.q); x_star, _ = env._points(p, R, J); p_act = env.p_act.clone()
    succ0 = rollout(env, ag); restore(env, snap)
    gen = torch.Generator(device=dev); gen.manual_seed(args.seed + 1)
    # 1. IK attempts: collect up to K feasible, mutually distinct alternative starts per task into K slots
    B = args.n; slotQ = torch.zeros((B, args.K, 7), device=dev); slotF = torch.zeros((B, args.K), dtype=torch.bool, device=dev); nfill = torch.zeros(B, dtype=torch.long, device=dev); ERs = []
    scales = [None, None, 0.3, 0.6, 1.0]
    for a in range(args.M):
        q_c, feas, err = ik_starts(env, x_star, p_act, gen, q_orig, scales[a % len(scales)]); ERs.append(err)
        feas = feas & ((q_c - q_orig).norm(dim=1) > 0.1)
        for k in range(args.K):            # distinct from the candidates already stored
            feas = feas & ~(slotF[:, k] & ((q_c - slotQ[:, k]).norm(dim=1) < 0.1))
        put = feas & (nfill < args.K); rows = torch.nonzero(put).squeeze(1)
        slotQ[rows, nfill[rows]] = q_c[rows]; slotF[rows, nfill[rows]] = True; nfill[rows] += 1
        if bool((nfill >= args.K).all()):
            break
    ER = torch.stack(ERs, 1)
    # 2. roll out every slot (batched over tasks; empty slots are ignored)
    SU = []
    for k in range(args.K):
        restore(env, snap)
        q_c = torch.where(slotF[:, k].unsqueeze(1), slotQ[:, k], q_orig)
        env.q.copy_(q_c); env.q_prev.copy_(q_c)
        p, R, J = env._fk(env.q); x, _ = env._points(p, R, J); env.phi.copy_(env._phi_of(x[:, 0])); env.phi_prev.copy_(env.phi)
        s = rollout(env, ag); restore(env, snap); SU.append(s & slotF[:, k])
    FE = slotF; Q = [slotQ[:, k] for k in range(args.K)]
    SU = torch.stack(SU, 1)
    fail0 = ~succ0; has_alt = FE.any(1); solved_alt = SU.any(1)
    n_f = int(fail0.sum())
    start_fail = int((fail0 & solved_alt).sum()); infeas_K = int((fail0 & has_alt & ~solved_alt).sum()); no_alt = int((fail0 & ~has_alt).sum())
    print(f'{fam:32s} S(orig) {succ0.float().mean():.3f}  best-of-{args.K + 1} {(succ0 | solved_alt).float().mean():.3f} | feasible alternatives per task: mean {FE.float().sum(1).mean():.1f} of {args.K} (tasks with none {(~FE.any(1)).float().mean():.2f}; IK attempts {ER.shape[1]}, residual median {ER.median():.1e}) | '
          f'failures {n_f}: start failures {start_fail} ({start_fail / max(n_f, 1):.2f}), no alternative succeeds {infeas_K} ({infeas_K / max(n_f, 1):.2f}), no feasible alternative found {no_alt} ({no_alt / max(n_f, 1):.2f})', flush=True)
    out[fam + '/succ0'] = succ0.cpu().numpy(); out[fam + '/feas'] = FE.cpu().numpy(); out[fam + '/succ'] = SU.cpu().numpy(); out[fam + '/q'] = torch.stack(Q, 1).cpu().numpy(); out[fam + '/q_orig'] = q_orig.cpu().numpy()
np.savez_compressed(args.out, **out); print('wrote', args.out)
