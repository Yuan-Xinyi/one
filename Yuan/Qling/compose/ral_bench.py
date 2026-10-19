"""The paper's joint-walk benchmark (100 tasks per robot, ground-truth starts) in the paper's own environment,
for any of its robots, with the constraint-composition additions applied as a deployment layer:
  flagship            the paper's policy as recorded
  flagship+clip       the same policy, its null-space velocity corrected by the active-set projection
  margin, margin+clip softmin margin-ascent law (cone, lateral net, self-collision, joint limits), full null-space authority
  task                null space still
Margins and their joint-space gradients are obtained by automatic differentiation through the paper's own
kinematics and collision model, so no per-robot Jacobian code is needed.
    python -m compose.ral_bench --robot xarm7 --methods flagship flagship+clip margin margin+clip task
"""
import argparse, sys, math, dataclasses, json, numpy as np, torch, yaml
sys.path.insert(0, '/home/lqin/sustained-line-following')
from emg.env.env import NSRLBatchedEnv, EnvConfig, TERM_NAMES, TERM_TRUNCATED as TERM_TRUNC, damped_pinv, LATERAL_SAFETY_NET   # noqa: E402
from emg.env.line_distribution import ScriptedLineDistribution      # noqa: E402
from emg.stage2_traj.ppo import Agent as PaperAgent                 # noqa: E402
from compose.study_smooth import metrics                            # noqa: E402
SLF = '/home/lqin/sustained-line-following'
CFG = {'fr3': 'config_line_cont_dirfrac_e8kXXL_conemix480_w3072_opencurves.yaml', 'xarm7': 'config_line_cont_dirfrac_xarm7_e8kXXL_conemix480_w3072_opencurves.yaml',
       'cobotta': 'config_line_cont_dirfrac_cobotta_e8kXXL_conemix480_w3072_opencurves.yaml', 'luna': 'config_line_cont_dirfrac_luna_e8kXXL_conemix480_w3072_opencurves.yaml'}
ap = argparse.ArgumentParser(); ap.add_argument('--robot', default='xarm7'); ap.add_argument('--methods', nargs='*', default=['flagship', 'flagship+clip', 'margin', 'margin+clip', 'task'])
ap.add_argument('--alpha', type=float, default=10.0); ap.add_argument('--m_safe', type=float, default=0.10); ap.add_argument('--passes', type=int, default=6); ap.add_argument('--check', type=int, default=3, help='predictive-check halvings after the QP (0 = none)')
ap.add_argument('--rho_cap', type=float, default=1.0, help='amplitude cap of the margin law (fraction of the attainable null-space speed)')
ap.add_argument('--lowpass', type=float, default=0.0, help='exponential low-pass on the commanded null-space motion (margin law only)')
ap.add_argument('--trace', default='', help='save per-control-step q, margins, tool point and axis of every method to this npz')
ap.add_argument('--solver', default='hildreth', choices=['hildreth', 'osqp'], help='QP solver of the correction layer (osqp: exact, per environment, for validation)'); ap.add_argument('--sub', type=int, default=2, help='integration substeps per 50 ms control period'); ap.add_argument('--tau', type=float, default=0.1); ap.add_argument('--coll_scale', type=float, default=0.05); ap.add_argument('--jl_scale', type=float, default=0.10)
args = ap.parse_args()
TR = {}
dev = 'cuda'; SUB = args.sub; MAX_LEN = 10.0; STEP = 0.01; GRID = int(round(MAX_LEN / STEP)) + 1
y = yaml.safe_load(open(f'{SLF}/emg/stage2_traj/{CFG[args.robot]}')); keys = {f.name for f in dataclasses.fields(EnvConfig)}
kw = {k: v for k, v in y['env'].items() if k in keys}
V, DT = float(y['env']['v']), float(y['env']['dt'])
kw['dt'] = DT / SUB; kw['k_lateral'] = 5.0; kw['table_paths'] = True; kw['tab_len'] = GRID
kw['max_steps'] = int(math.ceil(MAX_LEN / V / DT) * SUB) + 2 * SUB
G = f'{SLF}/runs/eval_records/jw100/{args.robot}_jointwalk_gtstart'
T = np.load(G + '/tasks.npz'); C = np.load(G + '/cands.npz'); Bd = np.load(G + '/bound.npz'); rec = json.load(open(G + '/metrics.json'))['methods']
N = T['path_pts'].shape[0]; kw['n_envs'] = N
L = torch.as_tensor(Bd['L_lo'], device=dev, dtype=torch.float32)
spec = dict(q0=C['q_start'], p0=T['path_pts'][:, 0], line_dir=T['path_tan'][:, 0], n_target=T['path_nrm'][:, 0], path_pts=T['path_pts'], path_tan=T['path_tan'], path_nrm=T['path_nrm'])
qd_lim = torch.as_tensor(y['env']['qd_limit'], device=dev, dtype=torch.float32)
theta = math.radians(float(y['env']['cone_deg']))


def make_env():
    env = NSRLBatchedEnv(EnvConfig(**kw), None, torch.device(dev))
    env.line_dist = ScriptedLineDistribution({k: torch.as_tensor(v).to(device=dev, dtype=env.kin.dtype) for k, v in spec.items()}); env.reset()
    return env


def margins(env, q, n_tgt, Pt, t):
    """m (B,K) and gradients g (B,K,n) of cone, lateral net, self-collision, joint limits at q, by autograd."""
    with torch.enable_grad():
        q = q.detach().clone().to(env.kin.dtype).requires_grad_(True)
        p, R, J, _, tfs = env.kin.tcp_fk_jac_links(q)
        z = R[:, :, 2]; ang = torch.acos((z * n_tgt.to(z.dtype)).sum(-1).clamp(-1 + 1e-7, 1 - 1e-7))
        m_cone = (theta - ang) / theta
        lv = Pt.to(p.dtype) - p; lv = lv - (lv * t.to(p.dtype)).sum(-1, keepdim=True) * t.to(p.dtype)
        m_lat = (LATERAL_SAFETY_NET - lv.norm(dim=-1).clamp_min(1e-6)) / LATERAL_SAFETY_NET
        m_coll = env.collision.min_margin(tfs) / args.coll_scale
        gs = []
        for mm in (m_cone, m_lat, m_coll):
            gs.append(torch.autograd.grad(mm.sum(), q, retain_graph=True)[0])
    q_half = env.q_half; q_bar = (q.detach() - env.q_mid) / q_half
    m_jl = (1 - q_bar.abs()) / args.jl_scale; g_jl = torch.diag_embed(-torch.sign(q_bar) / q_half) / args.jl_scale
    m = torch.cat([torch.stack([m_cone, m_lat, m_coll], 1).detach(), m_jl], 1); g = torch.cat([torch.stack(gs, 1), g_jl], 1)
    return m.float(), g.float(), J[:, :3, :].detach().float(), p.detach().float(), z.detach().float()


def alpha_of(qdot_task, xi):
    head = (qd_lim - qdot_task) / xi.clamp_min(1e-9); room = (qd_lim + qdot_task) / (-xi).clamp_min(1e-9)
    return torch.where(xi >= 0, head, room).amin(dim=-1).clamp_min(0.0)


def hildreth(qnull, P, qdot_task, m, g, b):
    """min |v - (qdot_task + qnull)|^2 in the null space s.t. g_i . v >= b_i (dual coordinate ascent)."""
    v = qdot_task + qnull; B, K = m.shape
    pg = (P.unsqueeze(1) @ g.unsqueeze(-1)).squeeze(-1); den = (g * pg).sum(-1); ok = den > 1e-6; den = den.clamp_min(1e-6)
    lam = torch.zeros((B, K), device=dev)
    for _ in range(args.passes):
        for i in range(K):
            r = b[:, i] - (g[:, i] * v).sum(-1)
            dl = torch.where(ok[:, i], (r / den[:, i]).clamp_min(-lam[:, i]), torch.zeros_like(r))
            lam[:, i] = lam[:, i] + dl; v = v + dl.unsqueeze(1) * pg[:, i]
    return v - qdot_task


def osqp_solve(qnull, Jp, qdot_task, g, b):
    """Exact solution of the same QP with OSQP, one environment at a time (validation only; slow).  Where the QP is
    infeasible the Hildreth result is kept."""
    import qpsolvers
    out = qnull.clone(); nq = qnull.shape[1]
    v_cmd = (qdot_task + qnull).cpu().numpy(); G = g.cpu().numpy(); B = b.cpu().numpy(); Jn = Jp.cpu().numpy(); qt = qdot_task.cpu().numpy(); qn = qnull.cpu().numpy()
    for i in range(qnull.shape[0]):
        if (B[i] - G[i] @ v_cmd[i]).max() <= 0:
            continue
        N = np.linalg.svd(Jn[i])[2][3:].T
        z = qpsolvers.solve_qp(N.T @ N, -N.T @ qn[i], G=-(G[i] @ N), h=-(B[i] - G[i] @ qt[i]), solver='osqp', eps_abs=1e-9, eps_rel=1e-9, max_iter=100000)
        if z is not None:
            out[i] = torch.as_tensor(N @ z, device=dev, dtype=out.dtype)
    return out


def run(method):
    env = make_env(); n = env.kin.lmt_lo.shape[0]
    ag = None
    if method.startswith('flagship'):
        ag = PaperAgent(env.obs_dim, env.act_dim_policy, hidden_dim=y['ppo']['hidden_dim']).to(dev)
        ag.load_state_dict(torch.load(f'{SLF}/runs/flagship_{args.robot}/agent.pt', map_location=dev)); ag.eval()
    clip = method.endswith('+clip')
    stroke = torch.zeros(N, device=dev); term = torch.full((N,), -1, dtype=torch.long, device=dev); arc_prev = env.arc_progress.clone()
    qs = [env.q.float().clone()]; al = [torch.ones(N, dtype=torch.bool, device=dev)]; prev = None; trc = {}
    for step in range(env.cfg.max_steps):
        if step % SUB == 0:
            with torch.no_grad():
                obs = env.current_obs()            # refreshes tangent and cone axis at the current arc
                q = env.q.float(); arc = env.arc_progress.float()
                Pt, t, _ = env._path_frame(env.kin.tcp_fk_jac(env.q)[0]) if False else (None, None, None)
                Ptc, nc = env._path_point(env.arc_progress); Ptc = Ptc.float(); nc = nc.float()
                tc = env.line_dir.float()
            m, g, Jp, p, z = margins(env, q, nc, Ptc, tc)
            if args.trace:
                for kk, vv in (('q', q), ('m', m), ('p', p), ('z', z), ('n', nc), ('alive', ~env.done_persistent)):
                    trc.setdefault(kk, []).append(vv.detach().clone())
            with torch.no_grad():
                lv = Ptc - p; lv = lv - (lv * tc).sum(-1, keepdim=True) * tc
                x_dot = V * tc + 5.0 * lv
                Jplus, _ = damped_pinv(Jp, float(y['env']['lambda_0']), float(y['env']['sigma_thr']))
                qdot_task = (Jplus @ x_dot.unsqueeze(-1)).squeeze(-1)
                P = torch.eye(n, device=dev) - torch.linalg.pinv(Jp) @ Jp
                if method == 'task':
                    qnull = torch.zeros((N, n), device=dev)
                elif ag is not None:
                    a = ag.actor_mean(obs).float(); xi = (P @ a[:, :n].unsqueeze(-1)).squeeze(-1); nrm = xi.norm(dim=1, keepdim=True)
                    xi = xi / nrm.clamp_min(1e-6); rho = nrm.squeeze(1).clamp(max=1.0); qnull = (rho * alpha_of(qdot_task, xi)).unsqueeze(1) * xi
                else:
                    w = torch.softmax(-m / args.tau, dim=1); gsoft = (P @ (w.unsqueeze(-1) * g).sum(1).unsqueeze(-1)).squeeze(-1)
                    xi = gsoft / gsoft.norm(dim=1, keepdim=True).clamp_min(1e-6); qnull = (args.rho_cap * alpha_of(qdot_task, xi)).unsqueeze(1) * xi
                    if args.lowpass > 0:
                        qnull = qnull if prev is None else args.lowpass * prev + (1 - args.lowpass) * qnull
                        prev = qnull
                xi_pre = qnull.clone()
                if clip:
                    # external drift of the cone margin: the cone axis turns along the path
                    _, n_next = env._path_point(env.arc_progress + V * DT); n_next = n_next.float()
                    ang0 = torch.acos((z * nc).sum(-1).clamp(-1 + 1e-7, 1 - 1e-7)); ang1 = torch.acos((z * n_next).sum(-1).clamp(-1 + 1e-7, 1 - 1e-7))
                    d = torch.zeros_like(m); d[:, 0] = (ang0 - ang1) / DT / theta
                    b = -args.alpha * (m - args.m_safe) - d
                    if args.solver == 'osqp':
                        qnull = osqp_solve(qnull, Jp, qdot_task, g, b)
                    else:
                        qnull = hildreth(qnull, P, qdot_task, m, g, b)
                    nn = qnull.norm(dim=1); xi2 = qnull / nn.clamp_min(1e-9).unsqueeze(1); qnull = torch.minimum(nn, alpha_of(qdot_task, xi2)).unsqueeze(1) * xi2
                    for it in range(args.check):
                        q_try = q + DT * (qdot_task + qnull)
                        m2 = margins(env, q_try, nc, Ptc, tc)[0] if True else None
                        bad = ((m2.min(1).values < 0.5 * args.m_safe) | ((q_try < env.kin.lmt_lo) | (q_try > env.kin.lmt_up)).any(1)).unsqueeze(1)
                        qnull = torch.where(bad, 0.5 * qnull, qnull)
                if args.trace:
                    trc.setdefault('xi_pre', []).append(xi_pre.norm(dim=1)); trc.setdefault('corr', []).append((qnull - xi_pre).norm(dim=1)); trc.setdefault('nact', []).append((m < 0.3).sum(1))
                xi3 = qnull / qnull.norm(dim=1, keepdim=True).clamp_min(1e-9)
                a_env = (qnull / alpha_of(qdot_task, xi3).clamp_min(1e-6).unsqueeze(1)).to(env.kin.dtype)
        with torch.no_grad():
            _, _, te, tr, info = env.step(a_env, auto_reset=False)
            env.done_persistent |= env.arc_progress >= L.to(env.arc_progress.dtype) - 1e-6
            newly = (te | tr) & (term < 0); term[newly] = info['term_reason'][newly]
            stroke[newly] = torch.where(info['term_reason'][newly] == TERM_TRUNC, env.arc_progress[newly], arc_prev[newly]).float()
            arc_prev = env.arc_progress.clone(); qs.append(env.q.float().clone()); al.append(~env.done_persistent)
            if bool(env.done_persistent.all()):
                break
    still = term < 0; stroke[still] = env.arc_progress[still].float()
    S = float((stroke >= L - 1e-6).float().mean() * 100); Rr = (stroke / L).clamp(max=1)
    k = max(1, int(round(0.1 / (DT / SUB)))); Q = torch.stack(qs, 1).cpu().numpy()[:, ::k]; A = torch.stack(al, 1).cpu().numpy()[:, ::k]
    rev, rough, spd = metrics(Q, A, 0.1)
    terms = {TERM_NAMES[int(x)] if int(x) >= 0 else 'none': int((term == x).sum()) for x in term.unique()}
    tag = method + (f' cap{args.rho_cap} lp{args.lowpass}' if method.startswith('margin') and (args.rho_cap < 1 or args.lowpass > 0) else '') + (f' check{args.check}' if clip and args.check != 3 else '') + (f' a{args.alpha:g} ms{args.m_safe:g} sub{args.sub}' if clip and (args.alpha != 10 or args.m_safe != 0.1 or args.sub != 2) else '') + (' osqp' if clip and args.solver == 'osqp' else '')
    if args.trace:
        for kk, vv in trc.items():
            TR[tag + '/' + kk] = torch.stack(vv, 1).cpu().numpy()
        TR[tag + '/term'] = term.cpu().numpy(); TR[tag + '/stroke'] = stroke.cpu().numpy()
    print(f'{args.robot:8s} {tag:22s} S {S:5.1f}%  R {float(Rr.mean()) * 100:5.1f}%  p10 {float(Rr.quantile(0.1)) * 100:5.1f}%  terms {terms}  | reversals {rev:.3f} roughness {rough:.3f} mean|qdot| {spd:.3f}', flush=True)


print(f'{args.robot}: recorded flagship S {rec["ours"]["S_strict"]:.1f} R {rec["ours"]["R_mean"]:.1f} p10 {rec["ours"]["R_p10"]:.1f}; classical {rec["nullspace"]["S_strict"]:.1f}/{rec["nullspace"]["R_mean"]:.1f}; w(q) {rec["wq"]["S_strict"]:.1f}/{rec["wq"]["R_mean"]:.1f}', flush=True)
for mth in args.methods:
    run(mth)
if args.trace:
    TR['L'] = Bd['L_lo']; TR['path_pts'] = T['path_pts']; TR['path_nrm'] = T['path_nrm']; TR['dt'] = DT
    np.savez_compressed(args.trace, **TR); print('trace', args.trace, sorted(TR)[:6], '...')
