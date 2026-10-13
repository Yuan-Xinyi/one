"""The softmin margin-ascent law run INSIDE the paper's environment through the paper's
classical action interface (task-aligned 3-D null-space basis, |a| <= 1 -> a_max = 0.5 rad/s per
coefficient), on the joint-walk benchmark with the records protocol.  The direction is
computed from the same state with our channel code (cone, self-collision, lateral, joint limits).
    python -m compose.margin_law_paper_env [--tau 0.1] [--jl_only]
"""
import argparse, sys, math, dataclasses, numpy as np, torch, yaml
sys.path.insert(0, '/home/lqin/sustained-line-following')
from emg.env.env import NSRLBatchedEnv, EnvConfig, TERM_NAMES, TERM_TRUNCATED as TERM_TRUNC, build_task_aligned_basis   # noqa: E402
from emg.env.line_distribution import ScriptedLineDistribution      # noqa: E402
from compose.longpath import LongPathEnv, LongPathConfig, load_jw, SLF   # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument('--tau', type=float, default=0.1); ap.add_argument('--jl_only', action='store_true'); ap.add_argument('--mid_pull', action='store_true')
args = ap.parse_args()
dev = 'cuda'; SUB = 2; MAX_LEN = 10.0; STEP = 0.01; GRID = int(round(MAX_LEN / STEP)) + 1
y = yaml.safe_load(open(SLF + '/emg/stage2_traj/config_line_cont_dirfrac_xarm7_e8kXXL_conemix480_w3072_opencurves.yaml'))
keys = {f.name for f in dataclasses.fields(EnvConfig)}
kw = {k: v for k, v in y['env'].items() if k in keys}
kw['dt'] /= SUB; kw['k_lateral'] = 5.0; kw['table_paths'] = True; kw['tab_len'] = GRID
kw['max_steps'] = int(math.ceil(MAX_LEN / float(y['env']['v']) / float(y['env']['dt'])) * SUB) + 2 * SUB
kw.update(dir_frac_action=0, rho_from_norm=False, a_prev_executed=False)
jw = load_jw(dev); N = jw['q0'].shape[0]; kw['n_envs'] = N
env_p = NSRLBatchedEnv(EnvConfig(**kw), None, torch.device(dev))
spec = dict(q0=jw['q0'].cpu().numpy(), p0=jw['pts'][:, 0].cpu().numpy(), line_dir=jw['tan'][:, 0].cpu().numpy(), n_target=jw['nrm'][:, 0].cpu().numpy(),
            path_pts=jw['pts'].cpu().numpy(), path_tan=jw['tan'].cpu().numpy(), path_nrm=jw['nrm'].cpu().numpy())
sub = {k: torch.as_tensor(v).to(device=dev, dtype=env_p.kin.dtype) for k, v in spec.items()}
env_p.line_dist = ScriptedLineDistribution(sub); env_p.reset()
# our channel code on the same state
mine = LongPathEnv(LongPathConfig(n_envs=N, tab_len=GRID, cone_range=(), cone_deg=30.0)); mine.set_tasks(jw['q0'], jw['pts'], jw['tan'], jw['nrm'], jw['L'])
L = jw['L']; stroke = torch.zeros(N, device=dev); term = torch.full((N,), -1, dtype=torch.long, device=dev); arc_prev = env_p.arc_progress.clone()
with torch.no_grad():
    for step in range(env_p.cfg.max_steps):
        if step % SUB == 0:
            q = env_p.q.float(); mine.q = q; mine.arc = env_p.arc_progress.float()
            p, R, J, T, t, n, lv, qdot_task, P = mine._task(q); m, g, act = mine._channels(q, p, R, J, T, t, n, lv)
            q_bar = (q - mine.q_mid) / mine.q_half; m_jl = 1 - q_bar.abs(); g_jl = torch.diag_embed(-torch.sign(q_bar) / mine.q_half)
            if args.jl_only:
                ms, gs = m_jl, g_jl
            else:
                ms = torch.cat([m_jl, torch.where(act, m, torch.ones_like(m))], 1); gs = torch.cat([g_jl, g * act.unsqueeze(-1).float()], 1)
            w = torch.softmax(-ms / args.tau, dim=1); d = (w.unsqueeze(-1) * gs).sum(1)
            if args.mid_pull:
                d = -(q - mine.q_mid) / mine.q_half
            # the paper's classical interface: a = B^T qdot / a_max, clamped; saturate the law's direction
            env_p.current_obs()
            B_basis, _ = build_task_aligned_basis(env_p.kin, env_p.q, env_p.line_dir, env_p.n_target, env_p.kin.q_mid, env_p.q_half, env_p.cfg.manip_damping)
            d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-6) * 10.0
            a = ((B_basis.transpose(-1, -2) @ d.to(env_p.kin.dtype).unsqueeze(-1)).squeeze(-1) / env_p.a_max).clamp(-1, 1)
        _, _, te, tr, info = env_p.step(a, auto_reset=False)
        env_p.done_persistent |= env_p.arc_progress >= L.to(env_p.arc_progress.dtype) - 1e-6
        newly = (te | tr) & (term < 0); term[newly] = info['term_reason'][newly]
        stroke[newly] = torch.where(info['term_reason'][newly] == TERM_TRUNC, env_p.arc_progress[newly], arc_prev[newly]).float()
        arc_prev = env_p.arc_progress.clone()
        if bool(env_p.done_persistent.all()):
            break
still = term < 0; stroke[still] = env_p.arc_progress[still].float()
S = (stroke >= L - 1e-6).float().mean() * 100; Rr = (stroke / L).clamp(max=1)
print(f'margin law in the PAPER env (classical interface, a_max {env_p.a_max}, tau {args.tau}{", joint limits only" if args.jl_only else ""}{", mid pull" if args.mid_pull else ""}): '
      f'S {S:.1f}%  R mean {Rr.mean() * 100:.1f}%  R p10 {Rr.quantile(0.1) * 100:.1f}%  stroke mean {stroke.mean():.3f}  terms {dict((TERM_NAMES[int(k)] if int(k) >= 0 else "none", int((term == k).sum())) for k in term.unique())}')
