"""The paper's flagship policy, run unchanged in the paper's environment and interface, with our
environment-side correction applied to the null-space motion it commands (joint-walk benchmark).
    python -m compose.flagship_clip_paper_env [--no-clip]
"""
import argparse, sys, math, dataclasses, numpy as np, torch, yaml
sys.path.insert(0, '/home/lqin/sustained-line-following')
from emg.env.env import NSRLBatchedEnv, EnvConfig, TERM_NAMES, TERM_TRUNCATED as TERM_TRUNC, damped_pinv   # noqa: E402
from emg.env.line_distribution import ScriptedLineDistribution      # noqa: E402
from emg.stage2_traj.ppo import Agent as PaperAgent                 # noqa: E402
from compose.longpath import LongPathEnv, LongPathConfig, load_jw, SLF   # noqa: E402
from compose.study_smooth import metrics                            # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument('--no-clip', action='store_true'); ap.add_argument('--drift', action='store_true'); args = ap.parse_args()
dev = 'cuda'; SUB = 2; MAX_LEN = 10.0; STEP = 0.01; GRID = int(round(MAX_LEN / STEP)) + 1
cfgf = SLF + '/emg/stage2_traj/config_line_cont_dirfrac_xarm7_e8kXXL_conemix480_w3072_opencurves.yaml'
y = yaml.safe_load(open(cfgf)); keys = {f.name for f in dataclasses.fields(EnvConfig)}
kw = {k: v for k, v in y['env'].items() if k in keys}
kw['dt'] /= SUB; kw['k_lateral'] = 5.0; kw['table_paths'] = True; kw['tab_len'] = GRID
kw['max_steps'] = int(math.ceil(MAX_LEN / float(y['env']['v']) / float(y['env']['dt'])) * SUB) + 2 * SUB
jw = load_jw(dev); N = jw['q0'].shape[0]; kw['n_envs'] = N
env_p = NSRLBatchedEnv(EnvConfig(**kw), None, torch.device(dev))
ag = PaperAgent(env_p.obs_dim, env_p.act_dim_policy, hidden_dim=y['ppo']['hidden_dim']).to(dev)
ag.load_state_dict(torch.load(SLF + '/runs/flagship_xarm7/agent.pt', map_location=dev)); ag.eval()
spec = dict(q0=jw['q0'].cpu().numpy(), p0=jw['pts'][:, 0].cpu().numpy(), line_dir=jw['tan'][:, 0].cpu().numpy(), n_target=jw['nrm'][:, 0].cpu().numpy(),
            path_pts=jw['pts'].cpu().numpy(), path_tan=jw['tan'].cpu().numpy(), path_nrm=jw['nrm'].cpu().numpy())
env_p.line_dist = ScriptedLineDistribution({k: torch.as_tensor(v).to(device=dev, dtype=env_p.kin.dtype) for k, v in spec.items()}); env_p.reset()
mine = LongPathEnv(LongPathConfig(n_envs=N, tab_len=GRID, cone_range=(), cone_deg=30.0, dt=0.05 / SUB, ineq_clip=True, clip_margin=0.10, clip_jl=True, clip_passes=6, cone_margin='angle', clip_drift=args.drift))
mine.set_tasks(jw['q0'], jw['pts'], jw['tan'], jw['nrm'], jw['L'])
qd_lim = torch.full((7,), float(y['env']['qd_limit'][0]), device=dev)


def alpha_of(qdot_task, xi):
    head = (qd_lim - qdot_task) / xi.clamp_min(1e-9); room = (qd_lim + qdot_task) / (-xi).clamp_min(1e-9)
    return torch.where(xi >= 0, head, room).amin(dim=-1).clamp_min(0.0)


L = jw['L']; stroke = torch.zeros(N, device=dev); term = torch.full((N,), -1, dtype=torch.long, device=dev); arc_prev = env_p.arc_progress.clone()
qs = [env_p.q.float().clone()]; al = [torch.ones(N, dtype=torch.bool, device=dev)]
with torch.no_grad():
    for step in range(env_p.cfg.max_steps):
        if step % SUB == 0:
            obs = env_p.current_obs(); a = ag.actor_mean(obs)
            if not args.no_clip:
                q = env_p.q.float(); mine.q = q; mine.arc = env_p.arc_progress.float()
                p, R, J, T, t, n, lv, qdot_task, P = mine._task(q)              # same task command as the paper env (validated)
                m, g, act = mine._channels(q, p, R, J, T, t, n, lv); mine._obs(); d_ext = mine._d_ext
                xi = (P @ a[:, :7].float().unsqueeze(-1)).squeeze(-1); nrm = xi.norm(dim=1, keepdim=True)
                xi = xi / nrm.clamp_min(1e-6); rho = nrm.squeeze(1).clamp(max=1.0)
                qnull = (rho * alpha_of(qdot_task, xi)).unsqueeze(1) * xi
                qnull = mine._clip(qnull, P, qdot_task, m, g, d_ext, act)
                nn = qnull.norm(dim=1); xi2 = qnull / nn.clamp_min(1e-9).unsqueeze(1)
                qnull = torch.minimum(nn, alpha_of(qdot_task, xi2)).unsqueeze(1) * xi2
                for it in range(3):                                                 # predictive check (halve the null motion)
                    q_try = q + mine.cfg.dt * (qdot_task + qnull)
                    p2, R2, J2, _, T2 = mine.kin.tcp_fk_jac_links(q_try); _, n2, lv2, _ = mine._lateral(p2, mine.arc)
                    m2, _, a2 = mine._channels(q_try, p2, R2, J2, T2, t, n, lv2)
                    bad = ((torch.where(a2, m2, torch.full_like(m2, 9.0)).min(1).values < 0.05) | ((q_try < mine.lo) | (q_try > mine.hi)).any(1)).unsqueeze(1)
                    qnull = torch.where(bad, 0.5 * qnull, qnull)
                # back to the paper's action: direction in joint space, norm = speed ratio
                a2 = qnull / alpha_of(qdot_task, qnull / qnull.norm(dim=1, keepdim=True).clamp_min(1e-9)).clamp_min(1e-6).unsqueeze(1)
                a = a2.to(env_p.kin.dtype)
        _, _, te, tr, info = env_p.step(a, auto_reset=False)
        env_p.done_persistent |= env_p.arc_progress >= L.to(env_p.arc_progress.dtype) - 1e-6
        newly = (te | tr) & (term < 0); term[newly] = info['term_reason'][newly]
        stroke[newly] = torch.where(info['term_reason'][newly] == TERM_TRUNC, env_p.arc_progress[newly], arc_prev[newly]).float()
        arc_prev = env_p.arc_progress.clone()
        qs.append(env_p.q.float().clone()); al.append(~env_p.done_persistent)
        if bool(env_p.done_persistent.all()):
            break
still = term < 0; stroke[still] = env_p.arc_progress[still].float()
S = (stroke >= L - 1e-6).float().mean() * 100; Rr = (stroke / L).clamp(max=1)
Q = torch.stack(qs, 1).cpu().numpy()[:, ::4]; A = torch.stack(al, 1).cpu().numpy()[:, ::4]; rev, rough, spd = metrics(Q, A, 0.1)
print(f'flagship in the paper env {"WITHOUT" if args.no_clip else ("WITH (axis drift)" if args.drift else "WITH")} our correction: S {S:.1f}%  R mean {Rr.mean() * 100:.1f}%  R p10 {Rr.quantile(0.1) * 100:.1f}%  '
      f'terms {dict((TERM_NAMES[int(k)] if int(k) >= 0 else "none", int((term == k).sum())) for k in term.unique())} | reversals {rev:.3f} roughness {rough:.3f} mean|qdot| {spd:.3f}')
