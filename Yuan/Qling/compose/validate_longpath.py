"""Validate the long-path environment against the paper's environment on the joint-walk
benchmark: zero null-space motion (task command only) from the same starts must give the
same strokes and termination reasons; then the recorded flagship trajectories replayed
through our termination checks must reproduce the recorded strokes.
    python -m compose.validate_longpath
"""
import sys, math, dataclasses, numpy as np, torch, yaml
sys.path.insert(0, '/home/lqin/sustained-line-following')
from emg.env.env import NSRLBatchedEnv, EnvConfig, TERM_NAMES, TERM_TRUNCATED as TERM_TRUNC   # noqa: E402
from emg.env.line_distribution import ScriptedLineDistribution                              # noqa: E402
from compose.longpath import LongPathEnv, LongPathConfig, load_jw, TERM, SLF                # noqa: E402
dev = 'cuda'
SUB = 2; MAX_LEN = 10.0; STEP = 0.01; GRID = int(round(MAX_LEN / STEP)) + 1


def make_env(robot, family, n_envs, classical=False, table_paths=False):
    # records.make_env without the matplotlib import (records.py must precede torch; here torch is already loaded)
    y = yaml.safe_load(open(SLF + '/emg/stage2_traj/config_line_cont_dirfrac_xarm7_e8kXXL_conemix480_w3072_opencurves.yaml'))
    keys = {f.name for f in dataclasses.fields(EnvConfig)}
    kw = {k: v for k, v in y['env'].items() if k in keys}
    kw['dt'] /= SUB; kw['max_steps'] = int(y['env']['max_steps'] * SUB); kw['n_envs'] = n_envs
    kw['k_lateral'] = 5.0; kw['table_paths'] = True
    kw['tab_len'] = GRID; kw['max_steps'] = int(math.ceil(MAX_LEN / float(y['env']['v']) / float(y['env']['dt'])) * SUB) + 2 * SUB
    if classical:
        kw.update(dir_frac_action=0, rho_from_norm=False, a_prev_executed=False)
    return NSRLBatchedEnv(EnvConfig(**kw), None, torch.device(dev)), y


def scripted(env, spec, lo, hi):
    B = env.n_envs; pad = B - (hi - lo); d = env.kin.dtype; sub = {}
    for k, v in spec.items():
        t = torch.as_tensor(np.asarray(v)[lo:hi])
        if pad:
            t = torch.cat([t, t[-1:].expand(pad, *t.shape[1:])])
        sub[k] = t.to(device=dev, dtype=d)
    return ScriptedLineDistribution(sub)
jw = load_jw(dev); N = jw['q0'].shape[0]
# ---- paper env, classical interface, zero action = task command only
env_p, y = make_env('xarm7', 'jointwalk', N, classical=True, table_paths=True)
spec = dict(q0=jw['q0'].cpu().numpy(), p0=jw['pts'][:, 0].cpu().numpy(), line_dir=jw['tan'][:, 0].cpu().numpy(), n_target=jw['nrm'][:, 0].cpu().numpy(),
            path_pts=jw['pts'].cpu().numpy(), path_tan=jw['tan'].cpu().numpy(), path_nrm=jw['nrm'].cpu().numpy())
env_p.line_dist = scripted(env_p, spec, 0, N); env_p.reset()
L = jw['L']
stroke_p = torch.zeros(N, device=dev); term_p = torch.full((N,), -1, dtype=torch.long, device=dev); arc_prev = env_p.arc_progress.clone()
with torch.no_grad():
    for step in range(env_p.cfg.max_steps):
        a = torch.zeros((N, env_p.act_dim), device=dev, dtype=env_p.kin.dtype)
        _, _, te, tr, info = env_p.step(a, auto_reset=False)
        env_p.done_persistent |= env_p.arc_progress >= L.to(env_p.arc_progress.dtype) - 1e-6
        newly = (te | tr) & (term_p < 0)
        term_p[newly] = info['term_reason'][newly]
        stroke_p[newly] = torch.where(info['term_reason'][newly] == TERM_TRUNC, env_p.arc_progress[newly], arc_prev[newly]).float()
        arc_prev = env_p.arc_progress.clone()
        if bool(env_p.done_persistent.all()):
            break
still = term_p < 0; stroke_p[still] = env_p.arc_progress[still].float()
print('paper env dt', env_p.cfg.dt, 'max_steps', env_p.cfg.max_steps, 'cone', env_p.cfg.cone_deg, 'k_lateral', env_p.cfg.k_lateral, 'v', env_p.cfg.v, 'dtype', env_p.kin.dtype)
print('TERM_NAMES', TERM_NAMES)
# ---- our env, same protocol
max_sub = int(math.ceil(MAX_LEN / 0.2 / 0.05) * SUB) + 2 * SUB
env = LongPathEnv(LongPathConfig(n_envs=N, dt=0.05 / SUB, sub=SUB, tab_len=GRID, cone_range=(), cone_deg=30.0))
obs = env.set_tasks(jw['q0'], jw['pts'], jw['tan'], jw['nrm'], L, max_steps=max_sub // SUB)
with torch.no_grad():
    for step in range(max_sub // SUB):
        obs, r, te, tr, info = env.step(torch.zeros((N, 8), device=dev), auto_reset=False)
        if bool((env.done_persistent | env.succ_latch).all()):
            break
stroke_o = env.stroke.clone(); stroke_o[env.succ_latch] = env.arc[env.succ_latch]
names_o = {v: k for k, v in TERM.items()}
print('zero null motion: paper env stroke mean %.4f  ours %.4f  |diff| max %.4f mean %.4f' % (stroke_p.mean(), stroke_o.mean(), (stroke_p - stroke_o).abs().max(), (stroke_p - stroke_o).abs().mean()))
print('  paper terms:', {TERM_NAMES[int(k)] if int(k) >= 0 else 'none': int((term_p == k).sum()) for k in term_p.unique()})
print('  our terms  :', {names_o[int(k)]: int((env.term == k).sum()) for k in env.term.unique()})
big = ((stroke_p - stroke_o).abs() > 0.02).nonzero().squeeze(1)[:8]
for i in big.tolist():
    print(f'   task {i}: paper {float(stroke_p[i]):.3f} ({TERM_NAMES[int(term_p[i])] if term_p[i] >= 0 else "none"})  ours {float(stroke_o[i]):.3f} ({names_o[int(env.term[i])]})')
# ---- replay the recorded flagship trajectory (100 ms frames) through our termination checks
traj = torch.as_tensor(jw['rec']['ours_traj'].astype(np.float32), device=dev)     # (N, F, 7), NaN after the end
rec_stroke = jw['rec']['ours_stroke']; rec_term = jw['rec']['ours_term']
env2 = LongPathEnv(LongPathConfig(n_envs=N, tab_len=GRID, cone_range=(), cone_deg=30.0))
env2.set_tasks(jw['q0'], jw['pts'], jw['tan'], jw['nrm'], L)
first_viol = torch.full((N,), -1, dtype=torch.long, device=dev); arc = torch.zeros(N, device=dev)
with torch.no_grad():
    p_prev = env2.kin.tcp_fk_jac(traj[:, 0])[0]
    for f in range(1, traj.shape[1]):
        q = traj[:, f]; ok = torch.isfinite(q).all(1)
        if not ok.any(): break
        qq = torch.where(ok.unsqueeze(1), q, traj[:, 0])
        p, R, J, _, T = env2.kin.tcp_fk_jac_links(qq)
        t, n, lv, lat = env2._lateral(p, arc)
        coll = env2.coll.min_margin(T) < 0; jl = ((qq < env2.lo) | (qq > env2.hi)).any(1)
        cone = (R[:, :, 2] * n).sum(-1) < env2.cos_cone; lateral = lat > 0.02
        viol = (coll | jl | cone | lateral) & ok & (first_viol < 0)
        first_viol[viol] = f
        arc = torch.where(ok & (first_viol < 0), arc + ((p - p_prev) * t).sum(-1).clamp_min(0), arc)
        p_prev = torch.where(ok.unsqueeze(1), p, p_prev)
rec_viol = rec_term >= 0
ours_viol = (first_viol >= 0).cpu().numpy()
print('flagship replay: recorded violations %d, found by our checks %d, agreement %d/%d; arc at our first violation vs recorded stroke |diff| mean %.3f' %
      (rec_viol.sum(), ours_viol.sum(), int((rec_viol == ours_viol).sum()), N, float((arc.cpu().numpy() - rec_stroke)[rec_viol & ours_viol].__abs__().mean()) if (rec_viol & ours_viol).any() else 0))
