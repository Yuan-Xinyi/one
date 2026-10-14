"""Smoothness of the long-path joint trajectories (joint-walk benchmark, 100 tasks), sampled every 0.1 s:
  reversals : sign flips of a joint velocity per joint per second (both sides above 0.05 rad/s)
  roughness : mean |qdot_{t+1} - qdot_t| / mean |qdot_t|  (relative velocity change per 0.1 s)
for our controllers (recorded here) and the paper's flagship (its recorded 100 ms trajectories).
    python -m compose.study_smooth
"""
import math, numpy as np, torch, yaml
from compose.longpath import LongPathEnv, LongPathConfig, load_jw
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402
dev = 'cuda'; SUB = 2; GRID = 1001
jw = load_jw(dev); N = jw['q0'].shape[0]; max_cmd = int(math.ceil(10.0 / 0.2 / 0.05)) + 2


def metrics(Q, alive, dt):
    """Q (N,T,7) positions every dt, alive (N,T) bool."""
    out_rev, out_rough, out_spd = [], [], []
    for i in range(Q.shape[0]):
        q = Q[i][alive[i]]
        if len(q) < 6:
            continue
        qd = np.diff(q, axis=0) / dt
        big = np.abs(qd) > 0.05
        flip = (np.sign(qd[1:]) != np.sign(qd[:-1])) & big[1:] & big[:-1]
        out_rev.append(flip.sum() / (7 * (len(qd) - 1) * dt))
        out_rough.append(np.abs(np.diff(qd, axis=0)).mean() / max(np.abs(qd).mean(), 1e-6))
        out_spd.append(np.abs(qd).mean())
    return np.median(out_rev), np.median(out_rough), np.median(out_spd)


def run(label, cfg_path, ckpt=None, clip=None, law=None):
    y = yaml.safe_load(open(cfg_path)); kw = dict(y['env']); kw.pop('kind', None)
    if clip is not None:
        kw['ineq_clip'] = clip
    env = LongPathEnv(LongPathConfig(**dict(kw, n_envs=N, dt=0.05 / SUB, sub=SUB, tab_len=GRID, cone_range=(), cone_deg=30.0)))
    ag = None
    if ckpt:
        ag = Agent(env.obs_dim, env.act_dim, hidden_dim=y['ppo']['hidden_dim'], init_log_std=-0.5, squashed_entropy=True).to(dev)
        ag.load_state_dict(torch.load(ckpt, map_location=dev)); ag.eval()
    obs = env.set_tasks(jw['q0'], jw['pts'], jw['tan'], jw['nrm'], jw['L'], max_steps=max_cmd)
    qs = [env.q.clone()]; al = [torch.ones(N, dtype=torch.bool, device=dev)]
    with torch.no_grad():
        for t in range(max_cmd):
            if ag is not None:
                a = ag.actor_mean(obs)
            elif law == 'margin':
                P, qdot_task, m, g, d, act = env._cache
                q_bar = (env.q - env.q_mid) / env.q_half
                ms = torch.cat([1 - q_bar.abs(), torch.where(act, m, torch.ones_like(m))], 1)
                gs = torch.cat([torch.diag_embed(-torch.sign(q_bar) / env.q_half), g * act.unsqueeze(-1).float()], 1)
                w = torch.softmax(-ms / 0.1, dim=1); gsoft = (P @ (w.unsqueeze(-1) * gs).sum(1).unsqueeze(-1)).squeeze(-1)
                dirn = gsoft / gsoft.norm(dim=1, keepdim=True).clamp_min(1e-6)
                a = torch.cat([dirn / dirn.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((N, 1), device=dev)], 1)
            else:
                a = torch.zeros((N, 8), device=dev); a[:, 7] = -1
            obs, r, te, tr, info = env.step(a, auto_reset=False)
            qs.append(env.q.clone()); al.append(~env.done_persistent & ~env.succ_latch)
            if bool((env.done_persistent | env.succ_latch).all()):
                break
    Q = torch.stack(qs, 1).cpu().numpy()[:, ::2]; A = torch.stack(al, 1).cpu().numpy()[:, ::2]   # every 0.1 s
    succ = float(env.succ_latch.float().mean())
    rev, rough, spd = metrics(Q, A, 0.1)
    print(f'{label:44s} success {succ:.2f} | reversals {rev:.3f} /joint/s | roughness {rough:.3f} | mean |qdot| {spd:.3f} rad/s', flush=True)


# the paper's flagship: recorded every 4 substeps of 25 ms = 0.1 s
T = jw['rec']['ours_traj'].astype(np.float32); A = np.isfinite(T).all(-1)
rev, rough, spd = metrics(np.nan_to_num(T), A, 0.1)
print(f'{"paper flagship (recorded)":44s} success 0.87 | reversals {rev:.3f} /joint/s | roughness {rough:.3f} | mean |qdot| {spd:.3f} rad/s')
T = jw['rec']['nullspace_traj'].astype(np.float32); A = np.isfinite(T).all(-1)
rev, rough, spd = metrics(np.nan_to_num(T), A, 0.1)
print(f'{"paper classical null-space law (recorded)":44s} success 0.05 | reversals {rev:.3f} /joint/s | roughness {rough:.3f} | mean |qdot| {spd:.3f} rad/s')
run('our policy, trained and run with correction', 'compose/configs/lp_clip.yaml', 'compose/runs/lp_clip/agent_final.pt')
run('our policy (trained with correction), run without', 'compose/configs/lp_clip.yaml', 'compose/runs/lp_clip/agent_final.pt', clip=False)
run('our policy, trained and run without correction', 'compose/configs/lp_nclip.yaml', 'compose/runs/lp_nclip/agent_final.pt')
run('our policy (trained without), run with correction', 'compose/configs/lp_nclip.yaml', 'compose/runs/lp_nclip/agent_final.pt', clip=True)
run('margin law with correction', 'compose/configs/lp_clip.yaml', law='margin', clip=True)
run('margin law without correction', 'compose/configs/lp_clip.yaml', law='margin', clip=False)
run('task motion only (null space still)', 'compose/configs/lp_clip.yaml', law='task', clip=False)
