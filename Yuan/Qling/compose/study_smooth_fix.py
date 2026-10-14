"""Deployment-time smoothing of the learned long-path policy (no retraining, no reward change):
cap the speed ratio, and/or low-pass the commanded null-space direction."""
import math, numpy as np, torch, yaml
from compose.longpath import LongPathEnv, LongPathConfig, load_jw
from compose.study_smooth import metrics
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent
dev = 'cuda'; SUB = 2; GRID = 1001
jw = load_jw(dev); N = jw['q0'].shape[0]; max_cmd = int(math.ceil(10.0 / 0.2 / 0.05)) + 2
y = yaml.safe_load(open('compose/configs/lp_clip.yaml')); kw = dict(y['env']); kw.pop('kind', None)
env0 = LongPathEnv(LongPathConfig(**dict(kw, n_envs=N, dt=0.05 / SUB, sub=SUB, tab_len=GRID, cone_range=(), cone_deg=30.0)))
ag = Agent(env0.obs_dim, env0.act_dim, hidden_dim=y['ppo']['hidden_dim'], init_log_std=-0.5, squashed_entropy=True).to(dev)
ag.load_state_dict(torch.load('compose/runs/lp_clip/agent_final.pt', map_location=dev)); ag.eval()

def run(label, rho_cap=1.0, beta=0.0, law=None):
    env = LongPathEnv(LongPathConfig(**dict(kw, n_envs=N, dt=0.05 / SUB, sub=SUB, tab_len=GRID, cone_range=(), cone_deg=30.0)))
    obs = env.set_tasks(jw['q0'], jw['pts'], jw['tan'], jw['nrm'], jw['L'], max_steps=max_cmd)
    qs = [env.q.clone()]; al = [torch.ones(N, dtype=torch.bool, device=dev)]; prev = torch.zeros((N, 7), device=dev)
    with torch.no_grad():
        for t in range(max_cmd):
            P = env._cache[0]
            if law == 'margin':
                _, qdot_task, m, g, d, act = env._cache
                q_bar = (env.q - env.q_mid) / env.q_half
                ms = torch.cat([1 - q_bar.abs(), torch.where(act, m, torch.ones_like(m))], 1)
                gs = torch.cat([torch.diag_embed(-torch.sign(q_bar) / env.q_half), g * act.unsqueeze(-1).float()], 1)
                w = torch.softmax(-ms / 0.1, dim=1); u = (P @ (w.unsqueeze(-1) * gs).sum(1).unsqueeze(-1)).squeeze(-1); rho = torch.ones(N, device=dev)
            else:
                a = ag.actor_mean(obs); u = (P @ a[:, :7].unsqueeze(-1)).squeeze(-1); rho = 0.5 * (a[:, 7] + 1)
            u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-9) * rho.clamp(max=rho_cap).unsqueeze(1)   # direction scaled by the (capped) ratio
            u = beta * prev + (1 - beta) * u; prev = u                                                     # low-pass on the commanded null motion
            n = u.norm(dim=1, keepdim=True)
            a = torch.cat([u / u.abs().amax(dim=1, keepdim=True).clamp_min(1e-9), 2 * n.clamp(max=1) - 1], 1)
            obs, r, te, tr, info = env.step(a, auto_reset=False)
            qs.append(env.q.clone()); al.append(~env.done_persistent & ~env.succ_latch)
            if bool((env.done_persistent | env.succ_latch).all()): break
    Q = torch.stack(qs, 1).cpu().numpy()[:, ::2]; A = torch.stack(al, 1).cpu().numpy()[:, ::2]
    rev, rough, spd = metrics(Q, A, 0.1); L = jw['L']; stroke = env.stroke.clone(); stroke[env.succ_latch] = env.arc[env.succ_latch]
    print(f'{label:46s} success {float(env.succ_latch.float().mean()):.2f}  R {float((stroke / L).clamp(max=1).mean()) * 100:.1f}% | reversals {rev:.3f} | roughness {rough:.3f} | mean |qdot| {spd:.3f}', flush=True)

run('policy, as is')
run('policy, speed ratio capped at 0.3', rho_cap=0.3)
run('policy, speed ratio capped at 0.15', rho_cap=0.15)
run('policy, low-pass 0.5', beta=0.5)
run('policy, low-pass 0.8', beta=0.8)
run('policy, cap 0.3 + low-pass 0.8', rho_cap=0.3, beta=0.8)
run('policy, cap 0.15 + low-pass 0.8', rho_cap=0.15, beta=0.8)
run('margin law, cap 0.3 + low-pass 0.8', rho_cap=0.3, beta=0.8, law='margin')
run('margin law, cap 0.15 + low-pass 0.8', rho_cap=0.15, beta=0.8, law='margin')
