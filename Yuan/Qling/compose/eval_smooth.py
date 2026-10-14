"""Benchmark success and smoothness of long-path checkpoints:  python -m compose.eval_smooth name [name...]"""
import sys, math, numpy as np, torch, yaml
from compose.longpath import LongPathEnv, LongPathConfig, load_jw
from compose.study_smooth import metrics
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402
dev = 'cuda'; SUB = 2; GRID = 1001
jw = load_jw(dev); N = jw['q0'].shape[0]; max_cmd = int(math.ceil(10.0 / 0.2 / 0.05)) + 2
for name in sys.argv[1:]:
    y = yaml.safe_load(open(f'compose/configs/{name}.yaml')); kw = dict(y['env']); kw.pop('kind', None)
    for tags in ((), ('obs',), ('wall',)):
        env = LongPathEnv(LongPathConfig(**dict(kw, n_envs=N, dt=0.05 / SUB, sub=SUB, tab_len=GRID, cone_range=(), cone_deg=30.0, tags=tags)))
        ag = Agent(env.obs_dim, env.act_dim, hidden_dim=y['ppo']['hidden_dim'], init_log_std=-0.5, squashed_entropy=True).to(dev)
        ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev)); ag.eval()
        obs = env.set_tasks(jw['q0'], jw['pts'], jw['tan'], jw['nrm'], jw['L'], max_steps=max_cmd)
        qs = [env.q.clone()]; al = [torch.ones(N, dtype=torch.bool, device=dev)]
        with torch.no_grad():
            for t in range(max_cmd):
                obs, r, te, tr, info = env.step(ag.actor_mean(obs), auto_reset=False)
                qs.append(env.q.clone()); al.append(~env.done_persistent & ~env.succ_latch)
                if bool((env.done_persistent | env.succ_latch).all()): break
        Q = torch.stack(qs, 1).cpu().numpy()[:, ::2]; A = torch.stack(al, 1).cpu().numpy()[:, ::2]
        rev, rough, spd = metrics(Q, A, 0.1); L = jw['L']; stroke = env.stroke.clone(); stroke[env.succ_latch] = env.arc[env.succ_latch]
        print(f'{name:12s} tags {str(tags):10s} success {float(env.succ_latch.float().mean()):.2f}  R {float((stroke / L).clamp(max=1).mean()) * 100:.1f}% | reversals {rev:.3f} | roughness {rough:.3f} | mean |qdot| {spd:.3f}', flush=True)
