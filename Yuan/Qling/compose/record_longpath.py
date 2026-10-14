"""Record one episode of the long-path benchmark for rendering (compose/render.py reads it):
joint trajectory per command step, the path, the cone axes along it.
    python -m compose.record_longpath --ckpt compose/runs/lp_clip/agent_final.pt --config compose/configs/lp_clip.yaml --out compose/runs/demo_longpath.npz
"""
import argparse, math, numpy as np, torch, yaml
from compose.longpath import LongPathEnv, LongPathConfig, load_jw
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True); ap.add_argument('--config', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--task', type=int, default=-1, help='-1: the successful task whose length is closest to the median')
args = ap.parse_args()
dev = 'cuda'; SUB = 2; GRID = 1001
y = yaml.safe_load(open(args.config)); kw = dict(y['env']); kw.pop('kind', None)
jw = load_jw(dev); N = jw['q0'].shape[0]
max_cmd = int(math.ceil(10.0 / 0.2 / 0.05)) + 2
env = LongPathEnv(LongPathConfig(**dict(kw, n_envs=N, dt=0.05 / SUB, sub=SUB, tab_len=GRID, cone_range=(), cone_deg=30.0)))
ag = Agent(env.obs_dim, env.act_dim, hidden_dim=y['ppo']['hidden_dim'], init_log_std=-0.5, squashed_entropy=True).to(dev)
ag.load_state_dict(torch.load(args.ckpt, map_location=dev)); ag.eval()
obs = env.set_tasks(jw['q0'], jw['pts'], jw['tan'], jw['nrm'], jw['L'], max_steps=max_cmd)
qs = [env.q.clone()]; t_end = torch.full((N,), -1, device=dev)
with torch.no_grad():
    for t in range(max_cmd):
        obs, r, te, tr, info = env.step(ag.actor_mean(obs), auto_reset=False)
        qs.append(env.q.clone())
        new = env.succ_latch & (t_end < 0); t_end[new] = t + 1
        if bool((env.done_persistent | env.succ_latch).all()):
            break
ok = (t_end > 0).nonzero().squeeze(1)
L = jw['L']
i = args.task if args.task >= 0 else int(ok[(L[ok] - L[ok].median()).abs().argmin()])
T = int(t_end[i]) + 1 if t_end[i] > 0 else len(qs)
Q = torch.stack(qs)[:T + 3, i].cpu().numpy()
G = int(round(float(L[i]) / 0.01)) + 1
pts = jw['pts'][i, :G].cpu().numpy(); nrm = jw['nrm'][i, :G].cpu().numpy(); tan = jw['tan'][i, 0].cpu().numpy()
z = np.zeros((3, 3), np.float32)
np.savez(args.out, q=Q, r_tool=z, p_act=np.array([True, False, False]), eq_type=np.zeros(3, np.int64), s_pt=z, s_dir=z, s_rad=np.zeros(3),
         prog_dir=tan, prog_c=np.zeros(3), prog_type=0, path_pts=pts, path_nrm=nrm, tcp_offset=0.1, dt=0.05, L0=float(L[i]), family='longpath', cam_scale=1.6)
print(f'task {i}: length {float(L[i]):.2f} m, success {bool(t_end[i] > 0)}, {T} command steps ({T * 0.05:.1f} s) -> {args.out}')
