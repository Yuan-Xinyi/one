"""Record successful episodes of a compose policy for rendering: joint
trajectory plus the task geometry (tool points, sets, progress direction).

    python -m compose.record --ckpt models/compose_gen_train4.pt --config compose/configs/gen_train4.yaml \
        --family brush_plane --out compose/runs/demo_brush_plane.npz
"""
import argparse
import numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True); ap.add_argument('--config', required=True)
ap.add_argument('--family', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--n', type=int, default=256); ap.add_argument('--seed', type=int, default=777)
ap.add_argument('--pick', default='median', help='median: median-length success; long: longest success; close: success with the smallest collision margin')
ap.add_argument('--max_z', type=float, default=9.0, help='only episodes whose tool starts below this height [m, base frame]')
ap.add_argument('--clip', action='store_true', help='environment-side barrier clip at deployment')
args = ap.parse_args()
dev = 'cuda'
kw = yaml.safe_load(open(args.config))['env']; kw.pop('kind', None)
if args.clip:
    kw['ineq_clip'] = True
env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=args.n, seed=args.seed, families=[args.family])))
ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
ag.load_state_dict(torch.load(args.ckpt, map_location=dev)); ag.eval()
env.gen.manual_seed(args.seed); obs = env.reset()
qs = [env.q.clone()]; sphs = [env.sph_c.clone()]; t_succ = torch.full((args.n,), -1, device=dev)
mmin = torch.full((args.n,), 9.0, device=dev)
with torch.no_grad():
    for t in range(env.cfg.max_steps):
        obs, r, term, trunc, info = env.step(ag.actor_mean(obs), auto_reset=False)
        qs.append(env.q.clone()); sphs.append(env.sph_c.clone())
        new = info['success'] & (t_succ < 0); t_succ[new] = t + 1
        mc = env._cache[5]; alive = ~env.done_persistent & ~env.succ_latch
        mcol = torch.where(env.ch_act[:, 2:6], mc[:, 2:6], torch.full_like(mc[:, 2:6], 9.0)).min(1).values
        mmin = torch.where(alive, torch.minimum(mmin, mcol), mmin)
        if env.done_persistent.all():
            break
p0, _, _ = env._fk(qs[0]); ok = (t_succ > 0) & (p0[:, 2] < args.max_z)
print(f'{args.family}: success {int(ok.sum())}/{args.n}')
idx = ok.nonzero().squeeze(1)
lens = t_succ[idx]
if args.pick == 'median':
    i = int(idx[int(lens.argsort()[len(lens) // 2])])
elif args.pick == 'close':
    i = int(idx[int(mmin[idx].argmin())]); print(f'closest collision margin among successes: {float(mmin[i]) * env.cfg.coll_scale * 100:.1f} cm')
else:
    i = int(idx[int(lens.argmax())])
T = int(t_succ[i]) + 1
Q = torch.stack(qs)[:T + 3, i].cpu().numpy()
np.savez(args.out, q=Q, r_tool=env.r_tool[i].cpu().numpy(), p_act=env.p_act[i].cpu().numpy(), eq_type=env.eq_type[i].cpu().numpy(),
         s_pt=env.s_pt[i].cpu().numpy(), s_dir=env.s_dir[i].cpu().numpy(), s_rad=env.s_rad[i].cpu().numpy(),
         reg_act=env.reg_act[i].cpu().numpy(), reg_n=env.reg_n[i].cpu().numpy(), reg_r=env.reg_r[i].cpu().numpy(),
         prog_dir=env.prog_dir[i].cpu().numpy(), prog_c=env.prog_c[i].cpu().numpy(), prog_type=int(env.prog_type[i]),
         sph_c=torch.stack(sphs)[:T + 3, i].cpu().numpy(), sph_r=env.sph_r[i].cpu().numpy(), sph_act=env.sph_act[i].cpu().numpy(), floor_z=env.cfg.floor_z,
         ch_act=env.ch_act[i].cpu().numpy(), ch_a=env.ch_a[i].cpu().numpy(), ch_c=env.ch_c[i].cpu().numpy(), ch_r=env.ch_r[i].cpu().numpy(),
         L0=env.cfg.L0, tcp_offset=env.cfg.tcp_offset, dt=env.cfg.dt, family=args.family)
print(f'recorded env {i}: {T} steps ({T * env.cfg.dt:.1f} s) -> {args.out}')
