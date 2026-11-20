"""Record the SAME task executed by two policies (for a side-by-side case figure): policy A (trained on a loose
constraint) and policy B (trained on the test constraint).  Picks a task that B completes and A does not, saves
both joint trajectories in the format of compose.record (so compose/render.py can draw them) together with the
outcome of A (joint limit or stall), and the normalised joint positions for the plot.
    python -m compose.record_pair --a tr_std_pen_plane_s0 --b tr_std_brush_line_s0 --family brush_line --out compose/runs/case_brush_line
"""
import argparse, numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument('--a', required=True); ap.add_argument('--b', required=True); ap.add_argument('--family', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--n', type=int, default=512); ap.add_argument('--seed', type=int, default=4242); ap.add_argument('--want', default='jl', choices=['jl', 'stall']); ap.add_argument('--max_z', type=float, default=0.75)
args = ap.parse_args(); dev = 'cuda'
kw = yaml.safe_load(open(f'compose/configs/{args.a}.yaml'))['env']; kw.pop('kind', None)
res = {}
for name in (args.a, args.b):
    env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=args.n, seed=args.seed, families=[args.family])))
    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
    ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev)); ag.eval()
    env.gen.manual_seed(args.seed); obs = env.reset(); qs = [env.q.clone()]; t_end = torch.full((args.n,), -1, device=dev); jl = torch.zeros(args.n, dtype=torch.bool, device=dev); prog = []
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            obs, r, term, trunc, info = env.step(ag.actor_mean(obs), auto_reset=False); qs.append(env.q.clone()); prog.append(info['progress'].clone())
            fin = (info['success'] | info['died_jl'] | info['died_drift']) & (t_end < 0); t_end[fin] = t + 1; jl |= info['died_jl']
            if env.done_persistent.all(): break
    res[name] = dict(Q=torch.stack(qs), succ=env.succ_latch.clone(), jl=jl, t_end=torch.where(t_end < 0, torch.full_like(t_end, len(qs) - 1), t_end), prog=torch.stack(prog), env=env)
A, Bv = res[args.a], res[args.b]; env = Bv['env']
p0, _, _ = env._fk(Bv['Q'][0]); final_prog_A = A['prog'][-1]
stall = ~A['succ'] & ~A['jl']
ok = Bv['succ'] & ~A['succ'] & (A['jl'] if args.want == 'jl' else stall) & (p0[:, 2] < args.max_z) & (final_prog_A > 0.35)
print(f'{args.family}: B succeeds {int(Bv["succ"].sum())}/{args.n}; A succeeds {int(A["succ"].sum())}, joint limit {int(A["jl"].sum())}, stalls {int(stall.sum())}; candidates for the figure {int(ok.sum())}')
idx = ok.nonzero().squeeze(1); i = int(idx[int((final_prog_A[idx] - 0.6).abs().argmin())])
for name, r in res.items():
    T = int(r['t_end'][i]) + 1 if name == args.b or bool(r['jl'][i]) else min(int(r['t_end'][i]) + 1, 200)
    Q = r['Q'][:T, i].cpu().numpy(); qn = ((r['Q'][:T, i] - env.lo) / (env.hi - env.lo)).cpu().numpy()
    np.savez(f'{args.out}_{"A" if name == args.a else "B"}.npz', q=Q, qn=qn, progress=r['prog'][:T - 1, i].cpu().numpy(), success=bool(r['succ'][i]), jl=bool(r['jl'][i]),
             r_tool=env.r_tool[i].cpu().numpy(), p_act=env.p_act[i].cpu().numpy(), eq_type=env.eq_type[i].cpu().numpy(), s_pt=env.s_pt[i].cpu().numpy(), s_dir=env.s_dir[i].cpu().numpy(),
             s_rad=env.s_rad[i].cpu().numpy(), reg_act=env.reg_act[i].cpu().numpy(), reg_n=env.reg_n[i].cpu().numpy(), reg_r=env.reg_r[i].cpu().numpy(), prog_dir=env.prog_dir[i].cpu().numpy(),
             prog_c=env.prog_c[i].cpu().numpy(), prog_type=int(env.prog_type[i]), sph_c=np.repeat(env.sph_c[i].cpu().numpy()[None], T, 0), sph_r=env.sph_r[i].cpu().numpy(), sph_act=env.sph_act[i].cpu().numpy(),
             floor_z=env.cfg.floor_z, ch_act=env.ch_act[i].cpu().numpy(), ch_a=env.ch_a[i].cpu().numpy(), ch_c=env.ch_c[i].cpu().numpy(), ch_r=env.ch_r[i].cpu().numpy(), L0=env.cfg.L0, tcp_offset=env.cfg.tcp_offset, dt=env.cfg.dt, family=args.family)
    print(f'  {name}: env {i}, {T} steps, success {bool(r["succ"][i])}, joint limit {bool(r["jl"][i])}, final progress {float(r["prog"][min(T - 2, r["prog"].shape[0] - 1), i]):.2f}')
