"""Joint-walk benchmark (xArm7, 100 tasks, ground-truth starts, the paper's protocol: 50 ms commands,
2 substeps, 30 deg cone, stroke before the first violation, S = stroke reaches the length, R = stroke / length)
for the interface policies and the analytic laws, next to the recorded flagship / classical results.
    python -m compose.eval_longpath --ckpt compose/runs/lp_clip/agent_final.pt --config compose/configs/lp_clip.yaml [--tags obs wall roll] [--law task|margin] [--clip]
"""
import argparse, math, sys, numpy as np, torch, yaml
from compose.longpath import LongPathEnv, LongPathConfig, load_jw, TERM, NCH
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default=None); ap.add_argument('--config', default='compose/configs/lp_clip.yaml')
ap.add_argument('--law', default=None, choices=[None, 'task', 'margin']); ap.add_argument('--clip', action='store_true')
ap.add_argument('--tags', nargs='*', default=[]); ap.add_argument('--seed', type=int, default=4242); ap.add_argument('--k_margin', type=float, default=1.0)
ap.add_argument('--hidden', type=int, default=None)
ap.add_argument('--amp_cap', type=float, default=None, help='cap the null-space speed of the law [rad/s] (the paper\'s classical laws: a_max 0.5 per basis coefficient)')
ap.add_argument('--clip_check', type=int, default=None); ap.add_argument('--clip_passes', type=int, default=None)
args = ap.parse_args()
dev = 'cuda'; SUB = 2; MAX_LEN = 10.0; GRID = 1001
y = yaml.safe_load(open(args.config)); kw = dict(y['env']); kw.pop('kind', None)
if args.clip:
    kw['ineq_clip'] = True
if args.law:
    kw['ineq_clip'] = args.clip
if args.clip_check is not None:
    kw['clip_check'] = args.clip_check
if args.clip_passes is not None:
    kw['clip_passes'] = args.clip_passes
jw = load_jw(dev); N = jw['q0'].shape[0]
max_sub = int(math.ceil(MAX_LEN / 0.2 / 0.05) * SUB) + 2 * SUB
env = LongPathEnv(LongPathConfig(**dict(kw, n_envs=N, seed=args.seed, dt=0.05 / SUB, sub=SUB, tab_len=GRID, cone_range=(), cone_deg=30.0, tags=tuple(args.tags))))
ag = None
if args.ckpt:
    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=args.hidden or y['ppo']['hidden_dim'], init_log_std=-0.5, squashed_entropy=True).to(dev)
    ag.load_state_dict(torch.load(args.ckpt, map_location=dev)); ag.eval()
obs = env.set_tasks(jw['q0'], jw['pts'], jw['tan'], jw['nrm'], jw['L'], max_steps=max_sub // SUB)
with torch.no_grad():
    for step in range(max_sub // SUB):
        if ag is not None:
            a = ag.actor_mean(obs)
        elif args.law == 'task':
            a = torch.zeros((N, 8), device=dev); a[:, 7] = -1.0
        else:
            # margin law: softmin ascent over all channels and the joint limits, in the null space, full amplitude
            P, qdot_task, m, g, d, act = env._cache
            q_bar = (env.q - env.q_mid) / env.q_half
            m_jl = (1 - q_bar.abs()); g_jl = torch.diag_embed(-torch.sign(q_bar) / env.q_half)
            ms = torch.cat([m_jl, torch.where(act, m, torch.ones_like(m))], 1); gs = torch.cat([g_jl, g * act.unsqueeze(-1).float()], 1)
            w = torch.softmax(-ms / 0.1, dim=1); gsoft = (P @ (w.unsqueeze(-1) * gs).sum(1).unsqueeze(-1)).squeeze(-1)
            dirn = gsoft / gsoft.norm(dim=1, keepdim=True).clamp_min(1e-6)
            rho = torch.full((N,), min(args.k_margin, 1.0), device=dev)
            if args.amp_cap is not None:
                alpha = env._alpha(qdot_task, dirn)
                rho = torch.minimum(rho, args.amp_cap / alpha.clamp_min(1e-6))
            a = torch.cat([dirn / dirn.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), (2 * rho - 1).unsqueeze(1)], 1)
        obs, r, te, tr, info = env.step(a, auto_reset=False)
        if bool((env.done_persistent | env.succ_latch).all()):
            break
stroke = env.stroke.clone(); stroke[env.succ_latch] = env.arc[env.succ_latch]
L = jw['L']; S = (stroke >= L - 1e-6).float().mean() * 100; R = (stroke / L).clamp(max=1)
names = {v: k for k, v in TERM.items()}
label = args.ckpt or f'law {args.law}' + (' + clip' if args.clip else '')
print(f'{label}  tags {args.tags}: S {S:.1f}%  R mean {R.mean() * 100:.1f}%  R p10 {R.quantile(0.1) * 100:.1f}%  stroke mean {stroke.mean():.3f}  terms {dict((names[int(k)], int((env.term == k).sum())) for k in env.term.unique())}')
if not args.tags:
    for k in ('ours', 'nullspace', 'wq'):
        s = torch.as_tensor(jw['rec'][k + '_stroke'], device=dev); Rk = (s / L).clamp(max=1)
        print(f'  recorded {k:10s}: S {(s >= L - 1e-6).float().mean() * 100:.1f}%  R mean {Rk.mean() * 100:.1f}%  R p10 {Rk.quantile(0.1) * 100:.1f}%  stroke mean {s.mean():.3f}')
