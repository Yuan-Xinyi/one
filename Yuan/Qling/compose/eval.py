"""Per-family held-out evaluation of a compose policy (or the analytic
margin-law baseline): success rate, mean progress ratio, deaths.

    python -m compose.eval --ckpt compose/runs/gen_train4/agent_final.pt [--families ...] [--n 2048]
    python -m compose.eval --baseline margin            # analytic: progress direction + margin ascent, no learning
"""
import argparse, math
import torch, yaml
from compose.env import ComposeEnv, ComposeConfig, FAMILIES
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default=None)
ap.add_argument('--config', default=None, help='config of the checkpoint (obs layout); default compose/configs/gen_all8.yaml')
ap.add_argument('--baseline', default=None, choices=[None, 'margin', 'progress'])
ap.add_argument('--families', nargs='*', default=list(FAMILIES))
ap.add_argument('--n', type=int, default=2048)
ap.add_argument('--seed', type=int, default=4242)
ap.add_argument('--k_margin', type=float, default=1.0)
ap.add_argument('--lookahead', type=float, default=0.0, help='margin law: use m + lookahead * external drift [s]')
ap.add_argument('--clip', action='store_true', help='environment-side barrier clip (ineq_clip) at deployment')
ap.add_argument('--ineq_obs', default=None, help='override the inequality representation of the env (baselines)')
ap.add_argument('--noise', type=float, default=0.0, help='analytic law: add a piecewise-constant random null-space direction of this relative size (oracle diversity)')
ap.add_argument('--noise_seed', type=int, default=0); ap.add_argument('--noise_hold', type=int, default=20)
ap.add_argument('--save', default=None, help='save per-task success arrays (one per family) to this npz')
ap.add_argument('--obs_zero', nargs=2, type=int, default=None, help='negative control: zero the observation slice [a, b) before the policy')
args = ap.parse_args()
dev = 'cuda'
cfg_path = args.config or 'compose/configs/gen_all8.yaml'
kw = yaml.safe_load(open(cfg_path))['env']; kw.pop('kind', None)
ag = None
rows = []
saved = {}
for fam in args.families:
    kw2 = dict(kw, n_envs=args.n, seed=args.seed, families=[fam])
    if args.clip:
        kw2['ineq_clip'] = True
    if args.ineq_obs:
        kw2['ineq_obs'] = args.ineq_obs
    env = ComposeEnv(ComposeConfig(**kw2))
    if ag is None and args.ckpt:
        ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
        ag.load_state_dict(torch.load(args.ckpt, map_location=dev)); ag.eval()
    env.gen.manual_seed(args.seed)
    obs = env.reset()
    ngen = torch.Generator(device=dev); ngen.manual_seed(1000 + args.noise_seed)
    deaths = dict(jl=0, drift=0, cone=0, collision=0, tol=0); succ = torch.zeros(args.n, dtype=torch.bool, device=dev)
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            if ag is not None:
                if args.obs_zero:
                    obs = obs.clone(); obs[:, args.obs_zero[0]:args.obs_zero[1]] = 0.0
                a = ag.actor_mean(obs)
            else:
                # analytic law in the null space: unit progress direction (+ margin ascent), full speed
                P, Ap, A, res, x0 = env._cache[:5]
                p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J)
                d = (P @ gphi.unsqueeze(-1)).squeeze(-1)
                if args.baseline == 'margin':
                    q_bar = 2 * (env.q - env.lo) / (env.hi - env.lo) - 1
                    m_jl = 1 - q_bar.abs(); g_jl = torch.diag_embed(-torch.sign(q_bar) * 2 / (env.hi - env.lo))
                    mr, gmr, dr, ract = env._channels(p, R, J)
                    tau = 0.1
                    mr_eff = mr + args.lookahead * dr
                    ms = torch.cat([m_jl, torch.where(ract, mr_eff, torch.ones_like(mr))], 1)
                    gs = torch.cat([g_jl, torch.where(ract.unsqueeze(-1), gmr, torch.zeros_like(gmr))], 1)
                    w = torch.softmax(-ms / tau, dim=1)
                    g_soft = (w.unsqueeze(-1) * gs).sum(1)
                    g_soft = (P @ g_soft.unsqueeze(-1)).squeeze(-1)
                    d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-6) + args.k_margin * g_soft / g_soft.norm(dim=1, keepdim=True).clamp_min(1e-6)
                if args.noise > 0:
                    if t % args.noise_hold == 0:
                        zn = torch.randn((args.n, 7), device=dev, generator=ngen)
                    zp = (P @ zn.unsqueeze(-1)).squeeze(-1)
                    d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-6) + args.noise * zp / zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
                a = torch.cat([d / d.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((args.n, 1), device=dev)], 1)
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            succ |= info['success']
            deaths['jl'] += int(info['died_jl'].sum()); deaths['drift'] += int(info['died_drift'].sum()); deaths['cone'] += int(info['died_ws'].sum()); deaths['collision'] += int(info['died_coll'].sum()); deaths['tol'] += int(info['died_tol'].sum())
            if env.done_persistent.all():
                break
    prog = info['progress'].clamp(max=1.0)
    rows.append((fam, float(succ.float().mean()), float(prog.mean()), float(prog.median()), deaths))
    saved[fam] = succ.cpu().numpy(); saved[fam + '/progress'] = prog.cpu().numpy()
    print(f'{fam:14s} success {rows[-1][1]:.3f}  progress mean {rows[-1][2]:.3f} median {rows[-1][3]:.3f}  deaths {deaths}', flush=True)
print('MEAN success %.3f progress %.3f' % (sum(r[1] for r in rows) / len(rows), sum(r[2] for r in rows) / len(rows)))
if args.save:
    import numpy as np
    np.savez_compressed(args.save, **saved); print('saved', args.save)
