"""How often and how much does the clip change the policy's action?  For a checkpoint
(or the progress law) on a few families: fraction of steps where the clip modified
the velocity by more than 5%, mean relative change, and fraction of stopped steps.
    python -m compose.study_override --ckpt ... --config ... --families ...
"""
import argparse, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', default=None); ap.add_argument('--config', required=True)
ap.add_argument('--families', nargs='*', default=['pen_plane_cone_obs', 'pen_plane_cone_obs_wall_band', 'brush_line_cone_obs_wall_band', 'pen_plane_wall_band'])
ap.add_argument('--n', type=int, default=1024); args = ap.parse_args()
dev = 'cuda'; kw = yaml.safe_load(open(args.config))['env']; kw.pop('kind', None)
ag = None
for fam in args.families:
    env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=args.n, seed=4242, families=[fam])))
    if ag is None and args.ckpt:
        ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
        ag.load_state_dict(torch.load(args.ckpt, map_location=dev)); ag.eval()
    env.gen.manual_seed(4242); obs = env.reset()
    changed = []; rel = []; stopped = []; succ = torch.zeros(args.n, dtype=torch.bool, device=dev)
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            P, Ap, A, res, x0, mc, gc, dc = env._cache
            if ag is not None:
                a = ag.actor_mean(obs)
            else:
                p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J); dd = (P @ gphi.unsqueeze(-1)).squeeze(-1)
                a = torch.cat([dd / dd.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((args.n, 1), device=dev)], 1)
            # policy velocity before the clip (same arithmetic as step)
            u = a[:, :7].clamp(-1, 1); xi = u / u.norm(dim=1, keepdim=True).clamp_min(1e-6); rho = 0.5 * (a[:, 7].clamp(-1, 1) + 1)
            v0 = (P @ xi.unsqueeze(-1)).squeeze(-1); v0 = v0 / v0.norm(dim=1, keepdim=True).clamp_min(1e-6) * (rho * env.cfg.qd_max).unsqueeze(1)
            alive = ~env.done_persistent & ~env.succ_latch
            q_old = env.q.clone()
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            v_real = (env.q - q_old) / env.cfg.dt
            d = (v_real - v0).norm(dim=1) / v0.norm(dim=1).clamp_min(1e-6)
            changed.append((d > 0.05)[alive]); rel.append(d[alive].clamp(max=2)); stopped.append((v_real.norm(dim=1) < 0.05 * v0.norm(dim=1).clamp_min(1e-6))[alive])
            succ |= info['success']
            if env.done_persistent.all(): break
    changed = torch.cat(changed).float(); rel = torch.cat(rel); stopped = torch.cat(stopped).float()
    print(f'{fam:36s} success {succ.float().mean():.3f}  steps with clip change >5%: {changed.mean():.3f}  mean relative change {rel.mean():.3f}  stopped steps {stopped.mean():.3f}', flush=True)
