"""Causal probes for the loose-to-tight failure on one test family.  The executed command is
(direction, speed fraction rho).  Variants, all through the same projection:
  A            policy A as is
  A.dir+B.rho  direction from A, speed from B
  B.dir+A.rho  direction from B, speed from A
  A.dir, rho=1 A's direction at full speed
  A.prog       only the component of A's projected direction along the projected progress gradient (A's rho)
  A.rest       only the remainder of A's projected direction (orthogonal to progress), A's rho
    python -m compose.transfer_swap --a spec_pen_plane --b spec_brush_line --family brush_line
"""
import argparse, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument('--a', default='spec_pen_plane'); ap.add_argument('--b', default='spec_brush_line'); ap.add_argument('--family', default='brush_line'); ap.add_argument('--n', type=int, default=1024)
args = ap.parse_args(); dev = 'cuda'
kw = yaml.safe_load(open(f'compose/configs/{args.a}.yaml'))['env']; kw.pop('kind', None)


def load(name, env):
    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
    ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev)); return ag.eval()


def unit(v): return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


print(f'test family {args.family}; A = {args.a}, B = {args.b}')
for mode in ('A', 'B', 'A.dir+B.rho', 'B.dir+A.rho', 'A.dir,rho=1', 'A.prog', 'A.rest', 'B.prog', 'B.rest'):
    env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=args.n, seed=4242, families=[args.family]))); A = load(args.a, env); Bp = load(args.b, env)
    env.gen.manual_seed(4242); obs = env.reset(); jl = 0
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            aa = A.actor_mean(obs); ab = Bp.actor_mean(obs); P = env._cache[0]
            p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J); pg = unit((P @ gphi.unsqueeze(-1)).squeeze(-1))
            src = ab if mode.startswith('B') else aa; oth = aa if mode.startswith('B') else ab
            d = unit((P @ src[:, :7].unsqueeze(-1)).squeeze(-1)); rho = src[:, 7:8]
            if '+' in mode: rho = oth[:, 7:8]
            if 'rho=1' in mode: rho = torch.ones_like(rho)
            if mode.endswith('.prog'): d = (d * pg).sum(-1, keepdim=True) * pg
            if mode.endswith('.rest'): d = d - (d * pg).sum(-1, keepdim=True) * pg
            # the env renormalises the direction; scale rho so that the executed speed is |d| * rho for the partial modes
            if mode.endswith('.prog') or mode.endswith('.rest'):
                frac = d.norm(dim=1, keepdim=True).clamp(max=1.0); rho = (0.5 * (rho + 1) * frac) * 2 - 1
            a = torch.cat([d / d.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) * torch.sign((d * d).sum(-1, keepdim=True).clamp_min(1e-12)), rho], 1)
            obs, r, term, trunc, info = env.step(a, auto_reset=False); jl += int(info['died_jl'].sum())
            if env.done_persistent.all(): break
    prog = info['progress'].clamp(max=1.0)
    print(f'  {mode:14s} success {env.succ_latch.float().mean():.3f}  jl deaths {jl / args.n:.3f}  mean progress {prog.mean():.3f}', flush=True)
