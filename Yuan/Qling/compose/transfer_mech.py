"""Why does a policy trained on a loose constraint fail on a tight one?  For every (training tag, test family) pair
of one seed: along the rollouts measure
  keep      |P u| / |u|       how much of the raw policy output survives the projection onto the test null space
  align     cos(P u, P grad Phi)   whether the surviving direction still points along the task progress
  jl_push   cos(P u, P grad m_jl) for the joint closest to its limit, when that margin is below 0.2 (does it move away?)
and the outcome (success, joint-limit deaths, timeouts).
    python -m compose.transfer_mech --diff std --seed 0 --families brush_line face_plane pen_line pen_plane
"""
import argparse, numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument('--diff', default='std'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--n', type=int, default=1024)
ap.add_argument('--name_fmt', default='tr_{diff}_{tag}_s{seed}'); ap.add_argument('--families', nargs='*', default=['brush_line', 'face_plane', 'pen_line', 'pen_plane']); ap.add_argument('--tags', nargs='*', default=['pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line', 'gen3'])
args = ap.parse_args(); dev = 'cuda'


def unit(v): return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


print('| test family | trained on | success | jl deaths | keep | align | jl_push | rho |'); print('|---|---|---|---|---|---|---|---|')
for fam in args.families:
    for tag in args.tags:
        name = args.name_fmt.format(diff=args.diff, tag=tag, seed=args.seed); kw = yaml.safe_load(open(f'compose/configs/{name}.yaml'))['env']; kw.pop('kind', None)
        env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=args.n, seed=4242, families=[fam])))
        ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
        ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev)); ag.eval()
        env.gen.manual_seed(4242); obs = env.reset(); keep = []; align = []; push = []; rho = []; jl = 0
        with torch.no_grad():
            for t in range(env.cfg.max_steps):
                a = ag.actor_mean(obs); P = env._cache[0]; alive = ~env.done_persistent & ~env.succ_latch
                u = a[:, :7]; pu = (P @ u.unsqueeze(-1)).squeeze(-1)
                p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J); pg = (P @ gphi.unsqueeze(-1)).squeeze(-1)
                qb = 2 * (env.q - env.lo) / (env.hi - env.lo) - 1; mj = 1 - qb.abs(); k = mj.argmin(1); near = mj.min(1).values < 0.2
                gj = torch.zeros_like(u); gj[torch.arange(args.n), k] = -torch.sign(qb[torch.arange(args.n), k]); pgj = (P @ gj.unsqueeze(-1)).squeeze(-1)
                keep.append((pu.norm(dim=1) / u.norm(dim=1).clamp_min(1e-9))[alive]); align.append((unit(pu) * unit(pg)).sum(-1)[alive])
                push.append((unit(pu) * unit(pgj)).sum(-1)[alive & near]); rho.append((0.5 * (a[:, 7] + 1))[alive])
                obs, r, term, trunc, info = env.step(a, auto_reset=False); jl += int(info['died_jl'].sum())
                if env.done_persistent.all(): break
        c = lambda x: float(torch.cat(x).mean()) if sum(len(v) for v in x) else float('nan')
        print(f'| {fam} | {tag} | {env.succ_latch.float().mean():.3f} | {jl / args.n:.3f} | {c(keep):.2f} | {c(align):.2f} | {c(push):.2f} | {c(rho):.2f} |', flush=True)
