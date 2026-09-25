"""Checkpoint autopsy for the 3-D flip: roll the policy out from the true
start (critic-selected candidate) on held-out tasks and tally success,
the cause of the first death, the largest flip / normal angle reached
and the hand moment used.

    python -m drag.runs.autopsy3d --config drag/config_task1_flip3d_h4.yaml --ckpt drag/runs/task1_flip3d_h4/agent.pt
"""
import argparse, math
import matplotlib  # noqa
import torch, yaml
from drag.plate3d_env import Plate3DEnv, Plate3DConfig
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--config', required=True)
ap.add_argument('--ckpt', required=True)
ap.add_argument('--n', type=int, default=512)
ap.add_argument('--tasks-seed', type=int, default=4242)
ap.add_argument('--mid', action='store_true', help='start from the exploring-start pool instead of the flat start')
args = ap.parse_args()
kw = yaml.safe_load(open(args.config))['env']; kw.pop('kind', None)
kw['start_mode'] = 'mixed' if args.mid else 'wp0'
if args.mid:
    kw['p_mid'] = 1.0
kw.update(n_envs=args.n, n_bank=args.n, seed=args.tasks_seed)
env = Plate3DEnv(Plate3DConfig(**kw))
ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(env.device)
ag.load_state_dict(torch.load(args.ckpt, map_location=env.device)); ag.eval()
env.set_value_fn(lambda o: ag.get_value(o))
env.gen.manual_seed(int(env.cfg.seed))
with torch.no_grad():
    obs = env.reset()
B = args.n; dev = env.device
succ = torch.zeros(B, dtype=torch.bool, device=dev)
cause = torch.full((B,), -1, dtype=torch.long, device=dev)
names = ['contact', 'statics', 'torque', 'joint limit', 'collision', 'fall', 'grasp slip']
max_flip = torch.zeros(B, device=dev); max_norm = torch.zeros(B, device=dev); max_m = torch.zeros(B, device=dev)
t_die = torch.full((B,), -1, dtype=torch.long, device=dev)
with torch.no_grad():
    for t in range(env.cfg.max_steps):
        a = ag.actor_mean(obs)
        obs, r, term, trunc, info = env.step(a, auto_reset=False)
        alive = ~env.done_persistent | info['success']
        max_flip = torch.maximum(max_flip, env._flip_angle(env.pR))
        max_norm = torch.maximum(max_norm, torch.acos(env.pR[:, 2, 2].clamp(-1, 1)))
        max_m = torch.maximum(max_m, env.m_h.norm(dim=1))
        succ |= info['success']
        new = (cause < 0) & env.done_persistent & ~succ
        for k, key in enumerate(['died_contact', 'died_feas', 'died_torque', 'died_jl', 'died_coll', 'died_snap', 'died_slip']):
            hit = new & info.get(key, torch.zeros_like(new)).bool() & (cause < 0)
            cause[hit] = k
        t_die[new] = t
        if env.done_persistent.all():
            break
print(f'{args.ckpt}: success {float(succ.float().mean()):.3f} (n={B})')
print('first death:', {names[k]: int((cause == k).sum()) for k in range(7)}, ' alive/other:', int((cause < 0).sum()))
print(f'max flip: mean {math.degrees(float(max_flip.mean())):.1f} deg, 90th pct {math.degrees(float(max_flip.quantile(0.9))):.1f}, max {math.degrees(float(max_flip.max())):.1f}')
print(f'max normal angle: mean {math.degrees(float(max_norm.mean())):.1f} deg, max {math.degrees(float(max_norm.max())):.1f}')
print(f'hand moment used: mean of per-episode max {float(max_m.mean()):.2f} N m, max {float(max_m.max()):.2f}')
print(f'death step: median {float(t_die[t_die >= 0].float().median()) if (t_die >= 0).any() else float("nan"):.0f}')
