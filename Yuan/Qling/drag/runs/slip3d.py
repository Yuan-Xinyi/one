"""Residual grasp motion of a 3-D flip policy on held-out tasks: per-episode
total rotation of the plate relative to the wrist (hinge / roll / yaw) and
the per-step maximum, among successful episodes.

    python -m drag.runs.slip3d --config drag/config_task1_flip3d_s6b.yaml --ckpt models/task1_flip3d_s6b_final.pt --n 512
"""
import argparse, math
import matplotlib  # noqa
import torch, yaml
from drag import plate3d as P
from drag.plate3d_env import Plate3DEnv, Plate3DConfig
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--config', required=True); ap.add_argument('--ckpt', required=True)
ap.add_argument('--n', type=int, default=512); ap.add_argument('--tasks-seed', type=int, default=4646)
args = ap.parse_args()
kw = yaml.safe_load(open(args.config))['env']; kw.pop('kind', None); kw['start_mode'] = 'wp0'
kw.update(n_envs=args.n, n_bank=args.n, seed=args.tasks_seed)
env = Plate3DEnv(Plate3DConfig(**kw)); dev = env.device; B = args.n
ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
ag.load_state_dict(torch.load(args.ckpt, map_location=dev)); ag.eval()
env.set_value_fn(lambda o: ag.get_value(o)); env.gen.manual_seed(args.tasks_seed)
with torch.no_grad():
    obs = env.reset()
tot = torch.zeros(B, 3, device=dev); pk = torch.zeros(B, device=dev); succ = torch.zeros(B, dtype=torch.bool, device=dev)
Q_prev = env.pQ.clone()
with torch.no_grad():
    for t in range(env.cfg.max_steps):
        a = ag.actor_mean(obs); obs, r, term, trunc, info = env.step(a, auto_reset=False)
        act = (~env.done_persistent | info['success']) & ~env.succ_latch
        th = P._log_so3(Q_prev.transpose(-1, -2) @ env.pQ).abs() * act.unsqueeze(1).float()
        tot += th; pk = torch.maximum(pk, th.norm(dim=1))
        succ |= info['success']; Q_prev = env.pQ.clone()
        if env.done_persistent.all():
            break
d = tot[succ].rad2deg(); print(f'success {float(succ.float().mean()):.3f} (n={B})')
print('total grasp motion per successful episode (deg) median / 90pct: hinge %.0f / %.0f, roll %.0f / %.0f, yaw %.0f / %.0f' % (
    float(d[:, 0].median()), float(d[:, 0].quantile(0.9)), float(d[:, 1].median()), float(d[:, 1].quantile(0.9)), float(d[:, 2].median()), float(d[:, 2].quantile(0.9))))
print('per-step grasp motion max (deg): median %.2f, max %.2f' % (float(pk[succ].rad2deg().median()), float(pk[succ].rad2deg().max())))
