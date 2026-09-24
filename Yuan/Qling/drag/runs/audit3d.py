"""Audit a 3-D flip policy against the real xArm7 constraints on held-out
tasks: joint ranges from the UFACTORY spec page, joint speed, torque ratio,
plate-arm proximity (capsule model of the env) and per-step plate motion
(falls). Reports counts among successful episodes.

    python -m drag.runs.audit3d --config drag/config_task1_flip3d_s5.yaml --ckpt models/task1_flip3d_s5_final.pt --n 512
"""
import argparse, math
import matplotlib  # noqa
import torch, yaml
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
# UFACTORY xArm 7 spec page: J1 +-360, J2 -117..116, J3 +-360, J4 -6..225, J5 +-360, J6 +-360, J7 +-360; max joint speed 180 deg/s
real_lo = torch.tensor([-360, -117, -360, -6, -360, -360, -360.], device=dev).deg2rad()
real_hi = torch.tensor([360, 116, 360, 225, 360, 360, 360.], device=dev).deg2rad()
viol = torch.zeros(B, 7, dtype=torch.bool, device=dev); qd_peak = torch.zeros(B, 7, device=dev)
ratio_peak = torch.zeros(B, 7, device=dev); succ = torch.zeros(B, dtype=torch.bool, device=dev)
mind = torch.full((B,), 9.0, device=dev); rot_peak = torch.zeros(B, device=dev); excess_peak = torch.zeros(B, device=dev)
q_prev = env.q.clone(); R_prev = env.pR.clone()
ts = torch.linspace(0, 1, 6, device=dev).view(1, -1, 1)
with torch.no_grad():
    for t in range(env.cfg.max_steps):
        a = ag.actor_mean(obs); obs, r, term, trunc, info = env.step(a, auto_reset=False)
        act = (~env.done_persistent | info['success']) & ~env.succ_latch
        q = env.q
        viol |= ((q < real_lo) | (q > real_hi)) & act.unsqueeze(1)
        qd_peak = torch.maximum(qd_peak, ((q - q_prev).abs() / env.cfg.dt) * act.unsqueeze(1).float())
        ratio_peak = torch.maximum(ratio_peak, env.ratio * act.unsqueeze(1).float())
        dR = env.pR @ R_prev.transpose(-1, -2)
        ang = torch.acos(((dR[:, 0, 0] + dR[:, 1, 1] + dR[:, 2, 2] - 1) / 2).clamp(-1, 1))
        _, Rh1, _, _ = env._fk(q); _, Rh0, _, _ = env._fk(q_prev); dRh = Rh1 @ Rh0.transpose(-1, -2)
        angh = torch.acos(((dRh[:, 0, 0] + dRh[:, 1, 1] + dRh[:, 2, 2] - 1) / 2).clamp(-1, 1))
        rot_peak = torch.maximum(rot_peak, ang * act.float()); excess_peak = torch.maximum(excess_peak, (ang - angh) * act.float())
        # plate-arm proximity with the env's capsule model (surface-to-surface distance)
        T = env.kin.link_transforms(q); dmin = torch.full((B,), 9.0, device=dev)
        for a_, b_, ext, rad in env.capsules:
            pa = torch.tensor([0, 0, -0.46], device=dev).expand(B, 3) if a_ < 0 else T[:, a_, :3, 3]
            pb = T[:, b_, :3, 3] + ext * T[:, b_, :3, 2]
            pts = pa.unsqueeze(1) + ts * (pb - pa).unsqueeze(1)
            loc = torch.einsum('bji,bkj->bki', env.pR, pts - env.pc.unsqueeze(1))
            d = (loc.abs() - env.h.view(1, 1, 3)).clamp_min(0).norm(dim=-1) - rad
            dmin = torch.minimum(dmin, d.amin(1))
        mind = torch.where(act, torch.minimum(mind, dmin), mind)
        succ |= info['success']; q_prev = q.clone(); R_prev = env.pR.clone()
        if env.done_persistent.all():
            break
names = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'J7']; ns = int(succ.sum())
print(f'{args.ckpt}: success {float(succ.float().mean()):.3f} (n={B})')
print('successful episodes leaving the REAL joint range:', {n: int((viol[:, i] & succ).sum()) for i, n in enumerate(names)})
print('peak joint speed deg/s (median / max over episodes):', {n: (round(math.degrees(float(qd_peak[:, i].median()))), round(math.degrees(float(qd_peak[:, i].max())))) for i, n in enumerate(names)}, ' real limit 180')
print('peak torque ratio of budget (median / max):', {n: (round(float(ratio_peak[:, i].median()), 2), round(float(ratio_peak[:, i].max()), 2)) for i, n in enumerate(names)})
print(f'plate-arm surface gap (cm): median {100 * float(mind.median()):.1f}, min {100 * float(mind.min()):.1f}; successes with gap < 1 cm: {int(((mind < 0.01) & succ).sum())}/{ns}, < 0: {int(((mind < 0) & succ).sum())}')
print(f'per-step plate rotation (deg): max over successes {math.degrees(float(rot_peak[succ].max())):.1f}; plate-minus-wrist excess max {math.degrees(float(excess_peak[succ].max())):.1f}; successes with a step > 15 deg: {int(((rot_peak > math.radians(15)) & succ).sum())}, with excess > 8 deg: {int(((excess_peak > math.radians(8)) & succ).sum())}')
