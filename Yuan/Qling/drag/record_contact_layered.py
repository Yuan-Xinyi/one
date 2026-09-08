"""Layered contact demo: RL transport (tilted, over folds) + scripted
analytic settle once planar-placed. Records the hardest such episode
that ends fully successful (pos+yaw+settled)."""
import matplotlib  # noqa: F401
import math
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, '/home/lqin/one/Yuan/Qling')
from drag.drag_env import DragEnvConfig                  # noqa: E402
from drag.bottle_contact_env import BottleContactEnv     # noqa: E402
from drag.ijrr_root import add_ijrr_path                 # noqa: E402
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent              # noqa: E402

DEV, N, SEED = 'cuda', 128, 33
cfg = yaml.safe_load(open(
    '/home/lqin/one/Yuan/Qling/drag/config_bottle_contact_4k.yaml'))
kw = {k: v for k, v in cfg['env'].items() if k not in ('kind', 'scenario')}
kw.update(n_envs=N, seed=SEED, device=DEV, start_mode='wp0',
          terrain_bank='drag/data/bank_eval.npz',
          contact_bank='drag/data/contact_eval.npz')
env = BottleContactEnv(DragEnvConfig(**kw))
agent = Agent(env.obs_dim, env.act_dim, hidden_dim=512,
              init_log_std=-0.5, squashed_entropy=True).to(DEV)
agent.load_state_dict(torch.load('drag/runs/contact_v3_60M/agent.pt',
                                 map_location=DEV))
agent.eval()


def vfn(o):
    with torch.no_grad():
        return agent.get_value(o)


env.set_value_fn(vfn)
env.gen.manual_seed(SEED)
obs = env.reset()
qs = [env.q.clone()]
placed_t = torch.full((N,), -1, dtype=torch.long, device=DEV)
settled_t = torch.full((N,), -1, dtype=torch.long, device=DEV)
tilt_peak = torch.zeros(N, device=DEV)
mode_settle = torch.zeros(N, dtype=torch.bool, device=DEV)
with torch.no_grad():
    for t in range(env.cfg.max_steps):
        a = agent.actor_mean(obs)
        # per-step arbitration: RL owns transport/xy/yaw; a pure
        # pitch-down script fires ONLY when planar-placed and tilted
        # (the proven-safe maneuver); full tolerance -> zero action so
        # the static gate can fire. A persistent xy servo limit-cycled
        # (89/98 timeouts at 66 mm) -- RL is simply better at xy.
        p, R, J, _ = env._frames(env.q)
        phi, _ = env._phi_of(R)
        Rg_ = env.g_R[env.grasp_idx]
        R_o = R @ Rg_.transpose(-1, -2)
        p_o = p - (R_o @ env.g_p[env.grasp_idx].unsqueeze(-1)
                   ).squeeze(-1)
        head = torch.atan2(R_o[:, 1, 2], R_o[:, 0, 2])
        e_xy = env.goal_xy - p_o[:, :2]
        e_yaw = (torch.remainder(env.goal_yaw - head + math.pi,
                                 2 * math.pi) - math.pi)
        placed_now = (e_xy.norm(dim=1) < 0.010) \
            & (e_yaw.abs() < math.radians(5))
        # hysteresis: once latched, keep the settle arbitration until
        # the object strays well clear (no per-step ownership flapping
        # around the 10 mm line)
        stay = (e_xy.norm(dim=1) < 0.020) & (e_yaw.abs()
                                             < math.radians(8))
        tilt_hi = phi.abs() > math.radians(5)
        wish = torch.zeros((N, 6), device=DEV)
        wish[:, 3] = -(phi / math.radians(10)).clamp(-1, 1)
        qd = (torch.linalg.pinv(J) @ wish.unsqueeze(-1)).squeeze(-1)
        u = qd / qd.norm(dim=1, keepdim=True).clamp_min(1e-6)
        sca = (phi.abs() / math.radians(8)).clamp(0.10, 0.6)
        a_settle = torch.cat([u, (2 * sca - 1).unsqueeze(1)], dim=1)
        a_zero = torch.zeros_like(a)
        a_zero[:, 6] = -1.0
        mode_settle = (mode_settle & stay) | placed_now
        use_settle = mode_settle & tilt_hi
        use_zero = mode_settle & ~tilt_hi
        a = torch.where(use_settle.unsqueeze(1), a_settle, a)
        a = torch.where(use_zero.unsqueeze(1), a_zero, a)
        alive = ~env.done_persistent
        obs, r, term, trunc, info = env.step(a, auto_reset=False)
        if t == 0:
            death_mode = torch.zeros(N, dtype=torch.long, device=DEV)
        for c_, k_ in ((1, 'died_jl'), (2, 'died_coll'), (3, 'died_ws'),
                       (4, 'died_drift')):
            death_mode[info[k_] & alive & (death_mode == 0)] = c_
        qs.append(env.q.clone())
        p, R, _, _ = env._frames(env.q)
        phi, _ = env._phi_of(R)
        tilt_peak = torch.maximum(tilt_peak, phi.abs())
        newly_pl = info['d_goal'] <= env.cfg.goal_eps
        yaw_ok = info['yaw_err'].abs() <= env.yaw_tol
        just = newly_pl & yaw_ok & alive & (placed_t < 0)
        placed_t[just] = t
        mode_settle |= just
        newly_succ = info['success'] & alive & (settled_t < 0)
        settled_t[newly_succ] = t
        if env.done_persistent.all():
            break
qs = torch.stack(qs).cpu()
done_ok = settled_t >= 0
print(f'layered success {float(done_ok.float().mean()):.3f} '
      f'({int(done_ok.sum())}/{N}); placed-only '
      f'{int(((placed_t >= 0) & ~done_ok).sum())}')
stuck = (placed_t >= 0) & ~done_ok
if stuck.any():
    p, R, _, _ = env._frames(env.q)
    phi, _ = env._phi_of(R)
    Rg_ = env.g_R[env.grasp_idx]
    R_o = R @ Rg_.transpose(-1, -2)
    p_o = p - (R_o @ env.g_p[env.grasp_idx].unsqueeze(-1)).squeeze(-1)
    head = torch.atan2(R_o[:, 1, 2], R_o[:, 0, 2])
    d = (env.goal_xy - p_o[:, :2]).norm(dim=1)
    ye = (torch.remainder(env.goal_yaw - head + math.pi, 2 * math.pi)
          - math.pi).abs()
    qdf = (env.qdot / env.qd_limit).norm(dim=1)
    dead = env.done_persistent[stuck]
    print(f'stuck final: died {int(dead.sum())}/{int(stuck.sum())}  '
          f'phi med {math.degrees(float(phi[stuck].abs().median())):.1f} '
          f'dpos med {float(d[stuck].median())*1000:.1f}mm  '
          f'yaw med {math.degrees(float(ye[stuck].median())):.1f}deg  '
          f'qd med {float(qdf[stuck].median()):.3f}')
    dm = death_mode[stuck]
    print(f'stuck death modes: jl {int((dm==1).sum())} coll '
          f'{int((dm==2).sum())} ws {int((dm==3).sum())} drift '
          f'{int((dm==4).sum())} none {int((dm==0).sum())}')
score = tilt_peak.clone()
score[~done_ok] = -1
order = score.argsort(descending=True)
for rank in range(2):
    I = int(order[rank])
    tid = int(env.terrain_id[I])
    n = int(env.bank_n_knots[tid])
    knots = np.stack([env.bank_knots_y[tid][:n],
                      env.bank_knots_z[tid][:n]], axis=1)
    gyaw, gphi = env.goal_yaw[I:I+1], env.goal_phi[I:I+1]
    Rg = env._pose_R(gyaw, gphi)[0].cpu()
    axis = Rg[:, 2]
    ox, oy = float(env.goal_xy[I, 0]), float(env.goal_xy[I, 1])
    cy = oy + (env.BOTTLE_L / 2) * float(axis[1])
    dz, _, _, _ = env._fields(torch.tensor([cy], device=DEV),
                              gyaw.to(DEV),
                              rows=torch.tensor([I], device=DEV))
    oz = env._zc_flat + float(dz[0]) - (env.BOTTLE_L / 2) * float(axis[2])
    cut = min(int(settled_t[I]) + 40, qs.shape[0] - 1)
    np.savez(f'drag/runs/contact_demo_{rank}.npz',
             q=qs[:cut+1, I].numpy(), theta_deg=45.0,
             g_p=env.g_p[int(env.grasp_idx[I])].cpu().numpy(),
             g_R=env.g_R[int(env.grasp_idx[I])].cpu().numpy(),
             jaw=0.038, goal_p=np.array([ox, oy, oz]),
             goal_R=Rg.numpy(), knots=knots)
    print(f'  demo{rank}: env {I} terrain #{tid} peak tilt '
          f'{math.degrees(float(tilt_peak[I])):.0f}deg  placed@'
          f'{float(placed_t[I])/20:.1f}s settled@'
          f'{float(settled_t[I])/20:.1f}s')
