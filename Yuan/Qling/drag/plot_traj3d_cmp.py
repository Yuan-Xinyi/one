"""3-D object-center trajectory overlay for the anticipatory-vs-
reactive comparison episode (same task, unseen terrain #11).
Blue = terrain in action space; red = terrain-blind reactive."""
import matplotlib                                    # noqa: F401
import matplotlib.pyplot as plt
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, '/home/lqin/one/Yuan/Qling')
from drag.drag_env import DragEnvConfig                  # noqa: E402
from drag.bottle_terrain_env import BottleTerrainEnv     # noqa: E402

cfg = yaml.safe_load(open(
    '/home/lqin/one/Yuan/Qling/drag/config_bottle_terrain_v1.yaml'))
kw = {k: v for k, v in cfg['env'].items() if k not in ('kind', 'scenario')}
kw.update(n_envs=1, seed=0, device='cpu', start_mode='wp0',
          terrain_bank='drag/data/bank_eval.npz')
env = BottleTerrainEnv(DragEnvConfig(**kw))


def centers(npz):
    d = np.load(npz)
    q = torch.tensor(d['q'], dtype=torch.float32)
    T = q.shape[0]
    env.grasp_idx = torch.full((T,), 8, dtype=torch.long)
    p, R, _, _ = env._frames(q)
    c, _ = env._center(p, R)
    return c.numpy(), d


cS, dS = centers('drag/runs/cmp_sighted.npz')
cB, dB = centers('drag/runs/cmp_blind.npz')
knots = dS['knots']
axis = dS['goal_R'][:, 2]
gc = dS['goal_p'] + (env.BOTTLE_L / 2) * axis

fig = plt.figure(figsize=(9, 6.5))
ax = fig.add_subplot(111, projection='3d')
# terrain strip (extruded along x over the data range)
xs = np.array([min(cS[:, 0].min(), cB[:, 0].min()) - 0.06,
               max(cS[:, 0].max(), cB[:, 0].max()) + 0.06])
yk = np.linspace(0.30, 0.78, 200)
zk = np.interp(yk, knots[:, 0], knots[:, 1])
X, Y = np.meshgrid(xs, yk)
Z = np.tile(zk[:, None], (1, 2))
ax.plot_surface(X, Y, Z, color='0.82', alpha=0.55, linewidth=0,
                zorder=0)
for k in knots[1:-1]:
    ax.plot(xs, [k[0]] * 2, [k[1]] * 2, color='0.55', lw=0.8,
            zorder=1)
ax.plot(cS[:, 0], cS[:, 1], cS[:, 2], color='tab:blue', lw=2.2,
        zorder=5, label='terrain in action space (success 8.9 s)')
ax.plot(cB[:, 0], cB[:, 1], cB[:, 2], color='tab:red', lw=2.2,
        zorder=5, label='terrain-blind reactive (timeout)')
ax.scatter(*cS[0], color='k', s=45, marker='o', zorder=6)
ax.text(cS[0, 0], cS[0, 1], cS[0, 2] + 0.012, 'start', fontsize=10)
ax.scatter(*gc, color='tab:green', s=90, marker='*', zorder=6)
ax.text(gc[0], gc[1], gc[2] + 0.012, 'goal', fontsize=10)
ax.scatter(*cB[-1], color='tab:red', s=45, marker='x', zorder=6)
ax.text(cB[-1, 0], cB[-1, 1], cB[-1, 2] + 0.012, 'stuck',
        fontsize=10, color='tab:red')
ax.set_xlabel('x [m]')
ax.set_ylabel('y [m]')
ax.set_zlabel('z [m]')
ax.set_box_aspect((xs[1] - xs[0], 0.48, 0.22))
ax.view_init(elev=22, azim=-58)
ax.legend(loc='upper left', fontsize=10)
ax.set_title('Object-center trajectories, same unseen 4-fold task',
             fontsize=11)
plt.tight_layout()
out = 'drag/runs/traj3d_anticipatory_vs_reactive.png'
plt.savefig(out, dpi=180)
print('wrote', out, 'S frames', len(cS), 'B frames', len(cB))
