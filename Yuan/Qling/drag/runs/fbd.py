"""Free-body diagram of the plate at one tilt during lift-off: weight at the centre,
moment-free hand force at the grasp, contact force at the pivot edge (from the env's statics)."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np, torch, yaml, sys
from drag.slab_manifold_env import SlabManifoldEnv, SlabManifoldConfig
theta_deg = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
mass = 2.5
base = yaml.safe_load(open('drag/config_task1_flip.yaml'))['env']; base.pop('kind')
base.update(start_mode='wp0', n_envs=1, n_bank=8, seed=4242, mass_lo=mass, mass_hi=mass)
env = SlabManifoldEnv(SlabManifoldConfig(**base))
HL = float(env.b_meta[0, 6]); hz = env.cfg.bar_hz; z_top = float(env.b_meta[0, 7]); mg = mass * 9.81
y_p = float(env.b_meta[0, 4]) + HL
th = np.radians(theta_deg)
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
rows = []
for ax, g in zip(axs, (2, 4)):
    d = HL - float(env.b_gp[0, g, 1])
    y = y_p - HL * np.cos(th) + hz * np.sin(th)
    task = torch.zeros(1, dtype=torch.long, device=env.device); grasp = torch.full((1,), g, device=env.device)
    yt = torch.tensor([y], device=env.device); pt = torch.tensor([-th], device=env.device)
    with torch.no_grad():
        F, feas, cpts, nrms, nc, Zs, ctr = env._statics(task, grasp, yt, pt, torch.zeros((1, 2), device=env.device))
        g2, _ = env.mf.grasp_world(yt, pt, torch.tensor([HL], device=env.device), env._terr(task),
                                   env.b_gp[task, grasp][:, 1], env.b_gp[task, grasp][:, 2])
    F = F[0].cpu().numpy(); zc = float(Zs[0]); gpt = g2[0].cpu().numpy(); cp = cpts[0, 0].cpu().numpy()
    C = np.array([-F[0], mg - F[1]])          # contact force = -(weight + hand)
    N, T = C[1], C[0]
    # geometry
    c, s = np.cos(-th), np.sin(-th)
    u = np.array([c, s]) * HL; v = np.array([-s, c]) * hz; ctr2 = np.array([y, zc])
    ax.fill_between([-1.0, 0.9], z_top - 0.05, z_top, color='0.85'); ax.plot([-1.0, 0.9], [z_top, z_top], color='0.4')
    ax.add_patch(Polygon(np.array([ctr2 - u - v, ctr2 + u - v, ctr2 + u + v, ctr2 - u + v]), closed=True,
                         facecolor='tab:green', alpha=0.45, edgecolor='darkgreen'))
    sc = 0.35 / mg                              # 0.35 m per weight
    def arrow(p, f, col, lab, dx=0.02, dy=0.0):
        ax.annotate('', xy=(p[0] + f[0] * sc, p[1] + f[1] * sc), xytext=(p[0], p[1]),
                    arrowprops=dict(arrowstyle='-|>', color=col, lw=2.2, mutation_scale=16))
        ax.text(p[0] + f[0] * sc * 1.08 + dx, p[1] + f[1] * sc * 1.08 + dy, lab, color=col, fontsize=10, fontweight='bold')
    arrow(ctr2, np.array([0.0, -mg]), 'k', f'mg = {mg:.1f} N\n(weight, at the centre)', dx=-0.42, dy=0.06)
    arrow(gpt, F, 'tab:red', f'F hand\n{np.linalg.norm(F)/mg:.2f} mg', dy=0.02)
    arrow(cp, np.array([0.0, N]), 'tab:blue', f'N (pivot normal)\n{N/mg:.2f} mg', dx=0.03, dy=0.03)
    if abs(T) > 1e-3:
        arrow(cp, np.array([T, 0.0]), 'tab:purple', f'T (pivot friction) {abs(T)/mg:.2f} mg\nT/N = {abs(T)/N:.2f} = mu: at the cone limit', dx=-0.02, dy=-0.12)
    ax.plot([cp[0]], [cp[1]], 'ko', ms=6); ax.plot([gpt[0]], [gpt[1]], 'ro', ms=5); ax.plot([ctr2[0]], [ctr2[1]], 'ks', ms=4)
    # lever arms (horizontal distances from the pivot)
    ax.annotate('', xy=(ctr2[0], z_top - 0.16), xytext=(cp[0], z_top - 0.16), arrowprops=dict(arrowstyle='<->', color='k', lw=1))
    ax.text((ctr2[0] + cp[0]) / 2, z_top - 0.22, f'weight lever arm {HL*np.cos(th):.2f} m', ha='center', fontsize=9)
    ax.annotate('', xy=(gpt[0], z_top - 0.30), xytext=(cp[0], z_top - 0.30), arrowprops=dict(arrowstyle='<->', color='tab:red', lw=1))
    ax.text((gpt[0] + cp[0]) / 2, z_top - 0.36, f'hand: {d:.2f} m along the plate (horizontal {d*np.cos(th):.2f} m)', ha='center', fontsize=9, color='tab:red')
    Fperp = abs(F @ np.array([-s, c]))
    ax.set_title(f'grasp {d:.2f} m from the pivot, tilt {theta_deg:.0f} deg, {mass:g} kg, mu 0.3\n'
                 f'moment about the pivot: mg x {HL*np.cos(th):.2f} = F_perp x {d:.2f}  ->  F_perp = {Fperp/mg:.2f} mg', fontsize=10)
    ax.set_xlim(-1.05, 0.6); ax.set_ylim(z_top - 0.42, z_top + 0.9); ax.set_aspect('equal'); ax.grid(alpha=0.2)
    ax.set_xlabel('along the table length (m)'); ax.set_ylabel('height (m)')
    rows.append((d, np.linalg.norm(F) / mg, Fperp / mg, F[0] / mg, F[1] / mg, N / mg, T / mg, abs(T) / max(N, 1e-9)))
fig.tight_layout(); fig.savefig(f'drag/runs/trend/fbd_{theta_deg:.0f}deg.png', dpi=130)
print('| grasp d (m) | |F|/mg | F_perp/mg | F_y/mg | F_z/mg | N/mg | T/mg | T/N |')
for r in rows: print('| ' + ' | '.join(f'{x:.2f}' for x in r) + ' |')
