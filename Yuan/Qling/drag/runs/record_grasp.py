"""Record one typical successful episode per grasp position (critic restricted to that grasp)."""
import matplotlib
import sys, numpy as np, torch, yaml
from drag.slab_manifold_env import SlabManifoldEnv, SlabManifoldConfig
from drag.eval_manifold import rollout
from drag.ijrr_root import add_ijrr_path; add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent
mass = float(sys.argv[1]); grasps = [int(g) for g in sys.argv[2:]]
base = yaml.safe_load(open('drag/config_task1_flip.yaml'))['env']; base.pop('kind')
base.update(start_mode='wp0', n_envs=256, n_bank=256, seed=4242, mass_lo=mass, mass_hi=mass)
env = SlabManifoldEnv(SlabManifoldConfig(**base))
ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(env.device)
ag.load_state_dict(torch.load('drag/runs/task1_flip_mass/agent_best.pt', map_location=env.device)); ag.eval()
q0_all = env.b_q0.clone(); HL = float(env.b_meta[0, 6])
for g in grasps:
    env.b_q0 = q0_all.clone(); mask = torch.ones(env.n_g, dtype=torch.bool, device=env.device); mask[g] = False
    env.b_q0[:, mask] = float('nan')
    succ, t_succ, peak, _, traj = rollout(env, ag, 'critic', record=True)
    idx = succ.nonzero().squeeze(1).cpu().numpy()
    n_end = (t_succ / env.cfg.dt).round().long().cpu().numpy()
    disp = np.array([float(traj[n_end[i], i, 7] - traj[0, i, 7]) for i in idx])
    i = int(idx[int(np.argsort(disp)[len(disp) // 2])])          # median net displacement
    tid = int(env.task[i]); T = traj[:min(n_end[i] + 10, traj.shape[0]), i]
    gp = env.b_gp[tid, int(env.grasp[i])].cpu().numpy()
    out = f'drag/runs/trend/grasp{g}_{mass:g}kg'
    np.savez(out + '.npz', q=T[:, :7].cpu().numpy(), y=T[:, 7].cpu().numpy(), z=T[:, 8].cpu().numpy(),
             phi=T[:, 9].cpu().numpy(), x0=float(env.b_meta[tid, 0]), drop=float(env.b_meta[tid, 1]),
             mass=float(env.b_meta[tid, 2]), tau=float(env.b_meta[tid, 3]), HL=HL,
             terr=env._terr(torch.tensor([tid], device=env.device))[0].cpu().numpy(),
             xr=env._xr(torch.tensor([tid], device=env.device))[0].cpu().numpy(),
             hz=float(env.cfg.bar_hz), width=float(env.cfg.plate_w), grasp_kind=env.cfg.grasp, gp=gp,
             jaw=float(2 * env.cfg.bar_hz), peak=float(peak[i]))
    print(f'grasp {g} ({HL - gp[1]:.2f} m from pivot): env {i}, {T.shape[0]} frames, net displacement {disp[np.argsort(disp)[len(disp)//2]]:+.2f} m -> {out}.npz', flush=True)
