import matplotlib
import torch, yaml, time
from drag.slab_manifold_env import SlabManifoldEnv, SlabManifoldConfig
from drag.eval_manifold import rollout
from drag.ijrr_root import add_ijrr_path; add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent
base = yaml.safe_load(open('drag/config_task1_flip.yaml'))['env']; base.pop('kind')
base.update(start_mode='wp0', n_envs=512, n_bank=512, seed=4242)
ag=None
for m in [8, 10]:
    for K, sep, rs in ((2, 0.15, 40), (16, 0.5, 100)):
        env = SlabManifoldEnv(SlabManifoldConfig(**dict(base, mass_lo=m, mass_hi=m, k_branch=K, branch_sep=sep, ik_restarts=rs)))
        if ag is None:
            ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(env.device)
            ag.load_state_dict(torch.load('drag/runs/task1_flip_mass/agent_best.pt', map_location=env.device)); ag.eval()
        t0=time.time()
        s_c,_,_,_,_ = rollout(env, ag, 'critic')
        any_s = torch.zeros(512, dtype=torch.bool, device=env.device); per_c=[]
        for c in range(env.n_g*K):
            forced = torch.full((512,), c, dtype=torch.long, device=env.device)
            s_f,_,_,_,_ = rollout(env, ag, 'random', forced=forced); any_s |= s_f; per_c.append(float(s_f.float().mean()))
        print(f'{m} kg  K={K} ({env.n_g*K} candidates): critic {float(s_c.float().mean()):.3f}  oracle {float(any_s.float().mean()):.3f}  best single candidate {max(per_c):.3f}  ({time.time()-t0:.0f}s)', flush=True)
