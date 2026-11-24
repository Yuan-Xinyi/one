"""Configs of the overnight campaign of 11-25 (python -m compose.make_configs_night):
  rb_<robot>_<level>_<family|gen3>_s<seed>        proposed interface on the Cobotta and the Luna (compose/robots.py)
  rbatacom_<robot>_<level>_gen3_s<seed>           ATACOM mapping on the same robots
  rbe2e_<robot>_<level>_gen3_tol20_s<seed>        end-to-end joint velocities on the same robots
  rawpg_<level>_gen3_s<seed>                      xArm7, the unprojected progress gradient in the observation
  snap_<level>_pen_plane_s<seed>                  xArm7 pen-plane specialist with a copy of the policy at every evaluation
                                                  (hard: 1.6e8 steps, standard: 4e7), for transfer against training time
  tau_<value>_s1                                  inequality generalist (h3_soft) with another soft-minimum temperature
  rblayer_<robot>_<level>_gen3_s<seed>            proposed interface trained behind the joint-limit correction layer (the
                                                  executed velocity is corrected, the observation is unchanged)
Lists of names per machine and priority are written to compose/configs/night_*.txt.
"""
import yaml
from compose.robots import env_kwargs

GEN = ['pen_plane', 'pen_line', 'face_plane']
ppo = dict(anneal_lr=True, clip_coef=0.2, clip_vloss=True, ent_coef=0.01, gae_lambda=0.95, gamma=0.99, hidden_dim=512, init_log_std=-0.5,
           learning_rate=3e-4, max_grad_norm=0.5, n_minibatches=32, n_steps=32, norm_adv=True, normalize_returns=True, squashed_entropy=True,
           target_kl=0.02, total_timesteps=40_000_000, update_epochs=10, vf_coef=0.5)
train = dict(ckpt_every_n_updates=10, eval_every=4_000_000, eval_n_envs=512, eval_seed=42)


def write(name, env, steps=40_000_000, tr=train):
    c = dict(env=dict(dict(device='cuda', kind='compose', n_envs=4096), **env), ppo=dict(ppo, torch_seed=env['seed'], total_timesteps=steps), train=tr)
    yaml.safe_dump(c, open(f'compose/configs/{name}.yaml', 'w'), sort_keys=False); return name


lists = {}
for rob in ('cobotta', 'luna'):
    for pri, tags in (('a', ['gen3', 'brush_line']), ('b', ['pen_plane']), ('c', ['pen_line', 'brush_plane', 'face_plane'])):
        lists[f'{rob}_{pri}'] = [write(f'rb_{rob}_{lv}_{tag}_s{s}', dict(seed=s, families=GEN if tag == 'gen3' else [tag], **env_kwargs(rob, lv)))
                                 for tag in tags for lv in ('hard', 'std') for s in (0, 1, 2)]
    lists[f'{rob}_base'] = [write(f'rbatacom_{rob}_{lv}_gen3_s{s}', dict(seed=s, families=GEN, interface='atacom', atacom_newton=True, **env_kwargs(rob, lv))) for lv in ('hard', 'std') for s in (0, 1, 2)] \
        + [write(f'rbe2e_{rob}_{lv}_gen3_tol20_s{s}', dict(seed=s, families=GEN, interface='e2e', obs_projector=False, obs_rows_all=True, drift_tol=0.02, **env_kwargs(rob, lv))) for lv in ('hard', 'std') for s in (0, 1, 2)]
lists['rawpg'] = [write(f'rawpg_{lv}_gen3_s{s}', dict(seed=s, families=GEN, obs_pg_raw=True, **env_kwargs('xarm7', lv))) for lv in ('hard', 'std') for s in (0, 1, 2)]
lists['snap_hard'] = [write(f'snap_hard_pen_plane_s{s}', dict(seed=s, families=['pen_plane'], **env_kwargs('xarm7', 'hard')), steps=160_000_000) for s in (0, 1, 2)]
lists['snap_std'] = [write(f'snap_std_pen_plane_s{s}', dict(seed=s, families=['pen_plane'], **env_kwargs('xarm7', 'std')), tr=dict(train, eval_every=2_000_000)) for s in (0, 1, 2)]
CLIP = dict(ineq_clip=True, clip_k=8, clip_margin=0.1, clip_jl=True, clip_check=3, clip_passes=4)
for rob in ('xarm7', 'cobotta', 'luna'):
    lists[f'layer_{rob}'] = [write(f'rblayer_{rob}_{lv}_gen3_s{s}', dict(seed=s, families=GEN, **CLIP, **env_kwargs(rob, lv))) for lv in ('hard', 'std') for s in (0, 1, 2)]
h3 = yaml.safe_load(open('compose/configs/h3_soft_s1.yaml'))
lists['tau'] = []
for tau in (0.02, 0.1, 0.2):
    c = dict(h3, env=dict(h3['env'], ineq_tau=tau)); name = f'tau_{tau}_s1'
    yaml.safe_dump(c, open(f'compose/configs/{name}.yaml', 'w'), sort_keys=False); lists['tau'].append(name)
for k, v in lists.items():
    open(f'compose/configs/night_{k}.txt', 'w').write('\n'.join(v) + '\n'); print(k, len(v))
