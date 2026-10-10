"""Write the training configs: one specialist per family, a generalist on the
training families, and a generalist on all families."""
import yaml
FAMS = ['pen_plane', 'pen_line', 'pen_line_cone', 'pen_sphere', 'pen_cylinder', 'brush_plane', 'brush_line', 'face_plane']
TRAIN = ['pen_plane', 'pen_line', 'pen_line_cone', 'face_plane']
base = dict(env=dict(device='cuda', kind='compose', n_envs=4096, seed=0, families=FAMS),
            ppo=dict(anneal_lr=True, clip_coef=0.2, clip_vloss=True, ent_coef=0.01, gae_lambda=0.95, gamma=0.99,
                     hidden_dim=512, init_log_std=-0.5, learning_rate=3e-4, max_grad_norm=0.5, n_minibatches=32,
                     n_steps=32, norm_adv=True, normalize_returns=True, squashed_entropy=True, target_kl=0.02,
                     torch_seed=0, total_timesteps=30_000_000, update_epochs=10, vf_coef=0.5),
            train=dict(ckpt_every_n_updates=10, eval_every=2_000_000, eval_n_envs=512, eval_seed=42))
def write(name, fams):
    c = dict(base); c['env'] = dict(base['env'], families=fams)
    yaml.safe_dump(c, open(f'compose/configs/{name}.yaml', 'w'), sort_keys=False)
for f in FAMS:
    write(f'spec_{f}', [f])
write('gen_train4', TRAIN)
write('gen_all8', FAMS)
print('configs written')
