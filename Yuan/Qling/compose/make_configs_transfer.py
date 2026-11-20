"""Configs of the transfer-order study (equality constraints only, the policy handles joint limits itself):
five specialists (1, 2, 2, 3, 4 constraint rows) and one generalist, two difficulty levels, three seeds.
    python -m compose.make_configs_transfer
Names: tr_<std|hard>_<family|gen3>_s<seed>
"""
import yaml
SPEC = ['pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line']          # rows 1, 2, 2, 3, 4
GEN = ['pen_plane', 'pen_line', 'face_plane']
DIFF = dict(std={}, hard=dict(L0=0.8, max_steps=300, jl_start_margin=0.05))
ppo = dict(anneal_lr=True, clip_coef=0.2, clip_vloss=True, ent_coef=0.01, gae_lambda=0.95, gamma=0.99, hidden_dim=512, init_log_std=-0.5,
           learning_rate=3e-4, max_grad_norm=0.5, n_minibatches=32, n_steps=32, norm_adv=True, normalize_returns=True, squashed_entropy=True,
           target_kl=0.02, total_timesteps=40_000_000, update_epochs=10, vf_coef=0.5)
names = []
for diff, kw in DIFF.items():
    for seed in (0, 1, 2):
        for tag, fams in [(f, [f]) for f in SPEC] + [('gen3', GEN)]:
            name = f'tr_{diff}_{tag}_s{seed}'
            c = dict(env=dict(device='cuda', kind='compose', n_envs=4096, seed=seed, families=fams, **kw), ppo=dict(ppo, torch_seed=seed),
                     train=dict(ckpt_every_n_updates=10, eval_every=4_000_000, eval_n_envs=512, eval_seed=42))
            yaml.safe_dump(c, open(f'compose/configs/{name}.yaml', 'w'), sort_keys=False); names.append(name)
    # oracle configs for the diagnostic correction layer (evaluation only)
    c = dict(env=dict(device='cuda', kind='compose', n_envs=4096, seed=0, families=SPEC, ineq_obs='topk', obs_drift=True, ineq_clip=True, clip_k=8, clip_margin=0.1,
                      clip_jl=True, clip_check=3, clip_passes=4, **kw))
    yaml.safe_dump(c, open(f'compose/configs/tr_{diff}_oracle.yaml', 'w'), sort_keys=False)
open('compose/configs/tr_names.txt', 'w').write('\n'.join(names) + '\n'); print(len(names), 'configs')
