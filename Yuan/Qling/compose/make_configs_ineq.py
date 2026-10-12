"""Configs of the inequality-composition study.

Training sets (5 equality cores x inequality tags):
  singles : each core with no tag or exactly one of cone/obs/wall/band   (25 families)
  pairs   : singles + every pair of the four tags                         (25 + 30 families)
Representations: typed | softmin | topk (K=4) | topk + environment clip.
    python -m compose.make_configs_ineq
"""
import itertools, yaml
CORES = ['pen_plane', 'pen_line', 'brush_plane', 'brush_line', 'face_plane']
TAGS = ['cone', 'obs', 'wall', 'band']
SINGLES = [c for c in CORES] + [f'{c}_{t}' for c in CORES for t in TAGS]
PAIRS = [f'{c}_{a}_{b}' for c in CORES for a, b in itertools.combinations(TAGS, 2)]
base = dict(env=dict(device='cuda', kind='compose', n_envs=4096, seed=0, families=SINGLES, obs_drift=True),
            ppo=dict(anneal_lr=True, clip_coef=0.2, clip_vloss=True, ent_coef=0.01, gae_lambda=0.95, gamma=0.99,
                     hidden_dim=512, init_log_std=-0.5, learning_rate=3e-4, max_grad_norm=0.5, n_minibatches=32,
                     n_steps=32, norm_adv=True, normalize_returns=True, squashed_entropy=True, target_kl=0.02,
                     torch_seed=0, total_timesteps=40_000_000, update_epochs=10, vf_coef=0.5),
            train=dict(ckpt_every_n_updates=10, eval_every=2_000_000, eval_n_envs=512, eval_seed=42))


def write(name, fams, **env_kw):
    c = dict(base); c['env'] = dict(base['env'], families=fams, **env_kw)
    yaml.safe_dump(c, open(f'compose/configs/{name}.yaml', 'w'), sort_keys=False)


for rep, kw in (('typed', dict(ineq_obs='typed')), ('soft', dict(ineq_obs='softmin')), ('topk', dict(ineq_obs='topk')),
                ('clip', dict(ineq_obs='topk', ineq_clip=True)), ('topk8', dict(ineq_obs='topk', ineq_k=8))):
    write(f'ineq_{rep}_s', SINGLES, **kw)
    write(f'ineq_{rep}_p', SINGLES + PAIRS, **kw)
print('singles', len(SINGLES), 'pairs', len(PAIRS))
