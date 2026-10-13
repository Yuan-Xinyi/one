"""Clip variants on the clipped progress law: cone margin parameterisation (cos vs angle),
predictive check on/off, sequential vs Hildreth (QP) corrections.   python -m compose.study_clipvariants
"""
import torch
from compose.env import ComposeEnv, ComposeConfig
dev = 'cuda'
F = ['pen_plane_cone', 'pen_plane_roll', 'pen_plane_cone_band', 'pen_plane_cone_obs_wall_band', 'brush_line_cone_obs_wall_band', 'brush_line_cone_obs_wall_dyn_roll']
BASE = dict(ineq_obs='topk', obs_drift=True, ineq_clip=True, clip_k=8, clip_margin=0.10, clip_jl=True, clip_passes=4)
VARS = [('cos  seq      check3 (clip2)', dict(cone_margin='cos', clip_mode='seq', clip_check=3)),
        ('cos  seq      check0', dict(cone_margin='cos', clip_mode='seq', clip_check=0)),
        ('angle seq     check0', dict(cone_margin='angle', clip_mode='seq', clip_check=0)),
        ('angle seq     check3', dict(cone_margin='angle', clip_mode='seq', clip_check=3)),
        ('angle hildreth check0', dict(cone_margin='angle', clip_mode='hildreth', clip_passes=6, clip_check=0)),
        ('angle hildreth check3', dict(cone_margin='angle', clip_mode='hildreth', clip_passes=6, clip_check=3)),
        ('cos  hildreth check3', dict(cone_margin='cos', clip_mode='hildreth', clip_passes=6, clip_check=3))]
for name, kw in VARS:
    out = []
    for fam in F:
        env = ComposeEnv(ComposeConfig(n_envs=2048, seed=4242, families=[fam], **dict(BASE, **kw)))
        env.gen.manual_seed(4242); obs = env.reset()
        succ = torch.zeros(2048, dtype=torch.bool, device=dev); deaths = dict(jl=0, cone=0, coll=0, tol=0)
        with torch.no_grad():
            for t in range(env.cfg.max_steps):
                P = env._cache[0]; p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J)
                dd = (P @ gphi.unsqueeze(-1)).squeeze(-1)
                a = torch.cat([dd / dd.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((2048, 1), device=dev)], 1)
                obs, r, term, trunc, info = env.step(a, auto_reset=False)
                succ |= info['success']
                for k, key in (('jl', 'died_jl'), ('cone', 'died_ws'), ('coll', 'died_coll'), ('tol', 'died_tol')):
                    deaths[k] += int(info[key].sum())
                if env.done_persistent.all(): break
        out.append((fam, float(succ.float().mean()), deaths))
    print(f'== {name}: mean {sum(o[1] for o in out)/len(out):.3f} | ' + ' | '.join(f'{o[0]} {o[1]:.3f} d={o[2]}' for o in out), flush=True)
