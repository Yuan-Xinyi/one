"""Smoke test of the inequality channels: start feasibility of every family,
observation layouts, and the progress law with / without the barrier clip.

    python -m compose.smoke_ineq [families...]
"""
import sys, torch
from compose.env import ComposeEnv, ComposeConfig, NCH, TAGS
dev = 'cuda'
fams = sys.argv[1:] or ['pen_plane_wall', 'pen_line_wall', 'brush_line_wall', 'pen_plane_band', 'brush_plane_band', 'pen_line_band',
                        'pen_plane_roll', 'brush_plane_roll', 'pen_plane_ball', 'face_plane_ball',
                        'pen_plane_cone_obs_wall_band', 'brush_line_cone_obs_wall', 'pen_plane_cone_obs_wall_band_roll_ball', 'pen_plane_obs_dyn']
names = ['cone', 'roll', 'sph0', 'sph1', 'floor', 'wall', 'band+', 'band-', 'ball']
for rep in ('legacy', 'typed', 'softmin', 'topk'):
    e = ComposeEnv(ComposeConfig(n_envs=8, families=['pen_plane_cone_obs_wall_band'], ineq_obs=rep, obs_drift=True))
    o = e.reset(); print(rep, 'obs_dim', e.obs_dim, o.shape[1], 'finite', bool(torch.isfinite(o).all()))
for fam in fams:
    line = f'{fam:40s}'
    for clip in (False, True):
        env = ComposeEnv(ComposeConfig(n_envs=512, seed=4242, families=[fam], ineq_obs='topk', obs_drift=True, ineq_clip=clip))
        env.gen.manual_seed(4242); obs = env.reset()
        p, R, J = env._fk(env.q); m, g, d, act = env._channels(p, R, J)
        if not clip:
            frac = act.float().mean(0); mn = torch.where(act, m, torch.full_like(m, 9.0)).min(0).values
            line += ' active ' + ' '.join(f'{names[k]}:{frac[k]:.2f}/{mn[k]:.2f}' for k in range(NCH) if frac[k] > 0)
        succ = torch.zeros(512, dtype=torch.bool, device=dev); deaths = dict(jl=0, cone=0, coll=0, tol=0, drift=0)
        with torch.no_grad():
            for t in range(env.cfg.max_steps):
                P, Ap, A, res, x0, mc, gc, dc = env._cache
                p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J)
                dd = (P @ gphi.unsqueeze(-1)).squeeze(-1)
                a = torch.cat([dd / dd.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((512, 1), device=dev)], 1)
                obs, r, term, trunc, info = env.step(a, auto_reset=False)
                assert torch.isfinite(obs).all()
                succ |= info['success']
                for k, key in (('jl', 'died_jl'), ('cone', 'died_ws'), ('coll', 'died_coll'), ('tol', 'died_tol'), ('drift', 'died_drift')):
                    deaths[k] += int(info[key].sum())
                if env.done_persistent.all():
                    break
        line += f' | {"clip" if clip else "raw "} succ {succ.float().mean():.3f} prog {info["progress"].clamp(max=1).mean():.2f} deaths {deaths}'
    print(line, flush=True)
