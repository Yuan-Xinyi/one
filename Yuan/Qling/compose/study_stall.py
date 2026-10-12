"""Failures of the clipped progress law: how many are stalls (the clip stops the arm) and
whether a simple escape rule (when stalled, step along the softmin margin-ascent direction
for a few steps) gets out of them.   python -m compose.study_stall
"""
import torch
from compose.env import ComposeEnv, ComposeConfig
dev = 'cuda'
F = ['pen_plane_cone_band', 'pen_plane_cone_obs_wall_band', 'brush_line_cone_obs_wall_band', 'face_plane_cone_obs_wall_band', 'pen_plane_cone_obs', 'brush_line_cone_wall', 'pen_plane_cone_obs_wall_band_roll_ball']
KW = dict(ineq_obs='topk', obs_drift=True, ineq_clip=True, clip_k=8, clip_margin=0.10, clip_jl=True, clip_check=3, clip_passes=4, obs_feedback=True)
for escape in (0, 4, 10):
    print(f'== escape steps {escape}')
    for fam in F:
        env = ComposeEnv(ComposeConfig(n_envs=2048, seed=4242, families=[fam], **KW))
        env.gen.manual_seed(4242); obs = env.reset()
        succ = torch.zeros(2048, dtype=torch.bool, device=dev); stall_steps = torch.zeros(2048, device=dev); esc = torch.zeros(2048, dtype=torch.long, device=dev)
        with torch.no_grad():
            for t in range(env.cfg.max_steps):
                P = env._cache[0]; mc, gc = env._cache[5], env._cache[6]
                p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J)
                dd = (P @ gphi.unsqueeze(-1)).squeeze(-1)
                ratio = obs[:, -2]
                alive = ~env.done_persistent & ~env.succ_latch
                stalled = (ratio < 0.1) & alive & (env.steps > 0)
                stall_steps += stalled.float()
                if escape:
                    esc = torch.where(stalled & (esc == 0), torch.full_like(esc, escape), esc)
                    mm = torch.where(env.ch_act, mc, torch.full_like(mc, 9.0)); w = torch.softmax(-mm / 0.1, 1) * env.ch_act.float()
                    g_soft = (P @ (w.unsqueeze(-1) * gc).sum(1).unsqueeze(-1)).squeeze(-1)
                    use = (esc > 0) & (g_soft.norm(dim=1) > 1e-6)
                    dd = torch.where(use.unsqueeze(1), g_soft, dd); esc = (esc - 1).clamp_min(0)
                a = torch.cat([dd / dd.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((2048, 1), device=dev)], 1)
                obs, r, term, trunc, info = env.step(a, auto_reset=False)
                succ |= info['success']
                if env.done_persistent.all(): break
        fail = ~succ; prog = info['progress'].clamp(max=1)
        print(f'  {fam:40s} success {succ.float().mean():.3f}  failures {int(fail.sum())}: stalled >= 50% of steps {int((fail & (stall_steps >= 100)).sum())}, stalled 10-50% {int((fail & (stall_steps >= 20) & (stall_steps < 100)).sum())}, mostly moving {int((fail & (stall_steps < 20)).sum())}; failed-episode progress median {prog[fail].median() if fail.any() else 0:.2f}', flush=True)
