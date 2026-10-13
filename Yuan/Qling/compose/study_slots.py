"""All-channel policy check: how often slots 5-9 carry an active channel, and how much the
action changes when those slots are zeroed / permuted (sensitivity).  Also the failure
decomposition (review point 3) for a policy vs the clipped progress law.
    python -m compose.study_slots
"""
import torch, yaml
from compose.env import ComposeEnv, ComposeConfig, MAXP
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402
dev = 'cuda'
F = ['pen_plane_cone_obs', 'pen_plane_cone_obs_wall_band', 'brush_line_cone_obs_wall_band', 'pen_plane_wall_band']


def load(name):
    kw = yaml.safe_load(open(f'compose/configs/{name}.yaml'))['env']; kw.pop('kind', None)
    return kw, f'compose/runs/{name}/agent_final.pt'


def slot_range(env):
    """index range of the inequality slots (m, then P grad dirs, then drift) in the obs vector."""
    cfg = env.cfg; S = env.n_slots
    base = 7 + 7 + (28 if cfg.obs_projector else 0) + 7 + 1
    return base, base + S, base + S, base + S + 7 * S, base + S + 7 * S + 1 + 1 + (MAXP if cfg.obs_curvature else 0), S


# ---- sensitivity of the all-channel policy
kw, ck = load('ineq_fb_all')
for fam in F:
    env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=1024, seed=4242, families=[fam])))
    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
    ag.load_state_dict(torch.load(ck, map_location=dev)); ag.eval()
    env.gen.manual_seed(4242); obs = env.reset()
    m0, m1, g0, g1, d0, S = slot_range(env)
    act5 = []; dz = []; dp = []; d14 = []
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            alive = ~env.done_persistent & ~env.succ_latch
            a = ag.actor_mean(obs)
            n_act = (obs[:, m0:m1] < 1.0).sum(1)
            act5.append((n_act >= 5)[alive].float())
            # zero slots 5..9 (m -> 1, grad -> 0, drift -> 0)
            o = obs.clone(); o[:, m0 + 4:m1] = 1.0; o[:, g0 + 28:g1] = 0.0; o[:, d0 + 4:d0 + S] = 0.0
            dz.append((ag.actor_mean(o) - a).abs().mean(1)[alive])
            # permute slots 5..9 among themselves (random order)
            perm = torch.randperm(5, device=dev) + 4
            o = obs.clone()
            o[:, m0 + 4:m1] = obs[:, m0 + perm]
            o[:, g0 + 28:g1] = obs[:, g0:g1].view(-1, S, 7)[:, perm].reshape(obs.shape[0], -1)
            o[:, d0 + 4:d0 + S] = obs[:, d0 + perm]
            dp.append((ag.actor_mean(o) - a).abs().mean(1)[alive])
            # reference: zero slots 1..4 instead
            o = obs.clone(); o[:, m0:m0 + 4] = 1.0; o[:, g0:g0 + 28] = 0.0; o[:, d0:d0 + 4] = 0.0
            d14.append((ag.actor_mean(o) - a).abs().mean(1)[alive])
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            if env.done_persistent.all(): break
    print(f'{fam:34s} steps with >=5 active channels {torch.cat(act5).mean():.3f} | mean |action change|: zero slots 5-9 {torch.cat(dz).mean():.4f}, permute 5-9 {torch.cat(dp).mean():.4f}, zero slots 1-4 {torch.cat(d14).mean():.4f}', flush=True)

# ---- failure decomposition (policy fb_b vs clipped progress law)
print('\nfailure decomposition (2048 tasks): success | died jl / cone / coll / tol | timeout: stalled>=50% / stalled 10-50% / moving (slow) ; mean progress of timeouts')
for label, name, use_ag in (('fb_b', 'ineq_fb_b', True), ('progress+clip2', 'ineq_fb_b', False)):
    kw, ck = load(name)
    for fam in F:
        env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=2048, seed=4242, families=[fam])))
        ag = None
        if use_ag:
            ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
            ag.load_state_dict(torch.load(ck, map_location=dev)); ag.eval()
        env.gen.manual_seed(4242); obs = env.reset()
        succ = torch.zeros(2048, dtype=torch.bool, device=dev); died = {k: torch.zeros(2048, dtype=torch.bool, device=dev) for k in ('jl', 'cone', 'coll', 'tol')}
        stall = torch.zeros(2048, device=dev)
        with torch.no_grad():
            for t in range(env.cfg.max_steps):
                if ag is not None:
                    a = ag.actor_mean(obs)
                else:
                    P = env._cache[0]; p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J); dd = (P @ gphi.unsqueeze(-1)).squeeze(-1)
                    a = torch.cat([dd / dd.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((2048, 1), device=dev)], 1)
                alive = ~env.done_persistent & ~env.succ_latch
                stall += ((obs[:, -2] < 0.1) & alive & (env.steps > 0)).float()
                obs, r, term, trunc, info = env.step(a, auto_reset=False)
                succ |= info['success']
                for k, key in (('jl', 'died_jl'), ('cone', 'died_ws'), ('coll', 'died_coll'), ('tol', 'died_tol')):
                    died[k] |= info[key]
                if env.done_persistent.all(): break
        anyd = died['jl'] | died['cone'] | died['coll'] | died['tol']
        to = ~succ & ~anyd; prog = info['progress'].clamp(max=1)
        print(f'{label:15s} {fam:34s} {succ.float().mean():.3f} | {int(died["jl"].sum())} / {int(died["cone"].sum())} / {int(died["coll"].sum())} / {int(died["tol"].sum())} | '
              f'{int((to & (stall >= 100)).sum())} / {int((to & (stall >= 20) & (stall < 100)).sum())} / {int((to & (stall < 20)).sum())} ; {prog[to].mean() if to.any() else 0:.2f}', flush=True)
