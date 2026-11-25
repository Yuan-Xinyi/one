"""A constraint that tightens during the task, without retraining: the pen tip moves on a plane for half of the task
length (1 row, the orientation is free), then the tool is held as a brush on a line (two points of the tool on lines, 4
rows) for the other half.  The second constraint is written at the configuration in which the first phase ended, so the
arm enters the tight phase with whatever posture and tool orientation the controller of the loose phase left.
    python -m compose.study_switch <std|hard> [--n 2048] [--frac 0.5]
Second phase, two variants:
  path : the two brush points on lines parallel to the progress direction of the first phase (the tip keeps its path; the
         direction and the length of the task do not depend on the controller)
  tool : the brush--line family as trained and evaluated elsewhere (the line along the tool x axis of that moment, random
         sense of progress)
Controllers (all behind the joint-limit correction layer, none of them knows that the constraint will change):
  G        GPM (unit projected progress gradient)
  G_n<k>   GPM + a piecewise-constant random null-space direction (three seeds): how much the outcome of the tight phase
           depends on the way the loose phase was executed
  pi_s<k>  the generalist of the level (tr_<level>_gen3_s<k>)
  pp_s0    the pen--plane specialist of the level
Every first-phase controller is followed by G and by a policy in the second phase (the 2 x 2 design separates the posture
left by the first phase from the skill in the second).  Record: compose/runs/switch/<level>.npz, table on stdout.
"""
import argparse, os
import numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from compose.failure_study import Agent, SEED, dev
from compose.robot_study import make_law, CLIP

VARIANTS = ('path', 'tool')


def run(env, act, obs):
    """Steps the environment to the end of the episode; returns success (B,), died at a joint limit (B,), steps (B,)."""
    B = env.cfg.n_envs; t_end = torch.full((B,), -1, dtype=torch.long, device=dev); jl = torch.zeros(B, dtype=torch.bool, device=dev)
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            obs, _, _, _, info = env.step(act(env, obs), auto_reset=False)
            new = (info['success'] | info['died_jl'] | info['died_drift']) & (t_end < 0)
            jl |= info['died_jl'] & (t_end < 0); t_end[new] = t + 1
    return env.succ_latch.clone(), jl, t_end


def switch(env, q, prog_dir, variant, sgn):
    """Rewrites the task of every row at the configuration q: two brush points on lines (see the module docstring)."""
    B = q.shape[0]; h = env.cfg.brush_half; env.q = q.clone()
    p, R, J = env._fk(env.q)
    env.r_tool[:] = 0.0; env.r_tool[:, 0, 0] = -h; env.r_tool[:, 1, 0] = h
    env.p_act[:] = False; env.p_act[:, :2] = True; env.eq_type[:] = 0; env.eq_type[:, :2] = 2
    ex = env._unit(R[:, :, 0])
    d = prog_dir if variant == 'path' else ex * sgn.unsqueeze(1)
    env.s_dir[:] = 0.0; env.s_dir[:, :2] = (d if variant == 'path' else ex).unsqueeze(1)
    x, _ = env._points(p, R, J)
    env.s_pt[:] = x; env.prog_type[:] = 0; env.prog_dir[:] = d; env.prog_c[:] = 0.0; env.prog_scale[:] = 1.0
    env.phi0[:] = env._phi_of(x[:, 0]); env.phi[:] = env.phi0
    env.steps[:] = 0; env.done_persistent[:] = False; env.succ_latch[:] = False
    env.q_prev[:] = env.q; env.phi_prev[:] = env.phi; env.rho_prev[:] = 1.0; env.rate_prev[:] = 1.0
    if hasattr(env, 'v_prev'):
        env.v_prev[:] = 0.0
    return env._obs()


def reserve(env, q):
    return (1 - (2 * (q - env.lo) / (env.hi - env.lo) - 1).abs()).min(1).values


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('level'); ap.add_argument('--n', type=int, default=2048); ap.add_argument('--frac', type=float, default=0.5)
    a = ap.parse_args(); D = a.level
    kw = yaml.safe_load(open(f'compose/configs/tr_{D}_gen3_s0.yaml'))['env']; kw.pop('kind', None)
    L0 = kw.get('L0', ComposeConfig.L0) * a.frac
    env = ComposeEnv(ComposeConfig(**dict(kw, **CLIP, n_envs=a.n, seed=SEED, families=['pen_plane'], L0=L0, device=dev)))
    agents = {}

    def ctrl(name):
        if name.startswith('G'):
            return make_law('progress', noise_seed=int(name[-1]) if '_n' in name else 0)
        run_name = f'tr_{D}_gen3_s{name[-1]}' if name.startswith('pi') else f'tr_{D}_pen_plane_s{name[-1]}'
        if run_name not in agents:
            ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
            ag.load_state_dict(torch.load(f'compose/runs/{run_name}/agent_final.pt', map_location=dev)); agents[run_name] = ag.eval()
        return lambda env, obs: agents[run_name].actor_mean(obs)

    first = ['G', 'G_n1', 'G_n2', 'G_n3', 'pi_s0', 'pi_s1', 'pi_s2', 'pp_s0']
    g = torch.Generator(); g.manual_seed(7); sgn = torch.where(torch.rand(a.n, generator=g) < 0.5, -1.0, 1.0).to(dev)
    rec = {}
    for A in first:
        env.gen.manual_seed(SEED); obs = env.reset()
        ok1, jl1, t1 = run(env, ctrl(A), obs); q1 = env.q.clone(); d1 = env.prog_dir.clone()
        rec[f'{A}/ok1'] = ok1; rec[f'{A}/t1'] = t1; rec[f'{A}/reserve'] = reserve(env, q1); rec[f'{A}/q1'] = q1
        for V in VARIANTS:
            for Bc in ('G', A if A.startswith('pi') else 'pi_s0'):
                obs = switch(env, q1, d1, V, sgn)
                if A == first[0] and Bc == 'G':
                    res = env._cache[3].norm(dim=1).max().item(); rk = torch.linalg.matrix_rank(env._cache[2], rtol=1e-4).float().mean().item()
                    print(f'[{V}] residual at the switch {res:.1e} m, mean rank of the stacked rows {rk:.2f}', flush=True)
                ok2, jl2, t2 = run(env, ctrl(Bc), obs); key = f'{A}/{V}/{"G" if Bc == "G" else "pi"}'
                rec[f'{key}/ok2'] = ok2; rec[f'{key}/jl2'] = jl2; rec[f'{key}/t2'] = t2
        print(f'{A}: first phase {ok1.float().mean():.3f}', flush=True)
    os.makedirs('compose/runs/switch', exist_ok=True)
    np.savez_compressed(f'compose/runs/switch/{D}.npz', **{k: v.cpu().numpy() for k, v in rec.items()})
    table(D)


def table(D):
    z = np.load(f'compose/runs/switch/{D}.npz'); first = sorted({k.split('/')[0] for k in z.files}, key=lambda s: (s[0] != 'G', s))
    common = np.all([z[f'{A}/ok1'] for A in first], 0)
    print(f'\nlevel {D}: {len(common)} tasks, the first phase is completed by every controller on {common.mean():.3f} of them (the common tasks)')
    for V in VARIANTS:
        print(f'\nsecond phase: {V}\n| first phase | first phase done | reserve at the switch (median) | whole task, then G | whole task, then policy | common tasks: second phase, then G | then policy |\n|---|---|---|---|---|---|---|')
        for A in first:
            ok1 = z[f'{A}/ok1']; g2, p2 = z[f'{A}/{V}/G/ok2'], z[f'{A}/{V}/pi/ok2']
            print(f'| {A} | {ok1.mean():.3f} | {np.median(z[f"{A}/reserve"][ok1]):.3f} | {(ok1 & g2).mean():.3f} | {(ok1 & p2).mean():.3f} | {g2[common].mean():.3f} | {p2[common].mean():.3f} |')
        best = np.any([z[f'{A}/ok1'] & (z[f'{A}/{V}/G/ok2'] | z[f'{A}/{V}/pi/ok2']) for A in first], 0)
        gn = np.any([z[f'{A}/ok1'] & z[f'{A}/{V}/G/ok2'] for A in first if A.startswith('G')], 0)
        print(f'whole task completed by any of the four GPM executions followed by G: {gn.mean():.3f}; by any pair of the table: {best.mean():.3f}')


if __name__ == '__main__':
    main()
