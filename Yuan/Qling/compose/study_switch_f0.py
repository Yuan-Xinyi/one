"""Experiment F0 of the plan of 11-25 (reports/plan_composition_gap_v2_1125_zh.md, section 11): four rows on the tasks of the
pilot (compose/study_switch.py, hard level, 2048 tasks, pen on a plane for 0.4 m, then brush on lines for 0.4 m), nothing
is trained.
    python -m compose.study_switch_f0 <check|critic|tight|many|perturb|table>
  check    the tiled environment (the same task in several rows) reproduces the pilot record
  critic   the critic of the brush--line specialist scores the 8 switch states of the pilot; the same specialist (behind the
           correction layer) executes the second phase from each of them
  tight    the tight constraint from the start (brush on lines parallel to the progress direction over the whole 0.8 m),
           and the loose constraint over the whole length (the two ends of the sandwich)
  many     64 random null-space directions in the first phase, second phase by GPM + correction layer
  perturb  the 8 switch states with joint noise of 0.001 ... 0.03 rad, second phase by GPM + correction layer
Records: compose/runs/switch/f0_<part>.npz; `table` prints the rows against the thresholds written in the plan.
"""
import sys
import numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from compose.failure_study import Agent, SEED, dev
from compose.robot_study import make_law, CLIP
from compose.study_switch import switch, VARIANTS

N = 2048; D = 'hard'; OUT = 'compose/runs/switch'
FIRST = ['G', 'G_n1', 'G_n2', 'G_n3', 'pi_s0', 'pi_s1', 'pi_s2', 'pp_s0']
FIELDS = ('fam', 'q', 'r_tool', 'p_act', 'eq_type', 's_pt', 's_dir', 's_rad', 'reg_act', 'reg_pt', 'reg_c', 'reg_n', 'reg_r', 'prog_type', 'prog_dir',
          'prog_c', 'prog_scale', 'sph_c', 'sph_r', 'sph_act', 'sph_v', 'ch_act', 'ch_a', 'ch_c', 'ch_r', 'prog_e1', 'phi0', 'phi')


def env_kw(run_name, **over):
    kw = yaml.safe_load(open(f'compose/configs/{run_name}.yaml'))['env']; kw.pop('kind', None)
    return dict(kw, **CLIP, seed=SEED, families=['pen_plane'], device=dev, **over)


def tiled(kw, reps):
    """Environment with reps * N rows; row r * N + j holds task j of the pilot (seed SEED, N tasks)."""
    small = ComposeEnv(ComposeConfig(**dict(kw, n_envs=N))); small.gen.manual_seed(SEED); small.reset()
    if reps == 1:
        return small, small._obs()
    big = ComposeEnv(ComposeConfig(**dict(kw, n_envs=N * reps))); big.reset()
    for f in FIELDS:
        v = getattr(small, f); getattr(big, f)[:] = v.repeat(reps, *([1] * (v.dim() - 1)))
    big.steps[:] = 0; big.done_persistent[:] = False; big.succ_latch[:] = False
    big.q_prev[:] = big.q; big.phi_prev[:] = big.phi; big.rho_prev[:] = 1.0; big.rate_prev[:] = 1.0
    if hasattr(big, 'v_prev'):
        big.v_prev[:] = 0.0
    return big, big._obs()


def run(env, act, obs):
    """To the end of the episode: success (B,), progress reached as a fraction of the phase length (B,), step of the end (B,)."""
    B = env.cfg.n_envs; t_end = torch.full((B,), -1, dtype=torch.long, device=dev); prog = torch.zeros(B, device=dev)
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            obs, _, _, _, info = env.step(act(env, obs), auto_reset=False)
            alive = t_end < 0; prog = torch.where(alive, torch.maximum(prog, info['progress']), prog)
            t_end[(info['success'] | info['died_jl'] | info['died_drift']) & alive] = t + 1
            if t % 20 == 19 and bool((t_end >= 0).all()):
                break
    return env.succ_latch.clone(), prog.clamp(max=1.0), t_end


def agent(env, run_name):
    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
    ag.load_state_dict(torch.load(f'compose/runs/{run_name}/agent_final.pt', map_location=dev)); return ag.eval()


def sgn_of(reps):
    g = torch.Generator(); g.manual_seed(7); return torch.where(torch.rand(N, generator=g) < 0.5, -1.0, 1.0).to(dev).repeat(reps)


def save(name, rec):
    np.savez_compressed(f'{OUT}/f0_{name}.npz', **{k: (v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)) for k, v in rec.items()})


def pilot():
    return np.load(f'{OUT}/{D}.npz')


def part_check():
    z = pilot(); env, obs = tiled(env_kw(f'tr_{D}_gen3_s0', L0=0.4), 4)
    ok1, _, _ = run(env, make_law('progress'), obs); q1 = env.q.clone(); d1 = env.prog_dir.clone()
    print('first phase by G, 4 copies: success equal to the pilot', bool((ok1.view(4, N).cpu().numpy() == z['G/ok1'][None]).all()),
          ' largest joint difference at the switch', float((q1.view(4, N, -1).cpu() - torch.tensor(z['G/q1'])[None]).abs().max()))
    for V in VARIANTS:
        obs = switch(env, q1, d1, V, sgn_of(4)); ok2, _, _ = run(env, make_law('progress'), obs)
        print(f'second phase ({V}) by G: success equal to the pilot', bool((ok2.view(4, N).cpu().numpy() == z[f'G/{V}/G/ok2'][None]).all()))


def part_critic():
    z = pilot(); rec = {}; R = len(FIRST)
    q1 = torch.tensor(np.concatenate([z[f'{A}/q1'] for A in FIRST]), device=dev)
    for s in (0, 1, 2):
        name = f'tr_{D}_brush_line_s{s}'; env, _ = tiled(env_kw(name, L0=0.4), R); ag = agent(env, name); d1 = env.prog_dir.clone()
        for V in VARIANTS:
            obs = switch(env, q1, d1, V, sgn_of(R))
            with torch.no_grad():
                val = ag.get_value(obs)
            ok2, prog, t2 = run(env, lambda env, obs: ag.actor_mean(obs), obs)
            for k, v in (('value', val), ('ok2', ok2), ('prog', prog), ('t2', t2)):
                rec[f's{s}/{V}/{k}'] = v.view(R, N)
            print(f'specialist seed {s}, {V}: second phase {ok2.float().mean():.3f}', flush=True)
        del env
    save('critic', rec)


def part_tight():
    rec = {}; z = pilot()
    for label, fam_switch in (('tight', True), ('loose', False)):
        env, obs = tiled(env_kw(f'tr_{D}_gen3_s0', L0=0.8, max_steps=600), 1)
        assert float((env.prog_dir.cpu() - torch.tensor(0.0)).abs().sum()) > 0
        ctrls = [('G', make_law('progress'))] + [(n, (lambda ag: (lambda env, obs: ag.actor_mean(obs)))(agent(env, f'tr_{D}_{r}')))
                                                 for n, r in (('pi_s0', 'gen3_s0'), ('bl_s0', 'brush_line_s0'), ('bl_s1', 'brush_line_s1'), ('bl_s2', 'brush_line_s2'))]
        q0 = env.q.clone(); d0 = env.prog_dir.clone()
        for cname, act in ctrls:
            if fam_switch:
                obs = switch(env, q0, d0, 'path', sgn_of(1))
            else:
                env.gen.manual_seed(SEED); obs = env.reset(); assert float((env.q - q0).abs().max()) == 0.0
            ok, prog, t = run(env, act, obs); rec[f'{label}/{cname}/ok'] = ok; rec[f'{label}/{cname}/prog'] = prog
            print(f'{label} constraint over the whole 0.8 m, {cname}: {ok.float().mean():.3f}', flush=True)
    save('tight', rec)


def part_many(K=64, R=8):
    rec = {k: [] for k in ('ok1', 'reserve', 'ok2_path', 'ok2_tool')}
    env, obs0 = tiled(env_kw(f'tr_{D}_gen3_s0', L0=0.4), R); task = {f: getattr(env, f).clone() for f in FIELDS}
    for b in range(K // R):
        for f in FIELDS:
            getattr(env, f)[:] = task[f]
        env.steps[:] = 0; env.done_persistent[:] = False; env.succ_latch[:] = False
        env.q_prev[:] = env.q; env.phi_prev[:] = env.phi; env.rho_prev[:] = 1.0; env.rate_prev[:] = 1.0
        obs = env._obs()
        ok1, _, _ = run(env, make_law('progress', noise_seed=100 + b), obs); q1 = env.q.clone(); d1 = task['prog_dir'].clone()
        rec['ok1'].append(ok1.view(R, N)); rec['reserve'].append((1 - (2 * (q1 - env.lo) / (env.hi - env.lo) - 1).abs()).min(1).values.view(R, N))
        for V in VARIANTS:
            obs = switch(env, q1, d1, V, sgn_of(R)); ok2, _, _ = run(env, make_law('progress'), obs); rec[f'ok2_{V}'].append(ok2.view(R, N))
        print(f'batch {b}: first phase {ok1.float().mean():.3f}, whole task path {(ok1 & rec["ok2_path"][-1].view(-1)).float().mean():.3f}, tool {(ok1 & rec["ok2_tool"][-1].view(-1)).float().mean():.3f}', flush=True)
    save('many', {k: torch.cat(v, 0) for k, v in rec.items()})


def part_perturb():
    z = pilot(); rec = {}; R = len(FIRST)
    q1 = torch.tensor(np.concatenate([z[f'{A}/q1'] for A in FIRST]), device=dev)
    env, _ = tiled(env_kw(f'tr_{D}_gen3_s0', L0=0.4), R); d1 = env.prog_dir.clone(); g = torch.Generator(device=dev); g.manual_seed(11)
    for sig in (0.0, 0.001, 0.003, 0.01, 0.03):
        eps = 1e-3 * (env.hi - env.lo)
        q = (q1 + sig * torch.randn(q1.shape, device=dev, generator=g)).clamp(env.lo + eps, env.hi - eps) if sig > 0 else q1
        for V in VARIANTS:
            obs = switch(env, q, d1, V, sgn_of(R)); ok2, prog, _ = run(env, make_law('progress'), obs)
            rec[f'{sig}/{V}/ok2'] = ok2.view(R, N); rec[f'{sig}/{V}/prog'] = prog.view(R, N)
            ref = np.stack([z[f'{A}/{V}/G/ok2'] for A in FIRST]); print(f'sigma {sig}, {V}: second phase {ok2.float().mean():.3f}, outcome differs from the pilot on {(ok2.view(R, N).cpu().numpy() != ref).mean():.4f} of all pairs', flush=True)
    save('perturb', rec)


def table():
    z = pilot(); common = np.all([z[f'{A}/ok1'] for A in FIRST], 0); print(f'common tasks (first phase done by the 8 executions of the pilot): {common.sum()} of {N}')
    okG = {V: np.stack([z[f'{A}/{V}/G/ok2'] for A in FIRST])[:, common] for V in VARIANTS}
    for V in VARIANTS:
        print(f'\n===== second phase: {V} =====\nexecutor G: mean {okG[V].mean():.3f}, any of 8 {okG[V].any(0).mean():.3f}')
    try:
        c = np.load(f'{OUT}/f0_critic.npz')
        for V in VARIANTS:
            print(f'\n[critic, {V}]  | specialist seed | mean of 8 | any of 8 | picked by the critic | share of the room recovered | mixed tasks: successful executions have the higher value | rank correlation value / progress | G executes the critic\'s pick |')
            for s in (0, 1, 2):
                ok = c[f's{s}/{V}/ok2'][:, common]; val = c[f's{s}/{V}/value'][:, common]; prog = c[f's{s}/{V}/prog'][:, common]
                pick = val.argmax(0); cols = np.arange(ok.shape[1]); sel = ok[pick, cols].mean(); mean, anyk = ok.mean(), ok.any(0).mean()
                k = ok.sum(0); mixed = (k > 0) & (k < 8)
                hi = np.mean([val[:, j][ok[:, j]].mean() > val[:, j][~ok[:, j]].mean() for j in np.nonzero(mixed)[0]])
                pair = np.mean([(val[:, j][ok[:, j]][:, None] > val[:, j][~ok[:, j]][None, :]).mean() for j in np.nonzero(mixed)[0]])
                from scipy.stats import spearmanr
                rho = spearmanr(val.ravel(), prog.ravel()).statistic
                print(f'| {s} | {mean:.3f} | {anyk:.3f} | {sel:.3f} | {(sel - mean) / max(anyk - mean, 1e-9):.2f} | {hi:.2f} (pairs {pair:.2f}) | {rho:.2f} | {okG[V][pick, cols].mean():.3f} |')
                fail = ~ok; print(f'    failures of the second phase stop at progress quartiles {np.percentile(prog[fail], [25, 50, 75]).round(2)}; successes take {np.percentile(c[f"s{s}/{V}/t2"][:, common][ok], [50, 90]).round(0)} steps (median, 90%)')
    except FileNotFoundError:
        print('no critic record')
    try:
        t = np.load(f'{OUT}/f0_tight.npz')
        print('\n[sandwich, path variant; whole 0.8 m]  | controller | tight from the start: all tasks | common tasks | loose over the whole length: all tasks | common tasks |')
        for cn in ('G', 'pi_s0', 'bl_s0', 'bl_s1', 'bl_s2'):
            print(f'| {cn} | {t[f"tight/{cn}/ok"].mean():.3f} | {t[f"tight/{cn}/ok"][common].mean():.3f} | {t[f"loose/{cn}/ok"].mean():.3f} | {t[f"loose/{cn}/ok"][common].mean():.3f} |')
        tg = t['tight/G/ok'][common]; sw = okG['path']
        print(f'tight from the start (G) vs the switch task (G then G, 8 executions): tight {tg.mean():.3f}, switch mean {sw.mean():.3f}, switch any {sw.any(0).mean():.3f}; '
              f'tight completes but no switch execution does {np.mean(tg & ~sw.any(0)):.3f}; a switch execution completes but tight does not {np.mean(~tg & sw.any(0)):.3f}')
    except FileNotFoundError:
        print('no tight record')
    try:
        m = np.load(f'{OUT}/f0_many.npz'); rng = np.random.default_rng(0)
        for V in VARIANTS:
            w = (m['ok1'] & m[f'ok2_{V}'])[:, common]; line = []
            for K in (1, 2, 4, 8, 16, 32, 64):
                line.append(f'{K}: {np.mean([w[rng.permutation(64)[:K]].any(0).mean() for _ in range(20)]):.3f}')
            print(f'\n[64 directions, {V}] whole task on the common tasks, any of K: ' + '  '.join(line) + f'   (single mean {w.mean():.3f}; first phase done {m["ok1"][:, common].mean():.3f})')
            k = w.sum(0); print(f'    tasks completed by none of 64: {np.mean(k == 0):.3f}, by all 64: {np.mean(k == 64):.3f}, by 1-8 of 64: {np.mean((k > 0) & (k <= 8)):.3f}')
    except FileNotFoundError:
        print('no record of the 64 directions')
    try:
        p = np.load(f'{OUT}/f0_perturb.npz')
        for V in VARIANTS:
            ref = p[f'0.0/{V}/ok2'][:, common]; line = []
            for sig in ('0.001', '0.003', '0.01', '0.03'):
                o = p[f'{sig}/{V}/ok2'][:, common]; line.append(f'{sig} rad: flipped {np.mean(o != ref):.3f} (success -> failure {np.mean(ref & ~o) / ref.mean():.3f} of the successes, failure -> success {np.mean(~ref & o) / (1 - ref.mean()):.3f} of the failures)')
            k = ref.sum(0); mixed = (k > 0) & (k < 8)
            print(f'\n[perturbation, {V}] ' + ';  '.join(line))
            print('    flips inside the tasks with mixed outcomes: ' + '  '.join(f'{sig}: {np.mean(p[f"{sig}/{V}/ok2"][:, common][:, mixed] != ref[:, mixed]):.3f}' for sig in ('0.001', '0.003', '0.01', '0.03'))
                  + '   inside the other tasks: ' + '  '.join(f'{sig}: {np.mean(p[f"{sig}/{V}/ok2"][:, common][:, ~mixed] != ref[:, ~mixed]):.3f}' for sig in ('0.001', '0.003', '0.01', '0.03')))
    except FileNotFoundError:
        print('no perturbation record')


if __name__ == '__main__':
    for part in sys.argv[1:]:
        dict(check=part_check, critic=part_critic, tight=part_tight, many=part_many, perturb=part_perturb, table=table)[part]()
