"""Experiment F1 of the plan of 11-25: the changing task (pen on a plane, then one of five blocks written at the
configuration of the change, at 30-70 % of 0.8 m), xArm7, hard level, 2048 test tasks (seed 4242), every controller
behind the correction layer.
    python -m compose.study_switch_f1 [rows ...]         # default: all rows whose checkpoints exist
Rows:
  G            GPM + correction layer (knows nothing)
  gen_s<k>     the generalist trained behind the layer on the fixed families (knows nothing)
  when_s<k>    trained on the changing task, observes when the change comes
  what_s<k>    trained on the changing task, observes when it comes and the projector under the coming block
  tight        GPM + correction layer with the coming block from the start (the simplest control that knows the change)
  loose        GPM + correction layer, no change at all (upper end of the sandwich)
  shoot        GPM + correction layer with K random null-space directions before the change, the whole task simulated for
               each, the best kept (K = 8, 64): a sampling look-ahead through the change
Record: compose/runs/switch/f1.npz; the table is printed (overall and per coming block).
"""
import os, sys
import numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from compose.failure_study import Agent, SEED, dev
from compose.robot_study import make_law
from compose.study_switch_f0 import run, FIELDS

N = 2048; OUT = 'compose/runs/switch/f1.npz'
KW = yaml.safe_load(open('compose/configs/sw_what_s0.yaml'))['env']; KW.pop('kind', None); KINDS = KW['switch_kinds']
SW = FIELDS + ('sw_kind', 'sw_at', 'sw_done', 'sw_nrm')


def make(obs_switch=0, reps=1):
    small = ComposeEnv(ComposeConfig(**dict(KW, n_envs=N, seed=SEED, obs_switch=obs_switch, device=dev))); small.gen.manual_seed(SEED); small.reset()
    if reps == 1:
        return small
    big = ComposeEnv(ComposeConfig(**dict(KW, n_envs=N * reps, seed=SEED, obs_switch=obs_switch, device=dev))); big.reset()
    for f in SW:
        v = getattr(small, f); getattr(big, f)[:] = v.repeat(reps, *([1] * (v.dim() - 1)))
    big.steps[:] = 0; big.done_persistent[:] = False; big.succ_latch[:] = False
    big.q_prev[:] = big.q; big.phi_prev[:] = big.phi; big.rho_prev[:] = 1.0; big.rate_prev[:] = 1.0; big.v_prev[:] = 0.0
    return big


def policy(env, name):
    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
    ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev)); ag.eval()
    return lambda env, obs: ag.actor_mean(obs)


def row(name):
    if name == 'G' or name in ('tight', 'loose'):
        env = make(0)
        if name == 'tight':
            env.sw_at[:] = 0.0
        if name == 'loose':
            env.sw_at[:] = 9.0
        ok, prog, _ = run(env, make_law('progress'), env._obs()); return ok, prog
    if name.startswith('critic'):
        K, seed = name[6:].split('_s'); return row_critic(int(K), int(seed))
    if name.startswith('shoot'):
        K = int(name[5:]); R = 8; oks = []
        env = make(0, R); task = {f: getattr(env, f).clone() for f in SW}
        for b in range(K // R):
            for f in SW:
                getattr(env, f)[:] = task[f]
            env.steps[:] = 0; env.done_persistent[:] = False; env.succ_latch[:] = False
            env.q_prev[:] = env.q; env.phi_prev[:] = env.phi; env.rho_prev[:] = 1.0; env.rate_prev[:] = 1.0
            noisy, plain = make_law('progress', noise_seed=200 + b), make_law('progress')

            def act(env, obs):
                return torch.where(env.sw_done.unsqueeze(1), plain(env, obs), noisy(env, obs))
            ok, _, _ = run(env, act, env._obs()); oks.append(ok.view(R, N))
        ok = torch.cat(oks, 0); return ok.any(0), ok.float().mean(0)
    run_name = dict(gen='rblayer_xarm7_hard_gen3', when='sw_when', what='sw_what')[name.split('_')[0]] + '_' + name.split('_')[1]
    env = make(dict(gen=0, when=1, what=2)[name.split('_')[0]])
    ok, prog, _ = run(env, policy(env, run_name), env._obs()); return ok, prog


CRITIC = dict(brush_line='brush_line', face_plane='face_plane', brush_plane='brush_plane', pen_line='pen_line', none='pen_plane')


def row_critic(K, seed=0, R=8):
    """The K first-part executions of `shoot`; instead of simulating the rest, the critic of the specialist of the coming
    block scores the state at the change, and the execution with the highest value is kept (the rest by GPM + layer)."""
    env = make(0, R); task = {f: getattr(env, f).clone() for f in SW}; B = env.cfg.n_envs; oks, vals = [], []
    crit = []
    for name in KINDS:
        ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
        ag.load_state_dict(torch.load(f'compose/runs/tr_hard_{CRITIC[name]}_s{seed}/agent_final.pt', map_location=dev)); crit.append(ag.eval())
    for b in range(K // R):
        for f in SW:
            getattr(env, f)[:] = task[f]
        env.steps[:] = 0; env.done_persistent[:] = False; env.succ_latch[:] = False
        env.q_prev[:] = env.q; env.phi_prev[:] = env.phi; env.rho_prev[:] = 1.0; env.rate_prev[:] = 1.0
        noisy, plain = make_law('progress', noise_seed=200 + b), make_law('progress'); obs = env._obs()
        val = torch.full((B,), float('-inf'), device=dev)
        with torch.no_grad():
            for t in range(env.cfg.max_steps):
                was = env.sw_done.clone()
                obs, _, _, _, info = env.step(torch.where(env.sw_done.unsqueeze(1), plain(env, obs), noisy(env, obs)), auto_reset=False)
                new = env.sw_done & ~was
                if new.any():
                    v = torch.zeros(B, device=dev)
                    for i, ag in enumerate(crit):
                        v = torch.where(env.sw_kind == i, ag.get_value(obs), v)
                    val = torch.where(new, v, val)
        oks.append(env.succ_latch.view(R, N).clone()); vals.append(val.view(R, N))
    ok = torch.cat(oks, 0); val = torch.cat(vals, 0); pick = val.argmax(0); sel = ok[pick, torch.arange(N, device=dev)]
    k = ok.sum(0); mixed = ((k > 0) & (k < K)).cpu().numpy(); okc, vc = ok.cpu().numpy(), val.cpu().numpy()
    hi = np.mean([vc[:, j][okc[:, j]].mean() > vc[:, j][~okc[:, j]].mean() for j in np.nonzero(mixed)[0]])
    print(f'critic{K} (seed {seed}): mean of K {ok.float().mean():.3f}, any {ok.any(0).float().mean():.3f}, picked {sel.float().mean():.3f}; tasks with mixed outcomes {mixed.mean():.3f}, successful executions have the higher value in {hi:.2f} of them', flush=True)
    return sel, ok.float().mean(0)


def main():
    rows = sys.argv[1:] or (['G', 'tight', 'loose', 'shoot8', 'shoot64'] + [f'{p}_s{s}' for p, r in (('gen', 'rblayer_xarm7_hard_gen3'), ('when', 'sw_when'), ('what', 'sw_what'))
                                                                           for s in (0, 1, 2) if os.path.exists(f'compose/runs/{r}_s{s}/agent_final.pt')])
    rec = dict(np.load(OUT)) if os.path.exists(OUT) else {}
    env = make(0); rec['kind'] = env.sw_kind.cpu().numpy(); rec['at'] = env.sw_at.cpu().numpy()
    for name in rows:
        ok, prog = row(name); rec[f'{name}/ok'] = ok.cpu().numpy(); rec[f'{name}/prog'] = prog.cpu().numpy()
        print(f'{name}: {ok.float().mean():.3f}', flush=True); np.savez_compressed(OUT, **rec)
    table()


def table():
    z = np.load(OUT); kind = z['kind']; names = sorted({k.split('/')[0] for k in z.files if '/' in k})
    groups = {}
    for n in names:
        groups.setdefault(n.split('_s')[0] if '_s' in n else n, []).append(n)
    print('\n| controller | seeds | all | ' + ' | '.join(KINDS) + ' |\n|---|---|---|' + '---|' * len(KINDS))
    for gname, ms in groups.items():
        a = np.array([[z[f'{m}/ok'].mean()] + [z[f'{m}/ok'][kind == i].mean() for i in range(len(KINDS))] for m in ms])
        print(f'| {gname} | {len(ms)} | ' + ' | '.join(f'{a[:, j].mean():.3f}' + (f' ± {a[:, j].std():.3f}' if len(ms) > 1 and j == 0 else '') for j in range(a.shape[1])) + ' |')


if __name__ == '__main__':
    main()
