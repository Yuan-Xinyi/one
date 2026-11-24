"""Where and why does every controller stop?  For each controller of the comparison and each equality family, on the 2048
evaluation tasks (seed 4242, the tasks of compose/transfer_eval.sh): the outcome of every task (success, joint limit,
constraint left, time out), the step at which it ended, the joint that reached its limit, the progress reached, the
joint-range reserve (smallest normalised distance of a joint to its limit) at the start and on a grid of progress values,
and the steps needed.  Saved per controller to compose/runs/failure/<level>/<name>.npz.

    python -m compose.failure_study hard [names ...]         # all controllers of the level, or the named ones
Controllers: ref_gpm, ref_gpm_margin (analytic), and every trained run listed in RUNS (config compose/configs/<run>.yaml).
"""
import os, sys, time
import numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

FAMS = ['pen_plane', 'pen_sphere', 'pen_cylinder', 'pen_line', 'pen_planes', 'brush_plane', 'face_plane', 'brush_line']
RUNS = ['tr_{D}_gen3', 'tr_{D}_brush_line', 'tr_{D}_pen_plane', 'atacom_{D}_gen3', 'atacom_{D}_brush_line', 'e2e_{D}_gen3_tol20', 'task_{D}_gen3_tol20']
GRID = np.linspace(0.0, 1.0, 21)            # progress values (fraction of the task length) at which the reserve is read
SUCCESS, JL, LEFT, TIMEOUT = 1, 2, 3, 0     # outcome codes
N, SEED = 2048, 4242
dev = 'cuda'


def law(env, margin):
    """Gradient projection: the unit projected progress gradient (+ the unit projected gradient of the soft minimum of the
    joint-limit margins), full speed.  The same law as compose/eval.py --baseline progress | margin."""
    P = env._cache[0]; p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J)
    d = (P @ gphi.unsqueeze(-1)).squeeze(-1)
    if margin:
        q_bar = 2 * (env.q - env.lo) / (env.hi - env.lo) - 1
        m_jl = 1 - q_bar.abs(); g_jl = torch.diag_embed(-torch.sign(q_bar) * 2 / (env.hi - env.lo))
        mr, gmr, dr, ract = env._channels(p, R, J)
        ms = torch.cat([m_jl, torch.where(ract, mr, torch.ones_like(mr))], 1)
        gs = torch.cat([g_jl, torch.where(ract.unsqueeze(-1), gmr, torch.zeros_like(gmr))], 1)
        g_soft = (P @ (torch.softmax(-ms / 0.1, dim=1).unsqueeze(-1) * gs).sum(1).unsqueeze(-1)).squeeze(-1)
        d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-6) + g_soft / g_soft.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return torch.cat([d / d.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((d.shape[0], 1), device=dev)], 1)


def rollout(env, act):
    """One pass over the tasks of env; returns the per-task record (numpy arrays)."""
    env.gen.manual_seed(SEED); obs = env.reset(); B = env.cfg.n_envs
    q_bar = lambda: 2 * (env.q - env.lo) / (env.hi - env.lo) - 1
    reserve = lambda: (1 - q_bar().abs()).min(1).values
    grid = torch.tensor(GRID, device=dev, dtype=torch.float32)
    res0 = reserve(); res_at = torch.full((B, len(GRID)), float('nan'), device=dev); res_at[:, 0] = res0
    outcome = torch.zeros(B, dtype=torch.long, device=dev); t_end = torch.full((B,), -1, dtype=torch.long, device=dev)
    jl_joint = torch.full((B,), -1, dtype=torch.long, device=dev); prog_max = torch.zeros(B, device=dev); res_min = res0.clone()
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            alive = t_end < 0
            obs, r, term, trunc, info = env.step(act(env, obs), auto_reset=False)
            prog = info['progress']; rv = reserve(); qb = q_bar()
            prog_max = torch.where(alive, torch.maximum(prog_max, prog), prog_max); res_min = torch.where(alive, torch.minimum(res_min, rv), res_min)
            hit = alive.unsqueeze(1) & (prog.unsqueeze(1) >= grid.unsqueeze(0)) & torch.isnan(res_at)
            res_at = torch.where(hit, rv.unsqueeze(1), res_at)
            for code, flag in ((SUCCESS, info['success']), (JL, info['died_jl']), (LEFT, info['died_drift'] | info['died_coll'] | info['died_ws'] | info['died_tol'])):
                new = flag & alive & (t_end < 0)
                outcome[new] = code; t_end[new] = t + 1
                if code == JL:
                    jl_joint[new] = qb.abs().argmax(1)[new]
            if env.done_persistent.all():
                break
    return dict(outcome=outcome, t_end=t_end, jl_joint=jl_joint, progress=prog_max.clamp(max=1.0), reserve0=res0, reserve_min=res_min, reserve_at=res_at)


def main():
    D = sys.argv[1]; out = f'compose/runs/failure/{D}'; os.makedirs(out, exist_ok=True)
    names = sys.argv[2:] or ['ref_gpm', 'ref_gpm_margin'] + [r.format(D=D) + f'_s{s}' for r in RUNS for s in (0, 1, 2)]
    for name in names:
        if os.path.exists(f'{out}/{name}.npz'):
            continue
        ref = name.startswith('ref_'); cfg = f'compose/configs/{"tr_" + D + "_pen_plane_s0" if ref else name}.yaml'
        if not ref and not os.path.exists(f'compose/runs/{name}/agent_final.pt'):
            print('missing', name); continue
        kw = yaml.safe_load(open(cfg))['env']; kw.pop('kind', None); ag = None; saved = {}; t0 = time.time(); line = []
        for fam in FAMS:
            env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=N, seed=SEED, families=[fam])))
            if ref:
                act = lambda env, obs: law(env, name == 'ref_gpm_margin')
            else:
                if ag is None:
                    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
                    ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev)); ag.eval()
                act = lambda env, obs: ag.actor_mean(obs)
            rec = rollout(env, act)
            saved.update({f'{fam}/{k}': v.cpu().numpy() for k, v in rec.items()})
            o = rec['outcome']; line.append(f'{fam} {float((o == SUCCESS).float().mean()):.3f}/{float((o == JL).float().mean()):.2f}/{float((o == LEFT).float().mean()):.2f}')
        np.savez_compressed(f'{out}/{name}.npz', **saved)
        print(f'{name} ({time.time() - t0:.0f} s)  success/joint limit/left: ' + '  '.join(line), flush=True)


if __name__ == '__main__':
    main()
