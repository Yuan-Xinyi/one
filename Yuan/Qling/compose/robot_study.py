"""Cross-robot study: every controller of a robot on the eight equality families (2048 tasks per family, seed 4242), with
the per-task record of compose/failure_study.py (outcome, step of the end, limiting joint, progress, joint-range reserve).
    python -m compose.robot_study <xarm7|cobotta|luna> <std|hard> [names ...]
Controllers without learning:
  ref_gpm          unit projected progress gradient, full speed
  ref_gpm_margin   + 0.3 * unit projected gradient of the soft minimum of the joint-limit margins (weight and temperature
                   0.1 chosen on the xArm7, compose/study_gpm_margin.py)
  ref_layer        GPM behind the correction layer: the joint limits as inequality channels, the velocity corrected by the
                   smallest change that keeps every near-active channel (the oracle configuration of the transfer study)
  ref_layer_n<k>   the same with a piecewise-constant random null-space direction added (diversity for the solvable set)
Trained: every finished run rb_<robot>_<level>_*, rbatacom_*, rbe2e_*, rblayer_* (the other xArm7 runs: failure_study.py).
  <run>+layer      a trained policy executed behind the same correction layer, without retraining (its observation is
                   unchanged: only the executed velocity is corrected), e.g. tr_hard_gen3_s0+layer on the xArm7
Saved to compose/runs/robots/<robot>/<level>/<name>.npz; a finished file is skipped.
"""
import glob, os, sys, time
import numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from compose.failure_study import rollout, FAMS, N, SEED, dev, Agent, SUCCESS, JL, LEFT
from compose.robots import env_kwargs

LAYER = dict(ineq_obs='topk', obs_drift=True, ineq_clip=True, clip_k=8, clip_margin=0.1, clip_jl=True, clip_check=3, clip_passes=4)
CLIP = {k: v for k, v in LAYER.items() if k.startswith('clip') or k == 'ineq_clip'}


def make_law(kind, noise_seed=0, k=0.3, tau=0.1, noise=0.7, hold=20):
    gen = torch.Generator(device=dev); gen.manual_seed(1000 + noise_seed); st = dict(t=0, z=None)

    def act(env, obs):
        P = env._cache[0]; p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J)
        d = (P @ gphi.unsqueeze(-1)).squeeze(-1); unit = lambda v: v / v.norm(dim=1, keepdim=True).clamp_min(1e-6)
        if kind == 'margin':
            q_bar = 2 * (env.q - env.lo) / (env.hi - env.lo) - 1
            g_jl = torch.diag_embed(-torch.sign(q_bar) * 2 / (env.hi - env.lo))
            g = (P @ (torch.softmax(-(1 - q_bar.abs()) / tau, dim=1).unsqueeze(-1) * g_jl).sum(1).unsqueeze(-1)).squeeze(-1)
            d = unit(d) + k * unit(g)
        if noise_seed > 0:
            if st['t'] % hold == 0:
                st['z'] = torch.randn((d.shape[0], env.n), device=dev, generator=gen)
            d = unit(d) + noise * unit((P @ st['z'].unsqueeze(-1)).squeeze(-1))
        st['t'] += 1
        return torch.cat([d / d.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((d.shape[0], 1), device=dev)], 1)
    return act


def main():
    rob, D = sys.argv[1], sys.argv[2]; out = f'compose/runs/robots/{rob}/{D}'; os.makedirs(out, exist_ok=True)
    trained = sorted(os.path.basename(os.path.dirname(f)) for pat in ('rb', 'rbatacom', 'rbe2e', 'rblayer') for f in glob.glob(f'compose/runs/{pat}_{rob}_{D}_*/agent_final.pt'))
    names = sys.argv[3:] or ['ref_gpm', 'ref_gpm_margin', 'ref_layer', 'ref_layer_n1', 'ref_layer_n2', 'ref_layer_n3'] + trained
    for name in names:
        if os.path.exists(f'{out}/{name}.npz'):
            continue
        if name.startswith('ref_'):
            kw = dict(env_kwargs(rob, D), **(LAYER if 'layer' in name else {})); ag = None
        else:
            run = name.replace('+layer', '')
            kw = yaml.safe_load(open(f'compose/configs/{run}.yaml'))['env']; kw.pop('kind', None); ag = None
            kw = dict(kw, **CLIP) if name.endswith('+layer') else kw
        saved = {}; t0 = time.time(); line = []
        for fam in FAMS:
            env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=N, seed=SEED, families=[fam], device=dev)))
            if name.startswith('ref_'):
                act = make_law('margin' if name == 'ref_gpm_margin' else 'progress', noise_seed=int(name[-1]) if '_n' in name else 0)
            else:
                if ag is None:
                    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
                    ag.load_state_dict(torch.load(f'compose/runs/{run}/agent_final.pt', map_location=dev)); ag.eval()
                act = lambda env, obs: ag.actor_mean(obs)
            rec = rollout(env, act)
            saved.update({f'{fam}/{k}': v.cpu().numpy() for k, v in rec.items()})
            o = rec['outcome']; line.append(f'{fam[:9]} {float((o == SUCCESS).float().mean()):.3f}/{float((o == JL).float().mean()):.2f}/{float((o == LEFT).float().mean()):.2f}')
        np.savez_compressed(f'{out}/{name}.npz', **saved)
        print(f'{rob} {D} {name} ({time.time() - t0:.0f} s)  success/joint limit/left: ' + '  '.join(line), flush=True)


if __name__ == '__main__':
    main()
