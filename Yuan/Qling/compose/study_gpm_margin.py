"""Is GPM with a joint-limit term weak only because its weight was not tuned?  Sweep of the weight k of the limit term and
of the temperature tau of the soft minimum of the joint-limit margins, on the evaluation tasks of the transfer study
(2048 per family, seed 4242).  Direction: unit P grad Phi + k * unit P grad softmin_tau(margins), full speed.
Per-task success saved to compose/runs/failure/gpm_margin_<level>.npz under '<k>_<tau>/<family>'.
    python -m compose.study_gpm_margin hard
"""
import sys, numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from compose.failure_study import FAMS, N, SEED, dev

KS = (0.1, 0.3, 1.0, 3.0); TAUS = (0.03, 0.1, 0.3)


def law(env, k, tau):
    P = env._cache[0]; p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J)
    d = (P @ gphi.unsqueeze(-1)).squeeze(-1)
    q_bar = 2 * (env.q - env.lo) / (env.hi - env.lo) - 1
    m_jl = 1 - q_bar.abs(); g_jl = torch.diag_embed(-torch.sign(q_bar) * 2 / (env.hi - env.lo))
    g_soft = (P @ (torch.softmax(-m_jl / tau, dim=1).unsqueeze(-1) * g_jl).sum(1).unsqueeze(-1)).squeeze(-1)
    d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-6) + k * g_soft / g_soft.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return torch.cat([d / d.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((d.shape[0], 1), device=dev)], 1)


def main():
    D = sys.argv[1]; out = {}
    kw = yaml.safe_load(open(f'compose/configs/tr_{D}_pen_plane_s0.yaml'))['env']; kw.pop('kind', None)
    for k in KS:
        for tau in TAUS:
            line = []
            for fam in FAMS:
                env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=N, seed=SEED, families=[fam])))
                env.gen.manual_seed(SEED); env.reset(); succ = torch.zeros(N, dtype=torch.bool, device=dev); jl = torch.zeros(N, dtype=torch.bool, device=dev)
                with torch.no_grad():
                    for t in range(env.cfg.max_steps):
                        _, _, _, _, info = env.step(law(env, k, tau), auto_reset=False); succ |= info['success']; jl |= info['died_jl']
                        if env.done_persistent.all():
                            break
                out[f'{k}_{tau}/{fam}'] = succ.cpu().numpy(); out[f'{k}_{tau}/{fam}/jl'] = jl.cpu().numpy(); line.append(f'{float(succ.float().mean()):.3f}')
            print(f'k {k} tau {tau}: success on all tasks ' + ' '.join(line), flush=True)
    np.savez_compressed(f'compose/runs/failure/gpm_margin_{D}.npz', **out); print('saved')


if __name__ == '__main__':
    main()
