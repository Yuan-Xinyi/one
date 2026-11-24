"""What does the interface give without learning, and what does the trained policy add?  On the evaluation tasks of the
transfer study (2048 per family, seed 4242, solvable ones):
  untrained : a freshly initialised policy network (mean action) behind the projection
  random    : a new random direction at every step, full speed, behind the projection
  trained   : the generalist; besides the outcome, the cosine between its executed null-space direction and the unit
              projected progress gradient (the direction of GPM) at every step, and its speed ratio
Saved to compose/runs/failure/interface_<level>.npz.
    python -m compose.study_interface hard
"""
import sys, numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from compose.failure_study import FAMS, N, SEED, dev, Agent, SUCCESS, JL, LEFT

RES_BINS = np.array([0.0, 0.02, 0.05, 0.10, 0.20, 1.01])       # joint-range reserve (smallest 1 - |q_bar|) at the step


def main():
    D = sys.argv[1]; out = {}
    kw = yaml.safe_load(open(f'compose/configs/tr_{D}_gen3_s0.yaml'))['env']; kw.pop('kind', None)
    for name in ['untrained_s0', 'untrained_s1', 'untrained_s2', 'random', f'tr_{D}_gen3_s0', f'tr_{D}_gen3_s1', f'tr_{D}_gen3_s2']:
        line = []
        for fam in FAMS:
            env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=N, seed=SEED, families=[fam])))
            if name != 'random':
                torch.manual_seed(100 + int(name[-1]))
                ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
                if name.startswith('tr_'):
                    ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev))
                ag.eval()
            gen = torch.Generator(device=dev); gen.manual_seed(7)
            env.gen.manual_seed(SEED); obs = env.reset()
            outcome = torch.zeros(N, dtype=torch.long, device=dev); t_end = torch.full((N,), -1, dtype=torch.long, device=dev)
            cos_sum = torch.zeros(N, device=dev); rho_sum = torch.zeros(N, device=dev); n_step = torch.zeros(N, device=dev)
            bins = torch.tensor(RES_BINS, device=dev, dtype=torch.float32); cos_bin = torch.zeros(len(RES_BINS) - 1, device=dev); n_bin = torch.zeros(len(RES_BINS) - 1, device=dev)
            with torch.no_grad():
                for t in range(env.cfg.max_steps):
                    alive = t_end < 0
                    if name == 'random':
                        a = torch.cat([torch.randn((N, env.n), device=dev, generator=gen), torch.ones((N, 1), device=dev)], 1)
                    else:
                        a = ag.actor_mean(obs)
                    P = env._cache[0]; ac = a.clamp(-1, 1); u = ac[:, :env.n]
                    d = (P @ u.unsqueeze(-1)).squeeze(-1); d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-6)
                    c = (d * env._pg_dir).sum(1); rho = 0.5 * (ac[:, env.n] + 1)
                    q_bar = 2 * (env.q - env.lo) / (env.hi - env.lo) - 1; rv = (1 - q_bar.abs()).min(1).values
                    cos_sum += c * alive; rho_sum += rho * alive; n_step += alive
                    k = (torch.bucketize(rv, bins, right=True) - 1).clamp(0, len(RES_BINS) - 2)
                    cos_bin.index_add_(0, k[alive], c[alive]); n_bin.index_add_(0, k[alive], torch.ones_like(c[alive]))
                    obs, r, term, trunc, info = env.step(a, auto_reset=False)
                    for code, flag in ((SUCCESS, info['success']), (JL, info['died_jl']), (LEFT, info['died_drift'])):
                        new = flag & alive; outcome[new] = code; t_end[new] = t + 1
                    if env.done_persistent.all():
                        break
            for k, v in (('outcome', outcome), ('t_end', t_end), ('cos', cos_sum / n_step.clamp_min(1)), ('rho', rho_sum / n_step.clamp_min(1)), ('cos_bin', cos_bin), ('n_bin', n_bin)):
                out[f'{name}/{fam}/{k}'] = v.cpu().numpy()
            o = outcome.cpu().numpy(); line.append(f'{fam[:9]} {np.mean(o == SUCCESS):.2f}')
        print(f'{name:18s} success on all tasks: ' + '  '.join(line), flush=True)
    np.savez_compressed(f'compose/runs/failure/interface_{D}.npz', **out); print('saved')


if __name__ == '__main__':
    main()
