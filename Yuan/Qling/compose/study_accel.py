"""Execution under a joint acceleration bound: every task starts at rest and the commanded joint velocity may change by at
most acc_max * dt per step (ComposeConfig.acc_max), with the policies unchanged (trained without the bound).  Evaluation
tasks of the transfer study (2048 per family, seed 4242); per-task success saved to
compose/runs/failure/accel_<level>.npz under '<controller>/<acc>/<family>'.
    python -m compose.study_accel hard
"""
import sys, numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from compose.failure_study import law, FAMS, N, SEED, dev, Agent

ACCS = (20.0, 10.0, 5.0)        # rad/s^2; the xArm7 is specified with 20 rad/s^2 (1145 deg/s^2)


def main():
    D = sys.argv[1]; out = {}
    for name in ['ref_gpm'] + [f'tr_{D}_gen3_s{s}' for s in (0, 1, 2)] + [f'atacom_{D}_gen3_s0']:
        ref = name.startswith('ref_'); kw = yaml.safe_load(open(f'compose/configs/{"tr_" + D + "_pen_plane_s0" if ref else name}.yaml'))['env']; kw.pop('kind', None); ag = None
        for acc in ACCS:
            line = []
            for fam in FAMS:
                env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=N, seed=SEED, families=[fam], acc_max=acc)))
                if not ref and ag is None:
                    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
                    ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev)); ag.eval()
                env.gen.manual_seed(SEED); obs = env.reset(); succ = torch.zeros(N, dtype=torch.bool, device=dev); jl = torch.zeros(N, dtype=torch.bool, device=dev); left = torch.zeros(N, dtype=torch.bool, device=dev)
                with torch.no_grad():
                    for t in range(env.cfg.max_steps):
                        obs, r, term, trunc, info = env.step(law(env, False) if ref else ag.actor_mean(obs), auto_reset=False)
                        succ |= info['success']; jl |= info['died_jl']; left |= info['died_drift']
                        if env.done_persistent.all():
                            break
                for k, v in (('', succ), ('/jl', jl), ('/left', left)):
                    out[f'{name}/{acc}/{fam}{k}'] = v.cpu().numpy()
                line.append(f'{float(succ.float().mean()):.3f}')
            print(f'{name:22s} acc {acc:5.1f}: success on all tasks ' + ' '.join(line), flush=True)
        np.savez_compressed(f'compose/runs/failure/accel_{D}.npz', **out)
    print('saved')


if __name__ == '__main__':
    main()
