"""Transfer against training time: every saved copy of a pen-plane specialist (runs snap_<level>_pen_plane_s<seed>,
compose/train.py --snapshots) evaluated on its own family and on the tighter ones (2048 tasks per family, seed 4242).
Per-task success saved to compose/runs/failure/snap/<run>_<steps>.npz; finished files are skipped.
    python -m compose.snap_eval [level ...]
"""
import glob, os, sys, numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from compose.failure_study import N, SEED, dev, Agent

FAMS = ['pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line']


def main():
    os.makedirs('compose/runs/failure/snap', exist_ok=True)
    for D in (sys.argv[1:] or ['std', 'hard']):
        envs = {}
        for snap in sorted(glob.glob(f'compose/runs/snap_{D}_pen_plane_s*/snap_*.pt')):
            run = os.path.basename(os.path.dirname(snap)); steps = int(os.path.basename(snap)[5:-3]); dst = f'compose/runs/failure/snap/{run}_{steps:010d}.npz'
            if os.path.exists(dst):
                continue
            kw = yaml.safe_load(open(f'compose/configs/{run}.yaml'))['env']; kw.pop('kind', None); out = {}; ag = None
            for fam in FAMS:
                env = envs.setdefault(fam, ComposeEnv(ComposeConfig(**dict(kw, n_envs=N, seed=SEED, families=[fam]))))
                if ag is None:
                    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
                    ag.load_state_dict(torch.load(snap, map_location=dev)); ag.eval()
                env.gen.manual_seed(SEED); obs = env.reset(); succ = torch.zeros(N, dtype=torch.bool, device=dev); jl = torch.zeros(N, dtype=torch.bool, device=dev)
                with torch.no_grad():
                    for t in range(env.cfg.max_steps):
                        obs, r, term, trunc, info = env.step(ag.actor_mean(obs), auto_reset=False); succ |= info['success']; jl |= info['died_jl']
                        if env.done_persistent.all():
                            break
                out[fam] = succ.cpu().numpy(); out[fam + '/jl'] = jl.cpu().numpy()
            np.savez_compressed(dst, **out)
            print(f'{run} {steps:>10d}: ' + '  '.join(f'{f} {out[f].mean():.3f}' for f in FAMS), flush=True)


if __name__ == '__main__':
    main()
