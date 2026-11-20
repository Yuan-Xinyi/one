"""State-coverage check for the transfer-order study (a reviewer's alternative explanation: the tight test family
produces observations the loose-trained policy never saw).  For a policy trained on family f_tr: collect the
observations of its own rollouts on f_tr (reference distribution), then on every test family, and report how far
the test observations fall outside the reference: mean Mahalanobis distance (per dimension, regularised
covariance) and the fraction of observations with some coordinate more than 4 reference standard deviations out.
    python -m compose.transfer_coverage --diff std --seed 0
"""
import argparse, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument('--diff', default='std'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--n', type=int, default=512)
ap.add_argument('--tags', nargs='*', default=['pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line']); ap.add_argument('--families', nargs='*', default=['pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line'])
args = ap.parse_args(); dev = 'cuda'


def collect(ag, kw, fam):
    env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=args.n, seed=4242, families=[fam]))); env.gen.manual_seed(4242); obs = env.reset(); O = []
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            alive = ~env.done_persistent & ~env.succ_latch
            if t % 4 == 0: O.append(obs[alive])
            obs, r, te, tr, info = env.step(ag.actor_mean(obs), auto_reset=False)
            if env.done_persistent.all(): break
    return torch.cat(O), float(env.succ_latch.float().mean())


print('| trained on | tested on | success | mean Mahalanobis / sqrt(dim) | fraction with a coordinate > 4 sd |'); print('|---|---|---|---|---|')
for tag in args.tags:
    name = f'tr_{args.diff}_{tag}_s{args.seed}'; kw = yaml.safe_load(open(f'compose/configs/{name}.yaml'))['env']; kw.pop('kind', None)
    env0 = ComposeEnv(ComposeConfig(**dict(kw, n_envs=8)))
    ag = Agent(env0.obs_dim, env0.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
    ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev)); ag.eval()
    ref, _ = collect(ag, kw, tag); mu = ref.mean(0); sd = ref.std(0).clamp_min(1e-3)
    C = torch.cov(((ref - mu) / sd).T) + 0.05 * torch.eye(ref.shape[1], device=dev); Ci = torch.linalg.inv(C)
    for fam in args.families:
        X, succ = collect(ag, kw, fam); Z = (X - mu) / sd
        mah = torch.sqrt(((Z @ Ci) * Z).sum(1) / Z.shape[1]).mean(); out = (Z.abs() > 4).any(1).float().mean()
        print(f'| {tag} | {fam} | {succ:.3f} | {float(mah):.2f} | {float(out):.3f} |', flush=True)
