"""Training entry for the compose environment alone (the same steps as drag/train_drag.py for kind 'compose', without the
imports of the other environments, so that it also runs on a machine that has only compose/, the PPO of the IJRR code base
and the kinematics file of the sustained-line-following repository).
    python -m compose.train --config compose/configs/<name>.yaml --out compose/runs/<name> [--snapshots]
--snapshots keeps a copy of the policy at every periodic evaluation (snap_<steps>.pt).
"""
import argparse, csv, os, time
import torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import PPOConfig, Agent, train  # noqa: E402


class CsvLogger:
    def __init__(self, path):
        self.path = path; self.fieldnames = None; self.f = None

    def __call__(self, row):
        if self.f is None:
            self.fieldnames = list(row.keys()); self.f = open(self.path, 'w', newline='')
            self.w = csv.DictWriter(self.f, fieldnames=self.fieldnames, extrasaction='ignore'); self.w.writeheader()
        self.w.writerow({k: row.get(k, '') for k in self.fieldnames}); self.f.flush()


def make_eval_fn(env_kwargs, n_envs, seed):
    eval_env = ComposeEnv(ComposeConfig(**dict(env_kwargs, n_envs=n_envs, seed=seed, start_mode='wp0', eps_cand=0.0)))

    def eval_fn(agent):
        eval_env.gen.manual_seed(seed); obs = eval_env.reset()
        deaths = dict(jl=0, coll=0, ws=0, drift=0); succ = torch.zeros(n_envs, dtype=torch.bool, device=eval_env.device); t0 = time.time()
        with torch.no_grad():
            for _ in range(eval_env.cfg.max_steps):
                obs, r, term, trunc, info = eval_env.step(agent.actor_mean(obs), auto_reset=False)
                succ |= info['success'] & ~eval_env.done_persistent
                for k, key in (('jl', 'died_jl'), ('coll', 'died_coll'), ('ws', 'died_ws'), ('drift', 'died_drift')):
                    deaths[k] += int(info[key].sum())
                if eval_env.done_persistent.all():
                    break
        prog = info['progress']
        stats = {'eval/success': float(succ.float().mean()), 'eval/progress_mean': float(prog.mean()), 'eval/progress_median': float(prog.median()),
                 'eval/died_jl': deaths['jl'], 'eval/died_coll': deaths['coll'], 'eval/died_ws': deaths['ws'], 'eval/died_drift': deaths['drift'],
                 'eval/seconds': round(time.time() - t0, 1)}
        print('[eval] ' + '  '.join(f'{k.split("/")[1]}={v}' for k, v in stats.items()), flush=True)
        return stats
    return eval_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config'); ap.add_argument('--out'); ap.add_argument('--snapshots', action='store_true')
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config)); os.makedirs(args.out, exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(args.out, 'config_resolved.yaml'), 'w'))
    device = torch.device(cfg['env'].get('device', 'cpu')); assert cfg['env'].pop('kind', 'compose') == 'compose'
    env = ComposeEnv(ComposeConfig(**cfg['env'])); ppo_cfg = PPOConfig(**cfg['ppo'])
    agent = Agent(env.obs_dim, env.act_dim, hidden_dim=ppo_cfg.hidden_dim, init_log_std=ppo_cfg.init_log_std, squashed_entropy=ppo_cfg.squashed_entropy).to(device)
    train_log = CsvLogger(os.path.join(args.out, 'train_log.csv')); eval_log = CsvLogger(os.path.join(args.out, 'eval_log.csv')); t_start = time.time()

    def log_fn(row):
        if 'eval_at_step' in row:
            eval_log(row)
            if args.snapshots:
                torch.save(agent.state_dict(), os.path.join(args.out, f'snap_{int(row["eval_at_step"]):010d}.pt'))
            return
        train_log(row)
        if row['update'] % 10 == 0:
            sps = row['global_step'] / max(time.time() - t_start, 1e-9)
            print(f"upd {row['update']:>5d}  step {row['global_step']:>9d}  ep_rew {row.get('episode/reward_mean', float('nan')):.3f}  "
                  f"ep_len {row.get('episode/length_mean', float('nan')):.1f}  kl {row['train/approx_kl']:.4f}  sigma {row['train/sigma_mean']:.2f}  {sps:,.0f} sps", flush=True)

    train(ppo_cfg, env, device, eval_fn=make_eval_fn(cfg['env'], cfg['train']['eval_n_envs'], cfg['train']['eval_seed']), eval_every=cfg['train']['eval_every'],
          log_fn=log_fn, ckpt_path=os.path.join(args.out, 'agent.pt'), ckpt_every_n_updates=cfg['train']['ckpt_every_n_updates'], agent=agent)
    torch.save(agent.state_dict(), os.path.join(args.out, 'agent_final.pt'))
    print(f'done in {(time.time() - t_start) / 60:.1f} min -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
