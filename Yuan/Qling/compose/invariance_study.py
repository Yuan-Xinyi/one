"""The SAME tasks under two descriptions: the pen tip on a line, and the pen tip on two planes whose intersection is that
line (random dihedral angle 30-150 deg).  Start configuration, line and progress direction are identical; only the rows
that describe the constraint differ.  For every controller the two descriptions are rolled out in lockstep and compared:
outcome under each, the largest joint-space distance between the two executions while both run, and (seed 0) the
histories of the constraint residual and of the tip.  Saved to compose/runs/failure/invariance_<level>.npz.
    python -m compose.invariance_study std            # the line against two planes
    python -m compose.invariance_study std three      # the line against three planes through it: three rows of rank two
                                                      # (a redundant description), saved to invariance_<level>_three.npz
    python -m compose.invariance_study std three pinv # the same with the truncated pseudo-inverse (ComposeConfig.pinv_rtol)
"""
import math, sys, numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from compose.failure_study import law, N, SEED, dev, Agent, SUCCESS, JL, LEFT

RUNS = ['tr_{D}_gen3', 'e2e_{D}_gen3_tol20', 'task_{D}_gen3_tol20', 'atacom_{D}_gen3']


class TwoPlaneEnv(ComposeEnv):
    """pen_line tasks, each line re-described as two planes through it."""

    def _sample_tasks(self, rows):
        super()._sample_tasks(rows)
        g2 = torch.Generator(device='cpu').manual_seed(977); n = rows.shape[0]; dv = self.device       # its own stream: the tasks stay those of pen_line
        d = self.s_dir[rows, 0]; r = self._unit(torch.randn((n, 3), generator=g2).to(dv))
        n1 = self._unit(torch.cross(d, r, dim=-1)); n1p = torch.cross(d, n1, dim=-1)
        th = torch.deg2rad(30 + 120 * torch.rand((n,), generator=g2).to(dv)).unsqueeze(1)
        n2 = torch.cos(th) * n1 + torch.sin(th) * n1p
        self.p_act[rows, 1] = True; self.r_tool[rows, 1] = self.r_tool[rows, 0]
        self.eq_type[rows, 0] = 1; self.eq_type[rows, 1] = 1
        self.s_pt[rows, 1] = self.s_pt[rows, 0]; self.s_dir[rows, 0] = n1; self.s_dir[rows, 1] = n2


class ThreePlaneEnv(TwoPlaneEnv):
    """pen_line tasks, each line re-described as three planes through it (redundant: three rows, rank two)."""

    def _sample_tasks(self, rows):
        super()._sample_tasks(rows)
        g3 = torch.Generator(device='cpu').manual_seed(978); n = rows.shape[0]; dv = self.device
        n1 = self.s_dir[rows, 0]; d = self._unit(torch.cross(n1, self.s_dir[rows, 1], dim=-1))
        th = torch.deg2rad(20 + 140 * torch.rand((n,), generator=g3).to(dv)).unsqueeze(1)
        self.p_act[rows, 2] = True; self.r_tool[rows, 2] = self.r_tool[rows, 0]; self.eq_type[rows, 2] = 1
        self.s_pt[rows, 2] = self.s_pt[rows, 0]; self.s_dir[rows, 2] = torch.cos(th) * n1 + torch.sin(th) * torch.cross(d, n1, dim=-1)


def main():
    D = sys.argv[1] if len(sys.argv) > 1 else 'std'; out = {}
    desc = sys.argv[2] if len(sys.argv) > 2 else 'two'; other = dict(two=TwoPlaneEnv, three=ThreePlaneEnv)[desc]
    pinv = len(sys.argv) > 3 and sys.argv[3] == 'pinv'          # truncated pseudo-inverse in both environments
    names = ['ref_gpm'] + [r.format(D=D) + f'_s{s}' for r in RUNS for s in (0, 1, 2)]
    for name in names:
        ref = name.startswith('ref_'); kw = yaml.safe_load(open(f'compose/configs/{"tr_" + D + "_pen_plane_s0" if ref else name}.yaml'))['env']; kw.pop('kind', None)
        envs = [cls(ComposeConfig(**dict(kw, n_envs=N, seed=SEED, families=['pen_line'], pinv_rtol=1e-4 if pinv else 0.0))) for cls in (ComposeEnv, other)]
        if ref:
            act = lambda env, obs: law(env, False)
        else:
            ag = Agent(envs[0].obs_dim, envs[0].act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
            ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev)); ag.eval()
            act = lambda env, obs: ag.actor_mean(obs)
        obs = []
        for e in envs:
            e.gen.manual_seed(SEED); obs.append(e.reset())
        assert torch.allclose(envs[0].q, envs[1].q) and torch.allclose(envs[0].prog_dir, envs[1].prog_dir)
        T = envs[0].cfg.max_steps; outcome = torch.zeros((2, N), dtype=torch.long, device=dev); t_end = torch.full((2, N), -1, dtype=torch.long, device=dev)
        dq = torch.zeros(N, device=dev); resid = torch.full((2, N, T), float('nan'), device=dev); tip = torch.full((2, N, T, 3), float('nan'), device=dev); prog = torch.zeros((2, N, T), device=dev)
        d = envs[0].s_dir[:, 0].clone(); c = envs[0].s_pt[:, 0].clone()          # the line itself: the residual is measured against it under both descriptions
        with torch.no_grad():
            for t in range(T):
                for k, e in enumerate(envs):
                    alive = t_end[k] < 0
                    obs[k], r, term, trunc, info = e.step(act(e, obs[k]), auto_reset=False)
                    p, R, J = e._fk(e.q); off = p - c; off = off - (off * d).sum(-1, keepdim=True) * d
                    resid[k, :, t] = torch.where(alive, off.norm(dim=-1), resid[k, :, t]); tip[k, :, t] = torch.where(alive.unsqueeze(1), p, tip[k, :, t]); prog[k, :, t] = info['progress']
                    for code, flag in ((SUCCESS, info['success']), (JL, info['died_jl']), (LEFT, info['died_drift'])):
                        new = flag & alive; outcome[k][new] = code; t_end[k][new] = t + 1
                both = (t_end[0] < 0) & (t_end[1] < 0)
                dq = torch.where(both, torch.maximum(dq, (envs[0].q - envs[1].q).abs().amax(1)), dq)
        o = outcome.cpu().numpy(); out[name + '/outcome'] = o; out[name + '/t_end'] = t_end.cpu().numpy(); out[name + '/dq'] = dq.cpu().numpy()
        if name.endswith('_s0') or ref:
            out[name + '/resid'] = resid.cpu().numpy().astype(np.float32); out[name + '/tip'] = tip.cpu().numpy().astype(np.float32); out[name + '/prog'] = prog.cpu().numpy().astype(np.float32)
        print(f'{name:26s} line {np.mean(o[0] == SUCCESS):.3f}  {desc} planes {np.mean(o[1] == SUCCESS):.3f} (left the line {np.mean(o[1] == LEFT):.3f})  same outcome {np.mean(o[0] == o[1]):.3f}  '
              f'largest joint distance between the two executions: median {np.median(dq.cpu().numpy()):.2e} rad, 95% {np.percentile(dq.cpu().numpy(), 95):.2e} rad', flush=True)
    np.savez_compressed(f'compose/runs/failure/invariance_{D}{"" if desc == "two" else "_" + desc}{"_pinv" if pinv else ""}.npz', **out); print('saved')


if __name__ == '__main__':
    main()
