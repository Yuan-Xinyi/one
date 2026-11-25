"""A constraint composed from five basic constraints of two kinds, run without retraining (motivation figure).

A flat pad wipes around a pipe that stands on a dome: its face stays on the dome and one of its edges stays against the pipe.
    three points of the pad on a sphere                      (3 rows, face contact with the dome)
    the two corners of one edge on a cylinder                (2 rows, the edge against the pipe: path and heading)
The pad is left with one direction of motion.  None of the trained policies has seen five tool-point slots, a sphere together
with a cylinder, or this stack of rows.

    python -m compose.demo_composed                                  # success of the trained policies and of GPM
    python -m compose.demo_composed --record tr_std_brush_line_s0 --out compose/runs/demo_composed.npz
"""
import argparse, math
import numpy as np, torch, yaml
import compose.env as ce
ce.MAXP = 5                      # five tool-point slots; the observation of the proposed interface does not depend on the number
from compose.env import ComposeEnv, ComposeConfig  # noqa: E402
from drag.ijrr_root import add_ijrr_path  # noqa: E402
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402


class ComposedEnv(ComposeEnv):
    """Starts are sampled as for pen_plane; the sets are then placed through the tool points of the start configuration."""
    rho_rng = (0.32, 0.50)       # dome radius [m]
    rp_rng = (0.13, 0.17)        # radius of the cylinder through the two corners [m] (the progress angle L0 / r stays below pi)
    beta_max = math.radians(20)  # tilt of the pipe axis from the dome normal at the start
    pad_half = 0.06              # half edge length of the pad [m]
    pipe_h = 0.10                # height of the drawn pipe above the pad [m] (clearance check and rendering)
    loop = False                 # full turn around the pipe: the pipe axis passes the dome centre at the distance ecc, progress angle unwrapped
    ecc_rng = (0.03, 0.08)       # [m]

    def _sample_tasks(self, rows):
        super()._sample_tasks(rows)
        dev = self.device; n = rows.shape[0]; g = self.gen; h = self.pad_half
        U = lambda lo, hi: lo + (hi - lo) * torch.rand((n,), generator=g).to(dev)
        p, R, J = self._fk(self.q[rows])
        xx, yy, zz = R[:, :, 0], R[:, :, 1], R[:, :, 2]
        # slots 0, 1: the corners of the edge y = -h (on the cylinder); slots 2, 3, 4: the same corners and the middle of the opposite edge (on the sphere)
        loc = torch.tensor([[-h, -h, 0], [h, -h, 0], [-h, -h, 0], [h, -h, 0], [0, h, 0]], device=dev)
        r_tool = loc.unsqueeze(0).repeat(n, 1, 1)
        eq_type = torch.tensor([4, 4, 3, 3, 3], device=dev).repeat(n, 1)
        p_act = torch.ones((n, ce.MAXP), dtype=torch.bool, device=dev)
        # dome: centre on the normal of the pad through the circumcentre (0, -h/4) of the three points, circumradius 1.25 h
        rho = U(*self.rho_rng)
        c_s = p - 0.25 * h * yy + (rho ** 2 - (1.25 * h) ** 2).sqrt().unsqueeze(1) * zz
        # pipe: axis in the symmetry plane of the edge, tilted from the pad normal; the pad lies outside the pipe
        beta = U(-self.beta_max, self.beta_max); rp = U(*self.rp_rng)
        if self.loop:            # in the plane (y, z) of the pad: distance of the dome centre from the axis = 0.75 h cos(beta) + q - d sin(beta) = ecc
            d = (rho ** 2 - (1.25 * h) ** 2).sqrt(); q_ = (rp ** 2 - h ** 2).sqrt(); ecc = U(*self.ecc_rng) * torch.where(torch.rand((n,), generator=g).to(dev) < 0.5, -1.0, 1.0)
            beta = torch.asin((q_ - ecc) / (d ** 2 + (0.75 * h) ** 2).sqrt()) + torch.atan(0.75 * h / d)
        ax = torch.cos(beta).unsqueeze(1) * zz + torch.sin(beta).unsqueeze(1) * yy
        n_out = self._unit(torch.cross(ax, xx, dim=-1)); n_out = n_out * torch.sign((n_out * yy).sum(-1, keepdim=True))
        c_c = p - h * yy - (rp ** 2 - h ** 2).sqrt().unsqueeze(1) * n_out
        s_pt = torch.zeros((n, ce.MAXP, 3), device=dev); s_dir = torch.zeros((n, ce.MAXP, 3), device=dev); s_rad = torch.zeros((n, ce.MAXP), device=dev)
        s_pt[:, :2] = c_c.unsqueeze(1); s_dir[:, :2] = ax.unsqueeze(1); s_rad[:, :2] = rp.unsqueeze(1)
        s_pt[:, 2:] = c_s.unsqueeze(1); s_rad[:, 2:] = rho.unsqueeze(1)
        sgn = torch.where(torch.rand((n,), generator=g).to(dev) < 0.5, -1.0, 1.0)
        self.r_tool[rows] = r_tool; self.p_act[rows] = p_act; self.eq_type[rows] = eq_type
        self.s_pt[rows] = s_pt; self.s_dir[rows] = s_dir; self.s_rad[rows] = s_rad
        self.prog_type[rows] = 1; self.prog_c[rows] = c_c; self.prog_dir[rows] = ax * sgn.unsqueeze(1); self.prog_scale[rows] = rp
        x0 = p + torch.einsum('bij,j->bi', R, loc[0]); r0 = x0 - c_c
        self.prog_e1[rows] = self._unit(r0 - (r0 * self.prog_dir[rows]).sum(-1, keepdim=True) * self.prog_dir[rows])
        self.phi0[rows] = self._phi_of(x0, rows); self.phi[rows] = self.phi0[rows]; self.phi_prev[rows] = self.phi[rows]
        if not hasattr(self, '_raw'):
            self._raw = torch.zeros(self.cfg.n_envs, device=dev); self._acc = torch.zeros(self.cfg.n_envs, device=dev)
        self._raw[rows] = self.phi0[rows]; self._acc[rows] = self.phi0[rows]

    def _phi_of(self, x0, idx=None):
        raw = super()._phi_of(x0, idx)
        if idx is not None or not self.loop or not hasattr(self, '_raw'):
            return raw
        per = 2 * math.pi * self.prog_scale                      # unwrap the progress angle (arc length units) across +-pi
        dlt = torch.remainder(raw - self._raw + 0.5 * per, per) - 0.5 * per
        self._acc = self._acc + dlt; self._raw = raw
        return self._acc


def rollout(env, ag, n, seed, keep=False):
    env.gen.manual_seed(seed); obs = env.reset()
    succ = torch.zeros(n, dtype=torch.bool, device=env.device); t_succ = torch.full((n,), -1, device=env.device)
    dj = dd = 0; qs = [env.q.clone()]; rank = None
    with torch.no_grad():
        A = env._cache[2]; rank = torch.linalg.matrix_rank(A, tol=1e-3).float().mean().item()
        for t in range(env.cfg.max_steps):
            if ag is not None:
                a = ag.actor_mean(obs)
            else:               # GPM: unit projected progress direction at full speed
                P = env._cache[0]; p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J)
                d = (P @ gphi.unsqueeze(-1)).squeeze(-1)
                a = torch.cat([d / d.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((n, 1), device=env.device)], 1)
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            new = info['success'] & ~succ; t_succ[new] = t + 1; succ |= info['success']
            dj += int(info['died_jl'].sum()); dd += int(info['died_drift'].sum())
            if keep:
                qs.append(env.q.clone())
            if env.done_persistent.all():
                break
    return succ, t_succ, dj / n, dd / n, rank, qs


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=2048); ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--policies', nargs='*', default=['tr_std_brush_line', 'tr_std_gen3', 'tr_std_gen4', 'tr_std_gen5', 'tr_std_face_line', 'tr_std_pen_plane'])
    ap.add_argument('--record', default=None, help='run name (with seed) whose successful episode is saved'); ap.add_argument('--out', default='compose/runs/demo_composed.npz')
    ap.add_argument('--pick', type=int, default=-1, help='environment index to record (default: chosen by the view criteria)')
    ap.add_argument('--loop', action='store_true', help='a full turn around the pipe (L0 = circumference of the cylinder, 400 steps)')
    args = ap.parse_args()
    kw = yaml.safe_load(open('compose/configs/tr_std_pen_plane_s0.yaml'))['env']; kw.pop('kind', None)
    if args.loop:
        ComposedEnv.loop = True; ComposedEnv.rp_rng = (0.15, 0.15); ComposedEnv.rho_rng = (0.40, 0.55); kw.update(L0=2 * math.pi * 0.15, max_steps=400)
    env = ComposedEnv(ComposeConfig(**dict(kw, n_envs=args.n, seed=args.seed, families=['pen_plane'])))
    load = lambda name: (lambda ag: (ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location='cuda')), ag.eval(), ag)[2])(
        Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to('cuda'))
    if args.record is None:
        union = torch.zeros(args.n, dtype=torch.bool, device='cuda'); res = {}
        s, _, dj, dd, rank, _ = rollout(env, None, args.n, args.seed); res['GPM'] = [s]; union |= s
        print(f'mean rank of the stacked rows {rank:.2f}')
        for pol in args.policies:
            res[pol] = []
            for sd in (0, 1, 2):
                s, _, dj, dd, _, _ = rollout(env, load(f'{pol}_s{sd}'), args.n, args.seed); res[pol].append(s); union |= s
        print(f'solved by at least one controller: {union.float().mean():.3f}')
        for k, v in res.items():
            a = np.array([float(s.float().mean()) for s in v]); b = np.array([float(s[union].float().mean()) for s in v])
            print(f'  {k:22s} all tasks {a.mean():.3f}   solvable tasks {b.mean():.3f} +- {b.std():.3f}')
    else:
        succ, t_succ, _, _, _, qs = rollout(env, load(args.record), args.n, args.seed, keep=True)
        p0, R0, _ = env._fk(qs[0]); down = -R0[:, 2, 2]                      # tool axis pointing down
        c_s = env.s_pt[:, 2]; front = p0[:, 0]
        rho = env.s_rad[:, 2]; fz = env.cfg.floor_z
        near = torch.stack([c_s[:, 0].clamp(-0.16, 0.16), c_s[:, 1].clamp(-0.16, 0.16), c_s[:, 2].clamp(fz, 0.0)], 1)   # closest point of the pedestal
        clear = (c_s - near).norm(dim=1) - rho
        ok = succ & (down > 0.8) & (front > 0.25) & (clear > 0.03) & (c_s[:, 2] - rho < fz + 0.05)   # tool pointing down, dome on the floor clear of the pedestal
        if args.loop:        # pipe close to the vertical instead
            up = (env.s_dir[:, 0] * torch.sign(((p0 - c_s) * env.s_dir[:, 0]).sum(-1, keepdim=True)))[:, 2]
            ok = succ & (up > 0.93) & (clear > 0.03) & (c_s[:, 2] - rho < fz + 0.10); down = up
        # clearance of the arm (capsule model, tool excluded) from the dome and from the drawn pipe over the whole episode
        cand = ok.nonzero().squeeze(1); Qc = torch.stack(qs)[:, cand]; Tn, K = Qc.shape[:2]; arm = torch.full((args.n,), -9.0, device='cuda')
        pts, link, rad, _ = env.coll.points(env.kin.link_transforms(Qc.reshape(-1, 7))); pts = pts.reshape(Tn, K, -1, 3)
        rad_d = torch.where(link == 7, torch.zeros_like(rad), rad)               # towards the dome the gripper narrows to the pad
        cs_, rho_, cc_, ax_, rp_ = c_s[cand], rho[cand], env.s_pt[cand, 0], env.s_dir[cand, 0], env.s_rad[cand, 0]
        o = torch.where(((p0[cand] - cs_) * ax_).sum(-1, keepdim=True) < 0, -ax_, ax_); top = cc_ + ((p0[cand] - cc_) * o).sum(-1, keepdim=True) * o
        d_dome = (pts - cs_[None, :, None]).norm(dim=-1) - rho_[None, :, None] - rad_d
        rel = pts - top[None, :, None]; sx = (rel * o[None, :, None]).sum(-1); radial = (rel - sx.unsqueeze(-1) * o[None, :, None]).norm(dim=-1)
        r_pipe = (rp_ ** 2 - ComposedEnv.pad_half ** 2).sqrt()[None, :, None]; over = (sx - ComposedEnv.pipe_h).clamp_min(0)
        d_pipe = torch.where(over > 0, ((radial - r_pipe).clamp_min(0) ** 2 + over ** 2).sqrt(), radial - r_pipe) - rad
        live = (torch.arange(Tn, device='cuda')[:, None] <= t_succ[cand][None]).unsqueeze(-1)
        arm[cand] = torch.minimum(d_dome, d_pipe).masked_fill(~live, 9.0).amin(dim=(0, 2))
        for j in cand[arm[cand] > 0.01].tolist()[:40]:
            print(f'  env {j}: steps {int(t_succ[j])} p0 {p0[j].cpu().numpy().round(2)} dome c {c_s[j].cpu().numpy().round(2)} rho {float(rho[j]):.2f} rc {float(env.s_rad[j, 0]):.2f} '
                  f'down {float(down[j]):.2f} clear {float(clear[j]):.2f} arm clearance {float(arm[j]):.3f}')
        print(f'success {int(succ.sum())}/{args.n}, candidates for the view {int(ok.sum())}: {ok.nonzero().squeeze(1)[:20].tolist()}')
        i = args.pick if args.pick >= 0 else int(cand[arm[cand].argmax()])
        T = int(t_succ[i]) + 1; Q = torch.stack(qs)[:T + 1, i].cpu().numpy()
        f = lambda v: v[i].cpu().numpy()
        np.savez(args.out, q=Q, r_tool=f(env.r_tool), p_act=f(env.p_act), eq_type=f(env.eq_type), s_pt=f(env.s_pt), s_dir=f(env.s_dir), s_rad=f(env.s_rad),
                 prog_dir=f(env.prog_dir), prog_c=f(env.prog_c), prog_type=1, L0=env.cfg.L0, tcp_offset=env.cfg.tcp_offset, dt=env.cfg.dt, family='composed', pipe_h=ComposedEnv.pipe_h)
        print(f'recorded env {i}: {T} steps, start tool position {p0[i].cpu().numpy().round(3)}, dome centre {f(env.s_pt)[2].round(3)} radius {float(env.s_rad[i, 2]):.3f}, '
              f'cylinder radius {float(env.s_rad[i, 0]):.3f} -> {args.out}')
