"""A real composed constraint, run without retraining (motivation figure): the saddle seam of a branch pipe on a main pipe.

A welding torch follows the curve in which the branch pipe meets the main pipe and keeps its angle to both surfaces:
    the torch tip on the cylinder of the main pipe and on the cylinder of the branch pipe      (2 rows, the seam)
    a second point of the torch axis on two enlarged coaxial cylinders                          (2 rows, the torch angle)
The torch is left with the motion along the seam and the rotation about its own axis.  The task length is one full turn
around the branch pipe.  None of the trained policies has seen two cylinders together or this stack of rows.

    python -m compose.demo_seam                                   # success of the trained policies and of GPM
    python -m compose.demo_seam --record tr_std_brush_line_s0 --out compose/runs/demo_seam.npz
"""
import argparse, math
import numpy as np, torch, yaml
from compose.demo_composed import rollout, ce       # sets five tool-point slots
from compose.env import ComposeEnv, ComposeConfig
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402

R_MAIN, R_BRANCH = 0.110, 0.057      # outer radii [m] of a DN200 main pipe and a DN100 branch pipe
L_BACK = 0.10                        # second point of the torch axis, this far behind the tip [m]
TRAVEL = math.radians(20)            # travel angle of the torch where the two surface normals are perpendicular (it grows to about 40 deg at the flanks)
# the second point stays at the distance DELTA from both pipe surfaces.  With a fixed DELTA the torch needs a travel angle: a rod
# with its ends on two curves locks where it is perpendicular to both, and the distance between the seam and the offset curve is largest
# (sqrt(2) DELTA) where the normals are perpendicular.
DELTA = L_BACK * math.cos(TRAVEL) / math.sqrt(2)
MAIN_HALF, BRANCH_LEN = 0.35, 0.12   # drawn main pipe (half length) and branch pipe (length beyond the main surface) [m]


class SeamEnv(ComposeEnv):
    """Starts are sampled as for pen_plane; the two pipes are then placed so that the torch of the start configuration
    sits on the seam and its second point at the distance DELTA from both pipe surfaces."""
    turn = 1.0                       # task length in turns around the branch pipe

    def _sample_tasks(self, rows):
        super()._sample_tasks(rows)
        dev = self.device; n = rows.shape[0]; g = self.gen
        U = lambda lo, hi: lo + (hi - lo) * torch.rand((n,), generator=g).to(dev)
        p, R, J = self._fk(self.q[rows])
        # seam point in the frame of the joint (main axis X, branch axis Z, both through the origin)
        psi = U(0, 2 * math.pi); zc = (R_MAIN ** 2 - (R_BRANCH * torch.sin(psi)) ** 2).sqrt(); zero = torch.zeros_like(psi)
        Tc = torch.stack([R_BRANCH * torch.cos(psi), R_BRANCH * torch.sin(psi), zc], 1)
        n_b = torch.stack([torch.cos(psi), torch.sin(psi), zero], 1); n_m = torch.stack([zero, R_BRANCH * torch.sin(psi), zc], 1) / R_MAIN
        t = self._unit(torch.cross(n_b, n_m, dim=-1))
        # second point: on the curve of the two enlarged cylinders at the distance L_BACK from the tip (bisection on the angle ahead of or behind the tip)
        rm2, rb2 = R_MAIN + DELTA, R_BRANCH + DELTA; side = torch.where(torch.rand((n,), generator=g).to(dev) < 0.5, -1.0, 1.0)
        c2 = lambda a: torch.stack([rb2 * torch.cos(a), rb2 * torch.sin(a), (rm2 ** 2 - (rb2 * torch.sin(a)) ** 2).sqrt()], 1)
        lo, hi = torch.zeros_like(psi), torch.full_like(psi, 1.2)
        for _ in range(40):
            mid = 0.5 * (lo + hi); far = (c2(psi + side * mid) - Tc).norm(dim=-1) > L_BACK
            hi = torch.where(far, mid, hi); lo = torch.where(far, lo, mid)
        u = (c2(psi + side * 0.5 * (lo + hi)) - Tc) / L_BACK                 # tip -> second point
        e1 = self._unit(t - (t * u).sum(-1, keepdim=True) * u); e2 = torch.cross(-u, e1, dim=-1)
        Fc = torch.stack([e1, e2, -u], 2)
        sig = U(0, 2 * math.pi); c, s = torch.cos(sig), torch.sin(sig); one = torch.ones_like(sig)
        Rz = torch.stack([torch.stack([c, -s, zero], 1), torch.stack([s, c, zero], 1), torch.stack([zero, zero, one], 1)], 1)
        Q = R @ Rz @ Fc.transpose(1, 2)                       # joint frame -> world: the torch axis of the start pose is -u
        c0 = p - torch.einsum('bij,bj->bi', Q, Tc); a_m = Q[:, :, 0]; a_b = Q[:, :, 2]
        back = p - L_BACK * R[:, :, 2]
        rad = lambda x, a: ((x - c0) - ((x - c0) * a).sum(-1, keepdim=True) * a).norm(dim=-1)
        r_tool = torch.zeros((n, ce.MAXP, 3), device=dev); r_tool[:, 2:4, 2] = -L_BACK
        eq_type = torch.tensor([4, 4, 4, 4, 0], device=dev).repeat(n, 1); p_act = eq_type > 0
        s_pt = c0.unsqueeze(1).repeat(1, ce.MAXP, 1); s_dir = torch.stack([a_m, a_b, a_m, a_b, torch.zeros_like(a_m)], 1)
        s_rad = torch.stack([torch.full_like(psi, R_MAIN), torch.full_like(psi, R_BRANCH), torch.full_like(psi, rm2), torch.full_like(psi, rb2), zero], 1)
        assert float((rad(back, a_m) - rm2).abs().max()) < 1e-4 and float((rad(back, a_b) - rb2).abs().max()) < 1e-4
        sgn = torch.where(torch.rand((n,), generator=g).to(dev) < 0.5, -1.0, 1.0)
        self.r_tool[rows] = r_tool; self.p_act[rows] = p_act; self.eq_type[rows] = eq_type
        self.s_pt[rows] = s_pt; self.s_dir[rows] = s_dir; self.s_rad[rows] = s_rad
        self.prog_type[rows] = 1; self.prog_c[rows] = c0; self.prog_dir[rows] = a_b * sgn.unsqueeze(1); self.prog_scale[rows] = R_BRANCH
        r0 = p - c0
        self.prog_e1[rows] = self._unit(r0 - (r0 * self.prog_dir[rows]).sum(-1, keepdim=True) * self.prog_dir[rows])
        self.phi0[rows] = super()._phi_of(p, rows); self.phi[rows] = self.phi0[rows]; self.phi_prev[rows] = self.phi[rows]
        if not hasattr(self, '_raw'):
            self._raw = torch.zeros(self.cfg.n_envs, device=dev); self._acc = torch.zeros(self.cfg.n_envs, device=dev)
        self._raw[rows] = self.phi0[rows]; self._acc[rows] = self.phi0[rows]

    def _phi_of(self, x0, idx=None):
        raw = super()._phi_of(x0, idx)
        if idx is not None or not hasattr(self, '_raw'):
            return raw
        per = 2 * math.pi * self.prog_scale                  # the progress angle (in arc length) is unwrapped across +-pi
        dlt = torch.remainder(raw - self._raw + 0.5 * per, per) - 0.5 * per
        self._acc = self._acc + dlt; self._raw = raw
        return self._acc


def solid_dist(x, c, a, r, lo, hi):
    """Distance of points x (..., 3) from the solid cylinder with axis point c, unit axis a, radius r, axial extent [lo, hi]."""
    rel = x - c; s = (rel * a).sum(-1); rd = (rel - s.unsqueeze(-1) * a).norm(dim=-1) - r
    ax = torch.maximum(lo - s, s - hi)
    return torch.where((rd > 0) & (ax > 0), (rd ** 2 + ax ** 2).sqrt(), torch.maximum(rd, ax))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=2048); ap.add_argument('--seed', type=int, default=4242); ap.add_argument('--turn', type=float, default=1.0)
    ap.add_argument('--policies', nargs='*', default=['tr_std_brush_line', 'tr_std_gen3', 'tr_std_gen4', 'tr_std_gen5', 'tr_std_face_line', 'tr_std_pen_plane'])
    ap.add_argument('--record', default=None, help='run name (with seed) whose successful episode is saved'); ap.add_argument('--out', default='compose/runs/demo_seam.npz')
    ap.add_argument('--pick', type=int, default=-1, help='environment index to record (default: largest clearance among the view candidates)')
    args = ap.parse_args()
    kw = yaml.safe_load(open('compose/configs/tr_std_pen_plane_s0.yaml'))['env']; kw.pop('kind', None)
    kw.update(L0=args.turn * 2 * math.pi * R_BRANCH, max_steps=300)
    env = SeamEnv(ComposeConfig(**dict(kw, n_envs=args.n, seed=args.seed, families=['pen_plane'])))
    load = lambda name: (lambda ag: (ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location='cuda')), ag.eval(), ag)[2])(
        Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to('cuda'))
    if args.record is None:
        union = torch.zeros(args.n, dtype=torch.bool, device='cuda'); res = {}
        s, _, dj, dd, rank, _ = rollout(env, None, args.n, args.seed); res['GPM'] = [s]; union |= s
        sv = torch.linalg.svdvals(env._cache[2])[:, 3]
        print(f'L0 {env.cfg.L0:.3f} m; rank of the stacked rows at the start {rank:.2f}; fourth singular value: median {sv.median():.3f}, 5th percentile {sv.quantile(0.05):.3f}')
        print(f'  GPM deaths: joint limit {dj:.3f}, drift {dd:.3f}')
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
        p0, R0, _ = env._fk(qs[0]); c0, a_m, a_b = env.s_pt[:, 0], env.s_dir[:, 0], env.s_dir[:, 1]
        ok = succ & (a_m[:, 2].abs() < 0.2) & (c0[:, 0] > 0.3) & (c0[:, 2] > env.cfg.floor_z + R_MAIN + 0.05)   # main pipe horizontal, in front of the arm, above the floor
        # clearance of the arm (capsule model, torch radius 12 mm) from the two drawn pipes over the whole episode
        cand = ok.nonzero().squeeze(1); Qc = torch.stack(qs)[:, cand]; Tn, K = Qc.shape[:2]; arm = torch.full((args.n,), -9.0, device='cuda')
        pts, link, rad, _ = env.coll.points(env.kin.link_transforms(Qc.reshape(-1, 7))); pts = pts.reshape(Tn, K, -1, 3)
        rad = torch.where(link == 7, torch.full_like(rad, 0.012), rad)
        c_, am_, ab_ = c0[cand][None, :, None], a_m[cand][None, :, None], a_b[cand][None, :, None]
        d = torch.minimum(solid_dist(pts, c_, am_, R_MAIN, -MAIN_HALF, MAIN_HALF), solid_dist(pts, c_, ab_, R_BRANCH, 0.0, R_MAIN + BRANCH_LEN)) - rad
        live = (torch.arange(Tn, device='cuda')[:, None] <= t_succ[cand][None]).unsqueeze(-1)
        # links 1-6 must keep a distance; the torch (12 mm capsule that ends 3 cm before the tip) only must not enter the pipes
        body = d[:, :, link < 7].masked_fill(~live, 9.0).amin(dim=(0, 2)); torch_c = d[:, :, link == 7].masked_fill(~live, 9.0).amin(dim=(0, 2))
        arm[cand] = torch.where(torch_c > 0, body, torch.full_like(body, -9.0))
        good = cand[arm[cand] > 0.01]
        for j in good.tolist()[:40]:
            print(f'  env {j}: steps {int(t_succ[j])} joint centre {c0[j].cpu().numpy().round(2)} main axis {a_m[j].cpu().numpy().round(2)} branch axis {a_b[j].cpu().numpy().round(2)} '
                  f'arm clearance {float(arm[j]):.3f}')
        print(f'success {int(succ.sum())}/{args.n}, view candidates {int(ok.sum())}, of which clear of the pipes {len(good)}')
        i = args.pick if args.pick >= 0 else int(cand[arm[cand].argmax()])
        T = int(t_succ[i]) + 1; Q = torch.stack(qs)[:T + 1, i].cpu().numpy()
        f = lambda v: v[i].cpu().numpy()
        np.savez(args.out, q=Q, r_tool=f(env.r_tool), p_act=f(env.p_act), eq_type=f(env.eq_type), s_pt=f(env.s_pt), s_dir=f(env.s_dir), s_rad=f(env.s_rad),
                 prog_dir=f(env.prog_dir), L0=env.cfg.L0, tcp_offset=env.cfg.tcp_offset, dt=env.cfg.dt, family='seam',
                 r_main=R_MAIN, r_branch=R_BRANCH, main_half=MAIN_HALF, branch_len=BRANCH_LEN, l_back=L_BACK)
        print(f'recorded env {i}: {T} steps, arm clearance {float(arm[i]):.3f} -> {args.out}')
