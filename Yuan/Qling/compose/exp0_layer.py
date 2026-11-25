"""Experiment 0 of the plan of 11-25 (reports/plan_composition_gap_v2_1125_zh.md, section 5): one-step rules behind a
correction layer on the test sets of the sustained line-following paper, in that paper's own environment, protocol and
deployed policies (imported read-only; the environment is subclassed, nothing in that repository is changed).

The paper's environment executes, in every 25 ms sub-step, the task velocity of the analytic servo plus a null-space
velocity produced by its action map (accel_mode 4: velocity and acceleration box).  Here `_accel_limit` is overridden:
  law      the null-space velocity wanted by a one-step rule replaces the action map
             task       none (the null space is left still)
             wq         the paper's manipulability gradient (its "GPM" baseline)
             nullspace  the paper's classical law: manipulability + joint centring + cone boundary term
             margin     ascent of the soft minimum of all margins (cone, collision / tip-over, joint limits)
  layer    the executed joint velocity is the closest one to the wanted velocity that keeps the task velocity exactly and
           satisfies, as hard constraints: the velocity and acceleration box, the joint limits with the braking distance
           under the acceleration limit, the cone (with the motion of its axis along the path) and the collision /
           tip-over margin as first-order barriers  g . v + drift >= -alpha (m - m_safe).  Exact solution per row
           (least-distance programming through non-negative least squares); when no solution exists the row is marked
           (arc of the first such sub-step) and the box-only solution is executed.
The policy can be run behind the same layer (law None, layer True): its executed velocity is the wanted one.
    python -m compose.exp0_layer <robot> <group dir under runs/eval_records> [--cone 5] --methods ours task+layer ...
Records: compose/runs/exp0/<robot>_<group>_c<cone>.npz (stroke, termination, arc of the first sub-step without solution,
executed configurations on the 1 cm grid).
"""
import argparse, math, os, sys, time
from pathlib import Path
import matplotlib; matplotlib.use('Agg')        # before torch (libstdc++ of the environment)
import numpy as np, torch
from scipy.optimize import nnls

SLF = '/home/lqin/sustained-line-following'
sys.path.insert(0, SLF)
import emg.eval.records as rec                                               # noqa: E402
from emg.env.env import NSRLBatchedEnv, TERM_NAMES                          # noqa: E402
from emg.env.classical_nullspace import ClassicalNullspaceController         # noqa: E402

MODE = dict(law=None, layer=False, alpha=10.0, m_safe=0.05, gain=1.0, speed=1.0, tau=0.1, coll_scale=0.05)
LAST = {}
OUT = 'compose/runs/exp0'


def ldp(G, h):
    """min |y| s.t. G y >= h (Lawson & Hanson); returns y or None when the constraints are inconsistent."""
    m, r = G.shape
    E = np.vstack([G.T, h[None]]); f = np.zeros(r + 1); f[r] = 1.0
    u, _ = nnls(E, f, maxiter=50 * m)
    res = E @ u - f
    if np.linalg.norm(res) < 1e-9 or abs(res[r]) < 1e-12:
        return None
    y = -res[:r] / res[r]
    return y if (G @ y - h).min() > -1e-7 else None


class LayerEnv(NSRLBatchedEnv):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); LAST['env'] = self
        self.lay_arc = torch.full((self.n_envs,), float('inf'), device=self.device)
        self.lay_n = torch.zeros(self.n_envs, dtype=torch.long, device=self.device); self.xi_des = None
        self.lay_solved = 0; self.lay_secs = 0.0; self.lay_calls = 0
        # sub-steps without solution: per row, how often each hard constraint is given up (cone barrier, collision / tip-over barrier,
        # braking-distance joint limit) and the largest shortfall (margin units per second for the barriers, rad/s for the joint bound)
        self.NB = 2      # barrier columns of margins(): cone, collision / tip-over (a subclass may add columns)
        self.lay_cnt = torch.zeros((self.n_envs, 4), dtype=torch.long, device=self.device); self.lay_max = torch.zeros((self.n_envs, 4), device=self.device)
        self.lay_steps = torch.zeros(self.n_envs, dtype=torch.long, device=self.device)

    def reset(self, *a, **k):
        out = super().reset(*a, **k)
        self.lay_arc.fill_(float('inf')); self.lay_n.zero_(); self.xi_des = None; self.lay_cnt.zero_(); self.lay_max.zero_(); self.lay_steps.zero_()
        return out

    def margins(self, q):
        """Cone and collision / tip-over margins (B,2), their joint-space gradients (B,2,n), the tool axis (B,3)."""
        with torch.enable_grad():
            qg = q.detach().clone().requires_grad_(True)
            _, R, _, _, tfs = self.kin.tcp_fk_jac_links(qg)
            z = R[:, :, 2]; theta = torch.acos(torch.as_tensor(self._cc(), device=q.device, dtype=q.dtype).expand(q.shape[0]).clamp(-1, 1))
            ang = torch.acos((z * self.n_target).sum(-1).clamp(-1 + 1e-7, 1 - 1e-7))
            m_cone = (theta - ang) / theta
            m_coll = (self.collision.min_margin(tfs) - self.collision.margin) / MODE['coll_scale']
            g_cone = torch.autograd.grad(m_cone.sum(), qg, retain_graph=True)[0]; g_coll = torch.autograd.grad(m_coll.sum(), qg)[0]
        return torch.stack([m_cone, m_coll], 1).detach(), torch.stack([g_cone, g_coll], 1).detach(), z.detach(), theta.detach()

    def _accel_limit(self, qdot_task, qdot_null, xi_dir, rho, active):
        law, layer = MODE['law'], MODE['layer']
        if law is None and not layer:
            return super()._accel_limit(qdot_task, qdot_null, xi_dir, rho, active)
        t0 = time.time()
        if law is None:                                   # the policy's action through the paper's map, then the layer
            t_exec, n_exec = super()._accel_limit(qdot_task, qdot_null, xi_dir, rho, active)
            mine = active & (self.accel_beta >= 1.0 - 1e-9)
        else:                                             # fallback of the rows without a solution in the box: the paper's map with a zero action
            t_exec, n_exec = super()._accel_limit(qdot_task, torch.zeros_like(qdot_null), xi_dir, torch.zeros_like(rho), active)
            mine = active.clone()
        dt = self.dt; a = self.qdd_limit; B = qdot_task.shape[0]; n = qdot_task.shape[1]
        L = torch.maximum(-self.qd_limit, self._qd_prev - a * dt); U = torch.minimum(self.qd_limit, self._qd_prev + a * dt)
        Nn = self._accel_Nn; t = qdot_task.double()
        if law is None:
            v_des = (t_exec + n_exec).double()
        else:
            v_des = t + (Nn @ (Nn.transpose(-1, -2) @ self.xi_des.double().unsqueeze(-1))).squeeze(-1)
        Ld, Ud = L.double().expand(B, n), U.double().expand(B, n)
        Lj, Uj = Ld, Ud; rows_m = None
        if layer:
            # joint limits with the braking distance under the acceleration limit (discrete time, conservative)
            ad = a.double() * dt; dhi = (self.lmt_up - self.q).double().clamp_min(0); dlo = (self.q - self.lmt_lo).double().clamp_min(0)
            vmax = -ad + torch.sqrt(ad ** 2 + 2 * a.double() * dhi); vmin = ad - torch.sqrt(ad ** 2 + 2 * a.double() * dlo)
            Uj = torch.minimum(Ud, vmax); Lj = torch.maximum(Ld, vmin)
            bad = Lj > Uj; Lj = torch.where(bad, Ld, Lj); Uj = torch.where(bad, Ud, Uj)
            m, g, z, theta = self.margins(self.q)
            _, n_next = self._path_point(self.arc_progress + float(self.cfg.v) * dt)
            ang0 = torch.acos((z * self.n_target).sum(-1).clamp(-1 + 1e-7, 1 - 1e-7)); ang1 = torch.acos((z * n_next).sum(-1).clamp(-1 + 1e-7, 1 - 1e-7))
            drift = torch.zeros_like(m); drift[:, 0] = (ang0 - ang1) / dt / theta
            b = (-MODE['alpha'] * (m - MODE['m_safe']) - drift).double()
            gN = g.double() @ Nn; rows_m = (gN, b - (g.double() * v_des.unsqueeze(1)).sum(-1))
        # rows whose wanted velocity already satisfies everything need no solve
        viol = (v_des < Lj - 1e-12) | (v_des > Uj + 1e-12)
        need = viol.any(1) | ((rows_m[1] > 1e-12).any(1) if layer else torch.zeros(B, dtype=torch.bool, device=t.device))
        v_out = v_des.clone(); ok_full = torch.ones(B, dtype=torch.bool, device=t.device); ok_box = torch.ones(B, dtype=torch.bool, device=t.device)
        idx = (need & mine).nonzero().squeeze(1)
        if idx.numel():
            Nc = Nn[idx].cpu().numpy(); vd = v_des[idx].cpu().numpy(); Ljc, Ujc = Lj[idx].cpu().numpy(), Uj[idx].cpu().numpy(); Lc, Uc = Ld[idx].cpu().numpy(), Ud[idx].cpu().numpy()
            if layer:
                gNc, hmc = rows_m[0][idx].cpu().numpy(), rows_m[1][idx].cpu().numpy()
            sol = np.zeros((len(idx), n)); okf = np.ones(len(idx), bool); okb = np.ones(len(idx), bool)
            for k in range(len(idx)):
                Gb = np.vstack([Nc[k], -Nc[k]])
                y = ldp(np.vstack([Gb, gNc[k]]) if layer else Gb, np.concatenate([Ljc[k] - vd[k], vd[k] - Ujc[k]] + ([hmc[k]] if layer else [])))
                if y is None:
                    okf[k] = False; y = ldp(Gb, np.concatenate([Lc[k] - vd[k], vd[k] - Uc[k]]))
                    if y is None:
                        okb[k] = False; continue
                sol[k] = Nc[k] @ y
            self.lay_solved += len(idx)
            if os.environ.get('EXP0_DEBUG') == '2' and layer and (~okf).any() and self.lay_calls < 400:
                k = int(np.nonzero(~okf)[0][0]); i = int(idx[k])
                print(f'no solution: call {self.lay_calls} row {i} arc {float(self.arc_progress[i]):.3f} margins cone/coll {m[i].cpu().numpy().round(3)} b {b[i].cpu().numpy().round(2)} box width min {float((Uj[i] - Lj[i]).min()):.3f} |qd_prev| {float(self._qd_prev[i].abs().max()):.2f} box-only ok {bool(okb[k])}', flush=True)
            v_out[idx] = v_des[idx] + torch.as_tensor(sol, device=t.device)
            ok_full[idx] = torch.as_tensor(okf, device=t.device); ok_box[idx] = torch.as_tensor(okb, device=t.device)
        if os.environ.get('EXP0_DEBUG'):
            for nm, x in (('qdot_task', qdot_task), ('Nn', Nn), ('v_des', v_des), ('Lj', Lj), ('Uj', Uj), ('v_out', v_out)) + ((('m', m), ('g', g), ('drift', drift), ('theta', theta)) if layer else ()):
                if not bool(torch.isfinite(x).all()):
                    print('non-finite', nm, int((~torch.isfinite(x)).sum()), x.shape, flush=True)
        use = mine & ok_box
        # a sub-step whose velocity-acceleration box alone admits no task-exact velocity (the start from rest) is left to the
        # paper's map and is not counted; counted are the sub-steps where the box admits one and the barriers do not
        nosol = mine & ~ok_full & ok_box; first = nosol & torch.isinf(self.lay_arc)
        self.lay_arc = torch.where(first, self.arc_progress.to(self.lay_arc.dtype), self.lay_arc); self.lay_n += nosol.long()
        self.lay_steps += mine.long()
        if layer and bool(nosol.any()):          # what the executed (box-only) velocity gives up
            sb = rows_m[1] + (g.double() * v_des.unsqueeze(1)).sum(-1) - (g.double() * v_out.unsqueeze(1)).sum(-1)       # (B, NB)
            short = torch.zeros((B, 4), device=t.device); short[:, :2] = sb[:, :2].float(); short[:, 2] = torch.maximum(v_out - Uj, Lj - v_out).amax(1).float()
            if sb.shape[1] > 2:
                short[:, 3] = sb[:, 2].float()       # column 3: the added barrier (wall)
            short = short.clamp_min(0.0); given = nosol.unsqueeze(1) & (short > 1e-6)
            self.lay_cnt += given.long(); self.lay_max = torch.where(given, torch.maximum(self.lay_max, short), self.lay_max)
        n_mine = (v_out - t).to(qdot_task.dtype)
        t_exec = torch.where(use.unsqueeze(-1), qdot_task, t_exec); n_exec = torch.where(use.unsqueeze(-1), n_mine, n_exec)
        self._qn_exec = torch.where(use.unsqueeze(-1), n_mine, self._qn_exec)
        self.accel_beta = torch.where(use, torch.ones_like(self.accel_beta), self.accel_beta)
        self.lay_secs += time.time() - t0; self.lay_calls += 1
        return t_exec, n_exec


class LawAgent:
    """Stands in for the policy network: writes the null-space velocity wanted by the law into the environment."""

    def __init__(self, env):
        self.env = env; cone = float(torch.rad2deg(torch.acos(torch.as_tensor(env._cc()).flatten()[0].clamp(-1, 1))))
        self.wq = ClassicalNullspaceController(env.kin, jl_gain=0.0, angle_boundary_gain=0.0)
        self.cn = ClassicalNullspaceController(env.kin, theta_max_deg=cone, angle_margin_deg=min(8.0, 0.27 * cone))

    def actor_mean(self, obs):
        env = self.env; law = MODE['law']; q = env.q
        if law == 'task':
            xi = torch.zeros_like(q)
        elif law == 'wq':
            xi = MODE['gain'] * self.wq.q_dot_null(q, env.line_dir, env.n_target)
        elif law == 'nullspace':
            xi = MODE['gain'] * self.cn.q_dot_null(q, env.line_dir, env.n_target)
        elif law == 'fore':          # a rule supplied from outside (plan v3: the base rule with the gradient of the survival predictor)
            xi = MODE['fore_fn'](env)
        else:
            m, g, _, _ = env.margins(q)
            q_bar = (q - env.kin.q_mid) / env.q_half; m_jl = (1 - q_bar.abs()) / 0.10; g_jl = torch.diag_embed(-torch.sign(q_bar) / env.q_half) / 0.10
            ms = torch.cat([m, m_jl], 1); gs = torch.cat([g, g_jl], 1)
            d = (torch.softmax(-ms / MODE['tau'], dim=1).unsqueeze(-1) * gs).sum(1)
            J = env.kin.tcp_fk_jac(q)[2][:, :3]; P = torch.eye(q.shape[1], device=q.device, dtype=q.dtype) - torch.linalg.pinv(J) @ J
            d = (P @ d.unsqueeze(-1)).squeeze(-1); xi = MODE['speed'] * d / d.norm(dim=1, keepdim=True).clamp_min(1e-6)
        if getattr(env, 'win_u', None) is not None:
            J = env.kin.tcp_fk_jac(q)[2][:, :3]; P = torch.eye(q.shape[1], device=q.device, dtype=q.dtype) - torch.linalg.pinv(J) @ J
            d = (P @ env.win_u.to(q.dtype).unsqueeze(-1)).squeeze(-1); inw = (env.arc_progress >= env.win0) & (env.arc_progress < env.win1)
            xi = torch.where(inw.unsqueeze(1), MODE['speed'] * d / d.norm(dim=1, keepdim=True).clamp_min(1e-6), xi)
        env.xi_des = xi.detach().to(env.kin.dtype)
        # a dummy action: its unit null-space direction only serves the paper's map in the rows that have no solution in the box
        return torch.full((env.n_envs, env.act_dim_policy), 1e-3, device=q.device, dtype=env.kin.dtype)


_load = rec.load_agent
rec.load_agent = lambda robot, env, y, ckpt_dir=None, ckpt_file='agent.pt': LawAgent(env) if MODE['law'] else _load(robot, env, y, ckpt_dir=ckpt_dir, ckpt_file=ckpt_file)
rec.NSRLBatchedEnv = LayerEnv


def load_group(group, start_npz=None):
    d = Path(SLF) / 'runs/eval_records' / group; tz = np.load(d / 'tasks.npz'); cz = np.load(d / 'cands.npz'); bz = np.load(d / 'bound.npz')
    drop = {'grid_pts', 'grid_axes', 'grid_step', 'p_start', 'nominal_p0'}
    if 'path_pts' not in tz.files:
        drop.add('p0')
    spec = {k: tz[k] for k in tz.files if k not in drop}
    q_start = (np.load(d / start_npz)['q_start'] if start_npz else cz['q_start']).astype(np.float32)
    return d.name.split('_')[1], spec, q_start, bz['L_lo'].astype(np.float32)


def run(robot, family, spec, q_start, L_lo, cone, method, **params):
    """One method on one group.  method: 'ours' | '<law>' | 'ours+layer' | '<law>+layer'."""
    base, _, lay = method.partition('+'); MODE.update(law=None if base == 'ours' else base, layer=lay == 'layer', **params)
    N = len(q_start); spec = dict(spec)
    if cone is not None:
        spec['cone_deg'] = np.full(N, cone, np.float32)
    name = 'exp0_' + method.replace('+', '_'); rec.EXTRA[name] = (f'{SLF}/runs/scratch480/deployed_{robot}/config.yaml', f'scratch480/deployed_{robot}')
    stroke, raw, term, W, traj, ms = rec.rollout(robot, family, spec, q_start, N, name)
    env = LAST['env']; lay_arc = env.lay_arc[:N].cpu().numpy()
    if 'figure_length' in spec:
        stroke = np.minimum(stroke, np.minimum(np.asarray(spec['figure_length'], np.float32), rec.MAX_LEN))
    ok = stroke >= L_lo - 1e-6; s_lay = np.minimum(stroke, lay_arc); ok_lay = s_lay >= L_lo - 1e-6
    tm = {TERM_NAMES.get(int(k), str(k)): int(v) for k, v in zip(*np.unique(term[~ok], return_counts=True))}
    extra = f'  | counting the first sub-step without solution as the end: S {ok_lay.mean() * 100:5.1f}  stroke {s_lay.mean():.3f}; rows with such a sub-step {np.isfinite(lay_arc).mean() * 100:.0f}%; ' \
            f'layer {1e3 * env.lay_secs / max(env.lay_calls, 1):.1f} ms per sub-step' if MODE['layer'] or MODE['law'] else ''
    print(f'[{robot} {family} cone {cone or 30:g}] {method:16s} S {ok.mean() * 100:5.1f}  stroke {stroke.mean():.3f}  failures {tm}{extra}', flush=True)
    return dict(stroke=stroke, term=term, lay_arc=lay_arc, W=W.astype(np.float32), ok=ok, lay_n=env.lay_n[:N].cpu().numpy(), lay_cnt=env.lay_cnt[:N].cpu().numpy(),
                lay_max=env.lay_max[:N].cpu().numpy(), lay_steps=env.lay_steps[:N].cpu().numpy())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('robot'); ap.add_argument('group'); ap.add_argument('--cone', type=float, default=None)
    ap.add_argument('--methods', nargs='*', default=['ours', 'task+layer', 'wq+layer', 'nullspace+layer', 'margin+layer', 'ours+layer'])
    ap.add_argument('--start-npz', default=None); ap.add_argument('--alpha', type=float, default=10.0); ap.add_argument('--m_safe', type=float, default=0.05)
    ap.add_argument('--gain', type=float, default=1.0); ap.add_argument('--speed', type=float, default=1.0); ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--n', type=int, default=None, help='first n tasks only'); ap.add_argument('--tag', default='')
    a = ap.parse_args()
    family, spec, q_start, L_lo = load_group(a.group, a.start_npz)
    if a.n:
        spec = {k: v[:a.n] for k, v in spec.items()}; q_start = q_start[:a.n]; L_lo = L_lo[:a.n]
    out = {}
    for mth in a.methods:
        r = run(a.robot, family, spec, q_start, L_lo, a.cone, mth, alpha=a.alpha, m_safe=a.m_safe, gain=a.gain, speed=a.speed, tau=a.tau)
        out.update({f'{mth}/{k}': v for k, v in r.items()})
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f'{OUT}/{a.robot}_{a.group.replace("/", "_")}_c{a.cone or 30:g}{a.tag}.npz', L_lo=L_lo, **out)


if __name__ == '__main__':
    main()
