"""How much does myopic redundancy resolution lose on real teleoperation motion?  Replay of recorded tool-pose trajectories
(DROID, Franka 7-DoF, 15 Hz; compose/real_convert.py) in real time: the full 6-D tool pose is tracked by an analytic servo,
the one remaining degree of freedom (the self-motion) is resolved by a rule; a beam search over the self-motion that knows
nothing but the same limits gives the hindsight reference (a path-wise feasible motion exists or not).

    python -m compose.real_replay <npz> [--robot fr3|xarm7] [--n 0] [--shifts all] [--out name]
Rows = episodes x placements of the path relative to the robot base ('0' as recorded; x+10, x-10, y+15, y-15, z+10, z-10 cm,
rotation about the base z by +30 / -30 deg).  Start configuration ("given"): the recorded one for the recorded placement;
otherwise the configuration reached from it by moving the tool to the displaced first pose with the minimum-norm
pseudo-inverse (what a myopic system would arrive with).  Rows whose first pose cannot be reached this way are left out.
Rules (null-space speed a along the unit null vector n of the 6 x 7 Jacobian; all inside the velocity-acceleration box):
  pinv      a = 0 (minimum-norm joint velocity)
  pull      a = k n.(q_home - q)                      (posture pull, as in DROID's own resolver)
  margin    a = speed * clamp(d softmin(margins)/da)   (joint limits, self-collision, manipulability)
  +layer    joint limits with the braking distance under the acceleration limit as hard bounds on a
Failure of a run: a joint leaves its range, self-collision, or the tool lags the recorded pose by more than 2 cm / 5 deg.
Hindsight: beam of M configurations per row, each branched with a in {-1, -0.5, 0, 0.5, 1} x A every control period, the
survivors thinned by farthest-point selection in joint space; 'start free' also starts from other inverse-kinematics solutions.
Record: compose/runs/real/replay_<out>.npz.
"""
import matplotlib; matplotlib.use('Agg')          # before torch (libstdc++ of the environment)
import argparse, math, sys
import numpy as np, torch
from scipy.spatial.transform import Rotation as Rot

SLF = '/home/lqin/sustained-line-following'; sys.path.insert(0, SLF)
dev = 'cuda'; F64 = torch.float64; DT = 1.0 / 15.0; SUB = 2; H = DT / SUB
TOL_P, TOL_R = 0.02, math.radians(5.0); KFB = 10.0; LAM2 = 1e-4
SHIFTS = {'0': (0, 0, 0, 0), 'x+10': (0.10, 0, 0, 0), 'x-10': (-0.10, 0, 0, 0), 'y+15': (0, 0.15, 0, 0), 'y-15': (0, -0.15, 0, 0), 'z+10': (0, 0, 0.10, 0), 'z-10': (0, 0, -0.10, 0),
          'rz+30': (0, 0, 0, 30.0), 'rz-30': (0, 0, 0, -30.0)}
RULES = ('pinv', 'pull', 'zero03', 'margin', 'pull+layer', 'margin+layer')
TAUS = (0.01, 0.02)      # position tolerances recorded besides the stopping tolerance
# joint ranges from DROID's own solver files (droid/robot_ik/franka/{panda,fr3}.xml); speed and acceleration limits: Panda from the manufacturer's
# table, FR3 the datasheet speeds and the more conservative accelerations (see reports/real_prereg_1126_zh.md)
LIMITS = dict(panda=([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
                     [2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61], [15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0]),
              fr3=([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159], [2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159],
                   [2.62, 2.62, 2.62, 2.62, 3.14, 3.14, 3.14], [10.0, 7.5, 10.0, 10.0, 10.0, 10.0, 10.0]))
T = lambda x: torch.as_tensor(np.asarray(x), device=dev, dtype=F64)


def so3_log(R):
    th = torch.acos(((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))
    v = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1)
    return v * torch.where(th < 1e-6, 0.5 + th ** 2 / 12, th / (2 * torch.sin(th).clamp_min(1e-12))).unsqueeze(-1)


def so3_exp(w):
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-12); k = w / th; K = torch.zeros((w.shape[0], 3, 3), device=w.device, dtype=w.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    s, c = torch.sin(th).unsqueeze(-1), torch.cos(th).unsqueeze(-1)
    return torch.eye(3, device=w.device, dtype=w.dtype) + s * K + (1 - c) * (K @ K)


class Robot:
    def __init__(self, name):
        if name in LIMITS:           # the two Franka models share the kinematics and differ in their limits
            from emg.robots.fr3.batched_fr3_kin import BatchedFR3Kinematics
            from emg.robots.fr3.sphere_collision import FR3SphereCollision
            lo, hi, qd, qdd = LIMITS[name]; self.kin = BatchedFR3Kinematics(device=dev, dtype=F64, tcp_offset=0.0, lmt_lo=lo, lmt_up=hi); self.coll = FR3SphereCollision(device=dev)
            # the recorded joint trajectories must pass the criteria themselves (compose/real_data_checks.py): the arms are torque controlled and reach
            # 27 rad/s^2 in the 15 Hz differences, above the table values, and one frame is 1.4 % above a speed limit.  Speed: table x 1.05;
            # acceleration: 30 rad/s^2 on every joint (the table values of LIMITS are kept for reference only)
            self.qd = 1.05 * T(qd); self.qdd = T([30.0] * 7); self.home = T([0, -math.pi / 5, 0, -4 * math.pi / 5, 0, 3 * math.pi / 5, 0])
        else:
            from emg.kinematics.batched_chain_kin import BatchedChainKinematics
            from emg.kinematics.chain_sphere_collision import ChainSphereCollision
            self.kin = BatchedChainKinematics(name, device=dev, dtype=F64, tcp_offset=0.0); self.coll = ChainSphereCollision(name, self.kin.n_joints + 1, device=dev)
            self.qd = T([3.14] * 7); self.qdd = T([20.0] * 7); self.home = 0.5 * (self.kin.lmt_lo + self.kin.lmt_up)
        self.lo, self.hi = self.kin.lmt_lo.clone(), self.kin.lmt_up.clone(); self.half = 0.5 * (self.hi - self.lo); self.mid = 0.5 * (self.hi + self.lo)
        self.cols = torch.tensor([[j for j in range(7) if j != i] for i in range(7)], device=dev); self.sgn = T([(-1.0) ** i for i in range(7)])
        self.w_ref = 0.07

    def kine(self, q):
        """Tool position, rotation, Jacobian (6,7), raw null vector (the signed 6x6 minors; its norm is sqrt(det(J J^T)))."""
        p, R, J, _ = self.kin.tcp_fk_jac(q)
        return p, R, J, torch.linalg.det(J[:, :, self.cols].permute(0, 2, 1, 3)) * self.sgn

    def margins(self, q, w):
        """Normalised margins (B, 9): the seven joint limits, self-collision, manipulability."""
        m_jl = (1 - ((q - self.mid) / self.half).abs()) / 0.10
        m_c = self.coll.min_margin(self.kin.link_transforms(q)).to(F64) / 0.05
        return torch.cat([m_jl, m_c.unsqueeze(1), (w / self.w_ref / 0.3).unsqueeze(1)], 1)


def task_velocity(rob, q, p, R, J, tp, tR, vff, wff):
    xd = torch.cat([vff + KFB * (tp - p), wff + KFB * so3_log(tR @ R.transpose(1, 2))], 1)
    JJt = J @ J.transpose(1, 2) + LAM2 * torch.eye(6, device=dev, dtype=F64)
    return (J.transpose(1, 2) @ torch.linalg.solve(JJt, xd.unsqueeze(-1))).squeeze(-1)


def box_interval(rob, q, qd_prev, t, n, viable, pad=0.0):
    """Interval of the null-space speed a with t + a n inside the velocity-acceleration box (and, if viable, inside the speeds
    from which every joint can still brake before its limit).  Returns a_lo, a_hi, L, U."""
    L = torch.maximum(-rob.qd, qd_prev - rob.qdd * H); U = torch.minimum(rob.qd, qd_prev + rob.qdd * H)
    if viable:
        ad = rob.qdd * H; vmax = -ad + torch.sqrt(ad ** 2 + 2 * rob.qdd * (rob.hi - pad - q).clamp_min(0)); vmin = ad - torch.sqrt(ad ** 2 + 2 * rob.qdd * (q - rob.lo - pad).clamp_min(0))
        U2 = torch.minimum(U, vmax); L2 = torch.maximum(L, vmin); bad = L2 > U2; L = torch.where(bad, L, L2); U = torch.where(bad, U, U2)
    big = torch.full_like(t, 1e9); pos = n > 1e-9; neg = n < -1e-9
    lo = torch.where(pos, (L - t) / n.clamp_min(1e-9), torch.where(neg, (U - t) / n.clamp_max(-1e-9), torch.where((t < L) | (t > U), big, -big)))
    hi = torch.where(pos, (U - t) / n.clamp_min(1e-9), torch.where(neg, (L - t) / n.clamp_max(-1e-9), torch.where((t < L) | (t > U), -big, big)))
    return lo.amax(1), hi.amin(1), L, U


def rule_speed(rob, rule, q, n, w, speed=0.5, k_pull=1.0, tau=0.1):
    base = rule.split('+')[0]
    if base == 'pinv':
        return torch.zeros(q.shape[0], device=dev, dtype=F64)
    if base == 'pull':
        return k_pull * (n * (rob.home - q)).sum(1)
    if base == 'zero03':      # DROID's resolver, approximately: pull to the zero posture with its gain (0.025 per 1/15 s), 0.3 rad kept from the limits
        return 0.375 * (n * (0.0 - q)).sum(1)
    eps = 1e-3; m0 = rob.margins(q, w)
    qa, qb = q + eps * n, q - eps * n; wa = rob.kine(qa)[3].norm(dim=1); wb = rob.kine(qb)[3].norm(dim=1)
    dm = (rob.margins(qa, wa) - rob.margins(qb, wb)) / (2 * eps)
    return speed * (torch.softmax(-m0 / tau, dim=1) * dm).sum(1).clamp(-1, 1)


class Rollout:
    """State of B rows following their own target sequences P (B,Tm,3), Rm (B,Tm,3,3) of length ln (B,)."""

    def __init__(self, rob, P, Rm, ln, q0, tol_p=TOL_P):
        self.rob, self.P, self.Rm, self.ln = rob, P, Rm, ln; B = q0.shape[0]; self.q = q0.clone(); self.ar = torch.arange(B, device=dev); self.tol_p = tol_p
        self.t_lag = torch.full((B, len(TAUS)), -1, dtype=torch.long, device=dev); self.max_lag = torch.zeros(B, device=dev, dtype=F64)
        self.alive = torch.ones(B, dtype=torch.bool, device=dev); self.done = torch.zeros(B, dtype=torch.bool, device=dev)
        self.reason = torch.zeros(B, dtype=torch.long, device=dev)          # 1 joint limit, 2 self-collision, 3 position lag, 4 orientation lag
        self.kfail = torch.full((B,), -1, dtype=torch.long, device=dev); self.qd = None
        self.min_res = torch.full((B,), 9.0, device=dev, dtype=F64); self.min_w = torch.full((B,), 9.0, device=dev, dtype=F64)
        self.n_clip = torch.zeros(B, dtype=torch.long, device=dev)          # sub-steps in which a followed joint command was cut by the box (follow)

    def step(self, k, a_fn, viable, pad=0.0):
        """One control period k -> k + 1 for the rows that are still running; a_fn(q, n, w) -> wanted null-space speed."""
        rob = self.rob; run = self.alive & ~self.done & (k + 1 < self.ln)
        self.done |= self.alive & (k + 1 >= self.ln)
        if not bool(run.any()):
            return False
        kk = torch.full_like(self.ln, k).clamp(max=self.P.shape[1] - 2)
        p0, p1 = self.P[self.ar, kk].to(F64), self.P[self.ar, kk + 1].to(F64); R0, R1 = self.Rm[self.ar, kk].to(F64), self.Rm[self.ar, kk + 1].to(F64)
        vff = (p1 - p0) / DT; wrel = so3_log(R1 @ R0.transpose(1, 2)); wff = wrel / DT
        for j in range(SUB):
            p, R, J, nr = rob.kine(self.q); w = nr.norm(dim=1); n = nr / w.clamp_min(1e-9).unsqueeze(1)
            s0 = j / SUB; t = task_velocity(rob, self.q, p, R, J, p0 + s0 * (p1 - p0), so3_exp(s0 * wrel) @ R0, vff, wff)
            if self.qd is None:
                self.qd = t.clone()                      # the arm is already moving with the task at the first instant
            a_lo, a_hi, L, U = box_interval(rob, self.q, self.qd, t, n, viable, pad)
            a = a_fn(self.q, n, w); ok = a_lo <= a_hi
            v = torch.where(ok.unsqueeze(1), t + torch.minimum(torch.maximum(a, a_lo), a_hi).unsqueeze(1) * n, torch.minimum(torch.maximum(t, L), U))
            v = torch.minimum(torch.maximum(v, torch.maximum(-rob.qd, self.qd - rob.qdd * H)), torch.minimum(rob.qd, self.qd + rob.qdd * H))
            s1 = (j + 1) / SUB; run = self._advance(run, v, k, p0 + s1 * (p1 - p0), so3_exp(s1 * wrel) @ R0, w)
        return True

    def _advance(self, run, v, k, tp, tR, w):
        """One sub-step with the joint velocity v, then the failure criteria against the target (tp, tR); returns the rows still running."""
        rob = self.rob; self.q = torch.where(run.unsqueeze(1), self.q + H * v, self.q); self.qd = torch.where(run.unsqueeze(1), v, self.qd)
        p, R, _, _ = rob.kin.tcp_fk_jac(self.q)
        ep = (tp - p).norm(dim=1); er = so3_log(tR @ R.transpose(1, 2)).norm(dim=1)
        res = (1 - ((self.q - rob.mid) / rob.half).abs()).amin(1); mc = rob.coll.min_margin(rob.kin.link_transforms(self.q)).to(F64)
        for i_, tau in enumerate(TAUS):
            hit = run & (ep > tau) & (self.t_lag[:, i_] < 0); self.t_lag[:, i_] = torch.where(hit, torch.full_like(self.t_lag[:, i_], k), self.t_lag[:, i_])
        self.max_lag = torch.where(run, torch.maximum(self.max_lag, ep), self.max_lag)
        why = torch.where(res < 0, 1, torch.where(mc < 0, 2, torch.where(er > TOL_R, 4, torch.where(ep > self.tol_p, 3, 0))))
        new = run & (why > 0); self.reason[new] = why[new]; self.kfail[new] = k; self.alive &= ~new; run = run & ~new
        self.min_res = torch.where(run, torch.minimum(self.min_res, res), self.min_res); self.min_w = torch.where(run, torch.minimum(self.min_w, w), self.min_w)
        return run

    def targets(self, k):
        """Target poses of the SUB sub-steps of period k: positions (B, SUB, 3), rotations (B, SUB, 3, 3)."""
        kk = torch.full_like(self.ln, k).clamp(max=self.P.shape[1] - 2)
        p0, p1 = self.P[self.ar, kk].to(F64), self.P[self.ar, kk + 1].to(F64); R0, R1 = self.Rm[self.ar, kk].to(F64), self.Rm[self.ar, kk + 1].to(F64); wrel = so3_log(R1 @ R0.transpose(1, 2))
        return torch.stack([p0 + (j + 1) / SUB * (p1 - p0) for j in range(SUB)], 1), torch.stack([so3_exp((j + 1) / SUB * wrel) @ R0 for j in range(SUB)], 1)

    def follow(self, k, qc):
        """One control period for rows that follow joint position commands qc (B, SUB, 7), one per sub-step (the output of a per-instant
        inverse-kinematics solver), executed inside the same velocity-acceleration box and judged by the same criteria."""
        rob = self.rob; run = self.alive & ~self.done & (k + 1 < self.ln)
        self.done |= self.alive & (k + 1 >= self.ln)
        if not bool(run.any()):
            return False
        tp, tR = self.targets(k); qc = torch.minimum(torch.maximum(qc, rob.lo + 1e-9), rob.hi - 1e-9)      # a command on a joint limit is not a violation
        for j in range(SUB):
            w = rob.kine(self.q)[3].norm(dim=1); v = (qc[:, j] - self.q) / H
            if self.qd is None:
                self.qd = torch.minimum(torch.maximum(v, -rob.qd), rob.qd)          # the arm is already moving at the first instant
            vc = torch.minimum(torch.maximum(v, torch.maximum(-rob.qd, self.qd - rob.qdd * H)), torch.minimum(rob.qd, self.qd + rob.qdd * H))
            self.n_clip = self.n_clip + (run & ((vc - v).abs().amax(1) > 1e-9)).long()
            run = self._advance(run, vc, k, tp[:, j], tR[:, j], w)
        return True


def run_rule(rob, P, Rm, ln, q0, rule, tol_p=0.05):
    """One rule on all rows, stopped at the loosest position tolerance; t_lag gives the first period above each tolerance of TAUS."""
    ro = Rollout(rob, P, Rm, ln, q0, tol_p); fn = lambda q, n, w: rule_speed(rob, rule, q, n, w); z03 = rule.startswith('zero03')
    with torch.no_grad():
        for k in range(int(ln.max()) - 1):
            if not ro.step(k, fn, rule.endswith('+layer') or z03, 0.3 if z03 else 0.0):
                break
    ro.done |= ro.alive
    return dict(ok=ro.alive.cpu().numpy(), reason=ro.reason.cpu().numpy(), kfail=ro.kfail.cpu().numpy(), min_res=ro.min_res.cpu().numpy(), min_w=ro.min_w.cpu().numpy(),
                t_lag=ro.t_lag.cpu().numpy(), max_lag=ro.max_lag.cpu().numpy())


def beam(rob, P, Rm, ln, Q0, M=32, A=1.0, tol_p=TOL_P):
    """Hindsight reference.  Q0 (E, S, 7): S start configurations per row (NaN = unused).  Returns ok (E,), furthest step (E,)."""
    E, S = Q0.shape[:2]; br = T([-1.0, -0.5, 0.0, 0.5, 1.0]) * A; nb = len(br)
    q = torch.full((E, M, 7), float('nan'), device=dev, dtype=F64); q[:, :S] = Q0[:, :M]; qd = torch.zeros_like(q); has_qd = False
    far = torch.zeros(E, dtype=torch.long, device=dev); ok = torch.zeros(E, dtype=torch.bool, device=dev)
    with torch.no_grad():
        for k in range(int(ln.max()) - 1):
            act = (~ok) & (k + 1 < ln) & torch.isfinite(q[:, :, 0]).any(1)
            ok |= (k + 1 >= ln) & torch.isfinite(q[:, :, 0]).any(1)
            if not bool(act.any()):
                break
            ei = act.nonzero().squeeze(1); e = len(ei)
            qq = q[ei].unsqueeze(2).expand(e, M, nb, 7).reshape(-1, 7); vv = qd[ei].unsqueeze(2).expand(e, M, nb, 7).reshape(-1, 7)
            aa = br.view(1, 1, nb).expand(e, M, nb).reshape(-1); valid = torch.isfinite(qq[:, 0]); qq = torch.nan_to_num(qq); vv = torch.nan_to_num(vv)
            rl = torch.arange(e, device=dev).view(e, 1, 1).expand(e, M, nb).reshape(-1)          # only the two targets of this period are expanded
            ro = Rollout(rob, P[ei, k:k + 2][rl], Rm[ei, k:k + 2][rl], torch.full((e * M * nb,), 2, device=dev), qq, tol_p); ro.qd = vv if has_qd else None; ro.alive = valid.clone()
            ro.step(0, lambda q_, n_, w_: aa, False); has_qd = True
            live = (ro.alive & valid).view(e, M * nb); qn = ro.q.view(e, M * nb, 7); vn = ro.qd.view(e, M * nb, 7)
            far[ei] = torch.where(live.any(1), torch.full_like(far[ei], k + 1), far[ei])
            # farthest-point thinning to M survivors per row
            sel = torch.zeros((e, M), dtype=torch.long, device=dev); dmin = torch.where(live, torch.full((e, M * nb), 1e9, device=dev, dtype=F64), torch.full((e, M * nb), -1.0, device=dev, dtype=F64))
            keep = torch.zeros((e, M), dtype=torch.bool, device=dev); ar = torch.arange(e, device=dev)
            for m in range(M):
                j = dmin.argmax(1); good = dmin[ar, j] > 1e-6 if m > 0 else live[ar, j]; sel[:, m] = j; keep[:, m] = good
                dmin = torch.minimum(dmin, torch.where(live, (qn - qn[ar, j].unsqueeze(1)).norm(dim=2), torch.full_like(dmin, -1.0)))
            q[ei] = torch.where(keep.unsqueeze(-1), qn[ar.unsqueeze(1), sel], torch.full((e, M, 7), float('nan'), device=dev, dtype=F64))
            qd[ei] = torch.where(keep.unsqueeze(-1), vn[ar.unsqueeze(1), sel], torch.zeros((e, M, 7), device=dev, dtype=F64))
        ok |= torch.isfinite(q[:, :, 0]).any(1) & (far >= ln - 1)
    return ok.cpu().numpy(), far.cpu().numpy()


def ik(rob, q, p, R, iters=60, tol_p=1e-4, tol_r=1e-3):
    """Damped Newton steps towards the pose from q (minimum-norm); returns q and the converged mask (inside the limits)."""
    with torch.no_grad():
        for _ in range(iters):
            pc, Rc, J, _ = rob.kin.tcp_fk_jac(q); e = torch.cat([p - pc, so3_log(R @ Rc.transpose(1, 2))], 1)
            e = e * (0.2 / e.norm(dim=1, keepdim=True).clamp_min(0.2))
            q = q + (J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + LAM2 * torch.eye(6, device=dev, dtype=F64), e.unsqueeze(-1))).squeeze(-1)
        pc, Rc, _, _ = rob.kin.tcp_fk_jac(q)
        good = ((p - pc).norm(dim=1) < tol_p) & (so3_log(R @ Rc.transpose(1, 2)).norm(dim=1) < tol_r) & ((q >= rob.lo) & (q <= rob.hi)).all(1) \
            & (rob.coll.min_margin(rob.kin.link_transforms(q)) > 0)
    return q, good


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('npz'); ap.add_argument('--robot', default='fr3'); ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--shifts', default='all'); ap.add_argument('--out', default='part0'); ap.add_argument('--starts', type=int, default=8)
    a = ap.parse_args(); z = np.load(a.npz); rob = Robot(a.robot); shifts = list(SHIFTS) if a.shifts == 'all' else a.shifts.split(',')
    lo_n, hi_n = rob.lo.cpu().numpy(), rob.hi.cpu().numpy()
    eps = [i for i in range(len(z['first'])) if z['length'][i] >= 30 and (a.robot != 'fr3' or ((z['q'][z['first'][i]:z['first'][i] + z['length'][i]] >= lo_n) & (z['q'][z['first'][i]:z['first'][i] + z['length'][i]] <= hi_n)).all())]
    eps = eps[:a.n] if a.n else eps; E = len(eps); Tm = int(max(z['length'][i] for i in eps)); print(f'{a.robot}: {E} episodes, longest {Tm} frames', flush=True)
    P = np.zeros((E, Tm, 3)); Rm = np.tile(np.eye(3), (E, Tm, 1, 1)); ln = np.zeros(E, np.int64); q0 = np.zeros((E, 7))
    for r, i in enumerate(eps):
        s, l = z['first'][i], z['length'][i]; P[r, :l] = z['x'][s:s + l, :3]; Rm[r, :l] = Rot.from_euler('xyz', z['x'][s:s + l, 3:]).as_matrix(); P[r, l:] = P[r, l - 1]; Rm[r, l:] = Rm[r, l - 1]; ln[r] = l; q0[r] = z['q'][s]
    out = dict(episode=np.array(eps), length=ln, success=z['success'][eps]); rng = torch.Generator(device=dev); rng.manual_seed(0)
    for name in shifts:
        dx, dy, dz, deg = SHIFTS[name]; Rz = Rot.from_euler('z', deg, degrees=True).as_matrix()
        Ps = T(P @ Rz.T + np.array([dx, dy, dz])); Rs = T(np.einsum('ij,etjk->etik', Rz, Rm)); L = torch.as_tensor(ln, device=dev)
        # given start: from the recorded start (the home posture for another arm), moved to the first pose of this placement
        seed = T(q0) if a.robot == 'fr3' else rob.home.expand(E, 7).clone()
        qs, good = ik(rob, seed, Ps[:, 0], Rs[:, 0]); use = good.nonzero().squeeze(1)
        if name == '0' and a.robot == 'fr3':
            qs, good = T(q0), torch.ones(E, dtype=torch.bool, device=dev); use = good.nonzero().squeeze(1)
        out[f'{name}/reachable'] = good.cpu().numpy(); n = len(use)
        if n == 0:
            continue
        Pu, Ru, Lu, qu = Ps[use], Rs[use], L[use], qs[use]
        for rule in RULES:
            r = run_rule(rob, Pu, Ru, Lu, qu, rule)
            for k_, v_ in r.items():
                full = np.zeros(E, v_.dtype); full[use.cpu().numpy()] = v_; out[f'{name}/{rule}/{k_}'] = full
        # a completed run of any rule is itself a feasible motion: the beam is only needed where every rule failed
        anyok = np.any([out[f'{name}/{rule}/ok'][use.cpu().numpy()] for rule in RULES], 0); okb = anyok.copy(); todo = torch.as_tensor(np.nonzero(~anyok)[0], device=dev)
        if len(todo):
            okb[todo.cpu().numpy()] = beam(rob, Pu[todo], Ru[todo], Lu[todo], qu[todo].unsqueeze(1))[0]
        full = np.zeros(E, bool); full[use.cpu().numpy()] = okb; out[f'{name}/hind_given'] = full
        # other start configurations: random seeds, projected to the first pose
        okf = okb.copy(); todo = torch.as_tensor(np.nonzero(~okb)[0], device=dev); S = a.starts; n2 = len(todo)
        if n2:      # only where no motion was found from the given start
            seeds = rob.lo + (rob.hi - rob.lo) * torch.rand((n2 * S, 7), device=dev, dtype=F64, generator=rng)
            qa, ga = ik(rob, seeds, Pu[todo, 0].repeat_interleave(S, 0), Ru[todo, 0].repeat_interleave(S, 0), iters=150)
            Q0 = torch.where(ga.view(n2, S, 1), qa.view(n2, S, 7), torch.full((n2, S, 7), float('nan'), device=dev, dtype=F64))
            okf[todo.cpu().numpy()] = beam(rob, Pu[todo], Ru[todo], Lu[todo], Q0)[0]
        full = np.zeros(E, bool); full[use.cpu().numpy()] = okf; out[f'{name}/hind_free'] = full
        line = ' '.join(f'{rule} {out[f"{name}/{rule}/ok"][use.cpu().numpy()].mean() * 100:.1f}' for rule in RULES)
        print(f'[{name}] reachable start {n}/{E} | {line} | hindsight: given start {okb.mean() * 100:.1f}, start free {okf.mean() * 100:.1f}', flush=True)
        np.savez_compressed(f'compose/runs/real/replay_{a.out}_{a.robot}.npz', **out)


if __name__ == '__main__':
    main()
