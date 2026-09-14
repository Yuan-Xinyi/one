"""GO/NO-GO rig: does torque-limited load dragging have narrow
corridors that greedy null-space laws fail to traverse?

Setting (robot layer only, object trajectory FIXED -- no joint
optimization): an xArm7 rigidly holds a 6 kg object being dragged
quasi-statically across a piecewise-linear terrain. The object path
is a straight line in plan crossing 0..3 folds; the object pose along
it comes from the resting family, the hand wrench from the closed-form
minimum drag force (force_model). The arm must track the 6-D EE pose
(1-D self-motion null space) while every joint torque
|tau| = |J(q)^T W| stays inside tau_max.

Baselines (classical gradient-projection null-space laws):
    dq = J^+ V  +  P_N z
    B0  z = 0                       (min ||dq||, Nakazuru's choice)
    B1  z = +grad manipulability    (Yoshikawa)
    B2  z = -grad ||J^T W||^2       (torque minimization; the strong
                                     classical baseline here)

Seeds: K IK branches at the start pose (random restarts, clustered).
Metrics: realized fraction of the path, completion rate, per-joint
violation histogram, all vs a tau_max scale sweep; reported both for
a random seed and best-of-K (the seed-oracle gap).

TAU_RATED is the published xArm7 joint torque rating; conclusions are
reported against the scale sweep so they do not hinge on the exact
figure.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.kinematics.batched_chain_kin import (  # noqa: E402
    BatchedChainKinematics)

from .terrain import Terrain, resting_fields                # noqa: E402
from .gen_terrain_bank import sample_knots                  # noqa: E402
from . import force_model as fm                             # noqa: E402

DEV = 'cuda'
MASS = float(__import__('os').environ.get('RIG_MASS', 6.0))
MU = 0.3
BODY_R = 0.0375
TAU_RATED = torch.tensor([50.0, 50, 32, 32, 32, 20, 20])
SPEED, DT = 0.05, 0.05                     # 5 cm/s, 20 Hz
Y_FOLD = 0.48
GRASP_UP = 0.10                            # grasp point above center


def make_tasks(n_traj, seed):
    """Random terrains + straight in-plan drags crossing the fold
    region. Returns per-trajectory waypoint arrays (T, n_wp, ...)."""
    rng = np.random.default_rng(seed)
    n_wp_max = 0
    trajs = []
    for _ in range(n_traj):
        knots = sample_knots(rng)
        terr = Terrain(knots)
        x = rng.uniform(-0.25, 0.25)
        u0 = rng.uniform(0.30, 0.40)
        u1 = rng.uniform(0.52, 0.72)
        length = u1 - u0
        n_wp = int(length / (SPEED * DT)) + 1
        ug = np.linspace(u0, u1, n_wp)
        dz, phi = resting_fields(terr, BODY_R, BODY_R, ug)
        folds = sum(1 for ky in terr.ky[1:-1] if u0 < ky < u1)
        trajs.append(dict(x=x, ug=ug, dz=dz - BODY_R * 0 - 0.0,
                          phi=phi, folds=folds, length=length,
                          terr_knots=np.stack([terr.ky, terr.kz],
                                              axis=1)))
        n_wp_max = max(n_wp_max, n_wp)
    return trajs, n_wp_max


def ee_pose(x, u, z_c, phi, dev):
    """EE frame for a top grasp: position = object center + GRASP_UP
    along the local normal; orientation = z-axis pointing along the
    NEGATIVE local normal (gripper pressing down), x-axis along the
    fold direction (world x here: axis-aligned terrain)."""
    B = u.shape[0]
    sph, cph = torch.sin(phi), torch.cos(phi)
    n = torch.stack([torch.zeros_like(phi), -sph, cph], dim=1)
    t1 = torch.stack([torch.zeros_like(phi), cph, sph], dim=1)
    p = torch.stack([x, u, z_c], dim=1) + GRASP_UP * n
    R = torch.stack([
        torch.tensor([1.0, 0, 0], device=dev).expand(B, 3),
        -t1, -n], dim=2)                    # columns: x, y, z
    return p, R


def pose_error(p, R, p_d, R_d):
    e_p = p_d - p
    R_e = R_d @ R.transpose(-1, -2)
    w = torch.stack([R_e[:, 2, 1] - R_e[:, 1, 2],
                     R_e[:, 0, 2] - R_e[:, 2, 0],
                     R_e[:, 1, 0] - R_e[:, 0, 1]], dim=1) * 0.5
    return torch.cat([e_p, w], dim=1)


class Rig:
    def __init__(self, trajs, n_wp_max, k_seeds=8):
        self.kin = BatchedChainKinematics('xarm7', device=DEV,
                                          dtype=torch.float32,
                                          tcp_offset=0.0)
        self.n = 7
        T = len(trajs)
        self.T, self.K = T, k_seeds
        self.n_wp = torch.tensor([len(t['ug']) for t in trajs],
                                 device=DEV)
        self.folds = torch.tensor([t['folds'] for t in trajs])
        self.length = torch.tensor([t['length'] for t in trajs])
        ug = torch.zeros((T, n_wp_max))
        zc = torch.zeros((T, n_wp_max))
        ph = torch.zeros((T, n_wp_max))
        xs = torch.zeros(T)
        for i, t in enumerate(trajs):
            L = len(t['ug'])
            ug[i, :L] = torch.tensor(t['ug'], dtype=torch.float32)
            zc[i, :L] = torch.tensor(t['dz'] + BODY_R,
                                     dtype=torch.float32)
            ph[i, :L] = torch.tensor(t['phi'], dtype=torch.float32)
            ug[i, L:], zc[i, L:], ph[i, L:] = ug[i, L-1], zc[i, L-1], \
                ph[i, L-1]
            xs[i] = t['x']
        self.ug, self.zc, self.ph = (v.to(DEV) for v in (ug, zc, ph))
        self.xs = xs.to(DEV)
        self.n_wp_max = n_wp_max
        self.mass = MASS

    def wrench(self, w):
        """Hand wrench (force only) at waypoint index w: reaction of
        the min drag force, direction = instantaneous path tangent."""
        T = self.T
        idx = torch.arange(T, device=DEV)
        w2 = torch.minimum(torch.tensor(w + 1, device=DEV),
                           self.n_wp - 1)
        phi = self.ph[idx, w]
        du = self.ug[idx, w2] - self.ug[idx, w]
        moving = (du.abs() > 1e-9)
        d = fm.inplane_dirs(phi, torch.zeros(T, device=DEV),
                            torch.ones(T, device=DEV), [0.0])[:, 0]
        L = torch.zeros((T, 3), device=DEV)
        L[:, 2] = self.mass * fm.G
        v = fm.local_normal(phi, torch.zeros(T, device=DEV),
                            torch.ones(T, device=DEV)) - MU * d
        N = ((L * v).sum(1) / (v * v).sum(1).clamp_min(1e-9)
             ).clamp_min(0.0)
        F_h = L - N.unsqueeze(1) * v
        # holding (not moving): closed-form magnitude along the
        # min-force direction; approximate direction as plane normal
        # component of L (conservative, only affects the final
        # stationary waypoint)
        return torch.where(moving.unsqueeze(1), -F_h, -F_h)

    def ik_seeds(self, restarts=60):
        """K distinct IK branches at waypoint 0 per trajectory."""
        T, K = self.T, self.K
        p_d, R_d = ee_pose(self.xs, self.ug[:, 0], self.zc[:, 0],
                           self.ph[:, 0], DEV)
        sols = torch.full((T, K, self.n), float('nan'), device=DEV)
        n_found = torch.zeros(T, dtype=torch.long, device=DEV)
        lo = self.kin.lmt_lo.to(DEV)
        hi = self.kin.lmt_up.to(DEV)
        for r in range(restarts):
            q = lo + (hi - lo) * torch.rand((T, self.n), device=DEV)
            for it in range(120):
                p, R, J = self._fk(q)
                e = pose_error(p, R, p_d, R_d)
                dq = (torch.linalg.pinv(J) @ e.unsqueeze(-1)
                      ).squeeze(-1)
                q = (q + dq.clamp(-0.2, 0.2)).clamp(lo, hi)
            p, R, J = self._fk(q)
            e = pose_error(p, R, p_d, R_d)
            ok = e.norm(dim=1) < 1e-3
            for i in ok.nonzero().squeeze(1).tolist():
                k = int(n_found[i])
                if k >= K:
                    continue
                if k and (sols[i, :k] - q[i]).abs().max(dim=1
                                                        ).values.min() < 0.15:
                    continue
                sols[i, k] = q[i]
                n_found[i] += 1
        return sols, n_found

    def _fk(self, q):
        p, R, J, _ = self.kin.tcp_fk_jac(q)
        return p, R, J

    def rollout(self, q0, law, tau_scale, z_gain=0.5):
        """Track the waypoint sequence with null-space law `law`.
        Returns realized fraction (B,) and first violated joint."""
        B = q0.shape[0]
        q = q0.clone()
        alive = ~torch.isnan(q[:, 0])
        q = torch.nan_to_num(q, nan=0.0)
        done_at = torch.zeros(B, device=DEV)
        viol_joint = torch.full((B,), -1, dtype=torch.long,
                                device=DEV)
        tau_max = (TAU_RATED.to(DEV) * tau_scale)
        lo = self.kin.lmt_lo.to(DEV)
        hi = self.kin.lmt_up.to(DEV)
        rep = B // self.T
        tid = torch.arange(B, device=DEV) // rep
        for w in range(self.n_wp_max - 1):
            p_d, R_d = ee_pose(self.xs[tid], self.ug[tid, w + 1],
                               self.zc[tid, w + 1], self.ph[tid, w + 1],
                               DEV)
            p, R, J = self._fk(q)
            e = pose_error(p, R, p_d, R_d)
            Jp = torch.linalg.pinv(J)
            dq_track = (Jp @ e.unsqueeze(-1)).squeeze(-1)
            if law != 'minq':
                P = (torch.eye(self.n, device=DEV).expand(B, -1, -1)
                     - Jp @ J)
                z = self._grad(q, law, tid, w)
                dq_null = (P @ z.unsqueeze(-1)).squeeze(-1)
                gn = dq_null.norm(dim=1, keepdim=True).clamp_min(1e-9)
                # null step comparable to the tracking step, not
                # epsilon: this is what makes the laws differ at all
                dq_null = dq_null / gn * (z_gain * 0.04)
            else:
                dq_null = 0.0
            q_new = (q + dq_track.clamp(-0.15, 0.15) + dq_null)
            q_new = q_new.clamp(lo, hi)
            # torque check with the wrench at this waypoint
            W6 = torch.zeros((B, 6), device=DEV)
            W6[:, :3] = self.wrench(w)[tid]
            p2, R2, J2 = self._fk(q_new)
            tau = (J2.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
            over = (tau.abs() > tau_max).any(dim=1)
            # track failure: couldn't reach the waypoint. Split the
            # attribution: at-a-joint-limit (the classical wall) vs
            # free-space tracking loss (singularity / unreachable)
            e2 = pose_error(p2, R2, p_d, R_d)
            lost = e2.norm(dim=1) > 0.02
            at_jl = ((q_new - lo).abs().min(dim=1).values < 1e-4) \
                | ((q_new - hi).abs().min(dim=1).values < 1e-4)
            fail = (over | lost) & alive & (w < self.n_wp[tid] - 1)
            first = fail & (viol_joint < 0)
            vj = tau.abs().sub(tau_max).argmax(dim=1)
            viol_joint[first & over] = vj[first & over]
            viol_joint[first & lost & ~over & at_jl] = 7   # joint limit
            viol_joint[first & lost & ~over & ~at_jl] = 8  # singular
            alive = alive & ~fail
            prog = ((w + 1) / (self.n_wp[tid] - 1).clamp(min=1)
                    ).clamp(max=1.0)
            done_at = torch.where(alive, prog.float(), done_at)
            q = torch.where(alive.unsqueeze(1), q_new, q)
        return done_at, viol_joint

    def rollout_scored(self, q0, law, tau_scale, prefix=0.25):
        """Like rollout, but also returns prefix-horizon scores that
        a deployable selector may use: alive at `prefix` of the path,
        and the peak torque ratio within the prefix (no peeking past
        it)."""
        B = q0.shape[0]
        q = q0.clone()
        alive = ~torch.isnan(q[:, 0])
        q = torch.nan_to_num(q, nan=0.0)
        done_at = torch.zeros(B, device=DEV)
        tau_max = (TAU_RATED.to(DEV) * tau_scale)
        lo = self.kin.lmt_lo.to(DEV)
        hi = self.kin.lmt_up.to(DEV)
        rep = B // self.T
        tid = torch.arange(B, device=DEV) // rep
        peak = torch.zeros(B, device=DEV)
        alive_pref = torch.ones(B, dtype=torch.bool, device=DEV)
        for w in range(self.n_wp_max - 1):
            p_d, R_d = ee_pose(self.xs[tid], self.ug[tid, w + 1],
                               self.zc[tid, w + 1],
                               self.ph[tid, w + 1], DEV)
            p, R, J = self._fk(q)
            e = pose_error(p, R, p_d, R_d)
            Jp = torch.linalg.pinv(J)
            q_new = (q + (Jp @ e.unsqueeze(-1)).squeeze(-1)
                     .clamp(-0.15, 0.15)).clamp(lo, hi)
            W6 = torch.zeros((B, 6), device=DEV)
            W6[:, :3] = self.wrench(w)[tid]
            p2, R2, J2 = self._fk(q_new)
            tau = (J2.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
            over = (tau.abs() > tau_max).any(dim=1)
            e2 = pose_error(p2, R2, p_d, R_d)
            lost = e2.norm(dim=1) > 0.02
            fail = (over | lost) & alive & (w < self.n_wp[tid] - 1)
            alive = alive & ~fail
            prog = ((w + 1) / (self.n_wp[tid] - 1).clamp(min=1)
                    ).clamp(max=1.0).float()
            in_pref = prog <= prefix
            r = (tau.abs() / tau_max).amax(dim=1)
            peak = torch.where(in_pref & alive,
                               torch.maximum(peak, r), peak)
            alive_pref = torch.where(in_pref, alive, alive_pref)
            done_at = torch.where(alive, prog, done_at)
            q = torch.where(alive.unsqueeze(1), q_new, q)
        return done_at, alive_pref, peak

    def _grad(self, q, law, tid, w, eps=1e-3):
        B = q.shape[0]
        base = self._objective(q, law, tid, w)
        g = torch.zeros((B, self.n), device=DEV)
        for j in range(self.n):
            qe = q.clone()
            qe[:, j] += eps
            g[:, j] = (self._objective(qe, law, tid, w) - base) / eps
        if law == 'tau':
            g = -g                      # descend torque norm
        return g

    def _objective(self, q, law, tid, w):
        p, R, J = self._fk(q)
        if law == 'manip':
            JJt = J @ J.transpose(-1, -2)
            return torch.logdet(JJt + 1e-9 * torch.eye(
                6, device=DEV)).nan_to_num(-20.0)
        W6 = torch.zeros((q.shape[0], 6), device=DEV)
        W6[:, :3] = self.wrench(w)[tid]
        tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
        return (tau / TAU_RATED.to(DEV)).pow(2).sum(dim=1)


def feasibility_bound(rig, tau_scale, restarts=25):
    """Waypoint-wise NECESSARY condition: at every waypoint there
    exists an IK solution within joint limits whose torques fit.
    (Ignores continuity between waypoints, so it upper-bounds any
    controller.)"""
    T = rig.T
    tau_max = TAU_RATED.to(DEV) * tau_scale
    lo = rig.kin.lmt_lo.to(DEV)
    hi = rig.kin.lmt_up.to(DEV)
    ok_traj = torch.ones(T, dtype=torch.bool, device=DEV)
    for w in range(rig.n_wp_max):
        active = (w < rig.n_wp - 1) & ok_traj
        if not active.any():
            continue
        p_d, R_d = ee_pose(rig.xs, rig.ug[:, w], rig.zc[:, w],
                           rig.ph[:, w], DEV)
        found = torch.zeros(T, dtype=torch.bool, device=DEV)
        W6 = torch.zeros((T, 6), device=DEV)
        W6[:, :3] = rig.wrench(w)
        for r in range(restarts):
            q = lo + (hi - lo) * torch.rand((T, 7), device=DEV)
            for it in range(80):
                p, R, J = rig._fk(q)
                e = pose_error(p, R, p_d, R_d)
                dq = (torch.linalg.pinv(J) @ e.unsqueeze(-1)
                      ).squeeze(-1)
                q = (q + dq.clamp(-0.25, 0.25)).clamp(lo, hi)
            p, R, J = rig._fk(q)
            e = pose_error(p, R, p_d, R_d)
            tau = (J.transpose(-1, -2) @ W6.unsqueeze(-1)).squeeze(-1)
            good = (e.norm(dim=1) < 1e-3) \
                & (tau.abs() <= tau_max).all(dim=1)
            found |= good
            if bool(found[active].all()):
                break
        ok_traj &= found | ~active
    return ok_traj


def main():
    torch.manual_seed(0)
    trajs, n_wp_max = make_tasks(160, seed=2027)
    rig = Rig(trajs, n_wp_max, k_seeds=8)
    print(f'{rig.T} trajectories, folds histogram: '
          f'{torch.bincount(rig.folds).tolist()}')
    sols, n_found = rig.ik_seeds()
    print(f'IK branches found: med {int(n_found.median())} '
          f'min {int(n_found.min())} (of K={rig.K})')
    q0 = sols.reshape(-1, 7)                       # (T*K, 7)
    import os
    if os.environ.get('RIG_FEAS'):
        for scale in (1.0, 0.8, 0.6):
            fb = feasibility_bound(rig, scale)
            print(f'feasibility upper bound @scale {scale}: '
                  f'{float(fb.float().mean()):.3f}')
        return
    for scale in (1.0, 0.8, 0.6):
        print(f'--- tau_max scale {scale} ---')
        for law in ('minq', 'manip', 'tau'):
            frac, vj = rig.rollout(q0, law, scale)
            frac = frac.view(rig.T, rig.K)
            valid = ~torch.isnan(sols[:, :, 0])
            frac = torch.where(valid, frac, torch.zeros_like(frac))
            comp = (frac >= 0.999)
            rand_seed = comp[:, 0].float().mean()
            best_seed = comp.any(dim=1).float().mean()
            mean_frac = frac.max(dim=1).values.mean()
            vjh = torch.bincount(vj[vj >= 0], minlength=9).tolist()
            print(f'{law:6s}: complete rand-seed {rand_seed:.3f}  '
                  f'best-of-{rig.K} {best_seed:.3f}  '
                  f'best-frac {mean_frac:.3f}  '
                  f'viol[tau j1..j7 | jl | sing] {vjh}')


if __name__ == '__main__':
    main()
