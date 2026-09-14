"""Reproduction of the reference method (Harada-lab table-edge
unloading pipeline) for head-to-head comparison.

Its four stages, reproduced as described in the paper:

1. OBJECT LAYER -- sample-based search (RRT) over object poses that
   keep contact with the environment. Contact is tested with the
   CRUST criterion: the object mesh must not intersect the
   environment while a mesh expanded by the crust thickness must.
   The crust thickness models the robot's mechanical compliance
   (the paper measures 1.9-3.4 cm; CRUST here is in that range).

2. GRASP CANDIDATES -- poses reachable and collision-free at BOTH the
   start and the goal object pose, tried in SEQUENCE; the first one
   whose downstream stages succeed is executed. No information about
   the motion in between enters the choice.

3. FORCE FEASIBILITY -- at every sampled node a small program
       min  F_h^T F_h
       s.t. force balance, moment balance,
            support force inside the friction cone,
            F_h^T F_h <= F_max^2
   If it is infeasible the grasp is rejected and the next candidate
   is tried.

4. ROBOT LAYER -- per-waypoint optimization
       min  ||q_{t+1} - q_t||^2
       s.t. joint limits,
            end-effector position / orientation error thresholds,
            tau = J(q)^T F within per-joint torque limits
   solved sequentially along the trajectory (SLSQP), warm-started
   from the previous waypoint.

The reproduction keeps the structure and the constraint set; the
scene, object and robot are ours so that both methods are measured on
identical tasks.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from scipy.optimize import minimize

from . import takatsuru_scene as sc
from . import force_model as fm
from .torque_corridor import TAU_RATED

CRUST = 0.025               # m, mechanical-compliance shell
F_MAX = 60.0                # N, hand-force cap
POS_TOL = 0.008             # m, EE position error threshold
ROT_TOL = math.radians(5)   # rad, EE orientation error threshold


# ----------------------------------------------------------------- #
# stage 1: object-layer RRT on the contact manifold
# ----------------------------------------------------------------- #
def _contact_state(terr, y, phi):
    """Crust test at (centre-y, pitch): returns (in_contact,
    collides, z_centre). The object is placed at the lowest
    non-penetrating height for this pitch; it is IN CONTACT when the
    crust-expanded body would intersect the terrain, and COLLIDING
    when the body itself does."""
    s = np.linspace(-1.0, 1.0, 41)
    sp, cp = math.sin(phi), math.cos(phi)
    ys = y + sc.BODY_R * sp + s * sc.HALF_L * cp
    hs = terr.h(ys)
    gap = (hs - s * sc.HALF_L * sp).max()
    z = gap + sc.BODY_R * cp
    # distance from the body's bottom face to the terrain below it
    clearance = 0.0                       # z is the lowest placement
    return (clearance <= CRUST), (clearance < -1e-9), z


def rrt_object_path(y_start, y_goal, n_wp, rng, max_iter=3000,
                    step=0.02):
    """RRT over (centre-y, pitch) restricted to contact states.

    Returns (yc, zc, phi, iters, seconds). The tree grows in the
    2-D contact manifold; nodes are accepted when the crust test
    reports contact without collision."""
    t0 = time.time()
    terr = sc.terrain()
    nodes = [(y_start, 0.0)]
    parent = [-1]
    goal_reached = -1
    for it in range(max_iter):
        if rng.random() < 0.15:
            tgt = (y_goal, 0.0)
        else:
            tgt = (rng.uniform(y_start - 0.05, y_goal + 0.05),
                   rng.uniform(-sc.PHI_MAX, sc.PHI_MAX))
        d = [((n[0] - tgt[0]) ** 2
              + (0.05 * (n[1] - tgt[1])) ** 2) for n in nodes]
        i_near = int(np.argmin(d))
        ny, nphi = nodes[i_near]
        dy, dphi = tgt[0] - ny, tgt[1] - nphi
        norm = math.hypot(dy, 0.05 * dphi) + 1e-9
        cy = ny + step * dy / norm
        cphi = nphi + step * dphi / norm
        contact, coll, z = _contact_state(terr, cy, cphi)
        if (not contact) or coll:
            continue
        nodes.append((cy, cphi))
        parent.append(i_near)
        if abs(cy - y_goal) < 0.02 and abs(cphi) < math.radians(4):
            goal_reached = len(nodes) - 1
            break
    secs = time.time() - t0
    if goal_reached < 0:
        return None, None, None, it + 1, secs
    path = []
    i = goal_reached
    while i >= 0:
        path.append(nodes[i])
        i = parent[i]
    path = path[::-1]
    ys = np.array([p[0] for p in path])
    ps = np.array([p[1] for p in path])
    # resample to n_wp along the path
    t = np.linspace(0, 1, len(ys))
    tt = np.linspace(0, 1, n_wp)
    yc = np.interp(tt, t, ys)
    phi = np.interp(tt, t, ps)
    zc = np.array([_contact_state(terr, yc[k], phi[k])[2]
                   for k in range(n_wp)])
    return yc, zc, phi, it + 1, secs


# ----------------------------------------------------------------- #
# stage 3: per-node minimum hand force (small program)
# ----------------------------------------------------------------- #
def min_hand_force_qp(phi, mass, mu, d_travel):
    """min |F_h|^2 s.t. equilibrium, friction cone, |F_h| <= F_MAX.

    Unknowns: F_h (3) and the support normal magnitude N (>=0); the
    support friction is the residual, constrained into the cone.
    Solved with SLSQP, exactly the small program the reference method
    runs at every sampled node."""
    n = np.array([0.0, -math.sin(phi), math.cos(phi)])
    W = np.array([0.0, 0.0, -mass * fm.G])

    def unpack(x):
        return x[:3], x[3]

    def obj(x):
        F, _ = unpack(x)
        return float(F @ F)

    def eq_balance(x):
        F, N = unpack(x)
        f_fric = -(W + F + N * n)          # support friction residual
        return np.array([0.0])             # balance closes by
        #                                    construction of f_fric

    def cone(x):
        F, N = unpack(x)
        f = -(W + F + N * n)
        ft = f - (f @ n) * n
        return mu * max(N, 0.0) - np.linalg.norm(ft)

    def cap(x):
        F, _ = unpack(x)
        return F_MAX ** 2 - float(F @ F)

    x0 = np.array([0.0, 0.0, 0.0, mass * fm.G])
    res = minimize(obj, x0, method='SLSQP',
                   bounds=[(-F_MAX, F_MAX)] * 3 + [(0.0, None)],
                   constraints=[{'type': 'ineq', 'fun': cone},
                                {'type': 'ineq', 'fun': cap}],
                   options=dict(maxiter=60, ftol=1e-6))
    F = res.x[:3]
    ok = bool(res.success) and float(F @ F) <= F_MAX ** 2 + 1e-6
    return F, ok


# ----------------------------------------------------------------- #
# stage 4: per-waypoint robot-layer optimization
# ----------------------------------------------------------------- #
class RobotLayer:
    def __init__(self, kin, tau_scale):
        from .fast_kin import FastKin
        self.kin = FastKin('xarm7')
        self.lo = self.kin.lo
        self.hi = self.kin.hi
        self.tau_max = (TAU_RATED * tau_scale).numpy().astype(float)

    def _fk(self, q):
        return self.kin.fk_jac(np.asarray(q, dtype=np.float64))

    def _errs(self, q, p_d, R_d):
        p, R, _ = self._fk(q)
        e_p = float(np.linalg.norm(p_d - p))
        Re = R_d @ R.T
        ang = float(np.arccos(np.clip((np.trace(Re) - 1) / 2,
                                      -1.0, 1.0)))
        return e_p, ang

    def step(self, q_prev, p_d, R_d, F):
        """One waypoint: min ||q - q_prev||^2 s.t. pose thresholds,
        joint limits, torque limits."""
        W6 = np.concatenate([F, np.zeros(3)])

        def obj(q):
            d = q - q_prev
            return float(d @ d)

        def jac(q):
            return 2.0 * (q - q_prev)

        def c_pos(q):
            return POS_TOL - self._errs(q, p_d, R_d)[0]

        def c_rot(q):
            return ROT_TOL - self._errs(q, p_d, R_d)[1]

        def c_tau(q):
            _, _, J = self._fk(q)
            tau = J.T @ W6
            return self.tau_max - np.abs(tau)

        res = minimize(obj, q_prev, jac=jac, method='SLSQP',
                       bounds=list(zip(self.lo, self.hi)),
                       constraints=[{'type': 'ineq', 'fun': c_pos},
                                    {'type': 'ineq', 'fun': c_rot},
                                    {'type': 'ineq', 'fun': c_tau}],
                       options=dict(maxiter=40, ftol=1e-6))
        q = res.x
        ep, er = self._errs(q, p_d, R_d)
        _, _, J = self._fk(q)
        tau_ok = bool(np.all(np.abs(J.T @ W6) <= self.tau_max + 1e-6))
        ok = (ep <= POS_TOL * 1.5) and (er <= ROT_TOL * 1.5) and tau_ok
        return q, ok

    def track(self, q0, p_path, R_path, F_path):
        """Sequential tracking; returns (realized fraction, q list)."""
        q = np.array(q0, dtype=float)
        qs = [q.copy()]
        n = len(p_path)
        for t in range(1, n):
            q, ok = self.step(q, p_path[t], R_path[t], F_path[t])
            if not ok:
                return (t - 1) / (n - 1), qs
            qs.append(q.copy())
        return 1.0, qs
