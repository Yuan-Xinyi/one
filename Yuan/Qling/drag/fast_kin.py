"""Fast single-configuration FK / Jacobian for the xArm7 (numpy).

The reproduced reference pipeline solves a nonlinear program per
waypoint; SLSQP evaluates the constraints and their finite-difference
gradients hundreds of times per waypoint, so the kinematics must be
cheap. This mirrors BatchedChainKinematics exactly (same spec, same
frames) but for one configuration at a time and without torch
overhead -- verified against it to 1e-6.
"""
from __future__ import annotations

import numpy as np

from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.kinematics.batched_chain_kin import SPECS  # noqa: E402


class FastKin:
    def __init__(self, name='xarm7'):
        spec = SPECS[name]
        self.n = len(spec['joints'])
        self.Rl = np.array([j[0] for j in spec['joints']],
                           dtype=np.float64)
        self.pl = np.array([j[1] for j in spec['joints']],
                           dtype=np.float64)
        self.axis = np.array([j[2] for j in spec['joints']],
                             dtype=np.float64)
        self.lo = np.array(spec['lmt_lo'], dtype=np.float64)
        self.hi = np.array(spec['lmt_up'], dtype=np.float64)
        self._cache = {}

    def fk_jac(self, q):
        key = q.tobytes()
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        R = np.eye(3)
        p = np.zeros(3)
        zs = np.empty((self.n, 3))
        ps = np.empty((self.n, 3))
        for i in range(self.n):
            p = p + R @ self.pl[i]
            R = R @ self.Rl[i]
            zs[i] = R @ self.axis[i]
            ps[i] = p
            c, s = np.cos(q[i]), np.sin(q[i])
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            R = R @ Rz
        J = np.empty((6, self.n))
        for i in range(self.n):
            J[:3, i] = np.cross(zs[i], p - ps[i])
            J[3:, i] = zs[i]
        out = (p, R, J)
        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[key] = out
        return out
