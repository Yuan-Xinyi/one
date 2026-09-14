"""Table-edge unloading scenario (the reference scenario of the
Harada-lab work this study compares against).

A heavy slab starts lying on a table, is pushed toward the edge,
pivots over the convex corner, slides down the drop, and settles flat
on the lower surface -- the push / slide / pivot sequence a person
uses to take a bookshelf off a table, with the object in contact with
the environment at every instant.

Terrain (extruded along x, profile in y):
    table top  z = 0        y < Y_EDGE
    drop       -DROP over RUN   (a ~65 deg descent; the table edge is
                                 a CONVEX corner, so the resting
                                 family there is the pivot family)
    lower deck z = -DROP    y > Y_EDGE + RUN

Object: a slab (half-length HALF_L along travel, half-height BODY_R),
mass MASS. Grasps: NG top-face grasps spaced along the long axis, each
with two approach yaws -- the candidate set both methods choose from.

The contact family is solved with a WIDE pitch grid (the object tilts
to the descent angle while pivoting), which the resting solver handles
without modification.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .terrain import Terrain, resting_fields

Y_EDGE = 0.45
RUN = 0.07
DROP = 0.15
HALF_L = 0.11
BODY_R = 0.05
MASS = 10.0
MU = 0.3
# Extended rear-ward: the ceiling analysis showed the task-level
# ceiling is set by the grasp set, not the controller -- adding the
# -0.09 pair alone lifted it from 0.883 to 0.975, because gripping
# near the trailing end keeps the arm away from the drop and the
# moment arm short. Half-length is 0.11, so -0.09 is 2 cm from the end.
GRASP_OFFSETS = (-0.09, -0.07, -0.05, -0.035, -0.02, 0.0,
                 0.02, 0.035, 0.05, 0.07, 0.09)
GRASP_YAWS = (0.0, math.pi)
N_GRASPS = len(GRASP_OFFSETS) * len(GRASP_YAWS)
PHI_MAX = math.radians(80.0)


def terrain():
    return Terrain([(-1.0, 0.0), (Y_EDGE, 0.0),
                    (Y_EDGE + RUN, -DROP), (1.5, -DROP)])


def _lowest_at(terr, y, phis, s_samp):
    """Lowest non-penetrating centre height at centre-y `y` for every
    pitch in `phis` (vectorised over the pitch grid)."""
    sp, cp = np.sin(phis), np.cos(phis)
    ys = (y + BODY_R * sp[:, None]
          + s_samp[None, :] * HALF_L * cp[:, None])
    hs = terr.h(ys)
    z_face = (hs - s_samp[None, :] * HALF_L * sp[:, None]).max(axis=1)
    return z_face + BODY_R * cp


def contact_path(y_start, y_goal, n_wp, rate_deg=2.5):
    """Object pose sequence: the CONTINUOUS branch of the contact
    family, not the pointwise lowest pose.

    A held object pushed over a convex edge pivots about that edge:
    the pose stays in contact and the pitch changes continuously. The
    pointwise argmin instead jumps between the flat-on-table branch
    and the down-the-descent branch (a ~53 deg step here), which is a
    selection discontinuity, not a physical one. Walking the family
    with a per-step pitch rate limit recovers the push / pivot /
    settle sequence."""
    terr = terrain()
    yc = np.linspace(y_start, y_goal, n_wp)
    phis = np.linspace(-PHI_MAX, PHI_MAX, 321)
    s_samp = np.linspace(-1.0, 1.0, 81)
    rate = math.radians(rate_deg)
    z_out = np.zeros(n_wp)
    ph_out = np.zeros(n_wp)
    phi_prev = 0.0
    for i, y in enumerate(yc):
        z_all = _lowest_at(terr, y, phis, s_samp)
        ok = np.abs(phis - phi_prev) <= rate
        cand = np.where(ok)[0]
        j = cand[np.argmin(z_all[cand])]
        phi_prev = float(phis[j])
        ph_out[i] = phi_prev
        z_out[i] = z_all[j]
    return yc, z_out, ph_out


def grasp_table(device='cpu'):
    """(G, 3) positions and (G, 3, 3) rotations in the OBJECT frame.

    Object frame: x across travel, y along travel, z up. A top grasp
    sits on the +z face at offset s along y; the end-effector z axis
    points into the object (-z), its x axis along +/- object x."""
    ps, Rs = [], []
    for s in GRASP_OFFSETS:
        for yaw in GRASP_YAWS:
            c, sy = math.cos(yaw), math.sin(yaw)
            x_o = np.array([c, sy, 0.0])
            y_o = np.array([-sy, c, 0.0])
            R = np.stack([x_o, -y_o, np.array([0.0, 0.0, -1.0])],
                         axis=1)
            ps.append([0.0, s, BODY_R])
            Rs.append(R)
    return (torch.tensor(np.array(ps), dtype=torch.float32,
                         device=device),
            torch.tensor(np.array(Rs), dtype=torch.float32,
                         device=device))


def object_frames(x0, yc, zc, phi, device='cpu'):
    """World object pose along the path: (T,3) positions, (T,3,3)
    rotations (tilt about the world x axis, i.e. the fold line)."""
    T = len(yc)
    p = torch.tensor(np.stack([np.full(T, x0), yc, zc], axis=1),
                     dtype=torch.float32, device=device)
    ph = torch.tensor(phi, dtype=torch.float32, device=device)
    c, s = torch.cos(ph), torch.sin(ph)
    R = torch.zeros((T, 3, 3), device=device)
    R[:, 0, 0] = 1.0
    R[:, 1, 1], R[:, 1, 2] = c, -s
    R[:, 2, 1], R[:, 2, 2] = s, c
    return p, R


def ee_path(x0, yc, zc, phi, g_p, g_R, device='cpu'):
    """End-effector pose sequence for one grasp."""
    p_o, R_o = object_frames(x0, yc, zc, phi, device)
    p_ee = p_o + (R_o @ g_p.view(1, 3, 1)).squeeze(-1)
    R_ee = R_o @ g_R.unsqueeze(0)
    return p_ee, R_ee
