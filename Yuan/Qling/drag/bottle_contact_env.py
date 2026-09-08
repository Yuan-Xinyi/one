"""RELAXED-CONTACT drag regime: the object must stay IN CONTACT with
the terrain but need not rest flush on it.

The flush regime slaves both height and pitch to the resting field
(3 equality rows, 3 free DOF). Here the pitch becomes a POLICY
DEGREE OF FREEDOM and only the height is slaved -- to the 3-D contact
family Zc(u, psi, phi): the lowest non-penetrating center height at
the CURRENT pitch (>=1 contact point by construction, terrain.
contact_slab). Rows:

    r1:  v_cz - Zu v_cy - Zpsi w_z - Zphi w_x = 0   (stay on Zc)
    r2:  w_y = 0            (attitude stays in the Rx(phi) Rz(psi)
                             family: no roll)
    r3:  0                  (rank-2: the null space is 4-D -- two
                             translations, spin, AND pitch rate)

Success additionally requires settling near the RESTING pitch at the
goal (|phi - phi*| <= 6 deg): arriving tilted is not placed. The
steep-field governor is dropped -- with the pitch un-slaved there is
no pitch-rate spike to protect against; sharp folds can be PIVOTED
over at speed, which is the point of the relaxation.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .drag_env import damped_pinv
from .bottle_env import BottleCompareEnv
from .bottle_terrain_scan import BottleTerrainScanEnv

TILT_SUCC = math.radians(6.0)
TILT_MAX = math.radians(58.0)


class BottleContactEnv(BottleTerrainScanEnv):

    OBS_DIM = BottleTerrainScanEnv.OBS_DIM + 2   # + phi, phi - phi*

    def _build_field_table(self):
        super()._build_field_table()
        assert self.cfg.contact_bank, 'needs cfg.contact_bank'
        c = np.load(self.cfg.contact_bank)
        self.cu = torch.tensor(c['u'])
        self.cpsi = torch.tensor(c['psi'])
        self.cphi = torch.tensor(c['phi'])
        for f in ('zc', 'zu', 'zpsi', 'zphi'):
            setattr(self, f'ct_{f}', torch.tensor(c[f]))

    # -- contact-family lookup (trilinear) -----------------------------
    def _cfields(self, y_c, psi, phi, rows=None):
        tid = self._tid_for(y_c, rows)
        u = y_c.clamp(float(self.cu[0]), float(self.cu[-1]))
        s = psi.clamp(float(self.cpsi[0]), float(self.cpsi[-1]))
        f = phi.clamp(float(self.cphi[0]), float(self.cphi[-1]))
        iu = torch.bucketize(u, self.cu).clamp(1, len(self.cu) - 1)
        ip = torch.bucketize(s, self.cpsi).clamp(1, len(self.cpsi) - 1)
        ig = torch.bucketize(f, self.cphi).clamp(1, len(self.cphi) - 1)
        wu = ((u - self.cu[iu - 1])
              / (self.cu[iu] - self.cu[iu - 1]).clamp_min(1e-9))
        wp = ((s - self.cpsi[ip - 1])
              / (self.cpsi[ip] - self.cpsi[ip - 1]).clamp_min(1e-9))
        wg = ((f - self.cphi[ig - 1])
              / (self.cphi[ig] - self.cphi[ig - 1]).clamp_min(1e-9))

        def pick(t):
            def bi(igx):
                a = (t[tid, igx, ip - 1, iu - 1] * (1 - wu)
                     + t[tid, igx, ip - 1, iu] * wu)
                b = (t[tid, igx, ip, iu - 1] * (1 - wu)
                     + t[tid, igx, ip, iu] * wu)
                return a * (1 - wp) + b * wp
            return bi(ig - 1) * (1 - wg) + bi(ig) * wg
        return (pick(self.ct_zc), pick(self.ct_zu),
                pick(self.ct_zpsi), pick(self.ct_zphi))

    def _phi_of(self, R):
        R_obj = R @ self.g_R[self.grasp_idx].transpose(-1, -2)
        u_b = R_obj[:, :, 1]
        return torch.atan2(-u_b[:, 1], u_b[:, 2]), u_b

    # -- constraint hooks ----------------------------------------------
    def _constraint_rows(self, J, p, R):
        if not hasattr(self, 'grasp_idx'):
            return BottleCompareEnv._constraint_rows(self, J, p, R)
        center, hd = self._center(p, R)
        phi, _ = self._phi_of(R)
        _, zu, zpsi, zphi = self._cfields(center[:, 1], hd, phi)
        self._phi_now = phi
        r = p - center
        Jv, Jw = J[:, :3, :], J[:, 3:, :]
        v_cy = (Jv[:, 1, :] - r[:, 0:1] * Jw[:, 2, :]
                + r[:, 2:3] * Jw[:, 0, :])
        v_cz = (Jv[:, 2, :] - r[:, 1:2] * Jw[:, 0, :]
                + r[:, 0:1] * Jw[:, 1, :])
        r1 = (v_cz - zu.unsqueeze(1) * v_cy
              - zpsi.unsqueeze(1) * Jw[:, 2, :]
              - zphi.unsqueeze(1) * Jw[:, 0, :])
        r2 = Jw[:, 1, :]
        r3 = torch.zeros_like(r1)
        return torch.stack([r1, r2, r3], dim=1)

    def _hold_targets(self, p, R):
        if not hasattr(self, 'grasp_idx'):
            return BottleCompareEnv._hold_targets(self, p, R)
        center, hd = self._center(p, R)
        phi, _ = self._phi_of(R)
        zc, _, _, _ = self._cfields(center[:, 1], hd, phi)
        e_zc = (self._zc_flat + zc) - center[:, 2]
        return p[:, 2] + e_zc, self.zg_ref

    def _tilt_residual(self, R, z_g, zg_ref):
        if not hasattr(self, 'grasp_idx'):
            return BottleCompareEnv._tilt_residual(self, R, z_g, zg_ref)
        phi, u_b = self._phi_of(R)
        t = torch.stack([torch.zeros_like(phi), u_b[:, 1], u_b[:, 2]],
                        dim=1)
        t = t / t.norm(dim=1, keepdim=True).clamp_min(1e-6)
        e = torch.cross(u_b, t, dim=1)
        # tilt-range guard: leaving the tabulated pitch range breaks
        # the slaving silently -- surface it as drift
        excess = (phi.abs() - TILT_MAX).clamp(min=0.0)
        e[:, 1] = e[:, 1] + torch.sign(phi) * excess
        return e

    def _residual_components(self, e_z, e_rot, p, R):
        if not hasattr(self, 'grasp_idx'):
            return BottleCompareEnv._residual_components(
                self, e_z, e_rot, p, R)
        return torch.stack([e_z, e_rot[:, 1],
                            torch.zeros_like(e_z)], dim=1)

    def _field_governor(self):
        return 1.0

    def _project_to_manifold(self, active):
        if not hasattr(self, 'grasp_idx'):
            return BottleCompareEnv._project_to_manifold(self, active)
        q = self.q
        for _ in range(self.cfg.n_project_iters):
            p, R, J, z_g = self._frames(q)
            center, psi = self._center(p, R)
            phi, _ = self._phi_of(R)
            zc, _, _, _ = self._cfields(center[:, 1], psi, phi)
            e_zc = (self._zc_flat + zc) - center[:, 2]
            e_rot = self._tilt_residual(R, z_g, self.zg_ref)
            res = self._residual_components(e_zc, e_rot, p, R)
            J_c = self._constraint_rows(J, p, R)
            J_c_pinv, _ = damped_pinv(J_c, self.cfg.lambda_0,
                                      self.cfg.sigma_thr)
            dq = (J_c_pinv @ res.unsqueeze(-1)).squeeze(-1)
            q = q + dq.clamp(-0.03, 0.03)
        self.q = torch.where(active.unsqueeze(1), q, self.q)

    # -- success requires SETTLING to the resting pitch ---------------
    def _reward_info(self, obj_xy, qdot):
        r, info = super()._reward_info(obj_xy, qdot)
        p, R, _, _ = self._frames(self.q)
        center, hd = self._center(p, R)
        phi, _ = self._phi_of(R)
        _, phi_star, _, _ = super()._fields(center[:, 1], hd)
        dphi = (phi - phi_star).abs()
        settled = dphi <= TILT_SUCC
        info['success'] = info['success'] & settled
        info['is_placed'] = info['is_placed'] & settled
        # dense settle shaping, LINEAR like the yaw term. A hard
        # success gate alone is a cliff (transport converged to a
        # TILTED PARK at placed 0.89 / success 0.23); a scripted
        # probe showed settling from a 24-deg park takes ~3 s and
        # succeeds 71/76 -- the skill is easy, so the shaping only
        # needs to price tilt correctly from the START of training
        # (warm-starting from the tilted-park optimum did not escape
        # at weight 0.1).
        r = r + 0.25 * (1.0 - dphi / (math.pi / 4.0))
        return r, info

    # -- obs -----------------------------------------------------------
    def _obs(self):
        base = super()._obs()
        p, R, _, _ = self._frames(self.q)
        center, hd = self._center(p, R)
        phi, _ = self._phi_of(R)
        _, phi_star, _, _ = super()._fields(center[:, 1], hd)
        extra = torch.stack([phi / self.TH_N,
                             (phi - phi_star) / self.TH_N], dim=1)
        return torch.cat([base, extra], dim=1)
