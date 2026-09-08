"""Rotated-extrusion terrains: fold lines at an arbitrary horizontal
angle gamma (per bank entry, deterministic from the terrain id;
25% stay axis-aligned). The height profile is still one-dimensional
ALONG THE SLOPE DIRECTION u, so the resting-field tables are reused
verbatim -- what rotates is the geometry around them:

    u_hat = (sin g, cos g, 0)      slope (travel-coupling) direction
    f_hat = (cos g, -sin g, 0)     fold (tilt-axis) direction
    u(x, y) = U0 + sin g * x + cos g * (y - U0),   U0 = Y_FOLD

    r1 = v_cz - c * (u_hat . v_c) - z_psi * (n . w)
    r2 = (f_hat . w) - k * (u_hat . v_c) - phi_psi * (n . w)
    r3 = t2 . w
    n  = -sin(phi) u_hat + cos(phi) z_hat,  t2 = cos(phi) u_hat
                                               + sin(phi) z_hat

At gamma = 0 every quantity reduces bit-exactly to BottleTerrainEnv.
The observation is a legged_gym-style 3x3 height GRID (+-8 cm around
the object) -- a line of samples cannot see the slope direction once
terrain varies off-axis.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .drag_env import DragEnvConfig, damped_pinv
from .bottle_env import BottleCompareEnv
from .bottle_terrain_env import BottleTerrainEnv

GAMMA_MAX_DEG = 50.0
GRID = (-0.08, 0.0, 0.08)


def _wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


class BottleTerrain2Env(BottleTerrainEnv):

    OBS_DIM = 35 + 9 + 2

    def _build_field_table(self):
        super()._build_field_table()
        # PER-ENV-SLOT rotation angle (not per terrain): 4096 slots x
        # 96 terrains gives 42x the (terrain, gamma) diversity of a
        # per-terrain angle -- the autopsy showed the per-terrain
        # version generalizes at 94% to unseen axis-aligned terrains
        # but only 86-89% to ANY unseen rotation, independent of the
        # angle: a coverage failure, not a difficulty ramp. The rng
        # seed derives from the bank filename so the eval bank draws
        # a DIFFERENT angle set than training.
        import zlib
        base = zlib.crc32(self.cfg.terrain_bank.encode()) % 100000
        E = self.cfg.n_envs
        g = np.zeros(E, dtype=np.float32)
        for e in range(E):
            if e % 4:
                g[e] = np.random.default_rng(base + e).uniform(
                    -GAMMA_MAX_DEG, GAMMA_MAX_DEG)
        self.gamma = torch.tensor(np.radians(g))     # per ENV slot

    # -- rotated frame helpers ---------------------------------------
    def _gamma_for(self, n_rows, rows):
        """Per-row rotation angle: explicit env rows, else the full
        batch, else zeros (flat-band anchor probes)."""
        if rows is not None:
            return self.gamma[rows]
        if n_rows == self.cfg.n_envs:
            return self.gamma
        return torch.zeros(n_rows, dtype=self.gamma.dtype,
                           device=self.gamma.device)

    def _axes_of(self, g):
        return torch.sin(g), torch.cos(g)

    def _u_of(self, x, y, sg, cg):
        return self.Y_FOLD + sg * x + cg * (y - self.Y_FOLD)

    def _fields2(self, x_c, y_c, psi, rows=None):
        """Rotated-frame field lookup: project to u, shift yaw.

        Table convention: psi_table = angle of the bottle axis FROM
        the fold direction f_hat. With f_hat at world angle -gamma,
        psi_table = psi_world + gamma (matches _center's (a_f, a_u)
        decomposition; the sign was validated by the random-action
        penetration probe)."""
        g = self._gamma_for(y_c.shape[0], rows)
        sg, cg = self._axes_of(g)
        u = self._u_of(x_c, y_c, sg, cg)
        return super()._fields(u, _wrap(psi + g), rows=rows), (sg, cg)

    # -- constraint hooks (rotated axes) ------------------------------
    def _constraint_rows(self, J, p, R):
        if not hasattr(self, 'grasp_idx'):
            return BottleCompareEnv._constraint_rows(self, J, p, R)
        center, hd = self._center(p, R)
        (_, phi, c, k), (sg, cg) = self._fields2(
            center[:, 0], center[:, 1], hd)
        zp = self._pick(self.tab_zp)
        pp = self._pick(self.tab_pp)
        self._phi_cache = phi
        self._sgcg_cache = (sg, cg)
        self._k_cache = k
        r = p - center
        Jv, Jw = J[:, :3, :], J[:, 3:, :]
        v_cx = (Jv[:, 0, :] - r[:, 2:3] * Jw[:, 1, :]
                + r[:, 1:2] * Jw[:, 2, :])
        v_cy = (Jv[:, 1, :] - r[:, 0:1] * Jw[:, 2, :]
                + r[:, 2:3] * Jw[:, 0, :])
        v_cz = (Jv[:, 2, :] - r[:, 1:2] * Jw[:, 0, :]
                + r[:, 0:1] * Jw[:, 1, :])
        sgu = sg.unsqueeze(1)
        cgu = cg.unsqueeze(1)
        v_cu = sgu * v_cx + cgu * v_cy
        w_u = sgu * Jw[:, 0, :] + cgu * Jw[:, 1, :]
        w_f = cgu * Jw[:, 0, :] - sgu * Jw[:, 1, :]
        cph = torch.cos(phi).unsqueeze(1)
        sph = torch.sin(phi).unsqueeze(1)
        w_n = -sph * w_u + cph * Jw[:, 2, :]
        r1 = v_cz - c.unsqueeze(1) * v_cu - zp.unsqueeze(1) * w_n
        r2 = w_f - k.unsqueeze(1) * v_cu - pp.unsqueeze(1) * w_n
        r3 = cph * w_u + sph * Jw[:, 2, :]
        return torch.stack([r1, r2, r3], dim=1)

    def _hold_targets(self, p, R):
        if not hasattr(self, 'grasp_idx'):
            return BottleCompareEnv._hold_targets(self, p, R)
        center, hd = self._center(p, R)
        (dz, phi, _, _), _ = self._fields2(center[:, 0], center[:, 1],
                                           hd)
        self._phi_cache = phi
        e_zc = (self._zc_flat + dz) - center[:, 2]
        return p[:, 2] + e_zc, self.zg_ref

    def _normal(self, phi, sg, cg):
        sph, cph = torch.sin(phi), torch.cos(phi)
        return torch.stack([-sph * sg, -sph * cg, cph], dim=1)

    def _tilt_residual(self, R, z_g, zg_ref):
        if not hasattr(self, 'grasp_idx') \
                or not hasattr(self, '_phi_cache') \
                or self._phi_cache.shape[0] != R.shape[0]:
            return BottleCompareEnv._tilt_residual(self, R, z_g, zg_ref)
        R_obj = R @ self.g_R[self.grasp_idx].transpose(-1, -2)
        u_b = R_obj[:, :, 1]
        sg, cg = self._sgcg_cache
        n = self._normal(self._phi_cache, sg, cg)
        return torch.cross(u_b, n, dim=1)

    def _residual_components(self, e_z, e_rot, p, R):
        if not hasattr(self, 'grasp_idx') \
                or not hasattr(self, '_phi_cache') \
                or self._phi_cache.shape[0] != e_rot.shape[0]:
            return BottleCompareEnv._residual_components(
                self, e_z, e_rot, p, R)
        sg, cg = self._sgcg_cache
        cph = torch.cos(self._phi_cache)
        sph = torch.sin(self._phi_cache)
        e_f = cg * e_rot[:, 0] - sg * e_rot[:, 1]
        e_t2 = (cph * (sg * e_rot[:, 0] + cg * e_rot[:, 1])
                + sph * e_rot[:, 2])
        return torch.stack([e_z, e_f, e_t2], dim=1)

    def _center(self, p, R):
        """Tilt is about f_hat, not x_hat: recover (phi, psi) in the
        rotated frame, return WORLD yaw psi."""
        Rg = self.g_R[self.grasp_idx]
        R_obj = R @ Rg.transpose(-1, -2)
        p_obj = p - (R_obj @ self.g_p[self.grasp_idx].unsqueeze(-1)
                     ).squeeze(-1)
        u_b = R_obj[:, :, 1]
        g = self._gamma_for(u_b.shape[0], None)
        sg, cg = self._axes_of(g)
        ub_u = sg * u_b[:, 0] + cg * u_b[:, 1]
        phi_b = torch.atan2(-ub_u, u_b[:, 2])
        axis = R_obj[:, :, 2]
        a_u = sg * axis[:, 0] + cg * axis[:, 1]
        a_f = cg * axis[:, 0] - sg * axis[:, 1]
        cpb, spb = torch.cos(phi_b), torch.sin(phi_b)
        a_u2 = cpb * a_u + spb * axis[:, 2]
        psi_rel = torch.atan2(a_u2, a_f)
        # convert (fold, slope) components back to world yaw: axis_xy
        # of the UNTILTED pose = a_f * f_hat + a_u2 * u_hat
        ax = a_f * cg + a_u2 * sg
        ay = -a_f * sg + a_u2 * cg
        psi = torch.atan2(ay, ax)
        center = p_obj + (self.BOTTLE_L / 2) * axis
        return center, psi

    def _pose_R(self, psi, phi):
        """Yaw about z, then tilt about the FOLD direction."""
        n = psi.shape[0]
        dev = psi.device
        # rows for goal/start sampling are threaded by the caller via
        # _pose_rows (set around _pose_R calls); default axis-aligned
        rows = getattr(self, '_pose_rows', None)
        if rows is not None and rows.shape[0] != n:
            rows = None
        g = self._gamma_for(n, rows).to(dev)
        cps, sps = torch.cos(psi), torch.sin(psi)
        cph, sph = torch.cos(phi), torch.sin(phi)
        Rz = torch.zeros((n, 3, 3), device=dev)
        Rz[:, 0, 0], Rz[:, 0, 1] = cps, -sps
        Rz[:, 1, 0], Rz[:, 1, 1] = sps, cps
        Rz[:, 2, 2] = 1.0
        # axis-angle about f_hat = (cos g, -sin g, 0)
        fx, fy = torch.cos(g), -torch.sin(g)
        K = torch.zeros((n, 3, 3), device=dev)
        K[:, 0, 1], K[:, 0, 2] = 0.0, fy
        K[:, 1, 0], K[:, 1, 2] = 0.0, -fx
        K[:, 2, 0], K[:, 2, 1] = -fy, fx
        eye = torch.eye(3, device=dev).unsqueeze(0)
        ff = torch.stack([fx, fy, torch.zeros_like(fx)], dim=1)
        outer = ff.unsqueeze(2) * ff.unsqueeze(1)
        Rf = (cph.view(-1, 1, 1) * eye
              + sph.view(-1, 1, 1) * K
              + (1 - cph).view(-1, 1, 1) * outer)
        return Rf @ Rz @ self.init_R.unsqueeze(0)

    # -- goals ---------------------------------------------------------
    def _sample_goals(self, n, rows=None):
        dev = self.device
        yc = torch.zeros(n, device=dev)
        xc = torch.zeros(n, device=dev)
        ps = torch.zeros(n, device=dev)
        need = torch.ones(n, dtype=torch.bool, device=dev)
        for _ in range(24):
            m = int(need.sum())
            if m == 0:
                break
            x_try = ((torch.rand(m, generator=self.gen).to(dev) - 0.5)
                     * 0.24)
            y_try = (0.33 + 0.33
                     * torch.rand(m, generator=self.gen).to(dev))
            p_try = ((torch.rand(m, generator=self.gen).to(dev) - 0.5)
                     * 2 * math.radians(self.cfg.goal_yaw_range_deg))
            sub = None if rows is None else rows[need]
            (_, phi_t, _, k_t), _ = self._fields2(x_try, y_try, p_try,
                                                  rows=sub)
            good = k_t.abs() < 0.5
            open_rows = need.nonzero().squeeze(1)[:m]
            acc = open_rows[good]
            xc[acc] = x_try[good]
            yc[acc] = y_try[good]
            ps[acc] = p_try[good]
            need[acc] = False
        if need.any():
            m = int(need.sum())
            xc[need] = ((torch.rand(m, generator=self.gen).to(dev)
                         - 0.5) * 0.2)
            yc[need] = 0.33 + 0.04 * torch.rand(
                m, generator=self.gen).to(dev)
            ps[need] = 0.0
        (dz, phi, _, _), _ = self._fields2(xc, yc, ps, rows=rows)
        center = torch.stack([xc, yc, self._zc_flat + dz], dim=1)
        self._pose_rows = rows
        return center, ps, phi

    def _reset_envs(self, mask):
        try:
            super()._reset_envs(mask)
        finally:
            self._pose_rows = None

    # -- projection (object-anchored, rotated fields) ------------------
    def _project_to_manifold(self, active):
        if not hasattr(self, 'grasp_idx'):
            return BottleCompareEnv._project_to_manifold(self, active)
        q = self.q
        for _ in range(self.cfg.n_project_iters):
            p, R, J, z_g = self._frames(q)
            center, psi = self._center(p, R)
            (dz, phi, _, _), (sg, cg) = self._fields2(
                center[:, 0], center[:, 1], psi)
            self._phi_cache = phi
            self._sgcg_cache = (sg, cg)
            e_zc = (self._zc_flat + dz) - center[:, 2]
            e_rot = self._tilt_residual(R, z_g, self.zg_ref)
            res = self._residual_components(e_zc, e_rot, p, R)
            J_c = self._constraint_rows(J, p, R)
            J_c_pinv, _ = damped_pinv(J_c, self.cfg.lambda_0,
                                      self.cfg.sigma_thr)
            dq = (J_c_pinv @ res.unsqueeze(-1)).squeeze(-1)
            q = q + dq.clamp(-0.03, 0.03)
        self.q = torch.where(active.unsqueeze(1), q, self.q)

    # -- terrain clearance (rotated projection) ------------------------
    def _surface_clearance(self, pts, rr, rows=None):
        if rows is not None:
            tid = self.terrain_id[rows]
        else:
            assert pts.shape[0] == self.cfg.n_envs
            tid = self.terrain_id
        g = self._gamma_for(pts.shape[0], rows)
        sg, cg = self._axes_of(g)
        u = self._u_of(pts[..., 0], pts[..., 1], sg.unsqueeze(1),
                       cg.unsqueeze(1))
        uq = u.clamp(float(self.prof_y[0]), float(self.prof_y[-1]))
        i = torch.bucketize(uq, self.prof_y).clamp(
            1, len(self.prof_y) - 1)
        w = (uq - self.prof_y[i - 1]) / (self.prof_y[i]
                                         - self.prof_y[i - 1])
        hz = self.prof_z[tid]
        h = hz.gather(1, i - 1) * (1 - w) + hz.gather(1, i) * w
        return (pts[..., 2] - h) * math.cos(self.TH_N) - rr

    def _height_at_xy(self, x, y, rows=None):
        tid = self._tid_for(y, rows)
        g = self._gamma_for(y.shape[0], rows)
        sg, cg = self._axes_of(g)
        u = self._u_of(x, y, sg, cg)
        uq = u.clamp(float(self.prof_y[0]), float(self.prof_y[-1]))
        i = torch.bucketize(uq, self.prof_y).clamp(
            1, len(self.prof_y) - 1)
        w = (uq - self.prof_y[i - 1]) / (self.prof_y[i]
                                         - self.prof_y[i - 1])
        hz = self.prof_z[tid]
        return (hz.gather(1, (i - 1).unsqueeze(1)).squeeze(1) * (1 - w)
                + hz.gather(1, i.unsqueeze(1)).squeeze(1) * w)

    # -- obs: 3x3 raw-height grid --------------------------------------
    def _obs(self):
        base = BottleCompareEnv._obs(self)
        p, R, _, _ = self._frames(self.q)
        center, _ = self._center(p, R)
        z_bot = center[:, 2] - self.BOTTLE_R
        feats = []
        for dx in GRID:
            for dy in GRID:
                h = self._height_at_xy(center[:, 0] + dx,
                                       center[:, 1] + dy)
                feats.append((h - z_bot) / 0.10)
        ax_y = torch.cos(self.goal_phi) * torch.sin(self.goal_yaw)
        ax_x = torch.cos(self.goal_phi) * torch.cos(self.goal_yaw)
        gx = self.goal_xy[:, 0] + (self.BOTTLE_L / 2) * ax_x
        gy = self.goal_xy[:, 1] + (self.BOTTLE_L / 2) * ax_y
        feats += [(self._height_at_xy(gx, gy) - z_bot) / 0.10,
                  (self._height_at_xy(gx, gy + 0.05) - z_bot) / 0.10]
        return torch.cat([base] + [f.unsqueeze(1) for f in feats],
                         dim=1)
