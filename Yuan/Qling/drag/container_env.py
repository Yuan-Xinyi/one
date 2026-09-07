"""RL environment for the container 180-deg turnaround.

Subclasses Nova2DragEnv; the dirfrac mechanics (3-dim fixed components,
exact null projection, alpha_feas velocity budget, Newton re-projection)
are inherited unchanged. What changes:

  - grasp offset r != 0: the object is the container, rigidly attached
    at a rim grasp; its SE(2) pose follows from the EE pose exactly.
  - collision adds the three slot walls and the four container walls
    (arm links 2..6 + thin finger spheres vs boxes), the container
    rectangle vs slot walls and base keep-out (2-D).
  - task: start = inserted in the slot (small jitter), goal = same
    position turned 180 deg. Success = position within goal_eps AND
    |yaw error| <= yaw_tol AND static.
  - staged dense reward WITHOUT stage cliffs (each stage's credit is
    kept once its purpose is served):
        s1 extract   1 - tanh(3 d_extract), granted fully once the
                     container is clear of the slot OR yaw is solved
        s2 orient    1 - tanh(1.5 |yaw_err|)
        s3 insert    [yaw ok] * (1 - tanh(3 d_pos))
        s4 settle    [placed] * (1 - tanh(5 |qdot/qd_lim|))
        success override 5, normalized by 5.
    The naive distance-to-goal reward is deceptive here (start position
    == goal position; only the yaw is wrong, and rotating in place is
    lethal), hence the extraction stage.

Episodes sample one of the FULL-COVER rim grasps found by the
feasibility study (cached in drag/data/container_grasps.npz; built on
first use, ~5 min).
"""
from __future__ import annotations

import math
import os

import torch

from .drag_env import DragEnvConfig, Nova2DragEnv
from .container_scenario import ContainerScenario, Study, rotz2

GRASP_CACHE = os.path.join(os.path.dirname(__file__), 'data',
                           'container_grasps.npz')


def _build_grasp_cache():
    """Full-cover grasps AND their whole waypoint joint trajectories
    (used as a mid-maneuver start curriculum)."""
    import numpy as np
    sc = ContainerScenario(n_pull=9, n_transit=6, n_rot=25)
    st = Study(sc, cont_gate=0.6)
    runs, n_wp = st.run()
    full = sorted({gi for gi, s, e in runs if s == 0 and e == n_wp - 1})
    assert full, 'no full-cover grasps -- scenario infeasible single-grasp'
    pool = st.env.q0_pool
    pool_p, _, _, _ = st.env._frames(pool)
    trajs, pts, yaws, names = [], [], [], []
    for gi in full:
        g = st.grasps[gi]
        p_des, R_des = st.ee_pose(g, st.waypoints[0])
        near = (pool_p - p_des).norm(dim=1).argsort()[:16]
        q = st.solve(p_des, R_des, pool[near], st.waypoints[0])
        if q is None:
            continue
        traj = [q.clone()]
        ok = True
        for w in range(1, n_wp):
            p2, R2 = st.ee_pose(g, st.waypoints[w])
            q = st.solve(p2, R2, q.unsqueeze(0), st.waypoints[w], iters=25)
            if q is None:
                ok = False
                break
            traj.append(q.clone())
        if not ok:
            continue
        trajs.append(torch.stack(traj).numpy())
        pts.append(g[1])
        yaws.append(g[2])
        names.append(g[0])
    np.savez(GRASP_CACHE, traj=np.stack(trajs), pt=np.array(pts),
             yaw=np.array(yaws), names=np.array(names))
    return


class ContainerDragEnv(Nova2DragEnv):

    OBS_DIM = 35     # +2 slot-frame errors (lateral, depth) vs v0's 33
    ACT_DIM = 7

    def __init__(self, cfg: DragEnvConfig,
                 scenario: ContainerScenario | None = None,
                 yaw_tol_deg: float = 10.0):
        self.sc = scenario or ContainerScenario()
        self.yaw_tol = math.radians(yaw_tol_deg)
        self._load_grasp_assets()             # overridable (regrasp env)

        super().__init__(cfg)                 # builds kin/coll/pool etc.

        B = cfg.n_envs
        sc = self.sc
        self.grasp_idx = torch.zeros(B, dtype=torch.long)
        self.goal_yaw = torch.full((B,), math.pi)
        self.mouth_x = sc.slot_center[0] - sc.L / 2 - sc.clearance

        # study helper for boxes / thin gripper spheres (no env inside)
        self._study = Study.__new__(Study)
        self._study.sc = sc
        self._study.env = self
        self._study.cont_gate = 1.0
        Study._build_boxes(self._study)
        # thin finger spheres: r 8 mm, close to the grasped wall, so the
        # outer finger keeps positive margin inside the 3 cm slot gap
        # even under start-pose jitter
        g = [(0.0, 0.0, 0.03, 0.035)]
        for sgn in (1.0, -1.0):
            y = sgn * (sc.wall_t / 2 + 0.0055 + 0.008)
            for z in (0.05, 0.08, 0.11, 0.14, 0.17):
                g.append((0.005, y, z, 0.008))
        self.grip_local = torch.tensor([[x, y, z] for x, y, z, r in g])
        self.grip_radii = torch.tensor([r for *_, r in g])
        # container wall boxes in the CONTAINER frame (2-D)
        t = sc.wall_t / 2
        self.wall_loc = torch.tensor(
            [[sc.L / 2 - t, 0.0], [-sc.L / 2 + t, 0.0],
             [0.0, sc.W / 2 - t], [0.0, -sc.W / 2 + t]])
        self.wall_half = torch.tensor(
            [[t, sc.W / 2], [t, sc.W / 2],
             [sc.L / 2, t], [sc.L / 2, t]])
        # container outline sample: 4 corners + 4 edge midpoints (the
        # midpoints catch wall-corner-vs-container-edge contacts that a
        # corners-only check misses during rotation)
        self.corners_loc = torch.tensor(
            [[sc.L / 2, sc.W / 2], [sc.L / 2, -sc.W / 2],
             [-sc.L / 2, sc.W / 2], [-sc.L / 2, -sc.W / 2],
             [sc.L / 2, 0.0], [-sc.L / 2, 0.0],
             [0.0, sc.W / 2], [0.0, -sc.W / 2]])
        self._move_tensors_to_device()

    def _load_grasp_assets(self):
        """Single-grasp full-cover assets: g_traj (G, n_wp, 6), g_pt,
        g_yaw. The regrasp env overrides this with per-segment plans."""
        import numpy as np
        if not os.path.exists(GRASP_CACHE):
            print('[container] building grasp cache (one-off, ~5 min)')
            _build_grasp_cache()
        d = np.load(GRASP_CACHE)
        self.g_traj = torch.tensor(d['traj'], dtype=torch.float32)
        self.g_q0 = self.g_traj[:, 0]
        self.g_pt = torch.tensor(d['pt'], dtype=torch.float32)
        self.g_yaw = torch.tensor(d['yaw'], dtype=torch.float32)
        self.n_grasps = self.g_q0.shape[0]
        self.n_wp = self.g_traj.shape[1]

    def _build_start_pool(self):
        # starts come from the grasp cache, not the random pool; this
        # also keeps the base pool builder from calling the container
        # collision checker before the grasp state exists
        self.q0_pool = self.g_q0

    # -- container pose from q ------------------------------------------
    def _container_pose(self, p, R):
        yaw_ee = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        th = yaw_ee - self.g_yaw[self.grasp_idx]
        c, s = torch.cos(th), torch.sin(th)
        gp = self.g_pt[self.grasp_idx]
        cx = p[:, 0] - (c * gp[:, 0] - s * gp[:, 1])
        cy = p[:, 1] - (s * gp[:, 0] + c * gp[:, 1])
        return torch.stack([cx, cy], dim=1), th

    def _object_xy(self, p, R):
        center, th = self._container_pose(p, R)
        self._cont_center, self._cont_th = center, th
        return center

    # -- collision -------------------------------------------------------
    def _collision_margin(self, q):
        m = super()._collision_margin(q)
        tfs = self.kin.link_transforms(q)
        p = tfs[:, 6, :3, 3] + (tfs[:, 6, :3, :3]
                                @ self.kin.flange_p.view(1, 3, 1)).squeeze(-1)
        R = tfs[:, 6, :3, :3]
        center, th = self._container_pose(p, R)
        # sphere sets: arm links 2..6 + thin gripper spheres
        aug = torch.cat([tfs, tfs[:, 6:7]], dim=1)
        pos = self.coll.sphere_positions(aug)
        keep = (self.coll.link_indices >= 2) & (self.coll.link_indices <= 6)
        arm_pos, arm_r = pos[:, keep], self.coll.radii[keep]
        R6, p6 = tfs[:, 6, :3, :3], tfs[:, 6, :3, 3]
        gp = (R6.unsqueeze(1) @ self.grip_local.unsqueeze(0).unsqueeze(-1)
              ).squeeze(-1) + p6.unsqueeze(1)
        # static slot boxes
        for box in self._study.slot_boxes:
            for pts, r in ((arm_pos, arm_r), (gp, self.grip_radii)):
                B, S = pts.shape[0], pts.shape[1]
                mm = Study._box_margin(pts.reshape(-1, 3), r.repeat(B),
                                       box).reshape(B, S)
                m = torch.minimum(m, mm.amin(dim=1))
        # container walls (per-env pose), z range [0, H]
        c2, s2 = torch.cos(th), torch.sin(th)
        for w in range(4):
            wc = center + torch.stack(
                [c2 * self.wall_loc[w, 0] - s2 * self.wall_loc[w, 1],
                 s2 * self.wall_loc[w, 0] + c2 * self.wall_loc[w, 1]], dim=1)
            for pts, r in ((arm_pos, arm_r), (gp, self.grip_radii)):
                loc_x = (c2.unsqueeze(1) * (pts[..., 0] - wc[:, 0:1])
                         + s2.unsqueeze(1) * (pts[..., 1] - wc[:, 1:2]))
                loc_y = (-s2.unsqueeze(1) * (pts[..., 0] - wc[:, 0:1])
                         + c2.unsqueeze(1) * (pts[..., 1] - wc[:, 1:2]))
                dx = loc_x.abs() - self.wall_half[w, 0]
                dy = loc_y.abs() - self.wall_half[w, 1]
                dz = torch.maximum(0.0 - pts[..., 2],
                                   pts[..., 2] - self.sc.H)
                d = torch.stack([dx, dy, dz], -1)
                outside = d.clamp(min=0).norm(dim=-1)
                inside = d.max(dim=-1).values.clamp(max=0)
                m = torch.minimum(m, (outside + inside - r).amin(dim=1))
        # container rectangle vs slot walls + base keep-out (2-D)
        cw = torch.stack([c2.unsqueeze(1) * self.corners_loc[:, 0]
                          - s2.unsqueeze(1) * self.corners_loc[:, 1],
                          s2.unsqueeze(1) * self.corners_loc[:, 0]
                          + c2.unsqueeze(1) * self.corners_loc[:, 1]], -1)
        cw = cw + center.unsqueeze(1)                     # (B, 4, 2)
        for (bx, by), (hx, hy), yaw, _, _ in self._study.slot_boxes:
            lx = (cw[..., 0] - bx).abs() - hx
            ly = (cw[..., 1] - by).abs() - hy
            m = torch.minimum(m, torch.maximum(lx, ly).amin(dim=1))
        # base keep-out: true WRS base footprint corner radius is 0.0955;
        # 0.105 keeps 1 cm of air (0.13 was eating the pull corridor of
        # the larger containers)
        m = torch.minimum(m, cw.norm(dim=-1).amin(dim=1) - 0.105)
        return m

    # -- reset -----------------------------------------------------------
    def _reset_envs(self, mask: torch.Tensor):
        n = int(mask.sum())
        if n == 0:
            return
        gi = torch.randint(0, self.n_grasps, (n,),
                           generator=self.gen).to(self.device)
        self.grasp_idx[mask] = gi
        # start-state curriculum: task start (wp0) or a mid-maneuver
        # waypoint from the feasibility trajectory of the same grasp
        if self.cfg.start_mode == 'mixed':
            # 40% task start / 30% anywhere / 30% insertion endgame --
            # the v0 uniform curriculum gave the insertion phase ~6% of
            # starts and the policy never learned to finish
            u = torch.rand(n, generator=self.gen)
            wi_any = torch.randint(1, self.n_wp, (n,), generator=self.gen)
            wi_ins = torch.randint(self.n_wp - 9, self.n_wp, (n,),
                                   generator=self.gen)
            wi = torch.where(u < 0.4, torch.zeros(n, dtype=torch.long),
                             torch.where(u < 0.7, wi_any, wi_ins))
        else:
            wi = torch.zeros(n, dtype=torch.long)
        wi = wi.to(self.device)
        q0 = self.g_traj[gi, wi].clone()
        wp0 = wi == 0
        sx, sy = self.sc.slot_center
        # jitter only the inserted task start, re-solved via the grasp
        jx = ((torch.rand(n, generator=self.gen).to(self.device) - 0.5)
              * 0.008 * wp0)
        jy = ((torch.rand(n, generator=self.gen).to(self.device) - 0.5)
              * 0.008 * wp0)
        jt = ((torch.rand(n, generator=self.gen).to(self.device) - 0.5)
              * math.radians(4) * wp0)
        if wp0.any():
            idx = wp0.nonzero().squeeze(1)
            qj = q0[idx]
            gij = gi[idx]
            for _ in range(8):
                p, R, J, z_g = self._frames(qj)
                yaw_ee = torch.atan2(R[:, 1, 0], R[:, 0, 0])
                gp = self.g_pt[gij]
                th_des = jt[idx]
                yaw_des = th_des + self.g_yaw[gij]
                c, s = torch.cos(th_des), torch.sin(th_des)
                px = sx + jx[idx] + c * gp[:, 0] - s * gp[:, 1]
                py = sy + jy[idx] + s * gp[:, 0] + c * gp[:, 1]
                e = torch.stack(
                    [px - p[:, 0], py - p[:, 1],
                     (self.sc.H - self.sc.grasp_depth) - p[:, 2],
                     -(z_g[:, 1]), z_g[:, 0],
                     torch.remainder(yaw_des - yaw_ee + math.pi,
                                     2 * math.pi) - math.pi], dim=1)
                JJt = (J @ J.transpose(-1, -2)
                       + 1e-5 * torch.eye(6, device=self.device))
                qj = qj + (J.transpose(-1, -2)
                           @ torch.linalg.solve(JJt, e.unsqueeze(-1))
                           ).squeeze(-1).clamp(-0.2, 0.2)
            q0[idx] = qj
        self.q[mask] = q0
        p, R, J, z_g = self._frames(q0)
        self.z_ref[mask] = p[:, 2]
        self.zg_ref[mask] = torch.tensor([0.0, 0.0, -1.0],
                                 device=self.device)
        center, th = self._container_pose_idx(p, R, gi)
        self.start_xy[mask] = center
        self.goal_xy[mask] = torch.tensor(
            [[sx, sy]], device=self.device).expand(n, 2)
        # absolute goal: nominal inserted yaw (0) + pi, plus the jitter
        # for task starts; mid-maneuver starts keep the nominal goal
        self.goal_yaw[mask] = math.pi + jt
        self.L0[mask] = 1.0                # fixed normalization scale
        self.steps[mask] = 0
        self.a_prev[mask] = 0.0
        self.qdot[mask] = 0.0
        self.done_persistent[mask] = False
        self.ep_reward[mask] = 0.0
        self.ep_len[mask] = 0.0
        # true margins at reset: the speed governor must see the tight
        # slot clearance from the very first step
        self._coll_margin = self._collision_margin(self.q)

    def _container_pose_idx(self, p, R, gi):
        yaw_ee = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        th = yaw_ee - self.g_yaw[gi]
        c, s = torch.cos(th), torch.sin(th)
        gp = self.g_pt[gi]
        cx = p[:, 0] - (c * gp[:, 0] - s * gp[:, 1])
        cy = p[:, 1] - (s * gp[:, 0] + c * gp[:, 1])
        return torch.stack([cx, cy], dim=1), th

    # -- reward ----------------------------------------------------------
    def _reward_info(self, obj_xy, qdot):
        cfg = self.cfg
        th = self._cont_th
        yaw_err = torch.remainder(th - self.goal_yaw + math.pi,
                                  2 * math.pi) - math.pi
        d_pos = (obj_xy - self.goal_xy).norm(dim=1)
        # extraction depth: max container-corner x beyond the mouth line
        c2, s2 = torch.cos(th), torch.sin(th)
        cw_x = (c2.unsqueeze(1) * self.corners_loc[:, 0]
                - s2.unsqueeze(1) * self.corners_loc[:, 1]) + \
            obj_xy[:, 0:1]
        d_extract = (cw_x.max(dim=1).values - self.mouth_x).clamp(min=0.0)
        yaw_ok = yaw_err.abs() <= self.yaw_tol
        extracted = d_extract <= 1e-3
        g = cfg.s1_yaw_gate_deg
        s1_gate = self.yaw_tol if g == 0.0 else math.radians(g)
        s1 = torch.where(extracted | (yaw_err.abs() <= s1_gate),
                         torch.ones_like(d_extract),
                         1.0 - torch.tanh(3.0 * d_extract))
        # linear, not tanh: from a 180-deg start a tanh(1.5x)
        # orientation term is saturated flat and, without a
        # mid-yaw curriculum (the free-regrasp env has none),
        # rotation is never discovered (bottle-task lesson)
        s2_ = 1.0 - yaw_err.abs() / math.pi
        # insertion split into ALIGN-then-ADVANCE: depth credit opens
        # only once laterally aligned with the slot centerline, so the
        # policy is never rewarded for pushing in misaligned (the v0
        # single-distance term taught it to hover at the mouth instead)
        sx, sy = self.sc.slot_center
        d_lat = (obj_xy[:, 1] - sy).abs()
        d_depth = (obj_xy[:, 0] - sx).abs()
        aligned = d_lat <= 0.010
        s3 = yaw_ok.float() * (
            0.5 * (1.0 - torch.tanh(6.0 * d_lat))
            + 0.5 * aligned.float() * (1.0 - torch.tanh(3.0 * d_depth)))
        qd_frac = (qdot / self.qd_limit).norm(dim=1)
        is_placed = yaw_ok & (d_pos <= cfg.goal_eps)
        s4 = is_placed.float() * (1.0 - torch.tanh(5.0 * qd_frac))
        is_static = qd_frac <= cfg.static_eps
        success = is_placed & is_static
        reward = s1 + s2_ + s3 + s4
        # success pays 8: its per-step dominance over mouth-hovering
        # (~2.7 raw) must beat the death risk of attempting insertion
        reward = torch.where(success, torch.full_like(reward, 8.0), reward)
        info = dict(d_goal=d_pos, yaw_err=yaw_err, is_placed=is_placed,
                    is_static=is_static, success=success,
                    raw_reward=reward, d_extract=d_extract)
        return reward / 8.0, info

    # -- obs -------------------------------------------------------------
    def _obs(self):
        p, R, J, z_g = self._frames(self.q)
        center, th = self._container_pose(p, R)
        q_bar = (self.q - self.q_mid) / self.q_half
        to_goal = self.goal_xy - center
        d = to_goal.norm(dim=1)
        u_goal = to_goal / d.clamp_min(1e-6).unsqueeze(1)
        yaw_err = torch.remainder(th - self.goal_yaw + math.pi,
                                  2 * math.pi) - math.pi
        gp = self.g_pt[self.grasp_idx]
        gy = self.g_yaw[self.grasp_idx]
        margins = torch.stack([
            self._jl_margin(self.q),
            (self._coll_margin / 0.10).clamp(0.0, 1.0),
            (self._workspace_margin(center) / 0.10).clamp(0.0, 1.0),
        ], dim=1)
        sx, sy = self.sc.slot_center
        slot_err = torch.stack([
            ((center[:, 1] - sy) / 0.05).clamp(-2.0, 2.0),
            ((center[:, 0] - sx) / 0.25).clamp(-2.0, 2.0)], dim=1)
        return torch.cat([
            q_bar, q_bar * q_bar, u_goal, d.clamp(max=2.0).unsqueeze(1),
            torch.sin(yaw_err).unsqueeze(1), torch.cos(yaw_err).unsqueeze(1),
            torch.sin(th).unsqueeze(1), torch.cos(th).unsqueeze(1),
            gp / 0.25, torch.sin(gy).unsqueeze(1),
            torch.cos(gy).unsqueeze(1), slot_err,
            self.a_prev, margins], dim=1)[:, :self.OBS_DIM]
