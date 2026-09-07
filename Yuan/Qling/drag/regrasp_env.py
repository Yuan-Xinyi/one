"""Regrasp-capable container turnaround environment.

Extends ContainerDragEnv with a RELEASE action (8th channel): when the
policy triggers it, the env attempts a kinematic grasp switch to the
NEXT grasp of the phase-diagram plan at the CURRENT container pose --
Newton-solving the new arm configuration and teleporting to it if it is
reachable, in-limits and collision-free. The transit motion of the free
gripper is abstracted as instantaneous: at the kinematic level the
free-space reach-around is ordinary motion planning, not the
bottleneck; what is learned is WHERE and WHEN to switch and how to
drag under each grasp.

Segments come from the strict feasibility plan (min_cover) of the
scenario; the plan's grasp SEQUENCE is fixed (prior from the phase
diagram), the switch state is the policy's choice. A release attempt
that fails (next grasp not realizable there) is a no-op; a successful
switch consumes the step (no motion while the gripper is off the rim).

grasp_idx doubles as the phase index: segment k <=> plan grasp k.

Observation = ContainerDragEnv's 35 dims + [phase fraction,
next-grasp-reachable proxy] = 37. Action = 7 + release = 8.
"""
from __future__ import annotations

import math
import os

import torch

from .drag_env import DragEnvConfig
from .container_env import ContainerDragEnv
from .container_scenario import ContainerScenario, Study

CACHE_DIR = os.path.join(os.path.dirname(__file__), 'data')


def _cache_path(sc: ContainerScenario) -> str:
    return os.path.join(
        CACHE_DIR,
        f'regrasp_{int(sc.L * 100)}x{int(sc.W * 100)}'
        f'_t{sc.turn_center[0]:+.2f}_{sc.turn_center[1]:.2f}.npz')


def build_regrasp_cache(sc: ContainerScenario, path: str):
    """Strict study -> min-cover plan -> dense per-segment reference
    trajectories (same-branch continuation), saved to `path`."""
    import numpy as np
    st = Study(sc, cont_gate=0.6)
    runs, n_wp = st.run()
    plan, reached = st.min_cover(runs, n_wp)
    assert reached >= n_wp, f'strict plan infeasible: {reached}/{n_wp}'
    pool = st.env.q0_pool
    pool_p, _, _, _ = st.env._frames(pool)
    trajs, pts, yaws, names, ranges = [], [], [], [], []
    for gi, s, e in plan:
        g = st.grasps[gi]
        p_des, R_des = st.ee_pose(g, st.waypoints[s])
        near = (pool_p - p_des).norm(dim=1).argsort()[:16]
        q = st.solve(p_des, R_des, pool[near], st.waypoints[s])
        assert q is not None, f'{g[0]}: no solution at segment start {s}'
        traj = [q.clone()]
        for w in range(s + 1, e + 1):
            p2, R2 = st.ee_pose(g, st.waypoints[w])
            q = st.solve(p2, R2, q.unsqueeze(0), st.waypoints[w], iters=25)
            assert q is not None, f'{g[0]}: continuation broke at wp {w}'
            traj.append(q.clone())
        trajs.append(torch.stack(traj).numpy())
        pts.append(g[1])
        yaws.append(g[2])
        names.append(g[0])
        ranges.append((s, e))
    np.savez(path,
             **{f'seg{k}': t for k, t in enumerate(trajs)},
             n_segs=len(trajs), pt=np.array(pts), yaw=np.array(yaws),
             names=np.array(names), ranges=np.array(ranges))
    print(f'[regrasp] cached plan {names} ranges {ranges} -> {path}')


class RegraspContainerEnv(ContainerDragEnv):

    OBS_DIM = 37
    ACT_DIM = 8

    def __init__(self, cfg: DragEnvConfig, scenario=None,
                 yaw_tol_deg: float = 10.0):
        super().__init__(cfg, scenario=scenario, yaw_tol_deg=yaw_tol_deg)
        # a_prev records the EXECUTED motion (7 channels); the release
        # channel is not part of it. The base init sized it by ACT_DIM=8,
        # which would make reset-obs and step-obs disagree by one dim.
        self.a_prev = torch.zeros((cfg.n_envs, 7),
                                  device=self.device)
        self._move_tensors_to_device()

    # -- assets ----------------------------------------------------------
    def _load_grasp_assets(self):
        import numpy as np
        path = _cache_path(self.sc)
        if not os.path.exists(path):
            print('[regrasp] building segment cache (one-off, ~2 min)')
            build_regrasp_cache(self.sc, path)
        d = np.load(path)
        self.n_segs = int(d['n_segs'])
        self.seg_traj = [torch.tensor(d[f'seg{k}'], dtype=torch.float32)
                         for k in range(self.n_segs)]
        self.g_pt = torch.tensor(d['pt'], dtype=torch.float32)
        self.g_yaw = torch.tensor(d['yaw'], dtype=torch.float32)
        self.seg_ranges = [tuple(r) for r in d['ranges']]
        self.n_grasps = self.n_segs          # grasp_idx == segment index
        self.g_q0 = torch.stack([t[0] for t in self.seg_traj])
        self.n_wp = sum(t.shape[0] for t in self.seg_traj)
        # container SE(2) pose of every reference state, per segment
        # (switch-seed lookup); filled after kinematics exist
        self._seg_poses = None

    def _ensure_seg_poses(self):
        if self._seg_poses is not None:
            return
        poses = []
        for k, t in enumerate(self.seg_traj):
            p, R, J, z_g = self._frames(t)
            gi = torch.full((t.shape[0],), k, dtype=torch.long)
            c, th = self._container_pose_idx(p, R, gi)
            poses.append(torch.cat([c, th.unsqueeze(1)], dim=1))
        self._seg_poses = poses

    # -- reset curriculum ------------------------------------------------
    def _reset_envs(self, mask: torch.Tensor):
        n = int(mask.sum())
        if n == 0:
            return
        u = torch.rand(n, generator=self.gen)
        seg = torch.zeros(n, dtype=torch.long)
        wp = torch.zeros(n, dtype=torch.long)
        if self.cfg.start_mode == 'wp0':
            # honor the eval contract: EVERY episode from the true
            # inserted start (this override previously ignored the flag,
            # silently making "wp0" evals mixed-curriculum)
            u = torch.zeros(n)
        # 35% true start / 30% anywhere / 20% pre-switch window /
        # 15% last-segment endgame. The pre-switch band feeds the states
        # where a release can actually commit.
        lens = torch.tensor([t.shape[0] for t in self.seg_traj])
        anyb = (u >= 0.35) & (u < 0.65)
        seg_any = torch.randint(0, self.n_segs, (n,), generator=self.gen)
        for k in range(self.n_segs):
            m = anyb & (seg_any == k)
            seg[m] = k
            wp[m] = torch.randint(0, int(lens[k]), (int(m.sum()),),
                                  generator=self.gen)
        prew = (u >= 0.65) & (u < 0.80)
        if self.n_segs > 1:
            segp = torch.randint(0, self.n_segs - 1, (n,),
                                 generator=self.gen)
            for k in range(self.n_segs - 1):
                m = prew & (segp == k)
                seg[m] = k
                tailk = min(8, int(lens[k]))
                wp[m] = (int(lens[k]) - tailk
                         + torch.randint(0, tailk, (int(m.sum()),),
                                         generator=self.gen))
        endg = u >= 0.80
        seg[endg] = self.n_segs - 1
        tail = min(9, int(lens[-1]))
        wp[endg] = (int(lens[-1]) - tail
                    + torch.randint(0, tail, (int(endg.sum()),),
                                    generator=self.gen))
        q0 = torch.stack([self.seg_traj[int(k)][int(j)]
                          for k, j in zip(seg, wp)])
        seg = seg.to(self.device)
        gi = seg
        self.grasp_idx[mask] = gi
        wp0 = (seg == 0) & (wp == 0).to(self.device)
        sx, sy = self.sc.slot_center
        jx = ((torch.rand(n, generator=self.gen).to(self.device) - 0.5)
              * 0.008 * wp0)
        jy = ((torch.rand(n, generator=self.gen).to(self.device) - 0.5)
              * 0.008 * wp0)
        jt = ((torch.rand(n, generator=self.gen).to(self.device) - 0.5)
              * math.radians(4) * wp0)
        if wp0.any():
            idx = wp0.nonzero().squeeze(1)
            qj, gij = q0[idx], gi[idx]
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
        self.goal_yaw[mask] = math.pi + jt
        self.L0[mask] = 1.0
        self.steps[mask] = 0
        self.a_prev[mask] = 0.0
        self.qdot[mask] = 0.0
        self.done_persistent[mask] = False
        self.ep_reward[mask] = 0.0
        self.ep_len[mask] = 0.0
        self._coll_margin = self._collision_margin(self.q)

    # -- grasp switch ----------------------------------------------------
    def _next_ee_pose(self, rows, gi_next):
        """Desired EE (pos, yaw) for grasp gi_next at the CURRENT
        container pose of `rows`."""
        p, R, J, z_g = self._frames(self.q[rows])
        c_now, th = self._container_pose_idx(p, R, self.grasp_idx[rows])
        gp = self.g_pt[gi_next]
        c, s = torch.cos(th), torch.sin(th)
        px = c_now[:, 0] + c * gp[:, 0] - s * gp[:, 1]
        py = c_now[:, 1] + s * gp[:, 0] + c * gp[:, 1]
        yaw_des = th + self.g_yaw[gi_next]
        return torch.stack([px, py], dim=1), yaw_des, th, c_now

    def _try_switch(self, mask: torch.Tensor) -> torch.Tensor:
        """Attempt the grasp switch for masked envs; returns the mask of
        envs actually switched (q teleported, grasp_idx advanced)."""
        rows = mask.nonzero().squeeze(1)
        gi_next = self.grasp_idx[rows] + 1
        self._ensure_seg_poses()
        p_des, yaw_des, th, c_now = self._next_ee_pose(rows, gi_next)
        z_des = self.sc.H - self.sc.grasp_depth
        # seed: next segment's reference q nearest in container pose
        seeds = []
        for r, k, cx, t in zip(rows.tolist(), gi_next.tolist(),
                               c_now, th):
            sp = self._seg_poses[k]
            dth = torch.remainder(sp[:, 2] - t + math.pi,
                                  2 * math.pi) - math.pi
            dd = (sp[:, :2] - cx).norm(dim=1) + 0.2 * dth.abs()
            seeds.append(self.seg_traj[k][int(dd.argmin())])
        q = torch.stack(seeds)
        for _ in range(12):                       # full-pose Newton
            p, R, J, z_g = self._frames(q)
            yaw_ee = torch.atan2(R[:, 1, 0], R[:, 0, 0])
            e = torch.stack(
                [p_des[:, 0] - p[:, 0], p_des[:, 1] - p[:, 1],
                 z_des - p[:, 2], -(z_g[:, 1]), z_g[:, 0],
                 torch.remainder(yaw_des - yaw_ee + math.pi,
                                 2 * math.pi) - math.pi], dim=1)
            JJt = (J @ J.transpose(-1, -2)
                       + 1e-5 * torch.eye(6, device=self.device))
            q = q + (J.transpose(-1, -2)
                     @ torch.linalg.solve(JJt, e.unsqueeze(-1))
                     ).squeeze(-1).clamp(-0.25, 0.25)
        p, R, J, z_g = self._frames(q)
        yaw_ee = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        ok = (p[:, :2] - p_des).norm(dim=1) < 2e-3
        ok &= (p[:, 2] - z_des).abs() < 2e-3
        ok &= (-z_g[:, 2]) > math.cos(math.radians(1.0))
        dy = torch.remainder(yaw_ee - yaw_des + math.pi,
                             2 * math.pi) - math.pi
        ok &= dy.abs() < math.radians(1.5)
        ok &= ((q > self.lmt_lo) & (q < self.lmt_up)).all(dim=1)
        if ok.any():
            # collision check with the switched grasp active
            q_full = self.q.clone()
            gi_full = self.grasp_idx.clone()
            r_ok = rows[ok]
            q_full[r_ok] = q[ok]
            gi_save = self.grasp_idx.clone()
            self.grasp_idx[r_ok] = gi_next[ok]
            m = self._collision_margin(q_full)
            good = m[r_ok] > 0.0
            # commit only collision-free switches
            self.grasp_idx = gi_save
            r_commit = r_ok[good]
            self.q[r_commit] = q[ok][good]
            self.grasp_idx[r_commit] += 1
            out = torch.zeros_like(mask)
            out[r_commit] = True
            return out
        return torch.zeros_like(mask)

    # -- step with release channel --------------------------------------
    def step(self, actions: torch.Tensor, auto_reset: bool = True):
        actions = actions.clamp(-1.0, 1.0)
        a7 = actions[:, :7].clone()
        release = ((actions[:, 7] > 0.0) & (~self.done_persistent)
                   & (self.grasp_idx < self.n_grasps - 1))
        switched = torch.zeros_like(release)
        if release.any():
            switched = self._try_switch(release)
            if switched.any():
                a7[switched, :6] = 0.0
                a7[switched, 6] = -1.0        # rho -> 0: switch step
        obs, r, term, trunc, info = super().step(a7, auto_reset=auto_reset)
        # switch shaping: the 10M_b autopsy showed 133k release attempts
        # for a 5.9% commit rate -- the event itself carried no reward,
        # so WHERE to release was unlearnable. One-time bonus for a
        # committed switch; a tick of cost for spamming hopeless ones.
        r = (r + 0.25 * switched.float()
             - 0.01 * (release & ~switched).float())
        info['switched'] = switched
        return obs, r, term, trunc, info

    # -- obs -------------------------------------------------------------
    def _obs(self):
        base = super()._obs()
        phase_frac = (self.grasp_idx.float()
                      / max(self.n_grasps - 1, 1)).unsqueeze(1)
        # distance to the CURRENT segment's switch window (the overlap
        # [s_{k+1}, e_k] of the strict plan), measured in container-pose
        # space against the reference poses. Release only commits inside
        # the window; the old reach-annulus proxy was ~always 1 and the
        # policy was searching for the window blind.
        self._ensure_seg_poses()
        p, R, J, z_g = self._frames(self.q)
        c_now, th = self._container_pose_idx(p, R, self.grasp_idx)
        d_win = torch.ones(self.cfg.n_envs, device=self.device)
        for k in range(self.n_segs - 1):
            m = self.grasp_idx == k
            if not m.any():
                continue
            s_k, e_k = self.seg_ranges[k]
            s_n = self.seg_ranges[k + 1][0]
            win = self._seg_poses[k][s_n - s_k:e_k - s_k + 1]
            dc = (c_now[m].unsqueeze(1)
                  - win[:, :2].unsqueeze(0)).norm(dim=-1)
            dth = torch.remainder(
                th[m].unsqueeze(1) - win[:, 2].unsqueeze(0) + math.pi,
                2 * math.pi) - math.pi
            d_win[m] = (dc + 0.2 * dth.abs()).amin(dim=1)
        d_win = (d_win / 0.30).clamp(0.0, 1.0).unsqueeze(1)
        return torch.cat([base, phase_frac, d_win], dim=1)
