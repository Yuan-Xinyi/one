"""Plan-free regrasp environment: no grasp sequence, no switch windows.

  - initial grasp: sampled uniformly among ALL rim candidates that are
    kinematically solvable and collision-free at the (jittered) inserted
    pose -- with the container in the slot that is naturally only the
    exposed mouth-side rim, no hand-written exposure rule needed.
  - release: binary action channel. On release (subject to a 10-step
    cooldown -- letting go takes real time), the env enumerates every
    rim candidate at the CURRENT container pose, keeps the feasible
    ones (Newton-solvable, in-limits, collision-free), evaluates the
    CRITIC on each hypothetical post-switch observation and commits to
    the argmax-value candidate. The critic is injected via
    set_value_fn(); before it exists, feasible candidates are picked at
    random (exploration).
  - reward: the container-task staged reward unchanged; each release
    attempt costs 0.02 (normalized); NO switch bonus (a bonus would be
    farmable by switching back and forth).

Observation = container env's 35 dims + [n_switches/4, cooldown_frac].
Action = 7 dirfrac channels + 1 binary release.

Start-state curriculum (rg45f2 lesson): from pure inserted starts the
policy learns extraction but never discovers the rotation arc (best
yaw error stuck at ~155 deg after 30M). Mixed-mode resets therefore
draw 60% of episodes from states along the strict-plan reference
maneuver -- STATES ONLY: the held grasp at such a start is just "you
happen to hold this one"; release timing, switch targets and the drag
itself stay fully free/critic-driven. wp0 evals are 100% true starts.
"""
from __future__ import annotations

import math
import os

import torch

from .drag_env import DragEnvConfig, Nova2DragEnv
from .container_env import ContainerDragEnv
from .container_scenario import ContainerScenario, Study

COOLDOWN = 10


class RegraspFreeEnv(ContainerDragEnv):

    OBS_DIM = 37
    ACT_DIM = 8

    def __init__(self, cfg: DragEnvConfig, scenario=None,
                 yaw_tol_deg: float = 10.0):
        super().__init__(cfg, scenario=scenario, yaw_tol_deg=yaw_tol_deg)
        B = cfg.n_envs
        self.value_fn = None
        self.n_switches = torch.zeros(B, dtype=torch.long,
                                      device=self.device)
        self.cooldown = torch.zeros(B, dtype=torch.long, device=self.device)
        self.freeze = torch.zeros(B, dtype=torch.long, device=self.device)
        self.a_prev = torch.zeros((B, 7), device=self.device)
        self._move_tensors_to_device()

    def set_value_fn(self, fn):
        """fn(obs_batch) -> V estimates; injected by the trainer."""
        self.value_fn = fn

    # -- assets: ALL rim candidates, no plan ---------------------------
    def _load_grasp_assets(self):
        st = Study.__new__(Study)
        st.sc = self.sc
        Study._build_grasps(st)
        self.g_pt = torch.tensor([g[1] for g in st.grasps],
                                 dtype=torch.float32)
        self.g_yaw = torch.tensor([g[2] for g in st.grasps],
                                  dtype=torch.float32)
        self.n_grasps = self.g_pt.shape[0]
        # curriculum material: the strict plan's reference trajectories
        # (see module docstring; used only as reset states)
        import numpy as np
        from .regrasp_env import _cache_path, build_regrasp_cache
        path = _cache_path(self.sc)
        if not os.path.exists(path):
            build_regrasp_cache(self.sc, path)
        d = np.load(path)
        self.cur_traj = [torch.tensor(d[f'seg{k}'], dtype=torch.float32)
                         for k in range(int(d['n_segs']))]
        pt = torch.tensor(d['pt'], dtype=torch.float32)
        yw = torch.tensor(d['yaw'], dtype=torch.float32)
        gidx = []
        for k in range(len(self.cur_traj)):
            dd = ((self.g_pt - pt[k]).norm(dim=1)
                  + (self.g_yaw - yw[k]).abs())
            j = int(dd.argmin())
            assert float(dd[j]) < 1e-5, 'plan grasp not in candidate set'
            gidx.append(j)
        self.cur_gidx = torch.tensor(gidx, dtype=torch.long)

    def _build_start_pool(self):
        # the pool is generic IK seeding material: arm-only collision
        # semantics, and the container grasp state does not even exist
        # yet at this point of __init__ (cache-miss crash otherwise)
        self._collision_margin = \
            lambda q: Nova2DragEnv._collision_margin(self, q)
        try:
            Nova2DragEnv._build_start_pool(self)
        finally:
            del self._collision_margin

    # -- grasp solving at a given container pose -----------------------
    def _solve_candidates(self, center, th, cand_idx, seeds, iters=14):
        """Newton-solve arm configs realizing grasps `cand_idx` (M,) at
        container pose (center (M,2), th (M,)); seeds (M,6). Returns
        (q, valid)."""
        z_des = self.sc.H - self.sc.grasp_depth
        gp = self.g_pt[cand_idx]
        gy = self.g_yaw[cand_idx]
        c, s = torch.cos(th), torch.sin(th)
        px = center[:, 0] + c * gp[:, 0] - s * gp[:, 1]
        py = center[:, 1] + s * gp[:, 0] + c * gp[:, 1]
        yaw_des = th + gy
        q = seeds.clone()
        for _ in range(iters):
            p, R, J, z_g = self._frames(q)
            yaw_ee = torch.atan2(R[:, 1, 0], R[:, 0, 0])
            e = torch.stack(
                [px - p[:, 0], py - p[:, 1], z_des - p[:, 2],
                 -(z_g[:, 1]), z_g[:, 0],
                 torch.remainder(yaw_des - yaw_ee + math.pi,
                                 2 * math.pi) - math.pi], dim=1)
            JJt = (J @ J.transpose(-1, -2)
                   + 1e-5 * torch.eye(6, device=self.device))
            q = q + (J.transpose(-1, -2)
                     @ torch.linalg.solve(JJt, e.unsqueeze(-1))
                     ).squeeze(-1).clamp(-0.25, 0.25)
        p, R, J, z_g = self._frames(q)
        yaw_ee = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        ok = (torch.stack([px, py], 1) - p[:, :2]).norm(dim=1) < 2e-3
        ok &= (p[:, 2] - z_des).abs() < 2e-3
        ok &= (-z_g[:, 2]) > math.cos(math.radians(1.0))
        dy = torch.remainder(yaw_ee - yaw_des + math.pi,
                             2 * math.pi) - math.pi
        ok &= dy.abs() < math.radians(1.5)
        ok &= ((q > self.lmt_lo) & (q < self.lmt_up)).all(dim=1)
        return q, ok

    def _feasible_set(self, center, th, per_env_rows):
        """For each row r (an env), solve ALL candidates at that env's
        container pose. Returns flat (q, valid, env_row, cand_idx)."""
        M = len(per_env_rows)
        G = self.n_grasps
        rows = torch.tensor(per_env_rows, device=self.device
                            ).repeat_interleave(G)
        cand = torch.arange(G, device=self.device).repeat(M)
        ctr = center.repeat_interleave(G, dim=0)
        thr = th.repeat_interleave(G)
        # seeds: nearest pool config to each desired EE position
        gp = self.g_pt[cand]
        c, s = torch.cos(thr), torch.sin(thr)
        px = ctr[:, 0] + c * gp[:, 0] - s * gp[:, 1]
        py = ctr[:, 1] + s * gp[:, 0] + c * gp[:, 1]
        p_des = torch.stack(
            [px, py, torch.full_like(px, self.sc.H - self.sc.grasp_depth)],
            dim=1)
        pool_p, _, _, _ = self._frames(self.q0_pool)
        near = torch.cdist(p_des, pool_p).argmin(dim=1)
        q, ok = self._solve_candidates(ctr, thr, cand, self.q0_pool[near])
        if ok.any():
            ok_idx = ok.nonzero().squeeze(1)
            m = self._collision_margin_at(q[ok_idx], ctr[ok_idx],
                                          thr[ok_idx])
            ok[ok_idx] = m > 0.0
        return q, ok, rows, cand

    def _collision_margin_at(self, q, center, th):
        """Same as _collision_margin but with an EXPLICIT container pose
        (decoupled from the grasp constraint -- during a switch the
        container stays put while the arm moves)."""
        m = Nova2DragEnv._collision_margin(self, q)
        tfs = self.kin.link_transforms(q)
        aug = torch.cat([tfs, tfs[:, 6:7]], dim=1)
        pos = self.coll.sphere_positions(aug)
        keep = (self.coll.link_indices >= 2) & (self.coll.link_indices <= 6)
        arm_pos, arm_r = pos[:, keep], self.coll.radii[keep]
        R6, p6 = tfs[:, 6, :3, :3], tfs[:, 6, :3, 3]
        gp = (R6.unsqueeze(1) @ self.grip_local.unsqueeze(0).unsqueeze(-1)
              ).squeeze(-1) + p6.unsqueeze(1)
        for box in self._study.slot_boxes:
            for pts, r in ((arm_pos, arm_r), (gp, self.grip_radii)):
                B, S = pts.shape[0], pts.shape[1]
                mm = Study._box_margin(pts.reshape(-1, 3), r.repeat(B),
                                       box).reshape(B, S)
                m = torch.minimum(m, mm.amin(dim=1))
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
        return m

    def _pose_clear(self, ctr, yw):
        """Container OUTLINE clear of slot walls and base keep-out at
        explicit poses -- _feasible_set checks the ARM against the slot
        boxes but not the container rectangle itself (same 8-point test
        as _collision_margin, with 5 mm of air)."""
        cy, sy_ = torch.cos(yw), torch.sin(yw)
        cw = torch.stack(
            [cy.unsqueeze(1) * self.corners_loc[:, 0]
             - sy_.unsqueeze(1) * self.corners_loc[:, 1],
             sy_.unsqueeze(1) * self.corners_loc[:, 0]
             + cy.unsqueeze(1) * self.corners_loc[:, 1]], dim=-1)
        cw = cw + ctr.unsqueeze(1)
        marg = cw.norm(dim=-1).amin(dim=1) - 0.105
        for (bx, by), (hx, hy), _, _, _ in self._study.slot_boxes:
            lx = (cw[..., 0] - bx).abs() - hx
            ly = (cw[..., 1] - by).abs() - hy
            marg = torch.minimum(marg,
                                 torch.maximum(lx, ly).amin(dim=1))
        return marg > 0.005

    def _plan_starts(self, u):
        """Plan-STATE curriculum (rg45f3/f4 line): mid states from the
        strict-plan reference trajectories + optional far-field band."""
        n = u.shape[0]
        true_m = u < 0.40
        lens = torch.tensor([t.shape[0] for t in self.cur_traj])
        csum = torch.cumsum(lens, 0)
        seg = torch.zeros(n, dtype=torch.long)
        wp = torch.zeros(n, dtype=torch.long)
        rf = self.cfg.ret_start_frac
        retb = (u >= 0.40) & (u < 0.40 + rf)
        anyb = (u >= 0.40 + rf) & (u < 0.70)
        fb = anyb | retb
        flat = torch.randint(0, int(csum[-1]), (n,), generator=self.gen)
        for k in range(len(self.cur_traj)):
            lo = 0 if k == 0 else int(csum[k - 1])
            m2 = fb & (flat >= lo) & (flat < int(csum[k]))
            seg[m2] = k
            wp[m2] = flat[m2] - lo
        endg = u >= 0.70
        tail = min(9, int(lens[-1]))
        seg[endg] = len(self.cur_traj) - 1
        wp[endg] = (int(lens[-1]) - tail
                    + torch.randint(0, tail, (int(endg.sum()),),
                                    generator=self.gen))
        q0 = torch.zeros((n, 6), device=self.device)
        gi0 = torch.zeros(n, dtype=torch.long, device=self.device)
        cm = (~true_m).to(self.device)
        if cm.any():
            ci = (~true_m).nonzero().squeeze(1)
            qc = torch.stack([self.cur_traj[int(k)][int(j)]
                              for k, j in zip(seg[ci], wp[ci])])
            q0[cm] = qc.to(self.device)
            gi0[cm] = self.cur_gidx.to(self.device)[seg[ci].to(self.device)]
        nr = int(retb.sum())
        if nr:
            r_c = 0.40 + 0.22 * torch.rand(nr, generator=self.gen)
            ang = (math.radians(60)
                   + math.radians(140) * torch.rand(nr, generator=self.gen))
            ctr = torch.stack([r_c * torch.cos(ang),
                               r_c * torch.sin(ang)], dim=1).to(self.device)
            yw = (math.pi + math.radians(60)
                  * (torch.rand(nr, generator=self.gen) - 0.5)
                  ).to(self.device)
            q_all, okf, rows_f, cand_f = self._feasible_set(
                ctr, yw, list(range(nr)))
            okf &= self._pose_clear(ctr, yw)[rows_f]
            rnd = torch.rand(q_all.shape[0],
                             generator=self.gen).to(self.device)
            score = okf.float() * (1.0 + rnd)
            ri = retb.nonzero().squeeze(1)
            for i, rpos in enumerate(ri.tolist()):
                sel = (rows_f == i)
                if not bool(okf[sel].any()):
                    continue
                best = int(score[sel].argmax())
                q0[rpos] = q_all[sel][best]
                gi0[rpos] = cand_f[sel][best]
        return true_m, q0, gi0

    def _pose_starts(self, u):
        """PLAN-FREE curriculum: 40% true start / 30% goal-backoff
        corridor / 30% free field. Mid states are sampled directly in
        container SE(2) pose space and realized by a random feasible
        grasp -- no reference maneuver anywhere. A row with no feasible
        grasp at its sampled pose falls back to a true start."""
        n = u.shape[0]
        sx, sy = self.sc.slot_center
        tf = 1.0 - self.cfg.back_frac - self.cfg.field_frac
        true_m = (u < tf).clone()
        back_m = (u >= tf) & (u < tf + self.cfg.back_frac)
        q0 = torch.zeros((n, 6), device=self.device)
        gi0 = torch.zeros(n, dtype=torch.long, device=self.device)
        pc = ~true_m
        npc = int(pc.sum())
        if npc == 0:
            return true_m, q0, gi0
        # goal-backoff: along the extraction corridor (-x); the yaw
        # window opens with extraction depth (inside the slot only
        # yaw ~ pi fits between the walls)
        t = 0.03 + 0.27 * torch.rand(n, generator=self.gen)
        ymax = (math.radians(4) + math.radians(41)
                * ((t - 0.10) / 0.20).clamp(0.0, 1.0))
        yw_b = (math.pi
                + (2 * torch.rand(n, generator=self.gen) - 1) * ymax)
        ctr_b = torch.stack(
            [sx - t,
             sy + (torch.rand(n, generator=self.gen) - 0.5) * 0.04],
            dim=1)
        # free field: reachable annulus, ANY yaw
        r_c = 0.40 + 0.22 * torch.rand(n, generator=self.gen)
        ang = (math.radians(40)
               + math.radians(170) * torch.rand(n, generator=self.gen))
        ctr_f = torch.stack([r_c * torch.cos(ang), r_c * torch.sin(ang)],
                            dim=1)
        yw_f = (2 * torch.rand(n, generator=self.gen) - 1) * math.pi
        ctr = torch.where(back_m.unsqueeze(1), ctr_b, ctr_f
                          ).to(self.device)
        yw = torch.where(back_m, yw_b, yw_f).to(self.device)
        ri = pc.nonzero().squeeze(1)
        sel_dev = ri.to(self.device)
        ctr_pc, yw_pc = ctr[sel_dev], yw[sel_dev]
        q_all, okf, rows_f, cand_f = self._feasible_set(
            ctr_pc, yw_pc, list(range(npc)))
        okf &= self._pose_clear(ctr_pc, yw_pc)[rows_f]
        rnd = torch.rand(q_all.shape[0],
                         generator=self.gen).to(self.device)
        score = okf.float() * (1.0 + rnd)
        for i, rpos in enumerate(ri.tolist()):
            sel = (rows_f == i)
            if not bool(okf[sel].any()):
                true_m[rpos] = True          # fallback: true start
                continue
            best = int(score[sel].argmax())
            q0[rpos] = q_all[sel][best]
            gi0[rpos] = cand_f[sel][best]
        return true_m, q0, gi0

    # -- reset: curriculum split + random feasible initial grasp -------
    def _reset_envs(self, mask: torch.Tensor):
        n = int(mask.sum())
        if n == 0:
            return
        sx, sy = self.sc.slot_center
        # 40% true inserted start / 30% anywhere on the reference
        # maneuver / 30% insertion endgame (states only; see docstring)
        u = torch.rand(n, generator=self.gen)
        if self.cfg.start_mode == 'wp0':
            u = torch.zeros(n)
        if self.cfg.pose_curriculum:
            true_m, q0, gi0 = self._pose_starts(u)
        else:
            true_m, q0, gi0 = self._plan_starts(u)
        # true starts: jittered inserted pose, random feasible grasp
        jt_full = torch.zeros(n, device=self.device)
        nt = int(true_m.sum())
        if nt:
            jx = ((torch.rand(nt, generator=self.gen).to(self.device)
                   - 0.5) * 0.008)
            jy = ((torch.rand(nt, generator=self.gen).to(self.device)
                   - 0.5) * 0.008)
            jt = ((torch.rand(nt, generator=self.gen).to(self.device)
                   - 0.5) * math.radians(4))
            center = torch.stack([sx + jx, sy + jy], dim=1)
            q_all, ok, rows, cand = self._feasible_set(
                center, jt, list(range(nt)))
            rnd = torch.rand(q_all.shape[0],
                             generator=self.gen).to(self.device)
            score = ok.float() * (1.0 + rnd)      # random among feasible
            ti = true_m.nonzero().squeeze(1)
            for i, r in enumerate(ti.tolist()):
                sel = (rows == i)
                best = int(score[sel].argmax())
                assert bool(ok[sel][best]), 'no feasible initial grasp'
                q0[r] = q_all[sel][best]
                gi0[r] = cand[sel][best]
            jt_full[ti.to(self.device)] = jt
        self.q[mask] = q0
        self.grasp_idx[mask] = gi0
        p, R, J, z_g = self._frames(q0)
        self.z_ref[mask] = p[:, 2]
        self.zg_ref[mask] = torch.tensor([0.0, 0.0, -1.0],
                                         device=self.device)
        c0, th0 = self._container_pose_idx(p, R, gi0)
        self.start_xy[mask] = c0
        self.goal_xy[mask] = torch.tensor(
            [[sx, sy]], device=self.device).expand(n, 2)
        self.goal_yaw[mask] = math.pi + jt_full
        self.L0[mask] = 1.0
        self.steps[mask] = 0
        self.a_prev[mask] = 0.0
        self.qdot[mask] = 0.0
        self.done_persistent[mask] = False
        self.ep_reward[mask] = 0.0
        self.ep_len[mask] = 0.0
        ns0 = torch.zeros(n, dtype=torch.long, device=self.device)
        if self.cfg.rand_switch_budget:
            rb = torch.randint(0, self.cfg.max_switches + 1, (n,),
                               generator=self.gen).to(self.device)
            ns0 = torch.where(true_m.to(self.device), ns0, rb)
        self.n_switches[mask] = ns0
        self.cooldown[mask] = 0
        self.freeze[mask] = 0
        self._coll_margin = self._collision_margin(self.q)

    # -- switch: critic-argmax over feasible candidates ----------------
    def _try_switch(self, mask: torch.Tensor) -> torch.Tensor:
        rows = mask.nonzero().squeeze(1)
        p, R, _, _ = self._frames(self.q[rows])
        center, th = self._container_pose_idx(p, R, self.grasp_idx[rows])
        q_all, ok, flat_rows, cand = self._feasible_set(
            center, th, rows.tolist())
        # exclude the currently held grasp (a "switch" must move)
        cur = self.grasp_idx[flat_rows]
        ok &= cand != cur
        out = torch.zeros_like(mask)
        if not ok.any():
            return out
        # hypothetical post-switch observations -> critic values
        if self.value_fn is not None:
            save_q = self.q.clone()
            save_gi = self.grasp_idx.clone()
            vals = torch.full((q_all.shape[0],), -1e9, device=self.device)
            # candidate-major: at most one candidate per env row per
            # _obs pass (mixed chunks shuffle the values)
            for g_c in range(self.n_grasps):
                sel = (ok & (cand == g_c)).nonzero().squeeze(1)
                if not len(sel):
                    continue
                r_sel = flat_rows[sel]
                self.q[r_sel] = q_all[sel]
                self.grasp_idx[r_sel] = cand[sel]
                obs = self._obs()
                vals[sel] = self.value_fn(obs)[r_sel]
                self.q = save_q.clone()
                self.grasp_idx = save_gi.clone()
        else:
            vals = torch.rand(q_all.shape[0], device=self.device)
            vals[~ok] = -1e9
        eps = (self.cfg.switch_explore_eps
               if self.cfg.start_mode != 'wp0' else 0.0)
        for r in rows.tolist():
            sel = ((flat_rows == r) & ok).nonzero().squeeze(1)
            if not len(sel):
                continue
            if eps > 0.0 and float(torch.rand(
                    1, generator=self.gen)) < eps:
                best = sel[int(torch.randint(len(sel), (1,),
                                             generator=self.gen))]
            else:
                best = sel[vals[sel].argmax()]
            self.q[r] = q_all[best]
            self.grasp_idx[r] = cand[best]
            out[r] = True
        return out

    # -- step ------------------------------------------------------------
    def step(self, actions: torch.Tensor, auto_reset: bool = True):
        actions = actions.clamp(-1.0, 1.0)
        a7 = actions[:, :7].clone()
        self.cooldown = (self.cooldown - 1).clamp(min=0)
        release = ((actions[:, 7] > 0.0) & (~self.done_persistent)
                   & (self.cooldown == 0)
                   & (self.n_switches < self.cfg.max_switches))
        switched = torch.zeros_like(release)
        if release.any():
            switched = self._try_switch(release)
            self.cooldown[release] = COOLDOWN
            self.n_switches += switched.long()
            if switched.any():
                # arm in transit for switch_freeze steps: the regrasp
                # takes real time. cooldown mirrors it so the busy
                # period is observable and release stays blocked.
                self.freeze[switched] = self.cfg.switch_freeze
                self.cooldown[switched] = max(COOLDOWN,
                                              self.cfg.switch_freeze)
        frozen = self.freeze > 0
        if frozen.any():
            a7[frozen, :6] = 0.0
            a7[frozen, 6] = -1.0
        self.freeze = (self.freeze - 1).clamp(min=0)
        obs, r, term, trunc, info = ContainerDragEnv.step(
            self, a7, auto_reset=auto_reset)
        r = r - 0.02 * (release.float())
        info['switched'] = switched
        info['n_switches'] = self.n_switches
        return obs, r, term, trunc, info

    # -- reward: optional return-leg gradient (lever A) ------------------
    def _reward_info(self, obj_xy, qdot):
        r, info = super()._reward_info(obj_xy, qdot)
        if self.cfg.smooth_return:
            # continuous pull home, growing with rotation progress --
            # no gate cliff; rotating NEAR the slot strictly dominates
            # rotating afield
            prog = (1.0 - info['yaw_err'].abs() / math.pi).clamp(min=0.0)
            s_ret = (self.cfg.return_bonus * prog * prog
                     * (1.0 - info['d_goal'] / 1.2).clamp(min=0.0))
            r = r + s_ret / 8.0
        elif self.cfg.return_bonus > 0.0:
            # rg45f3 autopsy: the policy rotates ~1 m afield and strands
            # there alive -- s1/s2 are position-blind and s3's tanh(6x)
            # terms are saturated flat off-plan, so the return leg had
            # no gradient. Linear pull home once the yaw is solved.
            yaw_ok = info['yaw_err'].abs() <= self.yaw_tol
            s_ret = (self.cfg.return_bonus * yaw_ok.float()
                     * (1.0 - info['d_goal'] / 1.2).clamp(min=0.0))
            r = r + s_ret / 8.0
        return r, info

    # -- obs -------------------------------------------------------------
    def _obs(self):
        base = ContainerDragEnv._obs(self)
        return torch.cat([
            base,
            (self.n_switches.float() / 4.0).unsqueeze(1),
            (self.cooldown.float() / COOLDOWN).unsqueeze(1)], dim=1)
