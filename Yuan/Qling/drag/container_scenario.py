"""Kinematic feasibility study for the container 180-deg turnaround.

Scenario: an open-top container (L x W x H, thin walls) sits in a
three-walled slot with small clearance. The task is to pull it out,
rotate it 180 deg in the open area in front of the base, and push it
back. The study answers, BEFORE any training:

  (a) can any single rim grasp cover the whole maneuver?
  (b) if not, what is the minimum number of regrasps and where?

Method: the maneuver is discretized into a sequence of container SE(2)
waypoints (axial pull, free transit, rotation arc, axial push). For a
rim-grasp candidate the EE pose at each waypoint is fully determined,
so per (grasp, waypoint) we Newton-project pool seeds onto the full
6-DoF pose and check joint limits + collision (arm spheres vs table /
base / self plus slot and container walls; the gripper uses thin
finger spheres at the grasped wall, not the jaw-sweep blanket).
A grasp covers a CONTIGUOUS run of waypoints if the solution continues
from one waypoint to the next (same-branch continuation, step seeded
from the previous solution). Minimum regrasps = minimum interval cover
of the waypoint sequence by these runs.

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.container_scenario
"""
import matplotlib  # noqa: F401
import math
from dataclasses import dataclass

import torch

from .drag_env import DragEnvConfig, Nova2DragEnv


@dataclass
class ContainerScenario:
    # container (local x along L, origin at footprint center)
    L: float = 0.30
    W: float = 0.20
    H: float = 0.15
    wall_t: float = 0.005
    # rim grasp: TCP this far below the rim top
    grasp_depth: float = 0.02
    # slot: three walls (back +x, sides +-y in slot frame), mouth at -x
    clearance: float = 0.03
    slot_wall_t: float = 0.01
    slot_center: tuple = (0.42, 0.30)     # container center when inserted
    slot_yaw: float = 0.0                 # insertion axis = world +x
    # maneuver
    pull_out_x: float = 0.09              # container center x after pull
    turn_center: tuple = (-0.02, 0.36)
    n_pull: int = 5
    n_transit: int = 3
    n_rot: int = 13                       # 15-deg steps for 180 deg
    # grasp sampling along the rims
    grasp_spacing: float = 0.04
    corner_margin: float = 0.03


def rotz2(a):
    return torch.tensor([[math.cos(a), -math.sin(a)],
                         [math.sin(a), math.cos(a)]])


class Study:

    def __init__(self, sc: ContainerScenario, cont_gate: float = 1.5):
        self.sc = sc
        self.cont_gate = cont_gate
        self.env = Nova2DragEnv(DragEnvConfig(n_envs=16, device='cpu'))
        self.kin = self.env.kin
        # arm spheres, excluding the gripper record (link 7): the fat
        # jaw-sweep blanket would false-positive inside the slot gap
        coll = self.env.coll
        keep = coll.link_indices < 7
        self.arm_centers = coll.centers[keep]
        self.arm_radii = coll.radii[keep]
        self.arm_links = coll.link_indices[keep]
        # thin gripper spheres in the FLANGE frame: body top + straddling
        # fingers at the grasped wall (z below flange, tips 2 cm past TCP)
        g = [(0.0, 0.0, 0.03, 0.035)]
        for sgn in (1.0, -1.0):
            y = sgn * (sc.wall_t / 2 + 0.007 + 0.010)
            for z in (0.05, 0.08, 0.11, 0.14, 0.17):
                g.append((0.005, y, z, 0.010))
        self.grip_local = torch.tensor([[x, y, z] for x, y, z, r in g])
        self.grip_radii = torch.tensor([r for *_, r in g])
        self.z_ref = sc.H - sc.grasp_depth
        self._build_boxes()
        self._build_grasps()
        self._build_waypoints()

    # -- environment boxes: (center2d, half2d, yaw, z_lo, z_hi) ---------
    def _build_boxes(self):
        sc = self.sc
        cx, cy = sc.slot_center
        hx = sc.L / 2 + sc.clearance
        hy = sc.W / 2 + sc.clearance
        t = sc.slot_wall_t / 2
        zh = sc.H + 0.02                    # slot walls a bit taller
        self.slot_boxes = [
            ((cx + hx + t, cy), (t, hy + 2 * t), 0.0, 0.0, zh),   # back
            ((cx, cy + hy + t), (hx + 2 * t, t), 0.0, 0.0, zh),   # side +y
            ((cx, cy - hy - t), (hx + 2 * t, t), 0.0, 0.0, zh),   # side -y
        ]

    def container_boxes(self, pose):
        """Four wall boxes of the container at SE(2) pose (x, y, th)."""
        sc = self.sc
        x, y, th = pose
        R = rotz2(th)
        c = torch.tensor([x, y])
        t = sc.wall_t / 2
        walls = [((sc.L / 2 - t, 0.0), (t, sc.W / 2)),
                 ((-sc.L / 2 + t, 0.0), (t, sc.W / 2)),
                 ((0.0, sc.W / 2 - t), (sc.L / 2, t)),
                 ((0.0, -sc.W / 2 + t), (sc.L / 2, t))]
        out = []
        for (lx, ly), half in walls:
            wc = c + R @ torch.tensor([lx, ly])
            out.append(((float(wc[0]), float(wc[1])), half, th,
                        0.0, sc.H))
        return out

    @staticmethod
    def _box_margin(pts, r, box):
        """Signed clearance of spheres (N,3)/(N,) to one upright box.
        Scalar trig, no constructed tensors: device-agnostic (runs on
        whatever device `pts` lives on)."""
        (bx, by), (hx, hy), yaw, zlo, zhi = box
        ca, sa = math.cos(-yaw), math.sin(-yaw)
        px, py = pts[:, 0] - bx, pts[:, 1] - by
        dx = (ca * px - sa * py).abs() - hx
        dy = (sa * px + ca * py).abs() - hy
        dz = torch.maximum(zlo - pts[:, 2], pts[:, 2] - zhi)
        d = torch.stack([dx, dy, dz], 1)
        outside = d.clamp(min=0.0).norm(dim=1)
        inside = d.max(dim=1).values.clamp(max=0.0)
        return outside + inside - r

    # -- grasps ---------------------------------------------------------
    def _build_grasps(self):
        """Rim grasp candidates: (name, local grasp point 2d, gripper yaw
        in container frame). Gripper opening direction (its local y) must
        be normal to the grasped wall; both signs kept."""
        sc = self.sc
        self.grasps = []

        def rim(side, n_axis, along, half):
            n = max(1, int((2 * half - 2 * sc.corner_margin)
                           / sc.grasp_spacing))
            for i in range(n + 1):
                s = -half + sc.corner_margin + i * (
                    2 * half - 2 * sc.corner_margin) / max(n, 1)
                p = [0.0, 0.0]
                p[along] = s
                p[1 - along] = n_axis * (
                    (sc.W / 2 if along == 0 else sc.L / 2) - sc.wall_t / 2)
                base_yaw = math.atan2(n_axis if along == 0 else 0.0,
                                      0.0 if along == 0 else n_axis)
                for flip in (0.0, math.pi):
                    # gripper local +y points along the wall normal
                    self.grasps.append(
                        (f'{side}{i}{"a" if flip == 0 else "b"}',
                         (p[0], p[1]),
                         base_yaw - math.pi / 2 + flip))

        rim('N', +1, 0, sc.L / 2)      # +y long wall
        rim('S', -1, 0, sc.L / 2)      # -y long wall
        rim('E', +1, 1, sc.W / 2)      # +x short wall (slot-back side)
        rim('Wm', -1, 1, sc.W / 2)     # -x short wall (mouth side)

    def _build_waypoints(self):
        sc = self.sc
        wps = []
        x0, y0 = sc.slot_center
        for i in range(sc.n_pull):                       # axial pull
            f = i / (sc.n_pull - 1)
            wps.append((x0 + f * (sc.pull_out_x - x0), y0, 0.0))
        tx, ty = sc.turn_center
        for i in range(1, sc.n_transit + 1):             # free transit
            f = i / sc.n_transit
            wps.append((sc.pull_out_x + f * (tx - sc.pull_out_x),
                        y0 + f * (ty - y0), 0.0))
        for i in range(1, sc.n_rot):                     # rotation arc
            wps.append((tx, ty, math.pi * i / (sc.n_rot - 1)))
        for i in range(1, sc.n_transit + 1):             # transit back
            f = i / sc.n_transit
            wps.append((tx + f * (sc.pull_out_x - tx),
                        ty + f * (y0 - ty), math.pi))
        for i in range(1, sc.n_pull):                    # axial push
            f = i / (sc.n_pull - 1)
            wps.append((sc.pull_out_x + f * (x0 - sc.pull_out_x),
                        y0, math.pi))
        self.waypoints = wps

    # -- per-(grasp, waypoint) EE pose ----------------------------------
    def ee_pose(self, grasp, pose):
        (gx, gy), gyaw = grasp[1], grasp[2]
        x, y, th = pose
        R = rotz2(th)
        p2 = torch.tensor([x, y]) + R @ torch.tensor([gx, gy])
        yaw = th + gyaw
        c, s = math.cos(yaw), math.sin(yaw)
        # gripper z down, x/y from yaw (z_g = -z_hat convention)
        R_des = torch.tensor([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])
        p_des = torch.tensor([p2[0], p2[1], self.z_ref])
        return p_des, R_des

    # -- full-pose Newton + validity ------------------------------------
    def solve(self, p_des, R_des, seeds, pose, iters=40):
        q = seeds.clone()
        B = q.shape[0]
        for _ in range(iters):
            p, R, J, _ = self.kin.tcp_fk_jac(q)
            e_p = p_des.unsqueeze(0) - p
            e_r = 0.5 * (torch.cross(R[:, :, 0], R_des[:, 0].expand(B, 3), dim=1)
                         + torch.cross(R[:, :, 1], R_des[:, 1].expand(B, 3), dim=1)
                         + torch.cross(R[:, :, 2], R_des[:, 2].expand(B, 3), dim=1))
            res = torch.cat([e_p, e_r], dim=1)
            JJt = J @ J.transpose(-1, -2) + 1e-5 * torch.eye(6)
            dq = (J.transpose(-1, -2)
                  @ torch.linalg.solve(JJt, res.unsqueeze(-1))).squeeze(-1)
            q = q + dq.clamp(-0.25, 0.25)
        p, R, J, _ = self.kin.tcp_fk_jac(q)
        ok = (p - p_des).norm(dim=1) < 2e-3
        ok &= (0.5 * (torch.cross(R[:, :, 2], R_des[:, 2].expand(B, 3), dim=1))
               ).norm(dim=1) < 0.01
        ok &= (R[:, :, 0] - R_des[:, 0]).norm(dim=1) < 0.03
        ok &= ((q > self.env.lmt_lo + 0.02)
               & (q < self.env.lmt_up - 0.02)).all(dim=1)
        if not ok.any():
            return None
        q = q[ok]
        good = self.valid(q, pose)
        if not good.any():
            return None
        return q[good][0]

    def valid(self, q, pose):
        # arm spheres vs table/base/self (existing checker, arm links only)
        tfs = self.kin.link_transforms(q)
        aug = torch.cat([tfs, tfs[:, 6:7]], dim=1)
        m = self.env.coll.min_margin(aug)                    # self+base
        pos = self.env.coll.sphere_positions(aug)
        keep = self.env.coll.link_indices < 7
        arm_pos, arm_r = pos[:, keep], self.env.coll.radii[keep]
        # table halfspace: links 2..6 only (base/shoulder straddle the
        # table plane by construction, same as the env's table_sel)
        tab = (self.env.coll.link_indices[keep] >= 2)
        m = torch.minimum(
            m, (arm_pos[:, tab, 2] - arm_r[tab]).amin(dim=1))
        # thin gripper spheres in world
        R6, p6 = tfs[:, 6, :3, :3], tfs[:, 6, :3, 3]
        gp = (R6.unsqueeze(1) @ self.grip_local.unsqueeze(0).unsqueeze(-1)
              ).squeeze(-1) + p6.unsqueeze(1)
        boxes = self.slot_boxes + self.container_boxes(pose)
        for b in boxes:
            for pts, r in ((arm_pos, arm_r), (gp, self.grip_radii)):
                flat = pts.reshape(-1, 3)
                rr = r.repeat(pts.shape[0])
                mm = self._box_margin(flat, rr, b).reshape(pts.shape[0], -1)
                m = torch.minimum(m, mm.amin(dim=1))
        # OBJECT-level checks (the 45x35 lesson: the arm can be clean
        # while the container itself clips a slot wall mid-rotation or
        # the base during the pull):
        #   container outline points (corners + edge midpoints) vs slot
        #   walls, and vs the base keep-out disk (true footprint corner
        #   radius 0.0955 + 1 cm).
        x, y, th = pose
        Rp = rotz2(float(th))
        sc = self.sc
        loc = torch.tensor(
            [[sc.L / 2, sc.W / 2], [sc.L / 2, -sc.W / 2],
             [-sc.L / 2, sc.W / 2], [-sc.L / 2, -sc.W / 2],
             [sc.L / 2, 0.0], [-sc.L / 2, 0.0],
             [0.0, sc.W / 2], [0.0, -sc.W / 2]])
        pts2 = (Rp @ loc.T).T + torch.tensor([float(x), float(y)])
        m_obj = torch.tensor(1e9)
        for (bx, by), (hx, hy), _, _, _ in self.slot_boxes:
            lx = (pts2[:, 0] - bx).abs() - hx
            ly = (pts2[:, 1] - by).abs() - hy
            m_obj = torch.minimum(m_obj, torch.maximum(lx, ly).min())
        m_obj = torch.minimum(m_obj, pts2.norm(dim=1).min() - 0.105)
        m = torch.minimum(m, m_obj.expand_as(m))
        # aligned with the RL env's termination (margin <= 0 is death):
        # require a small positive margin, no straddle tolerance
        return m > 0.001

    # -- study ----------------------------------------------------------
    def run(self):
        env = self.env
        pool = env.q0_pool
        pool_p, _, _, _ = env._frames(pool)
        n_wp = len(self.waypoints)
        runs = []      # (grasp_idx, start, end) inclusive coverage runs
        for gi, grasp in enumerate(self.grasps):
            covered = [False] * n_wp
            w = 0
            while w < n_wp:
                p_des, R_des = self.ee_pose(grasp, self.waypoints[w])
                near = (pool_p - p_des).norm(dim=1).argsort()[:16]
                q = self.solve(p_des, R_des, pool[near], self.waypoints[w])
                if q is None:
                    w += 1
                    continue
                start = w
                covered[w] = True
                while w + 1 < n_wp:
                    p2, R2 = self.ee_pose(grasp, self.waypoints[w + 1])
                    q2 = self.solve(p2, R2, q.unsqueeze(0),
                                    self.waypoints[w + 1], iters=25)
                    if q2 is None or (q2 - q).norm() > self.cont_gate:
                        break
                    q = q2
                    w += 1
                    covered[w] = True
                runs.append((gi, start, w))
                w += 1
        return runs, n_wp

    def min_cover(self, runs, n_wp):
        """Greedy interval cover of waypoints 0..n_wp-1 by runs."""
        plan = []
        at = 0
        while at < n_wp:
            best = None
            for gi, s, e in runs:
                if s <= at <= e and (best is None or e > best[2]):
                    best = (gi, s, e)
            if best is None or best[2] <= at:
                # gap: either no run covers `at`, or none extends past
                # it -- without this the loop appends the same run
                # forever (98 GB lesson at L=0.40)
                return plan, at
            plan.append(best)
            if best[2] == n_wp - 1:
                return plan, n_wp
            at = best[2]        # regrasp AT this waypoint (container static)
        return plan, at


def main():
    sc = ContainerScenario()
    st = Study(sc)
    print(f'{len(st.grasps)} grasp candidates, '
          f'{len(st.waypoints)} waypoints '
          f'(pull {sc.n_pull}, transit {sc.n_transit}x2, '
          f'rot {sc.n_rot - 1}, push {sc.n_pull - 1})')
    runs, n_wp = st.run()
    full = [r for r in runs if r[1] == 0 and r[2] == n_wp - 1]
    print(f'coverage runs found: {len(runs)}; '
          f'single-grasp full covers: {len(full)}')
    best_runs = {}
    for gi, s, e in runs:
        if e - s > best_runs.get(gi, (0, -1, -1))[2] - best_runs.get(
                gi, (0, 0, 0))[1]:
            best_runs[gi] = (gi, s, e)
    top = sorted(best_runs.values(), key=lambda r: r[1] - r[2])[:8]
    for gi, s, e in top:
        print(f'  grasp {st.grasps[gi][0]:>5s}: waypoints {s:>2d}-{e:<2d} '
              f'({e - s + 1}/{n_wp})')
    plan, reached = st.min_cover(runs, n_wp)
    if reached < n_wp:
        print(f'NO complete cover: stuck at waypoint {reached}/{n_wp} '
              f'{st.waypoints[reached]}')
    else:
        print(f'minimum-regrasp plan: {len(plan)} grasps '
              f'({len(plan) - 1} regrasps)')
        for gi, s, e in plan:
            w0, w1 = st.waypoints[s], st.waypoints[e]
            print(f'  {st.grasps[gi][0]:>5s}: wp {s:>2d}->{e:<2d}  '
                  f'pose ({w0[0]:.2f},{w0[1]:.2f},{math.degrees(w0[2]):.0f}deg)'
                  f' -> ({w1[0]:.2f},{w1[1]:.2f},'
                  f'{math.degrees(w1[2]):.0f}deg)')


if __name__ == '__main__':
    main()
