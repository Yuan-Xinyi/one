"""Render the container-turnaround kinematic plan with the one viewer.

Consumes drag/runs/container_traj.npz (waypoint joint trajectory from
container_scenario.py), interpolates in joint space, derives the
container SE(2) pose exactly from the grasp constraint, and renders:
table, three slot walls, the open-top container (4 walls + bottom),
Nova2 + gripper with fingers at the grasped rim.

Usage:
    /home/lqin/miniconda3/envs/one/bin/python \
        /home/lqin/one/Yuan/Qling/drag/render_container.py \
        /home/lqin/one/Yuan/Qling/drag/runs/container_traj.npz \
        /home/lqin/one/Yuan/Qling/drag/runs/container_turnaround.mp4
"""
import json
import math
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, '/home/lqin/one')

import numpy as np                                   # noqa: E402
import pyglet                                        # noqa: E402
import torch                                         # noqa: E402
from one import osso, ossop, ovw                     # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from drag.container_scenario import ContainerScenario, rotz2  # noqa: E402
from drag.ijrr_root import add_ijrr_path             # noqa: E402
add_ijrr_path()
from Yuan.IJRR.kinematics.batched_chain_kin import (  # noqa: E402
    BatchedChainKinematics)
from drag.nova2_spec import NOVA2, GRIPPER_TCP_OFFSET  # noqa: E402

QLING_MESHES = os.path.join(os.path.dirname(__file__), '..', 'meshes')
WRS_MESHES = '/disk2/wrs_xinyi/wrs/robot_sim/manipulators/dobot_nova2/meshes'
ARM_LINKS = ['base_link0.stl', 'j1.stl', 'j2.stl', 'j3.stl',
             'j4.stl', 'j5.stl', 'j6.stl']
SUBSTEPS = 5
FPS_OUT = 15


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def main():
    traj_npz, out_mp4 = sys.argv[1], sys.argv[2]
    d = np.load(traj_npz)
    q_wp = torch.tensor(d['q'], dtype=torch.float32)
    T_n = q_wp.shape[0]
    # per-frame grasp params (regrasp episodes) or a single static grasp
    if 'grasp_pt_t' in d:
        g_pt_t, g_yaw_t = d['grasp_pt_t'], d['grasp_yaw_t']
    else:
        g_pt_t = np.tile(d['grasp_pt'], (T_n, 1))
        g_yaw_t = np.full(T_n, float(d['grasp_yaw']))
    sc = (ContainerScenario(**json.loads(str(d['sc_json'])))
          if 'sc_json' in d else ContainerScenario())

    kin = BatchedChainKinematics(NOVA2, dtype=torch.float32,
                                 tcp_offset=GRIPPER_TCP_OFFSET)

    # joint-space interpolation (skipped for dense 20 Hz RL trajectories)
    substeps = 1 if 'dense' in d else SUBSTEPS
    qs = []
    for i in range(q_wp.shape[0] - 1):
        for k in range(substeps):
            f = k / substeps
            qs.append(q_wp[i] * (1 - f) + q_wp[i + 1] * f)
    qs.append(q_wp[-1])
    qs = torch.stack(qs)
    if len(qs) != len(g_pt_t):        # legacy interpolated path
        g_pt_t = np.repeat(g_pt_t, substeps, axis=0)[:len(qs)]
        g_yaw_t = np.repeat(g_yaw_t, substeps)[:len(qs)]

    base = ovw.World(cam_pos=(1.45, -0.95, 1.05),
                     cam_lookat_pos=(0.22, 0.33, 0.05),
                     win_size=(1280, 720))
    ossop.box(pos=(0, 0.35, -0.015), half_extents=(0.85, 0.65, 0.015),
              rgb=(0.82, 0.80, 0.76)).attach_to(base.scene)

    # slot walls (static)
    st_boxes = []
    cx, cy = sc.slot_center
    hx = sc.L / 2 + sc.clearance
    hy = sc.W / 2 + sc.clearance
    t = sc.slot_wall_t / 2
    zh = sc.H + 0.02
    for (bx, by), (bhx, bhy) in (
            ((cx + hx + t, cy), (t, hy + 2 * t)),
            ((cx, cy + hy + t), (hx + 2 * t, t)),
            ((cx, cy - hy - t), (hx + 2 * t, t))):
        ossop.box(pos=(bx, by, zh / 2), half_extents=(bhx, bhy, zh / 2),
                  rgb=(0.45, 0.45, 0.48)).attach_to(base.scene)

    # container: 4 walls + bottom, driven as one rigid group
    wt = sc.wall_t / 2
    parts = [((sc.L / 2 - wt, 0.0, sc.H / 2), (wt, sc.W / 2, sc.H / 2)),
             ((-sc.L / 2 + wt, 0.0, sc.H / 2), (wt, sc.W / 2, sc.H / 2)),
             ((0.0, sc.W / 2 - wt, sc.H / 2), (sc.L / 2, wt, sc.H / 2)),
             ((0.0, -sc.W / 2 + wt, sc.H / 2), (sc.L / 2, wt, sc.H / 2)),
             ((0.0, 0.0, 0.004), (sc.L / 2, sc.W / 2, 0.004))]
    cont = []
    for loc, half in parts:
        o = ossop.box(half_extents=half, rgb=(0.85, 0.55, 0.15))
        o.attach_to(base.scene)
        cont.append((o, np.array(loc)))
    # one blue corner marker so the 180-deg flip is visible
    mark = ossop.box(half_extents=(0.02, 0.02, 0.012),
                     rgb=(0.2, 0.35, 0.8))
    mark.attach_to(base.scene)
    mark_loc = np.array([sc.L / 2 - 0.03, sc.W / 2 - 0.03, sc.H + 0.01])

    links = []
    for fname in ARM_LINKS:
        o = osso.SceneObject.from_file(os.path.join(WRS_MESHES, fname),
                                       rgb=(0.72, 0.72, 0.74))
        o.attach_to(base.scene)
        links.append(o)
    grip = osso.SceneObject.from_file(
        os.path.join(QLING_MESHES, 'base_v3.stl'), rgb=(0.35, 0.35, 0.38))
    grip.attach_to(base.scene)
    fingers, flocs = [], []
    jaw_half = sc.wall_t / 2 + 0.007
    for sgn, lr in ((1.0, rotz(np.pi)), (-1.0, np.eye(3))):
        f = osso.SceneObject.from_file(
            os.path.join(QLING_MESHES, 'finger_v3.stl'),
            rgb=(0.3, 0.45, 0.75))
        f.attach_to(base.scene)
        fingers.append(f)
        flocs.append((lr, np.array([0.0, sgn * jaw_half, 0.0])))

    frames_dir = tempfile.mkdtemp(prefix='container_frames_')
    tfs_all = kin.link_transforms(qs)
    p_all, R_all, _, _ = kin.tcp_fk_jac(qs)

    n_out = 0
    hold = [0] * 10 + list(range(qs.shape[0])) + [qs.shape[0] - 1] * 15
    for t_i in hold:
        T = tfs_all[t_i].numpy()
        for i, o in enumerate(links):
            o.set_rotmat_pos(rotmat=T[i, :3, :3], pos=T[i, :3, 3])
        R6, p6 = T[6, :3, :3], T[6, :3, 3]
        grip.set_rotmat_pos(rotmat=R6, pos=p6)
        for f, (lr, lp) in zip(fingers, flocs):
            f.set_rotmat_pos(rotmat=R6 @ lr, pos=p6 + R6 @ lp)
        # container pose from the (possibly switched) grasp constraint
        p_tcp = p_all[t_i].numpy()
        yaw_ee = math.atan2(R_all[t_i, 1, 0], R_all[t_i, 0, 0])
        th = yaw_ee - g_yaw_t[t_i]
        Rc = rotz(th)
        center = p_tcp[:2] - (Rc[:2, :2] @ g_pt_t[t_i])
        for o, loc in cont:
            o.set_rotmat_pos(rotmat=Rc,
                             pos=(center[0] + (Rc[:2, :2] @ loc[:2])[0],
                                  center[1] + (Rc[:2, :2] @ loc[:2])[1],
                                  loc[2]))
        mark.set_rotmat_pos(rotmat=Rc,
                            pos=(center[0] + (Rc[:2, :2] @ mark_loc[:2])[0],
                                 center[1] + (Rc[:2, :2] @ mark_loc[:2])[1],
                                 mark_loc[2]))
        base.switch_to()
        base.dispatch_events()
        base.on_draw()
        base.flip()
        pyglet.image.get_buffer_manager().get_color_buffer().save(
            os.path.join(frames_dir, f'f_{n_out:04d}.png'))
        n_out += 1

    base.close()
    subprocess.run(
        ['ffmpeg', '-y', '-framerate', str(FPS_OUT),
         '-i', os.path.join(frames_dir, 'f_%04d.png'),
         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', out_mp4],
        check=True, capture_output=True)
    print(f'wrote {out_mp4} ({n_out} frames @ {FPS_OUT} fps), '
          f'frames in {frames_dir}')


if __name__ == '__main__':
    main()
