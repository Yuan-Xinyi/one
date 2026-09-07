"""Render the recorded showcase drag episode with the `one` viewer.

Standalone: uses the MAIN checkout's `one` framework (pyglet renderer)
and the pre-recorded link transforms -- no torch, no IJRR imports, no
kinematics here. Nova2 link meshes come from the WRS checkout, gripper
meshes from Qling/meshes; all driven per-frame by world transforms.

Usage:
    /home/lqin/miniconda3/envs/one/bin/python \
        /home/lqin/one/Yuan/Qling/drag/render_showcase.py \
        /home/lqin/one/Yuan/Qling/drag/runs/v0_5M/showcase_traj.npz \
        /home/lqin/one/Yuan/Qling/drag/runs/v0_5M/showcase.mp4
"""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, '/home/lqin/one')          # main checkout: newest `one`

import numpy as np                             # noqa: E402
import pyglet                                  # noqa: E402
from one import osso, ossop, ovw               # noqa: E402

WRS_MESHES = '/disk2/wrs_xinyi/wrs/robot_sim/manipulators/dobot_nova2/meshes'
QLING_MESHES = os.path.join(os.path.dirname(__file__), '..', 'meshes')
ARM_LINKS = ['base_link0.stl', 'j1.stl', 'j2.stl', 'j3.stl',
             'j4.stl', 'j5.stl', 'j6.stl']
JAW = 0.05
FPS_OUT = 10          # dt=0.05 -> 20 fps real time; 10 fps = 0.5x speed


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def main():
    traj, out_mp4 = sys.argv[1], sys.argv[2]
    d = np.load(traj)
    link_tfs, tcp = d['link_tfs'], d['tcp']
    goal, start = d['goal'], d['start']
    T = link_tfs.shape[0]

    base = ovw.World(cam_pos=(1.35, -0.85, 0.95),
                     cam_lookat_pos=(0.0, 0.4, 0.05),
                     win_size=(1280, 720))

    # environment
    ossop.box(pos=(0, 0.55, -0.015), half_extents=(0.85, 0.65, 0.015),
              rgb=(0.82, 0.80, 0.76)).attach_to(base.scene)
    ossop.cylinder(spos=(goal[0], goal[1], 0.0005),
                   epos=(goal[0], goal[1], 0.004), radius=0.035,
                   segments=32, rgb=(0.15, 0.65, 0.2)).attach_to(base.scene)
    ossop.cylinder(spos=(start[0], start[1], 0.0005),
                   epos=(start[0], start[1], 0.004), radius=0.035,
                   segments=32, rgb=(0.2, 0.35, 0.8)).attach_to(base.scene)

    # robot links
    links = []
    for fname in ARM_LINKS:
        o = osso.SceneObject.from_file(
            os.path.join(WRS_MESHES, fname), rgb=(0.72, 0.72, 0.74))
        o.attach_to(base.scene)
        links.append(o)

    # gripper: body on the flange, two fingers at jaw width
    grip = osso.SceneObject.from_file(
        os.path.join(QLING_MESHES, 'base_v3.stl'), rgb=(0.35, 0.35, 0.38))
    grip.attach_to(base.scene)
    fingers, finger_locs = [], []
    for sgn, loc_rot in ((1.0, rotz(np.pi)), (-1.0, np.eye(3))):
        f = osso.SceneObject.from_file(
            os.path.join(QLING_MESHES, 'finger_v3.stl'),
            rgb=(0.3, 0.45, 0.75))
        f.attach_to(base.scene)
        fingers.append(f)
        finger_locs.append((loc_rot, np.array([0.0, sgn * JAW / 2, 0.0])))

    # dragged object: a box from the table top up to the grasp plane --
    # in the point-object abstraction the grasp height IS the object
    # height, otherwise the fingers float far above a squat box
    obj_h = max(float(d['z_ref']) + 0.01, 0.03)
    obj = ossop.box(half_extents=(0.022, 0.022, obj_h / 2),
                    rgb=(0.85, 0.55, 0.15))
    obj.attach_to(base.scene)

    frames_dir = tempfile.mkdtemp(prefix='drag_frames_')

    def set_pose(t):
        for i, o in enumerate(links):
            o.set_rotmat_pos(rotmat=link_tfs[t, i, :3, :3],
                             pos=link_tfs[t, i, :3, 3])
        R6, p6 = link_tfs[t, 6, :3, :3], link_tfs[t, 6, :3, 3]
        grip.set_rotmat_pos(rotmat=R6, pos=p6)
        for f, (lr, lp) in zip(fingers, finger_locs):
            f.set_rotmat_pos(rotmat=R6 @ lr, pos=p6 + R6 @ lp)
        yaw = np.arctan2(R6[1, 0], R6[0, 0])
        obj.set_rotmat_pos(rotmat=rotz(yaw),
                           pos=(tcp[t, 0], tcp[t, 1], obj_h / 2))
        if t % 2 == 0:      # breadcrumb trace of the object path
            ossop.sphere(pos=(tcp[t, 0], tcp[t, 1], 0.004), radius=0.005,
                         rgb=(0.85, 0.25, 0.2)).attach_to(base.scene)

    n_out = 0
    hold = [0] * 8 + list(range(T)) + [T - 1] * 12   # hold first/last
    for t in hold:
        set_pose(t)
        base.switch_to()
        base.dispatch_events()
        base.on_draw()
        base.flip()
        buf = pyglet.image.get_buffer_manager().get_color_buffer()
        buf.save(os.path.join(frames_dir, f'f_{n_out:04d}.png'))
        n_out += 1

    base.close()
    subprocess.run(
        ['ffmpeg', '-y', '-framerate', str(FPS_OUT),
         '-i', os.path.join(frames_dir, 'f_%04d.png'),
         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', out_mp4],
        check=True, capture_output=True)
    print(f'wrote {out_mp4} ({n_out} frames @ {FPS_OUT} fps, '
          f'0.5x real speed), frames in {frames_dir}')


if __name__ == '__main__':
    main()
