"""Confirmation render for the compare_exp bottle task: bottle at its
initial pose, all 20 grasp candidates as posed grippers (colored by jaw
width), ghost bottle at the goal pose, Nova2 at home for context.
Camera orbits the scene once.

Usage:
    /home/lqin/miniconda3/envs/one/bin/python \
        /home/lqin/one/Yuan/Qling/drag/render_compare_scene.py \
        /home/lqin/one/Yuan/Qling/compare_exp \
        /home/lqin/one/Yuan/Qling/compare_exp/scene_confirm.mp4
"""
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
from drag.ijrr_root import add_ijrr_path             # noqa: E402
add_ijrr_path()
from Yuan.IJRR.kinematics.batched_chain_kin import (  # noqa: E402
    BatchedChainKinematics)
from drag.nova2_spec import NOVA2, GRIPPER_TCP_OFFSET  # noqa: E402

QLING_MESHES = os.path.join(os.path.dirname(__file__), '..', 'meshes')
WRS_MESHES = '/disk2/wrs_xinyi/wrs/robot_sim/manipulators/dobot_nova2/meshes'
ARM_LINKS = ['base_link0.stl', 'j1.stl', 'j2.stl', 'j3.stl',
             'j4.stl', 'j5.stl', 'j6.stl']
ACT_CENTER = 0.16          # WRSGripper3 acting center along gripper +z


def read_task(path):
    vals = {}
    tok = open(path).read().split()
    def grab(key, n):
        i = tok.index(key)
        return np.array([float(x) for x in tok[i + 1:i + 1 + n]])
    vals['init_pos'] = grab('init_pos', 3)
    vals['init_R'] = grab('init_rotmat', 9).reshape(3, 3)
    vals['goal_pos'] = grab('goal_pos', 3)
    vals['goal_R'] = grab('goal_rotmat', 9).reshape(3, 3)
    return vals


def add_gripper(scene, T_pos, T_R, jaw, rgb, alpha):
    """Readable grasp glyph: the two fingers at width `jaw` plus a
    short stick along the approach axis, acting center at (T_pos, T_R).
    Returns the parts so the caller can re-color/highlight them."""
    base_pos = T_pos - T_R @ np.array([0.0, 0.0, ACT_CENTER])
    parts = []
    for sgn, yawf in ((1.0, np.pi), (-1.0, 0.0)):
        c, s = np.cos(yawf), np.sin(yawf)
        lr = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        f = osso.SceneObject.from_file(
            os.path.join(QLING_MESHES, 'finger_v3.stl'),
            rgb=rgb, alpha=alpha)
        f.set_rotmat_pos(rotmat=T_R @ lr,
                         pos=base_pos + T_R @ np.array(
                             [0.0, sgn * jaw / 2, 0.0]))
        f.attach_to(scene)
        parts.append(f)
    tip = T_pos - T_R @ np.array([0.0, 0.0, 0.055])
    tail = T_pos - T_R @ np.array([0.0, 0.0, 0.16])
    stick = ossop.cylinder(spos=tuple(tail), epos=tuple(tip),
                           radius=0.004, rgb=rgb, alpha=alpha)
    stick.attach_to(scene)
    parts.append(stick)
    return parts


def main():
    exp_dir, out_mp4 = sys.argv[1], sys.argv[2]
    task = read_task(os.path.join(exp_dir, 'repair0_init_goal.txt'))
    g = np.load(os.path.join(exp_dir, 'grasps_G20.npz'))

    base = ovw.World(cam_pos=(0.65, -0.15, 1.05),
                     cam_lookat_pos=(-0.15, 0.55, 0.08),
                     win_size=(1280, 720))
    ossop.box(pos=(0, 0.35, -0.015), half_extents=(0.85, 0.65, 0.015),
              rgb=(0.82, 0.80, 0.76)).attach_to(base.scene)

    # bottle at init (solid) and goal (ghost)
    for pos, R, alpha in ((task['init_pos'], task['init_R'], 1.0),
                          (task['goal_pos'], task['goal_R'], 0.25)):
        b = osso.SceneObject.from_file(
            os.path.join(exp_dir, 'bottle.stl'),
            rgb=(0.2, 0.55, 0.25), alpha=alpha)
        b.set_rotmat_pos(rotmat=R, pos=pos)
        b.attach_to(base.scene)

    # 20 grasp candidates at the INIT pose; blue = body grasps (7.9 cm),
    # red = neck grasps (4.6 cm)
    T0_p, T0_R = task['init_pos'], task['init_R']
    glyphs = []
    for k in range(g['ac_pos'].shape[0]):
        w_pos = T0_p + T0_R @ g['ac_pos'][k]
        w_R = T0_R @ g['ac_rotmat'][k]
        jaw = float(g['ee_values'][k])
        rgb = (0.25, 0.4, 0.85) if jaw > 0.06 else (0.85, 0.3, 0.25)
        glyphs.append(add_gripper(base.scene, w_pos, w_R, jaw, rgb,
                                  alpha=0.15))

    # Nova2 at home for spatial context
    kin = BatchedChainKinematics(NOVA2, dtype=torch.float32,
                                 tcp_offset=GRIPPER_TCP_OFFSET)
    q_home = torch.tensor([[0.0, -0.4, -1.2, 0.0, -1.5, 0.0]])
    T = kin.link_transforms(q_home)[0].numpy()
    for i, fname in enumerate(ARM_LINKS):
        o = osso.SceneObject.from_file(os.path.join(WRS_MESHES, fname),
                                       rgb=(0.72, 0.72, 0.74), alpha=0.8)
        o.set_rotmat_pos(rotmat=T[i, :3, :3], pos=T[i, :3, 3])
        o.attach_to(base.scene)

    frames_dir = tempfile.mkdtemp(prefix='confirm_frames_')
    n_frames = 300
    n_g = len(glyphs)
    per = n_frames // n_g
    for i in range(n_frames):
        hi = min(i // per, n_g - 1)      # grasp highlighted this frame
        for k, parts in enumerate(glyphs):
            a = 0.95 if k == hi else 0.12
            for o in parts:
                o.alpha = a
        base.camera.orbit(axis=(0, 0, 1), angle_rad=2 * np.pi / n_frames)
        base.switch_to()
        base.dispatch_events()
        base.on_draw()
        base.flip()
        pyglet.image.get_buffer_manager().get_color_buffer().save(
            os.path.join(frames_dir, f'f_{i:04d}.png'))
    base.close()
    subprocess.run(
        ['ffmpeg', '-y', '-framerate', '30',
         '-i', os.path.join(frames_dir, 'f_%04d.png'),
         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', out_mp4],
        check=True, capture_output=True)
    print(f'wrote {out_mp4}, frames in {frames_dir}')


if __name__ == '__main__':
    main()
