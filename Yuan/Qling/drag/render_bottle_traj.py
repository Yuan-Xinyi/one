"""Render a bottle-task episode with the one viewer: table, bottle
driven by the grasp constraint, gripper fingers, arm, ghost goal pose.

Usage:
    /home/lqin/miniconda3/envs/one/bin/python \
        /home/lqin/one/Yuan/Qling/drag/render_bottle_traj.py \
        <traj.npz> <out.mp4>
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
from drag.render_compare_scene import read_task      # noqa: E402

EXP_DIR = os.path.join(os.path.dirname(__file__), '..', 'compare_exp')
QLING_MESHES = os.path.join(os.path.dirname(__file__), '..', 'meshes')
WRS_MESHES = '/disk2/wrs_xinyi/wrs/robot_sim/manipulators/dobot_nova2/meshes'
ARM_LINKS = ['base_link0.stl', 'j1.stl', 'j2.stl', 'j3.stl',
             'j4.stl', 'j5.stl', 'j6.stl']
ACT_CENTER = 0.16
FPS_OUT = 15


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def main():
    traj_npz, out_mp4 = sys.argv[1], sys.argv[2]
    cam_pos = tuple(float(x) for x in sys.argv[3].split(',')) \
        if len(sys.argv) > 3 else (0.75, -0.25, 0.95)
    cam_look = tuple(float(x) for x in sys.argv[4].split(',')) \
        if len(sys.argv) > 4 else (-0.15, 0.55, 0.08)
    d = np.load(traj_npz)
    qs = torch.tensor(d['q'], dtype=torch.float32)
    g_p, g_R, jaw = d['g_p'], d['g_R'], float(d['jaw'])
    task = read_task(os.path.join(EXP_DIR, 'repair0_init_goal.txt'))

    kin = BatchedChainKinematics(NOVA2, dtype=torch.float32,
                                 tcp_offset=GRIPPER_TCP_OFFSET)

    base = ovw.World(cam_pos=cam_pos,
                     cam_lookat_pos=cam_look,
                     win_size=(1280, 720))
    ossop.box(pos=(0, 0.35, -0.015), half_extents=(0.85, 0.65, 0.015),
              rgb=(0.82, 0.80, 0.76)).attach_to(base.scene)

    goal_b = osso.SceneObject.from_file(
        os.path.join(EXP_DIR, 'bottle.stl'), rgb=(0.2, 0.55, 0.25),
        alpha=0.25)
    goal_b.set_rotmat_pos(rotmat=task['goal_R'], pos=task['goal_pos'])
    goal_b.attach_to(base.scene)

    bottle = osso.SceneObject.from_file(
        os.path.join(EXP_DIR, 'bottle.stl'), rgb=(0.2, 0.55, 0.25))
    bottle.attach_to(base.scene)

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
    for sgn, yawf in ((1.0, np.pi), (-1.0, 0.0)):
        lr = rotz(yawf)
        f = osso.SceneObject.from_file(
            os.path.join(QLING_MESHES, 'finger_v3.stl'),
            rgb=(0.3, 0.45, 0.75))
        f.attach_to(base.scene)
        fingers.append(f)
        flocs.append((lr, np.array([0.0, sgn * jaw / 2, 0.0])))

    tfs = kin.link_transforms(qs)
    p_all, R_all, _, _ = kin.tcp_fk_jac(qs)
    frames_dir = tempfile.mkdtemp(prefix='bottle_frames_')
    hold = [0] * 8 + list(range(qs.shape[0])) + [qs.shape[0] - 1] * 12
    n_out = 0
    for t in hold:
        T = tfs[t].numpy()
        for i, o in enumerate(links):
            o.set_rotmat_pos(rotmat=T[i, :3, :3], pos=T[i, :3, 3])
        R_ee, p_ee = R_all[t].numpy(), p_all[t].numpy()
        base_pos = p_ee - R_ee @ np.array([0.0, 0.0, ACT_CENTER])
        grip.set_rotmat_pos(rotmat=R_ee, pos=base_pos)
        for f, (lr, lp) in zip(fingers, flocs):
            f.set_rotmat_pos(rotmat=R_ee @ lr, pos=base_pos + R_ee @ lp)
        R_obj = R_ee @ g_R.T
        p_obj = p_ee - R_obj @ g_p
        bottle.set_rotmat_pos(rotmat=R_obj, pos=p_obj)
        if t % 4 == 0:      # breadcrumb trace of the bottle path
            ossop.sphere(pos=(p_obj[0], p_obj[1], 0.005), radius=0.005,
                         rgb=(0.85, 0.25, 0.2)).attach_to(base.scene)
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
    print(f'wrote {out_mp4} ({n_out} frames), frames in {frames_dir}')


if __name__ == '__main__':
    main()
