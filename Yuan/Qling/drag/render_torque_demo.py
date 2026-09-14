"""Render a torque-corridor demo episode with the one viewer:
terrain, the dragged heavy object, and the xArm7 in the configuration
branch chosen by the critic. The arm turns red on the frame where a
joint torque exceeds its limit (the default branch does; the
critic-selected one does not).

Usage:
    python drag/render_torque_demo.py <demo.npz> <out.mp4> \
        [critic|random] [cam "x,y,z"] [lookat "x,y,z"]
"""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, '/home/lqin/one')

import numpy as np                                    # noqa: E402
import pyglet                                         # noqa: E402
import torch                                          # noqa: E402
from one import osso, ossop, ovw                      # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from drag.ijrr_root import add_ijrr_path, IJRR_ROOT   # noqa: E402
add_ijrr_path()
from Yuan.IJRR.kinematics.batched_chain_kin import (  # noqa: E402
    BatchedChainKinematics)

XARM_MESHES = os.path.join(
    IJRR_ROOT, 'one/robots/manipulators/xarm/xarm7/meshes')
LINKS = ['link_base.stl'] + [f'link{i}.stl' for i in range(1, 8)]
BODY_R = 0.0375
FPS_OUT = 15
GRASP_UP = 0.10


def main():
    npz, out_mp4 = sys.argv[1], sys.argv[2]
    which = sys.argv[3] if len(sys.argv) > 3 else 'critic'
    cam = tuple(float(x) for x in sys.argv[4].split(',')) \
        if len(sys.argv) > 4 else (1.35, -0.95, 0.75)
    look = tuple(float(x) for x in sys.argv[5].split(',')) \
        if len(sys.argv) > 5 else (0.0, 0.45, 0.05)
    d = np.load(npz)
    qs = torch.tensor(d['q_critic' if which == 'critic'
                        else 'q_random'], dtype=torch.float32)
    ratio = d['ratio_critic' if which == 'critic' else 'ratio_random']
    ug, zc, ph = d['ug'], d['zc'], d['ph']
    x0 = float(d['x'])
    knots = d['knots']

    kin = BatchedChainKinematics('xarm7', dtype=torch.float32,
                                 tcp_offset=0.0)
    base = ovw.World(cam_pos=cam, cam_lookat_pos=look,
                     win_size=(1280, 720))
    # terrain: extruded piecewise-linear profile along y
    ossop.box(pos=(0, -0.15, -0.02), half_extents=(0.7, 0.5, 0.02),
              rgb=(0.82, 0.80, 0.76)).attach_to(base.scene)
    tk = d['terr_knots'] if 'terr_knots' in d else knots
    for i in range(len(tk) - 1):
        y0, z0 = float(tk[i, 0]), float(tk[i, 1])
        y1, z1 = float(tk[i + 1, 0]), float(tk[i + 1, 1])
        if y1 < -0.2 or y0 > 1.0 or (z0 == 0.0 and z1 == 0.0):
            continue
        y0, y1 = max(y0, -0.2), min(y1, 1.0)
        ln = float(np.hypot(y1 - y0, z1 - z0))
        ang = float(np.arctan2(z1 - z0, y1 - y0))
        c, s = np.cos(ang), np.sin(ang)
        b = ossop.box(pos=(0, 0, 0),
                      half_extents=(0.45, ln / 2, 0.012),
                      rgb=(0.70, 0.73, 0.80))
        Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        b.set_rotmat_pos(rotmat=Rx,
                         pos=np.array([0.0, (y0 + y1) / 2,
                                       (z0 + z1) / 2 - 0.01]))
        b.attach_to(base.scene)

    tool = ossop.box(pos=(0, 0, 0),
                     half_extents=(0.022, 0.022, 0.045),
                     rgb=(0.30, 0.40, 0.70))
    tool.attach_to(base.scene)
    obj = ossop.box(pos=(0, 0, 0),
                    half_extents=(BODY_R, BODY_R, BODY_R),
                    rgb=(0.20, 0.50, 0.25))
    obj.attach_to(base.scene)
    links_ok, links_bad = [], []
    for fname in LINKS:
        p = os.path.join(XARM_MESHES, fname)
        o = osso.SceneObject.from_file(p, rgb=(0.72, 0.72, 0.74))
        o.attach_to(base.scene)
        links_ok.append(o)
        o2 = osso.SceneObject.from_file(p, rgb=(0.85, 0.25, 0.20))
        o2.attach_to(base.scene)
        o2.set_rotmat_pos(rotmat=np.eye(3),
                          pos=np.array([0.0, 0.0, -9.0]))
        links_bad.append(o2)

    tfs = kin.link_transforms(qs)
    p_all, R_all, _, _ = kin.tcp_fk_jac(qs)
    frames_dir = tempfile.mkdtemp(prefix='torque_frames_')
    n_out = 0
    T = qs.shape[0]
    hold = [0] * 8 + list(range(T)) + [T - 1] * 15
    attached_bad = False
    for t in hold:
        Tl = tfs[t].numpy()
        over = (t > 0 and t - 1 < len(ratio)
                and not np.isfinite(ratio[t - 1]))
        if over:
            attached_bad = True
        use, hide = ((links_bad, links_ok) if attached_bad
                     else (links_ok, links_bad))
        for i, o in enumerate(use):
            o.set_rotmat_pos(rotmat=Tl[i, :3, :3], pos=Tl[i, :3, 3])
        for o in hide:            # park off-camera
            o.set_rotmat_pos(rotmat=np.eye(3),
                             pos=np.array([0.0, 0.0, -9.0]))
        R_ee, p_ee = R_all[t].numpy(), p_all[t].numpy()
        tool.set_rotmat_pos(rotmat=R_ee,
                            pos=p_ee + R_ee @ np.array([0, 0, 0.045]))
        # object pose from the recorded path
        k = min(t, len(ug) - 1)
        cph, sph = float(np.cos(ph[k])), float(np.sin(ph[k]))
        Ro = np.array([[1, 0, 0], [0, cph, -sph], [0, sph, cph]])
        obj.set_rotmat_pos(rotmat=Ro,
                           pos=np.array([x0, float(ug[k]),
                                         float(zc[k])]))
        if t % 3 == 0:
            ossop.sphere(pos=(x0, float(ug[k]),
                              float(zc[k]) - BODY_R + 0.004),
                         radius=0.006,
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
         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20',
         out_mp4], check=True, capture_output=True)
    print(f'wrote {out_mp4} ({n_out} frames)')


if __name__ == '__main__':
    main()
