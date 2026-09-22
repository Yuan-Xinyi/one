"""Render a contact-manifold episode: table, descent, lower deck, the
bar posed from its recorded (y, z, phi), the xArm7 and the Robotiq
2F-85 pinching the bar across its width.

    python drag/render_manifold.py <episode.npz> <out.mp4> \
        [cam "x,y,z"] [lookat "x,y,z"]
"""
import builtins
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, '/home/lqin/one')

import numpy as np                                    # noqa: E402
import pyglet                                         # noqa: E402
import torch                                          # noqa: E402
from one import osso, ossop, ovw                      # noqa: E402
from one.robots.end_effectors.robotiq.rtq2f85.rtq2f85 import (  # noqa
    Rtq2F85)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from drag.ijrr_root import add_ijrr_path, IJRR_ROOT   # noqa: E402
add_ijrr_path()
from Yuan.IJRR.kinematics.batched_chain_kin import (  # noqa: E402
    BatchedChainKinematics)
from drag import bar_manifold as bm                   # noqa: E402

XARM_MESHES = os.path.join(
    IJRR_ROOT, 'one/robots/manipulators/xarm/xarm7/meshes')
LINKS = ['link_base.stl'] + [f'link{i}.stl' for i in range(1, 8)]
FPS_OUT = 15
BAR_W = 0.07
BAR_HZ = 0.05


def main():
    npz, out_mp4 = sys.argv[1], sys.argv[2]
    cam = tuple(float(x) for x in sys.argv[3].split(',')) \
        if len(sys.argv) > 3 else (1.25, -0.55, 0.55)
    look = tuple(float(x) for x in sys.argv[4].split(',')) \
        if len(sys.argv) > 4 else (0.0, 0.45, -0.05)
    d = np.load(npz)
    qs = torch.tensor(d['q'], dtype=torch.float32)
    y, z, ph = d['y'], d['z'], d['phi']
    x0, drop, HL = float(d['x0']), float(d['drop']), float(d['HL'])

    kin = BatchedChainKinematics('xarm7', dtype=torch.float32,
                                 tcp_offset=0.0)
    base = ovw.World(cam_pos=cam, cam_lookat_pos=look,
                     win_size=(1280, 720))
    builtins.base = base
    YE, RUN = bm.Y_EDGE, bm.RUN
    ossop.box(pos=(0, (YE - 0.9) / 2, -0.06),
              half_extents=(0.5, (YE + 0.9) / 2, 0.06),
              rgb=(0.80, 0.78, 0.74)).attach_to(base.scene)
    ln = float(np.hypot(RUN, drop))
    ang = float(np.arctan2(-drop, RUN))
    c, s = np.cos(ang), np.sin(ang)
    face = ossop.box(pos=(0, 0, 0), half_extents=(0.5, ln / 2, 0.01),
                     rgb=(0.72, 0.70, 0.66))
    face.set_rotmat_pos(
        rotmat=np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        pos=np.array([0.0, YE + RUN / 2, -drop / 2]))
    face.attach_to(base.scene)
    ossop.box(pos=(0, YE + RUN + 0.45, -drop - 0.06),
              half_extents=(0.5, 0.45, 0.06),
              rgb=(0.78, 0.80, 0.84)).attach_to(base.scene)

    bar = ossop.box(pos=(0, 0, 0), half_extents=(BAR_W / 2, HL, BAR_HZ),
                    rgb=(0.20, 0.50, 0.25))
    bar.attach_to(base.scene)
    links = []
    for fname in LINKS:
        o = osso.SceneObject.from_file(os.path.join(XARM_MESHES, fname),
                                       rgb=(0.72, 0.72, 0.74))
        o.attach_to(base.scene)
        links.append(o)
    gripper = Rtq2F85()
    gripper.set_jaw_width(BAR_W)
    gripper.attach_to(base.scene)

    tfs = kin.link_transforms(qs)
    frames_dir = tempfile.mkdtemp(prefix='mf_frames_')
    T = qs.shape[0]
    hold = [0] * 8 + list(range(T)) + [T - 1] * 15
    n_out = 0
    for t in hold:
        Tl = tfs[t].numpy()
        for i, o in enumerate(links):
            o.set_rotmat_pos(rotmat=Tl[i, :3, :3], pos=Tl[i, :3, 3])
        gripper.set_rotmat_pos(rotmat=Tl[7, :3, :3], pos=Tl[7, :3, 3])
        cp, sp = float(np.cos(ph[t])), float(np.sin(ph[t]))
        bar.set_rotmat_pos(
            rotmat=np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]),
            pos=np.array([x0, float(y[t]), float(z[t])]))
        base.switch_to()
        base.dispatch_events()
        base.on_draw()
        base.flip()
        pyglet.image.get_buffer_manager().get_color_buffer().save(
            os.path.join(frames_dir, f'f_{n_out:04d}.png'))
        n_out += 1
    base.close()
    subprocess.run(
        ['ffmpeg', '-y', '-framerate', str(FPS_OUT), '-i',
         os.path.join(frames_dir, 'f_%04d.png'), '-c:v', 'libx264',
         '-pix_fmt', 'yuv420p', '-crf', '20', out_mp4],
        check=True, capture_output=True)
    print(f'wrote {out_mp4} ({n_out} frames)')


if __name__ == '__main__':
    main()
