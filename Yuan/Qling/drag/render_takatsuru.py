"""Render a table-edge unloading episode: table, edge, lower deck,
the slab being pushed / pivoted / settled, and the xArm7 holding it.
The arm turns red on the frame a joint torque exceeds its limit.

    python drag/render_takatsuru.py <episode.npz> <out.mp4> \
        [cam "x,y,z"] [lookat "x,y,z"]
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
from drag import takatsuru_scene as sc                # noqa: E402

XARM_MESHES = os.path.join(
    IJRR_ROOT, 'one/robots/manipulators/xarm/xarm7/meshes')
LINKS = ['link_base.stl'] + [f'link{i}.stl' for i in range(1, 8)]
FPS_OUT = 15


def main():
    npz, out_mp4 = sys.argv[1], sys.argv[2]
    cam = tuple(float(x) for x in sys.argv[3].split(',')) \
        if len(sys.argv) > 3 else (1.25, -0.55, 0.55)
    look = tuple(float(x) for x in sys.argv[4].split(',')) \
        if len(sys.argv) > 4 else (0.0, 0.45, -0.05)
    d = np.load(npz)
    qs = torch.tensor(d['q'], dtype=torch.float32)
    over_at = int(d['over_at']) if 'over_at' in d else -1
    yc, zc, ph, x0 = d['yc'], d['zc'], d['ph'], float(d['x0'])
    if 'drop' in d:                 # per-task drop (slab-path episodes)
        sc.DROP = float(d['drop'])
    s_of_t = d['s'] if 's' in d else None

    kin = BatchedChainKinematics('xarm7', dtype=torch.float32,
                                 tcp_offset=0.0)
    base = ovw.World(cam_pos=cam, cam_lookat_pos=look,
                     win_size=(1280, 720))
    # table (top at z = 0), edge drop, lower deck
    ossop.box(pos=(0, (sc.Y_EDGE - 0.9) / 2, -0.06),
              half_extents=(0.5, (sc.Y_EDGE + 0.9) / 2, 0.06),
              rgb=(0.80, 0.78, 0.74)).attach_to(base.scene)
    ln = float(np.hypot(sc.RUN, sc.DROP))
    ang = float(np.arctan2(-sc.DROP, sc.RUN))
    c, s = np.cos(ang), np.sin(ang)
    face = ossop.box(pos=(0, 0, 0), half_extents=(0.5, ln / 2, 0.01),
                     rgb=(0.72, 0.70, 0.66))
    face.set_rotmat_pos(
        rotmat=np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        pos=np.array([0.0, sc.Y_EDGE + sc.RUN / 2, -sc.DROP / 2]))
    face.attach_to(base.scene)
    ossop.box(pos=(0, sc.Y_EDGE + sc.RUN + 0.45,
                   -sc.DROP - 0.06),
              half_extents=(0.5, 0.45, 0.06),
              rgb=(0.78, 0.80, 0.84)).attach_to(base.scene)

    slab = ossop.box(pos=(0, 0, 0),
                     half_extents=(0.085, sc.HALF_L, sc.BODY_R),
                     rgb=(0.20, 0.50, 0.25))
    slab.attach_to(base.scene)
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
    frames_dir = tempfile.mkdtemp(prefix='tk_frames_')
    T = qs.shape[0]
    hold = [0] * 8 + list(range(T)) + [T - 1] * 15
    n_out = 0
    for t in hold:
        Tl = tfs[t].numpy()
        bad = (over_at >= 0 and t >= over_at)
        use, hide = ((links_bad, links_ok) if bad
                     else (links_ok, links_bad))
        for i, o in enumerate(use):
            o.set_rotmat_pos(rotmat=Tl[i, :3, :3], pos=Tl[i, :3, 3])
        for o in hide:
            o.set_rotmat_pos(rotmat=np.eye(3),
                             pos=np.array([0.0, 0.0, -9.0]))
        k = (int(round(float(s_of_t[t]))) if s_of_t is not None
             else t)
        k = min(max(k, 0), len(yc) - 1)
        cp, sp = float(np.cos(ph[k])), float(np.sin(ph[k]))
        slab.set_rotmat_pos(
            rotmat=np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]),
            pos=np.array([x0, float(yc[k]), float(zc[k])]))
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
