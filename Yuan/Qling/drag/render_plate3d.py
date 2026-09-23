"""Render a recorded 3-D plate episode (eval_plate3d --record): floor,
pedestal, the user's table parts and tatami mesh, the xArm7 + 2F-85.

    MESH_TABLE=drag/assets/table_parts.json MESH_OBJ=drag/assets/tatami.stl \
    python drag/render_plate3d.py episode.npz out.mp4 ["cx,cy,cz"] ["lx,ly,lz"]
World frame = the env's: arm base at the origin, z up, table towards +y.
"""
import builtins
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, '/home/lqin/one')
import numpy as np                                    # noqa: E402
import pyglet                                         # noqa: E402
import torch                                          # noqa: E402
from one import osso, ossop, ovw                      # noqa: E402
from one.robots.end_effectors.robotiq.rtq2f85.rtq2f85 import Rtq2F85  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from drag.ijrr_root import add_ijrr_path, IJRR_ROOT   # noqa: E402
add_ijrr_path()
from Yuan.IJRR.kinematics.batched_chain_kin import BatchedChainKinematics  # noqa: E402

XARM_MESHES = os.path.join(IJRR_ROOT, 'one/robots/manipulators/xarm/xarm7/meshes')
LINKS = ['link_base.stl'] + [f'link{i}.stl' for i in range(1, 8)]
FPS_OUT = 15
TABLE_RGB = (0.80, 0.78, 0.74)


def main():
    npz, out_mp4 = sys.argv[1], sys.argv[2]
    cam = tuple(float(x) for x in sys.argv[3].split(',')) if len(sys.argv) > 3 else (-1.5, -1.3, 1.3)
    look = tuple(float(x) for x in sys.argv[4].split(',')) if len(sys.argv) > 4 else (-0.3, 1.0, 0.4)
    d = np.load(npz)
    qs = torch.tensor(d['q'], dtype=torch.float32)
    cs, Rs = d['c'], d['R']
    a, b, c = [float(v) for v in d['half']]
    z_t, drop = float(d['table_z']), float(d['drop'])
    tx_lo, tx_hi, ty_lo, ty_hi = [float(v) for v in d['table_xy']]
    floor_z = z_t - drop
    kin = BatchedChainKinematics('xarm7', dtype=torch.float32, tcp_offset=0.0)
    base = ovw.World(cam_pos=cam, cam_lookat_pos=look, win_size=(1280, 720))
    builtins.base = base
    scene = base.scene
    ossop.box(pos=(0.0, 0.8, floor_z - 0.02), half_extents=(2.5, 2.5, 0.02), rgb=(0.86, 0.85, 0.82)).attach_to(scene)
    ossop.box(pos=(0.0, 0.0, floor_z / 2), half_extents=(0.16, 0.16, -floor_z / 2), rgb=(0.35, 0.36, 0.34)).attach_to(scene)
    mesh_table = os.environ.get('MESH_TABLE')
    if mesh_table:
        parts = json.load(open(mesh_table))
        zmin = min(p['lo'][2] for p in parts)
        cx, cy = (tx_lo + tx_hi) / 2, (ty_lo + ty_hi) / 2
        for p in parts:
            lo, hi = np.array(p['lo']), np.array(p['hi'])
            cc, he = (lo + hi) / 2, (hi - lo) / 2
            ossop.box(pos=(cx + cc[0], cy + cc[1], floor_z - zmin + cc[2]), half_extents=tuple(he), rgb=TABLE_RGB).attach_to(scene)
    else:
        ossop.box(pos=((tx_lo + tx_hi) / 2, (ty_lo + ty_hi) / 2, z_t - 0.015), half_extents=((tx_hi - tx_lo) / 2, (ty_hi - ty_lo) / 2, 0.015), rgb=TABLE_RGB).attach_to(scene)
    mesh_obj = os.environ.get('MESH_OBJ')
    if mesh_obj:
        obj = osso.SceneObject.from_file(mesh_obj, rgb=(0.20, 0.50, 0.25))
        R_bm = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)   # mesh x (long) -> body y
        off = np.array([0.0, 0.0, c])                                       # mesh origin: bottom-face centre
    else:
        obj = ossop.box(pos=(0, 0, 0), half_extents=(a, b, c), rgb=(0.20, 0.50, 0.25))
        R_bm = np.eye(3)
        off = np.zeros(3)
    obj.attach_to(scene)
    links = []
    for fname in LINKS:
        o = osso.SceneObject.from_file(os.path.join(XARM_MESHES, fname), rgb=(0.72, 0.72, 0.74))
        o.attach_to(scene)
        links.append(o)
    gripper = Rtq2F85()
    gripper.set_jaw_width(min(0.085, 2 * c + 0.005))
    gripper.attach_to(scene)
    tfs = kin.link_transforms(qs)
    frames_dir = tempfile.mkdtemp(prefix='p3d_frames_')
    T = qs.shape[0]
    hold = [0] * 8 + list(range(T)) + [T - 1] * 15
    n_out = 0
    for t in hold:
        Tl = tfs[t].numpy()
        for i, o in enumerate(links):
            o.set_rotmat_pos(rotmat=Tl[i, :3, :3], pos=Tl[i, :3, 3])
        gripper.set_rotmat_pos(rotmat=Tl[7, :3, :3], pos=Tl[7, :3, 3])
        Rp = Rs[t]
        obj.set_rotmat_pos(rotmat=Rp @ R_bm, pos=cs[t] - Rp @ off)
        base.switch_to(); base.dispatch_events(); base.on_draw(); base.flip()
        pyglet.image.get_buffer_manager().get_color_buffer().save(os.path.join(frames_dir, f'f_{n_out:04d}.png'))
        n_out += 1
    base.close()
    subprocess.run(['ffmpeg', '-y', '-framerate', str(FPS_OUT), '-i', os.path.join(frames_dir, 'f_%04d.png'),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', out_mp4], check=True, capture_output=True)
    print(f'wrote {out_mp4} ({n_out} frames)')


if __name__ == '__main__':
    main()
