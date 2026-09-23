"""Render a contact-manifold episode: the terrain (floor, table with
near/far edges of finite width, descent, lower level), the object
posed from its recorded (y, z, phi), the xArm7 and the Robotiq 2F-85
holding it (bar pinched across its width from above, or a plate
pinched at its trailing corner from the side).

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
TABLE_RGB = (0.80, 0.78, 0.74)
FACE_RGB = (0.72, 0.70, 0.66)
DECK_RGB = (0.78, 0.80, 0.84)


def _slab(scene, y0, y1, z_top, x_lo, x_hi, thick, rgb):
    """Horizontal slab from y0..y1, top at z_top, x extent given."""
    if y1 <= y0:
        return
    ossop.box(pos=((x_lo + x_hi) / 2, (y0 + y1) / 2, z_top - thick / 2),
              half_extents=((x_hi - x_lo) / 2, (y1 - y0) / 2, thick / 2),
              rgb=rgb).attach_to(scene)


def _ramp(scene, y_a, z_a, y_b, z_b, x_lo, x_hi, rgb):
    ln = float(np.hypot(y_b - y_a, z_b - z_a))
    if ln < 1e-4:
        return
    ang = float(np.arctan2(z_b - z_a, y_b - y_a))
    c, s = np.cos(ang), np.sin(ang)
    face = ossop.box(pos=(0, 0, 0),
                     half_extents=((x_hi - x_lo) / 2, ln / 2, 0.01),
                     rgb=rgb)
    face.set_rotmat_pos(
        rotmat=np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        pos=np.array([(x_lo + x_hi) / 2, (y_a + y_b) / 2,
                      (z_a + z_b) / 2 - 0.01]))
    face.attach_to(scene)


def main():
    npz, out_mp4 = sys.argv[1], sys.argv[2]
    cam = tuple(float(x) for x in sys.argv[3].split(',')) \
        if len(sys.argv) > 3 else (1.25, -0.55, 0.55)
    look = tuple(float(x) for x in sys.argv[4].split(',')) \
        if len(sys.argv) > 4 else (0.0, 0.45, -0.05)
    d = np.load(npz)
    qs = torch.tensor(d['q'], dtype=torch.float32)
    y, z, ph = d['y'], d['z'], d['phi']
    x0, HL = float(d['x0']), float(d['HL'])
    if 'terr' in d:
        drop, z0, run, y_n, H_n, run_n, y_e = [float(v) for v in d['terr']]
        x_lo, x_hi = [float(v) for v in d['xr']]
        HZ = float(d['hz'])
        width = float(d['width'])
        grasp_kind = str(d['grasp_kind'])
        gp = d['gp']
        jaw = float(d['jaw'])
    else:                          # early bar episodes
        drop, z0, run, y_n, H_n, run_n, y_e = (
            float(d['drop']), 0.0, bm.RUN, -10.0, 0.0, 0.01, bm.Y_EDGE)
        x_lo, x_hi, HZ, width, grasp_kind, jaw = -10, 10, 0.05, 0.07, 'side', 0.07
        gp = np.array([0.0, float(d['sg']), float(d['zg'])])
    x_lo, x_hi = max(x_lo, -0.6), min(x_hi, 0.9)
    floor_z = z0 - (H_n if H_n > 0 else 0.5)

    kin = BatchedChainKinematics('xarm7', dtype=torch.float32,
                                 tcp_offset=0.0)
    base = ovw.World(cam_pos=cam, cam_lookat_pos=look,
                     win_size=(1280, 720))
    builtins.base = base
    scene = base.scene
    # floor under everything and the pedestal the arm stands on
    if H_n > 0:
        ossop.box(pos=(0.3, 0.3, floor_z - 0.02), half_extents=(2.5, 2.5, 0.02),
                  rgb=(0.86, 0.85, 0.82)).attach_to(scene)
        ped = ossop.box(pos=(0.0, 0.0, floor_z / 2), half_extents=(0.16, 0.16, -floor_z / 2),
                        rgb=(0.35, 0.36, 0.34))
        ped.attach_to(scene)
    # optional user meshes (OBJ, metres): MESH_TABLE replaces the drawn
    # table, MESH_OBJ replaces the box (its local frame: x along the
    # width, y along the motion axis, z up from the bottom face)
    mesh_table = os.environ.get('MESH_TABLE')
    mesh_obj = os.environ.get('MESH_OBJ')
    # near floor / table / far level, ramps between
    if not mesh_table:
        if H_n > 0:
            _slab(scene, -1.0, y_n, z0 - H_n, -0.8, 1.2, 0.04, DECK_RGB)
            _ramp(scene, y_n, z0 - H_n, y_n + run_n, z0, x_lo, x_hi, FACE_RGB)
            _slab(scene, y_n + run_n, y_e, z0, x_lo, x_hi, 0.06, TABLE_RGB)
        else:
            _slab(scene, -1.0, y_e, z0, x_lo, x_hi, 0.06, TABLE_RGB)
        _ramp(scene, y_e, z0, y_e + run, z0 - drop, x_lo, x_hi, FACE_RGB)
        far_lo = x_lo if drop < 0.45 else -0.8
        far_hi = x_hi if drop < 0.45 else 1.2
        _slab(scene, y_e + run, 1.6, z0 - drop, far_lo, far_hi, 0.06, DECK_RGB)

    obj_off = 0.0
    if mesh_obj:
        obj = osso.SceneObject.from_file(mesh_obj, rgb=(0.20, 0.50, 0.25))
        obj_off = HZ                    # mesh bottom face is at z=0
    else:
        obj = ossop.box(pos=(0, 0, 0), half_extents=(width / 2, HL, HZ),
                        rgb=(0.20, 0.50, 0.25))
    obj.attach_to(scene)
    if mesh_table:
        # a JSON list of axis-aligned boxes {lo, hi} in the table's own
        # z-up frame (its floor at z = 0, centred in x and y); placed
        # so it spans x_lo..x_hi laterally and y_n..y_e in the plane
        import json
        parts = json.load(open(mesh_table))
        zmin = min(p['lo'][2] for p in parts)
        cx, cy = (x_lo + x_hi) / 2, (y_n + run_n + y_e) / 2
        rot90 = os.environ.get('MESH_TABLE_ROT90') == '1'   # table length along the plane axis
        for p in parts:
            lo, hi = np.array(p['lo']), np.array(p['hi'])
            if rot90:
                lo, hi = lo[[1, 0, 2]], hi[[1, 0, 2]]
            c = (lo + hi) / 2
            he = (hi - lo) / 2
            ossop.box(pos=(cx + c[0], cy + c[1], floor_z - zmin + c[2]),
                      half_extents=tuple(he), rgb=TABLE_RGB).attach_to(scene)
    links = []
    for fname in LINKS:
        o = osso.SceneObject.from_file(os.path.join(XARM_MESHES, fname),
                                       rgb=(0.72, 0.72, 0.74))
        o.attach_to(scene)
        links.append(o)
    gripper = Rtq2F85()
    gripper.set_jaw_width(min(0.085, jaw + 0.005))
    gripper.attach_to(scene)

    tfs = kin.link_transforms(qs[:, :7])
    if qs.shape[1] == 8:               # prismatic base along y
        tfs[:, :, 1, 3] += qs[:, 7:8]
    frames_dir = tempfile.mkdtemp(prefix='mf_frames_')
    T = qs.shape[0]
    hold = [0] * 8 + list(range(T)) + [T - 1] * 15
    n_out = 0
    # PIVOT_TRAIL=1: red dots at the object's lower front corner (the
    # pivot) accumulated over time, drawn just outside the near lateral
    # edge so the camera sees them
    trail = os.environ.get('PIVOT_TRAIL') == '1'
    trail_shown = set()
    x_trail = x0 - width / 2 - 0.03
    for t in hold:
        if trail and t not in trail_shown:
            trail_shown.add(t)
            cp, sp = float(np.cos(ph[t])), float(np.sin(ph[t]))
            R_o = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
            ctr = np.array([x0, float(y[t]), float(z[t])])
            corners = [ctr + R_o @ np.array([0.0, HL, sgn * HZ]) for sgn in (-1.0, 1.0)]
            c = min(corners, key=lambda v: v[2])
            ossop.sphere(pos=(x_trail, float(c[1]), float(c[2]) + 0.012), radius=0.02,
                         rgb=(0.9, 0.1, 0.1)).attach_to(scene)
        Tl = tfs[t].numpy()
        for i, o in enumerate(links):
            o.set_rotmat_pos(rotmat=Tl[i, :3, :3], pos=Tl[i, :3, 3])
        gripper.set_rotmat_pos(rotmat=Tl[7, :3, :3], pos=Tl[7, :3, 3])
        cp, sp = float(np.cos(ph[t])), float(np.sin(ph[t]))
        R_o = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        obj.set_rotmat_pos(
            rotmat=R_o,
            pos=np.array([x0, float(y[t]), float(z[t])])
            - R_o @ np.array([0.0, 0.0, obj_off]))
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
