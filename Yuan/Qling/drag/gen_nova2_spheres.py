"""Generate per-link collision spheres for the Nova2 + WRSGripper3.

Reuses the voxel-kmeans cover from IJRR's gen_link_spheres (imported
read-only); meshes come from the WRS checkout (arm) and Qling/meshes
(gripper). Output JSONs use the same schema, written under
drag/data/spheres/nova2/.

Link indexing for the drag env:
    0 base_link0, 1..6 j1..j6 (post-motion joint frames, verified to
    coincide with the WRS mesh frames to machine precision), 7 gripper
    (rigidly attached to the flange; shares link 6's transform).

The gripper record = spheres of base_v3.stl plus hand-placed spheres
covering the full FINGER SWEEP (jaw 0..104 mm; finger collision box
z in [0.06, 0.18], |y| up to 0.062 at full open). Sweep coverage makes
the set jaw-width independent. Gripper spheres participate only in
self-collision, never in the table check: the fingertips legitimately
sit ~mm above the table when grasping, and gripper-table clearance is
constant during an episode anyway (z and tilt are locked).

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.gen_nova2_spheres
"""
import json
import os
from pathlib import Path

import matplotlib  # noqa: F401  must precede torch/trimesh chain on this box
import numpy as np
import trimesh

from .ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.kinematics.gen_link_spheres import (  # noqa: E402
    spheres_for_mesh, coverage)

WRS_MESHES = Path('/disk2/wrs_xinyi/wrs/robot_sim/manipulators/'
                  'dobot_nova2/meshes')
QLING_MESHES = Path(__file__).resolve().parents[1] / 'meshes'
OUT_DIR = Path(__file__).resolve().parent / 'data' / 'spheres' / 'nova2'

ARM_LINKS = ['base_link0.stl', 'j1.stl', 'j2.stl', 'j3.stl',
             'j4.stl', 'j5.stl', 'j6.stl']

# finger sweep cover in the flange frame: fingers occupy
# x in [-0.01, 0.02], |y| <= 0.062, z in [0.06, 0.18] across jaw widths
FINGER_SWEEP_SPHERES = [
    {'origin': [0.005, 0.0, 0.09], 'radius': 0.068},
    {'origin': [0.005, 0.0, 0.15], 'radius': 0.068},
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for idx, fname in enumerate(ARM_LINKS):
        mesh = trimesh.load(WRS_MESHES / fname, force='mesh')
        centers, radii = spheres_for_mesh(mesh, pitch=0.015, max_k=24,
                                          r_target=0.045)
        cov = coverage(mesh, centers, radii)
        assert cov >= 0.97, f'{fname}: coverage {cov:.3f} < 0.97'
        rec = [{'name': f'link{idx}',
                'spheres': [{'origin': c.tolist(), 'radius': float(r)}
                            for c, r in zip(centers, radii)]}]
        (OUT_DIR / f'link{idx}-spheres.json').write_text(
            json.dumps(rec, indent=1))
        total += len(centers)
        ext = mesh.bounds[1] - mesh.bounds[0]
        print(f'link{idx} {fname:<14s} spheres {len(centers):>2d}  '
              f'coverage {cov:.3f}  bbox {ext.round(3)}  '
              f'r [{radii.min():.3f}, {radii.max():.3f}]')

    # gripper body + finger sweep -> link 7
    mesh = trimesh.load(QLING_MESHES / 'base_v3.stl', force='mesh')
    centers, radii = spheres_for_mesh(mesh, pitch=0.012, max_k=16,
                                      r_target=0.04)
    cov = coverage(mesh, centers, radii)
    assert cov >= 0.97, f'base_v3: coverage {cov:.3f} < 0.97'
    spheres = ([{'origin': c.tolist(), 'radius': float(r)}
                for c, r in zip(centers, radii)]
               + FINGER_SWEEP_SPHERES)
    rec = [{'name': 'link7', 'spheres': spheres}]
    (OUT_DIR / 'link7-spheres.json').write_text(json.dumps(rec, indent=1))
    total += len(spheres)
    print(f'link7 gripper        spheres {len(spheres):>2d}  '
          f'coverage {cov:.3f} (body) + finger sweep')
    print(f'total spheres: {total}  ->  {OUT_DIR}')


if __name__ == '__main__':
    main()
