"""Still of the arm for Fig. 1 of the extended abstract (the framework's viewer, headless; one process per still):
the table, the demonstrated pattern (dark, 7 cm), one variant scaled by 8 (blue), the arm at the looked-up start (solid) and at
the end of the path (light).
    env -u DISPLAY PYTHONPATH=. LD_LIBRARY_PATH=<one env>/lib <one env>/bin/python -m paper_rss_aug.render_teaser <k> <out.png> [cam xyz look xyz]
Reads paper_rss_aug/figs/fig_data.npz (python -m paper_rss_aug.figdata).
"""
import builtins, os, sys
sys.path.insert(0, '/home/lqin/one')
import numpy as np
import pyglet
from one import osso, ossop, ovw
from augment import verify as V, scene as SC

HERE = os.path.dirname(os.path.abspath(__file__)); MESH = '/home/lqin/one/one/robots/manipulators/xarm/xarm7/meshes'
LINKS = ['link_base.stl'] + [f'link{i}.stl' for i in range(1, 8)]; TIP = np.asarray(SC.TOOLS['marker']['tip'])


def frames(q):
    Tl = V.fk(np.asarray(q, float)[None])[0]; return np.concatenate([np.eye(4)[None], Tl]) if Tl.shape[0] == 7 else Tl


def arm(scene, q, rgb, alpha):
    Tl = frames(q)
    for i, fn in enumerate(LINKS):
        o = osso.SceneObject.from_file(os.path.join(MESH, fn), rgb=rgb, alpha=alpha); o.attach_to(scene); o.set_rotmat_pos(rotmat=Tl[i, :3, :3], pos=Tl[i, :3, 3])
    f = Tl[7]; a = f[:3, 3]; b = a + f[:3, :3] @ TIP; ossop.cylinder(spos=tuple(a), epos=tuple(a + 0.75 * (b - a)), radius=0.011, segments=16, rgb=(0.15, 0.15, 0.16), alpha=alpha).attach_to(scene)
    ossop.cylinder(spos=tuple(a + 0.75 * (b - a)), epos=tuple(b), radius=0.004, segments=12, rgb=(0.1, 0.25, 0.7), alpha=alpha).attach_to(scene)


def line(scene, P, rgb, radius, z=0.0015):
    step = max(1, len(P) // 400)
    for i in range(0, len(P) - step, step):
        ossop.cylinder(spos=(P[i, 0], P[i, 1], z), epos=(P[i + step, 0], P[i + step, 1], z), radius=radius, segments=8, rgb=rgb).attach_to(scene)


if __name__ == '__main__':
    z = np.load(os.path.join(HERE, 'figs', 'fig_data.npz'), allow_pickle=True); k = int(sys.argv[1]); out = sys.argv[2]; v = [float(x) for x in sys.argv[3:9]] if len(sys.argv) >= 9 else [1.18, -0.92, 0.86, 0.34, 0.03, 0.08]
    cam, look = v[:3], v[3:]; base = ovw.World(cam_pos=cam, cam_lookat_pos=look, win_size=(1600, 1200)); builtins.base = base; scene = base.scene
    ossop.box(pos=(0.36, 0.0, -0.012), half_extents=(0.62, 0.70, 0.012), rgb=(0.95, 0.94, 0.92)).attach_to(scene)
    P, Q, P0 = z[f'P{k}'], z[f'Q{k}'], z['P0']; line(scene, P, (0.16, 0.47, 0.84), 0.0045); ossop.sphere(pos=(P[0, 0], P[0, 1], 0.004), radius=0.012, segments=16, rgb=(0.16, 0.47, 0.84)).attach_to(scene)
    if k != 0:
        line(scene, P0, (0.08, 0.08, 0.09), 0.0055, z=0.003)
    arm(scene, Q[-1], (0.86, 0.87, 0.90), 0.32); arm(scene, Q[0], (0.80, 0.81, 0.84), 1.0)
    for _ in range(3):
        base.camera.pos = np.asarray(cam, np.float32); base.camera.look_at = np.asarray(look, np.float32); base.switch_to(); base.dispatch_events(); base.on_draw(); base.flip()
    pyglet.image.get_buffer_manager().get_color_buffer().save(out); base.close(); print('wrote', out)
