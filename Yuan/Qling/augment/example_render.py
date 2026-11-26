"""Stills of the arm for the example of augment/example_fig.py (the framework's viewer, headless): for a request, the table
with the requested path, the arm at the start of the path and, lighter, at the middle and at the end.
    env -u DISPLAY <one env>/bin/python -m augment.example_render          # -> reports/figs/example_arm_<k>.png
Reads augment/runs/example_s_curve.npz (written by augment.example_fig).
"""
import builtins, os, sys
sys.path.insert(0, '/home/lqin/one')
import numpy as np
import pyglet
from one import osso, ossop, ovw
from augment import verify as V, scene as SC

HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, '..', 'reports', 'figs'); MESH = '/home/lqin/one/one/robots/manipulators/xarm/xarm7/meshes'
LINKS = ['link_base.stl'] + [f'link{i}.stl' for i in range(1, 8)]; TIP = np.asarray(SC.TOOLS['marker']['tip'])


def frames(q):
    Tl = V.fk(np.asarray(q, float)[None])[0]; return np.concatenate([np.eye(4)[None], Tl]) if Tl.shape[0] == 7 else Tl


def arm(scene, q, rgb, alpha):
    Tl = frames(q)
    for i, fn in enumerate(LINKS):
        o = osso.SceneObject.from_file(os.path.join(MESH, fn), rgb=rgb, alpha=alpha); o.attach_to(scene); o.set_rotmat_pos(rotmat=Tl[i, :3, :3], pos=Tl[i, :3, 3])
    f = Tl[7]; a = f[:3, 3]; b = a + f[:3, :3] @ TIP; ossop.cylinder(spos=tuple(a), epos=tuple(a + 0.75 * (b - a)), radius=0.011, segments=16, rgb=(0.15, 0.15, 0.16), alpha=alpha).attach_to(scene)
    ossop.cylinder(spos=tuple(a + 0.75 * (b - a)), epos=tuple(b), radius=0.004, segments=12, rgb=(0.1, 0.25, 0.7), alpha=alpha).attach_to(scene)


def still(P, Q, out, cam=(1.18, -0.92, 0.86), look=(0.34, 0.03, 0.08)):
    base = ovw.World(cam_pos=cam, cam_lookat_pos=look, win_size=(1280, 960)); builtins.base = base; scene = base.scene
    ossop.box(pos=(0.36, 0.0, -0.012), half_extents=(0.62, 0.70, 0.012), rgb=(0.93, 0.92, 0.89)).attach_to(scene)
    step = max(1, len(P) // 400)
    for i in range(0, len(P) - step, step):
        ossop.cylinder(spos=(P[i, 0], P[i, 1], 0.0015), epos=(P[i + step, 0], P[i + step, 1], 0.0015), radius=0.004, segments=8, rgb=(0.16, 0.47, 0.84)).attach_to(scene)
    ossop.sphere(pos=(P[0, 0], P[0, 1], 0.004), radius=0.011, segments=16, rgb=(0.16, 0.47, 0.84)).attach_to(scene)
    n = len(Q); arm(scene, Q[n // 2], (0.78, 0.80, 0.84), 0.45); arm(scene, Q[-1], (0.78, 0.80, 0.84), 0.45); arm(scene, Q[0], (0.66, 0.66, 0.70), 1.0)
    for _ in range(3):
        base.camera.pos = np.asarray(cam, np.float32); base.camera.look_at = np.asarray(look, np.float32); base.switch_to(); base.dispatch_events(); base.on_draw(); base.flip()
    pyglet.image.get_buffer_manager().get_color_buffer().save(out); base.close()


if __name__ == '__main__':
    z = np.load(os.path.join(HERE, 'runs', 'example_s_curve.npz'), allow_pickle=True); k = int(sys.argv[1]); os.makedirs(FIG, exist_ok=True)
    still(z[f'P{k}'], z[f'Q{k}'], os.path.join(FIG, f'example_arm_{k}.png')); print('wrote', k, str(z['names'][k]), 'path points', len(z[f'P{k}']), 'configurations', len(z[f'Q{k}']))
