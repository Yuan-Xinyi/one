"""Render of the arm for the overview figure, with the lab's off-screen capture (doc-maker/scripts/one_capture.py): the table, the
demonstrated pattern (black, 7 cm), one variant scaled by 8 (blue), the arm at the looked-up start (solid) and at the end of the
path (light).  Run from this folder, one process per image, without a display (nothing pops up):
    env -u DISPLAY LD_LIBRARY_PATH=<one env>/lib <one env>/bin/python render_overview.py [k]          # -> ../imgs/render_overview.png
The local `one` has no `visible=` argument of World yet; the window is never shown because the run is headless.
Reads ../imgs/fig_data.npz (python figdata.py).
"""
import builtins, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); QLING = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, '/home/lqin/one'); sys.path.insert(0, QLING); sys.path.insert(0, os.environ.get('SKILL_SCRIPTS', '/home/lqin/ext/wan_skills/doc-maker/scripts'))
import numpy as np
from one import osso, ossop, ovw
from one_capture import OffscreenCapture
import figstyle
from augment import verify as V, scene as SC

import one.viewer.camera as ovc


def _set(name):          # the near / far setters of the local `one` call a flag as if it were a method (TypeError); set the fields here, at run time only
    def f(self, v):
        setattr(self, name, v); self._proj_dirty = True
    return f


ovc.Camera.near = property(lambda self: self._near, _set('_near')); ovc.Camera.far = property(lambda self: self._far, _set('_far'))
MESH = '/home/lqin/one/one/robots/manipulators/xarm/xarm7/meshes'; LINKS = ['link_base.stl'] + [f'link{i}.stl' for i in range(1, 8)]; TIP = np.asarray(SC.TOOLS['marker']['tip'])
W_IN, H_IN = figstyle.size_in('half')[0], 3.70          # the render fills the upper part of a HALF figure


def frames(q):
    Tl = V.fk(np.asarray(q, float)[None])[0]; return np.concatenate([np.eye(4)[None], Tl]) if Tl.shape[0] == 7 else Tl


def arm(scene, q, rgb, alpha):
    Tl = frames(q); objs = []
    for i, fn in enumerate(LINKS):
        o = osso.SceneObject.from_file(os.path.join(MESH, fn), rgb=rgb, alpha=alpha); o.attach_to(scene); o.set_rotmat_pos(rotmat=Tl[i, :3, :3], pos=Tl[i, :3, 3]); objs.append(o)
    f = Tl[7]; a = f[:3, 3]; b = a + f[:3, :3] @ TIP
    for s, e, r, c in ((a, a + 0.75 * (b - a), 0.011, (0.15, 0.15, 0.16)), (a + 0.75 * (b - a), b, 0.004, (0.1, 0.25, 0.7))):
        o = ossop.cylinder(spos=tuple(s), epos=tuple(e), radius=r, segments=16, rgb=c, alpha=alpha); o.attach_to(scene); objs.append(o)
    return objs


def line(scene, P, rgb, radius, z=0.0015):
    step = max(1, len(P) // 400); objs = []
    for i in range(0, len(P) - step, step):
        o = ossop.cylinder(spos=(P[i, 0], P[i, 1], z), epos=(P[i + step, 0], P[i + step, 1], z), radius=radius, segments=8, rgb=rgb); o.attach_to(scene); objs.append(o)
    return objs


if __name__ == '__main__':
    z = np.load(os.path.join(HERE, '..', 'imgs', 'fig_data.npz'), allow_pickle=True); k = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    base = ovw.World(win_size=(1280, 720)); builtins.base = base; scene = base.scene
    ossop.box(pos=(0.36, 0.0, -0.012), half_extents=(0.62, 0.70, 0.012), rgb=(0.95, 0.94, 0.92)).attach_to(scene)
    P, Q, P0 = z[f'P{k}'], z[f'Q{k}'], z['P0']; tg = line(scene, P, (0.16, 0.47, 0.84), 0.0045); s = ossop.sphere(pos=(P[0, 0], P[0, 1], 0.004), radius=0.012, segments=16, rgb=(0.16, 0.47, 0.84)); s.attach_to(scene)
    tg += line(scene, P0, (0.08, 0.08, 0.09), 0.0055, z=0.003); tg += arm(scene, Q[-1], (0.86, 0.87, 0.90), 0.32); tg += arm(scene, Q[0], (0.80, 0.81, 0.84), 1.0)
    cap = OffscreenCapture(base, width=int(round(W_IN * figstyle.DPI)), height=int(round(H_IN * figstyle.DPI)))
    cap.frame(tg, view=(0.84, -0.95, 0.78), fill=0.94)          # the arm and the two paths fill the picture; the table is background
    print('wrote', cap.snapshot(os.path.join(HERE, '..', 'imgs', 'render_overview.png')), cap.width, cap.height)
