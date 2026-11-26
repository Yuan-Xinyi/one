"""Illustration of the three-dimensional supplement: one development S-curve at scale 4 on three of the twelve planes (height
0.25 m in front of the base; tilt 0, 15 and 30 deg), solved by the table pipeline of augment/frames.py.
    python -m augment.frames_example                                                   # -> augment/runs/frames/example.npz
    env -u DISPLAY /home/lqin/miniconda3/envs/one/bin/python -m augment.frames_example render <k>   # -> reports/figs/frames_arm_<k>.png
    python -m augment.frames_example compose                                           # -> reports/figs/frames_arm.png
The board drawn in the stills is there for the eye only: the collision world of this supplement holds the table and the arm.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, '..', 'reports', 'figs'); NPZ = os.path.join(HERE, 'runs', 'frames', 'example.npz'); KF = (2, 6, 10)


def compute():
    from . import frames as FR
    out = {}
    for k, kf in enumerate(KF):
        r = FR.FRequest('s_curve', 0, 4.0, kf, split='dev'); o = FR.solve(r, 8); fr = FR.frames()[kf]; print(kf, o['verdict'], o['attempts'], 'tilt used %.1f deg' % (o['stats']['max_cone_deg'] if o['valid'] else float('nan')))
        out[f'P{k}'] = r.at(o['path'][0])[0]; out[f'Q{k}'] = o['path'][1]; out[f'o{k}'] = fr['o']; out[f'R{k}'] = np.stack([fr['e1'], fr['e2'], fr['n']], 1); out[f'tilt{k}'] = fr['tilt']
    np.savez_compressed(NPZ, **out)


def render(k):
    import builtins
    sys.path.insert(0, '/home/lqin/one')
    import pyglet
    from one import ossop, ovw
    from . import example_render as ER
    z = np.load(NPZ); P, Q, o, R = z[f'P{k}'], z[f'Q{k}'], z[f'o{k}'], z[f'R{k}']; n = R[:, 2]; cam, look = (1.25, -1.0, 0.95), (0.33, 0.02, 0.2)
    base = ovw.World(cam_pos=cam, cam_lookat_pos=look, win_size=(1280, 960)); builtins.base = base; scene = base.scene
    ossop.box(pos=(0.36, 0.0, -0.012), half_extents=(0.62, 0.70, 0.012), rgb=(0.93, 0.92, 0.89)).attach_to(scene)
    b = ossop.box(pos=(0.0, 0.0, 0.0), half_extents=(0.16, 0.17, 0.003), rgb=(0.99, 0.99, 0.97)); b.attach_to(scene); b.set_rotmat_pos(rotmat=R, pos=o - 0.004 * n)
    step = max(1, len(P) // 400)
    for i in range(0, len(P) - step, step):
        a, c = P[i] + 0.0015 * n, P[i + step] + 0.0015 * n; ossop.cylinder(spos=tuple(a), epos=tuple(c), radius=0.004, segments=8, rgb=(0.16, 0.47, 0.84)).attach_to(scene)
    ossop.sphere(pos=tuple(P[0] + 0.004 * n), radius=0.011, segments=16, rgb=(0.16, 0.47, 0.84)).attach_to(scene)
    m = len(Q); ER.arm(scene, Q[m // 2], (0.78, 0.80, 0.84), 0.45); ER.arm(scene, Q[-1], (0.78, 0.80, 0.84), 0.45); ER.arm(scene, Q[0], (0.66, 0.66, 0.70), 1.0)
    for _ in range(3):
        base.camera.pos = np.asarray(cam, np.float32); base.camera.look_at = np.asarray(look, np.float32); base.switch_to(); base.dispatch_events(); base.on_draw(); base.flip()
    pyglet.image.get_buffer_manager().get_color_buffer().save(os.path.join(FIG, f'frames_arm_{k}.png')); base.close(); print('wrote', k)


def compose():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    INK, INK2, SURF = '#1f1f1d', '#6b6b66', '#fcfcfb'; z = np.load(NPZ)
    for cand in ('Noto Sans CJK SC', 'Noto Sans CJK JP'):
        if any(x.name == cand for x in fm.fontManager.ttflist):
            plt.rcParams['font.family'] = cand; break
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.6), facecolor=SURF)
    for k, ax in enumerate(axes):
        im = plt.imread(f'{FIG}/frames_arm_{k}.png'); h, w = im.shape[:2]; ax.imshow(im[int(0.03 * h):int(0.90 * h), int(0.04 * w):int(0.96 * w)]); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"平面抬高 0.25 m，倾斜 {float(z[f'tilt{k}']):g}°", loc='left', fontsize=13, color=INK, fontweight='bold', pad=8)
    fig.suptitle('同一条 S 曲线（放大 4 倍）画在三个任务平面上（实心：起笔时；半透明：画到一半和画完时）。板子只是画出来示意，碰撞里没有它。', x=0.01, y=0.985, ha='left', fontsize=13, color=INK, fontweight='bold')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.01, wspace=0.03); fig.savefig(f'{FIG}/frames_arm.png', dpi=130, facecolor=SURF); print(f'{FIG}/frames_arm.png')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        compute()
    elif sys.argv[1] == 'render':
        render(int(sys.argv[2]))
    else:
        compose()
