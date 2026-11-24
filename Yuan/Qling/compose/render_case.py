"""Stills of a recorded case (compose/record_case.py) for the failure figures: the white xArm7 with its tool at chosen frames,
the geometric sets of the task, the path of the first tool point so far (orange) and, at the last frame of an episode that
ended at a joint limit, the link moved by that joint in red.  No floor; headless (run with DISPLAY unset).
    python compose/render_case.py case.npz out_prefix "<camera direction x,y,z>" <camera distance> <frame fractions a,b,..> [width px] [look-at x,y,z]
writes out_prefix_<k>.png for the k-th fraction, and prints the centre used so that a second case can share the camera.
"""
import builtins, os, subprocess, sys
sys.path.insert(0, '/home/lqin/one')
import numpy as np                                    # noqa: E402
import pyglet                                         # noqa: E402
import torch                                          # noqa: E402
from one import osso, ossop, ovw                      # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from drag.ijrr_root import add_ijrr_path, IJRR_ROOT   # noqa: E402
add_ijrr_path()
from Yuan.IJRR.kinematics.batched_chain_kin import BatchedChainKinematics  # noqa: E402

XARM_MESHES = os.path.join(IJRR_ROOT, 'one/robots/manipulators/xarm/xarm7/meshes')
LINKS = ['link_base.stl'] + [f'link{i}.stl' for i in range(1, 8)]
PED = 0.46
ARM, RED, DARK, SETC, PATH = (0.95, 0.95, 0.95), (0.86, 0.14, 0.14), (0.20, 0.20, 0.22), (0.62, 0.70, 0.76), (0.95, 0.45, 0.10)


def main():
    npz, out = sys.argv[1], sys.argv[2]
    cdir = np.array([float(v) for v in sys.argv[3].split(',')]); dist = float(sys.argv[4])
    fracs = [float(v) for v in sys.argv[5].split(',')]
    width = int(sys.argv[6]) if len(sys.argv) > 6 else 1600
    k0 = int(os.environ.get('RENDER_CASE_K', 0))
    if len(fracs) > 1:          # one process per still: a second window in one process does not draw correctly
        for k, f in enumerate(fracs):
            subprocess.run([sys.executable, sys.argv[0], npz, out, sys.argv[3], sys.argv[4], str(f), str(width)] + sys.argv[7:8], env=dict(os.environ, RENDER_CASE_K=str(k)), check=True)
        return
    d = np.load(npz, allow_pickle=True)
    qs = torch.tensor(d['q'], dtype=torch.float32); T = qs.shape[0]; tcp = float(d['tcp_offset'])
    r_tool, p_act, eq_type, s_pt, s_dir, s_rad = d['r_tool'], d['p_act'], d['eq_type'], d['s_pt'], d['s_dir'], d['s_rad']
    kin = BatchedChainKinematics('xarm7', dtype=torch.float32, tcp_offset=0.0)
    tfs = kin.link_transforms(qs).numpy(); Rt = tfs[:, 7, :3, :3]; flange = tfs[:, 7, :3, 3]; tip = flange + tcp * Rt[:, :, 2]
    act = np.where(p_act)[0]; pts = np.stack([tip + Rt @ r for r in r_tool], 1)               # (T,MAXP,3)
    x0 = pts[:, act[0]]
    look = np.array([float(v) for v in sys.argv[7].split(',')]) if len(sys.argv) > 7 else 0.5 * (x0[0] + x0[0] + float(d['L0']) * d['prog_dir']) * 0.6 + 0.4 * np.array([0.0, 0.0, 0.25])
    cam = look + dist * cdir / np.linalg.norm(cdir)
    print('look-at', ','.join(f'{v:.3f}' for v in look))
    jl = str(d['outcome']) == 'joint limit'; j_lim = int(np.abs(d['qn'][-1]).argmax())      # 0-based joint at its limit
    for k, f in ((k0, fracs[0]),):
        t = int(round(f * (T - 1)))
        base = ovw.World(cam_pos=tuple(cam), cam_lookat_pos=tuple(look), win_size=(width, width * 3 // 4)); builtins.base = base; scene = base.scene
        ossop.box(pos=(0.0, 0.0, -PED / 2), half_extents=(0.16, 0.16, PED / 2), rgb=(0.35, 0.36, 0.34)).attach_to(scene)
        drawn = []
        for a in act:               # the sets, each once
            key = (int(eq_type[a]), tuple(np.round(s_pt[a], 3)), tuple(np.round(np.abs(s_dir[a]), 3)))
            if eq_type[a] == 1:
                nk = s_dir[a] / np.linalg.norm(s_dir[a]); sg = 1.0 if nk[np.argmax(np.abs(nk))] > 0 else -1.0
                key = (1, tuple(np.round(sg * nk, 3)), round(float(sg * nk @ s_pt[a]), 3))
            if key in drawn:
                continue
            drawn.append(key)
            if eq_type[a] == 1:
                c = x0[0] + 0.5 * float(d['L0']) * d['prog_dir']; c = c - ((c - s_pt[a]) @ nk) * nk
                ossop.plane(pos=tuple(c), normal=tuple(s_dir[a]), size=(float(d['L0']) + 0.35, 0.45), thickness=0.002, rgb=SETC, alpha=0.35).attach_to(scene)
            elif eq_type[a] == 2:
                ossop.cylinder(spos=tuple(s_pt[a] - 0.15 * s_dir[a]), epos=tuple(s_pt[a] + (float(d['L0']) + 0.15) * s_dir[a] * np.sign(s_dir[a] @ d['prog_dir'])), radius=0.004, rgb=DARK).attach_to(scene)
            elif eq_type[a] == 3:
                ossop.sphere(pos=tuple(s_pt[a]), radius=float(s_rad[a]), segments=48, rgb=SETC, alpha=0.30).attach_to(scene)
            elif eq_type[a] == 4:
                ossop.cylinder(spos=tuple(s_pt[a] - 0.45 * s_dir[a]), epos=tuple(s_pt[a] + 0.45 * s_dir[a]), radius=float(s_rad[a]), segments=64, rgb=SETC, alpha=0.30).attach_to(scene)
        for j in range(1, t + 1):   # path of the first tool point so far
            if np.linalg.norm(x0[j] - x0[j - 1]) > 1e-5:
                ossop.cylinder(spos=tuple(x0[j - 1]), epos=tuple(x0[j]), radius=0.006, rgb=PATH).attach_to(scene)
        goal = x0[0] + float(d['L0']) * d['prog_dir']
        if int(d['prog_type']) == 0:        # goal of a straight task: a small ring-like marker
            ossop.sphere(pos=tuple(goal), radius=0.012, rgb=(0.15, 0.60, 0.25)).attach_to(scene)
        for i, fname in enumerate(LINKS):
            red = jl and t == T - 1 and i == j_lim + 1
            o = osso.SceneObject.from_file(os.path.join(XARM_MESHES, fname), rgb=RED if red else ARM); o.attach_to(scene)
            o.set_rotmat_pos(rotmat=tfs[t, i, :3, :3], pos=tfs[t, i, :3, 3])
        ossop.cylinder(spos=tuple(flange[t]), epos=tuple(tip[t]), radius=0.009, segments=24, rgb=DARK).attach_to(scene)
        if len(act) >= 2:           # brush edge or plate: a slab through the tool points
            half = float(np.abs(r_tool[act]).max())
            slab = ossop.box(pos=(0, 0, 0), half_extents=(half * 1.05, half * 1.05 if len(act) >= 3 else 0.010, 0.005), rgb=(0.55, 0.57, 0.60)); slab.attach_to(scene)
            ax_edge = r_tool[act[1]] - r_tool[act[0]]; ax_edge = ax_edge / np.linalg.norm(ax_edge); ez = np.array([0.0, 0.0, 1.0])
            Rl = np.stack([ax_edge, np.cross(ez, ax_edge), ez], 1)
            slab.set_rotmat_pos(rotmat=Rt[t] @ Rl, pos=tip[t])
        for a in act:
            ossop.sphere(pos=tuple(pts[t, a]), radius=0.011, segments=24, rgb=RED if not jl or t < T - 1 else DARK).attach_to(scene)
        for _ in range(3):
            base.camera.pos = np.asarray(cam, np.float32); base.camera.look_at = np.asarray(look, np.float32)
            base.switch_to(); base.dispatch_events(); base.on_draw(); base.flip()
        pyglet.image.get_buffer_manager().get_color_buffer().save(f'{out}_{k}.png'); base.close()
        print(f'wrote {out}_{k}.png (frame {t} of {T - 1})')


if __name__ == '__main__':
    main()
