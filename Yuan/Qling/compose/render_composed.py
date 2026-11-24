"""Stills of the composed-constraint episode (compose.demo_composed) for the motivation figure: a pad wipes around a pipe
that stands on a dome, with its face on the dome (three points on a sphere) and one edge against the pipe (two points on a cylinder).

    python compose/render_composed.py compose/runs/demo_composed.npz out.png <view> [frame fraction]
views: main (arm, dome, pipe, travelled path, the pad at other instants), sphere / cyl (close-ups of the two groups of basic constraints),
       video (out is an mp4: the whole episode from the camera direction of `main`, real time x 0.5)
"""
import builtins, os, subprocess, sys, tempfile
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
PED = 0.46
BLUE, ORANGE, RED, PAD = (0.56, 0.71, 0.90), (0.93, 0.62, 0.25), (0.85, 0.12, 0.12), (0.30, 0.22, 0.16)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def main():
    npz, out, view = sys.argv[1], sys.argv[2], sys.argv[3]
    frac = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6
    d = np.load(npz, allow_pickle=True)
    qs = torch.tensor(d['q'], dtype=torch.float32); T = qs.shape[0]; t = int(round(frac * (T - 1)))
    r_tool, s_pt, s_dir, s_rad, tcp = d['r_tool'], d['s_pt'], d['s_dir'], d['s_rad'], float(d['tcp_offset'])
    kin = BatchedChainKinematics('xarm7', dtype=torch.float32, tcp_offset=0.0)
    tfs = kin.link_transforms(qs).numpy()
    tool_T = tfs[:, 7].copy(); tool_T[:, :3, 3] += tcp * tfs[:, 7, :3, 2]
    pts = np.stack([tool_T[:, :3, 3] + tool_T[:, :3, :3] @ r for r in r_tool], 1)       # (T,5,3): corners 0, 1 on the cylinder; 2, 3, 4 on the sphere
    c_s, rho = s_pt[2], float(s_rad[2]); c_c, ax, rp = s_pt[0], unit(s_dir[0]), float(s_rad[0])
    h = float(np.abs(r_tool).max()); r_pipe = np.sqrt(rp ** 2 - h ** 2) - 0.003
    # three points of a flat pad on the sphere of radius rho <=> the pad is tangent to the concentric sphere of radius r_dome (drawn) at its point `touch`
    r_dome = np.sqrt(rho ** 2 - (1.25 * h) ** 2)
    touch = tool_T[:, :3, 3] + tool_T[:, :3, :3] @ np.array([0.0, -0.25 * h, 0.0]) - 0.005 * tool_T[:, :3, 2]     # lifted 5 mm for drawing
    out_dir = -ax if (tool_T[0, :3, 3] - c_s) @ ax < 0 else ax                           # pipe axis pointing out of the dome
    top = c_c + ((tool_T[0, :3, 3] - c_c) @ out_dir) * out_dir                           # axis point at the height of the pad
    p_t, R_t = tool_T[t, :3, 3], tool_T[t, :3, :3]
    video = view == 'video'; view = 'main' if video else view
    if view == 'main':
        cdir = np.array([float(v) for v in sys.argv[5].split(',')]) if len(sys.argv) > 5 else np.array([0.35, -1.0, 0.75])
        look = top + np.array([-0.20, 0.0, -0.02]); cam = look + 1.25 * cdir
    else:       # close-ups look at the pad
        rad = unit(p_t - top - ((p_t - top) @ out_dir) * out_dir)
        look = p_t - 0.05 * rad if view == 'cyl' else p_t.copy(); cam = look + 0.5 * unit(rad * 0.55 + out_dir * 1.0 + np.cross(out_dir, rad) * 0.3)
    base = ovw.World(cam_pos=tuple(cam), cam_lookat_pos=tuple(look), win_size=(1280, 960) if video else (1600, 1200))
    builtins.base = base; scene = base.scene
    if view == 'main':
        ossop.box(pos=(0.0, 0.0, -PED - 0.02), half_extents=(2.5, 2.5, 0.02), rgb=(0.90, 0.89, 0.86)).attach_to(scene)
        ossop.box(pos=(0.0, 0.0, -PED / 2), half_extents=(0.16, 0.16, PED / 2), rgb=(0.35, 0.36, 0.34)).attach_to(scene)
    if view in ('main', 'sphere'):
        ossop.sphere(pos=tuple(c_s), radius=r_dome - 0.001, segments=96, rgb=BLUE).attach_to(scene)
    if view in ('main', 'cyl'):
        ossop.cylinder(spos=tuple(top - 0.30 * out_dir), epos=tuple(top + (float(d['pipe_h']) if 'pipe_h' in d.files else 0.10) * out_dir), radius=r_pipe, segments=64, rgb=ORANGE).attach_to(scene)
    if view == 'main' and not video:      # travelled path of the pad centre, and the pad at other instants of the episode
        for i in range(0, t):
            ossop.cylinder(spos=tuple(touch[i]), epos=tuple(touch[i + 1]), radius=0.006, rgb=RED).attach_to(scene)
        for f in (0.0, 0.22, 1.0):
            j = int(round(f * (T - 1))); Rj = tool_T[j, :3, :3]
            g = ossop.box(pos=(0, 0, 0), half_extents=(h, h, 0.004), rgb=PAD, alpha=0.5); g.attach_to(scene)
            g.set_rotmat_pos(rotmat=Rj, pos=tool_T[j, :3, 3] - 0.004 * Rj[:, 2])
    links = []
    if view == 'main':
        for fname in LINKS:
            o = osso.SceneObject.from_file(os.path.join(XARM_MESHES, fname), rgb=(0.74, 0.74, 0.76)); o.attach_to(scene); links.append(o)
        gripper = Rtq2F85(); gripper.set_jaw_width(0.03); gripper.attach_to(scene)
    pad = ossop.box(pos=(0, 0, 0), half_extents=(h, h, 0.004), rgb=PAD); pad.attach_to(scene)

    def pose(j):
        for i, o in enumerate(links):
            o.set_rotmat_pos(rotmat=tfs[j, i, :3, :3], pos=tfs[j, i, :3, 3])
        if links:
            gripper.set_rotmat_pos(rotmat=tfs[j, 7, :3, :3], pos=tfs[j, 7, :3, 3])
        pad.set_rotmat_pos(rotmat=tool_T[j, :3, :3], pos=tool_T[j, :3, 3] - 0.004 * tool_T[j, :3, 2])

    def draw():
        base.camera.pos = np.asarray(cam, np.float32); base.camera.look_at = np.asarray(look, np.float32)
        base.switch_to(); base.dispatch_events(); base.on_draw(); base.flip()

    if video:
        frames = tempfile.mkdtemp(prefix='composed_frames_', dir=os.path.dirname(os.path.abspath(out))); n_out = 0
        for j in [0] * 10 + list(range(T)) + [T - 1] * 15:
            pose(j)
            if 0 < j and 10 <= n_out < 10 + T and np.linalg.norm(touch[j] - touch[j - 1]) > 1e-5:
                ossop.cylinder(spos=tuple(touch[j - 1]), epos=tuple(touch[j]), radius=0.006, rgb=RED).attach_to(scene)
            draw(); draw()
            pyglet.image.get_buffer_manager().get_color_buffer().save(os.path.join(frames, f'f_{n_out:04d}.png')); n_out += 1
        base.close()
        subprocess.run(['ffmpeg', '-y', '-framerate', '10', '-i', os.path.join(frames, 'f_%04d.png'), '-vf', 'fps=30', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', out],
                       check=True, capture_output=True)
        print(f'wrote {out} ({n_out} frames, frames kept in {frames})'); return
    pose(t)
    for k in dict(main=(), sphere=(2, 3, 4), cyl=(0, 1))[view]:
        ossop.sphere(pos=tuple(pts[t, k] - 0.010 * R_t[:, 2]), radius=0.009, segments=24, rgb=RED).attach_to(scene)
    for _ in range(3):
        draw()
    pyglet.image.get_buffer_manager().get_color_buffer().save(out)
    base.close(); print('wrote', out)


if __name__ == '__main__':
    main()
