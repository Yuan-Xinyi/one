"""Stills and video of the saddle-seam episode (compose.demo_seam) for the motivation figure: a torch on the xArm7 follows
the seam of a branch pipe on a main pipe for one full turn.

    python compose/render_seam.py compose/runs/demo_seam.npz out.png <view> [frame fraction] [camera direction x,y,z] [camera distance] [ghost fractions a,b,..] [ghost alpha] [width in pixels]
views: main (arm, pipes, seam, welded part), tip / back (close-ups of the two groups of basic constraints),
       video (out is an mp4: the whole episode from the camera of `main`, real time x 0.5),
       pose (out is a json with the joint frame, the camera direction and the torch points of every frame)
"""
import builtins, json, os, subprocess, sys, tempfile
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
ARM = (0.95, 0.95, 0.95)                # white arm, to set it apart from the grey pipes
STEEL, STEEL2, BEAD, RED, DARK = (0.66, 0.69, 0.73), (0.74, 0.77, 0.80), (0.95, 0.45, 0.10), (0.85, 0.12, 0.12), (0.20, 0.20, 0.22)
SHELL_M, SHELL_B = (0.35, 0.55, 0.90), (0.35, 0.75, 0.45)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def main():
    npz, out, view = sys.argv[1], sys.argv[2], sys.argv[3]
    fracs = [float(v) for v in sys.argv[4].split(',')] if len(sys.argv) > 4 else [0.6]; frac = fracs[0]
    cdir = np.array([float(v) for v in sys.argv[5].split(',')]) if len(sys.argv) > 5 else np.array([0.8, -0.8, 0.7])
    dist = float(sys.argv[6]) if len(sys.argv) > 6 else 1.25
    ghosts = [float(v) for v in sys.argv[7].split(',')] if len(sys.argv) > 7 and sys.argv[7] else []
    galpha = float(sys.argv[8]) if len(sys.argv) > 8 else 0.28
    width = int(sys.argv[9]) if len(sys.argv) > 9 else 1600                # width of a still in pixels (4:3)
    d = np.load(npz, allow_pickle=True)
    qs = torch.tensor(d['q'], dtype=torch.float32); T = qs.shape[0]; t = int(round(frac * (T - 1)))
    s_pt, s_dir, s_rad, tcp = d['s_pt'], d['s_dir'], d['s_rad'], float(d['tcp_offset'])
    rm, rb, half, blen, lb = float(d['r_main']), float(d['r_branch']), float(d['main_half']), float(d['branch_len']), float(d['l_back'])
    kin = BatchedChainKinematics('xarm7', dtype=torch.float32, tcp_offset=0.0)
    tfs = kin.link_transforms(qs).numpy()
    flange = tfs[:, 7, :3, 3]; zt = tfs[:, 7, :3, 2]; tip = flange + tcp * zt; back = tip - lb * zt
    c0, a_m, a_b = s_pt[0], unit(s_dir[0]), unit(s_dir[1])                 # the branch pipe leaves the main pipe along +a_b (the side of the torch)
    a_y = np.cross(a_b, a_m)
    if view == 'pose':              # joint frame, camera direction and torch points of the given frames, for the schematic figures (no rendering)
        fr = list(range(T)); fracs = [j / (T - 1) for j in fr]        # every frame of the episode
        json.dump(dict(c0=c0.tolist(), a_m=a_m.tolist(), a_b=a_b.tolist(), cam_dir=cdir.tolist(), up=[0.0, 0.0, 1.0], fracs=fracs,
                       tip=[tip[j].tolist() for j in fr], back=[back[j].tolist() for j in fr], r_main=rm, r_branch=rb, main_half=half, branch_len=blen, l_back=lb),
                  open(out, 'w'), indent=1)
        print('wrote', out); return
    psi = np.linspace(0, 2 * np.pi, 361)
    seam = c0 + rb * np.cos(psi)[:, None] * a_m + rb * np.sin(psi)[:, None] * a_y + np.sqrt(rm ** 2 - (rb * np.sin(psi)) ** 2)[:, None] * a_b
    video = view == 'video'; view = 'main' if video else view
    if view == 'main':
        look = c0 + np.array([-0.30, 0.0, 0.10]); cam = look + dist * cdir
    else:
        look = tip[t] + 0.03 * a_b; cam = look + 1.05 * unit(cdir)          # the distance of the main view: the same perspective, cropped afterwards
    base = ovw.World(cam_pos=tuple(cam), cam_lookat_pos=tuple(look), win_size=(1280, 960) if video else (width, width * 3 // 4))
    builtins.base = base; scene = base.scene
    if view == 'main':
        ossop.box(pos=(0.0, 0.0, -PED / 2), half_extents=(0.16, 0.16, PED / 2), rgb=(0.35, 0.36, 0.34)).attach_to(scene)
        for sg in (-1.0, 1.0):      # two stands under the main pipe
            foot = c0 + sg * 0.26 * a_m; top_z = foot[2] - rm * 0.92; hz = 0.5 * (top_z + PED)
            ossop.box(pos=(foot[0], foot[1], -PED + hz), half_extents=(0.035, 0.035, hz), rgb=(0.45, 0.46, 0.44)).attach_to(scene)
    tint = view == 'tip'            # close-up of the tip constraints: the two pipe surfaces in the colours of their cylinders
    ossop.cylinder(spos=tuple(c0 - half * a_m), epos=tuple(c0 + half * a_m), radius=rm, segments=72, rgb=(0.62, 0.74, 0.93) if tint else STEEL).attach_to(scene)
    ossop.cylinder(spos=tuple(c0), epos=tuple(c0 + (rm + blen) * a_b), radius=rb, segments=72, rgb=(0.64, 0.86, 0.68) if tint else STEEL2).attach_to(scene)
    if view == 'back':              # the two enlarged coaxial cylinders of the second torch point
        ossop.cylinder(spos=tuple(c0 - 0.8 * half * a_m), epos=tuple(c0 + 0.8 * half * a_m), radius=float(s_rad[2]), segments=72, rgb=SHELL_M, alpha=0.28).attach_to(scene)
        ossop.cylinder(spos=tuple(c0), epos=tuple(c0 + (rm + blen) * a_b), radius=float(s_rad[3]), segments=72, rgb=SHELL_B, alpha=0.28).attach_to(scene)
    for i in range(0, 360, 3):      # the seam
        ossop.cylinder(spos=tuple(seam[i]), epos=tuple(seam[i + 3]), radius=0.0025, rgb=DARK).attach_to(scene)

    def bead(j):                    # welded part of the seam between two frames
        if np.linalg.norm(tip[j] - tip[j - 1]) > 1e-5:
            ossop.cylinder(spos=tuple(tip[j - 1]), epos=tuple(tip[j]), radius=0.006, rgb=BEAD).attach_to(scene)

    links = []
    if view == 'main':
        for fname in LINKS:
            o = osso.SceneObject.from_file(os.path.join(XARM_MESHES, fname), rgb=ARM); o.attach_to(scene); links.append(o)
    body = ossop.cylinder(spos=(0, 0, 0), epos=(0, 0, tcp - 0.035), radius=0.011, segments=24, rgb=DARK); body.attach_to(scene)
    nozzle = ossop.cylinder(spos=(0, 0, 0), epos=(0, 0, 0.035), radius=0.0045, segments=16, rgb=(0.72, 0.45, 0.20)); nozzle.attach_to(scene)

    def pose(j):
        for i, o in enumerate(links):
            o.set_rotmat_pos(rotmat=tfs[j, i, :3, :3], pos=tfs[j, i, :3, 3])
        body.set_rotmat_pos(rotmat=tfs[j, 7, :3, :3], pos=flange[j]); nozzle.set_rotmat_pos(rotmat=tfs[j, 7, :3, :3], pos=tip[j] - 0.035 * zt[j])

    def draw():
        base.camera.pos = np.asarray(cam, np.float32); base.camera.look_at = np.asarray(look, np.float32)
        base.switch_to(); base.dispatch_events(); base.on_draw(); base.flip()

    if video:
        frames = tempfile.mkdtemp(prefix='seam_frames_', dir=os.path.dirname(os.path.abspath(out))); n_out = 0
        for j in [0] * 10 + list(range(T)) + [T - 1] * 20:
            pose(j)
            if 0 < j and 10 <= n_out < 10 + T:
                bead(j)
            draw(); draw()
            pyglet.image.get_buffer_manager().get_color_buffer().save(os.path.join(frames, f'f_{n_out:04d}.png')); n_out += 1
        base.close()
        subprocess.run(['ffmpeg', '-y', '-framerate', '10', '-i', os.path.join(frames, 'f_%04d.png'), '-vf', 'fps=30', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', out],
                       check=True, capture_output=True)
        print(f'wrote {out} ({n_out} frames, frames in {frames})'); return
    if view == 'main':
        for j in range(1, t + 1):
            bead(j)
        for f in ghosts:            # the whole arm with the torch at other instants of the episode, transparent
            j = int(round(f * (T - 1)))
            for i, fname in enumerate(LINKS):
                g = osso.SceneObject.from_file(os.path.join(XARM_MESHES, fname), rgb=ARM, alpha=galpha); g.attach_to(scene)
                g.set_rotmat_pos(rotmat=tfs[j, i, :3, :3], pos=tfs[j, i, :3, 3])
            ossop.cylinder(spos=tuple(flange[j]), epos=tuple(tip[j] - 0.035 * zt[j]), radius=0.011, segments=24, rgb=DARK, alpha=galpha + 0.1).attach_to(scene)
            ossop.cylinder(spos=tuple(tip[j] - 0.035 * zt[j]), epos=tuple(tip[j]), radius=0.0045, segments=16, rgb=(0.72, 0.45, 0.20), alpha=galpha + 0.1).attach_to(scene)
    pose(t)
    if view == 'tip':
        ossop.sphere(pos=tuple(tip[t] + 0.012 * unit(cam - tip[t])), radius=0.011, segments=24, rgb=RED).attach_to(scene)
    if view == 'back':
        ossop.sphere(pos=tuple(back[t] + 0.016 * unit(cam - back[t])), radius=0.011, segments=24, rgb=RED).attach_to(scene)
    for _ in range(3):
        draw()
    pyglet.image.get_buffer_manager().get_color_buffer().save(out)
    base.close(); print('wrote', out)


if __name__ == '__main__':
    main()
