"""Render a recorded compose episode (compose.record): floor, pedestal, the
xArm7 + 2F-85 holding a brush (two red tool points), the target set (plane
patch or line), the progress arrow, and the trail of the tool points.

    python compose/render.py compose/runs/demo_brush_plane.npz out.mp4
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


def main():
    npz, out_mp4 = sys.argv[1], sys.argv[2]
    d = np.load(npz, allow_pickle=True)
    qs = torch.tensor(d['q'], dtype=torch.float32); T = qs.shape[0]
    r_tool, p_act, eq_type = d['r_tool'], d['p_act'], d['eq_type']
    s_pt, s_dir, prog_dir, tcp = d['s_pt'], d['s_dir'], d['prog_dir'], float(d['tcp_offset'])
    kin = BatchedChainKinematics('xarm7', dtype=torch.float32, tcp_offset=0.0)
    tfs = kin.link_transforms(qs).numpy()
    tool_T = tfs[:, 7].copy(); tool_T[:, :3, 3] += tcp * tfs[:, 7, :3, 2]
    pts = np.stack([tool_T[:, :3, 3] + tool_T[:, :3, :3] @ r for r in r_tool], 1)       # (T,MAXP,3)
    act = np.where(p_act)[0]
    centroid = pts[:, act[0]].mean(0)
    cs = float(d['cam_scale']) if 'cam_scale' in d.files else 1.0
    if 'path_pts' in d.files:
        centroid = 0.5 * (d['path_pts'].min(0) + d['path_pts'].max(0))
    cdir = np.asarray(d['cam_dir'], float) if 'cam_dir' in d.files else np.array([0.9, -1.1, 0.55])
    cam = tuple(centroid + cs * cdir); look = tuple(centroid - np.array([0, 0, 0.03]))
    base = ovw.World(cam_pos=cam, cam_lookat_pos=look, win_size=(1280, 720))
    builtins.base = base; scene = base.scene
    ossop.box(pos=(0.0, 0.0, -PED - 0.02), half_extents=(2.5, 2.5, 0.02), rgb=(0.86, 0.85, 0.82)).attach_to(scene)
    ossop.box(pos=(0.0, 0.0, -PED / 2), half_extents=(0.16, 0.16, PED / 2), rgb=(0.35, 0.36, 0.34)).attach_to(scene)
    # target sets: every distinct (set type, reference point, direction) among the active points
    k0 = act[0]
    drawn = []
    s_rad = d['s_rad'] if 's_rad' in d.files else np.zeros(len(act))
    for k in act:
        if eq_type[k] == 1:      # a plane is identified by its normal and offset, not by the point it was placed through
            nk = s_dir[k] / (np.linalg.norm(s_dir[k]) + 1e-12); sg = 1.0 if nk[np.argmax(np.abs(nk))] > 0 else -1.0
            key = (1, tuple(np.round(sg * nk, 3)), round(float(sg * nk @ s_pt[k]), 3))
        else:
            key = (int(eq_type[k]), tuple(np.round(s_pt[k], 3)), tuple(np.round(np.abs(s_dir[k]), 3)))
        if key in drawn:
            continue
        drawn.append(key)
        if eq_type[k] == 1:      # plane patch (alternate tints for several planes)
            tint = [(0.55, 0.70, 0.90), (0.90, 0.75, 0.45), (0.60, 0.85, 0.60)][len(drawn) % 3]
            ossop.plane(pos=tuple(s_pt[k]), normal=tuple(s_dir[k]), size=(0.6, 0.6), thickness=0.002, rgb=tint, alpha=0.3).attach_to(scene)
        elif eq_type[k] == 2:    # line
            ossop.cylinder(spos=tuple(s_pt[k] - 0.7 * s_dir[k]), epos=tuple(s_pt[k] + 0.7 * s_dir[k]), radius=0.004, rgb=(0.15, 0.35, 0.85)).attach_to(scene)
        elif eq_type[k] == 3:    # sphere
            ossop.sphere(pos=tuple(s_pt[k]), radius=float(s_rad[k]), segments=32, rgb=(0.55, 0.70, 0.90), alpha=0.25).attach_to(scene)
        elif eq_type[k] == 4:    # cylinder
            ossop.cylinder(spos=tuple(s_pt[k] - 0.5 * s_dir[k]), epos=tuple(s_pt[k] + 0.5 * s_dir[k]), radius=float(s_rad[k]), rgb=(0.55, 0.70, 0.90), alpha=0.25).attach_to(scene)
    # a path (long-path tasks): polyline every 2 cm, cone axes every 20 cm
    if 'path_pts' in d.files:
        P = d['path_pts']; Nn = d['path_nrm']
        for i in range(0, len(P) - 2, 2):
            ossop.cylinder(spos=tuple(P[i]), epos=tuple(P[min(i + 2, len(P) - 1)]), radius=0.003, rgb=(0.15, 0.35, 0.85)).attach_to(scene)
        for i in range(0, len(P), 20):
            ossop.arrow(spos=tuple(P[i]), epos=tuple(P[i] - 0.06 * Nn[i]), shaft_radius=0.0015, head_radius=0.005, head_length=0.01, rgb=(0.3, 0.5, 0.95)).attach_to(scene)
    # obstacles
    sph_objs = []
    if 'sph_act' in d.files:
        sph_traj = d['sph_c'] if d['sph_c'].ndim == 3 else d['sph_c'][None].repeat(T, 0)      # (T,M,3)
        for k, (rr, aa) in enumerate(zip(d['sph_r'], d['sph_act'])):
            if aa:
                o = ossop.sphere(pos=tuple(sph_traj[0, k]), radius=float(rr), segments=24, rgb=(0.85, 0.55, 0.20), alpha=0.9)
                o.attach_to(scene); sph_objs.append((o, k))
    # inequality channels: cone axis (arrow at the start tip), wall (patch), band (two rails), ball (translucent sphere)
    if 'ch_act' in d.files:
        ca, cc, cr, cact = d['ch_a'], d['ch_c'], d['ch_r'], d['ch_act']
        CH_CONE, CH_ROLL, CH_WALL, CH_BANDP, CH_BANDM, CH_BALL = 0, 1, 5, 6, 7, 8
        for k in (CH_CONE, CH_ROLL):
            if cact[k]:
                ax = -cc[k] if k == CH_CONE else cc[k]
                ossop.arrow(spos=tuple(pts[0, k0]), epos=tuple(pts[0, k0] + 0.18 * ax), shaft_radius=0.003, head_radius=0.008, head_length=0.016, rgb=(0.3, 0.5, 0.95)).attach_to(scene)
        if cact[CH_WALL]:
            ossop.plane(pos=tuple(cc[CH_WALL]), normal=tuple(ca[CH_WALL]), size=(0.7, 0.7), thickness=0.003, rgb=(0.80, 0.35, 0.30), alpha=0.35).attach_to(scene)
        if cact[CH_BANDP]:
            e = ca[CH_BANDP]; r = float(cr[CH_BANDP]); tdir = prog_dir / (np.linalg.norm(prog_dir) + 1e-9)
            for sg in (1.0, -1.0):
                c0 = cc[CH_BANDP] + sg * r * e
                ossop.cylinder(spos=tuple(c0 - 0.1 * tdir), epos=tuple(c0 + 0.55 * tdir), radius=0.003, rgb=(0.55, 0.25, 0.75)).attach_to(scene)
        if cact[CH_BALL]:
            ossop.sphere(pos=tuple(cc[CH_BALL]), radius=float(cr[CH_BALL]), segments=32, rgb=(0.55, 0.25, 0.75), alpha=0.18).attach_to(scene)
    # progress arrow from the start
    ossop.arrow(spos=tuple(pts[0, k0]), epos=tuple(pts[0, k0] + 0.25 * prog_dir), shaft_radius=0.004, head_radius=0.01, head_length=0.02, rgb=(0.15, 0.65, 0.25)).attach_to(scene)
    links = []
    for fname in LINKS:
        o = osso.SceneObject.from_file(os.path.join(XARM_MESHES, fname), rgb=(0.72, 0.72, 0.74)); o.attach_to(scene); links.append(o)
    gripper = Rtq2F85(); gripper.set_jaw_width(0.03); gripper.attach_to(scene)
    half_edge = float(np.abs(r_tool[act]).max()) if len(act) > 1 else 0.012
    if len(act) >= 3:      # a plate held by the gripper: three points on its face
        brush = ossop.box(pos=(0, 0, 0), half_extents=(half_edge * 1.1, half_edge * 1.1, 0.004), rgb=(0.45, 0.30, 0.18))
    else:
        brush = ossop.box(pos=(0, 0, 0), half_extents=(max(half_edge, 0.012), 0.012, 0.006), rgb=(0.45, 0.30, 0.18))
    brush.attach_to(scene)
    dots = [ossop.sphere(pos=(0, 0, 0), radius=0.009, rgb=(0.85, 0.15, 0.15)) for _ in act]
    for s in dots:
        s.attach_to(scene)
    frames_dir = tempfile.mkdtemp(prefix='compose_frames_')
    hold = [0] * 10 + list(range(T)) + [T - 1] * 20
    n_out = 0; last_trail = -99
    for t in hold:
        Tl = tfs[t]
        for i, o in enumerate(links):
            o.set_rotmat_pos(rotmat=Tl[i, :3, :3], pos=Tl[i, :3, 3])
        gripper.set_rotmat_pos(rotmat=Tl[7, :3, :3], pos=Tl[7, :3, 3])
        brush.set_rotmat_pos(rotmat=tool_T[t, :3, :3], pos=tool_T[t, :3, 3])
        for o, k in sph_objs:
            o.set_rotmat_pos(rotmat=np.eye(3), pos=sph_traj[min(t, len(sph_traj) - 1), k])
        for s, k in zip(dots, act):
            s.set_rotmat_pos(rotmat=np.eye(3), pos=pts[t, k])
        if t - last_trail >= 4 and n_out >= 10:
            for k in act:
                ossop.sphere(pos=tuple(pts[t, k]), radius=0.006, rgb=(0.95, 0.25, 0.25)).attach_to(scene)
            last_trail = t
        base.camera.pos = np.asarray(cam, np.float32); base.camera.look_at = np.asarray(look, np.float32)   # pin the camera (mouse events may move it)
        base.switch_to(); base.dispatch_events(); base.on_draw(); base.flip()
        pyglet.image.get_buffer_manager().get_color_buffer().save(os.path.join(frames_dir, f'f_{n_out:04d}.png'))
        n_out += 1
    base.close()
    subprocess.run(['ffmpeg', '-y', '-framerate', '20', '-i', os.path.join(frames_dir, 'f_%04d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', out_mp4], check=True, capture_output=True)
    print(f'wrote {out_mp4} ({n_out} frames)')


if __name__ == '__main__':
    main()
