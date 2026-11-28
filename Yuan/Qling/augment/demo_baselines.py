"""Demo video: the generators of Table I on the same augmentation requests, side by side (the framework's viewer, headless).
One test pattern of the first batch (round_rect 0), its source demonstration (7 cm) and two requests at the same centre
(0.55, 0) x reach: 14 cm and 42 cm.  Four generators per request, played at the same progress along the path:
  mg    official MimicGen: the executed joint path stored by the test run (runs/mg_official/e1_out_*.npz), nothing re-run;
  cp    CP-Gen's official per-step keypoint optimisation, re-run for the request (seeded per request, as in the test run);
  src   the demonstrated posture carried to the new start (Source-IK start of runs/e1/pool.npz) and the common stepper;
  tab   the proposed generator, first start (third version of the table pipeline, as in runs/e1).
Every path is judged by the common verifier; a panel stops where the verifier first fails.  Nothing here is a new test result:
`collect` checks that every verdict equals the stored one.
Constraint scenes (plate tool, experiment E7; transform 316 of E2: loops 1 at 46 cm):
  c3    the demonstration at C1 (point contact); official MimicGen and official CP-Gen carry its tool motion to the transformed
        path; the proposed generator takes the request at C3 (face contact).  The baselines' paths pass the verifier of C1 and
        fail the one of C3; their panels play to the end so that the tool's attitude can be seen;
  lv    the proposed generator on the same transform at C1, C2, C3 and C4.
    python -m augment.demo_baselines collect                                              # -> runs/demo/baselines.npz
    python -m augment.demo_baselines collect_c                                            # -> runs/demo/constraint.npz
    env -u DISPLAY <one env>/bin/python -m augment.demo_baselines render <scene> <method>   # -> runs/demo/frames/<scene>_<method>/   (scenes: src, s14, s42, c3, lv)
    python -m augment.demo_baselines compose                                              # -> reports/video/demo_baselines_zh.mp4
"""
import glob, json, math, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'runs', 'demo'); VID = os.path.join(HERE, '..', 'reports', 'video')
PATTERN = ('round_rect', 0); CENTRE = (0.55, 0.0); SCENES = (('s14', 2.0), ('s42', 6.0)); METHODS = ('mg', 'cp', 'src', 'tab')
FPS = 25; W, H = 960, 465; N_PLAY = dict(src=100, s14=200, s42=375, c3=375, lv=375); N_HEAD, N_TAIL = 25, 50          # frames: hold at the start, the path, hold at the end


def collect():
    os.environ['AUG_SET'] = 'e1'; os.environ['AUG_TABLE'] = 'radial'
    from . import task as T, scene as SC, verify as V, fast as F, fastver as FV, planepipe as PP, cpgen_kp as CK, sources as SRC, e1_stats as ES
    from .mg_official import judge as MJ
    os.makedirs(OUT, exist_ok=True); rq = ES.reqs(); L = SC.L_REACH; f = F.Fast(); fv = FV.FastVer(); body = V.Body('marker'); PP.RD.load(15.0); PP.SH.load(15.0, src='radial')
    src = SRC.load('test')[PATTERN]; pool = np.load(f'{ES.OUT}/pool.npz'); tr = np.load(f'{ES.OUT}/trial.npz'); stored = dict(mg=np.load(f'{MJ.P.OUT}/e1_judged.npz')['valid3'], cp=np.load(f'{ES.OUT}/cpgen_kp.npz')['valid'], src=tr['src_valid'], tab=np.load(f'{ES.OUT}/{ES.TAG}.npz')['valid1'])
    r0 = T.Request(*PATTERN, 1.0, T.SRC_CENTRE, 15.0, split='test'); S0 = np.asarray(src['S'], float); out = dict(src_S=S0, src_Q=np.asarray(src['Q'], float), src_P=r0.at(S0)[0]); info = {}

    def pair(q):          # the two links closest to each other at q (the verifier's spheres)
        Tl = V.fk(q[None])[0]; x = np.einsum('kij,kj->ki', Tl[body.link][:, :3, :3], body.c) + Tl[body.link][:, :3, 3]; d = np.linalg.norm(x[body.pi] - x[body.pj], axis=1) - body.rsum; k = int(np.argmin(d)); return int(body.link[body.pi[k]]), int(body.link[body.pj[k]])

    known = ES.load()[1]; sc = np.array([r.a for r in rq])
    for name, a in SCENES:
        i = [k for k, r in enumerate(rq) if (r.family, r.inst) == PATTERN and r.a == a and abs(r.c[0] - CENTRE[0] * L) < 1e-9 and abs(r.c[1] - CENTRE[1] * L) < 1e-9][0]; r = rq[i]; S = r.sample(); P = r.at(S)[0]; paths = {}
        for g in sorted(glob.glob(f'{MJ.P.OUT}/e1_out_*.npz')):          # official MimicGen: the stored execution
            z = np.load(g); m = np.where(z['idx'] == i)[0]
            if len(m):
                off = np.concatenate([[0], np.cumsum(z['n'])]); Q = z['Q'][off[m[0]]:off[m[0] + 1]]; Tf = V.fk(Q)[:, -1]; paths['mg'] = (MJ.assign(r, Tf[:, :3, 3] + Tf[:, :3, :3] @ MJ.TIP), Q)
        o = CK.solve(r, src, 'kp', fv); paths['cp'] = o['path']
        t, so, qo, st = f.rollout(S, P, r.cone, pool['src_q'][i]); paths['src'] = (so, qo)
        o = PP.solve(f, r, k_max=1, h=0.01, rule='q4', sheets=True, ret='point', verifier=fv); paths['tab'] = o['path']
        out[f'{name}_P'] = P; g = known & (sc == a); info[name] = dict(index=i, diameter_cm=round(100 * 0.07 * a, 1), length=float(r.length), known=int(g.sum()), rate={m: float(100 * (stored[m] & g).sum() / g.sum()) for m in METHODS}, src_term=F.TERM[t])
        for m in METHODS:
            Sm, Qm = (np.asarray(x, float) for x in paths[m]); v = fv.verify(r, Sm, Qm); ok = v['status'] == 'valid'; fs = float(v['fail_s']); qf = np.array([np.interp(fs, Sm, Qm[:, j]) for j in range(7)])
            assert ok == bool(stored[m][i]), (name, m, ok, bool(stored[m][i]))          # the verdict shown is the stored one
            out[f'{name}_{m}_S'], out[f'{name}_{m}_Q'] = Sm, Qm; info[name][m] = dict(valid=bool(ok), reason=str(v['reason']), fail_frac=fs / r.length, pair=list(pair(qf)) if v['reason'] == 'self-collision' else [])
            print(name, m, 'valid' if ok else f"invalid: {v['reason']} at {100 * fs / r.length:.0f}% of the path", '| stored verdict the same | samples', len(Sm), '| pair', info[name][m]['pair'], flush=True)
    np.savez_compressed(f'{OUT}/baselines.npz', **out); json.dump(info, open(f'{OUT}/baselines.json', 'w'), indent=1)


E7_I, E7_S, E7_T = 316, 0, 2          # constraint scenes: transform 316 of E2 (loops 1, 46 cm, to the right of the arm), demonstrated at C1, requested at C3


def collect_c():
    """Constraint scenes (plate tool).  'c3': the demonstration at C1, the official MimicGen execution and the official CP-Gen
    optimisation of that demonstration on the transformed path, and the proposed generator for the request at C3.  'lv': the
    proposed generator for the same transform at C1..C4.  Every verdict is checked against the stored one."""
    os.environ['AUG_TABLE'] = 'radial'
    from . import e7 as E7, e2 as E2, verify as V, fast as F, fastver as FV, planepipe as PP, polar as PO
    from .mg_official import judge as MJ
    PP.TABLE = 'radial'; LV = E7.LEVELS; i, s = E7_I, E7_S; E7._init(); rq = {lv: E2.requests(lv)[i] for lv in LV}; r = rq[LV[s]]; src = E7.load_sources()[(r.family, r.inst, LV[s])]; r0 = E7.src_request(r.family, r.inst, LV[s])
    out = dict(demo_S=np.asarray(src['S'], float), demo_Q=np.asarray(src['Q'], float), demo_P=r0.at(np.asarray(src['S'], float))[0], P=r.at(r.sample())[0]); st = {m: np.load(f'{E7.OUT}/{n}.npz') for m, n in (('mg', 'mimicgen'), ('cp', 'cpgen'))}
    tr = E2.transforms()[i]; info = dict(index=i, pattern=[tr[0], tr[1]], diameter_cm=round(7.0 * tr[3], 1), psi=float(tr[5]), length=float(r.length), demo_level=LV[s], req_level=LV[E7_T], heading=float(np.degrees(np.arctan2(rq['C4'].dir[1], rq['C4'].dir[0]))))
    for g in sorted(glob.glob(f'{MJ.P.OUT}/e7_out_*.npz')):          # official MimicGen: the stored execution
        z = np.load(g); m = np.where(z['idx'] == s * 320 + i)[0]
        if len(m):
            off = np.concatenate([[0], np.cumsum(z['n'])]); Q = z['Q'][off[m[0]]:off[m[0] + 1]]; Tf = V.fk(Q)[:, -1]; out['mg_S'], out['mg_Q'] = MJ.assign(r, Tf[:, :3, 3] + Tf[:, :3, :3] @ E7.PTS[0]), Q
    out['cp_S'], out['cp_Q'], _ = E7.cpgen_path(i, s)
    for m in ('mg', 'cp'):
        raw = [E7._W['fv'][lv].verify(rq[lv], out[f'{m}_S'], out[f'{m}_Q']) for lv in LV]; ok = [v['status'] == 'valid' for v in raw]
        assert ok == [bool(x) for x in st[m]['raw'][s, :, i]], (m, ok, st[m]['raw'][s, :, i])
        info[m] = dict(raw=ok, reason=[str(v['reason']) for v in raw], fail_frac=[float(v['fail_s']) / r.length for v in raw]); print(m, 'verdict at C1..C4', ok, [str(v['reason']) for v in raw], '| stored the same', flush=True)
    for lv in LV:          # the proposed generator, first start, as in augment.e2.run
        f = F.Fast('plate', lv); fv = FV.FastVer('plate', lv)
        if lv == 'C4':
            PO.load(15.0); o = PO.solve(f, rq[lv], k_max=1, verifier=fv)
        else:
            PP.RD.load(15.0, 'plate', lv); PP.SH.load(15.0, 'plate', lv, 'radial'); o = PP.solve(f, rq[lv], k_max=1, sheets=True, ret='point', verifier=fv, table='radial', ascent=True)
        assert o['valid'] == bool(np.load(f'{E2.OUT}/run_{lv}.npz', allow_pickle=True)['valid1'][i]), lv
        out[f'tab{lv}_S'], out[f'tab{lv}_Q'] = o['path']; info['tab' + lv] = dict(valid=bool(o['valid'])); print('proposed', lv, 'valid', o['valid'], '| stored the same', flush=True)
    K = {lv: E7.known(lv)[0] for lv in LV}; info['known'] = {lv: int(K[lv].sum()) for lv in LV}; info['rate'] = {m: float(100 * (st[m]['valid'][s, E7_T] & K[LV[E7_T]]).sum() / K[LV[E7_T]].sum()) for m in st}
    info['rate_tab'] = {lv: float(100 * (np.load(f'{E2.OUT}/run_{lv}.npz', allow_pickle=True)['valid1'] & K[lv]).sum() / K[lv].sum()) for lv in LV}
    info['tight_max'] = max(float(100 * (st[m]['valid'][a, b] & K[LV[b]]).sum() / K[LV[b]].sum()) for m in st for a in range(4) for b in range(a + 1, 4))
    np.savez_compressed(f'{OUT}/constraint.npz', **out); json.dump(info, open(f'{OUT}/constraint.json', 'w'), indent=1); print(json.dumps({k: info[k] for k in ('diameter_cm', 'psi', 'length', 'known', 'rate', 'rate_tab', 'tight_max', 'heading')}))


def schedule(scene):
    """Per method: joint configurations of the frames (n,7) and the index of the frame at which the panel stops (None: runs to the end)."""
    z = np.load(f'{OUT}/baselines.npz'); info = json.load(open(f'{OUT}/baselines.json')); n = N_PLAY[scene]; out = {}
    if scene == 'src':
        S, Q = z['src_S'], z['src_Q']; s = np.linspace(0.0, S[-1], n); return dict(demo=(np.stack([np.interp(s, S, Q[:, j]) for j in range(7)], 1), None, {})), z['src_P']
    L = info[scene]['length']
    for m in METHODS:
        S, Q = z[f'{scene}_{m}_S'], z[f'{scene}_{m}_Q']; S, k = np.unique(S, return_index=True); Q = Q[k]; d = info[scene][m]; stop = L if d['valid'] else d['fail_frac'] * L
        s = np.linspace(0.0, L, n); out[m] = (np.stack([np.interp(np.minimum(s, stop), S, Q[:, j]) for j in range(7)], 1), None if d['valid'] else int(np.searchsorted(s, stop)), d)
    return out, z[f'{scene}_P']


C_METHODS = dict(c3=('demo', 'mg', 'cp', 'tab'), lv=('C1', 'C2', 'C3', 'C4'))


def schedule_c(scene):
    """Constraint scenes: per panel the joint configurations of the frames (n,7), the path drawn on the table and the level shown."""
    z = np.load(f'{OUT}/constraint.npz'); info = json.load(open(f'{OUT}/constraint.json')); n = N_PLAY[scene]; out = {}
    for m in C_METHODS[scene]:
        key, P, lv = dict(demo=('demo', z['demo_P'], info['demo_level']), mg=('mg', z['P'], info['req_level']), cp=('cp', z['P'], info['req_level']), tab=('tab' + info['req_level'], z['P'], info['req_level'])).get(m, ('tab' + m, z['P'], m))
        S, Q = z[key + '_S'], z[key + '_Q']; S, k = np.unique(S, return_index=True); Q = Q[k]; s = np.linspace(0.0, S[-1], n); out[m] = dict(Q=np.stack([np.interp(s, S, Q[:, j]) for j in range(7)], 1), P=P, level=lv)
    return out, info


CAM, LOOK = (0.97, -0.80, 0.74), (0.31, -0.03, 0.21); SRC_WIN, SRC_CAM, SRC_LOOK = (1040, 780), (0.98, -0.74, 0.66), (0.30, -0.02, 0.13); GREY, RED, INK, PALE = (0.70, 0.70, 0.73), (0.86, 0.20, 0.17), (0.10, 0.25, 0.70), (0.52, 0.54, 0.58)
C_CAM, C_LOOK = (1.04, -1.16, 0.62), (0.36, -0.24, 0.13); ON, OFF, HEADC = (0.05, 0.62, 0.55), (0.95, 0.52, 0.10), (0.80, 0.42, 0.10); Z_OFF = np.array([0.23, -0.28, 0.105])          # plate scenes: camera; a face corner on the table / off the table; the heading arrow


def render(scene, method, only=None):
    import builtins
    sys.path.insert(0, '/home/lqin/one')
    import pyglet
    from one import osso, ossop, ovw
    from . import verify as V, scene as SC, example_render as ER
    sch, P = schedule(scene); Qf, stop, d = sch[method]; n = len(Qf); tip = np.asarray(SC.TOOLS['marker']['tip'], float); ln = float(np.linalg.norm(tip)); od = f'{OUT}/frames/{scene}_{method}'; os.makedirs(od, exist_ok=True)
    cam, look, win = (SRC_CAM, SRC_LOOK, SRC_WIN) if scene == 'src' else (CAM, LOOK, (W, H)); base = ovw.World(cam_pos=cam, cam_lookat_pos=look, win_size=win); builtins.base = base; sc = base.scene
    ossop.box(pos=(0.29, 0.0, -0.012), half_extents=(0.42, 0.38, 0.012), rgb=(0.93, 0.92, 0.89)).attach_to(sc); step = max(1, len(P) // 300)
    for i in range(0, len(P) - 1, step):          # the requested path, pale
        j = min(i + step, len(P) - 1); ossop.cylinder(spos=(P[i, 0], P[i, 1], 0.0008), epos=(P[j, 0], P[j, 1], 0.0008), radius=0.0018, segments=6, rgb=PALE).attach_to(sc)
    links = [osso.SceneObject.from_file(os.path.join(ER.MESH, fn), rgb=GREY) for fn in ER.LINKS]; pen = ossop.cylinder(spos=(0, 0, 0), epos=(0, 0, 0.75 * ln), radius=0.011, segments=16, rgb=(0.15, 0.15, 0.16)); nib = ossop.cylinder(spos=(0, 0, 0), epos=(0, 0, 0.25 * ln), radius=0.004, segments=12, rgb=INK)
    for o in links + [pen, nib]:
        o.attach_to(sc)
    Tl = V.fk(Qf); tp = Tl[:, 7, :3, 3] + Tl[:, 7, :3, :3] @ tip; seq = [0] * N_HEAD + list(range(n)) + [n - 1] * N_TAIL; last = None; marked = False
    for k, t in enumerate(seq):
        for i, o in enumerate(links):
            o.set_rotmat_pos(rotmat=Tl[t, i, :3, :3], pos=Tl[t, i, :3, 3])
        R7, p7 = Tl[t, 7, :3, :3], Tl[t, 7, :3, 3]; pen.set_rotmat_pos(rotmat=R7, pos=p7); nib.set_rotmat_pos(rotmat=R7, pos=p7 + R7 @ (0.75 * tip))
        if last is not None and np.linalg.norm(tp[t] - tp[last]) > 2e-4:          # the ink the tool has left
            ossop.cylinder(spos=(tp[last, 0], tp[last, 1], 0.002), epos=(tp[t, 0], tp[t, 1], 0.002), radius=0.0045, segments=6, rgb=INK).attach_to(sc)
        last = t
        if stop is not None and t >= stop and not marked:          # where the verifier first fails: the two links in collision (or the tool) in red
            marked = True; ossop.sphere(pos=(tp[t, 0], tp[t, 1], 0.006), radius=0.013, segments=16, rgb=RED).attach_to(sc)
            for i in d['pair']:
                links[i].rgb = RED
            if not d['pair']:
                pen.rgb = RED
        if only is not None and k not in only:
            continue
        base.camera.pos = np.asarray(cam, np.float32); base.camera.look_at = np.asarray(look, np.float32); base.switch_to(); base.dispatch_events(); base.on_draw(); base.flip()
        pyglet.image.get_buffer_manager().get_color_buffer().save(f'{od}/f_{k:04d}.png')
    base.close(); print('rendered', scene, method, len(seq), 'frames; stop frame', stop, flush=True)


def render_c(scene, method, only=None):
    """A panel of a constraint scene: the plate (stem and face) on the flange, its four face corners coloured by their height above the
    table (within 3 mm: on the table), the trace of the reference corner, and for C4 the requested direction of the long edge."""
    import builtins
    sys.path.insert(0, '/home/lqin/one')
    import pyglet
    from one import osso, ossop, ovw
    from . import verify as V, plate as PT, scene as SC, example_render as ER
    sch, info = schedule_c(scene); Qf, P, lv = sch[method]['Q'], sch[method]['P'], sch[method]['level']; n = len(Qf); pts = np.asarray(SC.TOOLS['plate']['pts'], float); od = f'{OUT}/frames/{scene}_{method}'; os.makedirs(od, exist_ok=True)
    base = ovw.World(cam_pos=C_CAM, cam_lookat_pos=C_LOOK, win_size=(W, H)); builtins.base = base; sc = base.scene
    ossop.box(pos=(0.29, -0.10, -0.012), half_extents=(0.42, 0.50, 0.012), rgb=(0.93, 0.92, 0.89)).attach_to(sc); step = max(1, len(P) // 300)
    for i in range(0, len(P) - 1, step):
        j = min(i + step, len(P) - 1); ossop.cylinder(spos=(P[i, 0], P[i, 1], 0.0008), epos=(P[j, 0], P[j, 1], 0.0008), radius=0.0018, segments=6, rgb=PALE).attach_to(sc)
    if lv == 'C4' and method != 'demo':          # the requested direction of the long edge, beside the pattern
        a = math.radians(info['heading']); u = np.array([math.cos(a), math.sin(a), 0.0]); c0 = np.array([P[:, 0].mean(), P[:, 1].mean(), 0.003]); ossop.arrow(spos=tuple(c0 - 0.08 * u), epos=tuple(c0 + 0.08 * u), shaft_radius=0.004, head_radius=0.010, head_length=0.022, rgb=HEADC).attach_to(sc)
    links = [osso.SceneObject.from_file(os.path.join(ER.MESH, fn), rgb=GREY) for fn in ER.LINKS]; stem = ossop.cylinder(spos=(0, 0, 0), epos=(0, 0, PT.FZ - 0.01), radius=0.012, segments=16, rgb=(0.15, 0.15, 0.16)); face = ossop.box(pos=(0, 0, 0), half_extents=(PT.HX, PT.HY, 0.005), rgb=(0.30, 0.31, 0.34))
    dots = [ossop.sphere(pos=(0, 0, 0), radius=0.007, segments=12, rgb=ON) for _ in pts]
    for o in links + [stem, face] + dots:
        o.attach_to(sc)
    Tl = V.fk(Qf); cw = Tl[:, 7, :3, 3][:, None, :] + np.einsum('nij,kj->nki', Tl[:, 7, :3, :3], pts); seq = [0] * N_HEAD + list(range(n)) + [n - 1] * N_TAIL; last = None
    for k, t in enumerate(seq):
        for i, o in enumerate(links):
            o.set_rotmat_pos(rotmat=Tl[t, i, :3, :3], pos=Tl[t, i, :3, 3])
        R7, p7 = Tl[t, 7, :3, :3], Tl[t, 7, :3, 3]; stem.set_rotmat_pos(rotmat=R7, pos=p7); face.set_rotmat_pos(rotmat=R7, pos=p7 + R7 @ np.array([0.0, 0.0, PT.FZ - 0.005]))
        for i, o in enumerate(dots):
            o.set_rotmat_pos(rotmat=np.eye(3), pos=cw[t, i]); o.rgb = ON if cw[t, i, 2] <= PT.TOL_PLANE else OFF
        if last is not None and np.linalg.norm(cw[t, 0] - cw[last, 0]) > 2e-4:
            ossop.cylinder(spos=(cw[last, 0, 0], cw[last, 0, 1], 0.002), epos=(cw[t, 0, 0], cw[t, 0, 1], 0.002), radius=0.004, segments=6, rgb=INK).attach_to(sc)
        last = t
        if only is not None and k not in only:
            continue
        ctr = cw[t].mean(0)          # two views: the whole scene, and a close view that follows the plate
        for tag, cam, look in (('f', np.asarray(C_CAM), np.asarray(C_LOOK)), ('z', ctr + Z_OFF, ctr + np.array([0.0, 0.0, 0.035]))):
            base.camera.pos = np.asarray(cam, np.float32); base.camera.look_at = np.asarray(look, np.float32); base.switch_to(); base.dispatch_events(); base.on_draw(); base.flip()
            pyglet.image.get_buffer_manager().get_color_buffer().save(f'{od}/{tag}_{k:04d}.png')
    base.close(); print('rendered', scene, method, len(seq), 'frames; largest height of a face corner %.1f mm, median of the highest corner %.1f mm' % (1e3 * cw[:, :, 2].max(), 1e3 * np.median(cw[:, :, 2].max(1))), flush=True)


TXT = dict(
    zh=dict(name=dict(mg='MimicGen（官方代码，仿真执行）', cp='CP-Gen（官方逐时刻关键点优化）', src='沿用示范的姿态（Source-IK）', tab='本方法（查表选起点，第一个起点）'),
            how=dict(mg='起点：从复位构型按示范的工具位姿走过去', cp='起点：从示范的构型开始逐时刻优化', src='起点：示范的首个构型投到新的起点', tab='起点：按整条路径的落脚范围查表选出'),
            run='进度 {p:.0f}%', ok='通过验证', fail={'self-collision': '验证失败：自碰撞（路径的 {p:.0f}% 处）', 'path': '验证失败：偏离路径（路径的 {p:.0f}% 处）', 'incomplete': '走到路径的 {p:.0f}% 停下（{why}）'}, why=dict(cone='倾角保持不住', joint='关节到限位', collision='要碰撞', step='走不动', tool='工具要压进桌面'),
            head='同一个请求，四个办法：把示范的图案画成 {d:g} cm（臂展的 {r:.0f}%）', sub='四个面板按路径进度同步播放；灰线是请求的路径，蓝线是画出来的；验证器第一次判失败时该面板停下，相撞的连杆标红',
            foot='第一批测试图案里这个尺寸的 {n} 个已知可行请求，通过验证的比例：MimicGen {mg:.1f}%，CP-Gen {cp:.1f}%，沿用示范的姿态 {src:.1f}%，本方法 {tab:.1f}%',
            src_head='示范：xArm7 握笔在桌面上画一个 7 cm 的圆角矩形', src_sub='扩增任务：把这个图案画成 14 cm 和 42 cm，位置在机械臂正前方',
            c3=dict(head='约束也变化：示范给的是 C1（角点接触），请求的是 C3（面接触），图案 {d:.0f} cm',
                    sub='右侧是跟着平板的近景；四个角点：青色贴住桌面（3 mm 以内），橙色离开桌面；基线照搬示范的工具运动，播放到底以便看清姿态',
                    foot='示范 C1、请求 C3 的 {n} 个已知可行请求：MimicGen {mg:.0f}%，CP-Gen {cp:.0f}%，本方法第一个起点 {tab:.1f}%；目标比示范紧的所有组合里，两个基线最多 {tight:.1f}%',
                    name=dict(demo='示范（C1：一个角点接触，原位置，7 cm）', mg='MimicGen（官方代码，仿真执行）', cp='CP-Gen（官方逐时刻关键点优化）', tab='本方法（查表选起点，第一个起点）'),
                    how=dict(demo='平板斜着，只有画线的那个角点贴住桌面', mg='把示范的工具位姿变换到新图案上执行', cp='关键点目标取自示范的工具位姿', tab='约束层级是请求的一部分：按 C3 查表，按 C3 执行'),
                    bad='按 C3 验证失败：面没有贴住桌面（按 C1 验证通过）', demo_msg='示范的约束层级：C1', ok='通过验证（C3：面接触）'),
            lv=dict(head='约束组合：本方法在同一个图案上做 C1 到 C4 四个层级（逐级叠加约束行）', sub='右侧是跟着平板的近景；四个角点：青色贴住桌面（3 mm 以内），橙色离开桌面；C4 的橙色箭头是要求的长边方向',
                    foot='已知可行请求里第一个起点通过验证的比例：C1 {C1:.1f}%，C2 {C2:.1f}%，C3 {C3:.1f}%，C4 {C4:.1f}%（各 {n0} 到 {n1} 个请求）',
                    name=dict(C1='C1：角点接触 + 倾角锥（3 行）', C2='C2：棱接触（4 行）', C3='C3：面接触（5 行）', C4='C4：面接触 + 朝向（6 行）'),
                    how=dict(C1='一个角点在路径上，工具轴在 15° 锥内', C2='再加一行：长边贴住桌面', C3='再加一行：整个面贴住桌面', C4='再加一行：长边的方向固定')),
            src_body=['四个办法拿到的是同一条示范和同一个请求。', '生成的关节路径交给同一个验证器：', '位置误差 3 mm，笔的倾角 15°，关节限位，5 mm 间距。', '', '下面两个请求取自第一批测试图案，', '画面里的每个结论都和测试时存下的一致。']))
HEAD, FOOT = 92, 58; BLUE, GREEN, REDC, INKC, INK2, LINE = (40, 90, 190), (30, 140, 70), (205, 50, 42), (28, 28, 26), (105, 105, 100), (214, 214, 208)


def compose(lang='zh', only=None):
    from PIL import Image, ImageDraw, ImageFont
    L = TXT[lang]; fd = '/usr/share/fonts/opentype/noto/'; F = lambda sz, b=False: ImageFont.truetype(fd + ('NotoSansCJK-Bold.ttc' if b else 'NotoSansCJK-Regular.ttc'), sz, index=2)
    info = json.load(open(f'{OUT}/baselines.json')); tmp = f'{OUT}/frames/_canvas_{lang}'; os.makedirs(tmp, exist_ok=True); k_out = 0
    for f in glob.glob(f'{tmp}/*.png'):
        os.remove(f)

    def put(c):
        nonlocal k_out
        c.save(f'{tmp}/c_{k_out:05d}.png'); k_out += 1

    n = N_HEAD + N_PLAY['src'] + N_TAIL          # the demonstration
    for k in ([n - 1] if only else range(n)):
        c = Image.new('RGB', (2 * W, HEAD + 2 * H + FOOT), 'white'); d = ImageDraw.Draw(c); d.text((40, 14), L['src_head'], font=F(34, True), fill=INKC); d.text((40, 58), L['src_sub'], font=F(24), fill=INK2)
        c.paste(Image.open(f'{OUT}/frames/src_demo/f_{k:04d}.png').convert('RGB'), (20, HEAD + 60)); d = ImageDraw.Draw(c)
        for j, t in enumerate(L['src_body']):
            d.text((W + 150, HEAD + 300 + 50 * j), t, font=F(29), fill=INKC)
        put(c)
    for scene, a in SCENES:
        sch, _ = schedule(scene); I = info[scene]; n = N_HEAD + N_PLAY[scene] + N_TAIL
        for k in ([n - 1] if only else range(n)):
            t = min(max(k - N_HEAD, 0), N_PLAY[scene] - 1); c = Image.new('RGB', (2 * W, HEAD + 2 * H + FOOT), 'white')
            for j, m in enumerate(METHODS):
                c.paste(Image.open(f'{OUT}/frames/{scene}_{m}/f_{k:04d}.png').convert('RGB'), ((j % 2) * W, HEAD + (j // 2) * H))
            d = ImageDraw.Draw(c); d.text((40, 14), L['head'].format(d=I['diameter_cm'], r=100 * I['diameter_cm'] / 70.0), font=F(34, True), fill=INKC); d.text((40, 58), L['sub'], font=F(24), fill=INK2)
            d.text((40, HEAD + 2 * H + 14), L['foot'].format(n=I['known'], **I['rate']), font=F(24), fill=INK2)
            for j, m in enumerate(METHODS):
                x0, y0 = (j % 2) * W, HEAD + (j // 2) * H; stop, dm = sch[m][1], sch[m][2]; u = t / (N_PLAY[scene] - 1); failed = stop is not None and t >= stop; u = dm['fail_frac'] if failed else u
                d.rectangle([x0, y0 + H - 74, x0 + W, y0 + H], fill='white'); d.rectangle([x0, y0, x0 + W, y0 + 84], fill='white'); d.text((x0 + 28, y0 + 12), L['name'][m], font=F(28, True), fill=INKC); d.text((x0 + 28, y0 + 52), L['how'][m], font=F(21), fill=INK2)
                col = REDC if failed else (GREEN if u >= 1.0 else BLUE); msg = L['fail'][dm['reason']].format(p=100 * dm['fail_frac'], why=L['why'].get(I['src_term'], '')) if failed else (L['ok'] if u >= 1.0 else L['run'].format(p=100 * u))
                d.text((x0 + 28, y0 + H - 64), msg, font=F(25, True), fill=col); d.rectangle([x0 + 28, y0 + H - 22, x0 + W - 28, y0 + H - 14], fill=(232, 232, 228)); d.rectangle([x0 + 28, y0 + H - 22, x0 + 28 + int(u * (W - 56)), y0 + H - 14], fill=col)
            for xa, ya, xb, yb in ((W, HEAD, W, HEAD + 2 * H), (0, HEAD + H, 2 * W, HEAD + H), (0, HEAD, 2 * W, HEAD), (0, HEAD + 2 * H, 2 * W, HEAD + 2 * H)):
                d.line([(xa, ya), (xb, yb)], fill=LINE, width=2)
            put(c)
    sch = {sc: schedule_c(sc) for sc in C_METHODS}; I = sch['c3'][1]; LV = ('C1', 'C2', 'C3', 'C4')
    for scene in C_METHODS:          # the constraint scenes: whole view on the left of a panel, the close view on its right
        T = L[scene]; n = N_HEAD + N_PLAY[scene] + N_TAIL
        head = T['head'].format(d=I['diameter_cm']); foot = T['foot'].format(n=I['known'][I['req_level']], mg=I['rate']['mg'], cp=I['rate']['cp'], tab=I['rate_tab'][I['req_level']], tight=I['tight_max']) if scene == 'c3' else T['foot'].format(n0=min(I['known'].values()), n1=max(I['known'].values()), **I['rate_tab'])
        for k in ([n - 1] if only else range(n)):
            u = min(max(k - N_HEAD, 0), N_PLAY[scene] - 1) / (N_PLAY[scene] - 1); c = Image.new('RGB', (2 * W, HEAD + 2 * H + FOOT), 'white')
            for j, m in enumerate(C_METHODS[scene]):
                x0, y0 = (j % 2) * W, HEAD + (j // 2) * H; c.paste(Image.open(f'{OUT}/frames/{scene}_{m}/f_{k:04d}.png').convert('RGB').crop((170, 0, 170 + 570, H)), (x0, y0))
                c.paste(Image.open(f'{OUT}/frames/{scene}_{m}/z_{k:04d}.png').convert('RGB').crop((W // 2 - 185, H // 2 - 150, W // 2 + 185, H // 2 + 150)), (x0 + 572, y0 + 88))
            d = ImageDraw.Draw(c); d.text((40, 14), head, font=F(34, True), fill=INKC); d.text((40, 58), T['sub'], font=F(24), fill=INK2); d.text((40, HEAD + 2 * H + 14), foot, font=F(24), fill=INK2)
            for j, m in enumerate(C_METHODS[scene]):
                x0, y0 = (j % 2) * W, HEAD + (j // 2) * H; d.rectangle([x0, y0 + H - 74, x0 + W, y0 + H], fill='white'); d.rectangle([x0, y0, x0 + W, y0 + 84], fill='white'); d.rectangle([x0 + 572, y0 + 88, x0 + 942, y0 + 388], outline=LINE, width=2)
                d.text((x0 + 28, y0 + 12), T['name'][m], font=F(28, True), fill=INKC); d.text((x0 + 28, y0 + 52), T['how'][m], font=F(21), fill=INK2)
                bad = scene == 'c3' and m in ('mg', 'cp'); col = REDC if bad else (GREEN if u >= 1.0 and m != 'demo' else BLUE)
                msg = T['bad'] if bad else (T['demo_msg'] if m == 'demo' else ((T['ok'] if scene == 'c3' else L['ok']) if u >= 1.0 else L['run'].format(p=100 * u)))
                d.text((x0 + 28, y0 + H - 64), msg, font=F(25, True), fill=col); d.rectangle([x0 + 28, y0 + H - 22, x0 + W - 28, y0 + H - 14], fill=(232, 232, 228)); d.rectangle([x0 + 28, y0 + H - 22, x0 + 28 + int(u * (W - 56)), y0 + H - 14], fill=col)
            for xa, ya, xb, yb in ((W, HEAD, W, HEAD + 2 * H), (0, HEAD + H, 2 * W, HEAD + H), (0, HEAD, 2 * W, HEAD), (0, HEAD + 2 * H, 2 * W, HEAD + 2 * H)):
                d.line([(xa, ya), (xb, yb)], fill=LINE, width=2)
            put(c)
    if only:
        print('wrote', k_out, 'canvases to', tmp); return
    os.makedirs(VID, exist_ok=True); out = os.path.abspath(f'{VID}/demo_baselines_{lang}.mp4')
    subprocess.run(['ffmpeg', '-y', '-framerate', str(FPS), '-i', f'{tmp}/c_%05d.png', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white', out], check=True, capture_output=True); print('wrote', out, k_out, 'frames', k_out / FPS, 's')


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'collect':
        collect()
    elif c == 'collect_c':
        collect_c()
    elif c == 'compose':
        compose(sys.argv[2] if len(sys.argv) > 2 else 'zh', len(sys.argv) > 3)
    elif c == 'render':
        (render_c if sys.argv[2] in C_METHODS else render)(sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else None)
