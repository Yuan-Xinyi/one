"""Input side of the official-MimicGen baseline (the study's environment): per request the source demonstration as a
sequence of tool poses at the simulator's control rate, the pattern frame of the source and of the request, and the reset
configuration.  What MimicGen does not have is done here, before its code is called: the scale.  The source's tool points are
scaled about the pattern frame's origin and resampled so that the tool keeps the demonstrated speed (H metres per control
step); the orientations are the source's at the same progress.  The pose transform to the request's place and rotation is
MimicGen's own (sim.py).
    python -m augment.mg_official.prep dev                  # development requests -> runs/mg_official/dev_in.npz
    AUG_SET=e1 python -m augment.mg_official.prep set       # every request of a test batch -> runs/mg_official/<set>_in.npz
"""
import math, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from .. import task as T, scene as SC, verify as V, sources as SRC

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs', 'mg_official'); os.makedirs(OUT, exist_ok=True)
H = float(os.environ.get('AUG_MG_H', '0.0025'))          # tool travel per control step [m] (0.0025: 0.05 m/s at 20 Hz, as in the learning experiment)


def one(req, src):
    L = req.length; n = max(2, int(math.ceil(L / H)) + 1); s = np.linspace(0.0, L, n); r0 = T.Request(req.family, req.inst, req.a, T.SRC_CENTRE, req.cone, psi=0.0, split=req.split); pos = r0.at(s)[0]
    us = np.asarray(src['S'], float) / src['S'][-1]; keep = np.concatenate([[True], np.diff(us) > 1e-12]); Rs = V.fk(np.asarray(src['Q'], float)[keep])[:, -1, :3, :3]; rot = Slerp(us[keep], Rot.from_matrix(Rs))(np.clip(s / L, 0.0, 1.0)).as_matrix()
    obj = np.eye(4); obj[:2, :2] = req.R2; obj[:2, 3] = req.c; obj[2, 3] = SC.PLANE_Z; return pos, rot, obj, np.asarray(src['Q'][0], float)


def write(reqs, srcs, name):
    pos, rot, obj, q0, off = [], [], [], [], [0]
    for r in reqs:
        p, R, o, q = one(r, srcs[r.split][(r.family, r.inst)]); pos.append(p); rot.append(R); obj.append(o); q0.append(q); off.append(off[-1] + len(p))
    so = np.eye(4); so[:2, 3] = T.SRC_CENTRE; so[2, 3] = SC.PLANE_Z
    np.savez_compressed(f'{OUT}/{name}_in.npz', off=np.array(off), pos=np.concatenate(pos), rot=np.concatenate(rot), obj=np.array(obj), q0=np.array(q0), src_obj=so); print(f'{name}: {len(reqs)} requests, {off[-1]} control steps of drawing', flush=True)


def dev_requests():
    L = SC.L_REACH; out = []
    for f in ('s_curve', 'arc', 'spiral', 'round_rect', 'switchback', 'loops'):
        out.append(T.Request(f, 0, 1.0, T.SRC_CENTRE, 15.0))          # the source itself: replay at the source pose
    for a, c in ((1.0, (0.40, 0.20)), (2.0, (0.40, 0.20)), (4.0, (0.55, 0.20)), (8.0, (0.55, 0.20)), (2.0, (0.55, 0.0)), (4.0, (0.55, 0.0))):
        out.append(T.Request('s_curve', 0, a, (c[0] * L, c[1] * L), 15.0))
    return out


def sources(reqs):
    out = {}
    for sp in {r.split for r in reqs}:
        out[sp] = SRC.load({'test2': 'test', 'test3': 'test'}.get(sp, sp) if not os.path.exists(f'{SRC.OUT}/sources_{sp}.npz') else sp)
    return out


def e7_records(dev=False):
    """(request, source) of the constraint-change experiment (augment/e7.py), ordered by source level then transform; the request's
    own level plays no role here (the path and the demonstration decide the execution).  dev: the 32 sources at their own pose."""
    from .. import e7 as E7, e2 as E2
    src = E7.load_sources()
    if dev:
        return [(E7.src_request(f, i, lv), src[(f, i, lv)]) for lv in E7.LEVELS for f, i in E7.SOURCES]
    return [(r, src[(r.family, r.inst, lv)]) for lv in E7.LEVELS for r in E2.requests(lv)]


def write_e7(name, dev=False):
    rec = e7_records(dev); pos, rot, obj, q0, off = [], [], [], [], [0]
    for r, s in rec:
        p, R, o, q = one(r, s); pos.append(p); rot.append(R); obj.append(o); q0.append(q); off.append(off[-1] + len(p))
    so = np.eye(4); so[:2, 3] = T.SRC_CENTRE; so[2, 3] = SC.PLANE_Z
    np.savez_compressed(f'{OUT}/{name}_in.npz', off=np.array(off), pos=np.concatenate(pos), rot=np.concatenate(rot), obj=np.array(obj), q0=np.array(q0), src_obj=so); print(f'{name}: {len(rec)} requests, {off[-1]} control steps of drawing', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'dev':
        rq = dev_requests(); write(rq, sources(rq), 'dev')
    elif sys.argv[1] in ('e7', 'e7dev'):
        write_e7(sys.argv[1], dev=sys.argv[1] == 'e7dev')
    else:
        from .. import e1_stats as ES
        rq = ES.reqs(); write(rq, sources(rq), ES.SET)
