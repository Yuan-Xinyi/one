"""ctypes wrapper of the lean generator core (augment/fast, Rust, no dependencies): the same model and the same arc-length
stepper as augment/gen.py, one row at a time, for single-request timing on the CPU.  No torch here.  The chain is built from the
manufacturer's DH table of augment/scene.py (the same frames as the reference implementation's chain; checked in
augment/fast_check.py).  The library releases the GIL, so several rows can run in threads.
    cargo build --release --offline      (in augment/fast; done automatically when the library is missing)
"""
import ctypes, json, math, os, subprocess
from pathlib import Path
import numpy as np
from . import scene as SC, plate as PT          # plate: the tool with face corners and the constraint levels (registers SC.TOOLS['plate'])

HERE = os.path.dirname(os.path.abspath(__file__)); LIB = os.environ.get('AUG_FAST_LIB', f'{HERE}/fast/target/release/libaugfast.so')          # AUG_FAST_LIB: another build of the core (experiments)
PAR = dict(ks=2.5, alpha=25.0, m_safe=0.1, tau=0.1, coll_scale=0.05, jl_scale=0.10, dq_max=0.05, tol_num=2e-4, h_min=3e-5, lam=1e-10)          # = gen.PAR
TERM = ('complete', 'joint', 'cone', 'collision', 'step', 'tool'); IK = dict(eps_pos=1e-4, theta_max=1e-3, max_iters=300)
# Version of the stepper (AUG_STEP).  3: as used up to the third version of the table pipeline.  4 (settings of 2026-11-27, section 10):
# the correction layer lets the margins go down to 5 % instead of 10 % (m_safe), and the margin rule is off at the levels whose
# rows fix the tool axis (C3, C4).  Tables and sheets built under version 4 have their own files (suffix _v4).
# AUG_RECHECK=1 (either version): the hard conditions are checked again after the Newton correction of a step; on the development
# sets this removes the complete paths the verifier rejects and costs 15 to 40 % of the generation time, so it is not part of version 4.
VERSION = int(os.environ.get('AUG_STEP', '3')); VTAG = '' if VERSION == 3 else f'_v{VERSION}'
if VERSION >= 4:
    PAR['m_safe'] = 0.05
_D = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'); _c = lambda x: np.ascontiguousarray(x, dtype=np.float64)


class Fast:
    def __init__(self, tool='marker', level=None, lim=None, axis_t=None):
        """level: 'C1' .. 'C4' for a tool with face corners (augment/plate.py); None for a point tool.  lim: (lo, hi) joint limits
        in place of the scene's (augment/polar.py builds its tables with joint 1 left free).  axis_t: nominal tool axis (the axis of
        the cone) in place of the scene's, for a task plane other than the table (augment/frames.py)."""
        if not os.path.exists(LIB):
            subprocess.run(['cargo', 'build', '--release', '--offline'], cwd=f'{HERE}/fast', check=True)
        L = self.lib = ctypes.CDLL(LIB); L.aug_new.restype = ctypes.c_void_p; L.aug_new.argtypes = [_D] * 11 + [ctypes.c_size_t, _D]
        L.aug_pack.argtypes = [ctypes.c_void_p, _D, _D]; L.aug_rollout.restype = ctypes.c_int; L.aug_set_level.argtypes = [ctypes.c_void_p, _D, ctypes.c_size_t, _D, ctypes.c_double]
        L.aug_rollout.argtypes = [ctypes.c_void_p, _D, _D, ctypes.c_size_t, ctypes.c_double, _D, _D, _D, _D, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t), _D]
        L.aug_project.argtypes = [ctypes.c_void_p, _D, ctypes.c_size_t, _D, _D, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_size_t, _D, _D, _D]
        zero = np.zeros((7, 4, 4))
        for i, (al, a, d) in enumerate(SC.MDH):
            ca, sa = math.cos(al), math.sin(al); zero[i] = [[1, 0, 0, a], [0, ca, -sa, -sa * d], [0, sa, ca, ca * d], [0, 0, 0, 1]]
        c, r, li, it = [], [], [], []
        for k in range(SC.N_LINKS):
            rec = json.loads((Path(SC.SPHERE_DIR) / f'link{k}-spheres.json').read_text()); sp = (rec[0] if isinstance(rec, list) else rec)['spheres']
            for x in sp:
                c.append(x['origin']); r.append(float(x['radius'])); li.append(k); it.append(0.0)
        npt = len(SC.TOOLS[tool].get('pts', ()))
        for k, (x, y, z, rad) in enumerate(SC.TOOLS[tool]['spheres']):          # flag 2: a face corner (in the pair distances, not in the tool-table channel)
            c.append([x, y, z]); r.append(rad); li.append(7); it.append(2.0 if k < npt else 1.0)
        self.h = L.aug_new(_c(zero.reshape(-1)), _c(np.tile([0.0, 0.0, 1.0], 7)), _c(SC.LMT_LO if lim is None else lim[0]), _c(SC.LMT_UP if lim is None else lim[1]), _c(SC.TOOLS[tool]['tip']), _c(SC.TOOLS[tool]['axis']), _c(SC.AXIS_T if axis_t is None else axis_t),
                           _c(np.asarray(c).reshape(-1)), _c(r), _c(li), _c(it), len(r), _c([SC.PLANE_Z, SC.CLEAR, SC.GROUND_FROM_LINK]))
        self.tool, self.level = tool, level
        if npt:
            pts = np.asarray(SC.TOOLS[tool]['pts'], float); L.aug_set_level(self.h, _c((pts[1:] - pts[0]).reshape(-1)), PT.NROW[level], _c([float(j in PT.FREE[level]) for j in (1, 2, 3)]), PT.TOOL_SAFE)

    def pack(self, q):
        o = np.zeros(33); self.lib.aug_pack(self.h, _c(q), o)
        return dict(p=o[:3], ang=o[3], clear=o[4], tool=o[5], g_ang=o[6:13], g_clear=o[13:20], g_tool=o[20:27], z=o[27:30], ch=o[30:33])

    def rollout(self, S, P, cone_deg, q0, rule=None, layer=True, dir=None, recheck=None, **par):
        """One start.  S (n,), P (n,3): path samples; dir (3,): heading direction of the long edge (level C4 only).  Returns term
        (index into TERM), the output path (S_out, Q_out) and [iterations, layer solves, steps whose barriers could not be kept,
        progress reached]."""
        rule = ('none' if VERSION >= 4 and self.level in ('C3', 'C4') else 'margin') if rule is None else rule; recheck = (os.environ.get('AUG_RECHECK', '0') == '1') if recheck is None else recheck
        pr = dict(PAR); pr.update(par); n = len(S); cap = 4 * n + 64; so = np.zeros(cap); qo = np.zeros((cap, 7)); no = ctypes.c_size_t(0); st = np.zeros(4)
        t = self.lib.aug_rollout(self.h, _c(S), _c(np.asarray(P).reshape(-1)), n, math.radians(cone_deg), _c(q0), _c([pr[k] for k in PAR] + [float(rule == 'margin'), float(layer)] + list(np.zeros(3) if dir is None else dir) + [float(recheck)]), so, qo.reshape(-1), cap, ctypes.byref(no), st)
        return t, so[:no.value], qo[:no.value], st

    def project(self, seeds, p, z, cone_deg, max_iters=None, dir=None):
        """Seeds (k,7) onto the tool point p and the tool axes z (k,3), then onto the rows of the level (if any).  Returns q (k,7)
        and ok (k,): converged and legal."""
        k = len(seeds); qo = np.zeros((k, 7)); ok = np.zeros(k)
        self.lib.aug_project(self.h, _c(np.asarray(seeds).reshape(-1)), k, _c(p), _c(np.asarray(z).reshape(-1)), math.radians(cone_deg), IK['eps_pos'], IK['theta_max'], IK['max_iters'] if max_iters is None else int(max_iters), qo.reshape(-1), ok, _c(np.zeros(3) if dir is None else dir))
        return qo, ok > 0.5
