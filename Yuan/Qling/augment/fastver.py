"""ctypes wrapper of the compiled copy of the independent verifier (augment/fastver, Rust, no dependencies; its own forward
kinematics from the manufacturer's DH table, no code shared with the generator core).  augment/verify.py is the reference: the
compiled copy is used where the verification time is part of a measured budget, after augment/fastver_check.py has shown that it
returns the same verdicts.  Same result dictionary as verify.verify().
"""
import ctypes, json, math, os, subprocess, time
from pathlib import Path
import numpy as np
from . import scene as SC, verify as V

HERE = os.path.dirname(os.path.abspath(__file__)); LIB = f'{HERE}/fastver/target/release/libaugver.so'
_D = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'); _c = lambda x: np.ascontiguousarray(x, dtype=np.float64)


class FastVer:
    def __init__(self, tool='marker'):
        if not os.path.exists(LIB):
            subprocess.run(['cargo', 'build', '--release', '--offline'], cwd=f'{HERE}/fastver', check=True)
        L = self.lib = ctypes.CDLL(LIB); L.ver_new.restype = ctypes.c_void_p; L.ver_new.argtypes = [_D] * 10 + [ctypes.c_size_t, _D]
        L.ver_check.argtypes = [ctypes.c_void_p, _D, _D, ctypes.c_size_t, _D, ctypes.c_double, ctypes.c_double, _D, _D, ctypes.c_size_t, ctypes.c_double, _D]
        c, r, li, it = [], [], [], []
        for k in range(SC.N_LINKS):
            rec = json.loads((Path(SC.SPHERE_DIR) / f'link{k}-spheres.json').read_text()); sp = (rec[0] if isinstance(rec, list) else rec)['spheres']
            for x in sp:
                c.append(x['origin']); r.append(float(x['radius'])); li.append(k); it.append(0.0)
        for x, y, z, rad in SC.TOOLS[tool]['spheres']:
            c.append([x, y, z]); r.append(rad); li.append(7); it.append(1.0)
        self.h = L.ver_new(_c(np.asarray(SC.MDH).reshape(-1)), _c(SC.LMT_LO), _c(SC.LMT_UP), _c(SC.TOOLS[tool]['tip']), _c(SC.TOOLS[tool]['axis']), _c(SC.AXIS_T), _c(np.asarray(c).reshape(-1)), _c(r), _c(li), _c(it), len(r),
                           _c([SC.PLANE_Z, SC.CLEAR, SC.GROUND_FROM_LINK])); self._tab = {}

    def verify(self, req, S, Q, tol_pos=0.003):
        t0 = time.perf_counter(); pat = req.pat
        if id(pat) not in self._tab:
            self._tab[id(pat)] = (_c(pat.s), _c(pat.xy.reshape(-1)))
        st, xy = self._tab[id(pat)]; o = np.zeros(12); S = _c(S); Q = _c(np.asarray(Q, float).reshape(-1)); n = len(S)
        res = dict(status='invalid', reason='incomplete', fail_s=0.0, n_out=n, path_length=float(req.length))
        if len(Q) != 7 * n:
            res['t_verify'] = time.perf_counter() - t0; return res
        tr = _c([req.k, req.R2[0, 0], req.R2[0, 1], req.R2[1, 0], req.R2[1, 1], req.c[0], req.c[1], req.length])
        self.lib.ver_check(self.h, st, xy, len(st), tr, math.radians(req.cone), V.DQ_MAX, S, Q, n, tol_pos, o); r = int(o[0]); res['reason'] = V.REASONS[r]; res['fail_s'] = float(o[1])
        if r != 1:
            res.update(status='valid' if r == 0 else 'invalid', n_checked=int(o[2]), n_refined=int(o[3]), max_pos_err=o[4], max_cone_deg=math.degrees(o[5]), min_joint_margin=o[6], min_pair_clear=o[7], min_table_clear=o[8], min_tool_table=o[9],
                       max_dq_out_deg=math.degrees(o[10]), joint_travel=o[11])
        res['t_verify'] = time.perf_counter() - t0
        return res
