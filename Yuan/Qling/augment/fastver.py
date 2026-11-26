"""ctypes wrapper of the compiled copy of the independent verifier (augment/fastver, Rust, no dependencies; its own forward
kinematics from the manufacturer's DH table, no code shared with the generator core).  augment/verify.py is the reference: the
compiled copy is used where the verification time is part of a measured budget, after augment/fastver_check.py has shown that it
returns the same verdicts.  Same result dictionary as verify.verify().
"""
import ctypes, json, math, os, subprocess, time
from pathlib import Path
import numpy as np
from . import scene as SC, verify as V, plate as PT

REASONS = V.REASONS + ('plane', 'heading')

HERE = os.path.dirname(os.path.abspath(__file__)); LIB = f'{HERE}/fastver/target/release/libaugver.so'
_D = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'); _c = lambda x: np.ascontiguousarray(x, dtype=np.float64)


class FastVer:
    def __init__(self, tool='marker', level=None):
        """level: 'C1' .. 'C4' for a tool with face corners (augment/plate.py): the checks of augment.levels.verify."""
        if not os.path.exists(LIB):
            subprocess.run(['cargo', 'build', '--release', '--offline'], cwd=f'{HERE}/fastver', check=True)
        L = self.lib = ctypes.CDLL(LIB); L.ver_new.restype = ctypes.c_void_p; L.ver_new.argtypes = [_D] * 10 + [ctypes.c_size_t, _D]
        L.ver_check_lv.argtypes = [ctypes.c_void_p, _D, _D, ctypes.c_size_t, _D, ctypes.c_double, ctypes.c_double, _D, _D, ctypes.c_size_t, ctypes.c_double, _D, _D]
        L.ver_set_level.argtypes = [ctypes.c_void_p, _D, ctypes.c_size_t, _D, ctypes.c_double, ctypes.c_double]
        c, r, li, it = [], [], [], []
        for k in range(SC.N_LINKS):
            rec = json.loads((Path(SC.SPHERE_DIR) / f'link{k}-spheres.json').read_text()); sp = (rec[0] if isinstance(rec, list) else rec)['spheres']
            for x in sp:
                c.append(x['origin']); r.append(float(x['radius'])); li.append(k); it.append(0.0)
        for x, y, z, rad in SC.TOOLS[tool]['spheres']:
            c.append([x, y, z]); r.append(rad); li.append(7); it.append(1.0)
        self.h = L.ver_new(_c(np.asarray(SC.MDH).reshape(-1)), _c(SC.LMT_LO), _c(SC.LMT_UP), _c(SC.TOOLS[tool]['tip']), _c(SC.TOOLS[tool]['axis']), _c(SC.AXIS_T), _c(np.asarray(c).reshape(-1)), _c(r), _c(li), _c(it), len(r),
                           _c([SC.PLANE_Z, SC.CLEAR, SC.GROUND_FROM_LINK])); self._tab = {}; self.level = level; self.nrow = 3
        if level is not None and 'pts' in SC.TOOLS[tool]:          # the tool spheres under the penetration test at this level: the body and the corners the level leaves free (as augment.levels.LBody)
            pts = np.asarray(SC.TOOLS[tool]['pts'], float); npt = len(pts); nt = len(SC.TOOLS[tool]['spheres']); tab = np.zeros(len(r)); self.nrow = PT.NROW[level]
            for j in range(nt):
                tab[len(r) - nt + j] = float(j >= npt or j in PT.FREE[level])
            L.ver_set_level(self.h, _c(pts[:3].reshape(-1)), self.nrow, _c(tab), PT.TOL_PLANE, PT.TOL_HEAD)

    def verify(self, req, S, Q, tol_pos=0.003):
        t0 = time.perf_counter(); pat = req.pat
        if id(pat) not in self._tab:
            self._tab[id(pat)] = (_c(pat.s), _c(pat.xy.reshape(-1)))
        st, xy = self._tab[id(pat)]; o = np.zeros(14); S = _c(S); Q = _c(np.asarray(Q, float).reshape(-1)); n = len(S)
        res = dict(status='invalid', reason='incomplete', fail_s=0.0, n_out=n, path_length=float(req.length))
        if len(Q) != 7 * n:
            res['t_verify'] = time.perf_counter() - t0; return res
        tr = _c([req.k, req.R2[0, 0], req.R2[0, 1], req.R2[1, 0], req.R2[1, 1], req.c[0], req.c[1], req.length])
        self.lib.ver_check_lv(self.h, st, xy, len(st), tr, math.radians(req.cone), V.DQ_MAX, S, Q, n, tol_pos, _c(req.dir if self.nrow == 6 else np.zeros(3)), o); r = int(o[0]); res['reason'] = REASONS[r]; res['fail_s'] = float(o[1])
        if r != 1:
            res.update(status='valid' if r == 0 else 'invalid', n_checked=int(o[2]), n_refined=int(o[3]), max_pos_err=o[4], max_cone_deg=math.degrees(o[5]), min_joint_margin=o[6], min_pair_clear=o[7], min_table_clear=o[8], min_tool_table=o[9],
                       max_dq_out_deg=math.degrees(o[10]), joint_travel=o[11])
            if self.nrow > 3:
                res.update(max_plane_res=float(o[12]), max_heading_deg=math.degrees(o[13]))
        res['t_verify'] = time.perf_counter() - t0
        return res
