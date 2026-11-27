"""Data of the illustrative figures of the extended abstract (Fig. 1 examples, Fig. 2 method): one development source (S-curve)
and a few requests answered by the formal pipeline (third version: radial table, configuration families), plus the table data drawn
in the method figure.  Illustration only, no statistics.
    python figdata.py          # run from this folder -> ../imgs/fig_data.npz
"""
import os
import numpy as np
import sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from augment import task as T, scene as SC, fast as F, fastver as FV, fastpipe as FP, planepipe as PP, radial as RD, sheets as SH, verify as V

L = SC.L_REACH; CONE = 15.0
REQS = [('source', 1, (0.55, 0.0), 0), ('x8 left', 8, (0.55, 0.20), 0), ('x8 rotated', 8, (0.55, 0.0), 90), ('x8 outward', 8, (0.85, 0.0), 0), ('x4', 4, (0.55, 0.20), 0), ('x2 far', 2, (0.40, -0.40), 90)]


def arm_xy(q):
    Tl = V.fk(np.asarray(q)[None])[0]; p = [Tl[i, :3, 3] for i in range(Tl.shape[0])]; tip = Tl[-1, :3, 3] + Tl[-1, :3, :3] @ np.asarray(SC.TOOLS['marker']['tip']); return np.array(p + [tip])


def main():
    f = F.Fast(); fv = FV.FastVer(); rd = RD.load(CONE); sh = SH.load(CONE, src='radial'); out = {}
    kw = dict(k_max=1, sheets=True, ret='point', verifier=fv, table='radial'); PP.solve(f, T.Request('s_curve', 0, 1.0, T.SRC_CENTRE, CONE, 0, 'dev'), **kw); names = []
    for k, (nm, a, c, psi) in enumerate(REQS):
        r = T.Request('s_curve', 0, a, (c[0] * L, c[1] * L), CONE, psi, 'dev'); t = min(PP.solve(f, r, **kw)['t_total'] for _ in range(5)); o = PP.solve(f, r, **kw); s = FP.solve(f, r, verifier=fv, ik_iters=50); P = r.at(r.sample())[0]; names.append(nm)
        out[f'P{k}'] = P; out[f'verdict{k}'] = o['verdict']; out[f't{k}'] = t; out[f'seq{k}'] = np.array([s['valid'], s['attempts'], s['t_total']], float)
        if o['valid']:
            out[f'Q{k}'] = o['path'][1]; out[f'arm{k}'] = np.stack([arm_xy(q) for q in (o['path'][1][0], o['path'][1][len(o['path'][1]) // 2], o['path'][1][-1])])
        ids, sm, qs = sh.query(P, k=8, partial=True, jump=True); out[f'fam{k}'] = ids; out[f'fam_margin{k}'] = sm
        i = np.floor((P[:, 0] - sh.x0) / SH.HS).astype(int); j = np.floor((P[:, 1] - sh.y0) / SH.HS).astype(int); ok = (i >= 0) & (i < sh.nx) & (j >= 0) & (j < sh.ny); out[f'cells{k}'] = np.unique(np.stack([i[ok], j[ok]], 1), axis=0)
        rb = np.floor(np.hypot(P[:, 0], P[:, 1]) / RD.HR).astype(int); out[f'bins{k}'] = np.unique(rb); print(nm, o['verdict'], 't %.2f ms' % (1e3 * t), 'families', ids[:3], 'seq', s['valid'], s['attempts'], '%.0f ms' % (1e3 * s['t_total']), 'bins', rb.min(), rb.max())
    fam = int(out['fam2'][0]); pts = [(0.20, 0.0), (0.34, 0.30), (0.34, -0.30), (0.50, 0.0), (0.58, 0.36), (0.58, -0.36), (0.72, 0.0)]; arms = []; used = []          # the family chosen for the rotated x8 request: its configurations at a few cells (method figure)
    for x, y in pts:
        i = int(np.floor((x - sh.x0) / SH.HS)); j = int(np.floor((y - sh.y0) / SH.HS))
        if sh.reached[fam, i, j]:
            arms.append(arm_xy(sh.Q[fam, i * sh.ny + j].astype(float))); used.append((x, y))
    out['fam_arms'] = np.stack(arms); out['fam_pts'] = np.array(used); print('family', fam, 'arms at', used)
    out['names'] = np.array(names); out['has'] = rd.has; out['HR'] = RD.HR; out['HS'] = SH.HS; out['x0'] = sh.x0; out['y0'] = sh.y0; out['reached'] = sh.reached; out['margin'] = sh.M.reshape(sh.reached.shape); out['cls'] = sh.cls
    out['area'] = np.array(SC.AREA); out['n_fam'] = len(sh.cls); np.savez_compressed(os.path.join(HERE, '..', 'imgs', 'fig_data.npz'), **out)


if __name__ == '__main__':
    main()
