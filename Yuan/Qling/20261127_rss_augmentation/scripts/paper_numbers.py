"""Numbers of the extended abstract, pooled from the stored results of the formal runs (nothing is run here).
    python paper_numbers.py          # run from this folder -> numbers.json and a printed summary
Per test batch (e1b, e1, e1c; 3600 requests each, cone 15 deg): known feasible, valid outputs and times of sequential trying and of
the table pipeline (first start; up to eight starts), requests returned without a trial; per (scale, centre) cell the number of the
24 patterns that are known feasible (the 'place, not pattern' statistic); the same per cell for the valid outputs.
"""
import importlib, json, os
import numpy as np

import sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); SETS = ('e1', 'e1b', 'e1c')


def load(name):
    os.environ['AUG_SET'] = name
    from augment import e1_stats as ES
    importlib.reload(ES); rq, known, src, cl, grp, M, z = ES.load(); keys = list(M)
    return dict(rq=rq, known=known, cl=cl, grp=grp, seq=M[keys[0]], one=M[keys[1]], eight=M[keys[2]], ret=z['rejected1'], src=src)


def main():
    from augment import task as T, scene as SC
    out = {}; tot = dict(n=0, known=0, seq=0, one=0, eight=0, ret=0, ret_known=0, t_seq=0.0, t_one=0.0, t_eight=0.0, att_seq=0, att_one=0, att_eight=0); cells = []; grid = {}
    for s in SETS:
        d = load(s); rq = d['rq']; n = len(rq); kn = d['known']; a = np.array([r.a for r in rq]); cx = np.array([round(r.c[0] / SC.L_REACH, 2) for r in rq]); cy = np.array([round(r.c[1] / SC.L_REACH, 2) for r in rq])
        o = dict(n=n, known=int(kn.sum()), seq=int(d['seq'][0].sum()), one=int(d['one'][0].sum()), eight=int(d['eight'][0].sum()), ret=int(d['ret'].sum()), ret_known=int((d['ret'] & kn).sum()),
                 t_seq=float(d['seq'][1].sum()), t_one=float(d['one'][1].sum()), t_eight=float(d['eight'][1].sum()), att_seq=int(d['seq'][2].sum()), att_one=int(d['one'][2].sum()), att_eight=int(d['eight'][2].sum()),
                 one_of_known=int((d['one'][0] & kn).sum()), eight_of_known=int((d['eight'][0] & kn).sum()), seq_of_known=int((d['seq'][0] & kn).sum()), sources=d['src'])
        out[s] = o
        for k in tot:
            tot[k] += o[k]
        for sa in T.SCALES:
            for x in T.GRID_X:
                for y in T.GRID_Y:
                    m = (a == sa) & (cx == round(x, 2)) & (cy == round(y, 2)); assert m.sum() == 24, (s, sa, x, y, m.sum())
                    cells.append((s, sa, x, y, int(kn[m].sum()), int(d['one'][0][m].sum()), int(d['seq'][0][m].sum())))
                    g = grid.setdefault((sa, x, y), [0, 0, 0, 0]); g[0] += 24; g[1] += int(kn[m].sum()); g[2] += int(d['one'][0][m].sum()); g[3] += int(d['eight'][0][m].sum())
    C = np.array([c[4] for c in cells]); una = int(((C == 0) | (C == 24)).sum()); maj = int(np.maximum(C, 24 - C).sum())
    G = np.array([v[1] for v in grid.values()]); una72 = int(((G == 0) | (G == 72)).sum())
    out['pooled'] = dict(tot, share_one=tot['one'] / tot['known'], share_eight=tot['eight'] / tot['known'], share_seq=tot['seq'] / tot['known'], ms_one=1e3 * tot['t_one'] / tot['n'], ms_eight=1e3 * tot['t_eight'] / tot['n'], ms_seq=1e3 * tot['t_seq'] / tot['n'],
                         att_per_req_eight=tot['att_eight'] / (tot['n'] - tot['ret']), att_per_req_one=tot['att_one'] / (tot['n'] - tot['ret']))
    out['place'] = dict(cells=len(cells), unanimous=una, share_unanimous=una / len(cells), requests_equal_to_cell_majority=maj, share_majority=maj / (24 * len(cells)), cells_pooled=len(grid), unanimous_pooled_72=una72,
                        mixed=sorted([(c[0], c[1], c[2], c[3], c[4]) for c in cells if 0 < c[4] < 24], key=lambda c: (c[1], c[2], c[3])))
    out['grid'] = [[sa, x, y] + v for (sa, x, y), v in sorted(grid.items())]
    json.dump(out, open(os.path.join(HERE, 'numbers.json'), 'w'), indent=1)
    for s in SETS + ('pooled',):
        o = out[s]; print(s, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k != 'sources'})
    p = out['place']; print('place:', {k: v for k, v in p.items() if k != 'mixed'}); print('mixed cells (set, scale, x, y, feasible of 24):', len(p['mixed']))
    for c in p['mixed']:
        print('  ', c)


if __name__ == '__main__':
    main()
