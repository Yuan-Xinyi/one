"""E2 (plan, section 5: "record the actual rank of the task Jacobian, the dimension of the null space and the active
inequalities"): on the valid paths of the table pipeline (up to 8 attempts) for the 1280 requests of augment/e2.py.
Per level: the singular values of the level's equality rows A (k x 7; rows of the reference implementation, augment/levels.py)
at every fifth returned point, the numerical rank, and the share of the points at which an inequality is inside its barrier
band (cone used beyond 90 %, clearance below 5 cm, a joint within 10 % of its range from a limit, a free corner within 1 mm of
the table).  The rows mix lengths [m] and angles [rad] as the stepper uses them; the smallest singular value is given as it is.
    python -m augment.e2_rank          # -> augment/runs/e2/rank.json, rank.md          (CPU, torch on the CPU)
"""
import json, os
import numpy as np, torch
from . import e2 as E, scene as SC, fast as F, fastver as FV, planepipe as PP, plate as PT, levels as LV


def main():
    torch.set_num_threads(4); S = {}; W = ['| 层级 | 等式行数 | 有效路径 | 检查的路径点 | 数值秩低于行数的点 | 零空间维数 | 最小奇异值：中位数 / 最小的 1% / 最小 | 条件数的中位数 | 起作用的不等式（占路径点）：锥 / 间距 / 关节限位 / 自由角点贴桌面 |', '|' + '---|' * 9]
    lo, hi = np.asarray(SC.LMT_LO), np.asarray(SC.LMT_UP); PP.TABLE = 'radial'
    for lv in PT.LEVELS:
        rq = E.requests(lv); f = F.Fast('plate', lv); fv = FV.FastVer('plate', lv); m = LV.LModel(level=lv, device='cpu'); k = PT.NROW[lv]; sv = []; act = []; n_path = 0
        if lv == 'C4':
            from . import polar as PO
            PO.load(15.0); solve = lambda r: PO.solve(f, r, k_max=8, verifier=fv)
        else:
            PP.RD.load(15.0, 'plate', lv); PP.SH.load(15.0, 'plate', lv, 'radial'); solve = lambda r: PP.solve(f, r, k_max=8, sheets=True, ret='point', verifier=fv, table='radial')
        for r in rq:
            o = solve(r)
            if not o['valid']:
                continue
            n_path += 1; so, qo = o['path']; qs = qo[::5]; q = torch.as_tensor(qs); pk = m.lite(q); pt = torch.as_tensor(r.at(so[::5])[0]); dirs = torch.as_tensor(np.repeat(r.dir[None], len(qs), 0)) if lv == 'C4' else None
            A, _ = m.rows(q, pk, pt, dirs); sv.append(torch.linalg.svdvals(A).numpy())
            for x in qs:
                p = f.pack(x); act.append((p['ang'] > 0.9 * np.radians(r.cone), p['clear'] < 0.05, (np.minimum(x - lo, hi - x) / (hi - lo)).min() < 0.10, bool(len(PT.FREE[lv])) and p['ch'][[j - 1 for j in PT.FREE[lv]]].min() < 1e-3))
        sv = np.concatenate(sv); act = np.array(act); smin = sv[:, -1]; rank = (sv > 1e-6 * sv[:, :1]).sum(1); cond = sv[:, 0] / sv[:, -1]
        S[lv] = dict(rows=k, paths=n_path, points=int(len(sv)), rank_deficient=int((rank < k).sum()), null_dim=7 - k, smin=[float(np.median(smin)), float(np.percentile(smin, 1)), float(smin.min())], cond_median=float(np.median(cond)), active=[float(x) for x in act.mean(0)])
        W.append(f"| {lv} | {k} | {n_path} | {len(sv)} | {int((rank < k).sum())} | {7 - k} | {np.median(smin):.3f} / {np.percentile(smin, 1):.4f} / {smin.min():.5f} | {np.median(cond):.1f} | " + ' / '.join(f'{100 * x:.0f}%' for x in act.mean(0)) + ' |')
        print(W[-1], flush=True)
    json.dump(S, open(f'{E.OUT}/rank.json', 'w'), indent=1); open(f'{E.OUT}/rank.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))


if __name__ == '__main__':
    main()
