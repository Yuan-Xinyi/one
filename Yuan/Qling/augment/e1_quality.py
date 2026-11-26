"""Quality of the returned paths (plan, section 9): the table pipeline (third version, one attempt) against sequential trying
on the requests of a set that both solve.  Values of the verifier over the whole path of each request.
    AUG_SET=e1b python -m augment.e1_quality          # -> runs/<set>/quality_v3.json, quality_v3.md
"""
import json, math, os
import numpy as np
from . import task as T, scene as SC, fast as F, fastver as FV, fastpipe as FP, planepipe as PP

SET = os.environ.get('AUG_SET', 'e1b'); OUT = os.path.join(os.path.dirname(__file__), 'runs', SET); GROUPS = ('普通', '仅远位置', '仅大尺度', '联合极端')
KEYS = ('max_pos_err', 'max_cone_deg', 'min_joint_margin', 'min_pair_clear', 'min_table_clear', 'joint_travel', 'n_out')


def main():
    rq = dict(e1=T.e1_requests, e1b=T.e1b_requests, rep=T.rep_requests)[SET](); f = F.Fast(); fv = FV.FastVer(); n = len(rq); L = SC.L_REACH
    grp = np.array([2 * (r.a >= 4.0) + (math.hypot(r.c[0] - T.SRC_CENTRE[0], r.c[1] - T.SRC_CENTRE[1]) / L >= 0.30 - 1e-9) for r in rq]); ln = np.array([r.length for r in rq]); cone = np.array([r.cone for r in rq])
    A = {k: np.full(n, np.nan) for k in KEYS}; B = {k: np.full(n, np.nan) for k in KEYS}
    for i, r in enumerate(rq):
        o = PP.solve(f, r, k_max=1, sheets=True, ret='point', verifier=fv, table='radial'); s = FP.solve(f, r, verifier=fv, ik_iters=50)
        for d, x in ((A, o), (B, s)):
            if x['valid']:
                for k in KEYS:
                    d[k][i] = x['stats'][k]
    both = np.isfinite(A['max_pos_err']) & np.isfinite(B['max_pos_err']); S = dict(set=SET, n=n, both=int(both.sum())); np.savez_compressed(f'{OUT}/quality_v3.npz', group=grp, length=ln, **{f'table_{k}': v for k, v in A.items()}, **{f'seq_{k}': v for k, v in B.items()})
    def row(d, m):
        q = lambda x, p: float(np.percentile(x, p))
        return dict(pos_um=[1e6 * q(d['max_pos_err'][m], 50), 1e6 * q(d['max_pos_err'][m], 90)], cone_share=[q(d['max_cone_deg'][m] / cone[m], 50), q(d['max_cone_deg'][m] / cone[m], 90)], joint_margin=[q(d['min_joint_margin'][m], 50), q(d['min_joint_margin'][m], 10)],
                    pair_mm=[1e3 * q(d['min_pair_clear'][m], 50), 1e3 * q(d['min_pair_clear'][m], 10)], table_mm=[1e3 * q(d['min_table_clear'][m], 50), 1e3 * q(d['min_table_clear'][m], 10)],
                    travel=[q(d['joint_travel'][m] / ln[m], 50), q(d['joint_travel'][m] / ln[m], 90)], points_per_m=[q(d['n_out'][m] / ln[m], 50), q(d['n_out'][m] / ln[m], 90)])
    W = [f'两条流水线都有解的请求 {both.sum()} 个；每格是这些请求上的中位数 / 较差一侧的 10% 分位（最大误差、用掉的锥、关节行程、点数是 90% 分位）。', '',
         '| 组 | 方法 | 请求 | 工具点最大误差 (µm) | 最大倾角 / 锥半角 | 最小关节余量（占关节范围）| 最小连杆间距 (mm，上限 100) | 手臂离桌面 (mm) | 关节行程 (rad / 每米路径) | 返回的点数 / 每米路径 |', '|' + '---|' * 10]
    for name, m in [(GROUPS[g], both & (grp == g)) for g in range(4)] + [('全部', both)]:
        S[name] = {}
        for lab, d in (('查表只试一次', A), ('顺序尝试', B)):
            r = row(d, m); S[name][lab] = r
            W.append(f"| {name} | {lab} | {m.sum()} | {r['pos_um'][0]:.0f} / {r['pos_um'][1]:.0f} | {r['cone_share'][0]:.2f} / {r['cone_share'][1]:.2f} | {r['joint_margin'][0]:.3f} / {r['joint_margin'][1]:.3f} | {r['pair_mm'][0]:.0f} / {r['pair_mm'][1]:.0f} | {r['table_mm'][0]:.0f} / {r['table_mm'][1]:.0f} | {r['travel'][0]:.1f} / {r['travel'][1]:.1f} | {r['points_per_m'][0]:.0f} / {r['points_per_m'][1]:.0f} |")
    json.dump(S, open(f'{OUT}/quality_v3.json', 'w'), indent=1, ensure_ascii=False); open(f'{OUT}/quality_v3.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))


if __name__ == '__main__':
    main()
