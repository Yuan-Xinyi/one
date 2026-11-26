"""Statistics of the main-grid runs of a test set (plan, sections 9, 11 and 17): the table pipeline (third version) against
sequential trying on the same requests.
    AUG_SET=e1b python -m augment.e1_stats stats      # -> runs/<set>/stats_v3.json, stats_v3.md
    AUG_SET=e1b python -m augment.e1_stats mm         # the third version, one attempt, at the 1 mm position standard, reference verifier -> runs/<set>/mm_v3.json
    AUG_SET=e1b python -m augment.e1_stats fig        # -> reports/figs/cover_v3_<set>.png
Unit of the statistics: the source demonstration.  Per source the valid rate A (valid / requested) and the recall on the known
feasible requests R_ref (valid and known / known), then the mean over sources; 95 % intervals by a paired bootstrap over sources
(2000 resamples, numpy default_rng(0)).  Known feasible: a verified path from any source (reference implementation, reference
routes, sequential trying, the table pipeline itself).
"""
import json, math, os, pickle, sys, time
import numpy as np
from . import task as T, scene as SC

SET = os.environ.get('AUG_SET', 'e1b'); OUT = os.path.join(os.path.dirname(__file__), 'runs', SET); GROUPS = ('普通', '仅远位置', '仅大尺度', '联合极端'); NB = 2000
TAG = os.environ.get('AUG_TAG', 'plane_h10_q4_sheets_point_radial')


def reqs():
    return dict(e1=T.e1_requests, e1b=T.e1b_requests, e1rot=T.e1rot_requests, e1b5=lambda: T.e1b_cone_requests(5.0), e1b30=lambda: T.e1b_cone_requests(30.0), rep=T.rep_requests, e1c=T.e1c_requests)[SET]()


def load():
    rq = reqs(); n = len(rq); z = np.load(f'{OUT}/{TAG}.npz'); sq = np.load(f"{OUT}/{os.environ['AUG_SEQ']}.npz" if 'AUG_SEQ' in os.environ else (f'{OUT}/fast_cap50_pinned.npz' if os.path.exists(f'{OUT}/fast_cap50_pinned.npz') else f'{OUT}/fast_cap50.npz')); known = z['known'] | sq['valid']; src = {}
    import glob
    for g in glob.glob(f'{OUT}/plane_h10_q4_sheets_point*.npz') + glob.glob(f'{OUT}/fast_cap50*.npz'):          # every run of either pipeline on this set (other versions, other seeds): a verified path counts
        w = np.load(g); known = known | (w['known'] if 'known' in w.files else w['valid'])
    if os.path.exists(f'{OUT}/trial.npz'):
        w = np.load(f'{OUT}/trial.npz')['valid'].any(1); src['参考实现 128 个候选'] = int(w.sum()); known = known | w
    if os.path.exists(f'{OUT}/ext.npz'):          # requests the reference implementation solves with more candidates (512, 1024)
        e = np.load(f'{OUT}/ext.npz', allow_pickle=True); w = np.zeros(n, bool); w[e['todo'][(e['valid512'] > 0) | (e['valid1024'] > 0)]] = True; src['参考实现加到 1024 个候选（新增）'] = int(w.sum()); known = known | w
    for nm, lab in (('beam', '束搜索'), ('iklink', 'IKLink'), ('opt', '全路径优化')):
        if os.path.exists(f'{OUT}/ref_{nm}.pkl'):
            r = pickle.load(open(f'{OUT}/ref_{nm}.pkl', 'rb')); w = np.array([bool(r[i]['valid']) if i in r else False for i in range(n)]); src[lab] = int(w.sum()); known = known | w
    fam = sorted({(r.family, r.inst) for r in rq}); cl = np.array([fam.index((r.family, r.inst)) for r in rq]); L = SC.L_REACH
    grp = np.array([2 * (r.a >= 4.0) + (math.hypot(r.c[0] - T.SRC_CENTRE[0], r.c[1] - T.SRC_CENTRE[1]) / L >= 0.30 - 1e-9) for r in rq])
    M = {'顺序尝试': (sq['valid'], sq['t'], sq['attempts']), '查表只试一次': (z['valid1'], z['t1'], z['attempts1']), '查表至多 8 次': (z['valid8'], z['t8'], z['attempts8'])}
    return rq, known, src, cl, grp, M, z


def boot(per, rng):
    """per (n_sources, ...) -> 95 % interval of the mean over sources."""
    k = len(per); idx = rng.integers(0, k, (NB, k)); m = per[idx].mean(1); return [float(np.percentile(m, 2.5, axis=0)), float(np.percentile(m, 97.5, axis=0))]


def stats():
    rq, known, src, cl, grp, M, z = load(); n = len(rq); ns = cl.max() + 1; rng = np.random.default_rng(0); S = dict(set=SET, n=n, known=int(known.sum()), sources=src, n_sources=int(ns)); per = {}
    for nm, (v, t, att) in M.items():
        A = np.array([v[cl == k].mean() for k in range(ns)]); R = np.array([(v & known)[cl == k].sum() / max(known[cl == k].sum(), 1) for k in range(ns)]); per[nm] = (A, R, np.array([t[cl == k].sum() for k in range(ns)]))
        S[nm] = dict(valid=int(v.sum()), A=float(A.mean()), A_ci=boot(A, rng), R_ref=float(R.mean()), R_ci=boot(R, rng), pooled_recall=float((v & known).sum() / known.sum()), t_sum=float(t.sum()), attempts=int(att.sum()),
                     t_valid_ms=[1e3 * float(np.percentile(t[v], p)) for p in (50, 95, 100)], t_not_valid_ms=[1e3 * float(np.percentile(t[~v], p)) for p in (50, 95, 100)],
                     within={str(b): int((v & (t <= b)).sum()) for b in (0.005, 0.02, 0.1, 0.5, 2.0)}, by_group={GROUPS[g]: int(v[grp == g].sum()) for g in range(4)}, by_scale={f'{a:g}': int(v[np.array([r.a for r in rq]) == a].sum()) for a in T.SCALES})
    base = per['顺序尝试']
    for nm in ('查表只试一次', '查表至多 8 次'):
        A, R, tt = per[nm]; idx = rng.integers(0, ns, (NB, ns)); ratio = base[2][idx].sum(1) / tt[idx].sum(1)
        S[nm].update(dA=float((A - base[0]).mean()), dA_ci=boot(A - base[0], rng), dR=float((R - base[1]).mean()), dR_ci=boot(R - base[1], rng), speedup=float(base[2].sum() / tt.sum()), speedup_ci=[float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))],
                     only_sequential=int((M['顺序尝试'][0] & ~M[nm][0]).sum()), only_table=int((M[nm][0] & ~M['顺序尝试'][0]).sum()))
    ret = z['rejected1']; S['returned'] = dict(n=int(ret.sum()), of_known=int((ret & known).sum()), of_not_known=int((ret & ~known).sum()), not_known=int((~known).sum()))
    S['known_by_group'] = {GROUPS[g]: [int(known[grp == g].sum()), int((grp == g).sum())] for g in range(4)}; S['known_by_scale'] = {f'{a:g}': int(known[np.array([r.a for r in rq]) == a].sum()) for a in T.SCALES}
    ST = os.environ.get('AUG_STATS', 'stats_v3'); json.dump(S, open(f'{OUT}/{ST}.json', 'w'), indent=1, ensure_ascii=False); pc = lambda x: f'{100 * x:.1f}%'
    W = [f"请求 {n} 个，{ns} 条源示范；已知可行 {known.sum()} 个（" + '、'.join(f'{k} {v}' for k, v in src.items()) + '，以及两条流水线自己的有效输出）。', '',
         '| 方法 | 有效 | 有效率 A（对源示范平均，95% 区间）| 已知可行里的召回 R_ref | 完整尝试次数 | 总时间 (s) | 有效请求耗时 中位数 / 95% / 最大 (ms) | 其余请求耗时中位数 (ms) |', '|' + '---|' * 8]
    for nm in M:
        s = S[nm]; W.append(f"| {nm} | {s['valid']} | {pc(s['A'])}（{pc(s['A_ci'][0])}–{pc(s['A_ci'][1])}）| {pc(s['R_ref'])}（{pc(s['R_ci'][0])}–{pc(s['R_ci'][1])}）| {s['attempts']} | {s['t_sum']:.1f} | {s['t_valid_ms'][0]:.1f} / {s['t_valid_ms'][1]:.1f} / {s['t_valid_ms'][2]:.1f} | {s['t_not_valid_ms'][0]:.2f} |")
    W += ['', '| 与顺序尝试成对比较 | 有效率之差（百分点，95% 区间）| 召回之差 | 总时间之比 | 只有顺序尝试有解 | 只有查表有解 |', '|' + '---|' * 6]
    for nm in ('查表只试一次', '查表至多 8 次'):
        s = S[nm]; W.append(f"| {nm} | {100 * s['dA']:+.2f}（{100 * s['dA_ci'][0]:+.2f} 到 {100 * s['dA_ci'][1]:+.2f}）| {100 * s['dR']:+.2f}（{100 * s['dR_ci'][0]:+.2f} 到 {100 * s['dR_ci'][1]:+.2f}）| {s['speedup']:.1f} 倍（{s['speedup_ci'][0]:.1f}–{s['speedup_ci'][1]:.1f}）| {s['only_sequential']} | {s['only_table']} |")
    W += ['', f"未试走就返回：{S['returned']['n']} 个，其中已知可行 {S['returned']['of_known']} 个；没有已知可行见证的请求共 {S['returned']['not_known']} 个。", '',
          '| 单请求预算内拿到有效路径的请求数 | 5 ms | 20 ms | 0.1 s | 0.5 s | 2 s |', '|---|---|---|---|---|---|'] + [f"| {nm} | " + ' | '.join(str(S[nm]['within'][b]) for b in ('0.005', '0.02', '0.1', '0.5', '2.0')) + ' |' for nm in M]
    W += ['', '| 组 | 请求 | 已知可行 | ' + ' | '.join(M) + ' |', '|---|---|---|' + '---|' * len(M)] + [f"| {g} | {S['known_by_group'][g][1]} | {S['known_by_group'][g][0]} | " + ' | '.join(str(S[nm]['by_group'][g]) for nm in M) + ' |' for g in GROUPS]
    W += ['', '| 尺度 | 已知可行 | ' + ' | '.join(M) + ' |', '|---|---|' + '---|' * len(M)] + [f"| {a:g} | {S['known_by_scale'][f'{a:g}']} | " + ' | '.join(str(S[nm]['by_scale'][f'{a:g}']) for nm in M) + ' |' for a in T.SCALES]
    open(f'{OUT}/{ST}.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))


def mm():
    from . import fast as F, planepipe as PP
    rq = reqs(); f = F.Fast(); z = np.load(f'{OUT}/{TAG}.npz'); t0 = time.time(); res = [PP.solve(f, r, k_max=1, sheets=True, ret='point', verifier=None, tol_pos=0.001, table='radial') for r in rq]; ok = np.array([o['valid'] for o in res])
    S = dict(set=SET, n=len(rq), valid_3mm=int(z['valid1'].sum()), valid_1mm=int(ok.sum()), valid_3mm_not_1mm=int((z['valid1'] & ~ok).sum()), valid_1mm_not_3mm=int((ok & ~z['valid1']).sum()), rejected_by_verifier=int(sum(o['complete_invalid'] for o in res)), wall=time.time() - t0)
    json.dump(S, open(f'{OUT}/mm_v3.json', 'w'), indent=1); print(json.dumps(S))


def fig():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
    rq, known, src, cl, grp, M, z = load(); FIG = os.path.join(os.path.dirname(__file__), '..', 'reports', 'figs'); os.makedirs(FIG, exist_ok=True)
    for cand in ('Noto Sans CJK SC', 'Noto Sans CJK JP'):
        if any(x.name == cand for x in fm.fontManager.ttflist):
            plt.rcParams['font.family'] = cand; break
    INK, INK2, SURF = '#1f1f1d', '#6b6b66', '#fcfcfb'; rows = [('已知可行', known)] + [(nm, v[0]) for nm, v in M.items()]; a_ = np.array([r.a for r in rq]); cx = np.array([round(r.c[0] / SC.L_REACH, 2) for r in rq]); cy = np.array([round(r.c[1] / SC.L_REACH, 2) for r in rq])
    ns = cl.max() + 1; fig, axes = plt.subplots(len(rows), len(T.SCALES), figsize=(12.6, 2.05 * len(rows) + 1.0), facecolor=SURF); cmap = matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#f1efe8', '#b9d2ee', '#2a78d6', '#113a70'])
    for i, (nm, v) in enumerate(rows):
        for j, a in enumerate(T.SCALES):
            ax = axes[i, j]; G = np.array([[v[(a_ == a) & (cx == x) & (cy == y)].sum() for y in T.GRID_Y] for x in T.GRID_X]); ax.imshow(G[::-1], cmap=cmap, vmin=0, vmax=ns, aspect='equal')          # rows: x from far (top) to near (bottom); columns: y
            for xi in range(5):
                for yi in range(5):
                    g = G[::-1][xi, yi]; ax.text(yi, xi, str(g), ha='center', va='center', fontsize=8, color=SURF if g > 0.55 * ns else INK)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(f'尺度 {a:g}', fontsize=10.5, color=INK, pad=6)
            if j == 0:
                ax.set_ylabel(nm, fontsize=10.5, color=INK, rotation=0, ha='right', va='center', labelpad=8)
    fig.suptitle(f'每个位置上有通过验证路径的源示范条数（共 {ns} 条；每个小方块是一个目标中心，上远下近，左右是 y）', x=0.012, y=0.995, ha='left', fontsize=12.5, color=INK, fontweight='bold')
    fig.subplots_adjust(left=0.105, right=0.995, top=0.90, bottom=0.01, wspace=0.05, hspace=0.06); fig.savefig(f'{FIG}/cover_v3_{SET}.png', dpi=150, facecolor=SURF); print(f'{FIG}/cover_v3_{SET}.png')


if __name__ == '__main__':
    {'stats': stats, 'mm': mm, 'fig': fig}[sys.argv[1]]()
