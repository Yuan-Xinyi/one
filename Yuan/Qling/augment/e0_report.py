"""Tables and figures of E0 from the stage files of augment.e0.
    python -m augment.e0_report          # -> augment/runs/e0/tables.md, summary.json, fig_cover.png, fig_recall.png
A rate is the macro average over the six source demonstrations of the rate inside each source (sources without a request in the
denominator are left out); its interval is the 2.5-97.5 % range of 2000 resamples of the sources; the pooled count is given too.
"""
import json, os, pickle
import numpy as np
from . import task as T, scene as SC, verify as V, e0 as E, outer as O

OUT = E.OUT; TERM = ('complete', 'joint', 'cone', 'collision', 'step', 'tool')
TERM_ZH = dict(joint='关节到限位', cone='出锥', collision='非接触间距不足', step='步长细分到下限（数值）', tool='工具穿入桌面')
GROUPS = ('普通', '仅大尺度', '仅远位置', '联合极端'); KS = (1, 8, 32, 128)


def load():
    d = dict(rq=E.reqs()); rq = d['rq']; n = len(rq); L = SC.L_REACH; names = {tuple(np.round(v, 2)): k for k, v in T.E0_CENTRES.items()}
    d['fam'] = np.array([T.FAMILIES.index(r.family) for r in rq]); d['a'] = np.array([r.a for r in rq]); d['cone'] = np.array([r.cone for r in rq]); d['psi'] = np.array([r.psi for r in rq])
    d['cx'] = np.array([round(r.c[0] / L, 2) for r in rq]); d['cy'] = np.array([round(r.c[1] / L, 2) for r in rq]); d['src'] = np.array([T.FAMILIES.index(r.family) * 4 + r.inst for r in rq])          # source demonstration of a request
    d['centre'] = np.array([names.get((x, y), f'{x:.2f},{y:+.2f}') for x, y in zip(d['cx'], d['cy'])])
    big = d['a'] >= 4; far = np.hypot(d['cx'] - T.SRC_CENTRE[0] / L, d['cy'] - T.SRC_CENTRE[1] / L) >= 0.30 - 1e-9; d['group'] = np.where(big & far, 3, np.where(far, 2, np.where(big, 1, 0))); d['len'] = np.array([r.length for r in rq])
    for f in ('pool', 'trial', 'sel', 'critic', 'ext', 'sens', 'diag', 'warm', 'recheck'):
        p = f'{OUT}/{f}.npz'; d[f] = dict(np.load(p, allow_pickle=True)) if os.path.exists(p) else None
    d['ref'] = {k: pickle.load(open(f'{OUT}/ref_{k}.pkl', 'rb')) for k in ('iklink', 'opt', 'beam') if os.path.exists(f'{OUT}/ref_{k}.pkl')}
    return d


def rate(num, den, fam, rng, nb=2000):
    """Macro average over the sources (clusters `fam`) of num / den, its bootstrap interval over the sources, pooled counts."""
    ids = np.unique(fam); k = np.array([(num & den & (fam == s)).sum() for s in ids], float); m = np.array([(den & (fam == s)).sum() for s in ids], float)
    if m.sum() == 0:
        return None
    ok = m > 0; r = np.where(ok, k / np.maximum(m, 1), np.nan); idx = rng.integers(0, len(ids), (nb, len(ids))); b = np.nanmean(r[idx], 1)
    return 100 * np.nanmean(r), 100 * np.nanpercentile(b, 2.5), 100 * np.nanpercentile(b, 97.5), int(k.sum()), int(m.sum())


def cell(x, ci=False):
    if x is None:
        return '—'
    return f'{x[0]:.1f}（{x[3]}/{x[4]}）' + (f' [{x[1]:.1f}, {x[2]:.1f}]' if ci else '')


def topk(score, valid, n, k):
    out = np.zeros(len(n), bool)
    for i in range(len(n)):
        if n[i]:
            o = np.argsort(-score[i, :n[i]], kind='stable')[:k]; out[i] = valid[i, o].any()
    return out


def main():
    d = load(); rng = np.random.default_rng(0); fam, grp, cone = d['fam'], d['group'], d['cone']; N = len(fam); n = d['pool']['n']; tr = d['trial']; valid = tr['valid']; W = []; S = {}
    tk = {K: valid[:, :K].any(1) for K in KS}; solved = {128: tk[128]}; ex = d['ext']
    for K in (512, 1024):
        s = solved[128 if K == 512 else 512].copy()
        if ex is not None:
            s[ex['todo'][ex[f'valid{K}'] > 0]] = True
        solved[K] = s
    refs = {k: np.array([v[i]['valid'] for i in range(N)]) for k, v in d['ref'].items()}; wref = np.any(list(refs.values()), 0) if refs else np.zeros(N, bool)
    src = tr['src_valid']; known = wref | solved[1024] | src; allr = np.ones(N, bool); extreme = grp > 0
    cert = np.array([O.beyond(r) > 0 for r in d['rq']]); assert not (cert & known).any(), 'a request beyond the outer bound has a valid path'; S['certified_infeasible'] = int(cert.sum()); S['not_found'] = int((~known & ~cert).sum())
    S.update(n_req=N, pool_empty=int((n == 0).sum()), pool_partial=int(((n > 0) & (n < 128)).sum()), wref=int(wref.sum()), known=int(known.sum()), solved128=int(solved[128].sum()), solved1024=int(solved[1024].sum()),
             new_witness=int((solved[1024] & ~wref).sum()), wref_unsolved=int((wref & ~solved[1024]).sum()), **{f'wref_{k}': int(v.sum()) for k, v in refs.items()})

    # ---- table 1
    W.append('### 表 1　请求、候选池和参考集合（每格是请求数）\n')
    W.append('| 组 | 请求 | 候选池为空 | 候选池不满 128 | ' + ' | '.join({'iklink': 'IKLink 有见证', 'opt': '全路径优化有见证', 'beam': '束搜索有见证'}[k] for k in refs) + ' | W_ref（并集） | 流水线 128 个候选内有解 | 加到 1024 个有解 | 新增可行见证 | W_ref 里流水线没解出 | 已知可行 | 有证据不可行 | 尚未找到解 |\n|' + '---|' * (12 + len(refs)))
    for name, m in [(g, grp == i) for i, g in enumerate(GROUPS)] + [('极端合计', extreme), ('全部', allr)]:
        W.append(f"| {name} | {m.sum()} | {(m & (n == 0)).sum()} | {(m & (n > 0) & (n < 128)).sum()} | " + ' | '.join(str((m & v).sum()) for v in refs.values()) + f" | {(m & wref).sum()} | {(m & solved[128]).sum()} | {(m & solved[1024]).sum()} | {(m & solved[1024] & ~wref).sum()} | {(m & wref & ~solved[1024]).sum()} | {(m & known).sum()} | {(m & cert).sum()} | {(m & ~known & ~cert).sum()} |")
    W.append(f'\n说明：新增可行见证是流水线（至多 1024 个候选）有有效路径、三条参考路线都没有的请求。已知可行是任何来源有一条通过验证的路径。有证据不可行是路径上有点超出运动学外界（工具点离基座轴线的水平距离大于 {O.bound(5):.3f} m（5°）或 {O.bound(30):.3f} m（30°），见 `augment/outer.py`；这个外界不看关节范围和碰撞，所以偏松）。其余记尚未找到解。\n')

    # ---- table 2
    rows = [('Source-IK（一个构型）', src), ('随机 1 个（Try-1）', tk[1])]; sel = d['sel']; cr = d['critic']
    for k in (1, 8):
        if k == 8:
            rows.append(('随机前 8 个（Try-8）', tk[8]))
        rows.append((f'Margin 前 {k} 个', topk(sel['margin'], valid, n, k))); rows.append((f'Preview 前 {k} 个', topk(sel['preview'], valid, n, k)))
        if cr is not None:
            rows.append((f'Previous-Critic 前 {k} 个（超出其训练范围）', topk(cr['score'], valid, n, k)))
    rows += [('Try-32', tk[32]), ('Try-128（Best-of-128）', tk[128]), ('候选加到 512', solved[512]), ('候选加到 1024', solved[1024])]
    W.append('### 表 2　各种选起点的办法：完整有效率 A 和参考召回 R_ref（%，括号里是请求数，方括号是按源示范重采样的区间）\n')
    W.append('| 办法 | A，全部 432 个 | R_ref，全部 W_ref | 普通 | 仅大尺度 | 仅远位置 | 联合极端 | 极端合计 |\n|---|---|---|---|---|---|---|---|')
    selrows = []
    for name, ok in rows:
        selrows.append((name, rate(ok, wref & extreme, fam, rng)))
        W.append(f'| {name} | {cell(rate(ok, allr, fam, rng), True)} | {cell(rate(ok, wref, fam, rng))} | ' + ' | '.join(cell(rate(ok, wref & (grp == i), fam, rng)) for i in range(4)) + f' | {cell(rate(ok, wref & extreme, fam, rng), True)} |')
        S[name] = dict(A=rate(ok, allr, fam, rng), R_ext=rate(ok, wref & extreme, fam, rng))
    W.append('')

    # ---- table 3
    W.append('### 表 3　K–召回：前 K 个候选里有没有有效路径（极端请求，%）\n\n| 分母 | 锥 | 请求数 | K = 1 | 8 | 32 | 128 | 512 | 1024 |\n|---|---|---|---|---|---|---|---|---|'); kc = {}
    for dname, den in (('W_ref', wref), ('任何来源已知可行', known)):
        for cname, cm in (('5°', cone == 5), ('30°', cone == 30), ('合计', allr)):
            m = den & extreme & cm; vals = [rate(tk[K] if K <= 128 else solved[K], m, fam, rng) for K in (1, 8, 32, 128, 512, 1024)]; kc[(dname, cname)] = vals
            W.append(f'| {dname} | {cname} | {m.sum()} | ' + ' | '.join('—' if v is None else f'{v[0]:.1f}' for v in vals) + ' |')
    W.append('\n说明：分母取"任何来源已知可行"时，流水线自己用 1024 个候选找到的请求也在分母里，所以这一行在 K = 1024 处对流水线偏有利，只用来看曲线的形状。\n')

    # ---- table 4
    cen = list(T.E0_CENTRES); zh = dict(middle='中部', near='近基座', outer='外侧', left='左', right='右', corner='外侧角')
    W.append('### 表 4　尺度 × 位置：6 个图案里有有效路径的个数（流水线 128 个候选 / W_ref / 任何来源已知可行）\n')
    for c in (5, 30):
        W.append(f'**锥 {c}°**\n\n| 尺度 | ' + ' | '.join(zh[x] for x in cen) + ' |\n|---|' + '---|' * 6)
        for a in T.SCALES:
            W.append(f'| {a:g} | ' + ' | '.join((lambda m: f'{(m & solved[128]).sum()} / {(m & wref).sum()} / {(m & known).sum()}')((cone == c) & (d['a'] == a) & (d['centre'] == x)) for x in cen) + ' |')
        W.append('')

    # ---- table 5
    term = tr['term']; has = term >= 0; W.append('### 表 5　失败类型\n\n**没有有效路径的请求（128 个候选），按原因分**\n')
    W.append('| 组 | 没有有效路径 | 首点没有合法构型（候选池为空） | 有候选，全部在沿途中止 | 有走完的，但都没通过验证 | 其中 W_ref 里有见证 |\n|---|---|---|---|---|---|')
    comp = (term == 0).any(1)
    for name, m in [(g, grp == i) for i, g in enumerate(GROUPS)] + [('全部', allr)]:
        u = m & ~solved[128]; W.append(f'| {name} | {u.sum()} | {(u & (n == 0)).sum()} | {(u & (n > 0) & ~comp).sum()} | {(u & comp).sum()} | {(u & wref).sum()} |')
    W.append('\n**全部试走（每个候选一次），按结局分**\n\n| 结局 | 试走数 | 占比 | 中止时平均走到路径的 |\n|---|---|---|---|'); tot = has.sum()
    W.append(f'| 走完并通过验证 | {valid.sum()} | {100 * valid.sum() / tot:.1f}% | — |')
    for r_ in range(1, len(V.REASONS)):
        c_ = ((term == 0) & ~valid & (tr['reason'] == r_)).sum()
        if c_:
            W.append(f'| 走完但验证器拒绝（{V.REASONS[r_]}） | {c_} | {100 * c_ / tot:.2f}% | — |')
    for t_ in range(1, len(TERM)):
        m = term == t_
        if m.sum():
            W.append(f'| 沿途中止：{TERM_ZH[TERM[t_]]} | {m.sum()} | {100 * m.sum() / tot:.1f}% | {100 * tr["prog"][m].mean():.0f}% |')
    S['rows'] = int(tot); S['rows_valid'] = int(valid.sum()); S['complete_invalid'] = int(((term == 0) & ~valid).sum())
    W.append(f'\n说明：共 {tot} 次试走。修正层有至少一步守不住屏障的试走占 {100 * (tr["lay_fail"][has] > 0).mean():.1f}%。\n')

    # ---- table 6: cost
    fk = np.where(valid.any(1), valid.argmax(1) + 1, 0); sv = solved[128]; per_row = float(tr['t_trials']) / tot; tv = np.array([tr['t_verify'][i, fk[i] - 1] if fk[i] else np.nan for i in range(N)]); tpool = float(d['pool']['t_pool']) / N
    cost = tpool + fk * per_row + tv; W.append('### 表 6　成本\n')
    W.append(f'- 这次批量运行（GPU 一块 4090，验证 16 个进程）：候选池 {float(d["pool"]["t_pool"]):.0f} 秒；{tot} 次试走 {float(tr["t_trials"]):.0f} 秒，平均每次 {1e3 * per_row:.1f} ms；验证 {int((term == 0).sum())} 条走完的路径，墙钟 {float(tr["t_verify_wall"]):.0f} 秒，单条的验证时间中位数 {1e3 * np.nanmedian(tr["t_verify"][term == 0]):.0f} ms、最大 {1e3 * np.nanmax(tr["t_verify"][term == 0]):.0f} ms。')
    W.append(f'- 按顺序尝试、遇到首条有效路径即停的口径（每个请求：候选生成的均摊时间 + 尝试次数 × 每次试走的批量均摊时间 + 这条路径自己的验证时间）：有解的 {sv.sum()} 个请求里，尝试次数的中位数 {np.median(fk[sv]):.0f}、90% 分位 {np.percentile(fk[sv], 90):.0f}、最大 {fk[sv].max()}；'
             f'每条有效轨迹的成本中位数 {np.nanmedian(cost[sv]):.2f} 秒、90% 分位 {np.nanpercentile(cost[sv], 90):.2f} 秒。这是 GPU 批量的均摊数，不是单请求延迟；单请求在 CPU 上的实测见首批交付的成本表。')
    W.append('\n| 组 | 有解的请求 | 尝试次数：中位数 | 90% 分位 | 最大 | 只试 1 个就成的比例 |\n|---|---|---|---|---|---|')
    for name, m in [(g, grp == i) for i, g in enumerate(GROUPS)] + [('全部', allr)]:
        u = m & sv
        if u.sum():
            W.append(f'| {name} | {u.sum()} | {np.median(fk[u]):.0f} | {np.percentile(fk[u], 90):.0f} | {fk[u].max()} | {100 * (fk[u] == 1).mean():.0f}% |')
    W.append('')

    # ---- table 7: sensitivity
    if d['sens'] is not None:
        sn = d['sens']; names = [('ks0.6', '速率 0.625 rad/m（四分之一）'), (None, '速率 2.5 rad/m（主设定）'), ('ks10', '速率 10 rad/m'), ('ks40', '速率 40 rad/m'), ('norule', '不用裕度上升律（最小范数跟踪加修正层）'), ('nolayer', '不用修正层（只有裕度上升律）'), ('none', '两者都不用（最小范数跟踪）')]
        W.append('### 表 7　沿途控制的敏感度（同一批 128 个候选；不进主表）\n\n| 设定 | 走完的试走（生成端自报） | 128 个候选内有解的请求（全部） | R_ref，极端合计 | 逐条验证时被拒绝的 |\n|---|---|---|---|---|')
        for key, name in names:
            if key is not None and f'{key}/term' not in sn:
                continue
            t_ = term if key is None else sn[f'{key}/term']; ok = valid.any(1) if key is None else sn[f'{key}/solved']; rej = int(((term == 0) & ~valid).sum()) if key is None else int(sn[f'{key}/rejected'])
            W.append(f'| {name} | {(t_ == 0).sum()}（{100 * (t_ == 0).sum() / tot:.1f}%） | {ok.sum()} | {cell(rate(ok, wref & extreme, fam, rng))} | {rej} |'); S[f'sens_{key}'] = int(ok.sum())
        W.append('\n说明：主设定的每条走完的路径都过了验证器；其余各行每个请求按候选顺序验证走完的路径，直到有一条通过为止。\n')

    # ---- table 8: diagnostics
    dg = d['diag']
    if dg is not None:
        W.append('### 表 8　诊断\n')
        if len(dg['wstart_req']):
            W.append(f"- W_ref 里有见证、流水线（至多 1024 个候选）没解出的请求有 {len(dg['wstart_req'])} 个。从见证的首个构型出发跑便宜规则：{int(dg['wstart_valid'].sum())} 个走完并通过验证；没走完的平均走到路径的 {100 * dg['wstart_prog'][~dg['wstart_valid']].mean() if (~dg['wstart_valid']).any() else 0:.0f}%。")
        else:
            W.append('- W_ref 里没有流水线（至多 1024 个候选）解不出的请求，所以"从见证起点跑便宜规则"这一项没有对象。')
        pw = dg['pw_legal']; nn = len(dg['pw_req'])
        if nn:
            g_ = grp[dg['pw_req']]; bad = (pw == 0).any(1)
            W.append(f'- 任何来源都没有有效路径的请求有 {nn} 个。沿路径取 16 个点、每点 2048 次投影：{int(bad.sum())} 个请求至少有一个点采不到合法构型（其中 {int((pw == 0).all(1).sum())} 个是 16 个点都采不到），{int((~bad).sum())} 个请求每个点都采到了合法构型。这只是采样的结果，不是不可行的证明。')
            W.append('\n| 组 | 没有任何有效路径 | 至少一个点采不到合法构型 | 每个点都采到 |\n|---|---|---|---|')
            for i, g in enumerate(GROUPS):
                W.append(f'| {g} | {(g_ == i).sum()} | {(bad & (g_ == i)).sum()} | {(~bad & (g_ == i)).sum()} |')
            S['none'] = nn; S['none_pointwise_gap'] = int(bad.sum())
            if 'fr_legal' in dg:
                fr = dg['fr_legal']; L_ = d['len'][dg['pw_req']]; z1, z3 = fr[:, 0] == 0, fr[:, 1] == 0; empty0 = d['pool']['n'][dg['pw_req']] == 0
                W.append(f"\n- 束搜索在这 {nn} 个请求上停下的位置：平均走到路径的 {100 * np.mean(dg['fr_reach'] / L_):.0f}%（首层就没有节点的 {int((dg['fr_first'] == 0).sum())} 个）。在停下的位置往前 1 cm 和 3 cm 处各做 8192 次投影：往前 1 cm 处一个合法构型都采不到的有 {int(z1.sum())} 个，往前 3 cm 处采不到的有 {int(z3.sum())} 个，两处都能采到的有 {int((~z1 & ~z3).sum())} 个。")
                S['frontier_none_1cm'] = int(z1.sum()); S['frontier_none_3cm'] = int(z3.sum()); S['frontier_both_legal'] = int((~z1 & ~z3).sum())
        W.append('')
    open(f'{OUT}/tables.md', 'w').write('\n'.join(W) + '\n'); json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1, ensure_ascii=False, default=lambda o: None if o is None else list(o))
    figures(d, solved, wref, known, kc, selrows); print('\n'.join(W))


def figures(d, solved, wref, known, kc, selrows):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
    plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'font.size': 9, 'axes.unicode_minus': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
                         'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': GRID})
    seq = LinearSegmentedColormap.from_list('seq', ['#f3f7fd', '#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b'])          # one hue, light to dark
    cen = list(T.E0_CENTRES); zh = dict(middle='中部', near='近基座', outer='外侧', left='左', right='右', corner='外侧角'); cone = d['cone']
    # figure 1: coverage maps (rows: cone; columns: pipeline with 128 candidates, reference set, known feasible)
    fig, axs = plt.subplots(2, 3, figsize=(10.2, 6.0), gridspec_kw=dict(wspace=0.08, hspace=0.22)); cols = (('流水线，128 个候选', solved[128]), ('参考集合 W_ref', wref), ('任何来源已知可行', known))
    for i, c in enumerate((5, 30)):
        for j, (name, ok) in enumerate(cols):
            ax = axs[i, j]; M = np.array([[((cone == c) & (d['a'] == a) & (d['centre'] == x) & ok).sum() for x in cen] for a in T.SCALES]); ax.imshow(M, cmap=seq, vmin=0, vmax=6, aspect='auto')
            for u in range(6):
                for v in range(6):
                    ax.text(v, u, str(M[u, v]), ha='center', va='center', color=SURF if M[u, v] >= 4 else INK, fontsize=9)
            ax.set_xticks(range(6)); ax.set_xticklabels([zh[x] for x in cen]); ax.set_yticks(range(6)); ax.set_yticklabels([f'{a:g}' for a in T.SCALES] if j == 0 else []); ax.tick_params(length=0)
            ax.set_xticks(np.arange(0.5, 5), minor=True); ax.set_yticks(np.arange(0.5, 5), minor=True); ax.grid(which='minor', color=SURF, linewidth=2); ax.tick_params(which='minor', length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(name, fontsize=10, color=INK, pad=8)
            if j == 0:
                ax.set_ylabel(f'锥 {c}°\n尺度（倍）')
    fig.suptitle('尺度 × 位置：6 个图案里有有效路径的个数', x=0.125, ha='left', fontsize=11, y=0.97); fig.savefig(f'{OUT}/fig_cover.png'); plt.close(fig)
    # figure 2: left, K-recall of the random order on the extreme requests of W_ref (one line per cone); right, the start rules at 1 and at 8 candidates
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw=dict(wspace=0.42, width_ratios=[1.0, 1.15])); xs = np.arange(6); col = {'5°': '#2a78d6', '30°': '#eb6834'}; mk = {'5°': 'o', '30°': 's'}; ax = axs[0]
    for cname in ('5°', '30°'):
        y = [np.nan if v is None else v[0] for v in kc[('W_ref', cname)]]; ax.plot(xs, y, color=col[cname], linewidth=2, marker=mk[cname], markersize=7, markeredgecolor=SURF, markeredgewidth=1.5, label=f'锥 {cname}', solid_capstyle='round')
        ax.annotate(f'{y[0]:.0f}', (xs[0], y[0]), xytext=(-9, 5 if cname == '30°' else -5), textcoords='offset points', va='center', ha='right', color=INK, fontsize=9)
    ax.annotate('100', (xs[-1], 100), xytext=(9, 0), textcoords='offset points', va='center', color=INK, fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(['1', '8', '32', '128', '512', '1024']); ax.set_xlabel('按随机次序试的候选个数 K'); ax.set_ylim(0, 105); ax.set_xlim(-0.7, 5.7); ax.grid(axis='y', color=GRID, linewidth=1); ax.set_axisbelow(True); ax.tick_params(length=0)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.set_ylabel('有有效路径的请求（%）'); ax.legend(frameon=False, loc='lower right'); ax.set_title('前 K 个候选里有有效路径', fontsize=10, loc='left', color=INK)
    ax = axs[1]; lab = [('Source-IK', 'Source-IK（一个构型）', None), ('随机次序', '随机 1 个（Try-1）', '随机前 8 个（Try-8）'), ('Margin', 'Margin 前 1 个', 'Margin 前 8 个'), ('Preview', 'Preview 前 1 个', 'Preview 前 8 个'),
                        ('Previous-Critic', 'Previous-Critic 前 1 个（超出其训练范围）', 'Previous-Critic 前 8 个（超出其训练范围）')]; rd = dict(selrows); lab = [x for x in lab if x[1] in rd]; ys = np.arange(len(lab))[::-1]
    for (name, k1, k8), yy in zip(lab, ys):
        v1 = rd[k1][0]; v8 = rd[k8][0] if k8 else None
        if v8 is not None:
            ax.plot([v1, v8], [yy, yy], color=GRID, linewidth=2, zorder=1, solid_capstyle='round'); ax.plot(v8, yy, marker='s', color='#eb6834', markersize=8, markeredgecolor=SURF, markeredgewidth=1.5, linestyle='none', zorder=3, label='前 8 个' if yy == ys[1] else None)
            ax.annotate(f'{v8:.1f}', (v8, yy), xytext=(0, 9), textcoords='offset points', ha='center', color=INK, fontsize=8.5)
        ax.plot(v1, yy, marker='o', color='#2a78d6', markersize=8, markeredgecolor=SURF, markeredgewidth=1.5, linestyle='none', zorder=3, label='前 1 个' if yy == ys[1] else None)
        ax.annotate(f'{v1:.1f}', (v1, yy), xytext=(0, -14), textcoords='offset points', ha='center', color=INK, fontsize=8.5)
    ax.set_yticks(ys); ax.set_yticklabels([x[0] for x in lab]); ax.set_xlim(60, 102); ax.set_ylim(-0.7, len(lab) - 0.3); ax.grid(axis='x', color=GRID, linewidth=1); ax.set_axisbelow(True); ax.tick_params(length=0)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel('有有效路径的请求（%）；横轴从 60 起'); hd, lb_ = ax.get_legend_handles_labels(); od = sorted(range(len(lb_)), key=lambda i: lb_[i]); ax.legend([hd[i] for i in od], [lb_[i] for i in od], frameon=False, loc='lower left', ncol=2); ax.set_title('选起点的办法', fontsize=10, loc='left', color=INK)
    fig.suptitle('极端请求上的参考召回（分母是 W_ref 里的极端请求）', x=0.07, ha='left', fontsize=11, y=1.03); fig.savefig(f'{OUT}/fig_recall.png'); plt.close(fig)


if __name__ == '__main__':
    main()
