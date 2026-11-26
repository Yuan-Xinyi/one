"""Tables and figures of E1 (first round) from the stage files of augment.e0 run with AUG_SET=e1, and the rotation subset.
    AUG_SET=e1 python -m augment.e1_report          # -> augment/runs/e1/tables.md, summary.json, fig_cover.png, fig_budget.png
A rate is the macro average over the source demonstrations of the rate inside each source; its interval is the 2.5-97.5 % range
of 2000 resamples of the sources; a difference of two rates uses the same resamples for both (paired); pooled counts are given too.
"""
import json, os, pickle
import numpy as np
from . import task as T, scene as SC, verify as V, e0 as E, outer as O
from .e0_report import load, rate, cell, topk, TERM, TERM_ZH, GROUPS

OUT = E.OUT


def diff(a, b, den, clu, nb=2000, seed=1):
    """Paired difference of the rates of a and b over den (macro over the sources): value, interval."""
    ids = np.unique(clu); m = np.array([(den & (clu == s)).sum() for s in ids], float); ok = m > 0
    ra = np.where(ok, np.array([(a & den & (clu == s)).sum() for s in ids]) / np.maximum(m, 1), np.nan); rb = np.where(ok, np.array([(b & den & (clu == s)).sum() for s in ids]) / np.maximum(m, 1), np.nan)
    idx = np.random.default_rng(seed).integers(0, len(ids), (nb, len(ids))); d = np.nanmean((ra - rb)[idx], 1)
    return 100 * np.nanmean(ra - rb), 100 * np.nanpercentile(d, 2.5), 100 * np.nanpercentile(d, 97.5)


def main():
    d = load(); rng = np.random.default_rng(0); clu, grp = d['src'], d['group']; N = len(clu); n = d['pool']['n']; tr = d['trial']; valid = tr['valid']; W = []; S = {}; KS = (1, 8, 32, 128)
    tk = {K: valid[:, :K].any(1) for K in KS}; solved = {128: tk[128]}; ex = d['ext']
    for K in (512, 1024):
        s = solved[128 if K == 512 else 512].copy()
        if ex is not None:
            s[ex['todo'][ex[f'valid{K}'] > 0]] = True
        solved[K] = s
    refs = {k: np.array([v[i]['valid'] for i in range(N)]) for k, v in d['ref'].items()}; wref = np.any(list(refs.values()), 0) if refs else np.zeros(N, bool); src = tr['src_valid']
    known = wref | solved[1024] | src; allr = np.ones(N, bool); extreme = grp > 0; cert = np.array([O.beyond(r) > 0 for r in d['rq']]); assert not (cert & known).any()
    S.update(n_req=N, sources=int(len(np.unique(clu))), pool_empty=int((n == 0).sum()), wref=int(wref.sum()), known=int(known.sum()), solved128=int(solved[128].sum()), solved1024=int(solved[1024].sum()), new_witness=int((solved[1024] & ~wref).sum()),
             wref_unsolved=int((wref & ~solved[1024]).sum()), certified=int(cert.sum()), not_found=int((~known & ~cert).sum()), **{f'wref_{k}': int(v.sum()) for k, v in refs.items()})
    gl = [(g, grp == i) for i, g in enumerate(GROUPS)] + [('极端合计', extreme), ('全部', allr)]; rn = {'iklink': 'IKLink 有见证', 'opt': '全路径优化有见证', 'beam': '束搜索有见证'}

    W.append('### 表 1　请求、候选池和参考集合（每格是请求数）\n')
    W.append('| 组 | 请求 | 候选池为空 | ' + ' | '.join(rn[k] for k in refs) + ' | W_ref（并集） | 流水线 128 个候选内有解 | 加到 1024 个有解 | 新增可行见证 | W_ref 里流水线没解出 | 已知可行 | 有证据不可行 | 尚未找到解 |\n|' + '---|' * (11 + len(refs)))
    for name, m in gl:
        W.append(f"| {name} | {m.sum()} | {(m & (n == 0)).sum()} | " + ' | '.join(str((m & v).sum()) for v in refs.values()) + f" | {(m & wref).sum()} | {(m & solved[128]).sum()} | {(m & solved[1024]).sum()} | {(m & solved[1024] & ~wref).sum()} | {(m & wref & ~solved[1024]).sum()} | {(m & known).sum()} | {(m & cert).sum()} | {(m & ~known & ~cert).sum()} |")
    W.append('')

    rows = [('Source-IK（一个构型，同一个执行器）', src)]; wm = d['warm']; sel = d['sel']; cr = d['critic']
    if wm is not None:
        rows += [('逐帧复用：Source-IK 起点，最小范数跟踪加修正层', wm['layer_valid']), ('逐帧复用：Source-IK 起点，最小范数跟踪（不带修正层）', wm['plain_valid'])]
    rows.append(('随机 1 个（Try-1）', tk[1]))
    for k in (1, 8):
        if k == 8:
            rows.append(('随机前 8 个（Try-8）', tk[8]))
        rows.append((f'Margin 前 {k} 个', topk(sel['margin'], valid, n, k))); rows.append((f'Preview 前 {k} 个', topk(sel['preview'], valid, n, k)))
        if cr is not None:
            rows.append((f'Previous-Critic 前 {k} 个（超出其训练范围）', topk(cr['score'], valid, n, k)))
    rows += [('Try-32', tk[32]), ('待测流水线：至多 128 个候选', tk[128]), ('候选加到 1024', solved[1024])]
    if 'iklink' in refs:
        rows.append(('IKLink（零重构的规划）', refs['iklink']))
    W.append('### 表 2　完整有效率 A 和参考召回 R_ref（%，括号里是请求数，方括号是按源示范重采样的区间）；最后一列是和待测流水线的配对差（A，百分点）\n')
    W.append('| 办法 | A，全部 | R_ref，全部 W_ref | 普通 | 仅大尺度 | 仅远位置 | 联合极端 | 极端合计 | A 之差：办法 − 待测流水线 |\n|---|---|---|---|---|---|---|---|---|')
    for name, ok in rows:
        dv = diff(ok, tk[128], allr, clu)
        W.append(f'| {name} | {cell(rate(ok, allr, clu, rng), True)} | {cell(rate(ok, wref, clu, rng))} | ' + ' | '.join(cell(rate(ok, wref & (grp == i), clu, rng)) for i in range(4)) + f' | {cell(rate(ok, wref & extreme, clu, rng), True)} | {dv[0]:+.1f} [{dv[1]:+.1f}, {dv[2]:+.1f}] |')
        S[name] = dict(A=rate(ok, allr, clu, rng), R_ext=rate(ok, wref & extreme, clu, rng), dA=dv)
    W.append('')

    W.append('### 表 3　K–召回：前 K 个候选里有没有有效路径（%）\n\n| 分母 | 请求数 | K = 1 | 8 | 32 | 128 | 512 | 1024 |\n|---|---|---|---|---|---|---|---|'); kc = {}
    for dname, den in (('W_ref，极端请求', wref & extreme), ('W_ref，全部', wref), ('任何来源已知可行，极端请求', known & extreme)):
        vals = [rate(tk[K] if K <= 128 else solved[K], den, clu, rng) for K in (1, 8, 32, 128, 512, 1024)]; kc[dname] = vals
        W.append(f'| {dname} | {den.sum()} | ' + ' | '.join('—' if v is None else f'{v[0]:.1f}' for v in vals) + ' |')
    W.append('')

    xs, ys = np.unique(d['cx']), np.unique(d['cy']); per = int(round(N / (len(np.unique(d['a'])) * len(np.unique(d['centre'])) * len(np.unique(d['cone'])))))
    W.append(f'### 表 4　尺度 × 位置：每格 {per} 条源示范里有有效路径的条数（流水线 128 个候选 / W_ref / 任何来源已知可行）；行是 x/L，列是 y/L\n')
    for a in np.unique(d['a']):
        W.append(f'**{a:g} 倍**\n\n| x/L ＼ y/L | ' + ' | '.join(f'{y:+.2f}' for y in ys) + ' |\n|---|' + '---|' * len(ys))
        for x in xs:
            cells = []
            for y in ys:
                m = (d['a'] == a) & (d['cx'] == x) & (d['cy'] == y); cells.append(f'{(m & solved[128]).sum()} / {(m & wref).sum()} / {(m & known).sum()}' if m.any() else '—')
            W.append(f'| {x:.2f} | ' + ' | '.join(cells) + ' |')
        W.append('')

    term = tr['term']; has = term >= 0; comp = (term == 0).any(1); tot = has.sum(); W.append('### 表 5　失败类型\n\n| 组 | 128 个候选内没有有效路径 | 首点没有合法构型 | 有候选，全部在沿途中止 | 有走完的，但都没通过验证 | 其中 W_ref 里有见证 | 其中有证据不可行 |\n|---|---|---|---|---|---|---|')
    for name, m in [(g, grp == i) for i, g in enumerate(GROUPS)] + [('全部', allr)]:
        u = m & ~solved[128]; W.append(f'| {name} | {u.sum()} | {(u & (n == 0)).sum()} | {(u & (n > 0) & ~comp).sum()} | {(u & comp).sum()} | {(u & wref).sum()} | {(u & cert).sum()} |')
    W.append('\n| 试走的结局 | 试走数 | 占比 | 中止时平均走到路径的 |\n|---|---|---|---|'); W.append(f'| 走完并通过验证 | {valid.sum()} | {100 * valid.sum() / tot:.1f}% | — |')
    for r_ in range(1, len(V.REASONS)):
        c_ = ((term == 0) & ~valid & (tr['reason'] == r_)).sum()
        if c_:
            W.append(f'| 走完但验证器拒绝（{V.REASONS[r_]}） | {c_} | {100 * c_ / tot:.2f}% | — |')
    for t_ in range(1, len(TERM)):
        m = term == t_
        if m.sum():
            W.append(f'| 沿途中止：{TERM_ZH[TERM[t_]]} | {m.sum()} | {100 * m.sum() / tot:.1f}% | {100 * tr["prog"][m].mean():.0f}% |')
    S['rows'] = int(tot); S['complete_invalid'] = int(((term == 0) & ~valid).sum()); W.append('')

    # budgets: the lean pipeline, one thread
    fz = {c: (np.load(f'{OUT}/fast{c}.npz'), json.load(open(f'{OUT}/fast{c}.json'))) for c in ('_cap50', '') if os.path.exists(f'{OUT}/fast{c}.npz')}
    if fz:
        W.append('### 表 6　预算内有解的请求（精简实现，单线程，从接到请求到验证结束）\n\n| 首点投影的迭代上限 | 预算 | A，全部 | R_ref，全部 W_ref | R_ref，极端合计 | 和参考实现判定相同的请求 |\n|---|---|---|---|---|---|')
        for c, (z, js) in fz.items():
            for bud in (0.1, 0.5, 2.0, np.inf):
                ok = z['valid'] & (z['t'] <= bud)
                W.append(f"| {50 if c else 300} | {'不限' if np.isinf(bud) else f'{bud:g} 秒'} | {cell(rate(ok, allr, clu, rng), True)} | {cell(rate(ok, wref, clu, rng))} | {cell(rate(ok, wref & extreme, clu, rng), True)} | {js['same_verdict']} / {N} |")
            S[f'fast{c}'] = js
        z, js = next(iter(fz.values())); t = z['t']; ok = z['valid']
        W.append(f"\n单请求耗时（迭代上限 {50 if '_cap50' in fz else 300}）：有解的请求中位数 {1e3 * np.median(t[ok]):.1f} ms，95% 分位 {1e3 * np.percentile(t[ok], 95):.0f} ms，最大 {1e3 * t[ok].max():.0f} ms；没有解的请求中位数 {1e3 * np.median(t[~ok]):.0f} ms，最大 {1e3 * t[~ok].max():.0f} ms。"
                 f"全部请求合计 {t.sum():.0f} 秒，其中首点投影 {100 * z['t_project'].sum() / t.sum():.0f}%，试走 {100 * z['t_trial'].sum() / t.sum():.0f}%，验证 {100 * z['t_verify'].sum() / t.sum():.0f}%。\n")

    # quality of the first valid path
    fk = np.where(valid.any(1), valid.argmax(1), 0); sv = solved[128]; g = lambda key: tr[key][np.arange(N), fk]
    W.append('### 表 7　返回路径的质量（每个有解请求的第一条有效路径；中位数 / 较差一侧的 10% 分位）\n\n| 组 | 有解的请求 | 尝试次数：中位数 / 90% 分位 / 最大 | 工具点最大误差 (µm) | 最小关节余量（占关节范围） | 最小连杆间距 (mm，上限 100) | 手臂离桌面 (mm) | 关节行程 (rad / 每米路径) |\n|---|---|---|---|---|---|---|---|')
    for name, m in [(g_, grp == i) for i, g_ in enumerate(GROUPS)] + [('全部', allr)]:
        u = m & sv
        if u.sum():
            q = lambda x, p: np.nanpercentile(x[u], p); jt = g('joint_travel') / d['len']
            W.append(f"| {name} | {u.sum()} | {np.median(fk[u] + 1):.0f} / {np.percentile(fk[u] + 1, 90):.0f} / {(fk[u] + 1).max()} | {1e6 * q(g('max_pos_err'), 50):.0f} / {1e6 * q(g('max_pos_err'), 90):.0f} | {q(g('min_joint_margin'), 50):.3f} / {q(g('min_joint_margin'), 10):.3f} | "
                     f"{1e3 * q(g('min_pair_clear'), 50):.0f} / {1e3 * q(g('min_pair_clear'), 10):.0f} | {1e3 * q(g('min_table_clear'), 50):.0f} / {1e3 * q(g('min_table_clear'), 10):.0f} | {q(jt, 50):.1f} / {q(jt, 90):.1f} |")
    W.append('')

    if d['sens'] is not None:
        sn = d['sens']; W.append('### 表 8　消融（同一批 128 个候选）\n\n| 设定 | 走完的试走 | 128 个候选内有解的请求 | A，全部 | R_ref，极端合计 | A 之差：消融 − 主设定 |\n|---|---|---|---|---|---|')
        for key, name in ((None, '主设定：最小范数跟踪 + 裕度上升律（每米 2.5 rad）+ 修正层'), ('norule', '去掉裕度上升律'), ('nolayer', '去掉修正层'), ('none', '两者都去掉')):
            if key is not None and f'{key}/term' not in sn:
                continue
            t_ = term if key is None else sn[f'{key}/term']; ok = valid.any(1) if key is None else sn[f'{key}/solved']; dv = diff(ok, valid.any(1), allr, clu)
            W.append(f'| {name} | {(t_ == 0).sum()}（{100 * (t_ == 0).sum() / tot:.1f}%） | {ok.sum()} | {cell(rate(ok, allr, clu, rng), True)} | {cell(rate(ok, wref & extreme, clu, rng))} | {dv[0]:+.1f} [{dv[1]:+.1f}, {dv[2]:+.1f}] |'); S[f'abl_{key}'] = int(ok.sum())
        W.append('')

    dg = d['diag']; W.append('### 表 9　诊断和复核\n')
    if d['recheck'] is not None:
        rc = d['recheck']; W.append(f"- 1 mm 复核：按尺度等额抽的 {len(rc['ids'])} 个有解请求，第一条有效路径在 1 mm 标准下通过 {int(rc['valid'].sum())} 条；工具点最大误差的中位数 {1e6 * np.median(rc['max_pos_err']):.0f} µm，最大 {1e6 * rc['max_pos_err'].max():.0f} µm。"); S['recheck'] = [int(rc['valid'].sum()), int(len(rc['ids']))]
    if dg is not None:
        if len(dg['wstart_req']):
            W.append(f"- W_ref 里有见证、流水线（至多 1024 个候选）没解出的请求 {len(dg['wstart_req'])} 个；从见证的首个构型出发跑同一个执行器，{int(dg['wstart_valid'].sum())} 个走完并通过验证。")
        else:
            W.append('- W_ref 里没有流水线（至多 1024 个候选）解不出的请求。')
        pw = dg['pw_legal']; nn = len(dg['pw_req'])
        if nn:
            gap = (pw == 0).any(1); c_ = cert[dg['pw_req']]; fr = dg['fr_legal'][:, 0] == 0 if 'fr_legal' in dg else np.zeros(nn, bool)
            W.append(f"- 任何来源都没有有效路径的请求 {nn} 个：有证据不可行（超出运动学外界）{int(c_.sum())} 个；采样上有缺口（16 个路径点各 2048 次投影，或束搜索停下处往前 1 cm 的 8192 次投影，至少一处采不到合法构型）{int((gap | fr).sum())} 个，其中含前一类 {int(((gap | fr) & c_).sum())} 个；两项都没有的 {int((~(gap | fr) & ~c_).sum())} 个。")
            S['none'] = nn; S['none_gap'] = int((gap | fr).sum()); S['none_rest'] = int((~(gap | fr) & ~c_).sum())
    W.append('')
    open(f'{OUT}/tables.md', 'w').write('\n'.join(W) + '\n'); json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1, ensure_ascii=False, default=lambda o: None if o is None else list(o))
    figures(d, solved, wref, fz, grp, xs, ys, per); print('\n'.join(W))


def figures(d, solved, wref, fz, grp, xs, ys, per):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
    plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'font.size': 9, 'axes.unicode_minus': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
                         'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': GRID})
    seq = LinearSegmentedColormap.from_list('seq', ['#f3f7fd', '#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']); scales = np.unique(d['a'])
    fig, axs = plt.subplots(2, len(scales), figsize=(2.05 * len(scales), 4.6), gridspec_kw=dict(wspace=0.08, hspace=0.18))
    for i, (name, ok) in enumerate((('待测流水线\n至多 128 个候选', solved[128]), ('参考集合 W_ref', wref))):
        for j, a in enumerate(scales):
            ax = axs[i, j]; M = np.array([[((d['a'] == a) & (d['cx'] == x) & (d['cy'] == y) & ok).sum() for y in ys] for x in xs]); ax.imshow(M, cmap=seq, vmin=0, vmax=per, aspect='auto', origin='lower')
            for u in range(len(xs)):
                for v in range(len(ys)):
                    ax.text(v, u, str(M[u, v]), ha='center', va='center', color=SURF if M[u, v] >= 0.6 * per else INK, fontsize=8)
            ax.set_xticks(range(len(ys))); ax.set_xticklabels([f'{y:+.1f}' for y in ys] if i == 1 else [], fontsize=7.5); ax.set_yticks(range(len(xs))); ax.set_yticklabels([f'{x:.2f}' for x in xs] if j == 0 else [], fontsize=7.5); ax.tick_params(length=0)
            ax.set_xticks(np.arange(0.5, len(ys) - 1), minor=True); ax.set_yticks(np.arange(0.5, len(xs) - 1), minor=True); ax.grid(which='minor', color=SURF, linewidth=2); ax.tick_params(which='minor', length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(f'{a:g} 倍', fontsize=10, color=INK, pad=6)
            if j == 0:
                ax.set_ylabel(f'{name}\nx / L')
            if i == 1:
                ax.set_xlabel('y / L')
    fig.suptitle(f'位置 × 尺度：每格 {per} 条源示范里有有效路径的条数', x=0.125, ha='left', fontsize=11, y=0.99); fig.savefig(f'{OUT}/fig_cover.png'); plt.close(fig)
    if fz:
        z, _ = next(iter(fz.values())); t = np.where(z['valid'], z['t'], np.inf); tt = np.logspace(-3, np.log10(2.0), 200); col = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']; fig, ax = plt.subplots(figsize=(6.4, 3.8)); ends = []
        for i, gname in enumerate(GROUPS):
            m = grp == i; y = np.array([100 * (t[m] <= x).mean() for x in tt]); ax.plot(tt, y, color=col[i], linewidth=2, label=gname, solid_capstyle='round'); ends.append((y[-1], gname))
        for b in (0.1, 0.5, 2.0):
            ax.axvline(b, color=GRID, linewidth=1, zorder=0)
        used = []
        for yv, gname in sorted(ends):          # end labels, pushed apart when two lines end close together
            yy = yv if not used or yv - used[-1] >= 5 else used[-1] + 5; used.append(yy); ax.annotate(f'{gname} {yv:.0f}', (tt[-1], yv), xytext=(8, (yy - yv) * 1.6), textcoords='offset points', va='center', color=INK, fontsize=8.5)
        ax.set_xscale('log'); ax.set_xlim(1e-3, 2.0); ax.set_ylim(0, 105); ax.set_xticks([0.001, 0.01, 0.1, 0.5, 2.0]); ax.set_xticklabels(['1 ms', '10 ms', '0.1 s', '0.5 s', '2 s']); ax.set_xlabel('从接到请求到验证结束的时间（单线程）'); ax.set_ylabel('已有有效路径的请求（%，分母是该组全部请求）')
        ax.grid(axis='y', color=GRID, linewidth=1); ax.set_axisbelow(True); ax.tick_params(length=0); ax.legend(frameon=False, loc='lower right', ncol=1)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        ax.set_title('预算内的覆盖（精简实现）', fontsize=11, loc='left', color=INK); fig.savefig(f'{OUT}/fig_budget.png'); plt.close(fig)


def rot():
    """Rotation subset (run with AUG_SET=e1rot): per rotation angle, and the same source / scale / centre at 0 deg in the main grid."""
    d = load(); rng = np.random.default_rng(0); clu = d['src']; N = len(clu); valid = d['trial']['valid']; ok = valid.any(1); ex = d['ext']; ok1024 = ok.copy()
    if ex is not None:
        ok1024[ex['todo'][(ex['valid512'] + ex['valid1024']) > 0]] = True
    refs = {k: np.array([v[i]['valid'] for i in range(N)]) for k, v in d['ref'].items()}; wref = np.any(list(refs.values()), 0); known = wref | ok1024; cert = np.array([O.beyond(r) > 0 for r in d['rq']]); allr = np.ones(N, bool)
    m0 = os.path.join(os.path.dirname(OUT), 'e1'); r0 = T.e1_requests(); key = {(r.family, r.inst, r.a, round(r.c[0], 6), round(r.c[1], 6)): i for i, r in enumerate(r0)}; j0 = np.array([key[(r.family, r.inst, r.a, round(r.c[0], 6), round(r.c[1], 6))] for r in d['rq']])
    v0 = np.load(f'{m0}/trial.npz')['valid'].any(1)[j0]; w0 = np.any([[v[i]['valid'] for i in j0] for v in (pickle.load(open(f'{m0}/ref_{k}.pkl', 'rb')) for k in ('iklink', 'opt', 'beam') if os.path.exists(f'{m0}/ref_{k}.pkl'))], 0)
    W = ['### 旋转子集（每个角度 144 个请求：24 条源示范各 6 个尺度与位置的组合）\n', '| 平面内旋转 | 请求 | W_ref | 流水线 128 个候选内有解 | 加到 1024 个 | 新增可行见证 | W_ref 里流水线没解出 | 已知可行 | 有证据不可行 | A：流水线 | R_ref：流水线 | 随机 1 个起点（占 W_ref） | 随机前 8 个 |', '|' + '---|' * 13]
    W.append(f"| 0°（主网格里同一批组合） | {len(np.unique(j0))} | {int(w0[np.unique(j0, return_index=True)[1]].sum())} | {int(v0[np.unique(j0, return_index=True)[1]].sum())} | — | — | — | — | — | — | — | — | — |")
    for psi in np.unique(d['psi']):
        m = d['psi'] == psi
        W.append(f"| {psi:g}° | {m.sum()} | {(m & wref).sum()} | {(m & ok).sum()} | {(m & ok1024).sum()} | {(m & ok1024 & ~wref).sum()} | {(m & wref & ~ok1024).sum()} | {(m & known).sum()} | {(m & cert).sum()} | {cell(rate(ok, m, clu, rng), True)} | {cell(rate(ok, m & wref, clu, rng))} | "
                 f"{cell(rate(valid[:, 0], m & wref, clu, rng))} | {cell(rate(valid[:, :8].any(1), m & wref, clu, rng))} |")
    m = allr; W.append(f"| 合计 | {N} | {wref.sum()} | {ok.sum()} | {ok1024.sum()} | {(ok1024 & ~wref).sum()} | {(wref & ~ok1024).sum()} | {known.sum()} | {cert.sum()} | {cell(rate(ok, m, clu, rng), True)} | {cell(rate(ok, wref, clu, rng))} | {cell(rate(valid[:, 0], wref, clu, rng))} | {cell(rate(valid[:, :8].any(1), wref, clu, rng))} |")
    open(f'{OUT}/tables.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))


if __name__ == '__main__':
    rot() if E.SET == 'e1rot' else main()
