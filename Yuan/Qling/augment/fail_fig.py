"""Representative failures of the first attempt (plan, section 14), second test batch, third version of the table pipeline.
Rule fixed before looking at the cases: among the requests that are known feasible and not solved with one attempt, in the order
of the request list, the first one of each end reason of the first trial (step refined to its lower limit, cone, clearance).
Left: the task plane from above with the part of the path that was drawn, the rest of the path, and the arm at the start and at
the stop.  Right: the three margins along the progress, each divided by the level at which the correction layer stops it from
shrinking (cone: 10 % of the half-angle left; clearance: 5 cm; joint: 10 % of the joint's range to its nearer limit).
    python -m augment.fail_fig          # -> reports/figs/fail_first_attempt.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from . import task as T, scene as SC, fast as F, sheets as SH, radial as RD, verify as V

HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, '..', 'reports', 'figs'); INK, INK2, SURF, GRID, AREA = '#1f1f1d', '#6b6b66', '#fcfcfb', '#e3e3de', '#ecece7'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'; ZH = dict(step='步长缩到下限', cone='出锥', collision='间距不足'); WANT = ('step', 'cone', 'collision')


def arm_xy(q):
    Tl = V.fk(np.asarray(q)[None])[0]; p = [Tl[i, :3, 3] for i in range(Tl.shape[0])]; tip = Tl[-1, :3, 3] + Tl[-1, :3, :3] @ np.asarray(SC.TOOLS['marker']['tip']); return np.array(p + [tip])


def cases():
    rq = T.e1b_requests(); z = np.load(os.path.join(HERE, 'runs', 'e1b', 'e4.npz')); miss = np.nonzero(z['known'] & ~z['full1_valid'])[0]; f = F.Fast(); sh = SH.load(15.0, src='radial'); out = {}
    lo, hi = np.asarray(SC.LMT_LO), np.asarray(SC.LMT_UP)
    for i in miss:
        r = rq[i]; S = r.sample(); P = r.at(S)[0]; _, _, qs = sh.query(P, k=1, partial=True, jump=True)
        if len(qs) == 0:
            continue
        qq, ok = f.project(qs[:1], P[0], f.pack(qs[0])['z'][None], r.cone, max_iters=50)
        if not ok[0]:
            continue
        t, so, qo, st = f.rollout(S, P, r.cone, qq[0]); nm = F.TERM[t]
        if nm in WANT and nm not in out:
            pk = [f.pack(q) for q in qo]; th = np.radians(r.cone)
            out[nm] = dict(req=r, P=P, S=S, so=so, qo=qo, tilt=np.array([p['ang'] for p in pk]) / th, clear=np.array([p['clear'] for p in pk]), joint=np.array([(np.minimum(q - lo, hi - q) / (hi - lo)).min() for q in qo]),
                           jarg=int(np.argmin(np.minimum(qo[-1] - lo, hi - qo[-1]) / (hi - lo))) + 1)
        if len(out) == len(WANT):
            break
    return out


def main():
    os.makedirs(FIG, exist_ok=True); C = cases(); rd = RD.load(15.0); ring = np.nonzero(rd.has.any(1))[0]; r_in, r_out = ring[0] * RD.HR, (ring[-1] + 1) * RD.HR
    for cand in ('Noto Sans CJK SC', 'Noto Sans CJK JP'):
        if any(x.name == cand for x in fm.fontManager.ttflist):
            plt.rcParams['font.family'] = cand; break
    plt.rcParams['axes.unicode_minus'] = False
    names = [n for n in WANT if n in C]; fig, axes = plt.subplots(len(names), 2, figsize=(12.4, 3.9 * len(names) + 0.5), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.0, 1.2]))
    for row, nm in enumerate(names):
        d = C[nm]; r = d['req']; a, b = axes[row]; k = int(np.searchsorted(d['S'], d['so'][-1])); P = d['P']; frac = d['so'][-1] / r.length
        a.add_patch(plt.Circle((0, 0), r_out, color=AREA, zorder=0)); a.add_patch(plt.Circle((0, 0), r_in, color=SURF, zorder=1)); a.add_patch(plt.Circle((0, 0), 0.06, color=INK, zorder=3))
        a.plot(-P[k:, 1], P[k:, 0], color=INK2, lw=1.3, ls=(0, (3, 2)), zorder=4); a.plot(-P[:k + 1, 1], P[:k + 1, 0], color=BLUE, lw=2.4, zorder=5, solid_capstyle='round')
        for q, col, lw in ((d['qo'][0], INK2, 1.2), (d['qo'][-1], INK, 1.6)):
            j = arm_xy(q); a.plot(-j[:, 1], j[:, 0], color=col, lw=lw, marker='o', ms=3.0, mfc=SURF, mec=col, zorder=6)
        a.plot(-P[0, 1], P[0, 0], 'o', ms=6.5, mfc=BLUE, mec=SURF, mew=1.4, zorder=7); a.plot(-P[k, 1], P[k, 0], 'X', ms=9, mfc=ORANGE, mec=SURF, mew=1.2, zorder=8)
        a.set_xlim(-0.62, 0.62); a.set_ylim(-0.3, 0.86); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([]); a.set_facecolor(SURF)
        for s in a.spines.values():
            s.set_visible(False)
        a.set_title(f"{ZH[nm]}：{r.family} {r.inst}，{r.a:g} 倍，中心 ({r.c[0] / SC.L_REACH:.2f}, {r.c[1] / SC.L_REACH:+.2f}) L", loc='left', fontsize=10.5, color=INK, fontweight='bold', pad=8)
        a.text(0.0, -0.03, f'画到路径的 {100 * frac:.0f}% 处停下（叉号）。\n浅色折线：起笔时的手臂；深色：停下时的。', transform=a.transAxes, fontsize=9, color=INK2, va='top', linespacing=1.4)
        x = d['so'] / r.length; b.plot(x, np.minimum((1 - d['tilt']) / 0.10, 3.0), color=ORANGE, lw=2, label='锥还剩的余量 ÷ 10%'); b.plot(x, np.minimum(d['clear'] / 0.05, 3.0), color=GREEN, lw=2, label='间距 ÷ 5 cm'); b.plot(x, np.minimum(d['joint'] / 0.10, 3.0), color=BLUE, lw=2, label=f"离关节限位 ÷ 范围的 10%")
        b.axhline(1.0, color=INK2, lw=1, ls=(0, (2, 2))); b.axhline(0.0, color=INK, lw=1); b.axvline(frac, color=ORANGE, lw=1); b.set_xlim(0, 1); b.set_ylim(-0.15, 3.05); b.set_facecolor(SURF); b.tick_params(colors=INK2, length=0); b.grid(axis='y', color=GRID, lw=1); b.set_axisbelow(True)
        b.set_xlabel('路径进度（0 到 1）', color=INK2)
        for s in b.spines.values():
            s.set_visible(False)
        b.set_title(f"三项裕度沿路径（停下时最靠近限位的是关节 {d['jarg']}）", loc='left', fontsize=10.5, color=INK, fontweight='bold', pad=8)
        if row == 0:
            h, lb = b.get_legend_handles_labels(); h.append(plt.Line2D([], [], color=INK2, lw=1, ls=(0, (2, 2)))); lb.append('虚线：修正层不许裕度降到这以下'); fig.legend(h, lb, loc='upper center', frameon=False, fontsize=9.5, labelcolor=INK, ncol=4, bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.02, right=0.985, top=0.925, bottom=0.06, wspace=0.14, hspace=0.42); f = f'{FIG}/fail_first_attempt.png'; fig.savefig(f, dpi=150, facecolor=SURF); print(f)
    for nm in names:
        d = C[nm]; print(nm, d['req'].id, 'stop at %.2f' % (d['so'][-1] / d['req'].length), 'tilt/cone %.3f' % d['tilt'][-1], 'clear %.4f' % d['clear'][-1], 'joint %.4f (joint %d)' % (d['joint'][-1], d['jarg']))


if __name__ == '__main__':
    main()
