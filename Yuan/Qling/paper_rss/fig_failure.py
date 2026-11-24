"""Where and why the controllers stop (records of compose/failure_study.py, cases of compose/record_case.py).
    python paper_rss/fig_failure.py [hard|std]        # paper_rss/figs/fig_failure_<level>.pdf and a PNG in reports/fig_failure
Panels: (a) tasks still running against the distance travelled, (b) how the tasks end, (c) reserve of joint range along
the tasks that GPM ends at a joint limit and the proposed policy completes, (d) the limiting joint of one such task.
Plain numpy + matplotlib; run from Yuan/Qling.
"""
import os, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from failure_data import load, pooled, per_seed, FAMS, SUCCESS, JL, LEFT, TIMEOUT, GRID

D = sys.argv[1] if len(sys.argv) > 1 else 'hard'
L0 = dict(std=0.4, hard=0.8)[D]
OUT = 'paper_rss/figs'; os.makedirs(OUT, exist_ok=True); os.makedirs('reports/fig_failure', exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7.5, 'axes.unicode_minus': False, 'mathtext.fontset': 'cm', 'savefig.dpi': 300, 'savefig.bbox': 'tight',
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'pdf.fonttype': 42, 'ps.fonttype': 42})
# controller group, label, colour, line style
METHODS = [('ref_gpm', 'GPM', '#555555', '-'), ('ref_gpm_margin', 'GPM + limit avoid.', '#555555', '--'), ('e2e_{D}_gen3_tol20', 'End-to-end', '#d9822b', '-'),
           ('task_{D}_gen3_tol20', 'End-effector', '#7a4fa0', '-'), ('tr_{D}_gen3', 'Proposed', '#b8433a', '-')]
CASE = 'compose/runs/failure/cases/bl471_{}.npz'; STILL = 'reports/fig_failure/bl471_{}.png'
OUTC = [(SUCCESS, 'completed', '#3a8a4a'), (JL, 'joint limit', '#b8433a'), (LEFT, 'constraint left', '#d9822b'), (TIMEOUT, 'time out', '#b9b9b9')]


def main():
    rec, solv = load(D); meth = [m for m in METHODS if m[0] in rec]
    case = D == 'hard' and os.path.exists(CASE.format('ref_gpm'))
    fig = plt.figure(figsize=(7.1, 3.45 if case else 1.8))
    gs = fig.add_gridspec(2 if case else 1, 4, height_ratios=[1.15, 1.25] if case else [1], width_ratios=[1.0, 1.0, 1.0, 1.0], wspace=0.62, hspace=0.36, left=0.125, right=0.99)
    axs = [fig.add_subplot(gs[-1, i]) for i in (1, 0, 2, 3)]          # (a) how the tasks end sits at the left: its labels need the margin
    if case:                    # the same task under three controllers: the start and the three ends
        j_lim = int(np.abs(np.load(CASE.format('ref_gpm'), allow_pickle=True)['qn'][-1]).argmax()) + 1
        tiles = [('ref_gpm_0', 'start: one brush–line task'), ('ref_gpm_1', f'GPM: joint {j_lim} at its limit'), ('ref_gpm_margin_1', 'GPM + limit avoid.: stalls'), ('tr_hard_gen3_s0_1', 'Proposed: completes')]
        for i, (f, t) in enumerate(tiles):
            ax = fig.add_subplot(gs[0, i]); im = Image.open(STILL.format(f)).convert('RGB'); w, h = im.size
            ax.imshow(im.crop((int(0.17 * w), int(0.06 * h), int(0.86 * w), int(0.70 * h)))); ax.axis('off'); ax.set_title(t, fontsize=6.8, pad=2)
            ax.set_position([0.01 + 0.2475 * i, ax.get_position().y0, 0.24, ax.get_position().height])
    # (a) tasks still running against the distance travelled
    ax = axs[0]; xs = np.linspace(0, 1, 41)
    for g, lab, col, ls in meth:
        mu, sd = per_seed(rec, g, lambda r: np.array([np.mean(r['progress'] >= x - 1e-6) for x in xs]))
        ax.plot(xs * L0, mu, color=col, ls=ls, lw=1.6 if g.startswith('tr_') else 1.1, label=lab, zorder=5 if g.startswith('tr_') else 3)
        ax.fill_between(xs * L0, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)
    ax.set_xlim(0, L0); ax.set_ylim(0, 1.02); ax.set_xlabel('distance travelled [m]'); ax.set_ylabel('tasks still running'); ax.set_title('(b) how far they get', fontsize=7.5, pad=3)
    ax.legend(fontsize=5.2, frameon=False, loc='lower left', handlelength=1.5, labelspacing=0.2, borderaxespad=0.1)
    # (a) how the tasks end
    ax = axs[1]
    for i, (g, lab, col, ls) in enumerate(meth[::-1]):
        o = pooled(rec, g, 'outcome'); left = 0.0
        for code, name, c in OUTC:
            v = float(np.mean(o == code)); ax.barh(i, v, left=left, color=c, height=0.68, lw=0, label=name if i == 0 else None)
            if v > 0.07:
                ax.text(left + v / 2, i, f'{v:.2f}', ha='center', va='center', fontsize=5.6, color='white' if code != TIMEOUT else '#333333')
            left += v
    ax.set_yticks(range(len(meth))); ax.set_yticklabels([m[1] for m in meth[::-1]], fontsize=5.8); ax.set_xlim(0, 1); ax.set_xlabel('share of the tasks')
    ax.set_title('(a) how the tasks end', fontsize=7.5, pad=3); ax.legend(fontsize=5.6, frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.9, -0.36), handlelength=0.9, columnspacing=0.8, handletextpad=0.3)
    # (c) reserve of joint range on the tasks that GPM ends at a joint limit and the proposed policy completes (seed 0 of the policy)
    ax = axs[2]
    cat = lambda g, k: np.concatenate([rec[g][f][k][0] for f in FAMS])
    m = (cat('ref_gpm', 'outcome') == JL) & (cat('tr_{D}_gen3', 'outcome') == SUCCESS)
    for g, lab, col, ls in (('ref_gpm', 'GPM', '#555555', '-'), ('tr_{D}_gen3', 'Proposed', '#b8433a', '-')):
        r = cat(g, 'reserve_at')[m] / 2; n_alive = np.sum(~np.isnan(r), 0); ok = n_alive >= 0.05 * m.sum()       # fraction of the joint range
        mu = np.nanmean(r, 0); lo, hi = np.nanpercentile(r, [25, 75], axis=0)
        ax.plot(GRID[ok] * L0, mu[ok], color=col, lw=1.4, label=lab); ax.fill_between(GRID[ok] * L0, lo[ok], hi[ok], color=col, alpha=0.18, lw=0)
    ax.set_xlim(0, L0); ax.set_ylim(0, None); ax.set_xlabel('distance travelled [m]'); ax.set_ylabel('nearest joint limit\n[share of the range]')
    ax.set_title(f'(c) joint range in reserve', fontsize=7.5, pad=3); ax.legend(fontsize=5.8, frameon=False, loc='upper right', bbox_to_anchor=(1.02, 0.62))
    print(f'[{D}] GPM ends at a joint limit and the proposed policy completes: {int(m.sum())} of {len(m)} solvable tasks ({m.mean():.3f}); '
          f'the reverse: {int(((cat("ref_gpm", "outcome") == SUCCESS) & (cat("tr_{D}_gen3", "outcome") != SUCCESS)).sum())}')
    # (d) the limiting joint of the task shown above, against the distance travelled
    ax = axs[3]
    if case:
        j = j_lim - 1
        for c, lab, col, ls in (('ref_gpm', 'GPM', '#555555', '-'), ('ref_gpm_margin', 'GPM + limit avoid.', '#555555', '--'), ('tr_hard_gen3_s0', 'Proposed', '#b8433a', '-')):
            d = np.load(CASE.format(c), allow_pickle=True); x = np.clip(d['progress'], 0, 1) * L0
            ax.plot(x, d['qn'][:, j], color=col, ls=ls, lw=1.4, label=lab)
            ax.plot(x[-1], d['qn'][-1, j], 'o' if str(d['outcome']) == 'success' else 'x', color=col, ms=4, mew=1.3, zorder=6)
            print(f'  case: {lab}: {str(d["outcome"])} after {(len(x) - 1) * float(d["dt"]):.1f} s at {x[-1]:.2f} m')
        ax.axhline(1.0, color='#b8433a', lw=0.7, ls=':'); ax.text(L0, 1.03, 'limit', fontsize=5.8, color='#b8433a', va='bottom', ha='right')
        ax.set_xlim(0, L0 * 1.03); ax.set_ylim(-0.25, 1.18); ax.set_xlabel('distance travelled [m]'); ax.set_ylabel(f'joint {j + 1} [normalised]')
        ax.legend(fontsize=5.4, frameon=False, loc='center right', bbox_to_anchor=(1.06, 0.50), handlelength=1.6, labelspacing=0.25); ax.set_title('(d) the task shown above', fontsize=7.5, pad=3)
    else:
        ax.axis('off')
    for ax in axs:
        ax.tick_params(labelsize=6.2, length=2); ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(f'{OUT}/fig_failure_{D}.pdf'); fig.savefig(f'reports/fig_failure/fig_failure_{D}.png', dpi=300); plt.close(fig)
    # the numbers behind the panels
    print(f'[{D}] solvable tasks, seeds pooled: completed / joint limit / constraint left / time out | steps of the completed tasks | progress at the end of the others')
    for g, lab, col, ls in meth + [(g, g, None, None) for g in rec if g not in [m[0] for m in METHODS]]:
        o = pooled(rec, g, 'outcome'); t = pooled(rec, g, 't_end'); p = pooled(rec, g, 'progress')
        print(f'  {lab:26s} {np.mean(o == SUCCESS):.3f} / {np.mean(o == JL):.3f} / {np.mean(o == LEFT):.3f} / {np.mean(o == TIMEOUT):.3f} | {t[o == SUCCESS].mean():5.0f} | {p[o != SUCCESS].mean():.2f}')


if __name__ == '__main__':
    main()
