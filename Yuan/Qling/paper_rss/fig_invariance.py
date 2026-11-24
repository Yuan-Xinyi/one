"""The same tasks under two descriptions (records of compose/invariance_study.py): the pen tip on a line and on two planes
through that line.  (a) completed tasks under each description, (b) how far apart the two executions of a controller are
in joint space, (c) one task: distance of the tip from the line under each description.
    python paper_rss/fig_invariance.py [std|hard] [task index]
Plain numpy + matplotlib; run from Yuan/Qling.
"""
import os, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bd_data import load

D = sys.argv[1] if len(sys.argv) > 1 else 'std'; CASE = int(sys.argv[2]) if len(sys.argv) > 2 else 1217
OUT = 'paper_rss/figs'; os.makedirs('reports/fig_failure', exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7.5, 'axes.unicode_minus': False, 'mathtext.fontset': 'cm', 'savefig.dpi': 300, 'savefig.bbox': 'tight',
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'pdf.fonttype': 42, 'ps.fonttype': 42})
METHODS = [('ref_gpm', 'GPM', '#555555'), ('e2e_{D}_gen3_tol20', 'End-to-end', '#d9822b'), ('task_{D}_gen3_tol20', 'End-effector', '#7a4fa0'), ('tr_{D}_gen3', 'Proposed', '#b8433a')]


def main():
    _, solv = load(D); m = solv['pen_line']; z = np.load(f'compose/runs/failure/invariance_{D}.npz'); dt = 0.05
    runs = lambda g: [g] if g.startswith('ref_') else [g.format(D=D) + f'_s{s}' for s in range(3)]
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 1.75), gridspec_kw=dict(wspace=0.45, width_ratios=[1.3, 1.0, 1.0]))
    # (a) completed tasks under the two descriptions
    ax = axs[0]
    for i, (g, lab, col) in enumerate(METHODS):
        v = np.array([[np.mean(z[n + '/outcome'][k, m] == 1) for k in (0, 1)] for n in runs(g)]); mu, sd = v.mean(0), v.std(0)
        ax.bar(i - 0.19, mu[0], 0.36, color=col, yerr=sd[0], error_kw=dict(lw=0.6)); ax.bar(i + 0.19, mu[1], 0.36, color=col, alpha=0.45, hatch='///', edgecolor='white', lw=0, yerr=sd[1], error_kw=dict(lw=0.6))
        for x, y in ((i - 0.19, mu[0]), (i + 0.19, mu[1])):
            ax.text(x, y + 0.02, f'{y:.2f}', ha='center', va='bottom', fontsize=5.0)
    ax.bar(0, 0, color='#888888', label='a line'); ax.bar(0, 0, color='#888888', alpha=0.45, hatch='///', edgecolor='white', lw=0, label='two planes')
    ax.set_xticks(range(len(METHODS))); ax.set_xticklabels([l.replace('End-to-end', 'End-to-\nend').replace('End-effector', 'End-\neffector') for _, l, _ in METHODS], fontsize=6.0); ax.set_ylim(0, 1.22); ax.set_ylabel('completed tasks')
    ax.legend(fontsize=5.8, frameon=False, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.03), handlelength=1.2, columnspacing=1.0); ax.set_title('(a) one line, written in two ways', fontsize=7.5, pad=3)
    # (b) joint-space distance between the two executions of one controller
    ax = axs[1]
    for g, lab, col in METHODS[1:]:
        dq = np.sort(np.concatenate([z[n + '/dq'][m] for n in runs(g)])); ax.plot(np.clip(dq, 1e-7, None), np.linspace(0, 1, len(dq)), color=col, lw=1.4, label=lab)
        print(f'  {lab:14s} joint distance between the two executions: median {np.median(dq):.1e} rad, share below 1 mrad {np.mean(dq < 1e-3):.3f}')
    ax.set_xscale('log'); ax.set_xlim(1e-7, 3); ax.set_ylim(0, 1.02); ax.set_xlabel('largest joint distance between\nthe two executions [rad]'); ax.set_ylabel('share of the tasks')
    ax.legend(fontsize=5.8, frameon=False, loc='center', bbox_to_anchor=(0.5, 0.45)); ax.set_title('(b) is the motion the same?', fontsize=7.5, pad=3)
    # (c) one task: distance of the tip from the line
    ax = axs[2]; i = CASE
    for g, lab, col in (METHODS[1], METHODS[3]):
        n = runs(g)[0]; r = z[n + '/resid'][:, i] * 1e3; te = z[n + '/t_end'][:, i]; o = z[n + '/outcome'][:, i]
        for k, ls in ((0, '-'), (1, '--')):
            T = te[k] if te[k] > 0 else r.shape[1]; t = np.arange(1, T + 1) * dt
            ax.plot(t, r[k, :T], color=col, ls=ls, lw=1.4, label=f'{lab}, {"a line" if k == 0 else "two planes"}')
            ax.plot(t[-1], r[k, T - 1], 'o' if o[k] == 1 else 'x', color=col, ms=4, mew=1.3)
            print(f'  case {i}: {lab} under {"a line" if k == 0 else "two planes"}: outcome {o[k]} after {T * dt:.2f} s, largest distance from the line {np.nanmax(r[k, :T]):.1f} mm')
    ax.axhline(20, color='#d9822b', lw=0.7, ls=':'); ax.text(1.22, 20.4, 'tolerance, end-to-end', fontsize=5.4, color='#d9822b', va='bottom', ha='right')
    ax.axhline(3, color='#b8433a', lw=0.7, ls=':'); ax.text(1.22, 6.3, 'tolerance, proposed', fontsize=5.4, color='#b8433a', va='bottom', ha='right')
    ax.set_xlim(0, 1.25)
    ax.set_ylim(0, 25); ax.set_xlabel('time [s]'); ax.set_ylabel('tip to the line [mm]'); ax.legend(fontsize=5.2, frameon=False, loc='center right', handlelength=1.8, labelspacing=0.2, bbox_to_anchor=(1.04, 0.58))
    ax.set_title('(c) one task', fontsize=7.5, pad=3)
    for ax in axs:
        ax.tick_params(labelsize=6.2, length=2); ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(f'{OUT}/fig_invariance_{D}.pdf'); fig.savefig(f'reports/fig_failure/fig_invariance_{D}.png', dpi=300); plt.close(fig)
    for g, lab, col in METHODS:
        o = np.stack([z[n + '/outcome'][:, m] for n in runs(g)])
        print(f'  {lab:14s} line {np.mean(o[:, 0] == 1):.3f}  two planes {np.mean(o[:, 1] == 1):.3f}  left the line {np.mean(o[:, 1] == 3):.3f}  same outcome {np.mean(o[:, 0] == o[:, 1]):.3f}')


if __name__ == '__main__':
    main()
