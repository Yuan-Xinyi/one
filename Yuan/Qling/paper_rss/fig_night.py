"""Figures of the overnight campaign of 11-25 (records of compose/snap_eval.py, compose/dyn_closed.py, compose/dyn_contact.py).
    python paper_rss/fig_night.py        # reports/fig_night/{snapshots,dynamics}.png
snapshots: the pen-plane specialist of the xArm7 during training, on its own family and on the four tighter ones.
dynamics : completed tasks under torque-level execution relative to the kinematic execution, against the time scaling.
Plain numpy + matplotlib; run from Yuan/Qling.
"""
import glob, os, re, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bd_data import load, FAMS

OUT = 'reports/fig_night'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7.5, 'axes.unicode_minus': False, 'mathtext.fontset': 'cm', 'savefig.dpi': 300, 'savefig.bbox': 'tight',
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5})
TARGETS = [('pen_plane', 'pen–plane (own)', '#555555'), ('pen_line', 'pen–line', '#3f7fb5'), ('brush_plane', 'brush–plane', '#3a8a4a'), ('face_plane', 'plate–plane', '#d9822b'), ('brush_line', 'brush–line', '#b8433a')]
CTRL = [('ref_gpm', 'GPM', '#555555'), ('atacom_hard_gen3_s0', 'ATACOM', '#3f7fb5'), ('tr_hard_gen3_s0', 'Proposed', '#b8433a')]


def snapshots():
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.1), gridspec_kw=dict(wspace=0.22))
    for ax, D in zip(axs, ('std', 'hard')):
        solv = load(D)[1]; tab = {}
        for f in sorted(glob.glob(f'compose/runs/failure/snap/snap_{D}_pen_plane_s*_*.npz')):
            m = re.match(r'snap_\w+_pen_plane_s(\d)_(\d+)', os.path.basename(f)); z = np.load(f)
            tab.setdefault(int(m.group(2)), []).append([z[fam][solv[fam]].mean() for fam, _, _ in TARGETS])
        steps = np.array(sorted(s for s in tab if len(tab[s]) == 3)); a = np.array([tab[s] for s in steps])          # (steps, seeds, families)
        for j, (fam, lab, col) in enumerate(TARGETS):
            mu, sd = a[:, :, j].mean(1), a[:, :, j].std(1)
            ax.plot(steps / 1e6, mu, color=col, lw=1.3, label=lab); ax.fill_between(steps / 1e6, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)
        ax.set_xlim(0, steps[-1] / 1e6); ax.set_ylim(0, 1.02); ax.set_xlabel('training steps [$10^6$]'); ax.set_title(f'{"standard" if D == "std" else "hard"} level', fontsize=7.5, pad=3)
        ax.tick_params(labelsize=6.2, length=2); ax.spines[['top', 'right']].set_visible(False)
        print(f'[{D}] brush–line: best {a[:, :, 4].mean(1).max():.3f} at {steps[a[:, :, 4].mean(1).argmax()] / 1e6:.0f}e6 steps, last {a[-1, :, 4].mean():.3f}; own family at those steps {a[a[:, :, 4].mean(1).argmax(), :, 0].mean():.3f} / {a[-1, :, 0].mean():.3f}')
    axs[0].set_ylabel('completed tasks (solvable)'); axs[0].legend(fontsize=5.8, frameon=False, loc='lower left', handlelength=1.5, labelspacing=0.25)
    fig.savefig(f'{OUT}/snapshots.png'); plt.close(fig)


def dynamics():
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 1.9), gridspec_kw=dict(wspace=0.3)); slows = (1, 2, 4)
    dync = {1: 'compose/runs/failure/dync_hard_acc10.npz', 2: 'compose/runs/failure/dync_hard_acc10_slow2.npz', 4: 'compose/runs/failure/dync_hard_acc10_slow4.npz'}
    panels = [('dynamic', 'free motion, eight families'), ('contact', 'unknown 10 N load at the tip'), ('surface', 'real contact, pen–plane')]
    for ax, (mode, title) in zip(axs, panels):
        for n, lab, col in CTRL:
            v = []
            for s in slows:
                if mode == 'surface':
                    z = np.load(f'compose/runs/failure/dynsurf_hard_slow{s}.npz'); kin = z[f'{n}/kinematic/pen_plane/outcome'] == 1; dyn = z[f'{n}/surface/pen_plane/outcome'] == 1
                else:
                    z = np.load(dync[s]); kin = np.concatenate([z[f'{n}/kinematic/{f}/outcome'] for f in FAMS]) == 1; dyn = np.concatenate([z[f'{n}/{mode}/{f}/outcome'] for f in FAMS]) == 1
                v.append(dyn.mean() / kin.mean())
            ax.plot(range(3), v, 'o-', color=col, lw=1.3, ms=3.5, label=lab); print(f'{mode:8s} {lab:9s} ' + ' '.join(f'{x:.3f}' for x in v))
        ax.axhline(1.0, color='#999999', lw=0.6, ls=':'); ax.set_xticks(range(3)); ax.set_xticklabels(['full speed', '1/2', '1/4']); ax.set_ylim(0.7, 1.03)
        ax.set_title(title, fontsize=7.5, pad=3); ax.tick_params(labelsize=6.2, length=2); ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('completed tasks,\ntorque level / kinematic'); axs[0].legend(fontsize=5.8, frameon=False, loc='lower right')
    fig.savefig(f'{OUT}/dynamics.png'); plt.close(fig)


if __name__ == '__main__':
    snapshots(); dynamics()
