"""Tabulate and plot the robustness sweeps (drag/runs/sweeps/*.csv):
one panel per axis, success vs value, one line per policy.

    python -m drag.sweep_report --tags v4 mass wide wide_scratch \
        --out drag/runs/sweeps/summary
"""
import matplotlib  # noqa: F401  (before torch on this box)
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import argparse  # noqa: E402
import csv  # noqa: E402
import os  # noqa: E402
from collections import defaultdict  # noqa: E402

AXIS_LABEL = {'mass': 'plate mass (kg)', 'tau': 'torque budget fraction',
              'mu': 'friction coefficient', 'hz': 'half thickness (m)',
              'table_z': 'table level offset (m)',
              'pivot': 'pivot line offset (m)',
              'x0': 'lateral offset (m)', 'clear': 'clearance (m)',
              'mass_bias': 'observed-mass bias (kg)',
              'obs_noise': 'observation noise sigma',
              'act_noise': 'action noise sigma'}
NOMINAL = {'mass': 2.5, 'tau': None, 'mu': 0.3, 'hz': 0.015, 'table_z': 0.0,
           'pivot': 0.0, 'x0': 0.0, 'mass_bias': 0.0, 'obs_noise': 0.0,
           'act_noise': 0.0}


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ('value', 'success', 'd_tau', 'd_jl', 'd_coll',
                      'd_drift', 'timeout', 'peakF', 'peakR', 'nc2', 'med_t'):
                try:
                    r[k] = float(r[k])
                except (ValueError, KeyError):
                    r[k] = float('nan')
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='drag/runs/sweeps')
    ap.add_argument('--tags', nargs='+', required=True)
    ap.add_argument('--out', default='drag/runs/sweeps/summary')
    args = ap.parse_args()

    # data[tag][mode][axis] -> {value: row}
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    nominal = {}
    for tag in args.tags:
        for suffix in ('', '_oracle'):
            p = os.path.join(args.dir, f'{tag}{suffix}.csv')
            if not os.path.exists(p):
                continue
            for r in load(p):
                if r['axis'] == 'nominal':
                    if r['mode'] == 'critic' and suffix == '':
                        nominal[tag] = r
                    for ax, v in NOMINAL.items():
                        if v is not None:
                            data[tag][r['mode']][ax].setdefault(v, r)
                    continue
                data[tag][r['mode']][r['axis']][r['value']] = r

    axes = [a for a in AXIS_LABEL if any(a in data[t]['critic']
                                          for t in args.tags)]
    # ---- markdown table
    lines = ['# Robustness sweeps (critic-in-loop success; oracle in brackets where run)\n']
    lines.append('| axis | value | ' + ' | '.join(args.tags) + ' |')
    lines.append('|---|---|' + '---|' * len(args.tags))
    for ax in axes:
        vals = sorted(set(v for t in args.tags for v in data[t]['critic'][ax]))
        for v in vals:
            cells = []
            for t in args.tags:
                r = data[t]['critic'][ax].get(v)
                if r is None:
                    cells.append('')
                    continue
                s = f'{r["success"]:.3f}'
                o = data[t]['oracle'][ax].get(v)
                if o is not None:
                    s += f' [{o["success"]:.3f}]'
                cells.append(s)
            lines.append(f'| {ax} | {v:g} | ' + ' | '.join(cells) + ' |')
    lines.append('\n## Failure modes (critic; fraction of tasks: torque / joint-limit / clearance / drift / timeout)\n')
    lines.append('| axis | value | ' + ' | '.join(args.tags) + ' |')
    lines.append('|---|---|' + '---|' * len(args.tags))
    for ax in axes:
        vals = sorted(set(v for t in args.tags for v in data[t]['critic'][ax]))
        for v in vals:
            cells = []
            for t in args.tags:
                r = data[t]['critic'][ax].get(v)
                cells.append('' if r is None else
                             f'{r["d_tau"]:.2f}/{r["d_jl"]:.2f}/{r["d_coll"]:.2f}/'
                             f'{r["d_drift"]:.2f}/{r["timeout"]:.2f}')
            lines.append(f'| {ax} | {v:g} | ' + ' | '.join(cells) + ' |')
    lines.append('\n## Behaviour of the successful episodes (critic): median time s / peak |F|/mg / peak torque ratio / two-contact share\n')
    lines.append('| axis | value | ' + ' | '.join(args.tags) + ' |')
    lines.append('|---|---|' + '---|' * len(args.tags))
    for ax in ('mass', 'tau', 'table_z', 'pivot'):
        if ax not in axes:
            continue
        vals = sorted(set(v for t in args.tags for v in data[t]['critic'][ax]))
        for v in vals:
            cells = []
            for t in args.tags:
                r = data[t]['critic'][ax].get(v)
                cells.append('' if r is None else
                             f'{r["med_t"]:.1f} / {r["peakF"]:.2f} / {r["peakR"]:.2f} / {r["nc2"]:.2f}')
            lines.append(f'| {ax} | {v:g} | ' + ' | '.join(cells) + ' |')
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    open(args.out + '.md', 'w').write('\n'.join(lines) + '\n')

    # ---- figure
    n = len(axes)
    ncol = 4
    nrow = (n + ncol - 1) // ncol
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow))
    axs = axs.flatten()
    for i, ax in enumerate(axes):
        a = axs[i]
        for t in args.tags:
            d = data[t]['critic'][ax]
            xs = sorted(d)
            a.plot(xs, [d[x]['success'] for x in xs], 'o-', label=t, ms=4)
            o = data[t]['oracle'][ax]
            if o:
                xo = sorted(o)
                a.plot(xo, [o[x]['success'] for x in xo], 'x--', ms=5,
                       color=a.lines[-1].get_color(), alpha=0.6)
        a.set_xlabel(AXIS_LABEL[ax])
        a.set_ylim(-0.02, 1.02)
        a.grid(alpha=0.3)
        if i % ncol == 0:
            a.set_ylabel('one-shot success')
    for j in range(n, len(axs)):
        axs[j].axis('off')
    axs[0].legend(fontsize=8)
    fig.suptitle('Task 1 robustness: solid = critic-in-loop, dashed x = oracle over candidates')
    fig.tight_layout()
    fig.savefig(args.out + '.png', dpi=130)
    print(f'-> {args.out}.md / .png   ({len(axes)} axes, tags {args.tags})')


if __name__ == '__main__':
    main()
