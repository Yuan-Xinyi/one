"""Evaluate several checkpoints on every family and write the comparison
table (success / mean progress ratio) as markdown.

    python -m compose.table --out compose/runs/table.md gen_train4 gen_all8 spec_*
"""
import argparse, glob, os, subprocess, re
ap = argparse.ArgumentParser()
ap.add_argument('names', nargs='+')
ap.add_argument('--n', type=int, default=2048)
ap.add_argument('--out', default='compose/runs/table.md')
ap.add_argument('--families', nargs='*', default=None)
ap.add_argument('--baseline_config', default=None, help='env config used for the analytic baselines (default gen_all8)')
ap.add_argument('--baselines', nargs='*', default=['margin', 'progress'], help="analytic laws to add; 'progress+clip' adds the barrier clip")
args = ap.parse_args()
FAMS = args.families or ['pen_plane', 'pen_line', 'pen_line_cone', 'face_plane', 'brush_plane', 'brush_line', 'pen_sphere', 'pen_cylinder']
PY = '/home/lqin/miniconda3/envs/one/bin/python'
res = {}
names = []
for pat in args.names:
    names += sorted(glob.glob(f'compose/runs/{pat}')) if '*' in pat else [f'compose/runs/{pat}']
for d in names:
    name = os.path.basename(d); ck = f'{d}/agent_final.pt'
    if not os.path.exists(ck):
        print('missing', ck); continue
    out = subprocess.run([PY, '-m', 'compose.eval', '--ckpt', ck, '--config', f'compose/configs/{name}.yaml', '--n', str(args.n), '--families', *FAMS],
                         capture_output=True, text=True, env=dict(os.environ, PYTHONPATH='.')).stdout
    res[name] = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in re.finditer(r'(\w+)\s+success ([\d.]+)\s+progress mean ([\d.]+)', out)}
    print(name, {k: v[0] for k, v in res[name].items()}, flush=True)
    if not res[name]:
        print(out[-2000:])
for b in args.baselines:
    law, *mods = b.split('+')
    out = subprocess.run([PY, '-m', 'compose.eval', '--baseline', law, '--n', str(args.n), '--families', *FAMS] + (['--config', args.baseline_config] if args.baseline_config else []) + (['--clip'] if 'clip' in mods else []), capture_output=True, text=True, env=dict(os.environ, PYTHONPATH='.')).stdout
    res[f'baseline_{b}'] = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in re.finditer(r'(\w+)\s+success ([\d.]+)\s+progress mean ([\d.]+)', out)}
with open(args.out, 'w') as f:
    f.write('| policy | ' + ' | '.join(FAMS) + ' |\n|---|' + '---|' * len(FAMS) + '\n')
    for name, r in res.items():
        f.write(f'| {name} | ' + ' | '.join(f'{r[k][0]:.3f} / {r[k][1]:.2f}' if k in r else '-' for k in FAMS) + ' |\n')
    f.write('\n(success rate / mean progress ratio, %d held-out tasks per family, seed 4242)\n' % args.n)
print(open(args.out).read())
