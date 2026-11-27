"""Numbers of the external generators for the paper, from the stored results (nothing is run here):
the official MimicGen run and the official CP-Gen optimisation on the first batch, and the constraint-change experiment E7.
    python baseline_numbers.py          # prints the macros and table rows used in ../tex/main.tex
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); QLING = os.path.abspath(os.path.join(HERE, '..', '..')); RUNS = os.path.join(QLING, 'augment', 'runs'); sys.path.insert(0, QLING); os.environ['AUG_SET'] = 'e1'
import numpy as np
from augment import e1_stats as ES, e7 as E7

rq, known, src, cl, grp, M, z = ES.load(); a = np.array([r.a for r in rq]); mg = np.load(f'{RUNS}/mg_official/e1_judged.npz')


def row(v):
    v = v.astype(bool) & known; sm = a <= 2.0
    return [100 * v.sum() / known.sum(), 100 * v[sm].sum() / known[sm].sum()] + [100 * v[a == s].sum() / known[a == s].sum() for s in (4.0, 6.0, 8.0)]


print('requests judged', int(mg['done'].sum()), 'of', len(rq), '| valid at 3 / 5 / 10 mm (known feasible):', [int((mg[k] & known).sum()) for k in ('valid3', 'valid5', 'valid10')], '| valid at 3 mm, not known feasible:', int((mg['valid3'] & ~known).sum()))
r = row(mg['valid3']); print('MimicGen official, 3 mm: all / <=14 / 28 / 42 / 56 cm:', ' & '.join(f'{x:.1f}' for x in r)); print('   at 5 mm:', ' & '.join(f'{x:.1f}' for x in row(mg['valid5'])), '| at 10 mm:', ' & '.join(f'{x:.1f}' for x in row(mg['valid10'])))
bad = known & ~mg['valid3']; u, c = np.unique(mg['reason'][bad], return_counts=True); print('   failure reasons on known feasible:', dict(zip(u.tolist(), c.tolist())), '| failures within the first 1 % of the path:', int((mg['fail_frac'][bad] < 0.01).sum()), 'of', int(bad.sum()))
print('   by scale:', [round(100 * (mg['valid3'] & known)[a == s].sum() / known[a == s].sum(), 1) for s in sorted(set(a))], '| simulation time per request: median', round(float(np.median(mg['t'])), 1), 's, sum', round(float(mg['t'].sum()) / 3600, 1), 'h')
kin = np.load(f'{RUNS}/e1/mimic_osc.npz')['valid']; cp = np.load(f'{RUNS}/e1/cpgen_kp.npz')['valid']; v = mg['valid3']
print('   against the kinematic replay: both', int((v & kin & known).sum()), 'only official', int((v & ~kin & known).sum()), 'only kinematic', int((kin & ~v & known).sum()), '| against CP-Gen: both', int((v & cp & known).sum()))
K = {lv: E7.known(lv)[0] for lv in E7.LEVELS}
for name, lab in (('mimicgen', r'MimicGen~\cite{mandlekar2023mimicgen}'), ('replay', 'Pose replay (kinematic)'), ('cpgen', r'CP-Gen~\cite{lin2025constraint}')):
    if not os.path.exists(f'{E7.OUT}/{name}.npz'):
        print(name, 'not run'); continue
    w = np.load(f'{E7.OUT}/{name}.npz')['valid']; P = np.array([[100 * (w[s, k] & K[E7.LEVELS[k]]).sum() / K[E7.LEVELS[k]].sum() for k in range(4)] for s in range(4)])
    tight = [P[s, k] for s in range(4) for k in range(4) if k > s]; rest = [P[s, k] for s in range(4) for k in range(4) if k <= s]; print(f'{name}: tighter than demonstrated: max {max(tight):.1f}; otherwise {min(rest):.1f} to {max(rest):.1f}')
    for s in range(4):
        print((lab if s == 0 else '') + f' & {E7.LEVELS[s]} & ' + ' & '.join((r'\cellcolor{gray!25}' if k > s else '') + f'{P[s, k]:.1f}' for k in range(4)) + r' \\')
