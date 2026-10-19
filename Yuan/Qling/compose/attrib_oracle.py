"""Attribution of the residual failures in the composition environment's hardest group (C) by an oracle union:
every controller we have is run on the same 2048 tasks per family (same seed); a task that any of them completes is
solvable; the per-task arrays were saved by compose.eval --save into compose/runs/oracle_C/*.npz.
Also: paired comparison fb_b vs gp_b (geometric preview) and the negative control (projector observation zeroed).
    python compose/attrib_oracle.py
"""
import glob, os, numpy as np
from scipy.stats import binomtest
D = 'compose/runs/oracle_C'
files = sorted(glob.glob(f'{D}/*.npz')); runs = {os.path.basename(f)[:-4]: np.load(f) for f in files}
fams = [k for k in next(iter(runs.values())).files if not k.endswith('/progress')]
print('controllers:', list(runs))
print('| family | ' + ' | '.join(runs) + ' | union (any) | none |'); print('|---' * (len(runs) + 3) + '|')
tot = {k: [] for k in runs}; union_all = []; base_fail_solved = []; base_fail_unsolved = []
for fam in fams:
    arrs = {k: runs[k][fam].astype(bool) for k in runs if fam in runs[k].files}
    union = np.any(np.stack(list(arrs.values())), 0)
    print(f'| {fam} | ' + ' | '.join(f'{arrs[k].mean():.3f}' if k in arrs else '-' for k in runs) + f' | {union.mean():.3f} | {1 - union.mean():.3f} |')
    for k in arrs: tot[k].append(arrs[k].mean())
    union_all.append(union.mean())
    if 'ineq_fb_b' in arrs:
        f = ~arrs['ineq_fb_b']; base_fail_solved.append((f & union).sum()); base_fail_unsolved.append((f & ~union).sum())
print('| mean | ' + ' | '.join(f'{np.mean(tot[k]):.3f}' for k in runs) + f' | {np.mean(union_all):.3f} | {1 - np.mean(union_all):.3f} |')
if base_fail_solved:
    s, u = sum(base_fail_solved), sum(base_fail_unsolved)
    print(f'fb_b failures: {s + u}; solved by some other controller (control failure) {s} ({s / (s + u):.2f}); solved by nobody (unknown / infeasible under this grammar) {u} ({u / (s + u):.2f})')
if 'ineq_fb_b' in runs and 'ineq_gp_b' in runs:
    a = np.concatenate([runs['ineq_fb_b'][f] for f in fams]).astype(bool); b = np.concatenate([runs['ineq_gp_b'][f] for f in fams]).astype(bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum()); p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    print(f'paired fb_b vs gp_b over {len(a)} tasks: {a.mean():.3f} vs {b.mean():.3f}; discordant +{n01} / -{n10}; exact McNemar p = {p:.3f}')
if 'ineq_fb_b' in runs and 'fb_b_zeroP' in runs:
    a = np.concatenate([runs['ineq_fb_b'][f] for f in fams]).astype(bool); z = np.concatenate([runs['fb_b_zeroP'][f] for f in fams]).astype(bool)
    print(f'negative control (projector observation zeroed): fb_b {a.mean():.3f} -> {z.mean():.3f}')
