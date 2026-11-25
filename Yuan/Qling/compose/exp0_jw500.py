"""The 500 test paths of part A: the paths generated with the paper's generator and new seeds (compose/runs/exp0/jw500/
<robot>_tasks.npz, seed 1125, and jw500b/<robot>_tasks.npz, seed 1126, as a reserve), without the paths whose start
configuration is also the start of one of the 500 old walks (from which the paper's test and validation paths were picked).
    python -m compose.exp0_jw500 <robot>      # -> compose/runs/exp0/jw500/<robot>_test500.npz
"""
import sys, numpy as np
rob = sys.argv[1]; D = 'compose/runs/exp0'
old = np.load(f'/home/lqin/sustained-line-following/runs/eval_records/jointwalk/{rob}_tasks.npz')['q0']
keep = {}; n_drop = 0
for f in (f'{D}/jw500/{rob}_tasks.npz', f'{D}/jw500b/{rob}_tasks.npz'):
    z = np.load(f); fresh = np.abs(z['q0'][:, None] - old[None]).max(-1).min(1) > 1e-6; n_drop += int((~fresh).sum())
    for k in ('q_gt', 'pts', 'tan', 'nrm', 'length', 'q0'):
        keep.setdefault(k, []).append(z[k][fresh])
out = {k: np.concatenate(v)[:500] for k, v in keep.items()}
np.savez(f'{D}/jw500/{rob}_test500.npz', **out)
print(f'{rob}: {len(out["length"])} paths kept ({n_drop} dropped for a start shared with the old walks); length min / mean / max {out["length"].min():.2f} / {out["length"].mean():.2f} / {out["length"].max():.2f} m')
