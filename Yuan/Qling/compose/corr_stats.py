"""How much does the correction layer actually change the flagship's command?  From the traced xArm7 run
(reports/fig_ral/trace_xarm7_corr.npz, written by ral_bench --trace): per control step the norm of the null-space
command before the layer |xi|, the norm of the change |xi' - xi|, and the number of near-active margins; plus the
command total variation with and without the layer (the metric of Pizarro et al. 2025 / CoFiT 2026).
    python compose/corr_stats.py
"""
import numpy as np
d = np.load('reports/fig_ral/trace_xarm7_corr.npz'); dt = float(d['dt'])
key = 'flagship+clip'
al = d[key + '/alive']; xi = d[key + '/xi_pre']; co = d[key + '/corr']; na = d[key + '/nact']
m = al.astype(bool)
rel = co[m] / np.maximum(xi[m], 1e-6)
print(f'steps alive: {m.sum()}; steps with any near-active margin (m < 0.3): {(na[m] > 0).mean():.3f}; steps where the layer changed the command (|dxi| > 1e-3 rad/s): {(co[m] > 1e-3).mean():.3f}')
print(f'relative change |dxi| / |xi|: mean {rel.mean():.3f}, median {np.median(rel):.3f}, 90th pct {np.percentile(rel, 90):.3f}; absolute change mean {co[m].mean():.4f} rad/s vs command mean {xi[m].mean():.3f} rad/s')
for k in ('flagship', 'flagship+clip'):
    q = d[k + '/q']; a = d[k + '/alive'].astype(bool)
    tv = []
    for i in range(q.shape[0]):
        T = int(a[i].sum()) + 1; qd = np.diff(q[i, :T], axis=0) / dt
        if len(qd) > 2: tv.append(np.abs(np.diff(qd, axis=0)).sum(0).mean() / (len(qd) * dt))
    print(f'{k:14s}: command total variation (mean over joints, per second) {np.mean(tv):.3f}')
