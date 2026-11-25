"""Plan v3, experiment 1: how long one trial rollout of the base rule takes on the CPU (one row, no GPU).
    python -m compose.v3_timing [n_tasks]
"""
import sys, time
import numpy as np, torch
import compose.v3_env as v
import compose.exp0_a as A
rec = v.rec; rec.dev = torch.device('cpu'); torch.set_num_threads(1); torch.cuda.synchronize = lambda *a, **k: None   # the paper's rollout synchronises the GPU around the policy call
spec, q0, L = A.load('xarm7'); n = int(sys.argv[1]) if len(sys.argv) > 1 else 6; rows = []
for i in range(n):
    for rep in range(2):          # the second run of a task is timed (the first one pays for compilation and caches)
        t0 = time.time(); r = v.run('xarm7', {k: x[i:i + 1] for k, x in spec.items()}, q0[i:i + 1], L[i:i + 1], 30, 'margin+layer'); dt = time.time() - t0
    env = v.e.LAST['env']; rows.append((L[i], r['stroke'][0], dt, env.lay_calls, 1e3 * env.lay_secs / max(env.lay_calls, 1)))
    print(f'path {L[i]:.2f} m, reached {r["stroke"][0]:.2f} m: {dt:.2f} s for {env.lay_calls} sub-steps = {1e3 * dt / env.lay_calls:.2f} ms per sub-step (rule and layer {rows[-1][4]:.2f} ms)', flush=True)
a = np.array(rows); print(f'median: {np.median(a[:, 2]):.2f} s per trial rollout, {np.median(1e3 * a[:, 2] / a[:, 3]):.2f} ms per 25 ms sub-step; a 50 ms control period holds {0.05 / np.median(a[:, 2] / a[:, 3]):.1f} sub-steps of simulation')
