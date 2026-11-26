"""The lean core (augment/fast) against the reference implementation (augment/gen.py, augment/starts.py).
    python -m augment.fast_check          # -> augment/runs/fast_check.log
1  model: tool point, tilt, clearances and their gradients on random configurations
2  start projection: the same seeds through both
3  stepper: the same starts of the same requests through both; end reason, progress, largest joint difference of the two
   output paths; every complete path of the lean core through the independent verifier
4  time per step and per trial on one thread
"""
import time
import numpy as np, torch
from . import gen as G, task as T, starts as ST, scene as SC, verify as V, fast as F

SPEC = [('s_curve', 1, (0.55, 0), 5), ('spiral', 4, (0.55, 0), 30), ('spiral', 8, (0.55, 0), 30), ('spiral', 2, (0.25, 0), 30), ('spiral', 4, (0.55, 0.4), 5), ('round_rect', 8, (0.55, 0), 30), ('loops', 8, (0.55, 0.4), 30), ('spiral', 6, (0.55, 0), 5)]


def main():
    torch.set_num_threads(1); m = G.Model(device='cpu'); f = F.Fast(); rng = np.random.default_rng(0); q = rng.uniform(SC.LMT_LO, SC.LMT_UP, (2000, 7))
    with torch.no_grad():
        pk = {k: v.numpy() for k, v in m.pack(torch.as_tensor(q)).items()}
    fp = [f.pack(x) for x in q]; d = {k: max(np.abs(fp[i][k] - pk[k][i]).max() for i in range(len(q))) for k in ('p', 'ang', 'clear', 'tool', 'g_ang', 'g_clear', 'g_tool')}
    print('1  model, 2000 random configurations, largest difference:', ', '.join(f'{k} {v:.1e}' for k, v in d.items()))
    L = SC.L_REACH; reqs = [T.Request(fam, 0, a, (c[0] * L, c[1] * L), cone) for fam, a, c, cone in SPEC]
    # 2: projection of the first 256 seeds of the pool sequence of each request
    Tq, tree = ST.table(m); tot = agree = 0; dq = 0.0
    for r in reqs:
        rr = np.random.default_rng(1); p0 = r.at([0.0])[0][0]; z = ST._cone_dirs(SC.AXIS_T, 0.9 * r.cone, 8, rr); _, ids = tree.query(np.concatenate([np.repeat(p0[None] * ST.POS_SCALE, 8, 0), z], 1).astype(np.float32), k=32)
        seeds = Tq[ids.reshape(-1)].astype(np.float64); zz = np.repeat(z, 32, 0); TT = lambda x: torch.as_tensor(np.asarray(x), dtype=m.dt)
        qt, conv = ST.project(m, TT(seeds), TT(np.repeat(p0[None], 256, 0)), TT(zz)); okt = (m.legal(qt, r.cone) & conv).numpy(); qf, okf = f.project(seeds, p0, zz, r.cone)
        tot += 256; agree += int((okt == okf).sum()); both = okt & okf; dq = max(dq, np.abs(qt.numpy()[both] - qf[both]).max() if both.any() else 0.0)
    print(f'2  start projection, {tot} seeds: same verdict (converged and legal) for {agree}; largest joint difference where both are legal {dq:.1e} rad')
    # 3: stepper
    cands, _ = ST.pools(m, reqs, n_pool=16); n_same = n_tot = n_term = 0; dmax = []; dprog = []; n_ok = n_valid = 0; t_f = t_steps = 0.0
    for i, r in enumerate(reqs):
        st = cands[i][np.isfinite(cands[i][:, 0])]; paths = G.pad_paths([r], m); S = r.sample(); P = r.at(S)[0]
        ref = G.rollout(m, paths, torch.zeros(len(st), dtype=torch.long), torch.full((len(st),), r.cone, dtype=m.dt), torch.as_tensor(st, dtype=m.dt))
        for j in range(len(st)):
            t0 = time.perf_counter(); t, so, qo, stat = f.rollout(S, P, r.cone, st[j]); t_f += time.perf_counter() - t0; t_steps += stat[0]; n_tot += 1; same = t == ref['term'][j] and abs(stat[3] - ref['s'][j]) < 1e-6; n_same += same; n_term += t == ref['term'][j]; dprog.append(abs(stat[3] - ref['s'][j]) / r.length)
            if same and len(so) == len(ref['S'][j]):
                dmax.append(np.abs(qo - ref['Q'][j]).max())
            if t == 0:
                n_ok += 1; n_valid += V.verify(r, so, qo)['status'] == 'valid'
    print(f'3  stepper, {n_tot} starts of {len(reqs)} requests: same end reason for {n_term}; same end reason and same progress (1e-6 m) for {n_same}; the others stop within {100 * max(dprog):.1f} % of the path of each other')
    print(f'   largest joint difference of the two output paths ({len(dmax)} runs with the same number of points): median {np.median(dmax):.1e}, max {np.max(dmax):.1e} rad')
    print(f'   complete paths of the lean core: {n_ok}, valid in the independent verifier: {n_valid}')
    print(f'4  one thread: {1e6 * t_f / t_steps:.1f} microseconds per step ({t_steps:.0f} steps, {1e3 * t_f / n_tot:.1f} ms per trial on average)')


if __name__ == '__main__':
    main()
