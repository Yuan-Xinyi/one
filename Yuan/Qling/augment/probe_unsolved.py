"""Stronger probes on the E0 requests that no source has solved (and on those a reference route missed): how many of them are
"not found yet" only because the searches were small?
    python -m augment.probe_unsolved          # -> augment/runs/e0/probe.npz, printed summary
Probe 1  wide beam: first layer of up to 2048 legal configurations from 8192 projections, 2048 nodes per layer, 12 children with
         null-space steps up to 0.1 rad, inner buffers reduced (1 % of the cone, 0.5 mm), 60 s per request, two seeds.
Probe 2  the cheap pipeline with the rule rate 10 rad/m and 40 rad/m from up to 1024 candidates (8192 projections).
Every path counted here passed the independent verifier.
"""
import os, pickle, time
import numpy as np, torch
from . import gen as G, starts as ST, verify as V, refbeam as RB, e0 as E


def main():
    m = G.Model(); rq = E.reqs(); tr = E.load('trial.npz'); refs = {k: E.load(f'ref_{k}.pkl') for k in ('opt', 'beam', 'iklink') if os.path.exists(f'{E.OUT}/ref_{k}.pkl')}; ex = E.load('ext.npz') if os.path.exists(f'{E.OUT}/ext.npz') else None
    solved = tr['valid'].any(1).copy()
    if ex is not None:
        solved[ex['todo'][(ex['valid512'] + ex['valid1024']) > 0]] = True
    wref = np.any([[refs[k][i]['valid'] for i in range(len(rq))] for k in refs], 0); beam_ok = np.array([refs['beam'][i]['valid'] for i in range(len(rq))])
    todo = np.nonzero(~(solved | wref) | (solved & ~beam_ok))[0]; print(f'{len(todo)} requests: {int((~(solved | wref)).sum())} without any valid path, {int((solved & ~beam_ok).sum())} solved by the pipeline and missed by the first beam search', flush=True)
    sub = [rq[i] for i in todo]; t0 = time.time(); first, st = ST.pools(m, sub, n_pool=2048, n_block=8, seed=2); out = dict(todo=todo, first_layer=np.array([s['pool'] for s in st]), wide=np.zeros(len(todo), bool), wide_reach=np.zeros(len(todo)), wide_t=np.zeros(len(todo)))
    for j, r in enumerate(sub):
        s0 = first[j][np.isfinite(first[j][:, 0])]
        for seed in (0, 1):
            sols, info = RB.solve(m, r, s0, K=2048, B=12, dq=0.10, buf_cone=0.01, buf_c=0.0005, budget=60.0, seed=seed, n_out=16); out['wide_reach'][j] = max(out['wide_reach'][j], info['reached'] / r.length); out['wide_t'][j] += info['t']
            if any(V.verify(r, S, Q)['status'] == 'valid' for S, Q in sols):
                out['wide'][j] = True; break
        if j % 10 == 9:
            print(f'  wide beam {j + 1}/{len(sub)}: witnesses {int(out["wide"].sum())}, {time.time() - t0:.0f} s', flush=True)
        np.savez_compressed(f'{E.OUT}/probe.npz', **out)
    print(f'wide beam: valid paths for {int(out["wide"].sum())} of {len(sub)} requests ({int(out["wide"][solved[todo]].sum())} of the {int(solved[todo].sum())} the first beam search had missed); {time.time() - t0:.0f} s', flush=True)
    cands, st = ST.pools(m, sub, n_pool=1024, n_block=8); starts = [c[np.isfinite(c[:, 0])] for c in cands]
    for name, ks in (('ks10', 10.0), ('ks40', 40.0)):
        res, _, _ = E.run_verified(m, sub, starts, ks=ks); out[name] = np.array([int(d['valid'].sum()) for d in res]); np.savez_compressed(f'{E.OUT}/probe.npz', **out)
        print(f'pipeline with rate {ks:g} rad/m and up to 1024 candidates: requests with a valid path {(out[name] > 0).sum()} of {len(sub)} ({int((out[name][~solved[todo]] > 0).sum())} of the unsolved ones)', flush=True)


if __name__ == '__main__':
    main()
