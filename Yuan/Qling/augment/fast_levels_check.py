"""The lean core with constraint levels (augment/fast.py, Fast(tool='plate', level=...)) against the reference implementation
(augment/levels.py) on development requests of augment/e2dev.py: the same starts, end reason and progress of every trial; the
level projection of the same seeds.
    python -m augment.fast_levels_check [n_requests]          # -> augment/runs/fast_levels_check.log
"""
import os, sys
import numpy as np, torch
from . import levels as LV, e2dev as E2, fast as F, gen as G, scene as SC, starts as ST

OUT = os.path.join(os.path.dirname(__file__), 'runs')


def main():
    nreq = int(sys.argv[1]) if len(sys.argv) > 1 else 16; lines = []
    for lv in LV.LEVELS:
        m = LV.LModel(level=lv); f = F.Fast('plate', lv); rq = E2.requests(lv)[::max(1, 160 // nreq)][:nreq]; cands, st = LV.pools(m, rq, n_pool=16); starts = [c[np.isfinite(c[:, 0])] for c in cands]
        ref = LV.trials(m, rq, starts); same = tot = 0; dprog = []; dq = []; terms = np.zeros((6, 6), int)
        for r, s0, o in zip(rq, starts, ref):
            S = r.sample(); P = r.at(S)[0]
            for j, q0 in enumerate(s0):
                t, so, qo, stt = f.rollout(S, P, r.cone, q0, dir=r.dir if lv == 'C4' else None); tot += 1; same += int(t == o['term'][j]); terms[o['term'][j], t] += 1; dprog.append(abs(stt[3] - o['s'][j]) / r.length)
                if t == 0 and o['term'][j] == 0:
                    Sr, Qr = o['paths'][j]; n = min(len(qo), len(Qr)); dq.append(np.abs(qo[-1] - Qr[-1]).max())
        # the level projection: the pool's seeds of the first request, reference verdicts against lean verdicts
        r = rq[0]; Tq, tree = LV.table(m); rng = np.random.default_rng(0); flat = lv in ('C3', 'C4'); p0 = r.at([0.0])[0][0]; d = ST._cone_dirs(SC.AXIS_T, (0.0 if flat else 0.9) * r.cone, 32, rng)
        _, ids = tree.query(np.concatenate([np.repeat(p0[None] * ST.POS_SCALE, 32, 0), d], 1).astype(np.float32), k=8); seeds = Tq[ids.reshape(-1)].astype(np.float64); zz = np.repeat(d, 8, 0)
        TT = lambda x: torch.as_tensor(np.asarray(x), device=m.dev, dtype=m.dt)
        with torch.no_grad():
            q, conv = ST.project(m, TT(seeds), TT(np.repeat(p0[None], len(seeds), 0)), TT(zz)); dirs = TT(np.repeat(r.dir[None], len(seeds), 0)) if lv == 'C4' else None; P0 = TT(np.repeat(p0[None], len(seeds), 0))
            if LV.NROW[lv] > 3:
                for _ in range(40):
                    A, b = m.rows(q, m.lite(q), P0, dirs); q = (q + (LV._pinv(A, 1e-10) @ b.unsqueeze(-1)).squeeze(-1)).clamp(m.lo, m.hi)
                _, b = m.rows(q, m.lite(q), P0, dirs); conv = conv & (b.abs().amax(1) < 1e-5)
                if lv == 'C4':
                    conv = conv & (m.residuals(q, dirs)[1] < 1e-3)
            okr = (m.legal(q, TT(np.full(len(seeds), r.cone))) & conv).cpu().numpy(); qr = q.cpu().numpy()
        ql, okl = f.project(seeds, p0, zz, r.cone, dir=r.dir if lv == 'C4' else None); both = okr & okl
        lines.append(f'{lv}: {tot} trials on {len(rq)} requests: same end reason {same} ({100 * same / max(tot, 1):.1f}%); progress difference / path length: median {np.median(dprog):.2e}, max {np.max(dprog):.2e}; '
                     f'last configuration of trials complete in both: max difference {np.max(dq) if dq else float("nan"):.2e} rad over {len(dq)}; end reasons reference (rows) x lean (columns):\n{terms}\n'
                     f'   level projection of {len(seeds)} seeds: reference legal {int(okr.sum())}, lean legal {int(okl.sum())}, same verdict {int((okr == okl).sum())}, largest joint difference where both legal {np.abs(ql[both] - qr[both]).max() if both.any() else float("nan"):.2e} rad')
        print(lines[-1], flush=True)
    open(f'{OUT}/fast_levels_check.log', 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
