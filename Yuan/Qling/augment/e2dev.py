"""A first look at the constraint levels on development sources (toward plan section 12; the formal E2 uses test sources):
does the start-plus-cheap-controller route still cover the requests when rows are added, one tool and one contact rule for all
levels?  4 development sources x 40 transforms (10 per class: mild, large scale, far, both; with rotation) x C1-C4, cone 15 deg.
    python -m augment.e2dev run          # pools of 128 (1024 projections), every candidate tried and verified; 1024 candidates for the unsolved; beam search
    python -m augment.e2dev table        # -> augment/runs/e2dev/tables.md
"""
import math, os, pickle, sys, time
import numpy as np, torch
from . import task as T, scene as SC, levels as LV, gen as G

OUT = os.path.join(os.path.dirname(__file__), 'runs', 'e2dev'); os.makedirs(OUT, exist_ok=True); SOURCES = ('s_curve', 'spiral', 'round_rect', 'loops'); CLASSES = ('温和', '仅大尺度', '仅远位置', '联合极端'); NP = 128


def transforms():
    """(source, class, scale, centre, rotation) of the 160 transforms: fixed draws, the same for every level."""
    rng = np.random.default_rng(20261127); L = SC.L_REACH; out = []
    for f in SOURCES:
        for c in range(4):
            for _ in range(10):
                a = rng.uniform(4.0, 8.0) if c in (1, 3) else rng.uniform(0.8, 1.2)
                if c in (2, 3):
                    while True:
                        ctr = (rng.uniform(T.GRID_X[0], T.GRID_X[-1]) * L, rng.uniform(T.GRID_Y[0], T.GRID_Y[-1]) * L)
                        if math.hypot(ctr[0] - T.SRC_CENTRE[0], ctr[1] - T.SRC_CENTRE[1]) >= 0.30 * L:
                            break
                else:
                    r, th = 0.10 * L * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi); ctr = (T.SRC_CENTRE[0] + r * math.cos(th), T.SRC_CENTRE[1] + r * math.sin(th))
                out.append((f, c, a, ctr, rng.uniform(-180.0, 180.0)))
    return out


def requests(level):
    return [LV.LRequest(f, 0, a, ctr, 15.0, level=level, psi=psi, uid=f'e2dev-{i:03d}-{level}') for i, (f, c, a, ctr, psi) in enumerate(transforms())]


def run_verified(m, rq, starts, group=40):
    """Stepper from the starts; per request the complete paths are verified in candidate order until one is valid.
    Returns per request: term, first (index of the first valid candidate, -1: none), rejected (complete paths the verifier refused)."""
    res = []
    for a in range(0, len(rq), group):
        sub = rq[a:a + group]; out = LV.trials(m, sub, starts[a:a + group])
        for r, o in zip(sub, out):
            first, rej = -1, 0
            for j in sorted(o['paths']):
                if LV.verify(r, *o['paths'][j])['status'] == 'valid':
                    first = j; break
                rej += 1
            res.append(dict(term=o['term'], first=first, rejected=rej))
    return res


def run():
    for lv in LV.LEVELS:
        t0 = time.time(); m = LV.LModel(level=lv); rq = requests(lv); cands, st = LV.pools(m, rq, n_pool=NP); starts = [c[np.isfinite(c[:, 0])] for c in cands]; res = run_verified(m, rq, starts)
        first = np.array([d['first'] for d in res]); term = np.full((len(rq), NP), -1, np.int8); rej = sum(d['rejected'] for d in res)
        for i, d in enumerate(res):
            term[i, :len(d['term'])] = d['term']
        print(f'{lv}: pools and trials {time.time() - t0:.0f} s; pool empty {sum(len(s) == 0 for s in starts)}; requests with a valid path {int((first >= 0).sum())} of {len(rq)}; complete trials {int((term == 0).sum())} of {int((term >= 0).sum())}; complete paths rejected by the verifier {rej}', flush=True)
        todo = np.nonzero(first < 0)[0]; ext = np.zeros(len(rq), bool)
        if len(todo):
            c2, _ = LV.pools(m, [rq[i] for i in todo], n_pool=1024, n_block=8); r2 = run_verified(m, [rq[i] for i in todo], [c[np.isfinite(c[:, 0])][len(starts[i]):] for c, i in zip(c2, todo)]); ext[todo] = [d['first'] >= 0 for d in r2]
        t1 = time.time(); fl, _ = LV.pools(m, rq, n_pool=512, n_block=4, seed=1); bm = np.zeros(len(rq), bool); breach = np.zeros(len(rq))
        for i, r in enumerate(rq):
            sols, info = LV.beam(m, r, fl[i][np.isfinite(fl[i][:, 0])]); breach[i] = info['reached'] / r.length; bm[i] = any(LV.verify(r, S, Q)['status'] == 'valid' for S, Q in sols[:4])
        ok = first >= 0; print(f'   1024 candidates recover {int(ext.sum())} of {len(todo)}; beam search {time.time() - t1:.0f} s: witnesses {int(bm.sum())}; beam only {int((bm & ~ok & ~ext).sum())}, pipeline only {int(((ok | ext) & ~bm).sum())}', flush=True)
        np.savez_compressed(f'{OUT}/{lv}.npz', first=first, term=term, n=np.array([len(s) for s in starts]), ext=ext, beam=bm, beam_reach=breach, cls=np.array([t[1] for t in transforms()]), src=np.array([SOURCES.index(t[0]) for t in transforms()]))


def table():
    W = ['| 层级 | 等式行数 | 组 | 请求 | 候选池为空 | 束搜索有见证 | 流水线 128 个候选内有解 | 加到 1024 个 | 已知可行 | 已知可行里：Try-1 | Try-8 | Try-32 | Try-128 |', '|' + '---|' * 13]
    for lv in LV.LEVELS:
        z = np.load(f'{OUT}/{lv}.npz'); first, cls = z['first'], z['cls']; ok = first >= 0; known = ok | z['ext'] | z['beam']
        for name, m in [(c, cls == k) for k, c in enumerate(CLASSES)] + [('全部', np.ones(len(cls), bool))]:
            den = m & known; tk = [f'{100 * (ok & (first < K) & den).sum() / max(den.sum(), 1):.0f}%' for K in (1, 8, 32, 128)]
            W.append(f'| {lv} | {LV.NROW[lv]} | {name} | {m.sum()} | {(m & (z["n"] == 0)).sum()} | {(m & z["beam"]).sum()} | {(m & ok).sum()} | {(m & (ok | z["ext"])).sum()} | {den.sum()} | ' + ' | '.join(tk) + ' |')
    open(f'{OUT}/tables.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))


if __name__ == '__main__':
    {'run': run, 'table': table}[sys.argv[1]]()
