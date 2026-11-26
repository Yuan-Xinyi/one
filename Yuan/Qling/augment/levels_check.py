"""Checks of the constraint levels (augment/levels.py).
    python -m augment.levels_check          # -> augment/runs/levels_check.log
1  C1 with the marker: levels.rollout against gen.rollout on the same starts (same end reason, progress, paths)
2  rows of the plate tool against central differences of the residuals they belong to
3  the four levels on a few requests: pool sizes, complete and valid paths, residuals of the level's rows on the valid paths
"""
import numpy as np, torch
from . import gen as G, task as T, starts as ST, scene as SC, levels as LV


def main():
    L = SC.L_REACH; m = G.Model(); reqs = [T.Request(f, 0, a, (c[0] * L, c[1] * L), cone) for f, a, c, cone in (('spiral', 4, (0.55, 0), 30), ('loops', 8, (0.55, 0.4), 30), ('spiral', 4, (0.55, 0.4), 5), ('round_rect', 8, (0.55, 0), 30))]
    cands, _ = ST.pools(m, reqs, n_pool=32); lm = LV.LModel(tool='marker', level='C1'); same = tot = 0; dmax = 0.0; TT = lambda x, **k: torch.as_tensor(np.asarray(x), device=m.dev, **k)
    for i, r in enumerate(reqs):
        st = cands[i][np.isfinite(cands[i][:, 0])]; paths = G.pad_paths([r], m); args = (paths, torch.zeros(len(st), dtype=torch.long, device=m.dev), torch.full((len(st),), r.cone, dtype=m.dt, device=m.dev), TT(st, dtype=m.dt))
        a = G.rollout(m, *args); b = LV.rollout(lm, *args); tot += len(st); same += int(((a['term'] == b['term']) & (np.abs(a['s'] - b['s']) < 1e-9)).sum())
        dmax = max([dmax] + [np.abs(a['Q'][j] - b['Q'][j]).max() for j in range(len(st)) if len(a['S'][j]) == len(b['S'][j])])
    print(f'1  C1 with the marker, {tot} starts: same end reason and progress for {same}; largest joint difference of the paths {dmax:.1e} rad')
    # 2: rows against finite differences
    rng = np.random.default_rng(0); q = TT(rng.uniform(np.array(SC.LMT_LO) * 0.8, np.array(SC.LMT_UP) * 0.8, (300, 7)), dtype=m.dt); dirs = TT(np.tile([0.0, 1.0, 0.0], (300, 1)), dtype=m.dt); pm = LV.LModel(level='C4'); pt = torch.zeros(300, 3, device=m.dev, dtype=m.dt)

    def resid(qq):
        pk = pm.pack(qq, grad=False); _, b = pm.rows(qq, pk, pt, dirs); return -b
    pk = pm.pack(q, grad=False); A, _ = pm.rows(q, pk, pt, dirs); fd = torch.zeros_like(A); e = 1e-6
    for j in range(7):
        d = torch.zeros(7, device=m.dev, dtype=m.dt); d[j] = e; fd[:, :, j] = (resid(q + d) - resid(q - d)) / (2 * e)
    print(f'2  rows of the plate at C4 (tool point 3, two plane rows, heading) against central differences, 300 configurations: largest difference {float((A - fd).abs().max()):.1e}')
    # 3: the four levels
    spec = [('s_curve', 1, (0.55, 0)), ('spiral', 2, (0.55, 0)), ('round_rect', 4, (0.55, 0)), ('spiral', 4, (0.55, 0.4)), ('loops', 6, (0.55, 0)), ('spiral', 6, (0.55, 0))]
    print('3  plate tool, cone 15 deg; per request and level: pool / complete / valid of the first 32 candidates; largest plane residual and heading error on the valid paths')
    for lv in LV.LEVELS:
        lm = LV.LModel(level=lv); rq = [LV.LRequest(f, 0, a, (c[0] * L, c[1] * L), 15.0, level=lv) for f, a, c in spec]; cands, st = LV.pools(lm, rq, n_pool=32); starts = [c[np.isfinite(c[:, 0])] for c in cands]; out = LV.trials(lm, rq, starts); line = []
        for r, o, s_ in zip(rq, out, st):
            v = [LV.verify(r, *o['paths'][j]) for j in sorted(o['paths'])]; ok = [x for x in v if x['status'] == 'valid']; bad = {}
            for x in v:
                if x['status'] != 'valid':
                    bad[x['reason']] = bad.get(x['reason'], 0) + 1
            line.append(f"{s_['pool']}/{len(v)}/{len(ok)}" + (f" {bad}" if bad else '') + (f" [{1e3 * max(x.get('max_plane_res', 0) for x in ok):.3f} mm, {max(x.get('max_heading_deg', 0) for x in ok):.3f} deg]" if ok and lv != 'C1' else ''))
        print(f'   {lv}: ' + ' | '.join(line), flush=True)
    print('   requests: ' + ' | '.join(f'{f} a{a:g} x{c[0]:g} y{c[1]:g}' for f, a, c in spec))


if __name__ == '__main__':
    main()
