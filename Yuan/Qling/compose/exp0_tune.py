"""Experiment 0, parameters of the correction layer and of the one-step rules, chosen on the validation paths
(runs/eval_records/jwval100 of the paper repository), per robot and tolerance.
    python -m compose.exp0_tune <robot>
Stage 1: barrier rate alpha and safety band m_safe of the layer, with the null space left still (task) and with the margin
ascent.  Stage 2, with the layer of stage 1: gain of the manipulability gradient and of the classical law, speed of the
margin ascent.  Criterion: S, then the mean stroke.  Result: compose/runs/exp0/tune_<robot>.json.
"""
import json, os, sys
import compose.exp0_layer as e

rob = sys.argv[1]; out = f'{e.OUT}/tune_{rob}.json'; os.makedirs(e.OUT, exist_ok=True)
family, spec, q_start, L_lo = e.load_group(f'jwval100/{rob}_jointwalk_gtstart')
res = json.load(open(out)) if os.path.exists(out) else {}


def score(cone, method, **p):
    key = f'c{cone}|{method}|' + ','.join(f'{k}={v:g}' for k, v in sorted(p.items()))
    if key not in res:
        r = e.run(rob, family, spec, q_start, L_lo, None if cone == 30 else cone, method, **p)
        res[key] = [float(r['ok'].mean() * 100), float(r['stroke'].mean())]; json.dump(res, open(out, 'w'), indent=0)
    return tuple(res[key])


best = {}
for cone in (30, 5):
    grid = [(a, m) for a in (5.0, 10.0, 20.0) for m in (0.0, 0.05, 0.1)]
    s1 = {g: (score(cone, 'task+layer', alpha=g[0], m_safe=g[1]), score(cone, 'margin+layer', alpha=g[0], m_safe=g[1], speed=1.0)) for g in grid}
    lay = max(grid, key=lambda g: (s1[g][0][0] + s1[g][1][0], s1[g][0][1] + s1[g][1][1])); L = dict(alpha=lay[0], m_safe=lay[1])
    gw = max((1.0, 3.0, 10.0), key=lambda k: score(cone, 'wq+layer', gain=k, **L))
    gn = max((1.0, 3.0, 10.0), key=lambda k: score(cone, 'nullspace+layer', gain=k, **L))
    sp = max((0.5, 1.0, 2.0), key=lambda k: score(cone, 'margin+layer', speed=k, **L))
    best[cone] = dict(layer=L, wq=gw, nullspace=gn, margin=sp)
    print(f'CHOSEN {rob} cone {cone}: {best[cone]}', flush=True)
res['best'] = {str(k): v for k, v in best.items()}; json.dump(res, open(out, 'w'), indent=0)
