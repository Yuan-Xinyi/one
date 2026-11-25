"""Part A of the work order of 11-25 evening: experiment 0 on 500 new joint-walk paths per robot (the paper's generator,
seed 1125, compose/runs/exp0/jw500/<robot>_tasks.npz; start = the first configuration of the generating joint trajectory),
with the parameters chosen on the validation paths (compose/runs/exp0/tune_<robot>.json), unchanged.
    python -m compose.exp0_a <robot> <cone> main        # the six rows -> compose/runs/exp0/a_<robot>_c<cone>.npz
    python -m compose.exp0_a <robot> <cone> sens [n]    # margin ascent + layer with each parameter at -50 % and +50 % (first n paths) -> a_sens_<robot>_c<cone>.json
"""
import json, os, sys
import numpy as np
import compose.exp0_layer as e

ROWS = ['ours', 'ours+layer', 'wq+layer', 'margin+layer', 'margin', 'task+layer']
SHARED = dict(alpha=5.0, m_safe=0.1, speed=0.5)


def load(rob, n=None):
    z = np.load(f'{e.OUT}/jw500/{rob}_test500.npz'); s = slice(None, n)
    spec = {'q0': z['q0'][s], 'p0': z['pts'][s, 0], 'line_dir': z['tan'][s, 0], 'n_target': z['nrm'][s, 0], 'path_pts': z['pts'][s], 'path_tan': z['tan'][s],
            'path_nrm': z['nrm'][s], 'figure_length': z['length'][s].astype(np.float32)}
    return spec, z['q0'][s].astype(np.float32), z['length'][s].astype(np.float32)


def params(best, cone, method):
    b = best[str(cone)]; base = method.split('+')[0]; p = dict(b['layer'])
    if base == 'wq':
        p['gain'] = b['wq']
    if base == 'margin':
        p['speed'] = b['margin']
    return p


def main():
    rob, cone, part = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    best = json.load(open(f'{e.OUT}/tune_{rob}.json'))['best']; c = None if cone == 30 else cone
    if part == 'main':
        spec, q0, L = load(rob); out = {'L': L}
        for m in ROWS + ['margin+layer@shared']:
            # @shared: one parameter set for the three robots and both tolerances (alpha 5, m_safe 0.1, speed 0.5 rad/s)
            r = e.run(rob, 'jointwalk', spec, q0, L, c, m.split('@')[0], **(SHARED if m.endswith('@shared') else params(best, cone, m)))
            out.update({f'{m}/{k}': v for k, v in r.items() if k != 'W'})
            np.savez_compressed(f'{e.OUT}/a_{rob}_c{cone}.npz', **out)
    else:
        n = int(sys.argv[4]) if len(sys.argv) > 4 else None; spec, q0, L = load(rob, n); p0 = dict(params(best, cone, 'margin+layer'), tau=0.1)
        jp = f'{e.OUT}/a_sens_{rob}_c{cone}.json'; J = json.load(open(jp)) if os.path.exists(jp) else {}
        for name, f in [('base', 1.0)] + [(k, f) for k in ('alpha', 'm_safe', 'speed', 'tau') for f in (0.5, 1.5)]:
            key = f'{name}x{f:g}'
            if key in J:
                continue
            p = dict(p0)
            if name != 'base':
                p[name] = p0[name] * f
            r = e.run(rob, 'jointwalk', spec, q0, L, c, 'margin+layer', **p)
            J[key] = dict(S=float(r['ok'].mean() * 100), stroke=float(r['stroke'].mean()), n=int(len(L)), params=p); json.dump(J, open(jp, 'w'), indent=0)


if __name__ == '__main__':
    main()
