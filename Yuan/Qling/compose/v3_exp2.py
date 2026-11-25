"""Plan v3, experiment 2: evaluation jobs of the rule with foresight (xArm7).
    python -m compose.v3_exp2 tune          # validation paths, given start (8 random candidates per path), beta in 0.5 1 2 4, predictor seed 0
    python -m compose.v3_exp2 pick          # prints the chosen beta (largest completion summed over 30 and 5 deg) and writes compose/runs/v3/beta.txt
    python -m compose.v3_exp2 test          # test paths: given start (30, 5 deg) and the announced changes (0.5 s, 2 s), three predictor seeds
"""
import sys
import numpy as np
import compose.v3_jobs as J

BETAS = (0.5, 1.0, 2.0, 4.0)


def tune():
    spec, _, L = J.taskset('val')
    for cone in (30, 5):
        C = np.load(f'{J.D}/val_xarm7_cands_c{cone}.npz')['cands'][:, :8]; t, j = np.nonzero(np.isfinite(C[:, :, 0]))
        J.save_job(f'e2_tune_c{cone}_base', 'val', 'margin+layer', cone, t, C[t, j])
        for b in BETAS:
            J.save_job(f'e2_tune_c{cone}_b{b:g}', 'val', f'fore0b{b:g}+layer', cone, t, C[t, j])


def pick():
    res = {}
    for b in BETAS:
        r = [J.collect(f'e2_tune_c{c}_b{b:g}') for c in (30, 5)]; res[b] = sum(x['ok'].mean() for x in r)
        print(f'beta {b:g}: 30 deg {r[0]["ok"].mean() * 100:.1f}, 5 deg {r[1]["ok"].mean() * 100:.1f}')
    base = [J.collect(f'e2_tune_c{c}_base')['ok'].mean() * 100 for c in (30, 5)]; best = max(res, key=res.get)
    print(f'base rule: 30 deg {base[0]:.1f}, 5 deg {base[1]:.1f}; chosen beta {best:g}'); open(f'{J.D}/beta.txt', 'w').write(f'{best:g}')


def test():
    b = open(f'{J.D}/beta.txt').read().strip(); N = 500; T = np.arange(N)
    for cone in (30, 5):
        g = np.load(f'{J.D}/jobs/e1a_given_c{cone}_margin_layer.npz')
        for s in (0, 1, 2):
            J.save_job(f'e2_test_given_c{cone}_s{s}', 'test', f'fore{s}b{b}+layer', cone, g['task'], g['q0'])
    for kind in ('X', 'Y'):
        for tau in ('t05', 't2'):
            a = np.load(f'{J.D}/jobs/e1b_{kind}_aware_{tau}.npz')
            for s in (0, 1, 2):
                J.save_job(f'e2_test_{kind}_{tau}_s{s}', 'test', f'fore{s}b{b}+layer', 30, a['task'], a['q0'], **{k[3:]: a[k] for k in a.files if k.startswith('sc_')})


if __name__ == '__main__':
    dict(tune=tune, pick=pick, test=test)[sys.argv[1]]()
