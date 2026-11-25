"""Plan v3, experiments 1 and 3 (the part without the predictor) on the xArm7: job tables.
    python -m compose.v3_exp1 given       # 1a: base rule and the paper's policy from the given start (a random one of the 512 candidates), 30 and 5 deg
    python -m compose.v3_exp1 alt         # 1a: failed runs of the base rule; at every frame (10 %, 20 %, ... of the path, before the failure) the
                                          #     null-space direction is replaced by 32 random ones over the 5 % of the path before the frame
    python -m compose.v3_exp1 change      # 1b: the constraint changes at 30-70 % of the path (base -> X: cone 5 deg; base -> Y: the wall), witness start
    python -m compose.v3_exp1 stack       # 3:  four compositions from the witness start; 64 candidates per path under X, Y and both
Frames, change points and random directions are drawn once here with fixed seeds.
"""
import sys
import numpy as np
import compose.v3_jobs as J
import compose.exp0_a as A

FE = 'compose/runs/exp0/e0/feat_xarm7_new_c{}.npz'; N = 500; NDIR = 32
spec, QW, L = A.load('xarm7'); WL = np.load('compose/runs/v3/test500_xarm7_walls.npz')
tag = lambda m: m.replace('+', '_')
unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)


def given():
    for cone in (30, 5):
        z = np.load(FE.format(cone)); q0 = z['cands'][np.arange(N), z['order'][:, 0]]
        for m in ('margin+layer', 'ours', 'ours+layer'):
            J.save_job(f'e1a_given_c{cone}_{tag(m)}', 'test', m, cone, np.arange(N), q0)


def alt():
    for cone in (30, 5):
        z = np.load(FE.format(cone)); q0 = z['cands'][np.arange(N), z['order'][:, 0]]; b = J.collect(f'e1a_given_c{cone}_margin_layer')
        rng = np.random.default_rng(100 + cone); t, k = [], []
        for i in np.nonzero(~b['ok'])[0]:
            for kk in range(1, 10):
                if 0.1 * kk * L[i] >= b['stroke'][i]:
                    break
                t += [i] * NDIR; k += [kk] * NDIR
        t, k = np.array(t), np.array(k)
        J.save_job(f'e1a_alt_c{cone}', 'test', 'margin+layer', cone, t, q0[t], win0=(0.1 * k - 0.05) * L[t], win1=0.1 * k * L[t], win_u=unit(rng.normal(size=(len(t), 7))), frame=k)
        print(f'cone {cone}: base rule fails on {int((~b["ok"]).sum())} of {N} given starts; {len(np.unique(t))} of them have a frame before the failure; {len(t)} rollouts')


def alt20():
    """Supplement to 1a (not in the plan): the same frames and failed runs, the random direction held over the 20 % of the path before the frame."""
    for cone in (30, 5):
        z = np.load(FE.format(cone)); q0 = z['cands'][np.arange(N), z['order'][:, 0]]; j = np.load(f'{J.D}/jobs/e1a_alt_c{cone}.npz'); t, k = j['task'], j['sc_frame']
        rng = np.random.default_rng(200 + cone)
        J.save_job(f'e1a_alt20_c{cone}', 'test', 'margin+layer', cone, t, q0[t], win0=np.maximum(0.1 * k - 0.2, 0.0) * L[t], win1=0.1 * k * L[t], win_u=unit(rng.normal(size=(len(t), 7))), frame=k)


def change():
    rng = np.random.default_rng(5); sc_ = (rng.uniform(0.3, 0.7, N) * L).astype(np.float32); T = np.arange(N); np.save(f'{J.D}/jobs/e1b_change_arc.npy', sc_)
    TAU = dict(t05=0.1, t2=0.4, start=1e9)          # notice: 0.5 s and 2 s at 0.2 m/s, or from the start

    def block(kind, know):
        if kind == 'X':
            return dict(cone_tight=np.full(N, 5.0), cone_from=sc_, know_cone=know)
        return dict(wall_n=WL['wall_n'], wall_d=WL['wall_d'], wall_from=sc_, know_wall=know)
    for kind in ('X', 'Y'):
        for m in ('margin+layer', 'ours', 'ours+layer'):
            J.save_job(f'e1b_{kind}_unaware_{tag(m)}', 'test', m, 30, T, QW, **block(kind, sc_))
        for name, d in TAU.items():
            know = np.maximum(sc_ - d, 0.0).astype(np.float32)
            J.save_job(f'e1b_{kind}_aware_{name}', 'test', 'margin+layer', 30, T, QW, **block(kind, know))
            rr = np.random.default_rng(hash((kind, name)) % 1000 + 7); t = np.repeat(T, NDIR); b = block(kind, know)
            J.save_job(f'e1b_{kind}_ref_{name}', 'test', 'margin+layer', 30, t, QW[t], **{k_: x[t] for k_, x in b.items()},
                       win0=np.maximum(sc_ - min(d, 0.4), 0.0)[t], win1=sc_[t], win_u=unit(rr.normal(size=(len(t), 7))))


def stack():
    T = np.arange(N); wall = dict(wall_n=WL['wall_n'], wall_d=WL['wall_d'], wall_from=np.zeros(N, np.float32))
    for comp, cone, sc in (('base', 30, {}), ('X', 5, {}), ('Y', 30, wall), ('XY', 5, wall)):
        for m in ('margin+layer', 'ours', 'ours+layer', 'wq+layer'):
            J.save_job(f'e3_w_{comp}_{tag(m)}', 'test', m, cone, T, QW, **sc)
    z = np.load(FE.format(5)); o = z['order'][:, :64]; t, j = np.nonzero(o >= 0); c = o[t, j]; q0 = z['cands'][t, c]
    for comp, cone, w in (('X', 5, False), ('Y', 30, True), ('XY', 5, True)):
        J.save_job(f'e3_c_{comp}', 'test', 'margin+layer', cone, t, q0, cand=c, **({k: x[t] for k, x in wall.items()} if w else {}))
    print('candidates:', len(t), 'rows per composition')


if __name__ == '__main__':
    dict(given=given, alt=alt, alt20=alt20, change=change, stack=stack)[sys.argv[1]]()
