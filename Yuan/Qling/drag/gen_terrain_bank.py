"""Procedural terrain bank for the generalist bottle-terrain policy.

Family: flat table up to the fold line y=0.48, then 1-3 piecewise-linear
segments (first climbs; later ones flat / up / down, 15-45 deg), total
horizontal extent <= 0.24 m, height in [0, 0.10] m, then a flat tail.
The single-45-ramp and hill tasks are members (up to the finite tail).

For each terrain the resting-field tables (terrain.build_tables, shared
y/psi grids across the bank) and a dense height profile are precomputed;
BottleTerrainEnv binds env slot e to bank entry e % T for its lifetime.

Usage:
    python -m drag.gen_terrain_bank --out drag/data/bank_train.npz \
        --n 96 --seed 0
    python -m drag.gen_terrain_bank --out drag/data/bank_eval.npz \
        --n 32 --seed 1000
    python -m drag.gen_terrain_bank --out drag/data/bank_canon.npz --canon
"""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .terrain import Terrain, build_tables

Y0 = 0.48                 # fold line (matches BottleSlopeEnv.Y_FOLD)
Z_MAX = 0.10
Y_BUDGET = 0.24
BODY_R = 0.0375           # BottleCompareEnv.BOTTLE_R / _L (kept literal:
HALF_L = 0.168 / 2        # importing the env pulls in torch/cuda)
TAB_Y = (0.13, 0.90, 771)
TAB_NPSI = 61
PROF_Y = (0.0, 1.0, 1001)


def sample_knots(rng):
    knots = [(-1.0, 0.0), (Y0, 0.0)]
    y, z = Y0, 0.0
    for i in range(int(rng.integers(1, 4))):
        rem = Y0 + Y_BUDGET - y
        if rem < 0.04:
            break
        if i == 0:
            ang = math.radians(rng.uniform(15, 45))
        else:
            r = rng.random()
            if r < 0.25:
                ang = 0.0
            elif r < 0.55:
                ang = math.radians(rng.uniform(15, 45))
            else:
                ang = -math.radians(rng.uniform(15, 45))
        run = float(rng.uniform(0.04, min(0.12, rem)))
        if ang != 0.0:
            z2 = float(np.clip(z + run * math.tan(ang), 0.0, Z_MAX))
            run = abs(z2 - z) / math.tan(abs(ang))
            if run < 0.03:
                continue
            z = z2
        y += run
        knots.append((round(y, 5), round(z, 5)))
    knots.append((1.5, z))
    return knots


CANON = [
    # 45-deg ramp through the whole goal band (slope45 stand-in; the
    # native env's ramp is infinite -- identical over goals y<=0.60)
    [(-1.0, 0.0), (Y0, 0.0), (Y0 + 0.12, 0.12), (1.5, 0.12)],
    # the exact hill task: 45-deg ramp, 8 cm rise, plateau
    [(-1.0, 0.0), (Y0, 0.0), (Y0 + 0.08, 0.08), (1.5, 0.08)],
]


def build_one(knots):
    t = Terrain(knots)
    tab = build_tables(t, BODY_R, HALF_L, TAB_Y[0], TAB_Y[1],
                       ny=TAB_Y[2], npsi=TAB_NPSI)
    hy = np.linspace(*PROF_Y)
    return tab, t.h(hy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=96)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--canon', action='store_true')
    ap.add_argument('--workers', type=int, default=24)
    args = ap.parse_args()

    if args.canon:
        all_knots = CANON
    else:
        rng = np.random.default_rng(args.seed)
        all_knots = [sample_knots(rng) for _ in range(args.n)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(build_one, all_knots))

    T = len(all_knots)
    K = max(len(k) for k in all_knots)
    ky = np.zeros((T, K))
    kz = np.zeros((T, K))
    nk = np.zeros(T, dtype=np.int64)
    for i, k in enumerate(all_knots):
        nk[i] = len(k)
        ky[i, :len(k)] = [p[0] for p in k]
        kz[i, :len(k)] = [p[1] for p in k]
        ky[i, len(k):] = k[-1][0]          # pad: repeat last knot
        kz[i, len(k):] = k[-1][1]
    tab0 = results[0][0]
    stack = {f: np.stack([r[0][f] for r in results]).astype(np.float32)
             for f in ('dz', 'phi', 'c', 'k', 'zp', 'pp')}
    np.savez_compressed(
        args.out, y=tab0['y'].astype(np.float32),
        psi=tab0['psi'].astype(np.float32),
        prof_y=np.linspace(*PROF_Y).astype(np.float32),
        prof_z=np.stack([r[1] for r in results]).astype(np.float32),
        knots_y=ky, knots_z=kz, n_knots=nk, seed=args.seed, **stack)
    kmax = stack['k'].reshape(T, -1)
    print(f'{T} terrains -> {args.out}')
    print(f'  folds/terrain: {np.bincount(nk - 3)[1:]}'
          f'  (index = interior knots)')
    print(f'  max height: {kz.max():.3f}  '
          f'|k| p50/p99/max {np.percentile(np.abs(kmax), 50):.1f}/'
          f'{np.percentile(np.abs(kmax), 99):.1f}/{np.abs(kmax).max():.1f}')


if __name__ == '__main__':
    main()
