"""Contact-family tables for the relaxed-contact regime.

For every terrain of an existing bank, tabulate the 3-D contact field
Zc(phi, psi, u): the lowest non-penetrating center height at fixed
pitch phi (see terrain.contact_slab) plus its three partial
derivatives. Grids: u 386 pts over [0.13, 0.90], psi 31 over +-pi,
phi 31 over +-60 deg.

Usage:
    python -m drag.gen_contact_bank --bank drag/data/bank_train.npz \
        --out drag/data/contact_train.npz
"""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .terrain import Terrain, contact_slab

BODY_R = 0.0375
HALF_L = 0.168 / 2
UG = np.linspace(0.13, 0.90, 386)
PSIS = np.linspace(-math.pi, math.pi, 31)
PHIS = np.linspace(-math.radians(60), math.radians(60), 31)


def build_one(args):
    ky, kz = args
    t = Terrain(list(zip(ky, kz)))
    zc = np.zeros((len(PHIS), len(PSIS), len(UG)), dtype=np.float32)
    for j, psi in enumerate(PSIS):
        w_eff = (BODY_R * abs(math.cos(psi))
                 + HALF_L * abs(math.sin(psi)))
        zc[:, j, :] = contact_slab(t, w_eff, BODY_R, UG, PHIS)
    return zc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bank', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=24)
    args = ap.parse_args()
    b = np.load(args.bank)
    T = int(b['n_knots'].shape[0])
    jobs = [(b['knots_y'][t][:b['n_knots'][t]],
             b['knots_z'][t][:b['n_knots'][t]]) for t in range(T)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        slabs = list(ex.map(build_one, jobs))
    zc = np.stack(slabs)                       # (T, nphi, npsi, nu)
    zu = np.gradient(zc, UG, axis=3).astype(np.float32)
    zpsi = np.gradient(zc, PSIS, axis=2).astype(np.float32)
    zphi = np.gradient(zc, PHIS, axis=1).astype(np.float32)
    np.savez_compressed(args.out, u=UG.astype(np.float32),
                        psi=PSIS.astype(np.float32),
                        phi=PHIS.astype(np.float32), zc=zc,
                        zu=zu, zpsi=zpsi, zphi=zphi)
    print(f'{T} terrains -> {args.out}  zc {zc.shape} '
          f'({zc.nbytes * 4 / 1e6:.0f} MB with grads)')


if __name__ == '__main__':
    main()
