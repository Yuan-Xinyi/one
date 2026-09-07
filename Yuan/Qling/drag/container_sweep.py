"""Regrasp phase diagram: sweep container size from 30x20 to 50x40 and
find, per size, the minimum number of regrasps over a small set of
turn-center placements.

Geometry adapts with size: the slot mouth stays at x = 0.24 (slot deep
enough for the container), pull-out clears the mouth, the turn center
is searched over a small grid. Height scales with footprint
(0.15 -> 0.30), which raises the rim-grasp height accordingly.

Coarse waypoints + gate 1.2 for the scan; boundary sizes deserve a
strict re-check afterwards.

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.container_sweep
"""
import matplotlib  # noqa: F401
import math

import numpy as np

from .container_scenario import ContainerScenario, Study

SIZES = [(0.30, 0.20, 0.15), (0.35, 0.25, 0.19), (0.40, 0.30, 0.22),
         (0.45, 0.35, 0.26), (0.50, 0.40, 0.30)]
MOUTH_X = 0.24
# grid extended after the checker fix: rotation of the larger containers
# needs the turn center pushed away from the slot (negative dx) and out
# to |t| >= diag/2 + base keep-out in y
TURN_Y = (0.36, 0.40, 0.44, 0.48)
TURN_DX = (0.0, -0.06, -0.12)


def main():
    import sys
    sizes = SIZES
    if len(sys.argv) > 1:      # e.g. "0.40" to start from that length
        sizes = [s for s in SIZES if s[0] >= float(sys.argv[1]) - 1e-6]
    results = []
    for L, W, H in sizes:
        slot_x = MOUTH_X + L / 2 + 0.03
        pull_x = MOUTH_X - L / 2
        best = None
        for ty in TURN_Y:
            for dx in TURN_DX:
                sc = ContainerScenario(
                    L=L, W=W, H=H,
                    slot_center=(slot_x, 0.30),
                    pull_out_x=pull_x,
                    turn_center=(pull_x + dx, ty))
                st = Study(sc, cont_gate=1.2)
                runs, n_wp = st.run()
                plan, reached = st.min_cover(runs, n_wp)
                ok = reached >= n_wp
                n_regrasp = len(plan) - 1 if ok else None
                tag = (f'L{L:.2f} turn=({pull_x + dx:.2f},{ty:.2f}): '
                       + (f'{n_regrasp} regrasps '
                          f'({[st.grasps[g][0] for g, _, _ in plan]})'
                          if ok else f'INFEASIBLE (stuck {reached}/{n_wp})'))
                print(tag, flush=True)
                if ok and (best is None or n_regrasp < best[0]):
                    best = (n_regrasp, ty, dx,
                            [st.grasps[g][0] for g, _, _ in plan],
                            [(s, e) for _, s, e in plan])
        results.append((L, W, H, best))
        if best is None:
            print(f'== {L*100:.0f}x{W*100:.0f}: INFEASIBLE everywhere')
        else:
            print(f'== {L*100:.0f}x{W*100:.0f}: min regrasps {best[0]} '
                  f'@turn=({pull_x + best[2]:.2f},{best[1]:.2f}) '
                  f'grasps {best[3]}')
    np.savez('drag/runs/container_sweep.npz',
             results=np.array(
                 [(L, W, H, -1 if b is None else b[0])
                  for L, W, H, b in results]))
    print('saved drag/runs/container_sweep.npz')


if __name__ == '__main__':
    main()
