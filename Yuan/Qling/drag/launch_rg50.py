"""Post-checker-fix pipeline for the 50x40 regrasp line:
placement search (dense waypoints, fixed checker) -> best strict plan
-> write config -> build segment cache -> launch training via the real
entry point. Aborts with a clear verdict if no placement is feasible.

Usage:
    cd /home/lqin/one/Yuan/Qling
    /home/lqin/miniconda3/envs/one/bin/python -m drag.launch_rg50
"""
import matplotlib  # noqa: F401
import subprocess
import time

import yaml

from .container_scenario import ContainerScenario, Study

# slot_y moved 0.30 -> 0.40: at W = 0.40 the straight pull-out corridor
# at slot_y 0.30 sweeps the container's inner front corner through the
# base keep-out (closest 0.10 m at the half-out pose -- 0/84 grasps
# valid there); 0.40 restores 0.20 m corner clearance
BASE = dict(L=0.50, W=0.40, H=0.30, slot_center=(0.52, 0.40),
            pull_out_x=-0.01, n_pull=9, n_transit=6, n_rot=25)
TURN_X = (-0.01, -0.07, 0.05)
TURN_Y = (0.48, 0.52, 0.56)


def main():
    best = None
    for ty in TURN_Y:
        for tx in TURN_X:
            t0 = time.time()
            sc = ContainerScenario(**BASE, turn_center=(tx, ty))
            st = Study(sc, cont_gate=0.6)
            runs, n_wp = st.run()
            plan, reached = st.min_cover(runs, n_wp)
            ok = reached >= n_wp
            names = [st.grasps[g][0] for g, _, _ in plan]
            print(f'turn=({tx:+.2f},{ty:.2f}): '
                  + (f'{len(plan) - 1} regrasps {names}'
                     if ok else f'stuck {reached}/{n_wp}')
                  + f' ({time.time() - t0:.0f}s)', flush=True)
            if ok and (best is None or len(plan) < best[2]):
                best = (tx, ty, len(plan), names)
    if best is None:
        print('VERDICT: 50x40 infeasible at every tested placement '
              'under the FIXED checker -- the pre-fix 2-regrasp plans '
              'were artifacts. Needs geometry changes (shallower grasp, '
              'bigger clearance, or different table layout).')
        return 1
    tx, ty, nseg, names = best
    print(f'BEST: turn=({tx:+.2f},{ty:.2f}) {nseg - 1} regrasps {names}')

    with open('drag/config_regrasp_45.yaml') as f:
        cfg = yaml.safe_load(f)
    cfg['env']['scenario'] = dict(
        L=0.50, W=0.40, H=0.30, slot_center=[0.52, 0.40],
        pull_out_x=-0.01, turn_center=[tx, ty],
        n_pull=9, n_transit=6, n_rot=25)
    cfg['env']['max_steps'] = 1200
    with open('drag/config_regrasp_50.yaml', 'w') as f:
        yaml.safe_dump(cfg, f)
    print('config written; launching training', flush=True)
    subprocess.run(
        ['/home/lqin/miniconda3/envs/one/bin/python', '-m',
         'drag.train_drag', '--config', 'drag/config_regrasp_50.yaml',
         '--out', 'drag/runs/rg50_10M'],
        check=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
