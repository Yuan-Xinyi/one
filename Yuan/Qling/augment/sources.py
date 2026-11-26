"""Source demonstrations of a split (development: 12, test: 24): one verified joint path per pattern at the source pose (scale 1, centre
task.SRC_CENTRE, cone 5 deg: the tightest requirement of the main tests), found by a high-budget solve that is not handed to
any method: the stepper from every candidate of a pool of 128, every complete path verified, the one with the largest smallest
joint margin kept.
    python -m augment.sources [dev|test]          # -> augment/runs/sources_<split>.npz, sources_<split>.json
A method receives of a source: its joint path, its task path (the pattern), the tool and the constraint values.
"""
import json, os
import numpy as np, torch
from . import gen as G, task as T, starts as ST, run as R

OUT = os.path.join(os.path.dirname(__file__), 'runs')


NINST = dict(dev=2, test=4, test2=4, test3=4)


def load(split='dev'):
    """{(family, inst): dict(S, Q, verify)} of the stored sources of a split."""
    z = np.load(f'{OUT}/sources_{split}.npz'); info = json.load(open(f'{OUT}/sources_{split}.json'))
    return {(f, i): dict(S=z[f'{f}{i}/S'], Q=z[f'{f}{i}/Q'], verify=info[f'{f}{i}']) for f in T.FAMILIES for i in range(NINST[split]) if f'{f}{i}/S' in z.files}


def main(split='dev'):
    m = G.Model(); reqs = [T.Request(f, i, 1.0, T.SRC_CENTRE, 5.0, split=split) for f in T.FAMILIES for i in range(NINST[split])]
    cands, stats = ST.pools(m, reqs, seed=20261126); starts = [c[np.isfinite(c[:, 0])] for c in cands]; out = R.trials(m, reqs, starts)
    jobs = [(reqs[i], *o['paths'][j]) for i, o in enumerate(out) for j in o['paths']]; vr = iter(R.verify_many(jobs)); arr, info = {}, {}
    for i, (r, o) in enumerate(zip(reqs, out)):
        v = {j: next(vr) for j in o['paths']}; ok = [j for j in v if v[j]['status'] == 'valid']; key = f'{r.family}{r.inst}'
        if not ok:
            print(f'{key}: no valid path among {len(starts[i])} candidates'); continue
        b = max(ok, key=lambda j: v[j]['min_joint_margin']); S, Q = o['paths'][b]; arr[f'{key}/S'], arr[f'{key}/Q'] = S, Q
        info[key] = dict(v[b], request=r.spec(), candidates=len(starts[i]), complete=len(v), valid=len(ok), pool=stats[i])
        print(f"{key:12s} length {r.length:.3f} m  candidates {len(starts[i])}  complete {len(v)}  valid {len(ok)}  kept: {len(S)} points, tool point error {1e6 * v[b]['max_pos_err']:.1f} um, "
              f"tilt <= {v[b]['max_cone_deg']:.2f} deg, joint margin >= {v[b]['min_joint_margin']:.3f} of the range, pair clearance >= {1e3 * v[b]['min_pair_clear']:.0f} mm, arm above the table >= {1e3 * v[b]['min_table_clear']:.0f} mm")
    np.savez_compressed(f'{OUT}/sources_{split}.npz', **arr); json.dump(info, open(f'{OUT}/sources_{split}.json', 'w'), indent=1)


if __name__ == '__main__':
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else 'dev')
