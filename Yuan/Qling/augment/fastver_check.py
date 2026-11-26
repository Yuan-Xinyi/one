"""The compiled copy of the verifier (augment/fastver) against the reference verifier (augment/verify.py).
    python -m augment.fastver_check          # -> augment/runs/fastver_check.log
1  the first valid path of every solved E0 request (stored by augment.e0 trial) and the witnesses of the reference routes
2  the same paths made wrong in known ways: truncated, a piece left out, shifted request, tighter cone, joint 7 past its limit,
   lowered into the table region (request cone and tolerance changed), the 1 mm standard
For every path: same verdict and reason, same number of check points, extreme values equal to rounding.
"""
import pickle, time
import numpy as np
from . import task as T, verify as V, fastver as FV, scene as SC, e0 as E

KEYS = ('max_pos_err', 'max_cone_deg', 'min_joint_margin', 'min_pair_clear', 'min_table_clear', 'min_tool_table', 'joint_travel')


def main():
    rq = E.reqs(); fv = FV.FastVer(); first = pickle.load(open(f'{E.OUT}/first.pkl', 'rb')); jobs = [(rq[i], S, Q, 0.003, 'first valid path') for i, (j, S, Q) in first.items()]
    for k in ('opt', 'beam', 'iklink'):
        try:
            ref = pickle.load(open(f'{E.OUT}/ref_{k}.pkl', 'rb')); jobs += [(rq[i], *d['path'], 0.003, f'witness {k}') for i, d in ref.items() if d['valid']]
        except FileNotFoundError:
            pass
    n1 = len(jobs); rng = np.random.default_rng(0)
    for (r, S, Q, _, _) in list(jobs[:n1:3]):
        L = r.length; k9 = max(2, int(np.searchsorted(S, 0.9 * L))); cut = (S > 0.2 * L) & (S < 0.4 * L); Qj = Q.copy(); Qj[len(S) // 2:, 6] = SC.LMT_UP[6] + 0.01
        jobs += [(r, S[:k9], Q[:k9], 0.003, 'truncated'), (r, S[~cut], Q[~cut], 0.003, 'piece left out'), (T.Request(r.family, r.inst, r.a, (r.c[0] + 0.004, r.c[1]), r.cone), S, Q, 0.003, 'moved 4 mm'),
                 (T.Request(r.family, r.inst, r.a, (r.c[0] + 0.002, r.c[1]), r.cone), S, Q, 0.001, 'moved 2 mm, 1 mm standard'), (T.Request(r.family, r.inst, r.a, r.c, max(0.2, r.cone * rng.uniform(0.2, 0.9))), S, Q, 0.003, 'tighter cone'),
                 (r, S, Qj, 0.003, 'joint 7 past its limit'), (r, S, Q, 0.001, '1 mm standard')]
    same = 0; kinds = {}; dv = {k: 0.0 for k in KEYS}; tn = tf = 0.0; npts = 0; bad = []
    for r, S, Q, tol, kind in jobs:
        a = V.verify(r, S, Q, tol_pos=tol); b = fv.verify(r, S, Q, tol_pos=tol); tn += a['t_verify']; tf += b['t_verify']; npts += a.get('n_checked', 0)
        ok = a['status'] == b['status'] and a['reason'] == b['reason'] and a.get('n_checked') == b.get('n_checked') and abs(a['fail_s'] - b['fail_s']) < 1e-9; same += ok; c = kinds.setdefault(kind, [0, 0, {}]); c[0] += 1; c[1] += ok; c[2][a['reason']] = c[2].get(a['reason'], 0) + 1
        if not ok:
            bad.append((r.id, kind, a['reason'], b['reason'], a.get('n_checked'), b.get('n_checked'), a['fail_s'], b['fail_s']))
        if 'max_pos_err' in a and 'max_pos_err' in b:
            for k in KEYS:
                dv[k] = max(dv[k], abs(a[k] - b[k]))
    print(f'{len(jobs)} paths ({n1} stored valid paths and witnesses, {len(jobs) - n1} made wrong): same verdict, reason, number of check points and progress of the first violation for {same}')
    for kind, (n, ok, rs) in kinds.items():
        print(f'   {kind:28s} {n:5d} paths, same for {ok:5d}; reference verdicts: {rs}')
    print('largest difference of the reported extreme values:', ', '.join(f'{k} {v:.1e}' for k, v in dv.items()))
    print(f'time: reference {tn:.1f} s, compiled copy {tf:.2f} s for {npts} check points ({1e6 * tn / npts:.1f} and {1e6 * tf / npts:.2f} microseconds per check point)')
    for b in bad[:10]:
        print('   MISMATCH', b)


if __name__ == '__main__':
    main()
