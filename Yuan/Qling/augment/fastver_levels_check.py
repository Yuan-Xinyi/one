"""The compiled copy of the verifier with the level checks (augment/fastver, FastVer(tool, level)) against the level verifier
of augment/levels.py (numpy, the reference).
    python -m augment.fastver_levels_check          # -> augment/runs/fastver_levels_check.log
Paths: for every development transform of augment/e2dev.py and every level C1-C4, up to two complete paths of the lean core from
the candidate sequence of sequential trying (not verified beforehand, so the set holds valid and invalid paths), and the same
paths made wrong in known ways: truncated, a piece left out, request moved by 4 mm, joint 7 past its limit, joint 6 turned by
0.03 rad over the middle third (plane residual, heading or cone), the heading of the request changed by 2 deg (C4), the 1 mm standard.
For every path: same verdict and reason, same number of check points, same progress of the first violation, extreme values equal
to rounding.
"""
import time, zlib
import numpy as np
from . import scene as SC, fast as F, fastpipe as FP, fastver as FV, plane as PL, plate as PT, levels as LV, e2dev as E2

KEYS = ('max_pos_err', 'max_cone_deg', 'min_joint_margin', 'min_pair_clear', 'min_table_clear', 'min_tool_table', 'joint_travel', 'max_plane_res', 'max_heading_deg')


def complete_paths(f, req, n=2, cap=50, k_max=64):
    S = req.sample(); P = req.at(S)[0]; flat = req.level in ('C3', 'C4'); dr = req.dir if req.level == 'C4' else None; Tq, tree = PL.tool_table(req.tool); p0 = P[0]
    rng = np.random.default_rng([0, zlib.crc32(req.id.encode())]); k = FP.N_SEED // FP.N_DIR; d = FP._cone_dirs(SC.AXIS_T, (0.0 if flat else 0.9) * req.cone, FP.N_DIR, rng)
    _, ids = tree.query(np.concatenate([np.repeat(p0[None] * FP.POS_SCALE, FP.N_DIR, 0), d], 1).astype(np.float32), k=k * (FP.N_DIR if flat else 1)); ids = ids.reshape(FP.N_DIR, -1)
    ids = ids[0].reshape(-1)[:FP.N_SEED] if flat else ids.reshape(-1); perm = rng.permutation(FP.N_SEED); sd = Tq[ids][perm]; zz = np.repeat(d, k, 0)[perm]; out = []; seen = set(); tried = 0
    for a in range(0, FP.N_SEED, FP.CHUNK):
        q, ok = f.project(sd[a:a + FP.CHUNK], p0, zz[a:a + FP.CHUNK], req.cone, max_iters=cap, dir=dr)
        for j in np.nonzero(ok)[0]:
            key = tuple(np.round(q[j], 3))
            if key in seen:
                continue
            seen.add(key); tried += 1; t, so, qo, st = f.rollout(S, P, req.cone, q[j], dir=dr)
            if t == 0:
                out.append((so, qo))
            if len(out) >= n or tried >= k_max:
                return out
    return out


def main():
    tot = same = 0; t_ref = t_fast = 0.0; npts = 0
    for lv in PT.LEVELS:
        f = F.Fast('plate', lv); fv = FV.FastVer('plate', lv); rq = E2.requests(lv); jobs = []
        for r in rq:
            jobs += [(r, S, Q, 0.003, 'complete path of the lean core') for S, Q in complete_paths(f, r)]
        n1 = len(jobs)
        for (r, S, Q, _, _) in list(jobs[:n1:2]):
            L = r.length; k9 = max(2, int(np.searchsorted(S, 0.9 * L))); cut = (S > 0.2 * L) & (S < 0.4 * L); Qj = Q.copy(); Qj[len(S) // 2:, 6] = SC.LMT_UP[6] + 0.01; Qw = Q.copy(); Qw[len(S) // 3:2 * len(S) // 3, 5] += 0.03
            mv = PT.LRequest(r.family, r.inst, r.a, (r.c[0] + 0.004, r.c[1]), r.cone, level=lv, heading=r.heading, psi=r.psi, uid=r.uid)
            jobs += [(r, S[:k9], Q[:k9], 0.003, 'truncated'), (r, S[~cut], Q[~cut], 0.003, 'piece left out'), (mv, S, Q, 0.003, 'moved 4 mm'), (r, S, Qj, 0.003, 'joint 7 past its limit'), (r, S, Qw, 0.003, 'joint 6 turned by 0.03 rad'), (r, S, Q, 0.001, '1 mm standard')]
            if lv == 'C4':
                jobs.append((PT.LRequest(r.family, r.inst, r.a, r.c, r.cone, level=lv, heading=r.heading + 2.0, psi=r.psi, uid=r.uid), S, Q, 0.003, 'heading of the request changed by 2 deg'))
        kinds = {}; dv = {k: 0.0 for k in KEYS}; bad = []
        for r, S, Q, tol, kind in jobs:
            a = LV.verify(r, S, Q, tol_pos=tol); b = fv.verify(r, S, Q, tol_pos=tol); t_ref += a['t_verify']; t_fast += b['t_verify']; npts += a.get('n_checked', 0)
            ok = a['status'] == b['status'] and a['reason'] == b['reason'] and a.get('n_checked') == b.get('n_checked') and abs(a['fail_s'] - b['fail_s']) < 1e-9; c = kinds.setdefault(kind, [0, 0, {}]); c[0] += 1; c[1] += ok; c[2][a['reason']] = c[2].get(a['reason'], 0) + 1
            if not ok:
                bad.append((r.id, kind, a['reason'], b['reason'], a.get('n_checked'), b.get('n_checked'), a['fail_s'], b['fail_s']))
            for k in KEYS:
                if k in a and k in b:
                    dv[k] = max(dv[k], abs(a[k] - b[k]))
                elif (k in a) != (k in b) and a['reason'] != 'incomplete':
                    bad.append((r.id, kind, 'key', k, k in a, k in b, 0, 0))
        n = len(jobs); ok = sum(c[1] for c in kinds.values()); tot += n; same += ok
        print(f'{lv}: {n} paths ({n1} complete paths of the lean core, {n - n1} made wrong): same verdict, reason, number of check points and progress of the first violation for {ok}')
        for kind, (m, o, rs) in kinds.items():
            print(f'   {kind:42s} {m:5d} paths, same for {o:5d}; reference verdicts: {rs}')
        print('   largest difference of the reported extreme values:', ', '.join(f'{k} {v:.1e}' for k, v in dv.items()))
        for b in bad[:10]:
            print('   MISMATCH', b)
    print(f'all levels: {tot} paths, same for {same}; time: reference {t_ref:.1f} s, compiled copy {t_fast:.2f} s for {npts} check points ({1e6 * t_ref / max(npts, 1):.1f} and {1e6 * t_fast / max(npts, 1):.2f} microseconds per check point)')


if __name__ == '__main__':
    main()
