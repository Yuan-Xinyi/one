"""Checks of the verifier and of the shared model (plan, stage A).
    python -m augment.checks          # -> augment/runs/checks.log
1  kinematics: the verifier's chain (manufacturer's DH table, numpy) against the generator's chain (torch), random configurations
2  collision: the verifier's clearances against the generator's; analytic gradients of the generator against finite differences
3  unit transform: every source demonstration passes the verifier for the request it was made for
4  the verifier rejects, with the right reason, paths that are wrong in one known way (built from a valid source path)
5  the verdicts do not change when the verifier's resolution is doubled
"""
import math
import numpy as np, torch
from . import gen as G, task as T, verify as V, scene as SC, sources as SRC, starts as ST, run as R


def main():
    m = G.Model(); rng = np.random.default_rng(0); q = rng.uniform(SC.LMT_LO, SC.LMT_UP, (5000, 7)); body = V.Body('marker'); tq = torch.as_tensor(q, device=m.dev, dtype=m.dt)
    tip, ax, cp, ca, ct = body.measure(q, full=True); cp2 = body.measure(q)[2]
    print('0  pair clearance with and without the link-level shortcut: largest difference below the cap', f'{np.abs(np.minimum(cp, V.CAP) - cp2).max():.1e} m')
    with torch.no_grad():
        pk = {k: torch.cat([m.pack(tq[a:a + 1000], grad=False)[k] for a in range(0, 5000, 1000)]).cpu().numpy() for k in ('p', 'z', 'clear', 'tool')}; links = m.kin.link_transforms(tq).cpu().numpy()
    print('1  kinematics, 5000 random configurations: tool point differs by at most', f"{np.abs(tip - pk['p']).max():.1e} m, tool axis {np.abs(ax - pk['z']).max():.1e}, link frames {np.abs(V.fk(q) - links).max():.1e}")
    print('2  collision: non-contact clearance differs by at most', f"{np.abs(np.minimum(cp, ca) - SC.CLEAR - pk['clear']).max():.1e} m, tool-table distance {np.abs(ct - pk['tool']).max():.1e} m;",
          f'{len(body.r)} spheres, {len(body.pi)} pairs; configurations with a pair closer than the clearance: {int((cp < SC.CLEAR).sum())}, arm below the clearance over the table: {int((ca < SC.CLEAR).sum())}, tool in the table: {int((ct < 0).sum())}')
    qq = tq[:500]; pk = m.pack(qq); e = 1e-6; fd = {k: torch.zeros(500, 7, device=m.dev, dtype=m.dt) for k in ('ang', 'clear', 'tool')}
    for j in range(7):
        d = torch.zeros(7, device=m.dev, dtype=m.dt); d[j] = e; a, b = m.pack(qq + d, grad=False), m.pack(qq - d, grad=False)
        for k in fd:
            fd[k][:, j] = (a[k] - b[k]) / (2 * e)
    print('   gradients against central differences (500 configurations; median / 99 % of the largest component difference):',
          ', '.join(f"{k} {float((fd[k] - pk['g_' + k]).abs().amax(1).median()):.1e} / {float((fd[k] - pk['g_' + k]).abs().amax(1).quantile(0.99)):.1e}" for k in fd))
    src = SRC.load(); n_ok = 0
    for (f, i), s in src.items():
        r = T.Request(f, i, 1.0, T.SRC_CENTRE, 5.0); n_ok += V.verify(r, s['S'], s['Q'])['status'] == 'valid'
    print(f'3  unit transform: {n_ok} of {len(src)} source demonstrations pass for their own request')
    # 4: wrong paths built from valid ones
    f, i = 'loops', 0; r = T.Request(f, i, 1.0, T.SRC_CENTRE, 5.0); S, Q = src[(f, i)]['S'], src[(f, i)]['Q']; L = r.length; res = V.verify(r, S, Q); tilt = res['max_cone_deg']
    cands, _ = ST.pools(m, [r], seed=7); out = R.trials(m, [r], [cands[0][np.isfinite(cands[0][:, 0])]])[0]; other = [o for o in out['paths'].values() if np.abs(o[1][0] - Q[0]).max() > 0.5][0]
    mid = len(S) // 2; cut = (S > 0.2 * L) & (S < 0.4 * L); k9 = int(np.searchsorted(S, 0.9 * L)); ramp = np.clip((S - 0.3 * L) / (0.2 * L), 0, 1) * (SC.LMT_UP[6] + 0.01 - Q[:, 6])
    Qj = Q.copy(); Qj[:, 6] = Q[:, 6] + ramp * (S <= 0.5 * L) + ramp[::-1] * 0          # joint 7 turns about the tool axis: it leaves the tool point and the axis where they are
    Qj[:, 6] = np.where(S > 0.5 * L, Q[:, 6] + (SC.LMT_UP[6] + 0.01 - Q[:, 6]) * np.clip((0.7 * L - S) / (0.2 * L), 0, 1), Qj[:, 6])
    # the pattern crosses itself: the tool waits at the first passage of a crossing while the progress jumps to the second passage
    xy = r.at(S)[0][:, :2]; D = np.linalg.norm(xy[:, None] - xy[None], axis=-1) + 1e3 * (np.abs(S[:, None] - S[None]) < 0.15 * L); a_, b_ = np.unravel_index(np.argmin(D), D.shape); a_, b_ = min(a_, b_), max(a_, b_)
    skip = np.r_[np.arange(a_ + 1), np.arange(b_, len(S))]
    cases = [('valid source path', r, S, Q, 0.003, 'ok'),
             ('ends at 90 % of the path', r, S[:k9], Q[:k9], 0.003, 'incomplete'),
             ('progress runs backwards', r, S[::-1], Q[::-1], 0.003, 'incomplete'),
             ('20-40 % of the path left out', r, S[~cut], Q[~cut], 0.003, 'path'),
             (f'one loop skipped at the crossing ({1e3 * D[a_, b_]:.1f} mm apart)', r, S[skip], Q[skip], 0.003, 'path'),
             ('request moved by 5 mm', T.Request(f, i, 1.0, (T.SRC_CENTRE[0] + 0.005, T.SRC_CENTRE[1]), 5.0), S, Q, 0.003, 'path'),
             ('request moved by 2 mm, 3 mm standard', T.Request(f, i, 1.0, (T.SRC_CENTRE[0] + 0.002, T.SRC_CENTRE[1]), 5.0), S, Q, 0.003, 'ok'),
             ('request moved by 2 mm, 1 mm standard', T.Request(f, i, 1.0, (T.SRC_CENTRE[0] + 0.002, T.SRC_CENTRE[1]), 5.0), S, Q, 0.001, 'path'),
             ('scale 1.2 instead of 1 (pattern radius 35 mm: up to 7 mm off)', T.Request(f, i, 1.2, T.SRC_CENTRE, 5.0), S * 1.2, Q, 0.003, 'path'),
             ('scale 1.05 instead of 1 (up to 1.75 mm off), 3 mm standard', T.Request(f, i, 1.05, T.SRC_CENTRE, 5.0), S * 1.05, Q, 0.003, 'ok'),
             ('scale 1.05 instead of 1, 1 mm standard', T.Request(f, i, 1.05, T.SRC_CENTRE, 5.0), S * 1.05, Q, 0.001, 'path'),
             (f'cone 0.1 deg below the largest tilt ({tilt:.2f} deg)', T.Request(f, i, 1.0, T.SRC_CENTRE, tilt - 0.1), S, Q, 0.003, 'cone'),
             ('joint 7 taken 0.01 rad past its limit', r, S, Qj, 0.003, 'joint'),
             ('first half of one valid path, second half of another', r, np.r_[S[:mid], other[0][np.searchsorted(other[0], S[mid]):]], np.r_[Q[:mid], other[1][np.searchsorted(other[0], S[mid]):]], 0.003, 'path'),
             ('a configuration repeated (zero-length step)', r, np.r_[S[:mid], S[mid - 1:]], np.r_[Q[:mid], Q[mid - 1:]], 0.003, 'ok')]
    print('4  paths that are wrong in one known way (source loops0):'); bad = 0
    for name, rq, s_, q_, tol, want in cases:
        v = V.verify(rq, s_, q_, tol_pos=tol); bad += v['reason'] != want
        print(f"   {name:66s} -> {v['status']:7s} {v['reason']:11s} at {v['fail_s'] / rq.length * 100:5.1f} % (expected {want}){'' if v['reason'] == want else '   <-- MISMATCH'}")
    print(f'   {len(cases) - bad} of {len(cases)} as expected')
    # 5: resolution doubled
    jobs = [(T.Request(f, i, 1.0, T.SRC_CENTRE, 5.0), s['S'], s['Q']) for (f, i), s in src.items()] + [(c[1], c[2], c[3]) for c in cases if c[4] == 0.003]
    a = [V.verify(*j)['reason'] for j in jobs]; V.DS_MAX, V.DQ_MAX = V.DS_MAX / 2, V.DQ_MAX / 2; b = [V.verify(*j)['reason'] for j in jobs]; V.DS_MAX, V.DQ_MAX = V.DS_MAX * 2, V.DQ_MAX * 2
    print(f'5  resolution doubled (0.5 mm, 0.25 deg): {sum(x == y for x, y in zip(a, b))} of {len(a)} verdicts unchanged')


if __name__ == '__main__':
    main()
