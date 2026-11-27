"""Judging side of the official-MimicGen baseline (the study's environment): the executed joint path of every request, checked
by the common verifier.  The simulator runs in time, the verifier in arc length: every executed sample gets the arc length of
the path point nearest to its tool point, searched forward only (window W), so that a lag along the path costs nothing and only
the distance to the path counts; the first and the last sample are assigned the two ends of the path.
    python -m augment.mg_official.judge dev                 # development requests
    AUG_SET=e1 python -m augment.mg_official.judge set
-> runs/mg_official/<name>_judged<tag>.npz, .json     (tag: AUG_MG_TAG)
"""
import glob, json, math, os, sys
import numpy as np
from .. import task as T, scene as SC, verify as V, fastver as FV
from . import prep as P

TOLS = (0.003, 0.005, 0.010); DD = 0.0005; W = 0.008; TIP = np.asarray(SC.TOOLS['marker']['tip'], float); TAG = os.environ.get('AUG_MG_TAG', '')


def assign(req, tip):
    L = req.length; sd = np.linspace(0.0, L, int(math.ceil(L / DD)) + 1); Pd = req.at(sd)[0]; S = np.zeros(len(tip)); j = 0; w = int(W / DD)
    for k in range(len(tip)):
        seg = Pd[j:j + w + 1]; j += int(np.argmin(((seg - tip[k]) ** 2).sum(1))); S[k] = sd[j]
    S[0] = 0.0; S[-1] = L; return S


def judge(name, reqs):
    fv = FV.FastVer(); n = len(reqs); out = {f'valid{int(1e3 * t)}': np.zeros(n, bool) for t in TOLS}; reason = np.array(['not run'] * n, dtype=object); err = np.full(n, np.nan); frac = np.zeros(n); tt = np.zeros(n); kin = 0.0; done = np.zeros(n, bool)
    for g in sorted(glob.glob(f'{P.OUT}/{name}_out{TAG}_*.npz')):
        z = np.load(g); off = np.concatenate([[0], np.cumsum(z['n'])])
        for m, i in enumerate(z['idx']):
            Q = z['Q'][off[m]:off[m + 1]]; done[i] = True; tt[i] = z['t'][m]
            if len(Q) < 2:
                reason[i] = 'simulation'; continue
            Tf = V.fk(Q)[:, -1]; tip = Tf[:, :3, 3] + Tf[:, :3, :3] @ TIP; kin = max(kin, float(np.abs(tip - z['tip'][off[m]:off[m + 1]]).max())); S = assign(reqs[i], tip)
            for t in TOLS:
                v = fv.verify(reqs[i], S, Q, tol_pos=t); out[f'valid{int(1e3 * t)}'][i] = v['status'] == 'valid'
                if t == TOLS[0]:
                    reason[i] = '' if v['status'] == 'valid' else str(v['reason']); frac[i] = v['fail_s'] / reqs[i].length
            p = reqs[i].at(S)[0]; err[i] = float(np.linalg.norm(tip - p, axis=1).max())
    np.savez_compressed(f'{P.OUT}/{name}_judged{TAG}.npz', reason=reason.astype(str), max_err=err, fail_frac=frac, t=tt, done=done, **out)
    S = dict(name=name, n=n, done=int(done.sum()), kinematics_max_diff=kin, t_median=float(np.median(tt[done])) if done.any() else 0.0, t_sum=float(tt.sum()), **{k: int(v.sum()) for k, v in out.items()},
             reasons={k: int(c) for k, c in zip(*np.unique(reason.astype(str), return_counts=True))}); json.dump(S, open(f'{P.OUT}/{name}_judged{TAG}.json', 'w'), indent=1); print(json.dumps(S)); return out, reason, err


def judge_e7(name):
    """The constraint-change experiment: every executed path judged at the four target levels with the rule of augment/e7.py
    (valid at a level when it passes that level's verifier or a tighter one).  -> runs/e7/mimicgen.npz in the layout of the other
    methods (name e7), or a printed table of the sources at their own pose (name e7dev)."""
    from .. import e7 as E7, e2 as E2, plate as PT
    dev = name == 'e7dev'; rec = P.e7_records(dev); fv = {lv: FV.FastVer('plate', lv) for lv in E7.LEVELS}; n = len(rec) // 4; valid = np.zeros((4, 4, n), bool); raw = np.zeros((4, 4, n), bool); reason = np.zeros((4, 4, n), dtype='U24'); frac = np.zeros((4, 4, n)); t = np.zeros((4, n)); err = np.full((4, n), np.nan)
    rq = {lv: ([E7.src_request(f, i, lv) for f, i in E7.SOURCES] if dev else E2.requests(lv)) for lv in E7.LEVELS}
    for g in sorted(glob.glob(f'{P.OUT}/{name}_out{TAG}_*.npz')):
        z = np.load(g); off = np.concatenate([[0], np.cumsum(z['n'])])
        for m, j in enumerate(z['idx']):
            s, i = divmod(int(j), n); Q = z['Q'][off[m]:off[m + 1]]; t[s, i] = z['t'][m]
            if len(Q) < 2:
                reason[s, :, i] = 'simulation'; continue
            Tf = V.fk(Q)[:, -1]; tip = Tf[:, :3, 3] + Tf[:, :3, :3] @ E7.PTS[0]; S = assign(rec[j][0], tip); err[s, i] = float(np.linalg.norm(tip - rec[j][0].at(S)[0], axis=1).max())
            for k, lv in enumerate(E7.LEVELS):
                v = fv[lv].verify(rq[lv][i], S, Q); raw[s, k, i] = v['status'] == 'valid'; reason[s, k, i] = '' if raw[s, k, i] else str(v['reason']); frac[s, k, i] = v['fail_s'] / rq[lv][i].length
            for k in range(4):
                valid[s, k, i] = raw[s, k:, i].any()
    if dev:
        for s in range(4):
            print(f'sources demonstrated at {E7.LEVELS[s]}, at their own pose: valid at C1..C4 {valid[s].sum(1).tolist()} of {n} (raw {raw[s].sum(1).tolist()}); largest distance of the reference corner to the path {1e3 * np.nanmax(err[s]):.1f} mm; reasons at own level {dict(zip(*np.unique(reason[s, s], return_counts=True)))}')
        return
    np.savez_compressed(f'{E7.OUT}/mimicgen.npz', valid=valid, raw=raw, reason=reason, fail_frac=frac, t=t, max_err=err); print('valid by (source level, target level):', valid.sum(2).tolist())


if __name__ == '__main__':
    if sys.argv[1] in ('e7', 'e7dev'):
        judge_e7(sys.argv[1])
    elif sys.argv[1] == 'dev':
        rq = P.dev_requests(); out, reason, err = judge('dev', rq)
        for i, r in enumerate(rq):
            print(f"{r.family}{r.inst} scale {r.a:g} centre ({r.c[0] / SC.L_REACH:.2f}, {r.c[1] / SC.L_REACH:+.2f}): largest distance to the path {1e3 * err[i]:.1f} mm; valid at 3 / 5 / 10 mm: {out['valid3'][i]} / {out['valid5'][i]} / {out['valid10'][i]}; {reason[i]}")
    else:
        from .. import e1_stats as ES
        judge(ES.SET, ES.reqs())
