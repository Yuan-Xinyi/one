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


if __name__ == '__main__':
    if sys.argv[1] == 'dev':
        rq = P.dev_requests(); out, reason, err = judge('dev', rq)
        for i, r in enumerate(rq):
            print(f"{r.family}{r.inst} scale {r.a:g} centre ({r.c[0] / SC.L_REACH:.2f}, {r.c[1] / SC.L_REACH:+.2f}): largest distance to the path {1e3 * err[i]:.1f} mm; valid at 3 / 5 / 10 mm: {out['valid3'][i]} / {out['valid5'][i]} / {out['valid10'][i]}; {reason[i]}")
    else:
        from .. import e1_stats as ES
        judge(ES.SET, ES.reqs())
