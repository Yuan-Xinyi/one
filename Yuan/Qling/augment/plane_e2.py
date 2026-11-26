"""The table pipeline on the constraint levels (plate tool, C1-C3), development transforms of augment/e2dev.py (160 per level,
cone 15 deg), against sequential trying on the lean core and the reference results of augment/e2dev.py (runs/e2dev/<level>.npz:
128 and 1024 candidates on the reference implementation, beam search).  Every complete path is checked by the level verifier
of augment/levels.py (numpy; slow), so the times are split into generation (lookup, start, trials) and verification.
    python -m augment.plane_e2 [levels]          # -> augment/runs/e2dev/plane_<level>.json, .npz
C4 has no table (it needs the heading); only sequential trying is run there.
"""
import json, os, sys, time, zlib
import numpy as np
from . import task as T, scene as SC, fast as F, fastpipe as FP, fastver as FV, planepipe as PP, plane as PL, plate as PT, levels as LV, e2dev as E2

OUT = E2.OUT


class LVer:
    @staticmethod
    def verify(req, S, Q, tol_pos=0.003):
        return LV.verify(req, S, Q, tol_pos=tol_pos)


def seq_solve(f, req, k_max=128, cap=50, verifier=None, **par):
    """Sequential trying for a request with a level: the candidate sequence of augment.levels.pools (one block of 1024 projections),
    projected in chunks, every legal distinct candidate run by the stepper, complete paths verified until one is valid."""
    t0 = time.perf_counter(); S = req.sample(); P = req.at(S)[0]; flat = req.level in ('C3', 'C4'); dr = req.dir if req.level == 'C4' else None; Tq, tree = PL.tool_table(req.tool); p0 = P[0]
    rng = np.random.default_rng([0, zlib.crc32(req.id.encode())]); k = FP.N_SEED // FP.N_DIR; d = FP._cone_dirs(SC.AXIS_T, (0.0 if flat else 0.9) * req.cone, FP.N_DIR, rng)
    _, ids = tree.query(np.concatenate([np.repeat(p0[None] * FP.POS_SCALE, FP.N_DIR, 0), d], 1).astype(np.float32), k=k * (FP.N_DIR if flat else 1)); ids = ids.reshape(FP.N_DIR, -1)
    ids = ids[0].reshape(-1)[:FP.N_SEED] if flat else ids.reshape(-1); perm = rng.permutation(FP.N_SEED); sd = Tq[ids][perm]; zz = np.repeat(d, k, 0)[perm]
    out = dict(valid=False, attempts=0, candidates=0, t_gen=0.0, t_verify=0.0, path=None, rejected=0); seen = set()
    for a in range(0, FP.N_SEED, FP.CHUNK):
        q, ok = f.project(sd[a:a + FP.CHUNK], p0, zz[a:a + FP.CHUNK], req.cone, max_iters=cap, dir=dr)
        for j in np.nonzero(ok)[0]:
            key = tuple(np.round(q[j], 3))
            if key in seen:
                continue
            seen.add(key); out['candidates'] += 1; t, so, qo, st = f.rollout(S, P, req.cone, q[j], dir=dr, **par); out['attempts'] += 1
            if t == 0:
                ta = time.perf_counter(); v = (LV.verify if verifier is None else verifier.verify)(req, so, qo); out['t_verify'] += time.perf_counter() - ta
                if v['status'] == 'valid':
                    out.update(valid=True, path=(so, qo)); out['t_gen'] = time.perf_counter() - t0 - out['t_verify']; return out
                out['rejected'] += 1
            if out['candidates'] >= k_max:
                out['t_gen'] = time.perf_counter() - t0 - out['t_verify']; return out
    out['t_gen'] = time.perf_counter() - t0 - out['t_verify']; return out


def main():
    levels = sys.argv[1].split(',') if len(sys.argv) > 1 else ['C1', 'C2', 'C3']
    for lv in levels:
        rq = E2.requests(lv); z = np.load(f'{OUT}/{lv}.npz'); ref = (z['first'] >= 0) | z['ext'] | z['beam']; f = F.Fast('plate', lv); cls = z['cls']; S = dict(level=lv, n=len(rq), reference=dict(try128=int((z['first'] >= 0).sum()), try1024=int(((z['first'] >= 0) | z['ext']).sum()), beam=int(z['beam'].sum()), known=int(ref.sum())))
        fv = FV.FastVer('plate', lv) if os.environ.get('AUG_VER', 'ref') == 'fast' else None          # AUG_VER=fast: the compiled copy of the level verifier (checked in augment/fastver_levels_check.py)
        sq = [seq_solve(f, r, verifier=fv) for r in rq]; sv = np.array([o['valid'] for o in sq]); keep = dict(seq_valid=sv, seq_attempts=np.array([o['attempts'] for o in sq]), seq_t_gen=np.array([o['t_gen'] for o in sq]), seq_t_verify=np.array([o['t_verify'] for o in sq]))
        S['sequential'] = dict(valid=int(sv.sum()), attempts_mean_valid=float(keep['seq_attempts'][sv].mean()), t_gen_sum=float(keep['seq_t_gen'].sum()), t_gen_valid_ms=[1e3 * float(np.percentile(keep['seq_t_gen'][sv], p)) for p in (50, 95, 100)],
                               t_gen_unsolved_ms=[1e3 * float(np.percentile(keep['seq_t_gen'][~sv], p)) for p in (50, 95, 100)] if (~sv).any() else None, t_verify_sum=float(keep['seq_t_verify'].sum()), rejected=int(sum(o['rejected'] for o in sq)))
        print(lv, 'reference', S['reference'], '| sequential (lean):', json.dumps(S['sequential']), flush=True)
        if lv != 'C4':
            (PP.RD.load(15.0, 'plate', lv) if PP.TABLE == 'radial' else PL.load(15.0, PL.H, 'plate', lv)); PP.SH.load(15.0, 'plate', lv, PP.TABLE)
            for k in (1, 8):
                res = [PP.solve(f, r, k_max=k, sheets=True, ret='point', verifier=LVer if fv is None else fv) for r in rq]; ok = np.array([o['valid'] for o in res]); rej = np.array([o['verdict'] == 'no start class' for o in res]); tg = np.array([o['t_total'] - o['t_verify'] for o in res]); att = np.array([o['attempts'] for o in res])
                known = ref | sv | ok; keep.update({f'valid{k}': ok, f'rejected{k}': rej, f't_gen{k}': tg, f'attempts{k}': att}); vd = {}
                for o in res:
                    vd[o['verdict']] = vd.get(o['verdict'], 0) + 1
                S[f'k{k}'] = dict(valid=int(ok.sum()), verdicts=vd, returned_without_trial=int(rej.sum()), returned_of_known=int((rej & (ref | sv)).sum()), attempts_mean_valid=float(att[ok].mean()), t_gen_sum=float(tg.sum()),
                                 t_gen_valid_ms=[1e3 * float(np.percentile(tg[ok], p)) for p in (50, 95, 100)], t_gen_returned_ms=[1e3 * float(np.percentile(tg[rej], p)) for p in (50, 95, 100)] if rej.any() else None,
                                 t_verify_sum=float(sum(o['t_verify'] for o in res)), rejected_by_verifier=int(sum(o['complete_invalid'] for o in res)), only_sequential=int((sv & ~ok).sum()), only_table=int((ok & ~sv).sum()))
                print(f'   k_max {k}:', json.dumps(S[f'k{k}'], ensure_ascii=False), flush=True)
            known = ref | sv | keep['valid1'] | keep['valid8']; keep['known'] = known
            S['final'] = dict(known=int(known.sum()), sequential=int(sv.sum()), one_attempt=int(keep['valid1'].sum()), up_to_8=int(keep['valid8'].sum()), returned_of_known=int((keep['rejected1'] & known).sum()),
                              by_class={E2.CLASSES[c]: dict(known=int((known & (cls == c)).sum()), sequential=int((sv & (cls == c)).sum()), one_attempt=int((keep['valid1'] & (cls == c)).sum()), up_to_8=int((keep['valid8'] & (cls == c)).sum()), returned=int((keep['rejected1'] & (cls == c)).sum())) for c in range(4)})
            print('   final:', json.dumps(S['final'], ensure_ascii=False), flush=True)
        tg = ('_radial' if PP.TABLE == 'radial' else '') + ('_fastver' if fv is not None else ''); json.dump(S, open(f'{OUT}/plane_{lv}{tg}.json', 'w'), indent=1, ensure_ascii=False); np.savez_compressed(f'{OUT}/plane_{lv}{tg}.npz', **keep)


if __name__ == '__main__':
    main()
