"""The table pipeline (augment/planepipe.py) on the requests of a set against the sequential Try-K pipeline on the lean core
(runs/<set>/fast_cap50.npz) and the reference result (runs/<set>/trial.npz): requests solved with one attempt and with at most
k attempts, requests returned without a trial, time per request.
    python -m augment.plane_e0 [h] [rule] [sheets] [ret]          # -> runs/<set>/plane_h<mm>_<rule>[_sheets][_<ret>][_radial].json, .npz
AUG_TABLE=radial: the third version (radial table, augment/radial.py).
"""
import json, os, pickle, sys, time, collections
import numpy as np
from . import task as T, fast as F, fastver as FV, planepipe as PP, plane as PL

SET = os.environ.get('AUG_SET', 'e0'); OUT = os.path.join(os.path.dirname(__file__), 'runs', SET)


def main():
    h = float(sys.argv[1]) if len(sys.argv) > 1 else PL.H; rule = sys.argv[2] if len(sys.argv) > 2 else 'q4'; sh = len(sys.argv) > 3 and sys.argv[3] == 'sheets'; ret = sys.argv[4] if len(sys.argv) > 4 else 'class'; tag = f'plane_h{round(1e3 * h)}_{rule}' + ('_sheets' if sh else '') + ('' if ret == 'class' else f'_{ret}') + ('_radial' if PP.TABLE == 'radial' else '') + (f'_s{PP.RD.SEED}' if PP.RD.SEED else '') + F.VTAG
    rq = dict(e0=T.e0_requests, e1=T.e1_requests, e1rot=T.e1rot_requests, e1b=T.e1b_requests, e1b5=lambda: T.e1b_cone_requests(5.0), e1b30=lambda: T.e1b_cone_requests(30.0), rep=T.rep_requests, e1c=T.e1c_requests)[SET](); os.makedirs(OUT, exist_ok=True)
    ref = np.load(f'{OUT}/trial.npz')['valid'].any(1) if os.path.exists(f'{OUT}/trial.npz') else np.zeros(len(rq), bool); f = F.Fast(); fv = FV.FastVer()
    for c in sorted({r.cone for r in rq}):
        PP.RD.load(c) if PP.TABLE == 'radial' else PL.load(c, h)
        if sh:
            PP.SH.load(c, src=PP.TABLE)
    tried = int(ref.sum()); src = dict(try128=tried)
    if os.path.exists(f'{OUT}/fast_cap50{F.VTAG}.npz'):          # sequential trying on the lean core: its verified paths count as known feasible too
        w = np.load(f'{OUT}/fast_cap50{F.VTAG}.npz')['valid']; src['sequential_lean'] = int(w.sum()); ref = ref | w
    for nm in ('beam', 'iklink', 'opt'):          # every finished reference route: a request with a verified path from any source is known feasible
        if os.path.exists(f'{OUT}/ref_{nm}.pkl'):
            r = pickle.load(open(f'{OUT}/ref_{nm}.pkl', 'rb')); w = np.array([bool(r[i]['valid']) if i in r else False for i in range(len(rq))]); src[nm] = int(w.sum()); ref = ref | w
    PP.solve(f, rq[0], h=h, sheets=sh, verifier=fv); S = dict(set=SET, h=h, rule=rule, sheets=sh, n=len(rq), known=int(ref.sum()), sources=src); keep = {}
    for k in (1, 8):
        res = [PP.solve(f, r, k_max=k, h=h, rule=rule, sheets=sh, ret=ret, verifier=fv) for r in rq]; ok = np.array([o['valid'] for o in res]); vd = collections.Counter(o['verdict'] for o in res); t = np.array([o['t_total'] for o in res]); att = np.array([o['attempts'] for o in res])
        rej = np.array([o['verdict'] == 'no start class' for o in res]); q = lambda x: [float(np.percentile(x, p)) for p in (50, 95, 100)] if len(x) else None
        S[f'k{k}'] = dict(valid=int(ok.sum()), valid_of_known=int((ok & ref).sum()), new=int((ok & ~ref).sum()), verdicts=dict(vd), returned_without_trial=int(rej.sum()), without_trial_of_known=int((rej & ref).sum()), without_trial_of_unsolved=int((rej & ~ref).sum()),
                         attempts_mean_valid=float(att[ok].mean()), t_valid_ms=[1e3 * x for x in q(t[ok])], t_without_trial_ms=[1e3 * x for x in q(t[rej])], t_failed_ms=[1e3 * x for x in q(t[~ok & ~rej])], t_sum_s=float(t.sum()),
                         split_s={x: float(sum(o[x] for o in res)) for x in ('t_lookup', 't_start', 't_trial', 't_verify')}, complete_invalid=int(sum(o['complete_invalid'] for o in res)))
        print(f'k_max {k}:', json.dumps(S[f'k{k}'], ensure_ascii=False)); keep.update({f'valid{k}': ok, f'attempts{k}': att, f't{k}': t, f'rejected{k}': rej})
        if k == 1:
            miss = [rq[i].id + ' -> ' + res[i]['verdict'] for i in np.nonzero(ref & ~ok)[0]]; print('  known feasible, not solved with one attempt:', len(miss)); [print('    ', m) for m in miss[:40]]
    lean = f'{OUT}/fast_cap50{F.VTAG}.npz'
    if os.path.exists(lean):
        z = np.load(lean); S['try_k'] = dict(valid=int(z['valid'].sum()), t_sum_s=float(z['t'].sum()), t_valid_ms=[1e3 * float(np.percentile(z['t'][z['valid']], p)) for p in (50, 95, 100)], t_unsolved_ms=[1e3 * float(np.percentile(z['t'][~z['valid']], p)) for p in (50, 95, 100)], attempts_mean_valid=float(z['attempts'][z['valid']].mean()))
        print('sequential Try-K (cap 50):', json.dumps(S['try_k']))
    known = ref | keep['valid1'] | keep['valid8']          # final: a verified path from any source, the table pipeline's own included
    S['final'] = dict(known=int(known.sum()), one_attempt=int(keep['valid1'].sum()), up_to_8=int(keep['valid8'].sum()), returned_without_trial=int(keep['rejected1'].sum()), returned_of_known=int((keep['rejected1'] & known).sum()))
    if os.path.exists(lean):
        zs = np.load(lean)['valid']; S['final'].update(sequential=int(zs.sum()), only_sequential_vs_one=int((zs & ~keep['valid1']).sum()), only_table_one=int((keep['valid1'] & ~zs).sum()), only_sequential_vs_8=int((zs & ~keep['valid8']).sum()), only_table_8=int((keep['valid8'] & ~zs).sum()))
    print('final:', json.dumps(S['final']))
    json.dump(S, open(f'{OUT}/{tag}.json', 'w'), indent=1, ensure_ascii=False); np.savez_compressed(f'{OUT}/{tag}.npz', known=known, **keep)


if __name__ == '__main__':
    main()
