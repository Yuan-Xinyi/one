"""E4 (plan, section 14): ablations of the table pipeline (third version) on the requests of a set, one thread.  Every variant
changes one thing and keeps the rest; a variant is a row of the report, not a candidate for the method (the method was fixed
on development data before these runs; settings: reports/augment_overnight_settings_1127_zh.md).
    AUG_SET=e1b python -m augment.e4 [names]          # -> augment/runs/<set>/e4.json, e4.npz, e4.md
    python -m augment.e4 build                        # the sheets of the anchor variants, 4 processes (build time recorded in the files)
Variants (default: all):
  full1, full8        the third version, at most 1 / 8 attempts
  k2, k4              at most 2 / 4 attempts
  nosheets1, nosheets8  starts from the radial table's classes only, no sheets
  nojump1             sheets ordered by their smallest margin along the path only
  noreturn1, noreturn8  no request is returned without a trial
  grow0, grow1, grow3 tolerance of the return rule 0 / 1 / 3 bins (the method: 2)
  nowalk1             radial table without the controller pass along the line
  a6e1, a9e2, a12e2, a12e1  anchors of the sheets every 6 / 9 / 12 cells, 1 or 2 configurations per class (the method: 6 cells, 2)
  noascent1, nolayer1, none1  stepper without the margin rule / without the correction layer / without both, same start
  v2_1, v2_8          second version (tables over the whole plane)
  try1, try8, try32, try128  sequential trying with at most K candidates (nested prefixes of one candidate sequence)
"""
import json, math, os, pickle, sys, time
import numpy as np
from . import task as T, scene as SC, fast as F, fastver as FV, fastpipe as FP, planepipe as PP, radial as RD, sheets as SH

SET = os.environ.get('AUG_SET', 'e0'); OUT = os.path.join(os.path.dirname(__file__), 'runs', SET); GROUPS = ('普通', '仅远位置', '仅大尺度', '联合极端')
ANCH = dict(a6e1=(6, 1), a9e2=(9, 2), a12e2=(12, 2), a12e1=(12, 1))
VAR = dict(full1=dict(k_max=1), full8=dict(k_max=8), k2=dict(k_max=2), k4=dict(k_max=4), nosheets1=dict(k_max=1, sheets=False), nosheets8=dict(k_max=8, sheets=False), nojump1=dict(k_max=1, jump=False),
           noreturn1=dict(k_max=1, noreturn=True), noreturn8=dict(k_max=8, noreturn=True), grow0=dict(k_max=1, grow=0), grow1=dict(k_max=1, grow=1), grow3=dict(k_max=1, grow=3), nowalk1=dict(k_max=1),
           **{k: dict(k_max=1, sheet_src=f'radial_{k}') for k in ANCH}, noascent1=dict(k_max=1, ascent=False), nolayer1=dict(k_max=1, layer=False), none1=dict(k_max=1, ascent=False, layer=False),
           v2_1=dict(k_max=1, table='plane'), v2_8=dict(k_max=8, table='plane'), try1=dict(K=1), try8=dict(K=8), try32=dict(K=32), try128=dict(K=128))


def reqs():
    return dict(e0=T.e0_requests, e1=T.e1_requests, e1rot=T.e1rot_requests, e1b=T.e1b_requests, rep=T.rep_requests, e1c=T.e1c_requests)[SET]()


def groups(rq):
    L = SC.L_REACH; return np.array([2 * (r.a >= 4.0) + (math.hypot(r.c[0] - T.SRC_CENTRE[0], r.c[1] - T.SRC_CENTRE[1]) / L >= 0.30 - 1e-9) for r in rq])


def known_from_files(n):
    """A request with a verified path from the reference implementation, a reference route or sequential trying (files of the set)."""
    ref = np.zeros(n, bool); src = {}
    import glob
    for g_ in glob.glob(f'{OUT}/plane_h10_q4_sheets_point*.npz') + glob.glob(f'{OUT}/fast_cap50*.npz'):          # every run of either pipeline on this set (other versions, seeds)
        w = np.load(g_); ref |= (w['known'] if 'known' in w.files else w['valid'])
    if os.path.exists(f'{OUT}/trial.npz'):
        w = np.load(f'{OUT}/trial.npz')['valid'].any(1); src['try128_reference'] = int(w.sum()); ref |= w
    if os.path.exists(f'{OUT}/fast_cap50.npz'):
        w = np.load(f'{OUT}/fast_cap50.npz')['valid']; src['sequential_lean'] = int(w.sum()); ref |= w
    if os.path.exists(f'{OUT}/ext.npz'):
        e = np.load(f'{OUT}/ext.npz', allow_pickle=True); w = np.zeros(n, bool); w[e['todo'][(e['valid512'] > 0) | (e['valid1024'] > 0)]] = True; src['ext1024'] = int(w.sum()); ref |= w
    for nm in ('beam', 'iklink', 'opt'):
        if os.path.exists(f'{OUT}/ref_{nm}.pkl'):
            r = pickle.load(open(f'{OUT}/ref_{nm}.pkl', 'rb')); w = np.array([bool(r[i]['valid']) if i in r else False for i in range(n)]); src[nm] = int(w.sum()); ref |= w
    return ref, src


def build():
    for k, (a, e) in ANCH.items():
        for c in sorted({r.cone for r in reqs()}):
            SH.build(c, proc=4, src='radial', a_step=a, e_per=e)


def main():
    names = ([] if sys.argv[1] == 'table' else sys.argv[1].split(',')) if len(sys.argv) > 1 else list(VAR); rq = reqs(); n = len(rq); g = groups(rq); f = F.Fast(); fv = FV.FastVer(); cones = sorted({r.cone for r in rq}); res = {}; keep = dict(group=g)          # 'table': no run, the tables again from the stored records
    old = json.load(open(f'{OUT}/e4.json')) if os.path.exists(f'{OUT}/e4.json') else {}; oldz = dict(np.load(f'{OUT}/e4.npz')) if os.path.exists(f'{OUT}/e4.npz') else {}
    for c in cones:
        RD.load(c); SH.load(c, src='radial')
    PP.solve(f, rq[0], sheets=True, ret='point', verifier=fv, table='radial'); FP.solve(f, rq[0], verifier=fv, ik_iters=50)
    for nm in names:
        v = dict(VAR[nm])
        if nm == 'nowalk1':
            RD.WALK = False; RD._C.clear()
        if 'sheet_src' in v:
            [SH.load(c, src=v['sheet_src']) for c in cones]
        if v.get('table') == 'plane':
            [(PP.PL.load(c), SH.load(c)) for c in cones]
        t0 = time.perf_counter()
        if 'K' in v:
            out = [FP.solve(f, r, k_max=v['K'], verifier=fv, ik_iters=50) for r in rq]; ret = np.zeros(n, bool)
        else:
            sh = v.pop('sheets', True); tb = v.pop('table', 'radial'); out = [PP.solve(f, r, sheets=sh, ret='point', verifier=fv, table=tb, **v) for r in rq]; ret = np.array([o['verdict'] == 'no start class' for o in out])
        wall = time.perf_counter() - t0; ok = np.array([o['valid'] for o in out]); t = np.array([o['t_total'] for o in out]); att = np.array([o['attempts'] for o in out])
        if nm == 'nowalk1':
            RD.WALK = True; RD._C.clear()
        keep.update({f'{nm}_valid': ok, f'{nm}_t': t, f'{nm}_attempts': att, f'{nm}_returned': ret})
        res[nm] = dict(valid=int(ok.sum()), returned=int(ret.sum()), attempts=int(att.sum()), t_sum=float(t.sum()), wall=wall, t_verify=float(sum(o['t_verify'] for o in out)), t_valid_ms=[1e3 * float(np.percentile(t[ok], p)) for p in (50, 95, 100)] if ok.any() else None,
                       t_not_valid_ms=[1e3 * float(np.percentile(t[~ok], p)) for p in (50, 95, 100)] if (~ok).any() else None, rejected_by_verifier=int(sum(o['complete_invalid'] for o in out)), by_group={GROUPS[k]: int(ok[g == k].sum()) for k in range(4)})
        print(nm, json.dumps(res[nm], ensure_ascii=False), flush=True)
    old.update(res); oldz.update(keep); res = old; keep = oldz; keep['group'] = g
    for nm in res:          # the groups of every stored variant from the current definition
        if not nm.startswith('_'):
            res[nm]['by_group'] = {GROUPS[k]: int(keep[f'{nm}_valid'][g == k].sum()) for k in range(4)}
    known, src = known_from_files(n)
    for k in list(keep):
        if k.endswith('_valid'):
            known = known | keep[k]
    keep['known'] = known
    for nm in [x for x in res if not x.startswith('_')]:
        res[nm]['valid_of_known'] = int((keep[f'{nm}_valid'] & known).sum()); res[nm]['returned_of_known'] = int((keep[f'{nm}_returned'] & known).sum())
    res['_known'] = dict(n=n, known=int(known.sum()), sources=src, by_group={GROUPS[k]: int(known[g == k].sum()) for k in range(4)}, group_sizes={GROUPS[k]: int((g == k).sum()) for k in range(4)})
    json.dump(res, open(f'{OUT}/e4.json', 'w'), indent=1, ensure_ascii=False); np.savez_compressed(f'{OUT}/e4.npz', **keep)
    W = [f"请求 {n} 个，已知可行 {int(known.sum())} 个（任一来源有通过验证的路径）。单线程；时间含验证。", '', '| 变体 | 有效 | 占已知可行 | 未试走就返回 | 其中已知可行 | 完整尝试次数 | 总时间 (s) | 有效请求耗时中位数 / 95% (ms) | 其余请求耗时中位数 (ms) | ' + ' | '.join(GROUPS) + ' |', '|' + '---|' * 13]
    for nm in VAR:
        if nm in res:
            r = res[nm]; tv = r['t_valid_ms']; tn = r['t_not_valid_ms']
            W.append(f"| {nm} | {r['valid']} | {100 * r['valid_of_known'] / max(known.sum(), 1):.1f}% | {r['returned']} | {r['returned_of_known']} | {r['attempts']} | {r['t_sum']:.1f} | " + (f'{tv[0]:.1f} / {tv[1]:.1f}' if tv else '—') + ' | ' + (f'{tn[0]:.1f}' if tn else '—') + ' | ' + ' | '.join(str(r['by_group'][x]) for x in GROUPS) + ' |')
    W.append('| （已知可行） | ' + str(int(known.sum())) + ' | | | | | | | | ' + ' | '.join(str(res['_known']['by_group'][x]) for x in GROUPS) + ' |')
    open(f'{OUT}/e4.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))


if __name__ == '__main__':
    build() if len(sys.argv) > 1 and sys.argv[1] == 'build' else main()
