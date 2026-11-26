"""E0 of the augmentation study (plan, section 10; settings in reports/augment_e0_settings_1126_zh.md): can a good start plus the
cheap controller cover the extreme requests?  432 development requests.  Stages (each writes augment/runs/e0/<stage>...):
    python -m augment.e0 pool            candidate pools (1024 projections, at most 128) and the Source-IK start of every request
    python -m augment.e0 trial           the stepper from every pool candidate and from the Source-IK start; every complete path verified
    python -m augment.e0 sel             start scores of the pool candidates: start margin, geometric look-ahead
    python -m augment.e0 ref opt|beam|iklink     reference witnesses of the three routes (every output verified)
    python -m augment.e0 ext             512 and 1024 candidates for the requests without a valid path among the 128
    python -m augment.e0 sens            other rule rates, no rule, no layer, on the pool of 128
    python -m augment.e0 diag            the cheap rule from the start of a reference witness; pointwise sampling along the path
Success always means: the complete output passed the independent verifier.
"""
import json, math, os, pickle, sys, time
import numpy as np, torch
from . import gen as G, task as T, starts as ST, run as R, verify as V, scene as SC, sources as SRC

TAG, EVERY = os.environ.get('E0_TAG', ''), int(os.environ.get('E0_EVERY', 1))          # a smoke run on every EVERY-th request writes to runs/<set><TAG>
SET = os.environ.get('AUG_SET', 'e0')          # e0: the 432 development requests; e1: the 3600 test requests of the main grid; e1rot: the rotation subset
OUT = os.path.join(os.path.dirname(__file__), 'runs', SET + TAG); os.makedirs(OUT, exist_ok=True); NP = 128; PROC = 16
VK = ('min_joint_margin', 'min_pair_clear', 'min_table_clear', 'min_tool_table', 'max_cone_deg', 'max_pos_err', 'joint_travel', 't_verify')


def reqs():
    return dict(e0=T.e0_requests, e1=T.e1_requests, e1rot=T.e1rot_requests, e1b=T.e1b_requests, rep=T.rep_requests, e1c=T.e1c_requests)[SET]()[::EVERY]


def load(name):
    f = f'{OUT}/{name}'
    return pickle.load(open(f, 'rb')) if name.endswith('.pkl') else dict(np.load(f, allow_pickle=True))


def run_verified(m, rq, starts, group=48, **par):
    """Stepper from the starts of the requests, every complete path verified.  Returns per request: term, prog (fraction of the
    path), lay_fail, valid, reason (index into verify.REASONS, 255 where there is no complete path), stats {key: array}, first
    (index of the first valid start, its S, Q) or None; and the seconds spent in trials and in verification."""
    res = []; t_tr = t_ver = 0.0
    for a in range(0, len(rq), group):
        sub = rq[a:a + group]; t0 = time.time(); out = R.trials(m, sub, starts[a:a + group], **par); t1 = time.time()
        jobs = [(sub[i], *o['paths'][j]) for i, o in enumerate(out) for j in sorted(o['paths'])]; vr = iter(R.verify_many(jobs, proc=PROC)); t_tr += t1 - t0; t_ver += time.time() - t1
        for i, o in enumerate(out):
            n = len(o['term']); d = dict(term=o['term'].astype(np.int8), prog=(o['s'] / sub[i].length).astype(np.float32), lay_fail=o['lay_fail'], valid=np.zeros(n, bool), reason=np.full(n, 255, np.uint8),
                                         stats={k: np.full(n, np.nan, np.float32) for k in VK}, first=None)
            for j in sorted(o['paths']):
                v = next(vr); d['valid'][j] = v['status'] == 'valid'; d['reason'][j] = V.REASONS.index(v['reason'])
                for k in VK:
                    d['stats'][k][j] = v.get(k, np.nan)
                if d['valid'][j] and d['first'] is None:
                    d['first'] = (j, *o['paths'][j])
            res.append(d)
        print(f'  requests {a + len(sub)}/{len(rq)}: trials {t_tr:.0f} s, verification {t_ver:.0f} s', flush=True)
    return res, t_tr, t_ver


def pack_rows(res, width):
    """Per-request results of run_verified -> arrays (R, width) (term -1 in the empty slots)."""
    Rn = len(res); o = dict(term=np.full((Rn, width), -1, np.int8), prog=np.zeros((Rn, width), np.float32), lay_fail=np.zeros((Rn, width), np.int32), valid=np.zeros((Rn, width), bool), reason=np.full((Rn, width), 255, np.uint8))
    o.update({k: np.full((Rn, width), np.nan, np.float32) for k in VK})
    for i, d in enumerate(res):
        n = len(d['term'])
        for k in ('term', 'prog', 'lay_fail', 'valid', 'reason'):
            o[k][i, :n] = d[k]
        for k in VK:
            o[k][i, :n] = d['stats'][k]
    return o


def pool():
    m = G.Model(); rq = reqs(); t0 = time.time(); cands, stats = ST.pools(m, rq, n_pool=NP); torch.cuda.synchronize(); t1 = time.time(); src = SRC.load(rq[0].split)
    q_src = np.stack([src[(r.family, r.inst)]['Q'][0] for r in rq]); qs, oks = ST.source_ik(m, rq, q_src)
    np.savez_compressed(f'{OUT}/pool.npz', cands=cands, n=np.array([s['pool'] for s in stats]), src_q=qs, src_ok=oks, t_pool=t1 - t0, **{k: np.array([s[k] for s in stats]) for k in ('tried', 'converged', 'legal', 'unique')})
    n = np.array([s['pool'] for s in stats]); print(f'pools: {t1 - t0:.1f} s for {len(rq)} requests; pool size 128: {(n == 128).sum()}, 1-127: {((n > 0) & (n < 128)).sum()}, empty: {(n == 0).sum()}; Source-IK legal: {int(oks.sum())}')


def trial():
    m = G.Model(); rq = reqs(); z = load('pool.npz'); starts = [np.concatenate([z['cands'][i, :z['n'][i]], z['src_q'][i:i + 1][z['src_ok'][i:i + 1]]]) for i in range(len(rq))]
    res, t_tr, t_ver = run_verified(m, rq, starts); o = pack_rows([dict(d, **{k: d[k][:z['n'][i]] for k in ('term', 'prog', 'lay_fail', 'valid', 'reason')}, stats={k: d['stats'][k][:z['n'][i]] for k in VK}) for i, d in enumerate(res)], NP)
    src = dict(term=np.full(len(rq), -1, np.int8), prog=np.zeros(len(rq), np.float32), valid=np.zeros(len(rq), bool), reason=np.full(len(rq), 255, np.uint8)); first = {}
    for i, d in enumerate(res):
        if z['src_ok'][i]:
            for k in src:
                src[k][i] = d[k][-1]
        if d['first'] is not None and d['first'][0] < z['n'][i]:
            first[i] = d['first']
        elif d['valid'][:z['n'][i]].any():          # the first valid one was the Source-IK row: take the first valid pool candidate
            raise RuntimeError('first valid path of a pool candidate not stored')
    np.savez_compressed(f'{OUT}/trial.npz', t_trials=t_tr, t_verify_wall=t_ver, **o, **{f'src_{k}': v for k, v in src.items()}); pickle.dump(first, open(f'{OUT}/first.pkl', 'wb'))
    v = o['valid']; c = o['term'] == 0; print(f'trials {t_tr:.0f} s, verification {t_ver:.0f} s; rows {int((o["term"] >= 0).sum())}, complete {int(c.sum())}, valid {int(v.sum())}, complete but invalid {int((c & ~v).sum())}; requests with a valid path {int(v.any(1).sum())} of {len(rq)}; Source-IK valid {int(src["valid"].sum())}')


@torch.no_grad()
def preview(m, rq, cands, n, wp=0.01):
    """Geometric look-ahead of every pool candidate: position tracking along the path by the minimum-norm pseudo-inverse (knots wp
    apart, two Newton steps each); the fraction of the path reached before a joint leaves its range, the tool axis leaves the cone
    or the knot is missed by more than 2 mm."""
    M = [max(2, math.ceil(r.length / wp)) for r in rq]; Mx = max(M); P = np.zeros((len(rq), Mx + 1, 3))
    for i, r in enumerate(rq):
        P[i, :M[i] + 1] = r.at(np.linspace(0.0, r.length, M[i] + 1))[0]; P[i, M[i] + 1:] = P[i, M[i]]
    ri, ci = np.nonzero(np.arange(cands.shape[1])[None] < n[:, None]); TT = lambda x, **k: torch.as_tensor(np.asarray(x), device=m.dev, **k)
    q = TT(cands[ri, ci], dtype=m.dt); Pt = TT(P, dtype=m.dt); rid = TT(ri, dtype=torch.long); Mr = TT(np.array(M)[ri], dtype=torch.long); th = torch.deg2rad(TT([rq[i].cone for i in ri], dtype=m.dt))
    alive = torch.ones(len(ri), dtype=torch.bool, device=m.dev); reach = torch.zeros(len(ri), dtype=torch.long, device=m.dev); I3 = torch.eye(3, device=m.dev, dtype=m.dt)
    for k in range(1, Mx + 1):
        tgt = Pt[rid, torch.clamp(torch.full_like(Mr, k), max=Mr)]
        for _ in range(2):
            p, _, J, _ = m.kin.tcp_fk_jac(q); Jp = J[:, :3]; q = q + (Jp.transpose(1, 2) @ torch.linalg.solve(Jp @ Jp.transpose(1, 2) + 1e-8 * I3, (tgt - p).unsqueeze(-1))).squeeze(-1)
        p, Rm, _, _ = m.kin.tcp_fk_jac(q); ok = ((q >= m.lo) & (q <= m.hi)).all(1) & (torch.acos((Rm[:, :, 2] * m.nt).sum(-1).clamp(-1, 1)) <= th) & ((tgt - p).norm(dim=1) < 2e-3)
        alive &= ok | (k > Mr); reach = torch.where(alive & (k <= Mr), torch.full_like(reach, k), reach)
        if not bool((alive & (k < Mr)).any()):
            break
    out = np.full(cands.shape[:2], -np.inf, np.float32); out[ri, ci] = (reach.double() / Mr.double()).cpu().numpy()
    return out


def sel():
    m = G.Model(); rq = reqs(); z = load('pool.npz'); cands, n = z['cands'], z['n']; ri, ci = np.nonzero(np.arange(NP)[None] < n[:, None]); marg = np.full((len(rq), NP), -np.inf, np.float32)
    with torch.no_grad():
        for a in range(0, len(ri), 4096):
            q = torch.as_tensor(cands[ri[a:a + 4096], ci[a:a + 4096]], device=m.dev, dtype=m.dt); pk = m.pack(q, grad=False); th = torch.deg2rad(torch.as_tensor([rq[i].cone for i in ri[a:a + 4096]], device=m.dev, dtype=m.dt))
            mm = torch.minimum(torch.minimum((th - pk['ang']) / th, pk['clear'] / 0.05), ((1 - ((q - m.mid) / m.half).abs()) / 0.10).amin(1)); marg[ri[a:a + 4096], ci[a:a + 4096]] = mm.float().cpu().numpy()
    t0 = time.time(); look = preview(m, rq, cands, n); torch.cuda.synchronize(); t1 = time.time()
    np.savez_compressed(f'{OUT}/sel.npz', margin=marg, preview=look, t_preview=t1 - t0); print(f'start scores: look-ahead {t1 - t0:.1f} s for {len(ri)} candidates; look-ahead reaches the end for {(look >= 1 - 1e-9).sum()} candidates')


def ref(route):
    m = G.Model(); rq = reqs(); z = load('pool.npz') if route == 'opt' else None; out = {}; t0 = time.time()          # only the optimisation route starts from the pool
    if route == 'iklink':
        from . import iklink_ref as IK
        print(IK.setup(m).splitlines()[-1]); res = IK.run(rq, SET + TAG, samples=300, proc=PROC)
        for i, (r, x) in enumerate(zip(rq, res)):
            d = dict(valid=False, t=np.nan, note='no result', path=None)
            if x is not None and x.get('first'):
                d['note'] = 'no configuration at the first waypoint'
            elif x is not None:
                d.update(t=x['time_s'], note='reconfiguration' if x['reconfig'] else ('truncated' if x['truncated'] else 'plan'), reconfig=x['reconfig'], truncated=x['truncated'], truncated_at=x['truncated_at'], waypoints=x['waypoints'])
                if x['reconfig'] == 0 and not x['truncated']:
                    S, Q = IK.refine(m, r, x['S'], x['Q']); v = V.verify(r, S, Q); d.update(valid=v['status'] == 'valid', note='valid' if v['status'] == 'valid' else 'rejected: ' + v['reason'], path=(S, Q) if v['status'] == 'valid' else None)
            out[i] = d
    else:
        if route == 'beam':
            from . import refbeam as RB
            first, _ = ST.pools(m, rq, n_pool=512, n_block=4, seed=1); print(f'first layers: {time.time() - t0:.0f} s', flush=True)
        else:
            from . import refopt as RO
        for i, r in enumerate(rq):
            st = first[i][np.isfinite(first[i][:, 0])] if route == 'beam' else z['cands'][i, :z['n'][i]]
            sols, info = (RB.solve(m, r, st) if route == 'beam' else RO.solve(m, r, st)); d = dict(valid=False, t=info['t'], note='no path', path=None, info={k: v for k, v in info.items() if k != 'miss'}, miss=info.get('miss'))
            for S, Q in sols[:8 if route == 'beam' else 3]:
                v = V.verify(r, S, Q)
                if v['status'] == 'valid':
                    d.update(valid=True, note='valid', path=(S, Q)); break
                d['note'] = 'rejected: ' + v['reason']
            out[i] = d
            if i % 24 == 23:
                print(f'  {route}: {i + 1}/{len(rq)} requests, witnesses {sum(x["valid"] for x in out.values())}, {time.time() - t0:.0f} s', flush=True)
    pickle.dump(out, open(f'{OUT}/ref_{route}.pkl', 'wb')); print(f'{route}: witnesses for {sum(x["valid"] for x in out.values())} of {len(rq)} requests, {time.time() - t0:.0f} s')


def ext():
    m = G.Model(); rq = reqs(); tr = load('trial.npz'); z = load('pool.npz'); todo = np.nonzero(~tr['valid'].any(1))[0]; sub = [rq[i] for i in todo]; out = dict(todo=todo); nprev = z['n'][todo].copy()
    for npool, nblock in ((512, 4), (1024, 8)):
        t0 = time.time(); cands, stats = ST.pools(m, sub, n_pool=npool, n_block=nblock); n = np.array([s['pool'] for s in stats]); print(f'pools of {npool}: {time.time() - t0:.0f} s; sizes: empty {(n == 0).sum()}, full {(n == npool).sum()}', flush=True)
        assert all(np.allclose(cands[i, :nprev[i]], (z['cands'][todo[i], :nprev[i]] if npool == 512 else prev_c[i, :nprev[i]])) for i in range(len(sub))), 'the larger pool does not begin with the smaller one'
        starts = [cands[i, nprev[i]:n[i]] for i in range(len(sub))]          # only the candidates beyond the smaller pool are run
        res, t_tr, t_ver = run_verified(m, sub, starts); out[f'n{npool}'] = n; out[f'new{npool}'] = np.array([len(s) for s in starts]); out[f'valid{npool}'] = np.array([int(d['valid'].sum()) for d in res])
        out[f'complete{npool}'] = np.array([int((d['term'] == 0).sum()) for d in res]); out[f'firstk{npool}'] = np.array([nprev[i] + int(np.argmax(d['valid'])) + 1 if d['valid'].any() else 0 for i, d in enumerate(res)])
        out[f't{npool}'] = np.array([t_tr, t_ver]); pickle.dump({int(todo[i]): d['first'] for i, d in enumerate(res) if d['first'] is not None}, open(f'{OUT}/first_ext{npool}.pkl', 'wb'))
        for key in ('term', 'prog'):
            out[f'{key}{npool}'] = np.array([d[key] for d in res], dtype=object)
        print(f'{npool}: requests recovered by the added candidates {(out[f"valid{npool}"] > 0).sum()} of {len(sub)}', flush=True); nprev = n.copy(); prev_c = cands
        np.savez_compressed(f'{OUT}/ext.npz', **out)


def first_valid(m, rq, starts, group=96, **par):
    """Stepper from the starts; per request the complete paths are verified in order until one is valid.  Returns term (R, NP),
    prog, solved (R,) and the number of complete paths that the verifier rejected on the way."""
    Rn = len(rq); term = np.full((Rn, NP), -1, np.int8); prog = np.zeros((Rn, NP), np.float32); solved = np.zeros(Rn, bool); n_rej = 0
    for a in range(0, Rn, group):
        sub = rq[a:a + group]; out = R.trials(m, sub, starts[a:a + group], **par); todo = {i: sorted(o['paths']) for i, o in enumerate(out)}
        for i, o in enumerate(out):
            term[a + i, :len(o['term'])] = o['term']; prog[a + i, :len(o['term'])] = o['s'] / sub[i].length
        while any(todo.values()):
            ids = [i for i in todo if todo[i]]; jobs = [(sub[i], *out[i]['paths'][todo[i][0]]) for i in ids]; vr = R.verify_many(jobs, proc=PROC)
            for i, v in zip(ids, vr):
                if v['status'] == 'valid':
                    solved[a + i] = True; todo[i] = []
                else:
                    n_rej += 1; todo[i] = todo[i][1:]
    return term, prog, solved, n_rej


def sens():
    m = G.Model(); rq = reqs(); z = load('pool.npz'); starts = [z['cands'][i, :z['n'][i]] for i in range(len(rq))]; out = {}
    keep = os.environ.get('AUG_SENS', 'ks10,ks40,ks0.6,norule,nolayer,none').split(',')
    for name, par in (('ks10', dict(ks=10.0)), ('ks40', dict(ks=40.0)), ('ks0.6', dict(ks=0.625)), ('norule', dict(rule='none')), ('nolayer', dict(layer=False)), ('none', dict(rule='none', layer=False))):
        if name not in keep:
            continue
        t0 = time.time(); term, prog, solved, n_rej = first_valid(m, rq, starts, **par); out[f'{name}/term'] = term; out[f'{name}/prog'] = prog; out[f'{name}/solved'] = solved; out[f'{name}/rejected'] = n_rej
        print(f'{name}: complete {int((term == 0).sum())}, requests with a valid path {int(solved.sum())}, complete paths rejected before a valid one {n_rej}; {time.time() - t0:.0f} s', flush=True)
        np.savez_compressed(f'{OUT}/sens.npz', **out)


def warm():
    """Frame-by-frame reuse from the Source-IK start: minimum-norm tracking with the correction layer and without it (no margin
    rule in either), every complete path verified."""
    m = G.Model(); rq = reqs(); z = load('pool.npz'); starts = [z['src_q'][i:i + 1][z['src_ok'][i:i + 1]] for i in range(len(rq))]; out = {}
    for name, par in (('layer', dict(rule='none')), ('plain', dict(rule='none', layer=False))):
        res, _, _ = run_verified(m, rq, starts, **par); out[f'{name}_valid'] = np.array([bool(d['valid'].any()) for d in res]); out[f'{name}_term'] = np.array([int(d['term'][0]) if len(d['term']) else -1 for d in res])
        out[f'{name}_prog'] = np.array([float(d['prog'][0]) if len(d['prog']) else 0.0 for d in res]); print(f'warm start, {name}: valid {int(out[f"{name}_valid"].sum())} of {len(rq)} (Source-IK start legal for {int(z["src_ok"].sum())})', flush=True)
    np.savez_compressed(f'{OUT}/warm.npz', **out)


def recheck(n=300):
    """Precision recheck: the first valid path of n solved requests, drawn in equal shares from the six scales with a fixed seed,
    through the reference verifier at the 1 mm position standard."""
    rq = reqs(); first = load('first.pkl'); rng = np.random.default_rng(20261129); ids = np.array(sorted(first)); a = np.array([rq[i].a for i in ids]); pick = []
    for sc in sorted(set(a)):
        c = ids[a == sc]; pick += list(rng.choice(c, min(len(c), n // len(set(a))), replace=False))
    vr = R.verify_many([(rq[i], first[i][1], first[i][2]) for i in pick], proc=PROC, tol=0.001); ok = np.array([v['status'] == 'valid' for v in vr]); err = np.array([v['max_pos_err'] for v in vr])
    np.savez_compressed(f'{OUT}/recheck.npz', ids=np.array(pick), valid=ok, max_pos_err=err); print(f'1 mm standard: {int(ok.sum())} of {len(pick)} first valid paths pass; largest tool-point error {1e6 * err.max():.0f} um, median {1e6 * np.median(err):.0f} um')


def diag():
    m = G.Model(); rq = reqs(); tr = load('trial.npz'); refs = {k: load(f'ref_{k}.pkl') for k in ('opt', 'beam', 'iklink') if os.path.exists(f'{OUT}/ref_{k}.pkl')}; ex = load('ext.npz') if os.path.exists(f'{OUT}/ext.npz') else None
    solved = tr['valid'].any(1).copy()
    if ex is not None:
        solved[ex['todo'][(ex['valid512'] + ex['valid1024']) > 0]] = True
    wit = {i: next(refs[k][i]['path'] for k in refs if refs[k][i]['valid']) for i in range(len(rq)) if any(refs[k][i]['valid'] for k in refs)}
    # 1: the cheap rule from the first configuration of a reference witness, for the witnessed requests the pipeline did not solve
    todo = [i for i in wit if not solved[i]]; out = dict(wstart_req=np.array(todo, int))
    if todo:
        res, _, _ = run_verified(m, [rq[i] for i in todo], [wit[i][1][:1] for i in todo]); out['wstart_valid'] = np.array([bool(d['valid'][0]) for d in res]); out['wstart_term'] = np.array([int(d['term'][0]) for d in res]); out['wstart_prog'] = np.array([float(d['prog'][0]) for d in res])
        print(f'witnessed but unsolved requests: {len(todo)}; the cheap rule from the witness start completes {int(out["wstart_valid"].sum())}')
    # 2: pointwise sampling for the requests without any valid path: 16 points along the path, 2048 projections each
    none = [i for i in range(len(rq)) if not solved[i] and i not in wit]; out['pw_req'] = np.array(none, int); pw = np.zeros((len(none), 16), int)

    class At:          # a request whose first point is the path point at fraction f (the pool generator samples the first point)
        def __init__(self, r, f):
            self.r, self.f, self.cone, self.id = r, f, r.cone, f'{r.id}@{f:.3f}'

        def at(self, s):
            return self.r.at([self.f * self.r.length])
    for a in range(0, len(none), 16):
        pts = [At(rq[i], f) for i in none[a:a + 16] for f in np.linspace(0.0, 1.0, 16)]; _, st = ST.pools(m, pts, n_pool=1, n_block=2); pw[a:a + 16] = np.array([s['legal'] for s in st]).reshape(-1, 16)
    out['pw_legal'] = pw
    # 3: where the beam search stopped: 8192 projections 1 cm and 3 cm further along the path (is there any legal configuration at all?)
    if 'beam' in refs and none:
        reach = np.array([refs['beam'][i]['info'].get('reached', 0.0) for i in none]); fr = np.zeros((len(none), 2), int)
        for a in range(0, len(none), 4):
            pts = [At(rq[i], min(1.0, (reach[a + j] + d_) / rq[i].length)) for j, i in enumerate(none[a:a + 4]) for d_ in (0.01, 0.03)]; _, st = ST.pools(m, pts, n_pool=1, n_block=8); fr[a:a + 4] = np.array([s['legal'] for s in st]).reshape(-1, 2)
        out['fr_reach'] = reach; out['fr_legal'] = fr; out['fr_first'] = np.array([refs['beam'][i]['info'].get('layers', 0) for i in none])
        print(f'beam frontier: no legal configuration among 8192 projections 1 cm further: {int((fr[:, 0] == 0).sum())}, 3 cm further: {int((fr[:, 1] == 0).sum())} of {len(none)}')
    np.savez_compressed(f'{OUT}/diag.npz', **out)
    print(f'requests without any valid path: {len(none)}; with a path point where 2048 projections give no legal configuration: {int((pw == 0).any(1).sum())}')


if __name__ == '__main__':
    {'pool': pool, 'trial': trial, 'sel': sel, 'ext': ext, 'sens': sens, 'diag': diag, 'warm': warm, 'recheck': recheck}.get(sys.argv[1], lambda: ref(sys.argv[2]))()
