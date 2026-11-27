"""E6, development stage (plan, section 16; settings: reports/augment_e6_cpgen_settings_1127_zh.md, section 2): does extreme
augmentation from one demonstration give policies that work at extreme scale and location?  Marker, cone 15 deg, no rotation.
One source demonstration -> data groups -> behaviour cloning (a step network and a start network, CPU) -> pure policy rollouts
checked by the common verifier.
    python -m augment.e6 data  <family> <inst> [proc]     # requests, generation, test requests with IKLink witnesses -> runs/e6_dev/<source>/data.npz
    python -m augment.e6 train <family> <inst> [proc]     # every (group, size, seed) -> runs/e6_dev/<source>/pol_<group>_<size>_s<seed>.pt
    python -m augment.e6 eval  <family> <inst> [proc]     # rollouts under both start protocols -> runs/e6_dev/<source>/eval.json
    python -m augment.e6 table                            # -> runs/e6_dev/tables.md
Data groups: src (the source demonstration alone), conv (conventional range, table generator), seq (extreme, sequential trying),
tab (extreme, table generator, up to 8 starts), tabc (extreme, table generator with the fixed family order rho = 0.75; a variant,
not the formal method).  seq / tab / tabc use the same transforms (those all three complete), one trajectory each.
"""
import json, math, os, sys, time
import numpy as np
from . import task as T, scene as SC, verify as V

SPLIT = os.environ.get('AUG_E6_SPLIT', 'dev'); OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs', 'e6_' + SPLIT); L = SC.L_REACH; CONE = 15.0
H = 0.0025; NOISE = 0.01; SIZES = (100, 500); SEEDS = (0, 1, 2); TOLS = (0.003, 0.005, 0.010); AHEAD = (1, 4, 16); DQ = 0.02; N_UPD = int(os.environ.get('AUG_E6_UPD', '50000')); N_UPD0 = 5000; BATCH = 256; LR = 3e-4          # one update costs about 7 ms on one efficiency core: the development stage runs with AUG_E6_UPD=20000
GROUPS = ('src', 'conv', 'seq', 'tab', 'tabc'); TESTS = ('in', 'side', 'combo', 'scale'); N_TEST = 50; N_DRAW = dict(ext=900, conv=600, test=110)
LO, UP = np.asarray(SC.LMT_LO, float), np.asarray(SC.LMT_UP, float); MID, HALF = (LO + UP) / 2, (UP - LO) / 2; TIP = np.asarray(SC.TOOLS['marker']['tip'], float); AX = np.asarray(SC.TOOLS['marker']['axis'], float)
X0, X1, Y0, Y1, YSIDE = 0.25, 0.85, -0.40, 0.40, 0.20


def far(c):
    return math.hypot(c[0] - T.SRC_CENTRE[0], c[1] - T.SRC_CENTRE[1]) >= 0.30 * L - 1e-9


def draw(kind, n, rng):
    """n transforms (scale, cx, cy) of a kind: ext | conv | in | side | combo | scale."""
    out = []
    while len(out) < n:
        if kind == 'conv':
            r, th = 0.10 * L * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi); out.append((rng.uniform(0.8, 1.2), T.SRC_CENTRE[0] + r * math.cos(th), T.SRC_CENTRE[1] + r * math.sin(th))); continue
        a = dict(ext=(0.5, 6.0), side=(1.0, 2.0), combo=(4.0, 6.0), scale=(6.0, 8.0))[kind if kind != 'in' else 'ext']; a = rng.uniform(*a)
        c = (rng.uniform(X0, X1) * L, rng.uniform(*((YSIDE, Y1) if kind == 'side' else (Y0, YSIDE))) * L)
        if kind in ('ext', 'in') and a >= 4.0 and far(c):
            continue          # the combination of large scale and far location is held out
        if kind == 'combo' and not far(c):
            continue
        out.append((a, c[0], c[1]))
    return out


def req(fam, inst, tr, tag, i):
    return T.Request(fam, inst, tr[0], (tr[1], tr[2]), CONE, 0.0, SPLIT, uid=f'{SPLIT}-e6-{fam}{inst}-{tag}-{i:05d}')


def grid(r):
    s = np.arange(0.0, r.length, H); return np.concatenate([s, [r.length]]) if r.length - s[-1] > 1e-9 else s


def on_grid(r, S, Q):
    s = grid(r); return np.stack([np.interp(s, S, Q[:, j]) for j in range(Q.shape[1])], 1)


def _gen(a):
    """Worker: one transform through the three generators.  Returns the three joint paths on the grid (or None)."""
    fam, inst, tr, tag, i = a
    from . import fast as F, fastver as FV, fastpipe as FP, planepipe as PP, sheets as SH
    if 'f' not in _C:
        _C['f'] = F.Fast(); _C['fv'] = FV.FastVer()
    f, fv = _C['f'], _C['fv']; r = req(fam, inst, tr, tag, i); out = []
    for g in (('seq', 'tab', 'tabc') if tag == 'ext' else ('tab',)):
        if g == 'seq':
            o = FP.solve(f, r, k_max=128, verifier=fv, ik_iters=50)
        else:
            SH.PREFER = 0.75 if g == 'tabc' else None; o = PP.solve(f, r, k_max=8, sheets=True, ret='point', verifier=fv, table='radial'); SH.PREFER = None
        out.append(on_grid(r, *o['path']) if o['valid'] else None)
    return out


_C = {}


def data(fam, inst, proc=8):
    import multiprocessing as mp, torch
    from . import gen as G, iklink_ref as IK, sources as SRC
    d = f'{OUT}/{fam}{inst}'; os.makedirs(d, exist_ok=True); rng = np.random.default_rng([20261127, T.FAMILIES.index(fam), inst]); t0 = time.time(); Z = {}; info = dict(source=f'{fam}{inst}', split=SPLIT)
    ext = draw('ext', N_DRAW['ext'], rng); conv = draw('conv', N_DRAW['conv'], rng); tests = {k: draw(k, N_DRAW['test'], rng) for k in TESTS}
    with mp.get_context('spawn').Pool(proc) as pool:
        re_ = pool.map(_gen, [(fam, inst, tr, 'ext', i) for i, tr in enumerate(ext)], chunksize=8); rc = pool.map(_gen, [(fam, inst, tr, 'conv', i) for i, tr in enumerate(conv)], chunksize=8)
    info['ext'] = dict(drawn=len(ext), seq=sum(x[0] is not None for x in re_), tab=sum(x[1] is not None for x in re_), tabc=sum(x[2] is not None for x in re_)); common = [i for i, x in enumerate(re_) if all(y is not None for y in x)][:max(SIZES)]
    info['ext']['common'] = len(common); info['conv'] = dict(drawn=len(conv), valid=sum(x[0] is not None for x in rc)); keep_c = [i for i, x in enumerate(rc) if x[0] is not None][:max(SIZES)]
    for gi, g in enumerate(('seq', 'tab', 'tabc')):
        Z[f'{g}_tr'] = np.array([ext[i] for i in common]); Z[f'{g}_len'] = np.array([len(re_[i][gi]) for i in common]); Z[f'{g}_Q'] = np.concatenate([re_[i][gi] for i in common])
    Z['conv_tr'] = np.array([conv[i] for i in keep_c]); Z['conv_len'] = np.array([len(rc[i][0]) for i in keep_c]); Z['conv_Q'] = np.concatenate([rc[i][0] for i in keep_c])
    s = SRC.load(SPLIT)[(fam, inst)]; rs = req(fam, inst, (1.0, *T.SRC_CENTRE), 'src', 0); Z['src_tr'] = np.array([(1.0, *T.SRC_CENTRE)]); q = on_grid(rs, s['S'], s['Q']); Z['src_len'] = np.array([len(q)]); Z['src_Q'] = q
    # test requests: IKLink witnesses (official code, CPU), the witness path's first configuration is the start of protocol A
    m = G.Model(device='cpu'); IK.setup(m)
    for k in TESTS:
        rq = [req(fam, inst, tr, k, i) for i, tr in enumerate(tests[k])]; res = IK.run(rq, f'e6{SPLIT}_{fam}{inst}_{k}', samples=300, proc=proc); tr_ok, q0 = [], []
        for r, tr, x in zip(rq, tests[k], res):
            if x and not x.get('first') and x['reconfig'] == 0 and not x['truncated'] and len(tr_ok) < N_TEST:
                S, Q = IK.refine(m, r, x['S'], x['Q'])
                if V.verify(r, S, Q)['status'] == 'valid':
                    tr_ok.append(tr); q0.append(Q[0])
        Z[f'test_{k}_tr'] = np.array(tr_ok).reshape(-1, 3); Z[f'test_{k}_q0'] = np.array(q0).reshape(-1, 7); info[f'test_{k}'] = dict(drawn=len(rq), planned=sum(bool(x) and not x.get('first') for x in res), witnesses=len(tr_ok))
    info['wall'] = time.time() - t0; np.savez_compressed(f'{d}/data.npz', **Z); json.dump(info, open(f'{d}/data.json', 'w'), indent=1); print(json.dumps(info))


def tip_axis(Q):
    Tf = V.fk(np.asarray(Q, float))[:, -1]; return Tf[:, :3, 3] + Tf[:, :3, :3] @ TIP, Tf[:, :3, :3] @ AX


def features(q, Pk, Pa, s_frac, a, c):
    """Observation (B, 25): joints, tool point error, tool axis, progress, scale, centre, current target, three look-ahead directions."""
    tip, ax = tip_axis(q); B = len(q); f = [(q - MID) / HALF, (tip - Pk) / 0.01, ax, s_frac[:, None], (a / 8.0)[:, None], c / L, Pk[:, :2] / L]
    for n, j in enumerate(AHEAD):
        f.append((Pa[:, n, :2] - Pk[:, :2]) / (j * H))
    return np.concatenate(f, 1).astype(np.float32)


def path_points(fam, inst, tr):
    r = req(fam, inst, tr, 'x', 0); s = grid(r); P = r.at(s)[0]; K = len(s); Pa = np.stack([P[np.minimum(np.arange(K) + j, K - 1)] for j in AHEAD], 1); return r, s, P, Pa


def samples(fam, inst, trs, lens, Q, rng):
    """Training samples of a set of trajectories: a clean and a noisy copy of every state but the last."""
    X, Y = [], []; o = 0
    for tr, n in zip(trs, lens):
        q = Q[o:o + n]; o += n; r, s, P, Pa = path_points(fam, inst, tr); assert len(s) == n, (len(s), n); k = np.arange(n - 1); a = np.full(n - 1, tr[0]); c = np.tile(np.array(tr[1:]), (n - 1, 1))
        for noisy in (False, True):
            qq = q[k] + (rng.normal(0.0, NOISE, (n - 1, 7)) if noisy else 0.0); X.append(features(qq, P[k], Pa[k], s[k] / r.length, a, c)); Y.append(((q[k + 1] - qq) / DQ).astype(np.float32))
    return np.concatenate(X), np.concatenate(Y)


def mlp(n_in, n_out):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, n_out))


def fit(net, X, Y, n_upd, seed):
    import torch
    g = torch.Generator().manual_seed(seed); opt = torch.optim.Adam(net.parameters(), lr=LR); X, Y = torch.as_tensor(X), torch.as_tensor(Y); n = len(X); loss = None
    for it in range(n_upd):
        i = torch.randint(0, n, (min(BATCH, n),), generator=g); loss = ((net(X[i]) - Y[i]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return float(loss.detach())


def _train(a):
    import torch
    fam, inst, g, size, seed = a; torch.set_num_threads(1); torch.manual_seed(seed); d = f'{OUT}/{fam}{inst}'; z = np.load(f'{d}/data.npz'); n = 1 if g == 'src' else size; trs, lens = z[f'{g}_tr'][:n], z[f'{g}_len'][:n]; Q = z[f'{g}_Q'][:int(lens.sum())]
    rng = np.random.default_rng([seed, size]); X, Y = samples(fam, inst, trs, lens, Q, rng); t0 = time.time(); step = mlp(X.shape[1], 7); l1 = fit(step, X, Y, N_UPD, seed)
    st = np.concatenate([[0], np.cumsum(lens)[:-1]]); X0_ = np.stack([trs[:, 0] / 8.0, trs[:, 1] / L, trs[:, 2] / L], 1).astype(np.float32); Y0_ = ((Q[st] - MID) / HALF).astype(np.float32); start = mlp(3, 7); l0 = fit(start, X0_, Y0_, N_UPD0, seed)
    torch.save(dict(step=step.state_dict(), start=start.state_dict(), n_traj=int(n), n_samples=int(len(X)), loss_step=l1, loss_start=l0, t=time.time() - t0), f'{d}/pol_{g}_{size}_s{seed}.pt'); return g, size, seed, len(X), l1, l0, time.time() - t0


def jobs():
    return [(g, s, seed) for g in GROUPS for s in ((SIZES[-1],) if g == 'src' else SIZES) for seed in SEEDS]


def train(fam, inst, proc=8):
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(proc) as pool:
        for r in pool.imap_unordered(_train, [(fam, inst, g, s, seed) for g, s, seed in jobs()]):
            print('trained %s size %d seed %d: %d samples, step loss %.4f, start loss %.5f, %.0f s' % r, flush=True)


def rollout(step, fam, inst, trs, q0):
    """Pure policy rollouts of several requests at once.  Returns the list of (request, grid, joint path)."""
    import torch
    info = [path_points(fam, inst, tr) for tr in trs]; K = np.array([len(x[1]) for x in info]); B = len(trs); q = np.asarray(q0, float).copy(); Q = [np.zeros((k, 7)) for k in K]; a = np.array([tr[0] for tr in trs]); c = np.array([tr[1:] for tr in trs])
    for k in range(int(K.max())):
        act = np.nonzero(K > k)[0]
        for i in act:
            Q[i][k] = q[i]
        act = act[K[act] > k + 1]
        if len(act) == 0:
            break
        X = features(q[act], np.stack([info[i][2][k] for i in act]), np.stack([info[i][3][k] for i in act]), np.array([info[i][1][k] / info[i][0].length for i in act]), a[act], c[act])
        with torch.no_grad():
            q[act] = q[act] + DQ * step(torch.as_tensor(X)).numpy().astype(float)
    return [(info[i][0], info[i][1], Q[i]) for i in range(B)]


def _eval(a):
    import torch
    from . import fast as F, fastver as FV
    fam, inst, g, size, seed = a; torch.set_num_threads(1); d = f'{OUT}/{fam}{inst}'; z = np.load(f'{d}/data.npz'); ck = torch.load(f'{d}/pol_{g}_{size}_s{seed}.pt'); step = mlp(25, 7); step.load_state_dict(ck['step']); start = mlp(3, 7); start.load_state_dict(ck['start'])
    f = F.Fast(); fv = FV.FastVer(); res = {}; nt = 1 if g == 'src' else size; ttr, tlen = z[f'{g}_tr'][:nt], z[f'{g}_len'][:nt]; tq0 = z[f'{g}_Q'][np.concatenate([[0], np.cumsum(tlen)[:-1]])]; nrm = lambda x: np.stack([x[:, 0] / 8.0, x[:, 1] / L, x[:, 2] / L], 1)
    for k in TESTS:
        trs = z[f'test_{k}_tr']; n = len(trs)
        if n == 0:
            continue
        # protocol B: the policy gives the start, projected onto the first path point by the generators' projection
        with torch.no_grad():
            qs = MID + HALF * start(torch.as_tensor(np.stack([trs[:, 0] / 8.0, trs[:, 1] / L, trs[:, 2] / L], 1).astype(np.float32))).numpy().astype(float)
        # protocol C: the start of the training trajectory whose transform is nearest (a start model that keeps several postures apart), projected likewise
        qn = tq0[np.argmin(((nrm(trs)[:, None] - nrm(ttr)[None]) ** 2).sum(-1), 1)]; qb = np.zeros((n, 7)); okb = np.zeros(n, bool); qc = np.zeros((n, 7)); okc = np.zeros(n, bool)
        for i, tr in enumerate(trs):
            r = req(fam, inst, tr, 'x', 0); p0 = r.at(np.array([0.0]))[0][0]
            for src_q, dst, flag in ((qs[i], qb, okb), (qn[i], qc, okc)):
                qq = np.clip(src_q, LO + 1e-3, UP - 1e-3); q1, ok = f.project(qq[None], p0, f.pack(qq)['z'][None], CONE, max_iters=50); dst[i] = q1[0] if ok[0] else qq; flag[i] = bool(ok[0])
        for proto, q0, legal in (('A', z[f'test_{k}_q0'], np.ones(n, bool)), ('B', qb, okb), ('C', qc, okc)):
            out = rollout(step, fam, inst, trs, q0); ok = np.zeros((n, len(TOLS)), bool); err = np.zeros(n)
            for i, (r, s, Q) in enumerate(out):
                tip, _ = tip_axis(Q); err[i] = float(np.linalg.norm(tip - r.at(s)[0], axis=1).max())
                if legal[i] and np.isfinite(Q).all():
                    for j, tol in enumerate(TOLS):
                        ok[i, j] = fv.verify(r, s, np.clip(Q, LO - 1.0, UP + 1.0), tol_pos=tol)['status'] == 'valid'
            res[f'{k}_{proto}'] = dict(n=n, ok=ok.sum(0).tolist(), start_legal=int(legal.sum()), err_median_mm=float(1e3 * np.median(err)), err_within={f'{1e3 * t:g}': int((err <= t).sum()) for t in TOLS})
    return g, size, seed, res


def evaluate(fam, inst, proc=8):
    import multiprocessing as mp
    R = {}
    with mp.get_context('spawn').Pool(proc) as pool:
        for g, size, seed, res in pool.imap_unordered(_eval, [(fam, inst, g, s, seed) for g, s, seed in jobs()]):
            R[f'{g}_{size}_s{seed}'] = res; print('evaluated', g, size, seed, {k: v['ok'] for k, v in res.items()}, flush=True)
    json.dump(R, open(f'{OUT}/{fam}{inst}/eval.json', 'w'), indent=1)


def table():
    import glob
    lines = []; NM = dict(src='only the source demonstration', conv='conventional range', seq='extreme, sequential trying', tab='extreme, table', tabc='extreme, table, fixed family order')
    for f in sorted(glob.glob(f'{OUT}/*/eval.json')):
        R = json.load(open(f)); src = os.path.basename(os.path.dirname(f)); info = json.load(open(os.path.dirname(f) + '/data.json'))
        lines += [f'## {src}', '', 'data: ' + json.dumps({k: info[k] for k in info if k not in ('source', 'split', 'wall')}), '']
        for proto in ('A', 'C', 'B'):
            for j, tol in enumerate(TOLS):
                lines += [f'protocol {proto}, position tolerance {1e3 * tol:g} mm: completed requests, sum over three seeds (of 3 x n)', '', '| data | size | ' + ' | '.join(f'{k} (n={R[next(iter(R))][f"{k}_{proto}"]["n"] if f"{k}_{proto}" in R[next(iter(R))] else 0})' for k in TESTS) + ' | start legal |', '|---|---|' + '---|' * (len(TESTS) + 1)]
                for g in GROUPS:
                    for size in ((SIZES[-1],) if g == 'src' else SIZES):
                        row = []; leg = []
                        for k in TESTS:
                            v = [R[f'{g}_{size}_s{s}'].get(f'{k}_{proto}') for s in SEEDS]; row.append('-' if v[0] is None else f"{sum(x['ok'][j] for x in v)} / {sum(x['n'] for x in v)}"); leg.append(0 if v[0] is None else sum(x['start_legal'] for x in v))
                        lines.append(f"| {NM[g]} | {1 if g == 'src' else size} | " + ' | '.join(row) + f" | {sum(leg) if proto != 'A' else ''} |")
                lines.append('')
    open(f'{OUT}/tables.md', 'w').write('\n'.join(lines)); print('\n'.join(lines))


if __name__ == '__main__':
    m = sys.argv[1]
    if m == 'table':
        table()
    else:
        dict(data=data, train=train, eval=evaluate)[m](sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 8)
