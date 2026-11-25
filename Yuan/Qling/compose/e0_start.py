"""Part B of the work order of 11-25 evening (E0): how the start configuration is chosen, everything else fixed.
Tasks: 'new' = the 500 paths of part A, 'old' = the paper's 100 test paths.  Candidates: 512 cone-IK configurations per path
inside the tolerance (the paper's records.build_candidates; for 'old' the paper's own files).  Executors: the margin ascent
behind the correction layer (parameters of experiment 0) and the paper's policy.
    python -m compose.e0_start feat <robot> <new|old> <cone>                       # candidates, start features, critic scores, pairs to simulate
    python -m compose.e0_start roll <robot> <new|old> <cone> <margin|ours> <i> <n>   # simulate part i of n of the pairs
    python -m compose.e0_start table                                               # every finished cell
Selection rules (among all admissible candidates): largest start margin (smallest of the normalised cone, collision /
tip-over and joint-limit margins), largest directional manipulability (the paper's max w(q)), geometric look-ahead (position
tracking along the path by the minimum-norm pseudo-inverse without velocity or acceleration limits; the candidate that gets
furthest before a joint limit or the cone is violated), the critic of the paper's policy.  Simulation: the executor runs from
K candidates (a fixed random order; K = 8, 64 on 'new', up to all 512 on 'old'), the furthest is kept; 'random' is the mean
over the first 8 of the same order.
"""
import glob, json, math, os, sys
import numpy as np, torch
import compose.exp0_layer as e
import compose.exp0_a as A

rec = e.rec; D = e.OUT + '/e0'; os.makedirs(D, exist_ok=True); dev = rec.dev
KSIM = dict(new=64, old=512); SEL = ('margin', 'manip', 'look', 'critic')


def tasks(rob, which):
    if which == 'new':
        return A.load(rob)
    _, spec, q0, L = e.load_group(f'jw100/{rob}_jointwalk_gtstart'); return spec, q0, L


def feat(rob, which, cone):
    out = f'{D}/feat_{rob}_{which}_c{cone}.npz'
    if os.path.exists(out):
        return
    spec, q0, L = tasks(rob, which); N = len(L); rec.log = lambda s: None
    cf = f'{e.SLF}/runs/eval_records/start_protocol/{rob}/cands_c{cone}.npz' if which == 'old' else f'{D}/cands_{rob}_new_c{cone}.npz'
    if not os.path.exists(cf):
        c, nf = rec.build_candidates(rob, spec, spec['p0'], spec['path_nrm'], N, 512, cone_deg=float(cone)); np.savez_compressed(cf, cands=c, n_found=nf)
    cands = np.load(cf)['cands']; K = cands.shape[1]; n = cands.shape[2]
    env, _ = rec.make_env(rob, 'straight', 1, classical=True); kin, coll = env.kin, env.collision; dt = kin.dtype
    theta = math.radians(cone); lo, hi = kin.lmt_lo, kin.lmt_up; q_mid, q_half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    flat = torch.as_tensor(np.nan_to_num(cands.reshape(N * K, n)), device=dev, dtype=dt); fin = torch.as_tensor(np.isfinite(cands[:, :, 0]).reshape(-1), device=dev)
    task = torch.arange(N, device=dev).repeat_interleave(K)
    n0 = torch.as_tensor(spec['path_nrm'][:, 0], device=dev, dtype=dt)[task]; d0 = torch.as_tensor(spec['path_tan'][:, 0], device=dev, dtype=dt)[task]
    tilt = torch.zeros(N * K, device=dev); marg = torch.zeros(N * K, device=dev); manip = torch.zeros(N * K, device=dev)
    with torch.no_grad():
        for a in range(0, N * K, 32768):
            s = slice(a, a + 32768); _, R, J, _, tfs = kin.tcp_fk_jac_links(flat[s]); z = R[:, :, 2]
            ang = torch.acos((z * n0[s]).sum(-1).clamp(-1, 1)); tilt[s] = ang.float()
            m_jl = ((1 - ((flat[s] - q_mid) / q_half).abs()) / 0.10).amin(1); m_coll = (coll.min_margin(tfs) - coll.margin) / 0.05
            marg[s] = torch.minimum(torch.minimum((theta - ang) / theta, m_coll), m_jl).float()
            Jp = J[:, :3]; JJt = Jp @ Jp.transpose(1, 2) + 1e-6 * torch.eye(3, device=dev, dtype=dt)
            manip[s] = ((d0[s].unsqueeze(1) @ torch.linalg.solve(JJt, d0[s].unsqueeze(-1))).squeeze().clamp_min(1e-12) ** -0.5).float()
        adm = fin & (tilt <= math.radians(cone - 0.05))
        # geometric look-ahead on the admissible candidates
        pts = torch.as_tensor(spec['path_pts'], device=dev, dtype=dt); nrm = torch.as_tensor(spec['path_nrm'], device=dev, dtype=dt)
        G = torch.as_tensor(np.round(L / 0.01).astype(np.int64), device=dev)[task]; look = torch.zeros(N * K, device=dev)
        idx = adm.nonzero().squeeze(1); q = flat[idx].clone()
        for k in range(1, int(G.max()) + 1):
            if idx.numel() == 0:
                break
            tgt = pts[task[idx], k]
            for _ in range(2):
                p, _, J, _ = kin.tcp_fk_jac(q); Jp = J[:, :3]
                q = q + (Jp.transpose(1, 2) @ torch.linalg.solve(Jp @ Jp.transpose(1, 2) + 1e-8 * torch.eye(3, device=dev, dtype=dt), (tgt - p).unsqueeze(-1))).squeeze(-1)
            p, R, _, _ = kin.tcp_fk_jac(q)
            ok = ((q >= lo) & (q <= hi)).all(1) & (torch.acos((R[:, :, 2] * nrm[task[idx], k]).sum(-1).clamp(-1, 1)) <= theta) & ((tgt - p).norm(dim=1) < 2e-3)
            look[idx[ok]] = 0.01 * k
            keep = ok & (k < G[idx]); idx = idx[keep]; q = q[keep]
    del env; torch.cuda.empty_cache()
    sp = dict(spec); sp['cone_deg'] = np.full(N, float(cone), np.float32)
    rec.EXTRA['e0crit'] = (f'{e.SLF}/runs/scratch480/deployed_{rob}/config.yaml', f'scratch480/deployed_{rob}')
    V = rec.critic_scores(rob, 'jointwalk', sp, cands, N, K, critic='e0crit')
    adm = adm.view(N, K).cpu().numpy(); V[~adm] = -np.inf
    f = dict(margin=marg.view(N, K).cpu().numpy(), manip=manip.view(N, K).cpu().numpy(), look=look.view(N, K).cpu().numpy(), critic=V)
    # pairs to simulate: a fixed random order of the admissible candidates (first KSIM), plus the pick of every rule (ties: first in that order)
    rng = np.random.default_rng(1000 * cone + N); order = np.full((N, K), -1, np.int64); picks = np.full((N, len(SEL)), -1, np.int64); pt, pc = [], []
    for i in range(N):
        ids = np.nonzero(adm[i])[0]
        if len(ids) == 0:
            continue
        pm = rng.permutation(ids); order[i, :len(pm)] = pm
        for j, s_ in enumerate(SEL):
            picks[i, j] = pm[np.argmax(f[s_][i, pm])]
        use = np.unique(np.concatenate([pm[:KSIM[which]], picks[i]]))
        pt += [i] * len(use); pc += list(use)
    np.savez_compressed(out, cands=cands, adm=adm, order=order, picks=picks, pair_task=np.array(pt), pair_cand=np.array(pc), **f)
    print(f'{rob} {which} c{cone}: {N} paths, without admissible candidate {int((~adm.any(1)).sum())}, admissible per path median {int(np.median(adm.sum(1)))}, pairs {len(pt)}', flush=True)


def roll(rob, which, cone, ex, part, nparts):
    out = f'{D}/roll_{rob}_{which}_c{cone}_{ex}_{part}of{nparts}.npz'
    if os.path.exists(out):
        return
    z = np.load(f'{D}/feat_{rob}_{which}_c{cone}.npz'); spec, q0, L = tasks(rob, which)
    pt, pc = z['pair_task'][part::nparts], z['pair_cand'][part::nparts]; best = json.load(open(f'{e.OUT}/tune_{rob}.json'))['best']
    method = 'margin+layer' if ex == 'margin' else 'ours'; par = A.params(best, cone, method) if ex == 'margin' else {}
    stroke = np.zeros(len(pt), np.float32); ok = np.zeros(len(pt), bool)
    CH = int(os.environ.get('E0_CHUNK', 2500))
    for a in range(0, len(pt), CH):
        t, c = pt[a:a + CH], pc[a:a + CH]
        r = e.run(rob, 'jointwalk', {k: np.asarray(v)[t] for k, v in spec.items()}, z['cands'][t, c].astype(np.float32), L[t], None if cone == 30 else cone, method, **par)
        stroke[a:a + CH] = r['stroke']; ok[a:a + CH] = r['ok']
    np.savez_compressed(out, pair_task=pt, pair_cand=pc, stroke=stroke, ok=ok)


def boot(x, rng, n=2000):
    x = np.asarray(x, float); b = x[rng.integers(0, len(x), (n, len(x)))].mean(1); return np.percentile(b, 2.5) * 100, np.percentile(b, 97.5) * 100


def table():
    from scipy.stats import spearmanr
    RN = dict(xarm7='xArm7', cobotta='Cobotta', luna='Luna'); EN = dict(margin='裕度上升律 + 修正层', ours='上一篇的策略'); rng = np.random.default_rng(0)
    for f in sorted(glob.glob(f'{D}/feat_*.npz')):
        rob, which, cone = os.path.basename(f)[5:-4].split('_'); cone = int(cone[1:]); z = np.load(f); N, K = z['adm'].shape
        _, _, L = tasks(rob, which)
        for ex in ('margin', 'ours'):
            parts = glob.glob(f'{D}/roll_{rob}_{which}_c{cone}_{ex}_*.npz')
            if not parts or len(parts) < int(parts[0].split('of')[-1][:-4]):
                continue
            S = np.full((N, K), np.nan, np.float32); O = np.zeros((N, K), bool)
            for p in parts:
                r = np.load(p); S[r['pair_task'], r['pair_cand']] = r['stroke']; O[r['pair_task'], r['pair_cand']] = r['ok']
            T = np.nonzero(z['adm'].any(1))[0]; order = z['order']; ks = KSIM[which]
            rows = []
            rnd_ok = np.array([O[i, order[i, :8][order[i, :8] >= 0]].mean() for i in T]); rnd_s = np.array([S[i, order[i, :8][order[i, :8] >= 0]].mean() for i in T])
            rows.append(('随机（8 个候选的平均）', rnd_ok, rnd_s))
            for j, lab in enumerate(('起始裕度最大', '可操作度最大', '几何前瞻', '评价网络')):
                c = z['picks'][T, j]; rows.append((lab, O[T, c].astype(float), S[T, c]))
            sim = {}
            for Kk in [k for k in (8, 64, 512) if k <= ks]:
                bo, bs = [], []
                for i in T:
                    c = order[i, :Kk]; c = c[c >= 0]; b = c[np.nanargmax(S[i, c])]; bo.append(O[i, c].any()); bs.append(S[i, b])
                sim[Kk] = np.array(bo, float); rows.append((f'仿真挑选，K = {Kk}', sim[Kk], np.array(bs)))
            top = sim[max(sim)]; room = top.mean() - rnd_ok.mean()
            print(f'\n**{RN[rob]}，{cone}°，执行者：{EN[ex]}，{"新 500 条" if which == "new" else "原 100 条"}**（{len(T)} 条有可用候选；空间 = 仿真挑选 K = {max(sim)} 减随机 = {room * 100:.1f} 个点）\n')
            print('| 选法 | 完成率 S（%）[95% 区间] | 平均存活进度（m） | 拿回空间的比例 |\n|---|---|---|---|')
            for lab, o, s in rows:
                lo_, hi_ = boot(o, rng); print(f'| {lab} | {o.mean() * 100:.1f} [{lo_:.1f}, {hi_:.1f}] | {np.nanmean(s):.3f} | {(o.mean() - rnd_ok.mean()) / room:.2f} |' if room > 1e-9 else f'| {lab} | {o.mean() * 100:.1f} [{lo_:.1f}, {hi_:.1f}] | {np.nanmean(s):.3f} | — |')
            # rank correlation of the critic with the realised stroke, within paths, over the simulated candidates
            rho = []
            for i in T:
                c = order[i, :ks]; c = c[c >= 0]
                if len(c) >= 8 and np.nanstd(S[i, c]) > 1e-6:
                    rho.append(spearmanr(z['critic'][i, c], S[i, c] / L[i]).statistic)
            # the number of simulated candidates that matches the critic's pick
            crit = O[T, z['picks'][T, 3]].mean(); curve = {}
            for Kk in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
                if Kk > ks:
                    break
                v = []
                for _ in range(10):
                    for i in T:
                        c = order[i, :ks]; c = c[c >= 0]; v.append(O[i, rng.permutation(c)[:Kk]].any())
                curve[Kk] = np.mean(v)
            eq = next((k for k in curve if curve[k] >= crit), None)
            print(f'\n评价网络分数与实际存活进度的秩相关（路径内，{len(rho)} 条路径的中位数）：{np.median(rho):.2f}。仿真挑选的完成率随 K：' + '，'.join(f'{k}: {v * 100:.1f}' for k, v in curve.items())
                  + f'。评价网络（{crit * 100:.1f}）相当于 K ' + (f'≈ {eq}' if eq else f'> {max(curve)}') + '。')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'feat':
        feat(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif cmd == 'roll':
        roll(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7]))
    else:
        table()
