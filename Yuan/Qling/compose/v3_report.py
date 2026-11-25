"""Plan v3: tables of experiment 1 (room on the way) and of the part of experiment 3 without the predictor.
    python -m compose.v3_report [1a] [1b] [3]
"""
import sys
import numpy as np
import compose.v3_jobs as J
import compose.exp0_a as A

N = 500; rng = np.random.default_rng(0); _, QW, L = A.load('xarm7')
def ci(x):
    x = np.asarray(x, float); b = x[rng.integers(0, len(x), (4000, len(x)))].mean(1) * 100; return f'{x.mean() * 100:.1f} [{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}]'
def diff(a, b):
    d = np.asarray(a, float) - np.asarray(b, float); bs = d[rng.integers(0, len(d), (4000, len(d)))].mean(1) * 100; return f'{d.mean() * 100:+.1f} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]'
job = lambda n: np.load(f'{J.D}/jobs/{n}.npz')


def e1a():
    print('## 实验 1a　起点给定：途中换走法能救回多少（xArm7，500 条测试路径，起点是 512 个候选里随机的一个）\n')
    for cone, name in ((30, '基础（30°）'), (5, 'X（5°）')):
        b = J.collect(f'e1a_given_c{cone}_margin_layer'); p = J.collect(f'e1a_given_c{cone}_ours'); pl = J.collect(f'e1a_given_c{cone}_ours_layer'); a = J.collect(f'e1a_alt_c{cone}')
        if b is None or a is None:
            print(f'{name}：未跑完\n'); continue
        z = job(f'e1a_alt_c{cone}'); t, k = z['task'], z['sc_frame'].astype(int); ok = a['ok']
        fail = np.nonzero(~b['ok'])[0]; res = {}                       # (task, frame) -> number of directions that complete
        for i in fail:
            for kk in np.unique(k[t == i]):
                res[(i, kk)] = int(ok[(t == i) & (k == kk)].sum())
        saved = np.zeros(N, bool)
        for (i, kk), c in res.items():
            saved[i] |= c > 0
        ref = b['ok'] | saved
        print(f'**{name}**\n\n| 行 | 完成率 S（%）[95% 区间] |\n|---|---|')
        for lab, o in (('基础规则', b['ok']), ('上一篇的策略', p['ok'] if p else None), ('上一篇的策略 + 修正层', pl['ok'] if pl else None), ('参考行：基础规则，途中某一帧换成 32 种走法里最好的一种', ref)):
            if o is not None:
                print(f'| {lab} | {ci(o)} |')
        print(f'\n能救回的部分（参考行减基础规则，逐任务配对）：{diff(ref, b["ok"])} 个点。基础规则失败 {len(fail)} 条，其中 {int(saved.sum())} 条能在某一帧救回；{int(sum(1 for i in fail if not any(q[0] == i for q in res)))} 条在第一帧（10% 进度）之前就失败，没有可换的帧。\n')
        print('| 帧的位置（占全程） | ' + ' | '.join(f'{10 * kk}%' for kk in range(1, 10)) + ' |\n|---|' + '---|' * 9)
        row1, row2, row3 = [], [], []
        for kk in range(1, 10):
            c = [v for (i, f), v in res.items() if f == kk]; row1.append(str(len(c))); row2.append(f'{np.mean(np.array(c) > 0) * 100:.0f}' if c else '—'); row3.append(f'{np.mean([x for x in c if x > 0]):.1f}' if any(x > 0 for x in c) else '—')
        print('| 到这一帧还没失败的失败任务数 | ' + ' | '.join(row1) + ' |\n| 可挽回比例（%） | ' + ' | '.join(row2) + ' |\n| 能救回时，32 种走法里成功的平均个数 | ' + ' | '.join(row3) + ' |')
        # by the distance between the frame and the failure
        bins = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.0)]; rr = []
        for lo, hi in bins:
            c = [v > 0 for (i, f), v in res.items() if lo <= (b['stroke'][i] - 0.1 * f * L[i]) / L[i] < hi]; rr.append(f'{np.mean(c) * 100:.0f}（{len(c)} 帧）' if c else '—')
        print('\n| 帧在失败点之前多远（占全程） | ' + ' | '.join(f'{int(lo * 100)}–{int(hi * 100)}%' for lo, hi in bins) + ' |\n|---|' + '---|' * len(bins) + '\n| 可挽回比例（%） | ' + ' | '.join(rr) + ' |')
        last = [max(f for (i2, f), v in res.items() if i2 == i and v > 0) for i in fail if saved[i]]; firstno = []
        for i in fail:
            fs = sorted(f for (i2, f) in res if i2 == i)
            if fs and not saved[i]:
                firstno.append(0)
        print(f'\n能救回的任务里，最后一个还救得回来的帧离失败点的距离（占全程）中位数：{np.median([(b["stroke"][i] - 0.1 * f * L[i]) / L[i] for i, f in zip([i for i in fail if saved[i]], last)]) * 100:.0f}%。\n')


def e1b():
    print('## 实验 1b　约束途中变化（xArm7，500 条测试路径，见证起点；变化点在全程 30%–70%）\n')
    for kind, name in (('X', '基础 → X（姿态锥从 30° 收到 5°）'), ('Y', '基础 → Y（出现一面墙）')):
        u = J.collect(f'e1b_{kind}_unaware_margin_layer')
        if u is None:
            print(f'{name}：未跑完\n'); continue
        print(f'**{name}**\n\n| 行 | 完成率 S（%）[95% 区间] | 对"基础规则，不知道变化"的差（点） |\n|---|---|---|\n| 基础规则，不知道变化 | {ci(u["ok"])} | — |')
        for m, lab in (('ours', '上一篇的策略，不知道变化'), ('ours_layer', '上一篇的策略 + 修正层，不知道变化')):
            r = J.collect(f'e1b_{kind}_unaware_{m}')
            if r:
                print(f'| {lab} | {ci(r["ok"])} | {diff(r["ok"], u["ok"])} |')
        for tau, tl in (('t05', '提前 0.5 秒'), ('t2', '提前 2 秒'), ('start', '从出发就知道')):
            a = J.collect(f'e1b_{kind}_aware_{tau}'); r = J.collect(f'e1b_{kind}_ref_{tau}')
            if a:
                print(f'| 基础规则，{tl}知道，收到通知后把新约束当作已生效 | {ci(a["ok"])} | {diff(a["ok"], u["ok"])} |')
            if a and r:
                best = a['ok'] | r['ok'].reshape(N, -1).any(1); print(f'| 参考行，{tl}知道：上一行和通知后 32 种走法里取最好 | {ci(best)} | {diff(best, u["ok"])} |')
        print()


def e3():
    print('## 实验 3（不依赖预测器的部分）　四个约束组合（xArm7，500 条测试路径）\n\n**从见证起点出发，完成率 S（%）[95% 区间]**\n\n| 控制器 | 基础（30°） | X（5°） | Y（30° + 墙） | X∧Y |\n|---|---|---|---|---|')
    for m, lab in (('margin_layer', '基础规则'), ('ours', '上一篇的策略'), ('ours_layer', '上一篇的策略 + 修正层'), ('wq_layer', 'GPM + 修正层')):
        rs = [J.collect(f'e3_w_{c}_{m}') for c in ('base', 'X', 'Y', 'XY')]; print(f'| {lab} | ' + ' | '.join(ci(r['ok']) if r else '…' for r in rs) + ' |')
    rs = {c: J.collect(f'e3_c_{c}') for c in ('X', 'Y', 'XY')}
    if any(r is None for r in rs.values()):
        print('\n候选的三类比例：未跑完\n'); return
    z = job('e3_c_XY'); t = z['task']; X, Y, XY = (rs[c]['ok'] for c in ('X', 'Y', 'XY'))
    # candidates that already violate the wall at the start
    import torch, compose.v3_env as v
    env, _ = v.rec.make_env('xarm7', 'straight', 1, classical=True); W = np.load('compose/runs/v3/test500_xarm7_walls.npz')
    with torch.no_grad():
        x = env.collision.sphere_positions(env.kin.link_transforms(torch.as_tensor(z['q0'], device=v.rec.dev, dtype=env.kin.dtype)))
        wm = ((x * torch.as_tensor(W['wall_n'][t], device=x.device, dtype=x.dtype).unsqueeze(1)).sum(-1) - torch.as_tensor(W['wall_d'][t], device=x.device, dtype=x.dtype).unsqueeze(1) - env.collision.radii).amin(1).cpu().numpy()
    adm = wm >= 0
    print(f'\n**每条路径 64 个随机候选（5° 锥内），基础规则各走一遍**（{len(t)} 个候选；其中起始时就在墙内的占 {np.mean(~adm) * 100:.1f}%）\n\n| | 全部候选 | 起始时不在墙内的候选 |\n|---|---|---|')
    for lab, f in (('X 下能走完', X), ('Y 下能走完', Y), ('X∧Y 下能走完', XY), ('三个组合下都能走完', X & Y & XY), ('X 和 Y 各自能走完，X∧Y 不能', X & Y & ~XY), ('其余', ~(X & Y))):
        print(f'| {lab} | {f.mean() * 100:.1f}% | {f[adm].mean() * 100:.1f}% |')
    per = lambda f: np.mean([f[t == i].any() for i in np.unique(t)]) * 100
    print(f'\n至少有一个好起点的路径比例：X {per(X):.1f}%，Y {per(Y):.1f}%，X∧Y {per(XY):.1f}%。"各自能、合起来不能"的候选里，X∧Y 下首先违反的约束见下一版报告。\n')


if __name__ == '__main__':
    for p in (sys.argv[1:] or ['1a', '1b', '3']):
        {'1a': e1a, '1b': e1b, '3': e3}[p]()
