"""Development choice: how many iterations does a start projection need?  A seed that has not converged runs to the cap, and a
request without a solution pays for 1024 such projections.  The 432 E0 requests through the lean pipeline with the cap at
300 (the reference), 100, 50, 30 and 20: requests solved, attempts, time of the solved and of the unsolved requests.
    python -m augment.ik_cap          # -> augment/runs/e0/ik_cap.md
"""
import os, time
import numpy as np
from . import task as T, fast as F, fastpipe as FP, fastver as FV

OUT = os.path.join(os.path.dirname(__file__), 'runs', 'e0')


def main():
    rq = T.e0_requests(); f = F.Fast(); fv = FV.FastVer(); FP.solve(f, rq[0], verifier=fv); rows = []; ref = None
    for cap in (300, 100, 50, 30, 20):
        t0 = time.time(); res = [FP.solve(f, r, verifier=fv, ik_iters=cap) for r in rq]; wall = time.time() - t0
        ok = np.array([o['valid'] for o in res]); att = np.array([o['attempts'] for o in res]); cand = np.array([o['candidates'] for o in res]); t = np.array([o['t_total'] for o in res]); tp = np.array([o['t_project'] for o in res])
        ref = ok if ref is None else ref
        rows.append(f"| {cap} | {ok.sum()} | {(ok & ~ref).sum()} / {(ref & ~ok).sum()} | {np.median(cand[~ok]):.0f} | {1e3 * np.median(t[ok]):.1f} / {1e3 * t[ok].max():.0f} | {1e3 * np.median(t[~ok]):.0f} / {1e3 * t[~ok].max():.0f} | {100 * tp.sum() / t.sum():.0f}% | {wall:.1f} |")
        print(rows[-1], flush=True)
    open(f'{OUT}/ik_cap.md', 'w').write('| 首点投影的迭代上限 | 有解的请求 | 比上限 300 多解出 / 少解出 | 没有解的请求的候选数（中位数） | 有解的请求耗时：中位数 / 最大 (ms) | 没有解的请求耗时：中位数 / 最大 (ms) | 投影占总时间 | 432 个请求合计 (s) |\n|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
