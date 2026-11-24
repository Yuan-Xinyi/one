"""Tables of the overnight campaign of 11-25, from whatever has finished (python paper_rss/night_report.py > tables):
robots, baselines without learning, interface controls, transfer against training time, descriptions, dynamics,
soft-minimum temperature.  Plain numpy; run from Yuan/Qling.
"""
import glob, os, re, sys, numpy as np
sys.path.insert(0, 'paper_rss')
from bd_data import load as load_tr, FAMS

S, JL, LEFT, TO = 1, 2, 3, 0
GROUPS = [('ref_gpm', 'GPM'), ('ref_gpm_margin', 'GPM + 限位项（权重 0.3）'), ('ref_layer', 'GPM + 关节限位修正层'), ('rbe2e_{R}_{D}_gen3_tol20', '端到端（通才，20 mm）'),
          ('rbatacom_{R}_{D}_gen3', 'ATACOM（通才）'), ('rb_{R}_{D}_gen3', '本文（通才）'), ('rb_{R}_{D}_gen3+layer', '本文（通才）+ 关节限位修正层，不重训'), ('rblayer_{R}_{D}_gen3', '本文（通才），在修正层后训练'), ('rb_{R}_{D}_brush_line', '本文（刷–直线专家）'), ('rb_{R}_{D}_pen_plane', '本文（笔–平面专家）'),
          ('rb_{R}_{D}_pen_line', '本文（笔–直线专家）'), ('rb_{R}_{D}_brush_plane', '本文（刷–平面专家）'), ('rb_{R}_{D}_face_plane', '本文（板–平面专家）')]
XG = {'rbe2e_{R}_{D}_gen3_tol20': 'e2e_{D}_gen3_tol20', 'rbatacom_{R}_{D}_gen3': 'atacom_{D}_gen3', 'rb_{R}_{D}_gen3': 'tr_{D}_gen3', 'rb_{R}_{D}_gen3+layer': 'tr_{D}_gen3+layer', 'rb_{R}_{D}_brush_line': 'tr_{D}_brush_line', 'rb_{R}_{D}_pen_plane': 'tr_{D}_pen_plane'}
P = print


def robot_records(R, D):
    """rec[group] = list over seeds of {family: outcome array}; solv[family]."""
    rec = {}
    for f in sorted(glob.glob(f'compose/runs/robots/{R}/{D}/*.npz')):
        n = os.path.basename(f)[:-4]; z = np.load(f); rec.setdefault(re.sub(r'_s\d(?=$|\+)', '', n), []).append({fam: z[f'{fam}/outcome'] for fam in FAMS})
    if R == 'xarm7':
        for f in sorted(glob.glob(f'compose/runs/failure/{D}/*.npz')):
            n = os.path.basename(f)[:-4]
            if n.startswith('ref_'): continue
            z = np.load(f); rec.setdefault(re.sub(r'_s\d(?=$|\+)', '', n), []).append({fam: z[f'{fam}/outcome'] for fam in FAMS})
        solv = load_tr(D)[1]
    else:
        solv = {fam: np.any(np.stack([r[fam] == S for g, rs in rec.items() if 'tol20' not in g for r in rs]), 0) for fam in FAMS} if rec else {}
    return rec, solv


def summary():
    P('## 0 三台机器人一览（八个族合计；每格：可解任务上的完成率 / 全部任务上的完成率，多个种子取均值）\n')
    for D in ('std', 'hard'):
        data = {R: robot_records(R, D) for R in ('xarm7', 'cobotta', 'luna')}
        P(f'**{"标准" if D == "std" else "困难"}级别**\n'); P('| 控制器 | xArm7 | Cobotta | Luna |'); P('|---|---|---|---|')
        for g, name in GROUPS[:8]:
            cells = []
            for R, (rec, solv) in data.items():
                key = (XG.get(g, g) if R == 'xarm7' else g).format(R=R, D=D)
                if key not in rec: cells.append('未完成'); continue
                a = np.mean([np.mean(np.concatenate([r[f][solv[f]] for f in FAMS]) == S) for r in rec[key]]); b = np.mean([np.mean(np.concatenate([r[f] for f in FAMS]) == S) for r in rec[key]])
                cells.append(f'{a:.3f} / {b:.3f}' + ('' if len(rec[key]) in (1, 3) else f'（{len(rec[key])} 个种子）'))
            P(f'| {name} | ' + ' | '.join(cells) + ' |')
        P('')


def robots():
    P('## 1 三台机器人\n'); P('每格：八个族可解任务上的比例；"完成"为各种子均值 ± 标准差；"全部任务"不筛可解；"最差族"为八个族里完成率最低的一个。可解任务 = 该机器人上任一控制器（不含 20 mm 容差的端到端）完成过的任务。\n')
    for R, lab in (('xarm7', 'xArm7（7 关节）'), ('cobotta', 'Cobotta（6 关节）'), ('luna', 'Luna（13 关节）')):
        for D in ('std', 'hard'):
            rec, solv = robot_records(R, D)
            if not rec: continue
            P(f'**{lab}，{"标准" if D == "std" else "困难"}级别**（可解任务占 {np.mean(np.concatenate([solv[f] for f in FAMS])):.3f}）\n')
            P('| 控制器 | 种子 | 完成 | 撞限位 | 离开约束 | 超时 | 全部任务 | 最差族 |'); P('|---|---|---|---|---|---|---|---|')
            for g, name in GROUPS:
                key = (XG.get(g, g) if R == 'xarm7' else g).format(R=R, D=D)
                if key not in rec: continue
                o = [np.concatenate([r[f][solv[f]] for f in FAMS]) for r in rec[key]]; v = np.array([np.mean(x == S) for x in o]); oo = np.concatenate(o)
                raw = np.mean([np.mean(np.concatenate([r[f] for f in FAMS]) == S) for r in rec[key]]); worst = min(np.mean([np.mean(r[f][solv[f]] == S) for r in rec[key]]) for f in FAMS)
                P(f'| {name} | {len(o)} | {v.mean():.3f} ± {v.std():.3f} | {np.mean(oo == JL):.3f} | {np.mean(oo == LEFT):.3f} | {np.mean(oo == TO):.3f} | {raw:.3f} | {worst:.3f} |')
            P('')


def gpm_margin():
    P('## 2 GPM 限位项的调参（xArm7，可解任务，八个族合计）\n'); P('| 权重 k | 温度 τ | 标准 | 困难 |'); P('|---|---|---|---|')
    z = {D: np.load(f'compose/runs/failure/gpm_margin_{D}.npz') for D in ('std', 'hard') if os.path.exists(f'compose/runs/failure/gpm_margin_{D}.npz')}; solv = {D: load_tr(D)[1] for D in z}
    for k in (0.1, 0.3, 1.0, 3.0):
        for tau in (0.03, 0.1, 0.3):
            P(f'| {k} | {tau} | ' + ' | '.join(f"{np.mean(np.concatenate([z[D][f'{k}_{tau}/{f}'][solv[D][f]] for f in FAMS])):.3f}" if D in z else '-' for D in ('std', 'hard')) + ' |')
    P('')


def interface():
    P('## 3 接口与学习（xArm7，可解任务）\n'); P('| 控制器 | 标准 | 困难 |'); P('|---|---|---|')
    rows = {}
    for D in ('std', 'hard'):
        runs, solv = load_tr(D); pool = lambda a: np.mean(np.concatenate([a[f][solv[f]] for f in FAMS]))
        if os.path.exists(f'compose/runs/failure/interface_{D}.npz'):
            z = np.load(f'compose/runs/failure/interface_{D}.npz')
            for lab, names in (('每步随机方向，经投影', ['random']), ('未训练的策略，经投影', [f'untrained_s{s}' for s in range(3)])):
                v = [np.mean(np.concatenate([z[f'{n}/{f}/outcome'][solv[f]] for f in FAMS]) == 1) for n in names]; rows.setdefault(lab, {})[D] = f'{np.mean(v):.3f} ± {np.std(v):.3f}'
        v = [pool(np.load(f)) for f in sorted(glob.glob(f'compose/runs/night/{D}/rawpg_{D}_gen3_s*.npz'))]
        if v: rows.setdefault('本文通才，观测里换成未投影的进度梯度', {})[D] = f'{np.mean(v):.3f} ± {np.std(v):.3f}（{len(v)} 个种子）'
        v = [pool(runs[n]) for n in runs if re.sub(r'_s\d$', '', n) == f'tr_{D}_gen3']; rows.setdefault('本文通才', {})[D] = f'{np.mean(v):.3f} ± {np.std(v):.3f}'
        rows.setdefault('GPM', {})[D] = f"{pool(runs['ref_gpm']):.3f}"
    for lab, r in rows.items(): P(f'| {lab} | {r.get("std", "-")} | {r.get("hard", "-")} |')
    P('')


def snapshots():
    P('## 4 训练越久，反向迁移越差（xArm7 笔–平面专家，训练中途的策略，可解任务）\n')
    for D in ('std', 'hard'):
        files = sorted(glob.glob(f'compose/runs/failure/snap/snap_{D}_pen_plane_s*_*.npz'))
        if not files: continue
        solv = load_tr(D)[1]; tab = {}
        for f in files:
            m = re.match(r'snap_\w+_pen_plane_s(\d)_(\d+)', os.path.basename(f)); z = np.load(f)
            tab.setdefault(int(m.group(2)), []).append([z[fam][solv[fam]].mean() for fam in ('pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line')])
        P(f'**{"标准" if D == "std" else "困难"}级别**\n'); P('| 训练步数 | 种子 | 笔–平面（自己） | 笔–直线 | 刷–平面 | 板–平面 | 刷–直线 |'); P('|---|---|---|---|---|---|---|')
        steps = sorted(tab); keep = steps if len(steps) <= 14 else steps[::max(1, len(steps) // 14)] + [steps[-1]]
        for s in sorted(set(keep)):
            a = np.array(tab[s]); P(f'| {s / 1e6:.0f}×10⁶ | {len(a)} | ' + ' | '.join(f'{a[:, j].mean():.3f}' for j in range(5)) + ' |')
        P('')


def dynamics():
    P('## 6 动力学（xArm7）\n')
    for D in ('std', 'hard'):
        p = f'compose/runs/failure/accel_{D}.npz'
        if not os.path.exists(p): continue
        z = np.load(p); runs, solv = load_tr(D); pool = lambda a: np.mean(np.concatenate([a[f][solv[f]] for f in FAMS]))
        P(f'**关节加速度上限下的执行，{"标准" if D == "std" else "困难"}级别**（每个任务从静止起步，策略不重训；可解任务上的完成率）\n'); P('| 控制器 | 无上限 | 20 rad/s² | 10 rad/s² | 5 rad/s² |'); P('|---|---|---|---|---|')
        for lab, names, base in (('GPM', ['ref_gpm'], ['ref_gpm']), ('本文通才（三个种子）', [f'tr_{D}_gen3_s{s}' for s in range(3)], [f'tr_{D}_gen3_s{s}' for s in range(3)]), ('ATACOM 通才（种子 0）', [f'atacom_{D}_gen3_s0'], [f'atacom_{D}_gen3_s0'])):
            if not all(f'{n}/20.0/pen_plane' in z.files for n in names): continue
            cells = [f'{np.mean([pool(runs[n]) for n in base]):.3f}'] + [f"{np.mean([pool({f: z[f'{n}/{a}/{f}'] for f in FAMS}) for n in names]):.3f}" for a in ('20.0', '10.0', '5.0')]
            P(f'| {lab} | ' + ' | '.join(cells) + ' |')
        P('')
    for f in sorted(glob.glob('compose/runs/failure/dync_*.npz')):
        z = np.load(f); names = sorted({k.split('/')[0] for k in z.files})
        P(f'**闭环动力学仿真 `{os.path.basename(f)}`**（MuJoCo 力矩控制 xArm7，每族 256 个任务，八个族合计；残差按实测关节角计算）\n')
        P('| 控制器 | 方式 | 完成 | 撞限位 | 离开约束 | 超时 | 完成任务的最大残差中位 / 95% [mm] | 力矩饱和的伺服步 |'); P('|---|---|---|---|---|---|---|---|')
        for n in names:
            for mode, lab in (('kinematic', '运动学'), ('dynamic', '动力学'), ('contact', '动力学 + 接触载荷')):
                fams = [fam for fam in FAMS if f'{n}/{mode}/{fam}/outcome' in z.files]
                if not fams: continue
                o = np.concatenate([z[f'{n}/{mode}/{fam}/outcome'] for fam in fams]); r = np.concatenate([z[f'{n}/{mode}/{fam}/resid_max'] for fam in fams]); s = np.concatenate([z[f'{n}/{mode}/{fam}/sat'] for fam in fams])
                P(f'| {n} | {lab}（{len(fams)} 族） | {np.mean(o == S):.3f} | {np.mean(o == JL):.3f} | {np.mean(o == LEFT):.3f} | {np.mean(o == TO):.3f} | {np.median(r[o == S]):.2f} / {np.percentile(r[o == S], 95):.2f} | {s.mean():.3f} |')
        P('')

    for f in sorted(glob.glob('compose/runs/failure/dynsurf_*.npz')):
        z = np.load(f); names = sorted({k.split('/')[0] for k in z.files})
        P(f'**真实接触 `{os.path.basename(f)}`**（笔–平面，256 个任务；平面是仿真里的刚性表面，笔尖是弹簧球，名义法向力 10 N，摩擦系数 0.5）\n')
        P('| 控制器 | 方式 | 完成 | 撞限位 | 离开约束 | 超时 | 完成任务的最大残差中位 / 95% [mm] | 法向力均值 [N] | 一次任务内的法向力波动 [N] |'); P('|---|---|---|---|---|---|---|---|---|')
        for n in names:
            for mode, lab in (('kinematic', '运动学'), ('surface', '动力学 + 真实接触')):
                k = f'{n}/{mode}/pen_plane/'
                if k + 'outcome' not in z.files: continue
                o = z[k + 'outcome']; r = z[k + 'resid_max']; ok = o == S
                P(f'| {n} | {lab} | {np.mean(ok):.3f} | {np.mean(o == JL):.3f} | {np.mean(o == LEFT):.3f} | {np.mean(o == TO):.3f} | {np.median(r[ok]):.2f} / {np.percentile(r[ok], 95):.2f} | '
                  + (f"{np.median(z[k + 'force_mean'][ok]):.1f} | {np.median(z[k + 'force_std'][ok]):.1f} |" if mode == 'surface' else '- | - |'))
        P('')


def tau():
    files = sorted(glob.glob('compose/runs/h3_tau_n1024/*.npz'))
    if not files: return
    P('## 7 soft-min 温度（不等式通才，种子 1，已知可解任务）\n'); ref = {os.path.basename(f)[:-4]: np.load(f) for f in glob.glob('compose/runs/h3/*.npz')}
    fams = [k for k in ref['soft_s1'].files if '/' not in k]; solv = {f: np.any(np.stack([r[f].astype(bool) for r in ref.values() if f in r.files]), 0) for f in fams}

    def group(f):
        parts = f.split('_')[2:]
        return 'D' if any(p in ('roll', 'dyn', 'ball') for p in parts) else ('A' if len(parts) <= 1 else 'C')
    P('| τ | 训练族（0–1 个通道） | 3–4 个通道 | 未见类型 |'); P('|---|---|---|---|')
    for lab, z in [('0.05（论文）', ref['soft_s1'])] + [(os.path.basename(f)[4:-7], np.load(f)) for f in files]:
        P(f'| {lab} | ' + ' | '.join(f"{np.mean([z[f].astype(bool)[solv[f]].mean() for f in fams if group(f) == g and f in z.files]):.3f}" for g in 'ACD') + ' |')
    P('')


if __name__ == '__main__':
    for fn in (summary, robots, gpm_margin, interface, snapshots, dynamics, tau):
        try:
            fn()
        except Exception as e:          # a section whose data are not there yet
            P(f'（{fn.__name__} 未完成：{type(e).__name__} {e}）\n')
