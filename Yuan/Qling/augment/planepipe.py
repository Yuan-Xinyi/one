"""Single-request pipeline that reads the start from the plane table (augment/plane.py) instead of sampling and trying:
  1. the cells the path visits -> the classes of configurations present in every one of them;
     none, even with one cell of tolerance: the request is returned as "no start class" without a trial;
  2. the table's stored configurations of such a class at the first path point are carried onto that point (a short projection
     with their own tool axis), ordered by a fixed rule;
     with sheets=True the starts of augment/sheets.py come first: the configuration, in the first cell, of the sheets that
     reach every cell of the path, the sheet with the largest smallest margin along the path first;
  3. the first k_max of them are run by the same stepper as augment/fastpipe.py, a complete path goes to the verifier.
    solve(fast, req, k_max=1, ...) -> dict(valid, verdict, attempts, starts, path, t_lookup, t_start, t_trial, t_verify, t_total)
ret: the rule for returning a request without a trial.  'class': no class is present in every visited cell (first version).
'point': some visited cell has no legal configuration of any class, with one cell of tolerance; a path without a class in every
cell is then attempted from the sheet (or class) that reaches the largest share of its cells, and the sheets are ordered with
jump=True (augment/sheets.py).
verdict: 'valid' | 'no start class' (no trial made) | 'no start' (class present, no stored configuration reached the first point)
| 'failed' (k_max trials made).  A path that leaves the area of the table is handed to the sequential pipeline of
augment/fastpipe.py (field outside=True).  The table is general preprocessing (per tool, plane and cone); its build time is
reported apart.
table: 'plane' (the tables of augment/plane.py over the whole plane) or 'radial' (third version: the radial table of
augment/radial.py for the return rule and the class starts, and the sheets whose anchors were sampled without the plane table);
default from the environment variable AUG_TABLE.
Switches for the ablations (augment/e4.py): jump (order the sheets by the change of configuration around the path, default with
ret='point'), sheet_src (another sheets file), noreturn (no request is returned without a trial), grow (tolerance of the return
rule in cells or bins); stepper options (ascent=False: no margin rule, layer=False: no correction layer) pass through **par.
"""
import time
import numpy as np
import os
from . import scene as SC, verify as V, plane as PL, fastpipe as FP, sheets as SH, radial as RD

TABLE = os.environ.get('AUG_TABLE', 'plane')          # 'plane': the tables of augment/plane.py (first and second version); 'radial': the radial table of augment/radial.py (third version)

ORDER = (3, 1, 2, 0)          # classes with joint 6 positive first (class = 2 * [q2 > 0] + [q6 > 0])
LO, UP = np.asarray(SC.LMT_LO, float), np.asarray(SC.LMT_UP, float); MID, HALF = (LO + UP) / 2, (UP - LO) / 2


def margin(fast, q, cone):
    th = np.radians(cone); pk = fast.pack(q); return min((th - pk['ang']) / th, pk['clear'] / 0.05, float(((1 - np.abs((q - MID) / HALF)) / 0.10).min()))


def starts(fast, pl, p0, cone, classes, cap=50, rule='q4'):
    """Start configurations at p0 from the table, classes in the given order; inside a class by the rule ('q4': smallest joint 4
    first, 'margin': largest start margin first, 'table': stored order)."""
    i, j, _ = pl.cells(p0[None]); i, j = int(i[0]), int(j[0]); out = []
    for a in classes:
        e = pl.ent[i, j, a]; e = e[np.isfinite(e[:, 0])]
        if len(e) == 0:          # the class is present within one cell: take the neighbours' stored configurations
            nb = [pl.ent[i + di, j + dj, a] for di in (-1, 0, 1) for dj in (-1, 0, 1) if 0 <= i + di < pl.nx and 0 <= j + dj < pl.ny]; e = np.concatenate(nb); e = e[np.isfinite(e[:, 0])]
        if len(e) == 0:
            continue
        e = e.astype(np.float64); z = np.stack([fast.pack(x)['z'] for x in e]); q, ok = fast.project(e, p0, z, cone, max_iters=cap); q = q[ok]; q = q[PL.cls_of(q) == a] if len(q) else q
        if len(q) == 0:
            continue
        if rule == 'q4':
            q = q[np.argsort(q[:, 3])]
        elif rule == 'margin':
            q = q[np.argsort([-margin(fast, x, cone) for x in q])]
        out.append(q)
    return np.concatenate(out) if out else np.zeros((0, 7))


def solve(fast, req, k_max=1, h=PL.H, grow=None, rule='q4', sheets=False, ret='class', verify=True, tol_pos=0.003, verifier=None, table=None, jump=None, sheet_src=None, noreturn=False, **par):
    tool = getattr(req, 'tool', 'marker'); level = getattr(req, 'level', None) if tool != 'marker' else None; dr = req.dir if level == 'C4' else None          # a request with a constraint level (augment/plate.py): its own table and sheets
    rad = (TABLE if table is None else table) == 'radial'; src = 'radial' if rad else 'plane'; grow = (RD.GROW if rad else 1) if grow is None else grow          # tolerance of the return rule: one cell of the plane table, RD.GROW bins of the radial table
    t0 = time.perf_counter(); S = req.sample(); P = req.at(S)[0]; pl = RD.load(req.cone, tool, level) if rad else PL.load(req.cone, h, tool, level); out = dict(valid=False, verdict='failed', attempts=0, starts=0, path=None, complete_invalid=0, t_start=0.0, t_trial=0.0, t_verify=0.0)
    inside = pl.inside(P) if rad else bool(pl.cells(P)[2].all()); step = dict(par)
    if not step.pop('ascent', True):
        step['rule'] = 'none'
    if not inside and tool != 'marker':
        out.update(verdict='outside', t_lookup=time.perf_counter() - t0, t_total=time.perf_counter() - t0); return out
    if not inside:
        o = FP.solve(fast, req, verify=verify, tol_pos=tol_pos, verifier=verifier, ik_iters=50, **step); o.update(outside=True, verdict='valid' if o['valid'] else 'failed', starts=o['candidates'], t_lookup=o['t_seed'], t_start=o['t_project']); return o
    com, hv = pl.classes(P, 0)
    if not com.any() and grow:
        com, hv = pl.classes(P, grow)
    out['t_lookup'] = time.perf_counter() - t0
    if not noreturn and ((not com.any()) if ret == 'class' else (not hv.any(1).all())):          # ret='class': no class in every visited cell; ret='point': some visited cell without a legal configuration of any class
        out.update(verdict='no start class', t_total=time.perf_counter() - t0); return out
    share = hv.mean(0)          # share of the visited cells in which each class is present
    ta = time.perf_counter(); q0 = np.zeros((0, 7)); out['sheets'] = 0
    if sheets:          # the sheets that reach every cell of the path, largest smallest margin along the path first; their configuration in the first cell is carried onto the first point
        _, _, qs = SH.load(req.cone, tool, level, sheet_src or src).query(P, k=1 if k_max == 1 else 64, partial=ret == 'point', jump=(ret == 'point') if jump is None else jump); out['sheets'] = len(qs)
        if len(qs) > 1:          # further attempts: only sheets whose start differs from the ones already taken (0.1 rad in some joint)
            keep = [0]
            for a in range(1, len(qs)):
                if len(keep) < k_max and np.abs(qs[keep] - qs[a]).max(1).min() > 0.1:
                    keep.append(a)
            qs = qs[keep]
        if len(qs):
            z = np.stack([fast.pack(x)['z'] for x in qs]); q, ok = fast.project(qs, P[0], z, req.cone, max_iters=50, dir=dr); q0 = q[ok]
    if len(q0) < k_max:
        order = [a for a in ORDER if com[a]] if com.any() else [int(a) for a in np.argsort(-share) if share[a] > 0]
        q0 = np.concatenate([q0, RD.starts(fast, pl, P[0], req.cone, order, rule=rule, margin=margin) if rad else starts(fast, pl, P[0], req.cone, order, rule=rule)])
    out['t_start'] = time.perf_counter() - ta; out['starts'] = len(q0)
    if len(q0) == 0:
        out.update(verdict='no start', t_total=time.perf_counter() - t0); return out
    for q in q0[:k_max]:
        ta = time.perf_counter(); t, so, qo, st = fast.rollout(S, P, req.cone, q, dir=dr, **step); out['t_trial'] += time.perf_counter() - ta; out['attempts'] += 1
        if t == 0:
            if verify:
                ta = time.perf_counter(); v = (V.verify if verifier is None else verifier.verify)(req, so, qo, tol_pos=tol_pos); out['t_verify'] += time.perf_counter() - ta
            if not verify or v['status'] == 'valid':
                out.update(valid=True, verdict='valid', path=(so, qo), stats=v if verify else None, t_total=time.perf_counter() - t0); return out
            out['complete_invalid'] += 1
    out['t_total'] = time.perf_counter() - t0; return out
