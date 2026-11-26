"""Radial table of legal configurations: the table of augment/plane.py on a line instead of the whole plane (third version of
the table pipeline; built once per tool, plane height, cone and level).

Why a line is enough.  A rotation about the base axis maps the arm, the horizontal task plane, the cone about the plane normal
and every collision pair onto themselves, and joint 1 of the xArm7 has the full turn (-pi .. pi).  A legal configuration at the
point (r, 0) with joint 1 shifted by theta is therefore a legal configuration at (r cos theta, r sin theta), and the reverse.
The plane tables confirm it: per class, the cells with a legal configuration form a ring; only the two or three radial bins at
the ring's edges are mixed (see reports/augment_overnight_1127_zh.md).  The same holds for the plate tool at C1-C3 (the rows
are rotated with the tool).  It does not hold for C4 (the heading is fixed in the world; augment/polar.py) and not for a tilted
plane.  It says nothing about which configuration the path controller reaches: the sheets of augment/sheets.py stay on the plane.

Bins of width HR along r; for the centre of every bin, at the point (r, 0): the same sampling as a cell of augment/plane.py
(N_DIR tool-axis directions x K_NN nearest entries of the configuration table, projection cap CAP), per class the count and up
to M legal configurations, then the continuation pass between neighbouring bins until nothing changes.  Third pass: from the
stored configurations of the first and of the last bin of every class, the path controller itself is run along the line, inward
and outward, as far as it gets; the bins it crosses receive its configurations (a class is then present in a bin when sampling,
continuation or the controller found a legal configuration there).  Near the base the legal configurations are too rare for the
sampling (a known feasible development path at 0.088 m from the axis, none found by 16,384 projections there), and the
controller is the thing the paths are run with.
    python -m augment.radial <cone> [tool] [level]          # -> augment/runs/radial_<tool>[_<level>]_c<cone>.npz
    load(cone, tool, level) -> Radial;  Radial.classes(P, grow) -> (classes present in every bin the path visits, per-bin table);
    starts(fast, rd, p0, cone, classes) -> stored configurations of the bin of p0, rotated to p0 and projected onto it
"""
import multiprocessing as mp, os, sys, time
import numpy as np
from . import scene as SC, plane as PL, fast as F

OUT = PL.OUT; HR = 0.01; R1 = SC.R_TABLE          # bin width [m]; the table ends at R1 (beyond the area of the sheets' grid)
GROW = 2          # tolerance of the return rule [bins]: on the development sets no known feasible request is returned with 1 bin (16 of 10,000 with 0); 2 keeps one bin of reserve
WALK = os.environ.get('AUG_WALK', '1') == '1'          # 0: the table as the sampling and the continuation pass left it (ablation)


SEED = int(os.environ.get('AUG_SEED', '0'))          # seed of the build; a seed other than 0 has its own files (seed repetitions)


def fname(cone, tool='marker', level=None):
    return f"{OUT}/radial_{tool}{'' if level is None else '_' + level}_c{cone:g}{'' if SEED == 0 else f'_s{SEED}'}{F.VTAG}.npz"


def rot(q, th):
    """Configurations (k,7) rotated about the base axis by th [rad]: joint 1 shifted and wrapped into its range."""
    q = np.array(q, dtype=np.float64, copy=True); q[..., 0] = (q[..., 0] + th + np.pi) % (2 * np.pi) - np.pi; return q


def build(cone, proc=16, seed=None, tool='marker', level=None, walk=True, out=None):
    seed = SEED if seed is None else seed
    r = np.arange(HR / 2, R1, HR); n = len(r); P = np.stack([r, np.zeros(n), np.full(n, SC.PLANE_Z)], 1); t0 = time.time()
    pool = mp.get_context('spawn').Pool(proc, initializer=PL._init, initargs=(tool, level)); pool.map(abs, range(4 * proc)); t_load = time.time() - t0; t0 = time.time()
    cnt = np.zeros((n, 4), int); ent = np.full((n, 4, PL.M, 7), np.nan)
    for k, c, e in pool.imap_unordered(PL._cell, [(k, P[k], cone, seed) for k in range(n)], chunksize=1):
        cnt[k] = c; ent[k] = e
    t1 = time.time(); rounds = 0; carried = np.zeros((n, 4), bool)
    while True:          # continuation along the line: classes present in a neighbouring bin and absent here
        has = cnt > 0; jobs = []
        for k in range(n):
            need = [a for a in range(4) if not has[k, a]]; qn = [ent[k + d, a] for d in (-1, 1) if 0 <= k + d < n for a in need if has[k + d, a]]
            if qn:
                qn = np.concatenate(qn); jobs.append((k, P[k], cone, qn[np.isfinite(qn[:, 0])]))
        new = 0
        for k, c, e in pool.imap_unordered(PL._carry, jobs, chunksize=1):
            for a in range(4):
                if c[a] and cnt[k, a] == 0:
                    cnt[k, a] = c[a]; ent[k, a] = e[a]; carried[k, a] = True; new += 1
        rounds += 1
        if new == 0 or rounds >= 200:
            break
    pool.close(); t2 = time.time(); f = out or fname(cone, tool, level); walked = np.zeros((n, 4), bool)
    if walk:          # third pass: from the stored configurations of the first and the last bin of every class, the path controller itself along the line, inward and outward, as far as it gets
        fa = F.Fast(tool, level); has0 = cnt > 0
        for a in range(4):
            ks = np.nonzero(has0[:, a])[0]
            for k0, d in ((ks[0], -1), (ks[-1], 1)) if len(ks) else ():
                k1 = 0 if d < 0 else n - 1; m = abs(k1 - k0)
                if m == 0:
                    continue
                S = np.arange(0.0, m * HR + 1e-9, 0.002); Pw = np.stack([r[k0] + d * S, np.zeros(len(S)), np.full(len(S), SC.PLANE_Z)], 1)
                for q0 in ent[k0, a][np.isfinite(ent[k0, a][:, 0])]:
                    t, so, qo, st = fa.rollout(S, Pw, cone, q0.astype(np.float64))
                    for j in range(1, m + 1):
                        if j * HR > so[-1] + 1e-9:
                            break
                        kk = k0 + d * j; qn = qo[min(int(np.searchsorted(so, j * HR)), len(so) - 1)]; qq, ok = fa.project(qn[None], P[kk], fa.pack(qn)['z'][None], cone, max_iters=PL.CAP)
                        if ok[0]:
                            c = int(PL.cls_of(qq[0])); e = ent[kk, c]; free = np.nonzero(~np.isfinite(e[:, 0]))[0]
                            if len(free) and (cnt[kk, c] == 0 or walked[kk, c]):
                                ent[kk, c, free[0]] = qq[0]; walked[kk, c] = True; cnt[kk, c] += 1
    t3 = time.time()
    np.savez_compressed(f, r=r, hr=HR, cone=cone, cnt=cnt, ent=ent.astype(np.float32), carried=carried, walked=walked, t_sample=t1 - t0, t_carry=t2 - t1, t_walk=t3 - t2, t_load=t_load, proc=proc, seed=seed)
    rng = [(float(r[np.nonzero(cnt[:, a] > 0)[0][0]] - HR / 2), float(r[np.nonzero(cnt[:, a] > 0)[0][-1]] + HR / 2)) if (cnt[:, a] > 0).any() else None for a in range(4)]
    print(f'radial table {tool} {level or ""} cone {cone:g} deg: {n} bins of {1e3 * HR:g} mm; sampling {t1 - t0:.1f} s, continuation {t2 - t1:.1f} s ({rounds} rounds, {int(carried.sum())} bin-classes added) with {proc} processes, controller along the line {t3 - t2:.2f} s in one process ({int(walked.sum())} bin-classes added) '
          f'(start of the processes {t_load:.1f} s, not counted); bins with a legal configuration {int((cnt > 0).any(1).sum())}; per class from-to [m] {[None if x is None else (round(x[0], 2), round(x[1], 2)) for x in rng]}; '
          f'holes inside a class range {[int((~(cnt[:, a] > 0))[np.nonzero(cnt[:, a] > 0)[0][0]:np.nonzero(cnt[:, a] > 0)[0][-1] + 1].sum()) if (cnt[:, a] > 0).any() else 0 for a in range(4)]}', flush=True)
    return f


class Radial:
    def __init__(self, cone, tool='marker', level=None):
        z = np.load(fname(cone, tool, level)); self.has = z['cnt'] > 0; self.ent = z['ent']; self.nr = len(self.has); self.t_build = float(z['t_sample']) + float(z['t_carry']); self.proc = int(z['proc'])
        if not WALK and 'walked' in z:          # ablation: without the third pass of the build
            self.has = self.has & ~z['walked']
        self._g = {0: self.has}

    def bins(self, P):
        return np.minimum((np.hypot(P[:, 0], P[:, 1]) / HR).astype(int), self.nr - 1)

    @staticmethod
    def inside(P):
        """The path lies in the area of the sheets' grid (the area of the plane tables)."""
        return bool(((P[:, 0] >= PL.X0) & (P[:, 0] < PL.X1) & (P[:, 1] >= PL.Y0) & (P[:, 1] < PL.Y1)).all())

    def grown(self, g):
        """The table with a class counted as present in a bin when it is present within g bins of it."""
        if g not in self._g:
            h = self.has.copy()
            for d in range(1, g + 1):
                h[d:] |= self.has[:-d]; h[:-d] |= self.has[d:]
            self._g[g] = h
        return self._g[g]

    def classes(self, P, grow=0):
        u = np.unique(self.bins(P)); hv = self.grown(grow)[u]; return hv.all(0), hv


def starts(fast, rd, p0, cone, classes, cap=50, rule='q4', margin=None):
    """Start configurations at p0 from the radial table, classes in the given order; inside a class by the rule ('q4': smallest
    joint 4 first, 'margin': largest start margin first (margin = the function), 'table': stored order)."""
    k = int(rd.bins(p0[None])[0]); th = float(np.arctan2(p0[1], p0[0])); out = []
    for a in classes:
        e = rd.ent[k, a]; e = e[np.isfinite(e[:, 0])]
        if len(e) == 0:          # the class is present within one bin: take the neighbours' stored configurations
            e = np.concatenate([rd.ent[k + d, a] for d in (-1, 1) if 0 <= k + d < rd.nr]); e = e[np.isfinite(e[:, 0])]
        if len(e) == 0:
            continue
        e = rot(e, th); z = np.stack([fast.pack(x)['z'] for x in e]); q, ok = fast.project(e, p0, z, cone, max_iters=cap); q = q[ok]; q = q[PL.cls_of(q) == a] if len(q) else q
        if len(q) == 0:
            continue
        if rule == 'q4':
            q = q[np.argsort(q[:, 3])]
        elif rule == 'margin':
            q = q[np.argsort([-margin(fast, x, cone) for x in q])]
        out.append(q)
    return np.concatenate(out) if out else np.zeros((0, 7))


_C = {}


def load(cone, tool='marker', level=None):
    if (cone, tool, level) not in _C:
        _C[(cone, tool, level)] = Radial(cone, tool, level)
    return _C[(cone, tool, level)]


if __name__ == '__main__':          # python -m augment.radial <cone> [tool] [level]
    build(float(sys.argv[1]), tool=sys.argv[2] if len(sys.argv) > 2 else 'marker', level=sys.argv[3] if len(sys.argv) > 3 else None)
