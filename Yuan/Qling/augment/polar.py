"""Table, sheets and pipeline for the level C4 (the face on the plane and the long edge along a direction fixed in the world).

At C4 the legal configurations at a point depend on the point and on the heading, three numbers.  A rotation about the base
axis still maps everything onto itself when the heading is rotated with it, so they depend on two only: the distance r of the
reference corner to the base axis and the heading relative to the radial direction, beta = heading - theta (theta: the polar
angle of the corner).  Table and sheets are built once on the grid (r, beta) in the canonical placement theta = 0 (corner at
(r, 0), long edge along (cos beta, sin beta)), with joint 1 left free (its range is one full turn; a configuration is moved to
the angle theta by adding theta to joint 1).  For a request the limits of joint 1 come back in the query: along the path the
sheet's joint 1 plus theta must stay inside one turn of the range.

Table (as augment/plane.py): per cell and class the count and up to M legal configurations from N_ANG x K_NN projections (seeds:
the nearest entries of the configuration table at N_ANG angles of the ring of radius r, turned to theta = 0), then the
continuation pass between neighbouring cells (beta is periodic) until nothing changes.
Sheets (as augment/sheets.py): from E configurations per class at anchors every A_R x A_B cells, spread breadth-first by the path
controller itself: to the next r along the radial segment, to the next beta along the arc of radius r by one beta step with the
world heading kept (then turned back to theta = 0).
    python -m augment.polar <cone> [proc]          # -> augment/runs/polar_plate_C4_c<cone>.npz
    solve(fast, req, k_max, verifier) -> the same dictionary as augment.planepipe.solve
"""
import multiprocessing as mp, os, sys, time
from collections import deque
import numpy as np
from . import scene as SC, fast as F, fastpipe as FP, plane as PL, verify as V

OUT = PL.OUT; HR = 0.02; R1 = 0.90; NB = 72; DB = 2 * np.pi / NB; N_ANG, K_NN, M, CAP = 8, 128, 16, 50; A_R, A_B, E, NJ = 6, 6, 2, 64
GROW = 2          # tolerance of the return rule [cells in r and in beta]: on the development transforms no known feasible request is returned with 1 cell (1 of 29 with 0); 2 keeps one cell of reserve
ORDER = (3, 1, 2, 0); J1_KEEP = 0.05          # [rad] distance joint 1 keeps from its limits along the path in the sheet test
LO, UP = np.asarray(SC.LMT_LO, float), np.asarray(SC.LMT_UP, float); MID, HALF = (LO + UP) / 2, (UP - LO) / 2
WIDE = (np.concatenate([[-3 * np.pi], LO[1:]]), np.concatenate([[3 * np.pi], UP[1:]])); _S = {}


def fname(cone, tool='plate'):
    return f'{OUT}/polar_{tool}_C4_c{cone:g}{F.VTAG}.npz'


def grid():
    return np.arange(HR / 2, R1, HR), -np.pi + (np.arange(NB) + 0.5) * DB


def bdir(b):
    return np.array([np.cos(b), np.sin(b), 0.0])


def margin(f, q, cone):
    """Start margin without joint 1 (free in the canonical placement)."""
    th = np.radians(cone); pk = f.pack(q); return min((th - pk['ang']) / th, pk['clear'] / 0.05, float(((1 - np.abs((q[1:] - MID[1:]) / HALF[1:])) / 0.10).min()))


def _init(tool):
    _S['f'] = F.Fast(tool, 'C4', lim=WIDE); _S['tool'] = tool; PL.tool_table(tool)


def _cell(job):
    k, r, b, cone, seed = job; f = _S['f']; Tq, tree = PL.tool_table(_S['tool']); p = np.array([r, 0.0, SC.PLANE_Z]); ax = np.asarray(SC.AXIS_T, float); al = 2 * np.pi * np.arange(N_ANG) / N_ANG
    pts = np.stack([r * np.cos(al), r * np.sin(al), np.full(N_ANG, SC.PLANE_Z)], 1); _, ids = tree.query(np.concatenate([pts * FP.POS_SCALE, np.repeat(ax[None], N_ANG, 0)], 1).astype(np.float32), k=K_NN)
    sd = Tq[ids.reshape(-1)].copy(); sd[:, 0] = (sd[:, 0] - np.repeat(al, K_NN) + np.pi) % (2 * np.pi) - np.pi; q, ok = f.project(sd, p, np.repeat(ax[None], len(sd), 0), cone, max_iters=CAP, dir=bdir(b)); q = q[ok]; cnt = np.zeros(4, int); ent = np.full((4, M, 7), np.nan)
    if len(q):
        _, ui = np.unique(np.round(q, 3), axis=0, return_index=True); q = q[np.sort(ui)]; c = PL.cls_of(q)
        for a in range(4):
            qa = q[c == a]; cnt[a] = len(qa); ent[a, :min(M, len(qa))] = qa[:M]
    return k, cnt, ent


def _carry(job):
    k, r, b, cone, qn = job; f = _S['f']; p = np.array([r, 0.0, SC.PLANE_Z]); z = np.stack([f.pack(q)['z'] for q in qn]); q, ok = f.project(qn, p, z, cone, max_iters=CAP, dir=bdir(b)); q = q[ok]; ent = np.full((4, M, 7), np.nan); cnt = np.zeros(4, int)
    if len(q):
        c = PL.cls_of(q)
        for a in range(4):
            qa = q[c == a]; cnt[a] = len(qa); ent[a, :min(M, len(qa))] = qa[:M]
    return k, cnt, ent


def _sheet(job):
    sid, q0, i0, j0, cone = job; f = _S['f']; rs, bs = grid(); nr = len(rs); reached = np.zeros((nr, NB), bool); Q = np.full((nr, NB, 7), np.nan); mg = np.full((nr, NB), -np.inf, np.float32)
    reached[i0, j0] = True; Q[i0, j0] = q0; mg[i0, j0] = margin(f, q0, cone); dq = deque([(i0, j0)]); S = np.linspace(0.0, HR, 11); n_try = 0
    while dq:
        i, j = dq.popleft(); d = bdir(bs[j])
        for di in (1, -1):          # to the next r along the radial segment
            a = i + di
            if 0 <= a < nr and not reached[a, j]:
                P = np.stack([rs[i] + di * S, np.zeros(len(S)), np.full(len(S), SC.PLANE_Z)], 1); t, so, qo, st = f.rollout(S, P, cone, Q[i, j], dir=d); n_try += 1
                if t == 0:
                    reached[a, j] = True; Q[a, j] = qo[-1]; mg[a, j] = margin(f, qo[-1], cone); dq.append((a, j))
        for sg in (1, -1):          # to the next beta: the corner moves on the arc by -sg * DB with the world heading kept, then the whole arm is turned back by sg * DB
            b = (j + sg) % NB
            if not reached[i, b]:
                L = rs[i] * DB; Sa = np.linspace(0.0, L, max(2, int(np.ceil(L / 0.002))) + 1); ang = -sg * Sa / rs[i]; P = np.stack([rs[i] * np.cos(ang), rs[i] * np.sin(ang), np.full(len(Sa), SC.PLANE_Z)], 1)
                t, so, qo, st = f.rollout(Sa, P, cone, Q[i, j], dir=d); n_try += 1
                if t == 0:
                    q = qo[-1].copy(); q[0] += sg * DB; reached[i, b] = True; Q[i, b] = q; mg[i, b] = margin(f, q, cone); dq.append((i, b))
    return sid, reached, Q.astype(np.float32), mg, n_try


def build(cone, proc=16, seed=0, tool='plate'):
    rs, bs = grid(); nr = len(rs); n = nr * NB; t0 = time.time(); pool = mp.get_context('spawn').Pool(proc, initializer=_init, initargs=(tool,)); pool.map(abs, range(4 * proc)); t0 = time.time()
    cnt = np.zeros((n, 4), int); ent = np.full((n, 4, M, 7), np.nan)
    for k, c, e in pool.imap_unordered(_cell, [(k, rs[k // NB], bs[k % NB], cone, seed) for k in range(n)], chunksize=8):
        cnt[k] = c; ent[k] = e
    t1 = time.time(); rounds = 0; carried = np.zeros((n, 4), bool)
    while True:
        has = (cnt > 0).reshape(nr, NB, 4); jobs = []
        for k in range(n):
            i, j = divmod(k, NB); need = [a for a in range(4) if not has[i, j, a]]
            if not need:
                continue
            qn = [ent[(i + di) * NB + (j + dj) % NB, a] for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di or dj) and 0 <= i + di < nr for a in need if has[i + di, (j + dj) % NB, a]]
            if qn:
                qn = np.concatenate(qn); jobs.append((k, rs[i], bs[j], cone, qn[np.isfinite(qn[:, 0])]))
        new = 0
        for k, c, e in pool.imap_unordered(_carry, jobs, chunksize=8):
            for a in range(4):
                if c[a] and cnt[k, a] == 0:
                    cnt[k, a] = c[a]; ent[k, a] = e[a]; carried[k, a] = True; new += 1
        rounds += 1
        if new == 0 or rounds >= 200:
            break
    t2 = time.time(); entg = ent.reshape(nr, NB, 4, M, 7); jobs = []
    for i in range(A_R // 2, nr, A_R):
        for j in range(A_B // 2, NB, A_B):
            for a in range(4):
                e = entg[i, j, a]; e = e[np.isfinite(e[:, 0])][:E]
                for q in e:
                    jobs.append((len(jobs), q.astype(np.float64), i, j, cone))
    ns = len(jobs); reached = np.zeros((ns, nr, NB), bool); Q = np.zeros((ns, nr, NB, 7), np.float32); mg = np.zeros((ns, nr, NB), np.float32); tries = 0
    for sid, r, q, m, nt in pool.imap_unordered(_sheet, jobs, chunksize=2):
        reached[sid] = r; Q[sid] = q; mg[sid] = m; tries += nt
    pool.close(); t3 = time.time()
    np.savez_compressed(fname(cone, tool), cnt=cnt.reshape(nr, NB, 4), ent=entg.astype(np.float32), carried=carried.reshape(nr, NB, 4), reached=reached, Q=Q, margin=mg, cls=np.array([PL.cls_of(j[1]) for j in jobs]), cone=cone, t_sample=t1 - t0, t_carry=t2 - t1, t_sheets=t3 - t2, proc=proc)
    area = reached.reshape(ns, -1).sum(1); hs = (cnt > 0).reshape(nr, NB, 4)
    print(f'polar table {tool} C4 cone {cone:g} deg: {nr} x {NB} = {n} cells ({1e3 * HR:g} mm x {np.degrees(DB):g} deg); sampling {t1 - t0:.1f} s, continuation {t2 - t1:.1f} s ({rounds} rounds, {int(carried.sum())} cell-classes added), '
          f'{ns} sheets {t3 - t2:.1f} s ({tries} short paths) with {proc} processes; cells with a legal configuration {int(hs.any(-1).sum())}, per class {hs.sum((0, 1)).tolist()}; cells reached per sheet: median {int(np.median(area))}, max {int(area.max())}; '
          f'cells reached by some sheet {int(reached.any(0).sum())}', flush=True)


class Polar:
    def __init__(self, cone, tool='plate'):
        z = np.load(fname(cone, tool)); self.has = z['cnt'] > 0; self.ent = z['ent']; self.nr = self.has.shape[0]; R = z['reached']; n = len(R); Q4 = z['Q'].astype(np.float64)
        self.R = R.reshape(n, -1); self.Q = Q4.reshape(n, -1, 7); self.Q1 = np.ascontiguousarray(self.Q[:, :, 0]); self.M = z['margin'].reshape(n, -1); a = self.has.any(-1); g = a.copy()
        for di in range(-GROW, GROW + 1):
            for dj in range(-GROW, GROW + 1):
                sh = np.roll(a, dj, 1); g[max(0, di):self.nr + min(0, di)] |= sh[max(0, -di):self.nr + min(0, -di)]
        self.any_g = g.reshape(-1); self.any0 = a.reshape(-1)
        J = np.zeros(R.shape, np.float32)          # per sheet and cell: the largest change of the configuration to a reached neighbour (r or beta)
        d = np.abs(Q4[:, 1:] - Q4[:, :-1]).max(-1) * (R[:, 1:] & R[:, :-1]); J[:, 1:] = np.maximum(J[:, 1:], d); J[:, :-1] = np.maximum(J[:, :-1], d)
        Qn = np.roll(Q4, -1, 2); Rn = np.roll(R, -1, 2); d = np.abs(Qn - Q4).max(-1) * (R & Rn); J = np.maximum(J, d); J = np.maximum(J, np.roll(d, 1, 2)); self.J = np.nan_to_num(J).reshape(n, -1)

    def cells(self, P, phi):
        """Cell index of every path point, its polar angle (unwrapped along the path) and whether it lies inside the table."""
        r = np.hypot(P[:, 0], P[:, 1]); th = np.unwrap(np.arctan2(P[:, 1], P[:, 0])); b = (phi - th + np.pi) % (2 * np.pi) - np.pi
        return np.minimum((r / HR).astype(int), self.nr - 1) * NB + np.minimum(((b + np.pi) / DB).astype(int), NB - 1), th, r < R1

    def query(self, c, th, k=8, partial=True):
        """Sheets that reach every cell of the path and keep joint 1 inside its range along it, best first (largest smallest
        margin along the path, joint 1 included; the NJ best ordered again by the smallest change of configuration around the path).
        Returns the start configurations at the first path point's angle.  partial: when no sheet does, the sheets reaching the
        first cell, the one reaching the largest share of the path's cells first."""
        u = np.unique(c); Ru = self.R[:, u]; cov = np.nonzero(Ru.all(1))[0]
        if len(cov):
            q1 = self.Q1[np.ix_(cov, c[::4])] + th[None, ::4]; lo, hi = q1.min(1), q1.max(1); kk = np.round(-(lo + hi) / 2 / (2 * np.pi)); lo, hi = lo + 2 * np.pi * kk, hi + 2 * np.pi * kk
            ok = (lo >= -np.pi + J1_KEEP) & (hi <= np.pi - J1_KEEP); cov, kk, lo, hi = cov[ok], kk[ok], lo[ok], hi[ok]
        if len(cov):
            s = np.minimum(self.M[np.ix_(cov, u)].min(1), (1 - np.maximum(-lo, hi) / np.pi) / 0.10); o = np.argsort(-s)[:NJ]; o = o[np.argsort(self.J[np.ix_(cov[o], u)].max(1), kind='stable')][:k]
            q = self.Q[cov[o], c[0]].copy(); q[:, 0] += th[0] + 2 * np.pi * kk[o]; return q
        if not partial:
            return np.zeros((0, 7))
        cand = np.nonzero(self.R[:, c[0]])[0]
        if len(cand) == 0:
            return np.zeros((0, 7))
        share = Ru[cand].mean(1); mm = np.where(Ru[cand], self.M[np.ix_(cand, u)], np.inf).min(1); o = np.lexsort((-mm, -share))[:k]; q = self.Q[cand[o], c[0]].copy(); q[:, 0] = (q[:, 0] + th[0] + np.pi) % (2 * np.pi) - np.pi; return q


_C = {}


def load(cone, tool='plate'):
    if (cone, tool) not in _C:
        _C[(cone, tool)] = Polar(cone, tool)
    return _C[(cone, tool)]


def solve(fast, req, k_max=1, verify=True, tol_pos=0.003, verifier=None, noreturn=False, sheets=True, **par):
    """The table pipeline for a C4 request (fast: the lean core with the level C4 and the real joint limits)."""
    t0 = time.perf_counter(); S = req.sample(); P = req.at(S)[0]; po = load(req.cone, req.tool); dr = req.dir; phi = float(np.arctan2(dr[1], dr[0])); out = dict(valid=False, verdict='failed', attempts=0, starts=0, sheets=0, path=None, complete_invalid=0, t_start=0.0, t_trial=0.0, t_verify=0.0)
    c, th, inside = po.cells(P, phi); u = np.unique(c); out['t_lookup'] = time.perf_counter() - t0
    if not inside.all():
        out.update(verdict='outside', t_total=time.perf_counter() - t0); return out
    if not noreturn and not po.any_g[u].all():          # some visited cell without a legal configuration of any class, within GROW cells
        out.update(verdict='no start class', t_total=time.perf_counter() - t0); return out
    ta = time.perf_counter(); q0 = np.zeros((0, 7))
    if sheets:
        qs = po.query(c, th, k=1 if k_max == 1 else 64); out['sheets'] = len(qs)
        if len(qs) > 1:
            keep = [0]
            for a in range(1, len(qs)):
                if len(keep) < k_max and np.abs(qs[keep] - qs[a]).max(1).min() > 0.1:
                    keep.append(a)
            qs = qs[keep]
        if len(qs):
            z = np.stack([fast.pack(x)['z'] for x in qs]); q, ok = fast.project(qs, P[0], z, req.cone, max_iters=50, dir=dr); q0 = q[ok]
    if len(q0) < k_max:          # class starts: the stored configurations of the first cell, classes present in the largest share of the path's cells first
        i0, j0 = divmod(int(c[0]), NB); share = po.has.reshape(-1, 4)[u].mean(0); extra = []
        for a in sorted(range(4), key=lambda a: (-share[a], ORDER.index(a))):
            e = po.ent[i0, j0, a]; e = e[np.isfinite(e[:, 0])].astype(np.float64)
            if share[a] == 0 or len(e) == 0:
                continue
            e[:, 0] = (e[:, 0] + th[0] + np.pi) % (2 * np.pi) - np.pi; z = np.stack([fast.pack(x)['z'] for x in e]); q, ok = fast.project(e, P[0], z, req.cone, max_iters=50, dir=dr); q = q[ok]
            if len(q):
                extra.append(q[np.argsort(q[:, 3])])
        if extra:
            q0 = np.concatenate([q0] + extra)
    out['t_start'] = time.perf_counter() - ta; out['starts'] = len(q0)
    if len(q0) == 0:
        out.update(verdict='no start', t_total=time.perf_counter() - t0); return out
    for q in q0[:k_max]:
        ta = time.perf_counter(); t, so, qo, st = fast.rollout(S, P, req.cone, q, dir=dr, **par); out['t_trial'] += time.perf_counter() - ta; out['attempts'] += 1
        if t == 0:
            if verify:
                ta = time.perf_counter(); v = (V.verify if verifier is None else verifier.verify)(req, so, qo, tol_pos=tol_pos); out['t_verify'] += time.perf_counter() - ta
            if not verify or v['status'] == 'valid':
                out.update(valid=True, verdict='valid', path=(so, qo), t_total=time.perf_counter() - t0); return out
            out['complete_invalid'] += 1
    out['t_total'] = time.perf_counter() - t0; return out


if __name__ == '__main__':
    build(float(sys.argv[1]), proc=int(sys.argv[2]) if len(sys.argv) > 2 else 16)
