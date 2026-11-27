"""Continuous families of configurations over the task plane ("sheets"; a candidate mechanism of the plan, section 0: feasible
start regions).  Built once per tool, plane and cone from the plane table of augment/plane.py; independent of the source
demonstration and of the pattern.

A sheet starts from one stored legal configuration of the table at an anchor cell (anchors every A cells, E configurations per
class) and is spread over the grid breadth-first: the configuration of a reached cell is carried to each of its four neighbours
by the path controller itself (the stepper of augment/fast, same options as in the trials) along the straight segment between
the two cell centres; the neighbour is reached when that short path is complete.  Stored per sheet and cell: reached or not, the
configuration, and its start margin (the smallest of the normalised cone, clearance and joint-range margins).

Query for a path: the sheets that reach every cell the path visits, ordered by their smallest margin over these cells; with
jump=True the NJ best of them are ordered again by the largest change of their configuration between a cell of the path and
its neighbouring cells (smallest first), because a sheet with a jump near the path is one the controller does not follow.  The start is the sheet's
configuration in the cell of the first path point, carried onto that point.
    python -m augment.sheets <cone> [tool] [level | -] [plane | radial] [proc]          # -> augment/runs/sheets_<tool>[_<level>]_c<cone>[_radial].npz
With 'radial' (third version) the anchors' configurations are sampled at the anchor cells and the plane table is not needed.
"""
import multiprocessing as mp, os, sys, time
from collections import deque
import numpy as np
from . import scene as SC, fast as F, plane as PL

PREFER = float(os.environ['AUG_SHEET_PREFER']) if 'AUG_SHEET_PREFER' in os.environ else None          # development switch of augment/dev_consist.py (None: the rule of the formal runs)

OUT = PL.OUT; HS = 0.02; A, E = 6, 2; NJ = 64
_S = {}
LO, UP = np.asarray(SC.LMT_LO, float), np.asarray(SC.LMT_UP, float); MID, HALF = (LO + UP) / 2, (UP - LO) / 2


def margin(f, q, cone):
    th = np.radians(cone); pk = f.pack(q); return min((th - pk['ang']) / th, pk['clear'] / 0.05, float(((1 - np.abs((q - MID) / HALF)) / 0.10).min()))


def fname(cone, tool='marker', level=None, src='plane'):
    from . import radial as RD
    return f"{OUT}/sheets_{tool}{'' if level is None else '_' + level}_c{cone:g}{'' if src == 'plane' else '_' + src}{'' if RD.SEED == 0 or src == 'plane' else f'_s{RD.SEED}'}{'' if src == 'plane' else F.VTAG}.npz"


def _init(tool='marker', level=None):
    _S['f'] = F.Fast(tool, level)


def _sheet(job):
    sid, q0, i0, j0, cone = job; f = _S['f']; xs, ys = PL.grid(HS); nx, ny = len(xs), len(ys); reached = np.zeros((nx, ny), bool); Q = np.full((nx, ny, 7), np.nan); mg = np.full((nx, ny), -np.inf, np.float32)
    reached[i0, j0] = True; Q[i0, j0] = q0; mg[i0, j0] = margin(f, q0, cone); dq = deque([(i0, j0)]); S = np.linspace(0.0, HS, 11); w = (S / HS)[:, None]; n_try = 0
    while dq:
        i, j = dq.popleft(); pa = np.array([xs[i], ys[j], SC.PLANE_Z])
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if not (0 <= a < nx and 0 <= b < ny) or reached[a, b]:
                continue
            pb = np.array([xs[a], ys[b], SC.PLANE_Z]); t, so, qo, st = f.rollout(S, pa + (pb - pa) * w, cone, Q[i, j]); n_try += 1
            if t == 0:
                reached[a, b] = True; Q[a, b] = qo[-1]; mg[a, b] = margin(f, qo[-1], cone); dq.append((a, b))
    return sid, reached, Q.astype(np.float32), mg, n_try


def anchors(cone, proc, tool, level, seed=0, a_step=None):
    """The anchors' configurations without the plane table (third version): the sampling of augment/plane.py at the anchor cells
    only (same seeds, so the same configurations as the 2 cm plane table gives there); a class the sampling did not find at an
    anchor is taken from the radial table (its stored configurations at the anchor's radius, rotated and projected onto the centre)."""
    from . import radial as RD
    xs, ys = PL.grid(HS); nx, ny = len(xs), len(ys); ent = np.full((nx, ny, 4, PL.M, 7), np.nan); st = A if a_step is None else a_step; cells = [(i, j) for i in range(st // 2, nx, st) for j in range(st // 2, ny, st)]
    with mp.get_context('spawn').Pool(proc, initializer=PL._init, initargs=(tool, level)) as pool:
        for k, c, e in pool.imap_unordered(PL._cell, [(i * ny + j, np.array([xs[i], ys[j], SC.PLANE_Z]), cone, seed) for i, j in cells], chunksize=1):
            ent[k // ny, k % ny] = e
    rd = RD.load(cone, tool, level); f = F.Fast(tool, level); filled = 0
    for i, j in cells:
        p = np.array([xs[i], ys[j], SC.PLANE_Z]); miss = [a for a in range(4) if not np.isfinite(ent[i, j, a, 0, 0])]
        if miss:
            q = RD.starts(f, rd, p, cone, miss, cap=PL.CAP, rule='table')
            for a in miss:
                qa = q[PL.cls_of(q) == a] if len(q) else q; ent[i, j, a, :min(PL.M, len(qa))] = qa[:PL.M]; filled += len(qa) > 0
    return ent, len(cells), filled


def build(cone, proc=20, tool='marker', level=None, src='plane', a_step=None, e_per=None, seed=None, out=None):
    """src='plane': the anchors' configurations are read from the 2 cm plane table; 'radial': sampled at the anchor cells (anchors()).
    a_step, e_per: spacing of the anchors in cells and configurations per class and anchor (defaults A, E)."""
    from . import radial as RD
    seed = RD.SEED if seed is None else seed; t0 = time.time(); st = A if a_step is None else a_step; ep = E if e_per is None else e_per; info = ''
    if src == 'plane':
        ent = np.load(PL.fname(cone, HS, tool, level))['ent']
    else:
        ent, na, filled = anchors(cone, proc, tool, level, seed, st); info = f'; anchors sampled at {na} cells in {time.time() - t0:.1f} s ({filled} cell-classes from the radial table)'
    t_anchor = time.time() - t0; nx, ny = ent.shape[:2]; jobs = []; t0 = time.time()
    for i in range(st // 2, nx, st):
        for j in range(st // 2, ny, st):
            for a in range(4):
                e = ent[i, j, a]; e = e[np.isfinite(e[:, 0])][:ep]
                for q in e:
                    jobs.append((len(jobs), q.astype(np.float64), i, j, cone))
    n = len(jobs); reached = np.zeros((n, nx, ny), bool); Q = np.zeros((n, nx, ny, 7), np.float32); mg = np.zeros((n, nx, ny), np.float32); cls = np.array([PL.cls_of(j[1]) for j in jobs]); anchor = np.array([(j[2], j[3]) for j in jobs]); tries = 0
    with mp.get_context('spawn').Pool(proc, initializer=_init, initargs=(tool, level)) as pool:
        for sid, r, q, m, nt in pool.imap_unordered(_sheet, jobs, chunksize=2):
            reached[sid] = r; Q[sid] = q; mg[sid] = m; tries += nt
    dt = time.time() - t0; f = out or (fname(cone, tool, level, src) if a_step is None and e_per is None else fname(cone, tool, level, f'{src}_a{st}e{ep}')); np.savez_compressed(f, reached=reached, Q=Q, margin=mg, cls=cls, anchor=anchor, h=HS, cone=cone, t_build=dt, t_anchor=t_anchor, proc=proc)
    area = reached.reshape(n, -1).sum(1); print(f'sheets {tool} {level or ""} cone {cone:g} deg ({src}, anchors every {st} cells, {ep} per class): {n} sheets on the {nx} x {ny} grid of {1e3 * HS:g} mm cells, {dt:.1f} s with {proc} processes ({tries} short paths){info}; cells reached per sheet: median {int(np.median(area))}, max {int(area.max())}, '
                                                 f'sheets reaching fewer than 50 cells {int((area < 50).sum())}; cells reached by some sheet {int(reached.any(0).sum())}', flush=True)
    return f


class Sheets:
    def __init__(self, cone, tool='marker', level=None, src='plane'):
        z = np.load(fname(cone, tool, level, src)); self.reached = z['reached']; n, self.nx, self.ny = self.reached.shape; self.R = self.reached.reshape(n, -1); self.Q = z['Q'].reshape(n, -1, 7); self.M = z['margin'].reshape(n, -1); self.cls = z['cls']
        xs, ys = PL.grid(HS); self.x0 = xs[0] - HS / 2; self.y0 = ys[0] - HS / 2
        self.rank = np.argsort(np.argsort(-self.R.sum(1), kind='stable'), kind='stable')          # rank of each sheet by the number of cells it reaches (0 = the largest sheet)
        # per sheet and cell: the largest change of the configuration to a reached four-neighbour (0 where there is none)
        Q4 = z['Q']; R = self.reached; J = np.zeros(R.shape, np.float32)
        d = np.abs(Q4[:, 1:] - Q4[:, :-1]).max(-1) * (R[:, 1:] & R[:, :-1]); J[:, 1:] = np.maximum(J[:, 1:], d); J[:, :-1] = np.maximum(J[:, :-1], d)
        d = np.abs(Q4[:, :, 1:] - Q4[:, :, :-1]).max(-1) * (R[:, :, 1:] & R[:, :, :-1]); J[:, :, 1:] = np.maximum(J[:, :, 1:], d); J[:, :, :-1] = np.maximum(J[:, :, :-1], d); self.J = np.nan_to_num(J).reshape(n, -1)

    def query(self, P, k=8, partial=False, jump=False):
        """Sheets reaching every cell of the path, best first: (sheet ids, their smallest margin along the path, start configurations
        in the first cell).  partial=True: when no sheet reaches every cell, the sheets that reach the first cell, the one reaching
        the largest share of the path's cells first (ties by the smallest margin over the cells it reaches)."""
        i = np.floor((P[:, 0] - self.x0) / HS).astype(int); j = np.floor((P[:, 1] - self.y0) / HS).astype(int)
        if (i < 0).any() or (i >= self.nx).any() or (j < 0).any() or (j >= self.ny).any():
            return np.zeros(0, int), np.zeros(0), np.zeros((0, 7))
        c = i * self.ny + j; u = np.unique(c); Ru = self.R[:, u]; cov = np.nonzero(Ru.all(1))[0]
        if len(cov):
            s = self.M[cov][:, u].min(1)
            if PREFER is not None:          # fixed order instead of the largest margin: among the sheets whose smallest margin along the path is at least PREFER times the best one's, the sheet reaching the most cells first, so that neighbouring requests take the same sheet
                keep = np.nonzero(s >= PREFER * s.max())[0]; o = keep[np.argsort(self.rank[cov[keep]], kind='stable')][:k]; return cov[o], s[o], self.Q[cov[o], c[0]].astype(np.float64)
            if not jump:
                o = np.argsort(-s)[:k]; return cov[o], s[o], self.Q[cov[o], c[0]].astype(np.float64)
            o = np.argsort(-s)[:NJ]          # jump=True: among the NJ sheets with the largest smallest margin, the one whose configuration changes least between neighbouring cells around the path first
            o = o[np.argsort(self.J[cov[o]][:, u].max(1), kind='stable')][:k]; return cov[o], s[o], self.Q[cov[o], c[0]].astype(np.float64)
        if not partial:
            return cov, np.zeros(0), np.zeros((0, 7))
        cand = np.nonzero(self.R[:, c[0]])[0]
        if len(cand) == 0:
            return cand, np.zeros(0), np.zeros((0, 7))
        share = Ru[cand].mean(1); mm = np.where(Ru[cand], self.M[cand][:, u], np.inf).min(1); o = np.lexsort((-mm, -share))[:k]; return cand[o], share[o] - 1.0, self.Q[cand[o], c[0]].astype(np.float64)


_C = {}


def load(cone, tool='marker', level=None, src='plane'):
    if (cone, tool, level, src) not in _C:
        _C[(cone, tool, level, src)] = Sheets(cone, tool, level, src)
    return _C[(cone, tool, level, src)]


if __name__ == '__main__':          # python -m augment.sheets <cone> [tool] [level] [src] [proc]
    lv = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != '-' else None
    build(float(sys.argv[1]), tool=sys.argv[2] if len(sys.argv) > 2 else 'marker', level=lv, src=sys.argv[4] if len(sys.argv) > 4 else 'plane', proc=int(sys.argv[5]) if len(sys.argv) > 5 else 20)
