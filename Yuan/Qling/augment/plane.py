"""Table of legal configurations over the task plane (a candidate mechanism of the plan, section 0: "feasible start regions").
Built once per tool, plane and cone; it does not depend on the source demonstration or on the pattern.

Grid of cells of side H on the plane z = PLANE_Z.  For the centre of every cell: N_PROJ start projections as in
augment/fastpipe.py (tool-axis directions inside the cone, nearest entries of the configuration table as seeds), the legal ones
are kept.  A legal configuration belongs to one of four classes by the signs of joint 2 and joint 6 (the shoulder and the wrist
side of the arm).  Stored per cell and class: the number of legal configurations found and up to M of them.  A second pass
carries every class into neighbouring cells where the sampling did not find it (projection of the neighbour's stored
configurations onto the cell centre with their own tool axis), until nothing changes; "class absent in a cell" then means that
neither the sampling nor the continuation from a neighbour found a legal configuration of that class there.  This is a
sampling result, not a proof.

    python -m augment.plane <cone> [h] [tool] [level]          # -> augment/runs/plane_<tool>[_<level>]_c<cone>_h<mm>.npz
With the plate tool and a level (augment/plate.py) the stored configurations satisfy the level's rows at the cell centre (the
lean core's level projection); at C3 the only tool axis is the plane normal.  C4 needs a heading and has no table here.
    load(cone, h) -> Plane;  Plane.cells(P) -> (ix, iy) of path points;  Plane.classes(P) -> (4,) bool: classes present in every
    cell the path visits;  Plane.any_legal(P) -> bool: every visited cell has a legal configuration of some class
"""
import multiprocessing as mp, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
from . import scene as SC, fast as F, fastpipe as FP

OUT = os.path.join(os.path.dirname(__file__), 'runs'); X0, X1, Y0, Y1 = SC.AREA; N_DIR, K_NN, M, CAP = 32, 32, 16, 50; H = 0.01          # H: cell side used by the pipeline
_S = {}


def cls_of(q):
    q = np.asarray(q); (ja, ta), (jb, tb) = SC.CLS; return 2 * (q[..., ja] > ta).astype(int) + (q[..., jb] > tb).astype(int)


def grid(h):
    xs = np.arange(X0 + h / 2, X1, h); ys = np.arange(Y0 + h / 2, Y1, h); return xs, ys


def fname(cone, h, tool='marker', level=None):
    return f"{OUT}/plane_{tool}{'' if level is None else '_' + level}_c{cone:g}_h{round(1e3 * h)}.npz"


_TT = {}


def tool_table(tool):
    """The table of random configurations with the tool point and axis of the tool, and its search tree (runs/fk_table_<tool>.npz)."""
    if tool not in _TT:
        z = np.load(f'{OUT}/fk_table_{tool}.npz'); _TT[tool] = (z['q'].astype(np.float64), cKDTree(np.concatenate([z['pos'] * FP.POS_SCALE, z['zax']], 1).astype(np.float32)))
    return _TT[tool]


def _init(tool='marker', level=None):
    _S['f'] = F.Fast(tool, level); _S['tool'] = tool; _S['flat'] = level in ('C3', 'C4'); tool_table(tool)


def _cell(job):
    """Sampling pass of one cell: legal configurations at the centre, per class the count and up to M of them."""
    k, p, cone, seed = job; f = _S['f']; Tq, tree = tool_table(_S['tool']); rng = np.random.default_rng([seed, k])
    if _S['flat']:          # the face lies on the plane: one direction (the plane normal), its N_DIR * K_NN nearest entries
        d = np.repeat(np.asarray(SC.AXIS_T, float)[None], N_DIR, 0); _, ids = tree.query(np.concatenate([p * FP.POS_SCALE, d[0]]).astype(np.float32), k=N_DIR * K_NN)
    else:
        d = FP._cone_dirs(SC.AXIS_T, 0.9 * cone, N_DIR, rng); _, ids = tree.query(np.concatenate([np.repeat(p[None] * FP.POS_SCALE, N_DIR, 0), d], 1).astype(np.float32), k=K_NN)
    q, ok = f.project(Tq[ids.reshape(-1)], p, np.repeat(d, K_NN, 0), cone, max_iters=CAP); q = q[ok]; cnt = np.zeros(4, int); ent = np.full((4, M, 7), np.nan)
    if len(q):
        _, ui = np.unique(np.round(q, 3), axis=0, return_index=True); q = q[np.sort(ui)]; c = cls_of(q)
        for a in range(4):
            qa = q[c == a]; cnt[a] = len(qa); ent[a, :min(M, len(qa))] = qa[:M]
    return k, cnt, ent


def _carry(job):
    """Continuation pass of one cell: the stored configurations of the neighbours, projected onto this centre with their own
    tool axis; returns per class the legal results (at most M)."""
    k, p, cone, qn = job; f = _S['f']; z = np.stack([f.pack(q)['z'] for q in qn]); q, ok = f.project(qn, p, z, cone, max_iters=CAP); q = q[ok]; ent = np.full((4, M, 7), np.nan); cnt = np.zeros(4, int)
    if len(q):
        c = cls_of(q)
        for a in range(4):
            qa = q[c == a]; cnt[a] = len(qa); ent[a, :min(M, len(qa))] = qa[:M]
    return k, cnt, ent


def build(cone, h=0.02, proc=20, seed=0, tool='marker', level=None):
    xs, ys = grid(h); nx, ny = len(xs), len(ys); cen = np.stack(np.meshgrid(xs, ys, indexing='ij'), -1).reshape(-1, 2); P = np.concatenate([cen, np.full((len(cen), 1), SC.PLANE_Z)], 1); t0 = time.time()
    pool = mp.get_context('spawn').Pool(proc, initializer=_init, initargs=(tool, level)); cnt = np.zeros((len(P), 4), int); ent = np.full((len(P), 4, M, 7), np.nan)
    for k, c, e in pool.imap_unordered(_cell, [(k, P[k], cone, seed) for k in range(len(P))], chunksize=8):
        cnt[k] = c; ent[k] = e
    t1 = time.time(); found = cnt > 0; rounds = 0; carried = np.zeros_like(found)
    while True:          # continuation: classes present in a neighbour and absent here
        has = (cnt > 0).reshape(nx, ny, 4); jobs = []
        for k in range(len(P)):
            i, j = divmod(k, ny); need = [a for a in range(4) if not has[i, j, a]]
            if not need:
                continue
            qn = [ent[(i + di) * ny + j + dj, a] for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di or dj) and 0 <= i + di < nx and 0 <= j + dj < ny for a in need if has[i + di, j + dj, a]]
            if qn:
                qn = np.concatenate(qn); qn = qn[np.isfinite(qn[:, 0])]; jobs.append((k, P[k], cone, qn))
        new = 0
        for k, c, e in pool.imap_unordered(_carry, jobs, chunksize=8):
            for a in range(4):
                if c[a] and cnt[k, a] == 0:
                    cnt[k, a] = c[a]; ent[k, a] = e[a]; carried[k, a] = True; new += 1
        rounds += 1
        if new == 0 or rounds >= 200:
            break
    pool.close(); t2 = time.time()
    f = fname(cone, h, tool, level)
    np.savez_compressed(f, xs=xs, ys=ys, h=h, cone=cone, cnt=cnt.reshape(nx, ny, 4), ent=ent.reshape(nx, ny, 4, M, 7).astype(np.float32), carried=carried.reshape(nx, ny, 4), t_sample=t1 - t0, t_carry=t2 - t1, proc=proc)
    print(f'plane table {tool} {level or ""} cone {cone:g} deg, cell {1e3 * h:g} mm: {nx} x {ny} = {len(P)} cells; sampling {t1 - t0:.1f} s, continuation {t2 - t1:.1f} s ({rounds} rounds, {int(carried.sum())} cell-classes added) with {proc} processes; '
          f'cells with a legal configuration {int((cnt > 0).any(1).sum())}; per class {(cnt > 0).sum(0).tolist()} (class = 2 * [q2 > 0] + [q6 > 0])')
    return f


class Plane:
    def __init__(self, cone, h=H, tool='marker', level=None):
        z = np.load(fname(cone, h, tool, level)); self.xs, self.ys, self.h = z['xs'], z['ys'], float(z['h']); self.has = z['cnt'] > 0; self.ent = z['ent']; self.nx, self.ny = len(self.xs), len(self.ys)
        self.x0 = self.xs[0] - self.h / 2; self.y0 = self.ys[0] - self.h / 2

    def cells(self, P):
        i = np.floor((P[:, 0] - self.x0) / self.h).astype(int); j = np.floor((P[:, 1] - self.y0) / self.h).astype(int); inside = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return np.clip(i, 0, self.nx - 1), np.clip(j, 0, self.ny - 1), inside

    def classes(self, P, grow=0):
        """Classes with a legal configuration in every cell the path visits (grow: a class also counts as present in a cell when
        it is present within `grow` cells of it)."""
        i, j, inside = self.cells(P); has = self.has if grow == 0 else _grow(self.has, grow); u = np.unique(i * self.ny + j); hv = has.reshape(-1, 4)[u]
        return hv.all(0) & bool(inside.all()), hv

    def any_legal(self, P, grow=0):
        i, j, inside = self.cells(P); has = (self.has if grow == 0 else _grow(self.has, grow)).any(-1); return bool(has[i, j].all()) and bool(inside.all())


def _grow(has, g):
    out = has.copy(); nx, ny = has.shape[:2]
    for di in range(-g, g + 1):
        for dj in range(-g, g + 1):
            a = has[max(0, di):nx + min(0, di), max(0, dj):ny + min(0, dj)]; out[max(0, -di):nx + min(0, -di), max(0, -dj):ny + min(0, -dj)] |= a
    return out


_C = {}


def load(cone, h=H, tool='marker', level=None):
    if (cone, h, tool, level) not in _C:
        _C[(cone, h, tool, level)] = Plane(cone, h, tool, level)
    return _C[(cone, h, tool, level)]


if __name__ == '__main__':          # python -m augment.plane <cone> [h] [tool] [level]
    build(float(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 0.02, tool=sys.argv[3] if len(sys.argv) > 3 else 'marker', level=sys.argv[4] if len(sys.argv) > 4 else None)
