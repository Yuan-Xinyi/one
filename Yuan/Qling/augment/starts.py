"""Legal start configurations of a request (plan, sections 3 and 8).

Candidate pool: tool-axis directions are drawn inside the cone (the first one is the nominal axis), each is paired with its
nearest entries of a table of 300 000 random configurations (the joint vectors of the line-following repository's table, tool
point and axis recomputed for the tool used here), the pairs are put in one random order and projected onto (first path point,
drawn axis, free rotation about the axis) by the repository's batched damped-least-squares projection, which keeps the
seed's null-space offsets.  A candidate is legal when the projection converged (0.1 mm, 1 mrad) and the configuration passes
the start test (joint range, cone, clearances).  Duplicates (joints rounded to 1 mrad) are removed, the first N_POOL legal ones
in that order form the pool; prefixes of the pool are the nested candidate sets.  The sampling budget is fixed (N_SEED
projections per request and block); a request may end with fewer than N_POOL candidates or none, which is recorded and is not a
failure of the path controller.

Source-IK: the first configuration of the source demonstration as the numerical seed, projected onto the first point of the new
path with the tool axis it had in the demonstration (rotated with the request).  One configuration or none.
"""
import math, os, time, zlib
import numpy as np, torch
from scipy.spatial import cKDTree
from . import scene as SC
from . import gen as G
from emg.kinematics.batched_rollout import _batched_ik_project          # noqa: E402  (read-only import)
from emg.stage1_seed.cone_ik import _build_R_with_z                      # noqa: E402

SRC_TABLE = f'{G.SLF}/runs/paper_fill/ratio_assets/fk_table_xarm7.npz'          # records.TABLE['xarm7'] (read only)
POS_SCALE = 1.0 / 0.05          # weight of the position against the axis in the nearest-neighbour feature (the repository's value)
IK = dict(eps_pos=1e-4, theta_max=1e-3, max_iters=300)
N_POOL, N_SEED, N_DIR = 128, 1024, 32
_T = {}


def table(model):
    if 'tree' not in _T:
        f = os.path.join(os.path.dirname(__file__), 'runs', 'fk_table_marker.npz')
        if not os.path.exists(f):
            q = np.load(SRC_TABLE)['q'] if SC.SEED_TABLE is not None else np.random.default_rng(20261127).uniform(SC.LMT_LO, SC.LMT_UP, (300000, 7)); pos, zax = [], []
            with torch.no_grad():
                for a in range(0, len(q), 50000):
                    p, R, _, _ = model.kin.tcp_fk_jac(torch.as_tensor(q[a:a + 50000], device=model.dev, dtype=model.dt)); pos.append(p.float().cpu().numpy()); zax.append(R[:, :, 2].float().cpu().numpy())
            np.savez_compressed(f, q=q.astype(np.float32), pos=np.concatenate(pos), zax=np.concatenate(zax))
        z = np.load(f); _T['q'] = z['q']; _T['tree'] = cKDTree(np.concatenate([z['pos'] * POS_SCALE, z['zax']], 1).astype(np.float32))
    return _T['q'], _T['tree']


def _cone_dirs(axis, cone_deg, n, rng):
    """n unit vectors uniform in area inside the cone about axis (the first one is the axis itself)."""
    al = math.radians(cone_deg); c = rng.uniform(math.cos(al), 1.0, n); s = np.sqrt(1 - c * c); ph = rng.uniform(0, 2 * math.pi, n)
    a = np.asarray(axis, float); e1 = np.cross(a, [1.0, 0, 0]); e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 0.1 else np.array([0, 1.0, 0]); e2 = np.cross(a, e1)
    v = c[:, None] * a[None] + s[:, None] * (np.cos(ph)[:, None] * e1[None] + np.sin(ph)[:, None] * e2[None]); v[0] = a
    return v


@torch.no_grad()
def project(model, q_seed, p, z):
    """Projection of seeds (B,7) onto tool point p (B,3) and tool axis z (B,3); returns q and the converged mask."""
    hint = torch.tensor([1.0, 0.0, 0.0], device=model.dev, dtype=model.dt)
    q, conv, _ = _batched_ik_project(model.kin, q_seed, p, _build_R_with_z(z, hint), branch_action=None, preserve_seed=True, **IK)
    return q, conv


@torch.no_grad()
def pools(model, reqs, n_pool=N_POOL, n_block=1, seed=0, shrink=0.9, rows=65536, n_seed=N_SEED, n_dir=N_DIR):
    """Candidate pools of the requests.  The projections of a request form one sequence of blocks of N_SEED (block b: N_DIR
    directions inside `shrink` of the cone half-angle, each with its nearest table entries of rank b * k .. (b + 1) * k - 1, in a
    random order); the pool is the first n_pool legal, distinct candidates of the first n_block blocks, so a pool from more
    blocks begins with the pool from fewer.  Returns cands (R, n_pool, 7) with NaN in the empty slots and a list of per-request
    statistics (projections tried, converged, legal, legal after removing duplicates, pool size).  n_seed, n_dir: size of a block
    and its number of directions (the cost measurement also times a block of 128 projections)."""
    Tq, tree = table(model); N_B, N_D = n_seed, n_dir; k = N_B // N_D; n_seed = n_block * N_B; T = lambda x: torch.as_tensor(np.asarray(x), device=model.dev, dtype=model.dt)
    cands = np.full((len(reqs), n_pool, 7), np.nan); stats = []; step = max(1, rows // n_seed)
    for a in range(0, len(reqs), step):
        sub = reqs[a:a + step]; R = len(sub); seeds = np.zeros((R, n_seed, 7), np.float32); zz = np.zeros((R, n_seed, 3)); p0 = np.zeros((R, 3))
        for i, r in enumerate(sub):
            p0[i] = r.at([0.0])[0][0]
            for b in range(n_block):
                rng = np.random.default_rng([seed, zlib.crc32(r.id.encode())] + ([b] if b else [])); d = _cone_dirs(SC.AXIS_T, shrink * r.cone, N_D, rng)
                _, ids = tree.query(np.concatenate([np.repeat(p0[i][None] * POS_SCALE, N_D, 0), d], 1).astype(np.float32), k=k * (b + 1)); ids = ids.reshape(N_D, -1)[:, k * b:]
                perm = rng.permutation(N_B); seeds[i, b * N_B:(b + 1) * N_B] = Tq[ids.reshape(-1)][perm]; zz[i, b * N_B:(b + 1) * N_B] = np.repeat(d, k, 0)[perm]
        q, conv = project(model, T(seeds.reshape(-1, 7)), T(np.repeat(p0, n_seed, 0)), T(zz.reshape(-1, 3)))
        cone = T(np.repeat([r.cone for r in sub], n_seed)); ok = model.legal(q, cone); ok = (ok & conv).view(R, n_seed).cpu().numpy(); conv = conv.view(R, n_seed).cpu().numpy(); q = q.view(R, n_seed, 7).cpu().numpy()
        for i in range(R):
            ql = q[i][ok[i]]; _, ui = np.unique(np.round(ql, 3), axis=0, return_index=True); ql = ql[np.sort(ui)]; m = min(len(ql), n_pool); cands[a + i, :m] = ql[:m]
            stats.append(dict(tried=n_seed, converged=int(conv[i].sum()), legal=int(ok[i].sum()), unique=len(ui), pool=m))
    return cands, stats


@torch.no_grad()
def source_ik(model, reqs, q_src):
    """Source-IK start of every request: q_src (R,7) first configuration of its source demonstration.  Returns q (R,7), ok (R,)."""
    T = lambda x: torch.as_tensor(np.asarray(x), device=model.dev, dtype=model.dt); qs = T(q_src)
    _, R, _, _ = model.kin.tcp_fk_jac(qs); z = R[:, :, 2]
    for i, r in enumerate(reqs):          # the request's in-plane rotation acts on the demonstrated axis
        a = math.radians(r.psi); Rz = T([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); z[i] = Rz @ z[i]
    q, conv = project(model, qs, T(np.stack([r.at([0.0])[0][0] for r in reqs])), z); ok = model.legal(q, T([r.cone for r in reqs]))
    return q.cpu().numpy(), (ok & conv).cpu().numpy()
