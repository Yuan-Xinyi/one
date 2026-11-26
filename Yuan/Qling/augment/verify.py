"""Independent verifier of a generated joint path (plan, section 7).  Numpy only; it shares no code with any generator: its
forward kinematics is built here from the manufacturer's modified DH table (augment.scene.MDH), its collision test reads the
sphere files itself.  It only reads the task definition (augment.task) and the scene parameters (augment.scene).

Input: a request and the returned path as progress values S (n,) [m of the transformed path] with joint vectors Q (n,7); the
path between two returned points is the straight joint-space segment with the progress interpolated linearly.
Checks, on a refinement of every segment to at most DS_MAX of progress and at most DQ_MAX of any joint (segments that come
within NEAR of a tolerance are refined four times more):
  complete      S starts at 0, ends at the path length, never decreases
  path          |tool reference point - target point at the same progress| <= tol_pos     (3 mm; 1 mm in the precision recheck)
  cone          angle of the tool axis to the nominal axis <= cone half-angle + TOL_ANG
  joint         every joint inside the model's hard limits (+- TOL_Q)
  collision     non-contact pairs (arm links more than two apart, tool against links 0-4) >= CLEAR; arm links >= 2 above the
                table >= CLEAR; the tool body may touch the table and may not penetrate it (TOL_PEN)
The result is "passed the common numerical verification" at this resolution, not a continuous-time certificate.
"""
import json, math, time
from pathlib import Path
import numpy as np
from . import scene as SC

DS_MAX = 0.001; DQ_MAX = math.radians(0.5); NEAR = 0.2; CH = 64; CAP = 0.10          # CAP: pair clearances above it are reported as CAP [m]
TOL_ANG = 1e-6; TOL_Q = 1e-9; TOL_PEN = 1e-6; TOL_S = 1e-9
REASONS = ('ok', 'incomplete', 'path', 'cone', 'joint', 'self-collision', 'table clearance', 'tool penetration')


def fk(q):
    """Link frames (n, 8, 4, 4) of the xArm7 from the modified DH table: T_i = T_{i-1} Rx(alpha_{i-1}) Tx(a_{i-1}) Rz(q_i) Tz(d_i)."""
    q = np.atleast_2d(np.asarray(q, float)); n = len(q); T = np.zeros((n, 8, 4, 4)); T[:, 0] = np.eye(4); cur = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    for i, (al, a, d) in enumerate(SC.MDH):
        ca, sa = math.cos(al), math.sin(al); c, s = np.cos(q[:, i]), np.sin(q[:, i]); A = np.zeros((n, 4, 4))
        A[:, 0, 0], A[:, 0, 1], A[:, 0, 3] = c, -s, a
        A[:, 1, 0], A[:, 1, 1], A[:, 1, 2], A[:, 1, 3] = s * ca, c * ca, -sa, -sa * d
        A[:, 2, 0], A[:, 2, 1], A[:, 2, 2], A[:, 2, 3] = s * sa, c * sa, ca, ca * d
        A[:, 3, 3] = 1.0; cur = cur @ A; T[:, i + 1] = cur
    return T


class Body:
    """Collision spheres of the arm (sphere files of links 0-7) and of the tool (on the flange frame = link 7)."""

    def __init__(self, tool='marker'):
        c, r, li, it = [], [], [], []
        for k in range(SC.N_LINKS):
            rec = json.loads((Path(SC.SPHERE_DIR) / f'link{k}-spheres.json').read_text()); sp = (rec[0] if isinstance(rec, list) else rec)['spheres']
            for x in sp:
                c.append(x['origin']); r.append(float(x['radius'])); li.append(k); it.append(False)
        for x, y, z, rad in SC.TOOLS[tool]['spheres']:
            c.append([x, y, z]); r.append(rad); li.append(7); it.append(True)
        self.c, self.r, self.link, self.is_tool = np.asarray(c, float), np.asarray(r, float), np.asarray(li), np.asarray(it)
        i, j = np.nonzero(np.triu(np.abs(self.link[:, None] - self.link[None]) > 2, 1)); self.pi, self.pj, self.rsum = i, j, self.r[i] + self.r[j]
        # bounding sphere of every link's spheres (link frame) and the sphere indices of every checked pair of links
        self.bc = np.stack([self.c[self.link == k].mean(0) for k in range(SC.N_LINKS)]); self.br = np.array([(np.linalg.norm(self.c[self.link == k] - self.bc[k], axis=1) + self.r[self.link == k]).max() for k in range(SC.N_LINKS)])
        self.lp = {(la, lb): (np.nonzero(self.link == la)[0], np.nonzero(self.link == lb)[0]) for la in range(SC.N_LINKS) for lb in range(la + 3, SC.N_LINKS)}
        self.arm_g = (~self.is_tool) & (self.link >= SC.GROUND_FROM_LINK); self.tip = np.asarray(SC.TOOLS[tool]['tip'], float); self.axis = np.asarray(SC.TOOLS[tool]['axis'], float)

    def measure(self, q, full=False):
        """Per configuration: tool point (n,3), tool axis (n,3), smallest pair clearance, smallest arm-table clearance, smallest
        tool-table distance.  The pair clearance is exact below CAP and reported as CAP above it: a pair of links whose bounding
        spheres are further apart than CAP is not expanded into its sphere pairs for that configuration (full: every pair, no cap)."""
        n = len(q); out = [np.zeros((n, 3)), np.zeros((n, 3)), np.full(n, np.inf if full else CAP), np.zeros(n), np.zeros(n)]
        for a in range(0, n, CH):
            T = fk(q[a:a + CH]); R7, p7 = T[:, 7, :3, :3], T[:, 7, :3, 3]; sl = slice(a, a + CH)
            out[0][sl] = p7 + R7 @ self.tip; out[1][sl] = R7 @ self.axis
            Tl = T[:, self.link]; x = np.einsum('nkij,kj->nki', Tl[:, :, :3, :3], self.c) + Tl[:, :, :3, 3]
            if full:
                out[2][sl] = (np.linalg.norm(x[:, self.pi] - x[:, self.pj], axis=-1) - self.rsum).min(1)
            else:
                cw = np.einsum('nkij,kj->nki', T[:, :, :3, :3], self.bc) + T[:, :, :3, 3]; best = out[2][sl]          # bounding spheres of the links
                for (la, lb), (ia, ib) in self.lp.items():
                    near = np.nonzero(np.linalg.norm(cw[:, la] - cw[:, lb], axis=-1) - self.br[la] - self.br[lb] < CAP)[0]
                    if len(near):
                        dd = np.linalg.norm(x[near][:, ia][:, :, None] - x[near][:, ib][:, None], axis=-1) - (self.r[ia][:, None] + self.r[ib][None]); best[near] = np.minimum(best[near], dd.reshape(len(near), -1).min(1))
            h = x[:, :, 2] - self.r[None] - SC.PLANE_Z; out[3][sl] = h[:, self.arm_g].min(1); out[4][sl] = h[:, self.is_tool].min(1)
        return out


_BODY = {}


def verify(req, S, Q, tol_pos=0.003, detail=False):
    """Verification of the path (S, Q) for the request; returns a dict with status ('valid' or 'invalid'), reason, the progress
    of the first violation, the extreme values over the whole path and the time spent."""
    t0 = time.perf_counter(); S = np.asarray(S, float); Q = np.asarray(Q, float); body = _BODY.setdefault(req.tool, Body(req.tool))
    res = dict(status='invalid', reason='incomplete', fail_s=0.0, n_out=len(S), path_length=float(req.length))
    if len(S) < 2 or Q.shape != (len(S), 7) or not np.isfinite(Q).all() or S[0] > TOL_S or S[-1] < req.length - TOL_S or (np.diff(S) < -TOL_S).any():
        res['fail_s'] = float(S[-1]) if len(S) and np.isfinite(S[-1]) else 0.0; res['t_verify'] = time.perf_counter() - t0
        return res
    lo, hi = np.asarray(SC.LMT_LO), np.asarray(SC.LMT_UP); nt = np.asarray(getattr(req, 'axis_t', SC.AXIS_T), float); th = math.radians(req.cone)          # axis_t: the nominal tool axis of a request on another task plane (augment/frames.py)
    lim = np.array([tol_pos, th + TOL_ANG, TOL_Q, -SC.CLEAR, -SC.CLEAR, TOL_PEN])          # a value v violates when v > lim (see `vals`)

    def vals(s, q):
        tip, ax, c_pair, c_arm, c_tool = body.measure(q); tgt, _ = req.at(s)
        return np.stack([np.linalg.norm(tip - tgt, axis=1), np.arccos(np.clip(ax @ nt, -1.0, 1.0)), np.maximum(lo - q, q - hi).max(1), -c_pair, -c_arm, -c_tool], 1)

    def refine(i0, mult):
        """Check points of the segments i0 (indices of their first point), each cut into mult x the required number of pieces."""
        dS = S[i0 + 1] - S[i0]; dQ = np.abs(Q[i0 + 1] - Q[i0]).max(1); k = np.maximum(1, np.ceil(np.maximum(dS / DS_MAX, dQ / DQ_MAX) - 1e-9).astype(int)) * mult
        seg = np.repeat(np.arange(len(i0)), k); f = (np.arange(len(seg)) - np.repeat(np.cumsum(k) - k, k) + 1) / k[seg]          # fractions 1/k .. 1 of each segment
        return S[i0][seg] + f * dS[seg], Q[i0][seg] + f[:, None] * (Q[i0 + 1] - Q[i0])[seg], i0[seg]

    i_all = np.arange(len(S) - 1); s1, q1, g1 = refine(i_all, 1); s1 = np.concatenate([S[:1], s1]); q1 = np.concatenate([Q[:1], q1]); g1 = np.concatenate([[0], g1]); v = vals(s1, q1)
    # segments that come within NEAR of a tolerance: four times finer
    scale = np.array([tol_pos, max(th, 1e-9), 1.0, SC.CLEAR, SC.CLEAR, 0.002]); close = ((lim[None] - v) < NEAR * scale[None]).any(1); n_ref = 0
    if close.any():
        s2, q2, _ = refine(np.unique(g1[close]), 4); v2 = vals(s2, q2); s1 = np.concatenate([s1, s2]); v = np.concatenate([v, v2]); n_ref = len(s2)
    bad = v > lim[None]; worst = v.max(0)
    res.update(n_checked=len(s1), n_refined=n_ref, max_pos_err=float(worst[0]), max_cone_deg=float(np.degrees(worst[1])), min_joint_margin=float(np.min(np.minimum(Q - lo, hi - Q) / (hi - lo))),
               min_pair_clear=float(-worst[3]), min_table_clear=float(-worst[4]), min_tool_table=float(-worst[5]), max_dq_out_deg=float(np.degrees(np.abs(np.diff(Q, axis=0)).max())),
               joint_travel=float(np.abs(np.diff(Q, axis=0)).sum()))
    if bad.any():
        first = np.where(bad.any(1), s1, np.inf); k = int(np.argmin(first)); res['reason'] = REASONS[2 + int(np.argmax(bad[k]))]; res['fail_s'] = float(s1[k])
    else:
        res['status'], res['reason'], res['fail_s'] = 'valid', 'ok', float(req.length)
    res['t_verify'] = time.perf_counter() - t0
    if detail:
        res['s'], res['v'] = s1, v
    return res
