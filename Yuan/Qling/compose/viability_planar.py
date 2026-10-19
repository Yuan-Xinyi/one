"""Ground truth for the dead-end certificate on a model whose viability kernel can be computed exactly.

Planar 3-link arm; the tip tracks a straight line at constant speed v (progress s is forced), so the only
freedom is the tool angle psi (one-dimensional null space).  State (s, psi), elbow-up branch.  Constraints:
joint limits, a tool-angle cone about a reference that turns with s (drift), a disc obstacle against all links,
per-joint velocity limits (which bound psi-dot by a state-dependent interval).

On a grid we compute
  F(s)   feasible tool angles (all margins >= 0, non-empty velocity interval)
  K(s)   the viability kernel: states from which s = L can be reached inside F (backward recursion; exact up to the grid)
  w = 0  the Gordan certificate of the active margins in the null space (our certificate: no drift, no bounds)
  c < 0  the compatibility margin with drift and velocity bounds (Tan & Dimarogonas 2022)
and run memoryless laws (softmin margin ascent + CBF-style filter; a viability-greedy law as the ceiling) from
every feasible start.  Several obstacle placements are swept; the analysis is reported for each.
    python compose/viability_planar.py      (plain numpy; writes reports/fig_ral/viability_planar.npz)
"""
import numpy as np, math, os
L1, L2, L3 = 0.40, 0.35, 0.30
QLO = np.radians([-120.0, 5.0, -150.0]); QHI = np.radians([120.0, 165.0, 150.0])
QD_MAX = np.array([0.5, 0.5, 0.8])            # rad/s (slow joints: posture choices commit)
V = 0.20; DT = 0.05; DS = V * DT              # m/s, s, m
THETA_MAX = math.radians(30.0)
ALPHA, M_SAFE, TAU, EPS = 10.0, 0.1, 0.1, 0.3
COLL_SCALE = 0.05
PSI = np.radians(np.arange(-180.0, 180.0, 0.25)); NP = len(PSI); DPSI = PSI[1] - PSI[0]


def ik(px, py, psi):
    wx, wy = px - L3 * np.cos(psi), py - L3 * np.sin(psi)
    r2 = wx ** 2 + wy ** 2; c2 = (r2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
    ok = np.abs(c2) <= 1.0
    q2 = np.arccos(np.clip(c2, -1, 1))
    q1 = np.arctan2(wy, wx) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    q3 = (psi - q1 - q2 + np.pi) % (2 * np.pi) - np.pi
    return np.stack([q1, q2, q3], -1), ok


def fk_pts(q):
    q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2]
    p1 = np.stack([L1 * np.cos(q1), L1 * np.sin(q1)], -1)
    p2 = p1 + np.stack([L2 * np.cos(q1 + q2), L2 * np.sin(q1 + q2)], -1)
    p3 = p2 + np.stack([L3 * np.cos(q1 + q2 + q3), L3 * np.sin(q1 + q2 + q3)], -1)
    return np.zeros_like(p1), p1, p2, p3


def seg_dist(a, b, c):
    ab = b - a; t = np.clip(((c - a) * ab).sum(-1) / (ab * ab).sum(-1).clip(1e-12), 0, 1)
    return np.linalg.norm(a + t[..., None] * ab - c, axis=-1)


def jac(q):
    q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2]
    s1, c1 = np.sin(q1), np.cos(q1); s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2); s123, c123 = np.sin(q1 + q2 + q3), np.cos(q1 + q2 + q3)
    J = np.zeros(q.shape[:-1] + (3, 3))
    J[..., 0, 0] = -L1 * s1 - L2 * s12 - L3 * s123; J[..., 0, 1] = -L2 * s12 - L3 * s123; J[..., 0, 2] = -L3 * s123
    J[..., 1, 0] = L1 * c1 + L2 * c12 + L3 * c123; J[..., 1, 1] = L2 * c12 + L3 * c123; J[..., 1, 2] = L3 * c123
    J[..., 2, :] = 1.0
    return J


class Model:
    def __init__(self, x0, L, psi_ref0, kappa, obs_c, obs_r):
        self.x0 = np.asarray(x0, float); self.L = L; self.psi_ref0 = psi_ref0; self.kappa = kappa; self.obs_c = np.asarray(obs_c, float); self.obs_r = obs_r
        self.NS = int(round(L / DS)) + 1; self.S = np.arange(self.NS) * DS
        SS, PP = np.meshgrid(self.S, PSI, indexing='ij')
        self.M, self.ULO, self.UHI, self.F, _ = self.margins(SS, PP)
        self.dM_ds = np.gradient(self.M, DS, axis=0); self.dM_dpsi = np.gradient(self.M, DPSI, axis=1)
        self.K = self.kernel()
        act = self.M < EPS
        g = self.dM_dpsi * act; pos = (g > 1e-9).any(-1); neg = (g < -1e-9).any(-1); zero = (act & (np.abs(self.dM_dpsi) <= 1e-9)).any(-1)
        self.w0 = act.any(-1) & ((pos & neg) | zero)
        umid = 0.5 * (self.ULO + self.UHI); uhalf = 0.5 * (self.UHI - self.ULO); best = np.full(self.F.shape, -np.inf)
        for t in np.linspace(-1, 1, 81):
            u = umid + t * uhalf
            slack = np.where(act, self.dM_dpsi * u[..., None] + self.dM_ds * V + ALPHA * (self.M - M_SAFE), np.inf).min(-1)
            best = np.maximum(best, slack)
        self.c = best; self.c_neg = act.any(-1) & (best < 0)

    def margins(self, s, psi):
        px = self.x0[0] + s; py = np.broadcast_to(self.x0[1], np.shape(s))
        q, ok = ik(px, py, psi)
        m_jl = (np.minimum(q - QLO, QHI - q) / (0.1 * (QHI - QLO))).min(-1)
        dpsi = (psi - (self.psi_ref0 + self.kappa * s) + np.pi) % (2 * np.pi) - np.pi
        m_cone = (THETA_MAX - np.abs(dpsi)) / THETA_MAX
        p0, p1, p2, p3 = fk_pts(q)
        d = np.minimum(np.minimum(seg_dist(p0, p1, self.obs_c), seg_dist(p1, p2, self.obs_c)), seg_dist(p2, p3, self.obs_c))
        m_obs = (d - self.obs_r) / COLL_SCALE
        J = jac(q); Jinv = np.linalg.inv(J + 1e-9 * np.eye(3))
        a = Jinv @ np.array([V, 0.0, 0.0]); b = Jinv[..., :, 2]
        lo = np.full(np.shape(s), -np.inf); hi = np.full(np.shape(s), np.inf)
        for i in range(3):
            bi = b[..., i]; ai = a[..., i]; bs = np.where(np.abs(bi) < 1e-9, 1e-9, bi)
            l1 = (-QD_MAX[i] - ai) / bs; l2 = (QD_MAX[i] - ai) / bs
            bad = (np.abs(bi) < 1e-9) & (np.abs(ai) > QD_MAX[i])
            lo = np.maximum(lo, np.where(bad, np.inf, np.minimum(l1, l2))); hi = np.minimum(hi, np.where(bad, -np.inf, np.maximum(l1, l2)))
        m = np.stack([m_jl, m_cone, m_obs], -1)
        feas = ok & (m >= 0).all(-1) & (hi >= lo)
        return m, lo, hi, feas, q

    def kernel(self):
        K = np.zeros_like(self.F); K[-1] = self.F[-1]; j = np.arange(NP)
        for i in range(self.NS - 2, -1, -1):
            cs = np.concatenate([[0], np.cumsum(K[i + 1].astype(np.int64))])
            jlo = np.clip(np.ceil(j + self.ULO[i] * DT / DPSI - 1e-9).astype(int), 0, NP - 1); jhi = np.clip(np.floor(j + self.UHI[i] * DT / DPSI + 1e-9).astype(int), 0, NP - 1)
            K[i] = self.F[i] & (jhi >= jlo) & ((cs[np.maximum(jhi + 1, jlo)] - cs[jlo]) > 0) & (self.UHI[i] >= self.ULO[i])
        return K

    def run_law(self, law, j0):
        """Memoryless law from (s=0, psi=PSI[j0]); returns (reached, s_fail, s_left_K, s_w0, s_cneg)."""
        psi = PSI[j0]; s_left = s_w = s_c = np.nan; inK = True
        for i in range(self.NS - 1):
            s = self.S[i]; m, lo, hi, feas, q = self.margins(s, psi)
            if not feas:
                return False, s, s_left, s_w, s_c
            j = int(np.clip(np.round((psi - PSI[0]) / DPSI), 0, NP - 1))
            if inK and not self.K[i, j]:
                s_left = s; inK = False
            if np.isnan(s_w) and self.w0[i, j]:
                s_w = s
            if np.isnan(s_c) and self.c_neg[i, j]:
                s_c = s
            dmp = self.dM_dpsi[i, j]; dms = self.dM_ds[i, j]
            if law == 'margin':
                wgt = np.exp(-m / TAU); wgt /= wgt.sum(); gsum = (wgt * dmp).sum()
                u_cmd = float(np.clip(hi if gsum > 0 else lo, lo, hi))
                lo_f, hi_f = lo, hi
                for kk in range(3):
                    if m[kk] < EPS and abs(dmp[kk]) > 1e-9:
                        bnd = (-ALPHA * (m[kk] - M_SAFE) - dms[kk] * V) / dmp[kk]
                        if dmp[kk] > 0: lo_f = max(lo_f, bnd)
                        else: hi_f = min(hi_f, bnd)
                if lo_f <= hi_f:
                    u = float(np.clip(u_cmd, lo_f, hi_f))
                else:
                    uu = np.linspace(lo, hi, 41); sl = np.min([np.where(m[kk] < EPS, dmp[kk] * uu + dms[kk] * V + ALPHA * (m[kk] - M_SAFE), np.inf) for kk in range(3)], 0)
                    u = float(uu[np.argmax(sl)])
            elif law == 'viable':
                jlo = int(np.clip(np.ceil(j + lo * DT / DPSI - 1e-9), 0, NP - 1)); jhi = int(np.clip(np.floor(j + hi * DT / DPSI + 1e-9), 0, NP - 1))
                cand = np.arange(jlo, jhi + 1); ok = self.K[i + 1, cand] if jhi >= jlo else np.zeros(0, bool)
                if not ok.any():
                    return False, s, s_left, s_w, s_c
                nonv = np.nonzero(~self.K[i + 1])[0]
                depth = np.abs(cand[ok][:, None] - nonv[None, :]).min(1) if len(nonv) else np.zeros(ok.sum())
                jn = cand[ok][np.argmax(depth)]; u = (PSI[jn] - psi) / DT
            # move on the grid with exactly the transition set the kernel used: target cell = current + trunc(u dt / dpsi), inside [jlo, jhi]
            jlo_t = int(np.clip(np.ceil(j + lo * DT / DPSI - 1e-9), 0, NP - 1)); jhi_t = int(np.clip(np.floor(j + hi * DT / DPSI + 1e-9), 0, NP - 1))
            jt = int(np.clip(j + np.trunc(u * DT / DPSI), min(jlo_t, jhi_t), max(jlo_t, jhi_t))); psi = PSI[jt]
        m, lo, hi, feas, q = self.margins(self.S[-1], psi)
        return bool(feas), self.S[-1], s_left, s_w, s_c

    def analyse(self, name):
        F, K = self.F, self.K; nonv = F & ~K
        lines = [f'[{name}] grid {self.NS} x {NP}; feasible {F.mean():.3f}, viable {K.mean():.3f}, feasible-but-not-viable {nonv.mean():.3f}; F(0) {F[0].sum()} angles, K(0) {K[0].sum()} angles']
        for cname, cert in (('w=0 (Gordan, null space only)', self.w0), ('c<0 (compatibility, drift+bounds)', self.c_neg)):
            tp = (cert & nonv).sum(); fp = (cert & K).sum()
            lines.append(f'  {cname:38s}: fires on {cert[F].mean():.3f} of feasible states; recall of non-viable {tp / max(nonv.sum(), 1):.3f}; false-alarm rate (flag & viable) {fp / max(cert[F].sum(), 1):.3f}')
        starts = np.nonzero(F[0])[0]; res = {}
        for law in ('margin', 'viable'):
            out = [self.run_law(law, j) for j in starts]; succ = np.array([o[0] for o in out]); inK0 = K[0, starts]; res[law] = (succ, out)
            lines.append(f'  law {law:7s}: starts {len(starts)} (in K(0): {inK0.sum()}); success {succ.mean():.3f}; given viable start {succ[inK0].mean() if inK0.any() else float("nan"):.3f}; given non-viable start {succ[~inK0].mean() if (~inK0).any() else float("nan"):.3f}')
        succ, out = res['margin']; inK0 = K[0, starts]; ctrl = inK0 & ~succ
        sf = np.array([o[1] for o in out], float); sl = np.array([o[2] for o in out], float); sw = np.array([o[3] for o in out], float); sc = np.array([o[4] for o in out], float)
        lines.append(f'  margin law attribution: infeasible starts {(~inK0).sum()}, control failures {ctrl.sum()}, successes {succ.sum()}')
        if ctrl.any():
            dl = (sf - sl)[ctrl] / V; dw = (sf - sw)[ctrl] / V; dc = (sf - sc)[ctrl] / V
            lines.append(f'    control failures: time from leaving K to failure: median {np.nanmedian(dl):.2f} s (p25 {np.nanpercentile(dl, 25):.2f}, p75 {np.nanpercentile(dl, 75):.2f})')
            lines.append(f'    w=0 fired before failure in {np.isfinite(dw).mean():.2f}; when it fired, {np.nanmedian(dw):.2f} s before failure; before leaving K in {((sw <= sl) & np.isfinite(sw))[ctrl].mean():.2f}')
            lines.append(f'    c<0 fired before failure in {np.isfinite(dc).mean():.2f}; when it fired, {np.nanmedian(dc):.2f} s before failure; before leaving K in {((sc <= sl) & np.isfinite(sc))[ctrl].mean():.2f}')
        return lines, dict(S=self.S, F=F, K=K, w0=self.w0, c_neg=self.c_neg, M=self.M, starts=starts, succ=succ, inK0=inK0, sf=sf, sl=sl, sw=sw, sc=sc, succ_viable=res['viable'][0],
                           obs_c=self.obs_c, obs_r=self.obs_r, x0=self.x0, L=self.L, kappa=self.kappa, psi_ref0=self.psi_ref0)


if __name__ == '__main__':
    os.makedirs('reports/fig_ral', exist_ok=True); saved = {}
    base = dict(x0=(0.10, 0.40), L=0.70, psi_ref0=math.radians(105), kappa=math.radians(-60))
    # sweep obstacle placements; keep the ones where the start set splits into viable and non-viable parts
    sweep = []
    for cx in (0.26, 0.28, 0.30, 0.32, 0.34):
        for cy in (0.03, 0.05, 0.07):
            for rr in (0.02, 0.03):
                md = Model(**base, obs_c=(cx, cy), obs_r=rr); k0, f0 = int(md.K[0].sum()), int(md.F[0].sum())
                sweep.append((min(k0, f0 - k0), cx, cy, rr, k0, f0)); print(f'sweep obstacle ({cx:.2f},{cy:.2f}) r{rr:.2f}: F(0) {f0} K(0) {k0}', flush=True)
    sweep.sort(reverse=True)
    cases = [('A no obstacle', dict(base, obs_c=(9.0, 9.0), obs_r=0.01)), ('T fast turn', dict(base, kappa=math.radians(-120), obs_c=(9.0, 9.0), obs_r=0.01))]
    for _, cx, cy, rr, k0, f0 in sweep[:2]:
        cases.append((f'O obstacle ({cx:.2f},{cy:.2f}) r{rr:.2f}', dict(base, obs_c=(cx, cy), obs_r=rr)))
    for name, kw in cases:
        md = Model(**kw); lines, data = md.analyse(name); print('\n'.join(lines), flush=True)
        for k, v in data.items():
            saved[name.split()[0] + '/' + k] = v
    np.savez_compressed('reports/fig_ral/viability_planar.npz', **saved); print('wrote reports/fig_ral/viability_planar.npz')
