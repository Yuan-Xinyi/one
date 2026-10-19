"""Independent check of the ascent-width implementation (compose/study_ineq.width: 60 projected-gradient steps
on the simplex) against an exact linear program:  w = max_{|v|_inf <= 1? no: |v|_2 <= 1} min_i g_i . v
is computed here as the distance from the origin to the convex hull of the g_i, solved exactly as a QP
(min |G^T lam|^2, lam in simplex) with OSQP, and the Gordan test (0 in the convex hull) as an LP feasibility
problem with scipy.  Random instances plus the states recorded by study_deadend.
    python -m compose.check_width_lp
"""
import numpy as np, torch
from scipy.optimize import linprog
import qpsolvers
from compose.study_ineq import width   # noqa: E402 (imports run the study tables once)


def hull_dist_exact(G):
    """min_{lam in simplex} |G^T lam|  (G: k x n, rows assumed unit as in width()): OSQP, cross-checked with SLSQP; the
    smaller feasible value is returned (both are upper bounds of the true minimum, the tighter one is the more exact)."""
    from scipy.optimize import minimize
    k = G.shape[0]
    P = G @ G.T + 1e-10 * np.eye(k); q = np.zeros(k)
    best = np.inf
    lam = qpsolvers.solve_qp(P, q, A=np.ones((1, k)), b=np.array([1.0]), lb=np.zeros(k), solver='osqp', eps_abs=1e-10, eps_rel=1e-10, max_iter=50000)
    if lam is not None:
        lam = np.clip(lam, 0, None); lam /= lam.sum(); best = min(best, float(np.linalg.norm(G.T @ lam)))
    for start in (np.ones(k) / k, np.eye(k)[np.argmin(np.linalg.norm(G, axis=1))]):
        r = minimize(lambda l: float(l @ P @ l), start, bounds=[(0, 1)] * k, constraints=[{'type': 'eq', 'fun': lambda l: l.sum() - 1}], method='SLSQP', options={'ftol': 1e-14, 'maxiter': 500})
        l = np.clip(r.x, 0, None); l /= l.sum(); best = min(best, float(np.linalg.norm(G.T @ l)))
    return best


def gordan_lp(G):
    """Exact Gordan test: exists lam >= 0, sum lam = 1, G^T lam = 0 ?  (LP feasibility)."""
    k, n = G.shape
    res = linprog(np.zeros(k), A_eq=np.vstack([G.T, np.ones((1, k))]), b_eq=np.concatenate([np.zeros(n), [1.0]]), bounds=[(0, None)] * k, method='highs')
    return res.status == 0


rng = np.random.default_rng(0); errs = []; agree = 0; tot = 0
for trial in range(400):
    n = 7; k = rng.integers(2, 6)
    G = rng.standard_normal((k, n))
    if trial % 4 == 0:      # make a positively dependent instance on purpose
        G[-1] = -(rng.random(k - 1) @ G[:-1]) * rng.random()
    G = G / np.linalg.norm(G, axis=1, keepdims=True)      # width() assumes unit rows
    w_fast = float(width(torch.as_tensor(G[None], dtype=torch.float32, device='cuda'))[0])
    w_ex = hull_dist_exact(G)
    errs.append(abs(w_fast - w_ex)); tot += 1; agree += int((w_fast < 0.05) == (w_ex < 0.05))
    g_lp = gordan_lp(G)
    if (w_ex < 1e-6) != g_lp:
        print('Gordan LP vs hull distance disagree', w_ex, g_lp)
errs = np.array(errs)
print(f'random instances: {tot}; |w_fast - w_exact| max {errs.max():.2e} mean {errs.mean():.2e}; threshold (0.05) decisions agree {agree / tot:.3f}')
# recorded states from the dead-end pilot are margins only (no gradients stored); re-run a short trajectory to compare on real states
from compose.env import ComposeEnv, ComposeConfig
env = ComposeEnv(ComposeConfig(n_envs=256, seed=4242, families=['brush_line_cone_obs_wall_band'], ineq_obs='topk', obs_drift=True, ineq_clip=True))
env.gen.manual_seed(4242); env.reset(); errs2 = []; n_states = 0
with torch.no_grad():
    for t in range(60):
        P, Ap, A, res, x0, mc, gc, dc = env._cache
        near = env.ch_act & (mc < 0.3)
        pg = (P.unsqueeze(1) @ gc.unsqueeze(-1)).squeeze(-1); gh = pg / pg.norm(dim=-1, keepdim=True).clamp_min(1e-6) * near.unsqueeze(-1).float()
        p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J); dphi = (P @ gphi.unsqueeze(-1)).squeeze(-1); dphi = dphi / dphi.norm(dim=1, keepdim=True).clamp_min(1e-6)
        Gt = torch.cat([gh, dphi.unsqueeze(1)], 1); w_fast = width(Gt).cpu().numpy(); Gn = Gt.cpu().numpy()
        for b in range(0, 256, 16):
            rows = Gn[b][np.linalg.norm(Gn[b], axis=1) > 1e-6]
            if len(rows) >= 2:
                errs2.append(abs(w_fast[b] - hull_dist_exact(rows))); n_states += 1
        a = torch.cat([dphi / dphi.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((256, 1), device='cuda')], 1)
        env.step(a, auto_reset=False)
errs2 = np.array(errs2)
print(f'recorded states: {n_states}; |w_fast - w_exact| max {errs2.max():.2e} mean {errs2.mean():.2e}')
