"""Reference route 2 for feasibility witnesses: whole-path optimisation (plan, section 9).  Not a baseline and not the method.

All configurations along the path are optimised together, the first one included (the start is a free variable).  Unknowns: the
joint vectors at knots about 1 cm apart along the target path.  Every iteration takes one Adam step on
    sum |q_{k+1} - q_k|^2  +  penalties of the cone, the joint range, the non-contact clearance and the tool-table distance
                               (quadratic, switched on inside a buffer before each bound)
and then puts every knot back onto its target point by one Newton step (the tool point is an equality kept by retraction, not a
penalty).  Coarse to fine: every fourth knot first, then all, until one of the paths has every knot inside all bounds or the time budget ends.  Several initial paths are optimised in one batch; an initial path
is a legal configuration at the first point carried along the knots by minimum-norm tracking and clamped to the joint range
(no margin rule, no correction layer, nothing of the one-step controller).  The result is refined to the path samples (linear
interpolation between the knots, Newton projection onto every sample) and handed to the common verifier, which alone decides.
    solve(model, req, starts) -> list of (S, Q) of the initial paths that end inside all bounds (best first), info
"""
import math, time
import numpy as np, torch
from . import gen as G

OPT = dict(n_start=32, knot=0.01, max_knots=200, it_coarse=120, it_fine=1000, check=25, lr=0.02, w_cone=2e3, w_q=2e3, w_c=2e4, buf_cone=0.2, buf_q=0.06, buf_c=0.01, buf_t=0.003, budget=10.0)


def _pinv(Jp):
    return Jp.transpose(1, 2) @ torch.linalg.inv(Jp @ Jp.transpose(1, 2) + 1e-10 * torch.eye(3, device=Jp.device, dtype=Jp.dtype))


@torch.no_grad()
def _retract(model, q, p, n=1):
    """Newton steps of q (N,7) onto the tool points p (N,3)."""
    for _ in range(n):
        pp, _, J, _ = model.kin.tcp_fk_jac(q); q = q + (_pinv(J[:, :3]) @ (p - pp).unsqueeze(-1)).squeeze(-1)
    return q


def _far(q, n):
    """Indices of n rows of q chosen by farthest-point selection (the first row first)."""
    idx = [0]; d = np.linalg.norm(q - q[0], axis=1)
    while len(idx) < min(n, len(q)):
        j = int(d.argmax()); idx.append(j); d = np.minimum(d, np.linalg.norm(q - q[j], axis=1))
    return np.array(idx)


def solve(model, req, starts, **opt):
    o = dict(OPT); o.update(opt); t0 = time.perf_counter(); dev, dt = model.dev, model.dt; info = dict(n_start=0, t=0.0, ended='no start')
    if len(starts) == 0:
        return [], info
    TT = lambda x: torch.as_tensor(np.asarray(x), device=dev, dtype=dt); th = math.radians(req.cone)
    M = int(min(o['max_knots'], max(8, math.ceil(req.length / o['knot'])))); M = 4 * math.ceil(M / 4); sk = np.linspace(0.0, req.length, M + 1); pk = TT(req.at(sk)[0])
    q0 = TT(starts[_far(np.asarray(starts), o['n_start'])]); S_ = q0.shape[0]; info['n_start'] = S_
    with torch.no_grad():          # initial paths: minimum-norm tracking along the knots, clamped to the joint range
        X = [q0]
        for k in range(1, M + 1):
            X.append(_retract(model, X[-1], pk[k].expand(S_, 3), 2).clamp(model.lo + 1e-3, model.hi - 1e-3))
        X = torch.stack(X, 1)

    def penalties(q):
        pc = model.pack(q, grad=False); dq = torch.minimum(q - model.lo, model.hi - q)
        return (o['w_cone'] * torch.relu(pc['ang'] - (1 - o['buf_cone']) * th) ** 2 + o['w_q'] * (torch.relu(o['buf_q'] - dq) ** 2).sum(1)
                + o['w_c'] * (torch.relu(o['buf_c'] - pc['clear']) ** 2 + torch.relu(o['buf_t'] - pc['tool']) ** 2))

    n_in = 0
    for step, its in ((4, o['it_coarse']), (1, o['it_fine'])):
        ks = np.arange(0, M + 1, step); Y = X[:, ks].clone().requires_grad_(True); P = pk[ks].unsqueeze(0).expand(S_, len(ks), 3).reshape(-1, 3); adam = torch.optim.Adam([Y], lr=o['lr'])
        for it in range(its):
            adam.zero_grad(); loss = ((Y[:, 1:] - Y[:, :-1]) ** 2).sum() * (len(ks) / 50.0) + penalties(Y.reshape(-1, 7)).sum(); loss.backward(); adam.step()
            with torch.no_grad():
                Y.copy_(_retract(model, Y.reshape(-1, 7), P, 1).view_as(Y).clamp(model.lo + 1e-4, model.hi - 1e-4))
            if time.perf_counter() - t0 > o['budget'] - 0.6:          # the refinement and the test below need about half a second
                break
            if step == 1 and it % o['check'] == o['check'] - 1:          # the fine stage stops once one of the paths has every knot inside all bounds
                with torch.no_grad():
                    if bool(model.legal(Y.reshape(-1, 7), req.cone).view(S_, -1).all(1).any()):
                        n_in += 1
                        if n_in >= 2:
                            break
        Y = Y.detach()
        if step > 1:          # to all knots: linear interpolation in the progress, then onto the target points
            f = torch.as_tensor(np.interp(np.arange(M + 1), ks, np.arange(len(ks))), device=dev, dtype=dt); i0 = f.floor().long().clamp_max(len(ks) - 2); w = (f - i0).view(1, -1, 1)
            X = (1 - w) * Y[:, i0] + w * Y[:, i0 + 1]; X = _retract(model, X.reshape(-1, 7), pk.unsqueeze(0).expand(S_, M + 1, 3).reshape(-1, 3), 2).view(S_, M + 1, 7)
        else:
            X = Y
    # refinement to the path samples and the generator-side test of every sample
    ss = req.sample(); ps = TT(req.at(ss)[0]); f = torch.as_tensor(np.interp(ss, sk, np.arange(M + 1)), device=dev, dtype=dt); i0 = f.floor().long().clamp_max(M - 1); w = (f - i0).view(1, -1, 1)
    with torch.no_grad():
        Q = (1 - w) * X[:, i0] + w * X[:, i0 + 1]; N = len(ss); Q = _retract(model, Q.reshape(-1, 7), ps.unsqueeze(0).expand(S_, N, 3).reshape(-1, 3), 3)
        ok = model.legal(Q, req.cone).view(S_, N); pp = model.kin.tcp_fk_jac(Q)[0]; ok &= ((pp - ps.unsqueeze(0).expand(S_, N, 3).reshape(-1, 3)).norm(dim=1) < 1e-5).view(S_, N)
        Q = Q.view(S_, N, 7); good = ok.all(1); frac = ok.float().mean(1)
    with torch.no_grad():          # which bound the best path misses (for the record of a request without a witness)
        b = int(frac.argmax()); qb = Q[b]; pc = model.pack(qb, grad=False)
        info['miss'] = dict(cone=int((pc['ang'] > th - G.EPS_ANG).sum()), joint=int(((qb < model.lo + G.EPS_Q) | (qb > model.hi - G.EPS_Q)).any(1).sum()), clearance=int((pc['clear'] < G.EPS_C).sum()), tool=int((pc['tool'] < G.EPS_C).sum()), samples=N)
    order = torch.argsort(frac, descending=True).cpu().numpy(); info.update(t=time.perf_counter() - t0, ended='ok', knots=M + 1, n_good=int(good.sum()), best_frac=float(frac.max()))
    return [(ss, Q[i].cpu().numpy()) for i in order if bool(good[i])], info
