"""Reference route 3 for feasibility witnesses: beam search over the self-motion (plan, section 9).  Not a baseline and not the
method; it uses no margin rule and no correction layer.

Layers about 1 cm of path apart.  A node is a configuration with the tool point on its layer's target point that passes the
start test with small inner buffers.  Every node of a layer gets B children on the next layer: the minimum-norm tracking step
alone, and the tracking step plus a random step in the null space of the position Jacobian (up to DQ in the largest joint),
each corrected onto the target point by Newton steps.  The legal children are thinned to at most K: one per cell of a coarse
grid in joint space (the one with the largest smallest margin), and, if cells remain free, the others by margin.  The first
layer is a pool of legal start configurations (its own sampling budget).  A path is read back from a node of the last layer
through the stored parents, refined to the path samples (linear interpolation, Newton projection) and handed to the common
verifier, which alone decides.
    solve(model, req, starts) -> list of (S, Q) (several different end nodes), info
"""
import math, time
import numpy as np, torch
from . import gen as G

BEAM = dict(K=512, B=8, wp=0.01, dq=0.15, cell=0.35, buf_cone=0.03, buf_c=0.002, n_out=8, budget=10.0, seed=0)


@torch.no_grad()
def solve(model, req, starts, **opt):
    o = dict(BEAM); o.update(opt); t0 = time.perf_counter(); dev, dt = model.dev, model.dt; info = dict(layers=0, reached=0.0, t=0.0, n_end=0)
    if len(starts) == 0:
        return [], info
    TT = lambda x: torch.as_tensor(np.asarray(x), device=dev, dtype=dt); th = math.radians(req.cone); gen = torch.Generator(device=dev).manual_seed(o['seed'])
    M = max(2, math.ceil(req.length / o['wp'])); sk = np.linspace(0.0, req.length, M + 1); pk = TT(req.at(sk)[0]); I7 = torch.eye(7, device=dev, dtype=dt)
    lo, hi = model.lo + 1e-3, model.hi - 1e-3; base = torch.tensor([20 ** j for j in range(7)], device=dev, dtype=torch.long)

    def newton(q, p, n=2):
        for _ in range(n):
            pp, _, J, _ = model.kin.tcp_fk_jac(q); Jp = J[:, :3]; q = q + (Jp.transpose(1, 2) @ torch.linalg.solve(Jp @ Jp.transpose(1, 2) + 1e-10 * torch.eye(3, device=dev, dtype=dt), (p - pp).unsqueeze(-1))).squeeze(-1)
        return q

    def test(q, p):          # legal with the inner buffers; the smallest normalised margin as the score
        ok = torch.zeros(q.shape[0], dtype=torch.bool, device=dev); sc = torch.zeros(q.shape[0], device=dev, dtype=dt)
        for a in range(0, q.shape[0], 4096):
            qq = q[a:a + 4096]; pc = model.pack(qq, grad=False); jm = torch.minimum(qq - lo, hi - qq).amin(1)
            ok[a:a + 4096] = (jm > 0) & (pc['ang'] <= (1 - o['buf_cone']) * th - G.EPS_ANG) & (pc['clear'] >= o['buf_c']) & (pc['tool'] >= G.EPS_C) & ((pc['p'] - p[a:a + 4096]).norm(dim=1) < 1e-6)
            sc[a:a + 4096] = torch.minimum(torch.minimum((th - pc['ang']) / th, pc['clear'] / 0.05), torch.minimum(qq - model.lo, model.hi - qq).div(model.half * 0.1).amin(1))
        return ok, sc

    q = newton(TT(starts[:o['K']]), pk[0].expand(min(len(starts), o['K']), 3), 3); ok, _ = test(q, pk[0].expand(q.shape[0], 3)); q = q[ok]; layers = [q]; parents = [None]
    for k in range(1, M + 1):
        if q.shape[0] == 0 or time.perf_counter() - t0 > o['budget'] - 0.5:
            break
        n = q.shape[0]; pp, _, J, _ = model.kin.tcp_fk_jac(q); Jp = J[:, :3]; Jpi = Jp.transpose(1, 2) @ torch.linalg.inv(Jp @ Jp.transpose(1, 2) + 1e-10 * torch.eye(3, device=dev, dtype=dt))
        step = (Jpi @ (pk[k] - pp).unsqueeze(-1)).squeeze(-1); Pn = I7 - Jpi @ Jp
        z = torch.randn((n, o['B'], 7), device=dev, dtype=dt, generator=gen); d = (Pn.unsqueeze(1) @ z.unsqueeze(-1)).squeeze(-1)
        d = d / d.abs().amax(-1, keepdim=True).clamp_min(1e-9) * (o['dq'] * (0.2 + 0.8 * torch.rand((n, o['B'], 1), device=dev, dtype=dt, generator=gen))); d[:, 0] = 0.0
        ch = (q.unsqueeze(1) + step.unsqueeze(1) + d).reshape(-1, 7); par = torch.arange(n, device=dev).repeat_interleave(o['B']); tgt = pk[k].expand(ch.shape[0], 3)
        ch = newton(ch, tgt, 2); ok, sc = test(ch, tgt); ch, par, sc = ch[ok], par[ok], sc[ok]
        if ch.shape[0] > o['K']:          # thinning: the best child of every cell of a coarse joint grid first, then the rest by margin
            key = (((ch - model.lo) / o['cell']).floor().long().clamp(0, 19) * base).sum(1); p1 = torch.argsort(sc, descending=True); k2 = key[p1]; p2 = torch.argsort(k2, stable=True); k3 = k2[p2]
            first = torch.ones_like(k3, dtype=torch.bool); first[1:] = k3[1:] != k3[:-1]; best = p1[p2[first]]
            if best.numel() >= o['K']:
                keep = best[torch.randperm(best.numel(), device=dev, generator=gen)[:o['K']]]
            else:
                rest = torch.ones(ch.shape[0], dtype=torch.bool, device=dev); rest[best] = False; others = p1[rest[p1]][:o['K'] - best.numel()]; keep = torch.cat([best, others])
            ch, par = ch[keep], par[keep]
        q = ch; layers.append(q); parents.append(par)
    info.update(layers=len(layers) - 1, of=M, reached=float(sk[len(layers) - 1] if layers[-1].shape[0] else sk[max(len(layers) - 2, 0)]), n_end=int(layers[-1].shape[0]) if len(layers) == M + 1 else 0)
    out = []
    if len(layers) == M + 1 and layers[-1].shape[0]:
        ends = torch.randperm(layers[-1].shape[0], device=dev, generator=gen)[:o['n_out']]; ss = req.sample(); ps = TT(req.at(ss)[0])
        for e in ends.tolist():
            chain = []; j = e
            for k in range(M, -1, -1):
                chain.append(layers[k][j]); j = int(parents[k][j]) if k > 0 else 0
            Qw = torch.stack(chain[::-1]).cpu().numpy(); Q = newton(TT(np.stack([np.interp(ss, sk, Qw[:, c]) for c in range(7)], 1)), ps, 3)
            if bool(model.legal(Q, req.cone).all()):
                out.append((ss, Q.cpu().numpy()))
    info['t'] = time.perf_counter() - t0; info['n_out'] = len(out)
    return out, info
