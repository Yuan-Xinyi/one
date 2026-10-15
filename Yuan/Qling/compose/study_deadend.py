"""Is a local dead end announced before it happens?  Along clipped progress-law trajectories record, per step,
the ascent width with the progress direction included (w_phi) and the progress rate; then look at the steps
before each failure: how long before the end does w_phi fall below a threshold, and does it decline gradually
(a warning window) or collapse in one step?  Also: for successful episodes, how low does w_phi get.
    python -m compose.study_deadend  [--fams ...] [--n 512]
Writes reports/fig_ral/deadend.npz for the figure.
"""
import argparse, numpy as np, torch
from compose.env import ComposeEnv, ComposeConfig
from compose.study_ineq import width   # noqa: E402  (importing study_ineq runs its tables once; acceptable for a pilot)
dev = 'cuda'
ap = argparse.ArgumentParser(); ap.add_argument('--fams', nargs='*', default=['pen_plane_cone_obs', 'pen_plane_cone_obs_wall_band', 'brush_line_cone_obs_wall', 'brush_line_cone_obs_wall_band'])
ap.add_argument('--n', type=int, default=512); ap.add_argument('--eps', type=float, default=0.3); ap.add_argument('--thr', type=float, default=0.05)
args = ap.parse_args()
out = {}
for fam in args.fams:
    env = ComposeEnv(ComposeConfig(n_envs=args.n, seed=4242, families=[fam], ineq_obs='topk', obs_drift=True, ineq_clip=True))
    env.gen.manual_seed(4242); env.reset()
    W = []; K = []; PR = []; AL = []; phi_prev = None
    with torch.no_grad():
        for t in range(env.cfg.max_steps):
            P, Ap, A, res, x0, mc, gc, dc = env._cache
            alive = ~env.done_persistent & ~env.succ_latch
            near = env.ch_act & (mc < args.eps)
            pg = (P.unsqueeze(1) @ gc.unsqueeze(-1)).squeeze(-1)
            gh = pg / pg.norm(dim=-1, keepdim=True).clamp_min(1e-6) * near.unsqueeze(-1).float()
            p, R, J = env._fk(env.q); gphi, _ = env._grad_phi(p, R, J)
            dphi = (P @ gphi.unsqueeze(-1)).squeeze(-1); dphi = dphi / dphi.norm(dim=1, keepdim=True).clamp_min(1e-6)
            wp = width(torch.cat([gh, dphi.unsqueeze(1)], 1))
            phi = env._phi_of(x0[:, 0]) if x0.dim() == 3 else env._phi_of(x0)
            W.append(wp.clone()); K.append(near.sum(1)); AL.append(alive.clone()); PR.append(phi.clone())
            a = torch.cat([dphi / dphi.abs().amax(dim=1, keepdim=True).clamp_min(1e-6), torch.ones((args.n, 1), device=dev)], 1)
            obs, r, term, trunc, info = env.step(a, auto_reset=False)
            if env.done_persistent.all():
                break
    W = torch.stack(W, 1).cpu().numpy(); K = torch.stack(K, 1).cpu().numpy(); AL = torch.stack(AL, 1).cpu().numpy(); PR = torch.stack(PR, 1).cpu().numpy()
    succ = env.succ_latch.cpu().numpy(); T = AL.sum(1)                      # alive steps per episode
    fail = ~succ
    # per failed episode: steps between the first w_phi < thr (with k>=1) and the end; and the w_phi profile over the last 30 steps
    lead = []; prof = []; stalled = []
    for i in np.nonzero(fail)[0]:
        n = int(T[i]); w = W[i, :n]; k = K[i, :n]
        lowmask = (w < args.thr) & (k >= 1)
        if lowmask[-1]:                       # the final contiguous low run: when did the terminal dead end begin?
            j = n - 1
            while j > 0 and lowmask[j - 1]:
                j -= 1
            lead.append(n - j)
        else:
            lead.append(-1)
        prof.append(np.pad(w[-30:], (max(0, 30 - n), 0), constant_values=np.nan))
        dp = np.diff(PR[i, :n]) if n > 1 else np.zeros(1)
        stalled.append(float(np.mean(np.abs(dp[-10:]) < 1e-4)) if n > 10 else 0.0)   # fraction of the last 10 steps with no progress
    lead = np.array(lead); prof = np.array(prof) if len(prof) else np.zeros((0, 30)); stalled = np.array(stalled)
    # transition time: from the last step with w_phi >= 0.2 (healthy) to the start of the final low run
    trans = []
    for i, j in zip(np.nonzero(fail)[0], lead):
        n = int(T[i]); w = W[i, :n]
        if j <= 0 or stalled[np.nonzero(fail)[0].tolist().index(i)] <= 0.8:
            continue
        start = n - j; healthy = np.nonzero(w[:start] >= 0.2)[0]
        trans.append(start - healthy[-1] if len(healthy) else start)
    trans = np.array(trans)
    minw_succ = np.array([np.nanmin(np.where(K[i, :T[i]] >= 1, W[i, :T[i]], np.nan)) if (K[i, :T[i]] >= 1).any() else np.nan for i in np.nonzero(succ)[0]])
    st = stalled > 0.8; announced = lead > 0
    la = lead[st & announced]
    print(f'{fam:32s} success {succ.mean():.3f} | failures {fail.sum():4d}: stalled {st.mean():.2f} (died {1 - st.mean():.2f}); of stalled, ending in w_phi<{args.thr}: {announced[st].mean() if st.any() else 0:.2f}; '
          f'final low run length [steps]: median {np.median(la) if la.size else 0:.0f} p25 {np.percentile(la, 25) if la.size else 0:.0f} p75 {np.percentile(la, 75) if la.size else 0:.0f} '
          f'| successes: min w_phi median {np.nanmedian(minw_succ):.2f}, ever < {args.thr}: {np.nanmean(minw_succ < args.thr):.2f}', flush=True)
    print(f'    transition healthy(w>=0.2) -> dead end (w<{args.thr}) [steps of {env.cfg.dt:.2f}s]: median {np.median(trans) if trans.size else 0:.0f} p25 {np.percentile(trans, 25) if trans.size else 0:.0f} p75 {np.percentile(trans, 75) if trans.size else 0:.0f}; '
          f'dead end begins at step median {np.median(T[fail][ (stalled > 0.8) & (lead > 0)] - lead[(stalled > 0.8) & (lead > 0)]) if ((stalled > 0.8) & (lead > 0)).any() else 0:.0f}', flush=True)
    out[fam + '/W'] = W; out[fam + '/K'] = K; out[fam + '/T'] = T; out[fam + '/trans'] = trans
    out[fam + '/prof'] = prof; out[fam + '/lead'] = lead; out[fam + '/minw_succ'] = minw_succ; out[fam + '/stalled'] = stalled; out[fam + '/succ'] = succ
np.savez_compressed('reports/fig_ral/deadend.npz', **out); print('wrote reports/fig_ral/deadend.npz')
