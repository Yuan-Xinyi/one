"""Checks on the recorded DROID data itself (no replay): robot model per site, the recorded joint trajectories against the failure
criteria of the replay, the start configurations, and the gap between commanded and measured tool pose.
    python -m compose.real_data_checks compose/runs/real/droid_part0.npz      # also writes compose/runs/real/part0_model.npz
"""
import sys, math
import numpy as np, torch
from scipy.spatial.transform import Rotation as Rot
import compose.real_replay as rr

z = np.load(sys.argv[1]); q, x, first, length, succ, bld = z['q'].astype(np.float64), z['x'].astype(np.float64), z['first'], z['length'], z['success'], z['building']
E = len(first); ep_of = np.repeat(np.arange(E), length); LIM = rr.LIMITS; HOME = np.array([0, -math.pi / 5, 0, -4 * math.pi / 5, 0, 3 * math.pi / 5, 0])
qs = lambda v: np.quantile(v, [0.5, 0.95, 0.99, 1.0]).round(3)

# ---- 1. robot model per site
norm = np.array([''.join(c for c in b.lower() if c.isalnum()) for b in bld]); model = np.array(['either'] * E, dtype=object); M = 0.3; d = 0.05
ev_p = np.zeros(E, bool); ev_f = np.zeros(E, bool)
for i in range(E):
    a = q[first[i]:first[i] + length[i]]; lo, hi = a.min(0), a.max(0)
    ev_p[i] = (lo[5] < LIM['fr3'][0][5] - 1e-3) or (np.abs(a[:, [0, 4]]) > np.array(LIM['fr3'][1])[[0, 4]] + 1e-3).any() or (hi[3] > LIM['fr3'][1][3] + 1e-3)
    ev_f[i] = (hi[5] > LIM['panda'][1][5] + 1e-3) or (np.abs(a[:, 6]) > LIM['panda'][1][6] + 1e-3).any()
print(f'1. episodes with joint angles outside the FR3 range (hence Panda): {int(ev_p.sum())}; outside the Panda range (hence FR3): {int(ev_f.sum())}; both: {int((ev_p & ev_f).sum())}')
# weaker evidence: DROID keeps 0.3 rad from the limits of its own model, so angles inside the other model's 0.3 rad band also tell the model
for i in range(E):
    a = q[first[i]:first[i] + length[i]]
    wp = (a[:, 5].min() < LIM['fr3'][0][5] + M - d) or (np.abs(a[:, 0]).max() > LIM['fr3'][1][0] - M + d) or (np.abs(a[:, 4]).max() > LIM['fr3'][1][4] - M + d)
    wf = (a[:, 5].max() > LIM['panda'][1][5] - M + d) or (np.abs(a[:, 6]).max() > LIM['panda'][1][6] - M + d)
    ev_p[i] |= wp and not wf; ev_f[i] |= wf and not wp
site = {}
for s in np.unique(norm):
    m = norm == s; p, f = int(ev_p[m].sum()), int(ev_f[m].sum()); site[s] = 'panda' if p > 0 and f == 0 else 'fr3' if f > 0 and p == 0 else 'mixed' if p > 0 and f > 0 else 'either'
for i in range(E):
    model[i] = 'panda' if ev_p[i] and not ev_f[i] else 'fr3' if ev_f[i] and not ev_p[i] else site[norm[i]] if site[norm[i]] in ('panda', 'fr3') else 'either'
u, c = np.unique(model, return_counts=True); print('   model per episode (own evidence, else the site\'s):', dict(zip(u, c.tolist())), '| sites:', {k: sum(1 for v in site.values() if v == k) for k in ('panda', 'fr3', 'mixed', 'either')})
np.savez('compose/runs/real/part0_model.npz', model=model.astype(str))

# ---- 2. the recorded joint trajectories against the failure criteria
rob = {m: rr.Robot(m) for m in ('panda', 'fr3')}
print('2. recorded joint trajectories against the criteria of the replay (episodes passing / evaluated)')
with torch.no_grad():
    mc = torch.cat([rob['panda'].coll.min_margin(rob['panda'].kin.link_transforms(rr.T(q[s:s + 50000]))).double() for s in range(0, len(q), 50000)]).cpu().numpy()
    p, R, _, _ = rob['panda'].kin.tcp_fk_jac(rr.T(q)); fkp = (p.cpu().numpy() - x[:, :3]); fkr = Rot.from_matrix(np.einsum('bji,bjk->bik', R.cpu().numpy(), Rot.from_euler('xyz', x[:, 3:]).as_matrix())).magnitude()
dq = np.diff(q, axis=0) * 15.0; same = ep_of[1:] == ep_of[:-1]; ddq = np.diff(dq, axis=0) * 15.0; same2 = same[1:] & same[:-1]
dt = np.diff(z['time']); print(f'   time step between frames of an episode: min {dt[same].min():.4f} s, max {dt[same].max():.4f} s (nominal {1 / 15:.4f})')
print(f'   measured pose vs forward kinematics of the measured joints: position max {np.abs(fkp).max() * 1e3:.3f} mm, rotation max {np.degrees(fkr.max()):.3f} deg')
print(f'   self-collision margin of the sphere model: min {mc.min():.3f} m')
for m in ('panda', 'fr3'):
    lo, hi = np.array(LIM[m][0]), np.array(LIM[m][1]); qd, qdd = np.array(LIM[m][2]), np.array(LIM[m][3]); use = np.isin(model, [m, 'either'])
    inl = np.array([((q[first[i]:first[i] + length[i]] >= lo) & (q[first[i]:first[i] + length[i]] <= hi)).all() for i in range(E)])
    rv = np.abs(dq) / qd; ra = np.abs(ddq) / qdd; vmax = np.zeros(E); amax = np.zeros(E); np.maximum.at(vmax, ep_of[1:][same], rv[same].max(1)); np.maximum.at(amax, ep_of[2:][same2], ra[same2].max(1))
    print(f'   {m}: joint range {int((inl & use).sum())}/{int(use.sum())}; speed (15 Hz differences / limit) per episode max: median/95%/99%/max {qs(vmax[use])}; acceleration: {qs(amax[use])}; episodes above the speed limit {int((vmax[use] > 1).sum())}, above the acceleration limit {int((amax[use] > 1).sum())}')
step_p = np.linalg.norm(np.diff(x[:, :3], axis=0), axis=1); step_r = (Rot.from_euler('xyz', x[1:, 3:]) * Rot.from_euler('xyz', x[:-1, 3:]).inv()).magnitude()
print(f'   tool motion per frame: position median/95%/99%/max {qs(step_p[same]) * 1e3} mm, rotation {np.degrees(qs(step_r[same]))} deg  (DROID caps the command at 75 mm and 8.6 deg per frame)')

# ---- 3. start configurations
q0 = q[first]; d0 = np.abs(q0 - HOME); print('3. start configurations: mean', q0.mean(0).round(3), 'std', q0.std(0).round(3))
print(f'   largest joint distance to the reset posture {HOME.round(3)}: median/95%/99%/max {qs(d0.max(1))} rad; within 0.1 rad: {np.mean(d0.max(1) < 0.1) * 100:.1f}%, within 0.3 rad: {np.mean(d0.max(1) < 0.3) * 100:.1f}%, within 0.6 rad: {np.mean(d0.max(1) < 0.6) * 100:.1f}%')
x0 = x[first]; print('   start tool position: mean', x0[:, :3].mean(0).round(3), 'std', x0[:, :3].std(0).round(3))

# ---- 9. commanded vs measured tool pose
xc = z['x_cmd'].astype(np.float64); qc = z['q_cmd'].astype(np.float64)
e_now = np.linalg.norm(xc[:, :3] - x[:, :3], axis=1); e_next = np.linalg.norm(xc[:-1, :3] - x[1:, :3], axis=1)
r_next = (Rot.from_euler('xyz', xc[:-1, 3:]) * Rot.from_euler('xyz', x[1:, 3:]).inv()).magnitude()
print(f'9. commanded tool pose minus measured pose of the same frame (the commanded step): median/95%/99%/max {qs(e_now) * 1e3} mm')
print(f'   commanded tool pose minus measured pose one frame later (what was not reached within 1/15 s): position {qs(e_next[same]) * 1e3} mm, rotation {np.degrees(qs(r_next[same]))} deg')
with torch.no_grad():
    pc, Rc, _, _ = rob['panda'].kin.tcp_fk_jac(rr.T(qc))
e_ik = np.linalg.norm(pc.cpu().numpy() - xc[:, :3], axis=1); r_ik = Rot.from_matrix(np.einsum('bji,bjk->bik', Rc.cpu().numpy(), Rot.from_euler('xyz', xc[:, 3:]).as_matrix())).magnitude()
print(f'   forward kinematics of the commanded joint target minus the commanded tool pose (what the resolver itself gave up): position {qs(e_ik) * 1e3} mm, rotation {np.degrees(qs(r_ik))} deg; frames above 2 cm: {np.mean(e_ik > 0.02) * 100:.2f}%, above 5 deg: {np.mean(r_ik > math.radians(5)) * 100:.2f}%')
big = (e_ik > 0.02) | (r_ik > math.radians(5)); epb = np.zeros(E, bool); np.logical_or.at(epb, ep_of, big)
res = np.minimum(q - np.array(LIM['panda'][0]), np.array(LIM['panda'][1]) - q).min(1)
print(f'   episodes with such a frame: {int(epb.sum())} of {E} (successful {int((epb & succ).sum())}/{int(succ.sum())}, unsuccessful {int((epb & ~succ).sum())}/{int((~succ).sum())}); on those frames the distance to the nearest Panda joint limit is median {np.median(res[big]):.3f} rad (all frames {np.median(res):.3f})')
print(f'   frames within 0.35 rad of a Panda joint limit: {np.mean(res < 0.35) * 100:.1f}%; episodes that ever get there: {np.mean([res[first[i]:first[i] + length[i]].min() < 0.35 for i in range(E)]) * 100:.1f}%')
# the same with the limits of the model assigned to each episode (Panda for the undetermined sites), and what limits the resolver on the frames where it gave up
mod_f = model[ep_of]; lo_f = np.where((mod_f == 'fr3')[:, None], np.array(LIM['fr3'][0]), np.array(LIM['panda'][0])); hi_f = np.where((mod_f == 'fr3')[:, None], np.array(LIM['fr3'][1]), np.array(LIM['panda'][1]))
resj = np.minimum(q - lo_f, hi_f - q); resm = resj.min(1); near = resj.argmin(1); sat = np.abs(qc - q).max(1) >= 0.199
print(f'   with the limits of the assigned model: frames within 0.35 rad of a joint limit {np.mean(resm < 0.35) * 100:.1f}% (Panda / undetermined episodes {np.mean(resm[mod_f != "fr3"] < 0.35) * 100:.1f}%, FR3 episodes {np.mean(resm[mod_f == "fr3"] < 0.35) * 100:.1f}%); '
      f'episodes that ever get there: {np.mean([resm[first[i]:first[i] + length[i]].min() < 0.35 for i in range(E)]) * 100:.1f}%')
print(f'   on the {int(big.sum())} frames where the resolver gave up more than 2 cm: within 0.35 rad of a limit {np.mean(resm[big] < 0.35) * 100:.1f}% (nearest joint, 1-7: {np.bincount(near[big & (resm < 0.35)], minlength=7).tolist()}); '
      f'joint target at the 0.2 rad step cap {np.mean(sat[big]) * 100:.1f}%; either {np.mean((resm[big] < 0.35) | sat[big]) * 100:.1f}%; on all frames: cap {np.mean(sat) * 100:.1f}%')

# ---- 2b. the recorded joint trajectories, followed as joint commands through the criteria code of the replay itself (Rollout.follow)
import compose.real_measure as rm
print('2b. recorded joint trajectories as joint commands through the replay (limits as used: speed table x 1.05, acceleration 30 rad/s^2)')
for m in ('panda', 'fr3'):
    eps = [i for i in range(E) if length[i] >= 30 and (model[i] == 'fr3') == (m == 'fr3')]; rows = rm.build(rob[m], z, eps, ['rec'], True); n = len(eps); Tm = rows['P'].shape[1]
    Qc = np.zeros((n, (Tm - 1) * rr.SUB, 7))
    for r, i in enumerate(eps):
        a = q[first[i]:first[i] + length[i]]; a = np.concatenate([a, np.repeat(a[-1:], Tm - len(a), 0)])
        for j in range(rr.SUB):
            Qc[r, j::rr.SUB] = a[:-1] + (j + 1) / rr.SUB * (a[1:] - a[:-1])
    ro = rr.Rollout(rob[m], rows['P'], rows['Rm'], rows['ln'], rr.T(rows['q0']), 0.05); qc = rr.T(Qc)
    with torch.no_grad():
        for k in range(int(rows['ln'].max()) - 1):
            if not ro.follow(k, qc[:, k * rr.SUB:(k + 1) * rr.SUB]):
                break
    ok = ro.alive.cpu().numpy(); lag = ro.max_lag.cpu().numpy(); t1 = (ro.t_lag[:, 0] < 0).cpu().numpy()
    print(f'   {m}: {int(ok.sum())}/{n} episodes pass (5 cm), {int((ok & t1).sum())}/{n} stay within 1 cm; reasons of the others {np.bincount(ro.reason.cpu().numpy(), minlength=5)[1:].tolist()} (joint limit, self-collision, position, orientation); '
          f'largest lag median/max {np.median(lag) * 1e3:.2f}/{lag.max() * 1e3:.2f} mm; episodes with a sub-step cut by the box: {int((ro.n_clip > 0).sum())}')
