"""Measurement on real teleoperation motion with the settings fixed in reports/real_prereg_1126_zh.md.
    python -m compose.real_measure <npz> --robot panda|fr3|xarm7 --models panda,either --conds rec,start,shifts --out <name>
Rows = (episode, condition, start configuration):
  rec     the recorded placement from the recorded start (Franka only; filtered by the resolver that recorded it)
  start   the recorded placement, the start replaced by other inverse-kinematics solutions of the first tool pose (at most 4 per
          episode, at least 0.3 rad from the recorded start and from each other)                      [decisive condition 1]
  <shift> the path displaced relative to the base ('0' = as recorded; names of compose.real_replay.SHIFTS); start = the
          configuration reached from the recorded start (Franka) or from the mid posture (xArm7) by the minimum-norm
          pseudo-inverse.  xArm7 '0' is decisive condition 2.
Per row: every rule (stopped at 5 cm / 5 deg, with the first period above 1 cm and 2 cm), the hindsight beam at each position
tolerance where no rule completes, and for the rows without a hindsight motion at 2 cm their class: a frame without any
configuration that reaches the pose inside the limits ('noik'), or none found by a beam of 128 ('notfound').
Record: compose/runs/real/measure_<out>.npz.
"""
import argparse, math
import numpy as np, torch
from scipy.spatial.transform import Rotation as Rot
import compose.real_replay as rr
from compose.real_replay import T, dev, F64

TOLS = (0.02, 0.01, 0.05); F32 = torch.float32


def ik(rob, q, p, R, iters, tol_p=1e-4, tol_r=1e-3):
    """rr.ik with the joints kept inside their ranges at every iteration."""
    with torch.no_grad():
        for _ in range(iters):
            pc, Rc, J, _ = rob.kin.tcp_fk_jac(q); e = torch.cat([p - pc, rr.so3_log(R @ Rc.transpose(1, 2))], 1); e = e * (0.2 / e.norm(dim=1, keepdim=True).clamp_min(0.2))
            q = q + (J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + rr.LAM2 * torch.eye(6, device=dev, dtype=F64), e.unsqueeze(-1))).squeeze(-1)
            q = torch.minimum(torch.maximum(q, rob.lo), rob.hi)
        pc, Rc, _, _ = rob.kin.tcp_fk_jac(q)
        good = ((p - pc).norm(dim=1) < tol_p) & (rr.so3_log(R @ Rc.transpose(1, 2)).norm(dim=1) < tol_r) & (rob.coll.min_margin(rob.kin.link_transforms(q)) > 0)
    return q, good


def build(rob, z, eps, conds, franka, seed=0):
    E = len(eps); Tm = int(max(z['length'][i] for i in eps)); P = np.zeros((E, Tm, 3), np.float32); Rm = np.tile(np.eye(3, dtype=np.float32), (E, Tm, 1, 1)); ln = np.zeros(E, np.int64); q0 = np.zeros((E, 7))
    for r, i in enumerate(eps):
        s, l = z['first'][i], z['length'][i]; P[r, :l] = z['x'][s:s + l, :3]; Rm[r, :l] = Rot.from_euler('xyz', z['x'][s:s + l, 3:]).as_matrix(); P[r, l:] = P[r, l - 1]; Rm[r, l:] = Rm[r, l - 1]; ln[r] = l; q0[r] = z['q'][s]
    g = torch.Generator(device=dev); g.manual_seed(seed); rows = dict(e=[], cond=[], q0=[], rz=[], d=[])
    p0 = T(P[:, 0]); R0 = T(Rm[:, 0])
    for c in conds:
        if c == 'rec':
            keep = np.arange(E); qs = q0; dz = (0, 0, 0, 0)
        elif c == 'start':
            S = 24; seeds = rob.lo + (rob.hi - rob.lo) * torch.rand((E * S, 7), device=dev, dtype=F64, generator=g)
            qa, ga = ik(rob, seeds, p0.repeat_interleave(S, 0), R0.repeat_interleave(S, 0), 150); qa = qa.view(E, S, 7).cpu().numpy(); ga = ga.view(E, S).cpu().numpy(); keep, qs = [], []
            for r in range(E):
                got = [q0[r]]
                for s_ in range(S):
                    if ga[r, s_] and all(np.abs(qa[r, s_] - o).max() >= 0.3 for o in got) and len(got) < 5:
                        got.append(qa[r, s_])
                keep += [r] * (len(got) - 1); qs += got[1:]
            keep = np.array(keep, int); qs = np.array(qs).reshape(-1, 7); dz = (0, 0, 0, 0)
        else:
            dz = rr.SHIFTS[c]; Rz = T(Rot.from_euler('z', dz[3], degrees=True).as_matrix()); seed_q = T(q0) if franka else rob.mid.expand(E, 7).clone()
            qa, ga = ik(rob, seed_q, p0 @ Rz.T + T(dz[:3]), Rz @ R0, 80); keep = ga.nonzero().squeeze(1).cpu().numpy(); qs = qa[ga].cpu().numpy()
        rows['e'] += list(keep); rows['cond'] += [c] * len(keep); rows['q0'] += list(qs); rows['rz'] += [dz[3]] * len(keep); rows['d'] += [dz[:3]] * len(keep)
    e = np.array(rows['e'], int); n = len(e); Pr = torch.as_tensor(P[e], device=dev); Rr = torch.as_tensor(Rm[e], device=dev)
    Rz = torch.as_tensor(Rot.from_euler('z', np.array(rows['rz'], float).reshape(-1, 1), degrees=True).as_matrix().astype(np.float32), device=dev); d = torch.as_tensor(np.array(rows['d'], np.float32), device=dev)
    Pr = torch.einsum('rij,rtj->rti', Rz, Pr) + d.unsqueeze(1); Rr = torch.einsum('rij,rtjk->rtik', Rz, Rr)
    return dict(ep=np.array(eps)[e], cond=np.array(rows['cond']), q0=np.array(rows['q0']).reshape(n, 7), P=Pr, Rm=Rr, ln=torch.as_tensor(ln[e], device=dev))


def pointwise(rob, P, Rm, ln, tol_p, stride=3, S=12, seed=1):
    """First checked frame of each row at which no configuration inside the joint ranges and free of self-collision reaches the pose
    within the tolerance (-1: every checked frame is reachable).  A population of S configurations is carried along the frames and
    refreshed with random ones; a frame is declared unreachable only after 48 more random starts."""
    n = len(ln); g = torch.Generator(device=dev); g.manual_seed(seed); rnd = lambda m: rob.lo + (rob.hi - rob.lo) * torch.rand((m, 7), device=dev, dtype=F64, generator=g)
    pop = rnd(n * S).view(n, S, 7); bad = torch.full((n,), -1, dtype=torch.long, device=dev); ar = torch.arange(n, device=dev)
    for k in range(0, int(ln.max()), stride):
        act = ((k < ln) & (bad < 0)).nonzero().squeeze(1); m = len(act)
        if m == 0:
            break
        p = P[act, k].to(F64).repeat_interleave(S, 0); R = Rm[act, k].to(F64).repeat_interleave(S, 0); seeds = pop[act].clone(); seeds[:, -3:] = rnd(m * 3).view(m, 3, 7)
        q, good = ik(rob, seeds.view(-1, 7), p, R, 25 if k else 120, tol_p, rr.TOL_R); q = q.view(m, S, 7); good = good.view(m, S); none = ~good.any(1)
        if bool(none.any()):
            j = none.nonzero().squeeze(1); S2 = 48; q2, g2 = ik(rob, rnd(len(j) * S2), P[act[j], k].to(F64).repeat_interleave(S2, 0), Rm[act[j], k].to(F64).repeat_interleave(S2, 0), 150, tol_p, rr.TOL_R)
            q2 = q2.view(len(j), S2, 7); g2 = g2.view(len(j), S2); found = g2.any(1); first = g2.float().argmax(1)
            q[j[found], 0] = q2[found, first[found]]; good[j[found], 0] = True; bad[act[j[~found]]] = k
        best = good.float().argmax(1); fill = q[torch.arange(m, device=dev), best].unsqueeze(1).expand(m, S, 7)
        pop[act] = torch.where(good.unsqueeze(-1), q, fill)
    return bad.cpu().numpy()


def beam_chunks(rob, P, Rm, ln, q0, idx, tol_p, M=32, chunk=500):
    ok = np.zeros(len(idx), bool); order = np.argsort(ln[idx].cpu().numpy())          # rows of similar length together
    for a in range(0, len(idx), chunk):
        j = idx[order[a:a + chunk]]; jt = torch.as_tensor(j, device=dev); ok[order[a:a + chunk]] = rr.beam(rob, P[jt], Rm[jt], ln[jt], T(q0[j]).unsqueeze(1), M=M, tol_p=tol_p)[0]
    return ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('npz'); ap.add_argument('--robot', default='panda'); ap.add_argument('--models', default='panda,either')
    ap.add_argument('--conds', default='rec,start,shifts'); ap.add_argument('--out', default='panda'); ap.add_argument('--n', type=int, default=0); a = ap.parse_args()
    z = np.load(a.npz); model = np.load(a.npz.replace('droid_', '').replace('.npz', '_model.npz'))['model']; franka = a.robot in rr.LIMITS; rob = rr.Robot(a.robot)
    eps = [i for i in range(len(z['first'])) if z['length'][i] >= 30 and (not franka or model[i] in a.models.split(','))]; eps = eps[:a.n] if a.n else eps
    conds = []
    for c in a.conds.split(','):
        conds += [s for s in rr.SHIFTS if franka and s != '0' or not franka] if c == 'shifts' else [c]
    rows = build(rob, z, eps, conds, franka); P, Rm, ln, q0 = rows['P'], rows['Rm'], rows['ln'], rows['q0']; n = len(ln)
    print(f'{a.robot} ({a.models}): {len(eps)} episodes, {n} rows; ' + ', '.join(f'{c} {int((rows["cond"] == c).sum())}' for c in conds), flush=True)
    out = dict(ep=rows['ep'], cond=rows['cond'], q0=q0, length=ln.cpu().numpy(), success=z['success'][rows['ep']]); okt = {t: np.zeros(n, bool) for t in TOLS}
    for rule in rr.RULES:
        r = rr.run_rule(rob, P, Rm, ln, T(q0), rule)
        for k_, v_ in r.items():
            out[f'{rule}/{k_}'] = v_
        for t in TOLS:
            o = r['ok'] if t == 0.05 else r['ok'] & (r['t_lag'][:, rr.TAUS.index(t)] < 0); out[f'{rule}/ok{int(t * 100)}'] = o; okt[t] |= o
        print(f'  {rule}: ' + ' '.join(f'{c} {out[f"{rule}/ok2"][rows["cond"] == c].mean() * 100:.1f}' for c in conds), flush=True)
        np.savez_compressed(f'compose/runs/real/measure_{a.out}.npz', **out)
    for t in TOLS:
        h = okt[t].copy(); todo = np.nonzero(~h)[0]
        if len(todo):
            h[todo] = beam_chunks(rob, P, Rm, ln, q0, todo, t)
        out[f'hind{int(t * 100)}'] = h; print(f'  hindsight at {t * 100:.0f} cm: ' + ' '.join(f'{c} {h[rows["cond"] == c].mean() * 100:.1f}' for c in conds), flush=True)
        np.savez_compressed(f'compose/runs/real/measure_{a.out}.npz', **out)
    # the rows without a hindsight motion at the main tolerance
    h = out['hind2']; todo = np.nonzero(~h)[0]; cls = np.zeros(n, np.int64); bad = np.full(n, -1, np.int64)          # 0 feasible, 1 a frame without inverse kinematics, 2 not found
    if len(todo):
        jt = torch.as_tensor(todo, device=dev); b = pointwise(rob, P[jt], Rm[jt], ln[jt], 0.02); bad[todo] = b; cls[todo[b >= 0]] = 1
        rest = todo[b < 0]
        if len(rest):
            ok2 = beam_chunks(rob, P, Rm, ln, q0, rest, 0.02, M=128, chunk=150); cls[rest[~ok2]] = 2; out['hind2_wide'] = np.isin(np.arange(n), rest[ok2])
    out['class'] = cls; out['first_noik'] = bad
    print('  no hindsight motion at 2 cm: ' + ' '.join(f'{c} [no IK {int(((cls == 1) & (rows["cond"] == c)).sum())}, not found {int(((cls == 2) & (rows["cond"] == c)).sum())}, found by the wider beam {int((out.get("hind2_wide", np.zeros(n, bool)) & (rows["cond"] == c)).sum())}]' for c in conds), flush=True)
    np.savez_compressed(f'compose/runs/real/measure_{a.out}.npz', **out)


if __name__ == '__main__':
    main()
