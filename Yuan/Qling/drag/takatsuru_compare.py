"""Head-to-head: the reproduced reference pipeline vs ours, on the
same table-edge unloading tasks and the same candidate grasps.

Reference pipeline (baseline_nakazuru):
    object-layer RRT on the contact manifold
    -> grasp candidates tried in SEQUENCE
    -> per-node minimum-hand-force program (reject grasp if infeasible)
    -> per-waypoint robot-layer optimization min||dq||^2 with joint,
       pose and torque constraints

Ours (takatsuru_rig + seed critic):
    contact-family table (no search)
    -> closed-form hand force
    -> critic scores every (grasp, branch) candidate in one forward
       pass and picks the best
    -> null-space tracking with a torque guard
    -> on failure, fall through to the next-ranked candidate

Reported per method: success rate, wall-clock per task, and for the
reference method the number of grasps it had to try.

    python -m drag.takatsuru_compare --tasks 40 --seed 70001 \
        --critic drag/runs/tk_critic_best.pt
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from . import takatsuru_scene as sc
from . import baseline_nakazuru as nk
from .takatsuru_rig import Scene, sample_tasks, N_WP, DEV
from .seed_critic import Critic


def run_reference(scene, q0, ti, rng, retries):
    """One task through the reproduced reference pipeline."""
    t0 = time.time()
    task = scene.tasks[ti]
    yc, zc, phi, iters, rrt_s = nk.rrt_object_path(
        task['y0'], task['y1'], N_WP, rng)
    if yc is None:
        return dict(ok=False, secs=time.time() - t0, tried=0,
                    stage='rrt', frac=0.0, rrt_s=rrt_s)
    # forces along the planned path (his per-node program)
    F_path, force_ok = [], True
    adv = 1.0 if task['y1'] > task['y0'] else -1.0
    for w in range(N_WP):
        F, ok = nk.min_hand_force_qp(float(phi[w]), scene.mass,
                                     sc.MU, adv)
        F_path.append(-F)                     # reaction at the hand
        force_ok = force_ok and ok
    F_path = np.array(F_path)
    if not force_ok:
        return dict(ok=False, secs=time.time() - t0, tried=0,
                    stage='force', frac=0.0, rrt_s=rrt_s)
    # object poses -> EE paths per grasp, tried in sequence
    p_o, R_o = sc.object_frames(task['x0'], yc, zc, phi, device='cpu')
    layer = nk.RobotLayer(scene.kin_cpu, scene.tau_scale)
    best_frac = 0.0
    for tried, g in enumerate(range(scene.G), start=1):
        if tried > retries:
            break
        gp = scene.g_p[g].cpu()
        gR = scene.g_R[g].cpu()
        p_ee = (p_o + (R_o @ gp.view(1, 3, 1)).squeeze(-1)).numpy()
        R_ee = (R_o @ gR.unsqueeze(0)).numpy()
        q_start = scene.branch0_cpu[ti][g]
        if q_start is None or np.any(np.isnan(q_start)):
            continue
        frac, _ = layer.track(q_start, p_ee, R_ee, F_path)
        best_frac = max(best_frac, frac)
        if frac >= 0.999:
            return dict(ok=True, secs=time.time() - t0, tried=tried,
                        stage='done', frac=1.0, rrt_s=rrt_s)
    return dict(ok=False, secs=time.time() - t0, tried=tried,
                stage='robot', frac=best_frac, rrt_s=rrt_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=int, default=40)
    ap.add_argument('--seed', type=int, default=70001)
    ap.add_argument('--critic', default='drag/runs/tk_critic_best.pt')
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--retries', type=int, default=10)
    args = ap.parse_args()

    torch.manual_seed(args.seed)         # reproducible IK branches
    tasks = sample_tasks(args.tasks, args.seed)
    scene = Scene(tasks, k_branch=args.k)
    from Yuan.IJRR.kinematics.batched_chain_kin import (
        BatchedChainKinematics)
    scene.kin_cpu = BatchedChainKinematics('xarm7', device='cpu',
                                           dtype=torch.float32,
                                           tcp_offset=0.0)
    t_ik = time.time()
    q0, cnt = scene.ik_branches()
    ik_secs = (time.time() - t_ik) / scene.T
    scene.branch0_cpu = [[None] * scene.G for _ in range(scene.T)]
    for i in range(scene.T):
        for g in range(scene.G):
            v = q0[i, g, 0]
            scene.branch0_cpu[i][g] = (None if torch.isnan(v[0])
                                       else v.cpu().numpy())

    # ---- ours ----
    t0 = time.time()
    ck = torch.load(args.critic, map_location=DEV)
    model = Critic(ck['d_task'], ck['d_seed']).to(DEV)
    model.load_state_dict(ck['sd'])
    model.eval()
    ft = scene.task_feats().repeat_interleave(scene.G * scene.K,
                                              dim=0)
    fs = scene.cand_feats(q0)
    with torch.no_grad():
        logit, _ = model((ft - ck['mu_t']) / ck['sd_t'],
                         (fs - ck['mu_s']) / ck['sd_s'])
    valid = ~torch.isnan(q0.reshape(-1, 7)[:, 0])
    logit = torch.where(valid, logit, torch.full_like(logit, -1e9))
    score_secs = (time.time() - t0) / scene.T
    frac, peak = scene.rollout(q0)
    C = scene.G * scene.K
    comp = (frac.reshape(scene.T, C) >= 0.999)
    order = logit.view(scene.T, C).argsort(dim=1, descending=True)
    ar = torch.arange(scene.T, device=DEV)
    ours_1 = comp[ar, order[:, 0]]
    ours_3 = comp.gather(1, order[:, :3]).any(dim=1)
    rand = comp.float().mean()
    oracle = comp.any(dim=1).float().mean()

    # ---- reference ----
    rng = np.random.default_rng(5)
    res = [run_reference(scene, q0, i, rng, args.retries)
           for i in range(scene.T)]
    ok = np.mean([r['ok'] for r in res])
    secs = np.mean([r['secs'] for r in res])
    tried = np.mean([r['tried'] for r in res])
    rrt_s = np.mean([r['rrt_s'] for r in res])
    stages = {}
    for r in res:
        if not r['ok']:
            stages[r['stage']] = stages.get(r['stage'], 0) + 1

    print(f'\n=== table-edge unloading, {scene.T} tasks, '
          f'{scene.mass:.0f} kg, tau x{scene.tau_scale} ===')
    print(f'reference pipeline   success {ok:.3f}   '
          f'{secs:.2f} s/task (RRT {rrt_s:.2f} s, '
          f'{tried:.1f} grasps tried)   failures {stages}')
    print(f'ours, critic top-1   success {float(ours_1.float().mean()):.3f}   '
          f'{score_secs*1000:.1f} ms/task selection '
          f'(+ {ik_secs*1000:.0f} ms IK branches)')
    print(f'ours, top-3 retry    success {float(ours_3.float().mean()):.3f}')
    print(f'random candidate     success {float(rand):.3f}')
    print(f'oracle (best of {C})  success {float(oracle):.3f}')

    ok_arr = np.array([r['ok'] for r in res])
    tried_arr = np.array([r['tried'] for r in res])
    sec_arr = np.array([r['secs'] for r in res])
    per_attempt = sec_arr[ok_arr] / np.maximum(tried_arr[ok_arr], 1)
    unit = float(per_attempt.mean()) if ok_arr.any() else 0.0
    print('\nattempts |  reference success (s/task) |  ours success '
          '(s/task)')
    for k in (1, 2, 3, 5, 10):
        ref_k = float(np.mean(ok_arr & (tried_arr <= k)))
        our_k = float(comp.gather(
            1, order[:, :min(k, C)]).any(dim=1).float().mean())
        print(f'{k:>8d} |  {ref_k:.3f}  ({unit * k:.2f})            |'
              f'  {our_k:.3f}  ({ik_secs + score_secs:.3f})')
    np.savez('drag/runs/tk_curve.npz', ok=ok_arr, tried=tried_arr,
             secs=sec_arr, comp=comp.cpu().numpy(),
             order=order.cpu().numpy(), ik_secs=ik_secs,
             score_secs=score_secs, unit=unit)


if __name__ == '__main__':
    main()
