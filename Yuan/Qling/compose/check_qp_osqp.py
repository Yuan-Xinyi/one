"""Independent implementation check of the correction layer's QP: on real states of the xArm7 benchmark, solve
    min |v - v_cmd|^2  s.t.  g_i . v >= b_i,  v in the null space of the position Jacobian
with OSQP (variables in a null-space basis, exact constraints) and compare with the Hildreth dual ascent used
in compose/ral_bench.py (6 passes).  Reports the distance between the two solutions and the worst constraint
violation of each.      python -m compose.check_qp_osqp
"""
import sys, numpy as np, torch, qpsolvers
sys.argv = ['ral_bench', '--robot', 'xarm7', '--methods']
from compose.ral_bench import make_env, margins, hildreth, alpha_of, damped_pinv, PaperAgent, y, SLF, args, dev, V, DT   # noqa: E402
from scipy.optimize import linprog
import collections
env = make_env(); n = env.kin.lmt_lo.shape[0]
ag = PaperAgent(env.obs_dim, env.act_dim_policy, hidden_dim=y['ppo']['hidden_dim']).to(dev)
ag.load_state_dict(torch.load(f'{SLF}/runs/flagship_xarm7/agent.pt', map_location=dev)); ag.eval()
dist = []; viol_h = []; viol_o = []; n_active = 0; n_states = 0; viol_h30 = []; viol_h100 = []; dist30 = []; infeas_tasks = collections.Counter(); infeas_gordan = 0
with torch.no_grad():
    n_osqp_fail = 0
    for step in range(400):
        obs = env.current_obs(); q = env.q.float(); Ptc, nc = env._path_point(env.arc_progress); Ptc = Ptc.float(); nc = nc.float(); tc = env.line_dir.float()
        m, g, Jp, p, z = margins(env, q, nc, Ptc, tc)
        lv = Ptc - p; lv = lv - (lv * tc).sum(-1, keepdim=True) * tc; x_dot = V * tc + 5.0 * lv
        Jplus, _ = damped_pinv(Jp, float(y['env']['lambda_0']), float(y['env']['sigma_thr'])); qdot_task = (Jplus @ x_dot.unsqueeze(-1)).squeeze(-1)
        P = torch.eye(n, device=dev) - torch.linalg.pinv(Jp) @ Jp
        a = ag.actor_mean(obs).float(); xi = (P @ a[:, :n].unsqueeze(-1)).squeeze(-1); nrm = xi.norm(dim=1, keepdim=True)
        xi = xi / nrm.clamp_min(1e-6); rho = nrm.squeeze(1).clamp(max=1.0); qnull = (rho * alpha_of(qdot_task, xi)).unsqueeze(1) * xi
        b = -args.alpha * (m - args.m_safe)
        qn_h = hildreth(qnull, P, qdot_task, m, g, b)
        args.passes = 30; qn_h30 = hildreth(qnull, P, qdot_task, m, g, b); args.passes = 100; qn_h100 = hildreth(qnull, P, qdot_task, m, g, b); args.passes = 6
        # OSQP on the states where some constraint is active for the commanded velocity
        v_cmd = (qdot_task + qnull).cpu().numpy(); G = g.cpu().numpy(); B = b.cpu().numpy(); Pn = P.cpu().numpy(); Jn = Jp.cpu().numpy()
        for i in range(q.shape[0]):
            if not bool((~env.done_persistent)[i]):
                continue
            viol = B[i] - G[i] @ v_cmd[i]
            if viol.max() <= 0:
                continue
            n_active += 1
            # null-space basis of J (n x r)
            U, S_, Vt = np.linalg.svd(Jn[i]); r = n - 3; N = Vt[3:].T
            # v = qdot_task + N z ;  min |N z - qnull|^2  s.t. G (qdot_task + N z) >= B
            Pz = N.T @ N; qz = -N.T @ qnull.cpu().numpy()[i]
            Gz = -(G[i] @ N); hz = -(B[i] - G[i] @ qdot_task.cpu().numpy()[i])
            z = qpsolvers.solve_qp(Pz, qz, G=Gz, h=hz, solver='osqp', eps_abs=1e-9, eps_rel=1e-9, max_iter=100000)
            if z is None:
                n_osqp_fail += 1; infeas_tasks[i] += 1
                # is it a positive-dependence (Gordan) infeasibility of the projected active rows?  LP: exists lam>=0, sum=1, (G N)^T lam = 0 with lam only on rows violated or tight
                act_rows = np.nonzero(viol > -1e-6)[0]; GN = (G[i] @ N)[act_rows]
                res = linprog(np.zeros(len(act_rows)), A_eq=np.vstack([GN.T, np.ones((1, len(act_rows)))]), b_eq=np.concatenate([np.zeros(GN.shape[1]), [1.0]]), bounds=[(0, None)] * len(act_rows), method='highs')
                infeas_gordan += int(res.status == 0); continue
            v_o = qdot_task.cpu().numpy()[i] + N @ z; v_h = (qdot_task + qn_h).cpu().numpy()[i]
            dist.append(np.linalg.norm(v_o - v_h)); viol_h.append(max(0.0, (B[i] - G[i] @ v_h).max())); viol_o.append(max(0.0, (B[i] - G[i] @ v_o).max()))
            v30 = (qdot_task + qn_h30).cpu().numpy()[i]; v100 = (qdot_task + qn_h100).cpu().numpy()[i]; dist30.append(np.linalg.norm(v_o - v30)); viol_h30.append(max(0.0, (B[i] - G[i] @ v30).max())); viol_h100.append(max(0.0, (B[i] - G[i] @ v100).max()))
            n_states += 1
        xi3 = qn_h / qn_h.norm(dim=1, keepdim=True).clamp_min(1e-9); a_env = (qn_h / alpha_of(qdot_task, xi3).clamp_min(1e-6).unsqueeze(1)).to(env.kin.dtype)
        env.step(a_env, auto_reset=False)
dist = np.array(dist); viol_h = np.array(viol_h); viol_o = np.array(viol_o)
print(f'states where the command violated some margin condition: {n_active}; OSQP failures {n_osqp_fail}')
print(f'states with an active constraint: {n_states}; |v_hildreth - v_osqp|: median {np.median(dist):.2e}, 90th pct {np.percentile(dist, 90):.2e}, max {dist.max():.2e} rad/s (command norm ~ {np.linalg.norm(v_cmd, axis=1).mean():.2f})')
print(f'worst constraint violation after the solve: Hildreth(6) median {np.median(viol_h):.2e} max {viol_h.max():.2e}, > 0.1 in {(viol_h > 0.1).mean():.3f} of states; Hildreth(30) max {np.max(viol_h30):.2e} > 0.1 in {(np.array(viol_h30) > 0.1).mean():.3f}; Hildreth(100) max {np.max(viol_h100):.2e} > 0.1 in {(np.array(viol_h100) > 0.1).mean():.3f}; OSQP median {np.median(viol_o):.2e} max {viol_o.max():.2e}')
print(f'|v_hildreth(30) - v_osqp| 90th pct {np.percentile(dist30, 90):.2e} max {np.max(dist30):.2e}')
stroke_fail = (env.arc_progress.float().cpu().numpy() < 0) | env.done_persistent.cpu().numpy()
print(f'OSQP-infeasible states (no null-space velocity satisfies all half-spaces): {n_osqp_fail}; of which certified positively dependent by the Gordan LP: {infeas_gordan}; tasks involved: {len(infeas_tasks)} -> {dict(infeas_tasks)}')
