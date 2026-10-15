"""Wall-clock cost of the active-set correction layer per control period, in the paper's environment.
Parts: margins + gradients (FK, collision model, autograd), Hildreth QP, predictive check (up to 3 extra
margin evaluations), policy forward pass for reference.  Batch 1 = one robot in real time; batch 100 = the
benchmark.      python -m compose.time_correction --robot xarm7
"""
import sys, time, torch
robot = sys.argv[sys.argv.index('--robot') + 1] if '--robot' in sys.argv else 'xarm7'
sys.argv = ['ral_bench', '--robot', robot, '--methods']          # import the runner without running any method
from compose.ral_bench import make_env, margins, hildreth, alpha_of, damped_pinv, PaperAgent, y, SLF, args, dev, V, DT, theta  # noqa: E402


def clock(fn, reps=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t0) / reps * 1e3


env = make_env(); n = env.kin.lmt_lo.shape[0]
ag = PaperAgent(env.obs_dim, env.act_dim_policy, hidden_dim=y['ppo']['hidden_dim']).to(dev)
ag.load_state_dict(torch.load(f'{SLF}/runs/flagship_{robot}/agent.pt', map_location=dev)); ag.eval()
obs_all = env.current_obs(); Pt_all, nc_all = env._path_point(env.arc_progress); tc_all = env.line_dir.float()
for B in (1, 100):
    q = env.q[:B].float(); obs = obs_all[:B]; Pt = Pt_all[:B].float(); nc = nc_all[:B].float(); tc = tc_all[:B]
    t_pol = clock(lambda: ag.actor_mean(obs))
    t_mar = clock(lambda: margins(env, q, nc, Pt, tc))
    m, g, Jp, p, z = margins(env, q, nc, Pt, tc)
    lv = Pt - p; lv = lv - (lv * tc).sum(-1, keepdim=True) * tc; x_dot = V * tc + 5.0 * lv
    Jplus, _ = damped_pinv(Jp, float(y['env']['lambda_0']), float(y['env']['sigma_thr'])); qdot_task = (Jplus @ x_dot.unsqueeze(-1)).squeeze(-1)
    P = torch.eye(n, device=dev) - torch.linalg.pinv(Jp) @ Jp
    a = ag.actor_mean(obs).float(); xi = (P @ a[:, :n].unsqueeze(-1)).squeeze(-1); xi = xi / xi.norm(dim=1, keepdim=True).clamp_min(1e-6)
    qnull = alpha_of(qdot_task, xi).unsqueeze(1) * xi; b = -args.alpha * (m - args.m_safe)
    t_qp = clock(lambda: hildreth(qnull, P, qdot_task, m, g, b))

    def check():
        qn = qnull
        for it in range(3):
            q_try = q + DT * (qdot_task + qn); m2 = margins(env, q_try, nc, Pt, tc)[0]
            bad = (m2.min(1).values < 0.5 * args.m_safe).unsqueeze(1); qn = torch.where(bad, 0.5 * qn, qn)
    t_chk = clock(check)
    tot = t_mar + t_qp + t_chk
    print(f'{robot} batch {B:3d}: policy forward {t_pol:.2f} ms | margins+gradients {t_mar:.2f} ms | QP {t_qp:.2f} ms | '
          f'predictive check (3x) {t_chk:.2f} ms | correction total {tot:.2f} ms  (period {DT * 1e3:.0f} ms)', flush=True)
