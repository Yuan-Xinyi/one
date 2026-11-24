"""The controllers in closed loop with rigid-body dynamics.  The environment is unchanged (observation, projection, hold
term, Newton correction, termination by joint limit or by a residual above the tolerance), but the joint positions are
no longer integrated kinematically: the target of every 50 ms step is handed to a torque-controlled xArm7 in MuJoCo
(model, servo and limits of compose/dyn_replay.py) and the MEASURED joint positions after the step are what the
controller observes next and what the termination tests.  Every task starts at rest; the commanded velocity is
acceleration-bounded (ComposeConfig.acc_max).  Optional contact load at the tool tip (normal reaction F_n, Coulomb
friction mu F_n against the motion), unknown to the servo.

    python -m compose.dyn_closed hard [acc=10] [tol=0.003] [slow=1] [names ...]     # compose/runs/failure/dync_<level>_*.npz
slow=s executes the same kinematic motion s times slower (period 50 ms * s, joint speed bound 1.57 / s rad/s, hold gain and
acceleration bound scaled accordingly), which leaves the kinematic episodes unchanged and only eases the dynamics.
The servo is a PID (integral action with anti-windup removes the static deflection under the contact load).
256 tasks per family (seed 4242; not the tasks of the transfer study, whose batch is 2048).  Every controller also runs
kinematically on the same tasks with the same acceleration bound, as the reference.
"""
import sys, time
import numpy as np, mujoco, torch, yaml
from compose.dyn_replay import make_model, gains, EFFORT, DT, SUB, TCP

M = 256
W_I = 10.0          # integral gain = W_I * proportional gain [1/s]
_M = {}


def servo_step(args):
    """One 50 ms period for one task: state (qpos, qvel), target joint positions, contact force at the tip (or None)."""
    qpos, qvel, q_tgt, f_tip, ei, dt, sub = args
    if 'm' not in _M:
        _M['m'] = make_model(); _M['g'] = gains(_M['m']); _M['d'] = mujoco.MjData(_M['m'])
    m, (kp, kd), d = _M['m'], _M['g'], _M['d']
    d.qpos[:] = qpos; d.qvel[:] = qvel; d.qacc_warmstart[:] = 0; d.time = 0; q0 = qpos.copy(); v_ref = (q_tgt - q0) / dt; sat = 0; bid = 7; zero = np.zeros(3); ei = ei.copy(); h = dt / sub; ki = kp * W_I
    for k in range(sub):
        mujoco.mj_step1(m, d)
        e = q0 + v_ref * ((k + 1) / sub) * dt - d.qpos
        tau = kp * e + kd * (v_ref - d.qvel) + ki * ei + d.qfrc_bias
        over = np.abs(tau / EFFORT).max() > 1.0; sat += over; d.qfrc_applied[:] = np.clip(tau, -EFFORT, EFFORT)
        if not over:
            ei = np.clip(ei + e * h, -0.3 * EFFORT / ki, 0.3 * EFFORT / ki)
        if f_tip is not None:
            mujoco.mj_applyFT(m, d, f_tip, zero, d.xpos[bid] + d.xmat[bid].reshape(3, 3)[:, 2] * TCP, bid, d.qfrc_applied)
        mujoco.mj_step2(m, d)
    return d.qpos.copy(), d.qvel.copy(), sat / sub, ei


def main():
    from multiprocessing import get_context
    from compose.env import ComposeEnv, ComposeConfig
    from compose.failure_study import law, FAMS, SEED, dev, Agent, SUCCESS, JL, LEFT
    D = sys.argv[1]; opts = dict(a.split('=') for a in sys.argv[2:] if '=' in a); acc = float(opts.get('acc', 10)); tol = float(opts.get('tol', 0.003)); slow = float(opts.get('slow', 1))
    ctrl = [a for a in sys.argv[2:] if '=' not in a] or ['ref_gpm', f'tr_{D}_gen3_s0', f'atacom_{D}_gen3_s0']
    tag = (f'_tol{tol * 1e3:g}' if tol != 0.003 else '') + (f'_slow{slow:g}' if slow != 1 else '')
    dt = DT * slow; sub = int(round(SUB * slow)); scale = dict(dt=dt, qd_max=1.57 / slow, k_hold=5.0 / slow, acc_max=acc / slow ** 2)
    pool = get_context('spawn').Pool(int(opts.get('procs', 12))); out = {}; assert make_model().body('link7').id == 7
    for name in ctrl:
        ref = name.startswith('ref_'); kw = yaml.safe_load(open(f'compose/configs/{"tr_" + D + "_pen_plane_s0" if ref else name}.yaml'))['env']; kw.pop('kind', None); ag = None
        for fam in FAMS:
            for mode, (fn, mu) in (('kinematic', (0, 0)), ('dynamic', (0.0, 0.0)), ('contact', (10.0, 0.5))):
                t0 = time.time(); env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=M, seed=SEED, families=[fam], drift_tol=tol if mode != 'kinematic' else kw.get('drift_tol', 0.003), **scale)))
                if not ref and ag is None:
                    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
                    ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev)); ag.eval()
                env.gen.manual_seed(SEED); obs = env.reset(); qvel = np.zeros((M, 7)); ei = np.zeros((M, 7)); sat_sum = np.zeros(M); st = dict(n=0)

                def exec_fn(q, q_tgt):
                    qn = q.double().cpu().numpy(); tg = q_tgt.double().cpu().numpy(); f = [None] * M
                    if fn > 0:
                        x0 = env._points(*env._fk(q))[0][:, 0]; x1 = env._points(*env._fk(q_tgt))[0][:, 0]; vd = env._unit(x1 - x0)
                        et = env.eq_type[:, 0]; sd = env.s_dir[:, 0]; dd = x0 - env.s_pt[:, 0]; dc = dd - (dd * sd).sum(-1, keepdim=True) * sd
                        nrm = torch.where((et == 1).unsqueeze(1), sd, torch.where((et == 3).unsqueeze(1), env._unit(dd), torch.where((et == 4).unsqueeze(1), env._unit(dc), torch.zeros_like(dd))))
                        f = list((fn * nrm - mu * fn * vd).double().cpu().numpy())
                    live = (~env.done_persistent).cpu().numpy()
                    res = pool.map(servo_step, [(qn[i], qvel[i], tg[i], f[i], ei[i], dt, sub) for i in range(M) if live[i]], chunksize=8); k = 0
                    for i in range(M):
                        if live[i]:
                            qn[i], qvel[i], s, ei[i] = res[k]; sat_sum[i] += s; k += 1
                    st['n'] += 1
                    return torch.tensor(qn, device=q.device, dtype=q.dtype)
                env.exec_fn = exec_fn if mode != 'kinematic' else None
                outcome = torch.zeros(M, dtype=torch.long, device=dev); t_end = torch.full((M,), -1, dtype=torch.long, device=dev); rmax = torch.zeros(M, device=dev)
                with torch.no_grad():
                    for t in range(env.cfg.max_steps):
                        alive = t_end < 0
                        obs, r, term, trunc, info = env.step(law(env, False) if ref else ag.actor_mean(obs), auto_reset=False)
                        rmax = torch.where(alive, torch.maximum(rmax, env._cache[3].norm(dim=1)), rmax)
                        for code, flag in ((SUCCESS, info['success']), (JL, info['died_jl']), (LEFT, info['died_drift'])):
                            new = flag & alive; outcome[new] = code; t_end[new] = t + 1
                        if env.done_persistent.all():
                            break
                o = outcome.cpu().numpy(); te = t_end.cpu().numpy(); rm = rmax.cpu().numpy() * 1e3
                for k, v in (('outcome', o), ('t_end', te), ('resid_max', rm), ('sat', sat_sum / np.maximum(np.where(te > 0, te, env.cfg.max_steps), 1))):
                    out[f'{name}/{mode}/{fam}/{k}'] = v
                print(f'{name:22s} {fam:12s} {mode:9s} completed {np.mean(o == 1):.3f}  joint limit {np.mean(o == 2):.3f}  left {np.mean(o == 3):.3f}  time out {np.mean(o == 0):.3f} | '
                      f'largest residual of the completed tasks [mm] median {np.median(rm[o == 1]) if (o == 1).any() else float("nan"):.2f} 95% {np.percentile(rm[o == 1], 95) if (o == 1).any() else float("nan"):.2f} | '
                      f'steps of the completed {np.median(te[o == 1]) if (o == 1).any() else float("nan"):.0f} | saturated servo steps {np.mean(out[f"{name}/{mode}/{fam}/sat"]):.3f} | {time.time() - t0:.0f} s', flush=True)
            np.savez_compressed(f'compose/runs/failure/dync_{D}_acc{acc:g}{tag}.npz', **out)
    print('saved')


if __name__ == '__main__':
    main()
