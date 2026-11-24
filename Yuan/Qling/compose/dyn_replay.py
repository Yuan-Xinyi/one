"""Do the joint commands of the kinematic environment survive rigid-body dynamics?  The commanded joint trajectories of a
controller (20 Hz, recorded from the batched environment on the evaluation tasks) are replayed on a torque-controlled
xArm7 in MuJoCo: joint servo at 1 kHz (PD on the interpolated command + compensation of gravity and Coriolis terms),
torque limits of the joints, rotor inertia, viscous and Coulomb joint friction, a 0.3 kg tool, the arm starting at rest.
Optionally a contact load acts at the tool tip: a normal reaction F_n along the normal of the first point's set and
Coulomb friction mu F_n against the motion of the tip (the servo does not know this load).
Measured: the constraint residual of the MEASURED joint positions (the quantity the environment bounds by 3 mm for the
commands), the distance between measured and commanded tool tip, and how often a joint torque saturates.

    python -m compose.dyn_replay hard            # compose/runs/failure/dyn_<level>.npz
    python -m compose.dyn_replay hard acc=10     # the commands of the environment under a joint acceleration bound of
                                                 # 10 rad/s^2 (ComposeConfig.acc_max): dyn_<level>_acc10.npz
Dynamic model: kinematics of the framework's xArm7 URDF (identical to the batched kinematics to 4e-6 m); link masses and
centres of mass are the manufacturer's values AS RECALLED, inertia tensors are those of uniform cylinders of the link
size.  MASS_SCALE repeats the study with every mass scaled, to show how far the conclusions depend on these numbers.
"""
import sys, time
import numpy as np, mujoco

URDF = 'compose/assets/xarm7_inertial.urdf'
# link: mass [kg], centre of mass in the link frame [m] (approximate, see the note above), cylinder (radius, length) for the inertia
LINKS = {'link1': (2.382, (0.0002, 0.0295, -0.0124), (0.05, 0.20)), 'link2': (1.869, (0.0003, -0.1290, 0.0234), (0.05, 0.28)),
         'link3': (1.638, (0.0494, 0.0277, -0.0134), (0.045, 0.16)), 'link4': (1.727, (0.0507, -0.0736, 0.0317), (0.045, 0.30)),
         'link5': (1.320, (-0.0001, 0.0366, -0.1172), (0.04, 0.16)), 'link6': (1.325, (0.0678, 0.0246, 0.0094), (0.04, 0.14)),
         'link7': (0.170, (0.0, 0.0, -0.0157), (0.035, 0.03))}
EFFORT = np.array([50.0, 50.0, 30.0, 30.0, 30.0, 20.0, 20.0])
ARMATURE, DAMPING, FRICTION = 0.10, 1.0, 0.5         # reflected rotor inertia [kg m^2], viscous [N m s/rad], Coulomb [N m]
TOOL_MASS, TCP = 0.30, 0.15
OMEGA, ZETA = 50.0, 1.0                              # servo: natural frequency [rad/s] (8 Hz) and damping ratio
DT, SUB = 0.05, 50                                   # policy period and servo steps per period (1 kHz)
M_TASKS = 256                                        # the first tasks of every family's evaluation set


def make_model(mass_scale=1.0):
    spec = mujoco.MjSpec.from_file(URDF)
    for b in spec.bodies:
        if b.name in LINKS:
            m, com, (r, l) = LINKS[b.name]; m *= mass_scale
            b.mass = m; b.ipos = com; b.iquat = [1, 0, 0, 0]; b.explicitinertial = True; b.fullinertia = [np.nan] * 6
            b.inertia = [m * (3 * r * r + l * l) / 12] * 2 + [m * r * r / 2]
    last = [b for b in spec.bodies if b.name == 'link7'][0]
    tool = last.add_body(name='tool', pos=[0, 0, TCP / 2]); tool.mass = TOOL_MASS * mass_scale; tool.explicitinertial = True
    tool.inertia = [TOOL_MASS * TCP * TCP / 12] * 2 + [1e-5]
    for j in spec.joints:
        j.armature = ARMATURE; j.damping = DAMPING; j.frictionloss = FRICTION
    spec.option.timestep = DT / SUB; spec.option.gravity = [0, 0, -9.81]
    m = spec.compile(); m.jnt_limited[:] = 0
    return m


def gains(m):
    d = mujoco.MjData(m); rng = np.random.default_rng(0); diag = np.zeros(m.nv); M = np.zeros((m.nv, m.nv))
    for _ in range(200):
        d.qpos[:] = rng.uniform(-2, 2, m.nq); mujoco.mj_forward(m, d); mujoco.mj_fullM(m, M, d.qM); diag = np.maximum(diag, np.diag(M))
    return OMEGA ** 2 * diag, 2 * ZETA * OMEGA * diag


def replay(args):
    """One task: q_cmd (T+1,7), contact force at the tip per step (T,3) or None.  Returns q_meas (T+1,7), share of the
    servo steps with a saturated joint, largest |torque| / limit."""
    q_cmd, f_tip, mass_scale = args
    m = _MODELS.setdefault(mass_scale, make_model(mass_scale)); kp, kd = _GAINS.setdefault(mass_scale, gains(m))
    d = mujoco.MjData(m); d.qpos[:] = q_cmd[0]; d.qvel[:] = 0; mujoco.mj_forward(m, d)
    T = q_cmd.shape[0] - 1; q_meas = np.zeros_like(q_cmd); q_meas[0] = q_cmd[0]; sat = 0; peak = 0.0; bid = m.body('link7').id
    force = np.zeros(3); torque = np.zeros(3)
    for t in range(T):
        v_ref = (q_cmd[t + 1] - q_cmd[t]) / DT
        for k in range(SUB):
            mujoco.mj_step1(m, d)
            q_ref = q_cmd[t] + v_ref * ((k + 1) * DT / SUB)
            tau = kp * (q_ref - d.qpos) + kd * (v_ref - d.qvel) + d.qfrc_bias
            r = np.abs(tau) / EFFORT; peak = max(peak, float(r.max())); sat += r.max() > 1.0
            d.qfrc_applied[:] = np.clip(tau, -EFFORT, EFFORT)
            if f_tip is not None:
                force[:] = f_tip[t]; tip = d.xpos[bid] + d.xmat[bid].reshape(3, 3)[:, 2] * TCP
                mujoco.mj_applyFT(m, d, force, torque, tip, bid, d.qfrc_applied)
            mujoco.mj_step2(m, d)
        q_meas[t + 1] = d.qpos
    return q_meas, sat / max(T * SUB, 1), peak


_MODELS, _GAINS = {}, {}


def main():
    import torch, yaml
    from multiprocessing import get_context
    from compose.env import ComposeEnv, ComposeConfig
    from compose.failure_study import law, FAMS, N, SEED, dev, Agent
    D = sys.argv[1]; out = {}; M = M_TASKS
    opts = dict(a.split('=') for a in sys.argv[2:] if '=' in a); acc = float(opts.get('acc', 0)); tag = f'_acc{acc:g}' if acc > 0 else ''
    ctrl = [a for a in sys.argv[2:] if '=' not in a] or ['ref_gpm', f'tr_{D}_gen3_s0', f'atacom_{D}_gen3_s0']
    pool = get_context('spawn').Pool(int(opts.get('procs', 16)))
    for name in ctrl:
        ref = name.startswith('ref_'); kw = yaml.safe_load(open(f'compose/configs/{"tr_" + D + "_pen_plane_s0" if ref else name}.yaml'))['env']; kw.pop('kind', None); ag = None
        for fam in FAMS:
            t0 = time.time(); env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=N, seed=SEED, families=[fam], acc_max=acc)))
            if ref:
                act = lambda env, obs: law(env, False)
            else:
                if ag is None:
                    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
                    ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev)); ag.eval()
                act = lambda env, obs: ag.actor_mean(obs)
            # commanded trajectories of the first M tasks (kinematic environment)
            env.gen.manual_seed(SEED); obs = env.reset(); T = env.cfg.max_steps
            q = torch.zeros((T + 1, M, 7), device=dev); q[0] = env.q[:M]; tip = torch.zeros((T + 1, M, 3), device=dev)
            t_end = torch.full((M,), -1, dtype=torch.long, device=dev); succ = torch.zeros(M, dtype=torch.bool, device=dev)
            x0 = lambda: env._points(*env._fk(env.q))[0][:M, 0]
            tip[0] = x0()
            with torch.no_grad():
                for t in range(T):
                    alive = t_end < 0
                    obs, r, term, trunc, info = env.step(act(env, obs), auto_reset=False)
                    q[t + 1] = env.q[:M]; tip[t + 1] = x0()
                    done = (info['success'] | info['died_jl'] | info['died_drift'])[:M] & alive
                    t_end[done] = t + 1; succ |= info['success'][:M] & alive
                    if env.done_persistent.all():
                        break
            t_end = torch.where(t_end < 0, torch.full_like(t_end, t + 1), t_end)
            # contact load at the tip: reaction along the set normal of the first point + friction against the motion of the tip
            vel = tip[1:] - tip[:-1]; vdir = vel / vel.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            et = env.eq_type[:M, 0]; sp = env.s_pt[:M, 0]; sd = env.s_dir[:M, 0]; dd = tip[:-1] - sp
            rad_s = dd / dd.norm(dim=-1, keepdim=True).clamp_min(1e-9); dc = dd - (dd * sd).sum(-1, keepdim=True) * sd; rad_c = dc / dc.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            nrm = torch.where((et == 1).view(1, M, 1), sd.expand_as(dd), torch.where((et == 3).view(1, M, 1), rad_s, torch.where((et == 4).view(1, M, 1), rad_c, torch.zeros_like(dd))))
            qn = q.cpu().numpy().astype(np.float64); te = t_end.cpu().numpy()
            for load, (fn, mu) in (('free', (0.0, 0.0)), ('contact', (10.0, 0.5))):
                f = (fn * nrm - mu * fn * vdir).cpu().numpy().astype(np.float64) if fn > 0 else None
                jobs = [(qn[:te[i] + 1, i], None if f is None else f[:te[i], i], 1.0) for i in range(M)]
                res = pool.map(replay, jobs, chunksize=4)
                qm = np.repeat(qn[:1], T + 1, 0)
                for i, (qi, s, p) in enumerate(res):
                    qm[:te[i] + 1, i] = qi; qm[te[i] + 1:, i] = qi[-1]
                sat = np.array([r[1] for r in res]); peak = np.array([r[2] for r in res])
                # residual of the measured joint positions and distance of the measured tip from the commanded one
                rmax = torch.zeros(M, device=dev); emax = torch.zeros(M, device=dev); qm_t = torch.tensor(qm, device=dev, dtype=torch.float32); q_save = env.q.clone()
                with torch.no_grad():
                    for t in range(int(te.max()) + 1):
                        qq = q_save.clone(); qq[:M] = qm_t[t]; p, R, J = env._fk(qq); x, Jx = env._points(p, R, J); _, rs = env._eq_rows(x, Jx)
                        on = torch.tensor(t <= te, device=dev)
                        rmax = torch.where(on, torch.maximum(rmax, rs[:M].norm(dim=1)), rmax); emax = torch.where(on, torch.maximum(emax, (x[:M, 0] - tip[t]).norm(dim=1)), emax)
                for k, v in (('resid_max', rmax.cpu().numpy()), ('tip_err_max', emax.cpu().numpy()), ('sat', sat), ('peak', peak), ('t_end', te), ('success', succ.cpu().numpy())):
                    out[f'{name}/{load}/{fam}/{k}'] = v
                ok = succ.cpu().numpy(); rm = rmax.cpu().numpy()[ok] * 1e3; em = emax.cpu().numpy()[ok] * 1e3      # the tasks the controller completes
                print(f'{name:22s} {fam:12s} {load:7s} completed {ok.mean():.2f} | measured residual [mm] median {np.median(rm):.2f} 95% {np.percentile(rm, 95):.2f} max {rm.max():.2f} | within 3 mm {np.mean(rm < 3):.3f} | '
                      f'tip error median {np.median(em):.1f} mm | saturated steps {sat[ok].mean():.3f}, tasks with any saturation {np.mean(sat[ok] > 0):.2f} | {time.time() - t0:.0f} s', flush=True)
        np.savez_compressed(f'compose/runs/failure/dyn_{D}{tag}.npz', **out)
    print('saved')


if __name__ == '__main__':
    main()
