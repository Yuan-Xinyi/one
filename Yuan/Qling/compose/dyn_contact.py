"""Pen on a plane with a real contact.  The closed loop of compose/dyn_closed.py (torque-controlled xArm7 in MuJoCo, the
controller sees the measured joint positions), with the plane of the task present as a rigid surface: the pen ends in a
compliant tip (a ball of 10 mm radius on an isotropic spring, 2000 N/m), the surface is placed so that the tip is pressed
5 mm into its spring when the tool point is on the constraint plane (10 N nominal normal force), Coulomb friction 0.5.
Contact forces are those of the simulator; the servo does not know them.  The geometric constraint is unchanged: the
tool point of the kinematic model on the plane.  Reported: outcome, residual of the measured joint positions, and the
normal force of the contact over the episode (mean, and standard deviation within an episode).

    python -m compose.dyn_contact hard [slow=1] [acc=10] [names ...]      # compose/runs/failure/dynsurf_<level>_slow<s>.npz
"""
import sys, time
import numpy as np, mujoco, torch, yaml
from compose.dyn_replay import LINKS, EFFORT, URDF, ARMATURE, DAMPING, FRICTION, TOOL_MASS, TCP, OMEGA, ZETA, DT, SUB

M = 256; W_I = 10.0
K_TIP, D_TIP, R_TIP, PRESS, MU = 2000.0, 8.0, 0.010, 0.005, 0.5
_M = {}


def make_model():
    spec = mujoco.MjSpec.from_file(URDF)
    for b in spec.bodies:
        if b.name in LINKS:
            m, com, (r, l) = LINKS[b.name]
            b.mass = m; b.ipos = com; b.iquat = [1, 0, 0, 0]; b.explicitinertial = True; b.fullinertia = [np.nan] * 6
            b.inertia = [m * (3 * r * r + l * l) / 12] * 2 + [m * r * r / 2]
    last = [b for b in spec.bodies if b.name == 'link7'][0]
    tool = last.add_body(name='tool', pos=[0, 0, TCP / 2]); tool.mass = TOOL_MASS; tool.explicitinertial = True; tool.inertia = [TOOL_MASS * TCP * TCP / 12] * 2 + [1e-5]
    for j in spec.joints:
        j.armature = ARMATURE; j.damping = DAMPING; j.frictionloss = FRICTION
    tip = last.add_body(name='tip', pos=[0, 0, TCP]); tip.mass = 0.02; tip.explicitinertial = True; tip.inertia = [1e-6] * 3
    for k, ax in enumerate(([1, 0, 0], [0, 1, 0], [0, 0, 1])):
        tip.add_joint(name=f'tip{k}', type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax, stiffness=K_TIP, damping=D_TIP)
    tip.add_geom(name='tipball', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[R_TIP, 0, 0], friction=[MU, 0.005, 0.0001], contype=1, conaffinity=1)
    spec.worldbody.add_geom(name='surf', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], pos=[0, 0, -10], friction=[MU, 0.005, 0.0001], contype=1, conaffinity=1)
    spec.option.timestep = DT / SUB
    m = spec.compile(); m.jnt_limited[:] = 0
    m.geom_sameframe[m.geom('surf').id] = 0          # the surface is re-posed per task: its own frame must be used
    return m


def gains(m):
    d = mujoco.MjData(m); rng = np.random.default_rng(0); diag = np.zeros(7); Mf = np.zeros((m.nv, m.nv))
    for _ in range(200):
        d.qpos[:7] = rng.uniform(-2, 2, 7); mujoco.mj_forward(m, d); mujoco.mj_fullM(m, Mf, d.qM); diag = np.maximum(diag, np.diag(Mf)[:7])
    return OMEGA ** 2 * diag, 2 * ZETA * OMEGA * diag


def servo_step(args):
    qpos, qvel, q_tgt, ei, dt, sub, plane = args
    if 'm' not in _M:
        _M['m'] = make_model(); _M['g'] = gains(_M['m']); _M['d'] = mujoco.MjData(_M['m']); _M['gid'] = _M['m'].geom('surf').id
    m, (kp, kd), d, gid = _M['m'], _M['g'], _M['d'], _M['gid']; ki = kp * W_I
    pt, nrm = plane; z = nrm / np.linalg.norm(nrm); x = np.cross(z, [1.0, 0, 0]); x = np.cross(z, [0, 1.0, 0]) if np.linalg.norm(x) < 0.1 else x; x /= np.linalg.norm(x)
    quat = np.zeros(4); mujoco.mju_mat2Quat(quat, np.stack([x, np.cross(z, x), z], 1).reshape(-1)); m.geom_pos[gid] = pt; m.geom_quat[gid] = quat
    d.qpos[:] = qpos; d.qvel[:] = qvel; d.qacc_warmstart[:] = 0; q0 = qpos[:7].copy(); v_ref = (q_tgt - q0) / dt; sat = 0; ei = ei.copy(); h = dt / sub; fn = np.zeros(sub); f6 = np.zeros(6)
    for k in range(sub):
        mujoco.mj_step1(m, d)
        e = q0 + v_ref * ((k + 1) / sub) * dt - d.qpos[:7]
        tau = kp * e + kd * (v_ref - d.qvel[:7]) + ki * ei + d.qfrc_bias[:7]
        over = np.abs(tau / EFFORT).max() > 1.0; sat += over; d.qfrc_applied[:7] = np.clip(tau, -EFFORT, EFFORT)
        if not over:
            ei = np.clip(ei + e * h, -0.3 * EFFORT / ki, 0.3 * EFFORT / ki)
        mujoco.mj_step2(m, d)
        for c in range(d.ncon):
            mujoco.mj_contactForce(m, d, c, f6); fn[k] += f6[0]
    return d.qpos.copy(), d.qvel.copy(), sat / sub, ei, fn.mean(), (fn ** 2).mean()


def main():
    from multiprocessing import get_context
    from compose.env import ComposeEnv, ComposeConfig
    from compose.failure_study import law, SEED, dev, Agent, SUCCESS, JL, LEFT
    D = sys.argv[1]; opts = dict(a.split('=') for a in sys.argv[2:] if '=' in a); acc = float(opts.get('acc', 10)); slow = float(opts.get('slow', 1))
    ctrl = [a for a in sys.argv[2:] if '=' not in a] or ['ref_gpm', f'tr_{D}_gen3_s0', f'atacom_{D}_gen3_s0']
    dt = DT * slow; sub = int(round(SUB * slow)); scale = dict(dt=dt, qd_max=1.57 / slow, k_hold=5.0 / slow, acc_max=acc / slow ** 2)
    pool = get_context('spawn').Pool(int(opts.get('procs', 10))); out = {}; fam = 'pen_plane'
    for name in ctrl:
        ref = name.startswith('ref_'); kw = yaml.safe_load(open(f'compose/configs/{"tr_" + D + "_pen_plane_s0" if ref else name}.yaml'))['env']; kw.pop('kind', None); ag = None
        for mode in ('kinematic', 'surface'):
            t0 = time.time(); env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=M, seed=SEED, families=[fam], **scale)))
            if not ref and ag is None:
                ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
                ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev)); ag.eval()
            env.gen.manual_seed(SEED); obs = env.reset()
            # the surface: normal towards the side of the flange, shifted so that the ball is pressed PRESS into its spring on the constraint plane
            p, R, J = env._fk(env.q); nrm = env.s_dir[:, 0]; sgn = torch.sign((nrm * (-R[:, :, 2])).sum(-1)); sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
            n_out = (nrm * sgn.unsqueeze(1)).double().cpu().numpy(); surf = (env.s_pt[:, 0].double().cpu().numpy() - n_out * (R_TIP - PRESS))
            state = np.zeros((M, 10)); state[:, :7] = env.q.double().cpu().numpy(); vel = np.zeros((M, 10)); ei = np.zeros((M, 7)); sat_sum = np.zeros(M); f1 = np.zeros(M); f2 = np.zeros(M); cnt = np.zeros(M)

            def exec_fn(q, q_tgt):
                tg = q_tgt.double().cpu().numpy(); live = (~env.done_persistent).cpu().numpy()
                res = pool.map(servo_step, [(state[i], vel[i], tg[i], ei[i], dt, sub, (surf[i], n_out[i])) for i in range(M) if live[i]], chunksize=8); k = 0
                for i in range(M):
                    if live[i]:
                        state[i], vel[i], s, ei[i], a, b = res[k]; sat_sum[i] += s; f1[i] += a; f2[i] += b; cnt[i] += 1; k += 1
                return torch.tensor(state[:, :7], device=q.device, dtype=q.dtype)
            env.exec_fn = exec_fn if mode == 'surface' else None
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
            o = outcome.cpu().numpy(); te = t_end.cpu().numpy(); rm = rmax.cpu().numpy() * 1e3; fm = f1 / np.maximum(cnt, 1); fs = np.sqrt(np.maximum(f2 / np.maximum(cnt, 1) - fm ** 2, 0))
            for k, v in (('outcome', o), ('t_end', te), ('resid_max', rm), ('sat', sat_sum / np.maximum(cnt, 1)), ('force_mean', fm), ('force_std', fs)):
                out[f'{name}/{mode}/{fam}/{k}'] = v
            ok = o == 1
            print(f'{name:22s} {mode:9s} completed {ok.mean():.3f}  joint limit {np.mean(o == 2):.3f}  left {np.mean(o == 3):.3f}  time out {np.mean(o == 0):.3f} | completed tasks: largest residual [mm] median {np.median(rm[ok]):.2f} 95% {np.percentile(rm[ok], 95):.2f}'
                  + (f' | normal force [N] mean {np.median(fm[ok]):.1f}, variation within an episode {np.median(fs[ok]):.1f} | saturated servo steps {np.mean(sat_sum[ok] / np.maximum(cnt[ok], 1)):.3f}' if mode == 'surface' else '') + f' | {time.time() - t0:.0f} s', flush=True)
        np.savez_compressed(f'compose/runs/failure/dynsurf_{D}_slow{slow:g}.npz', **out)
    print('saved')


if __name__ == '__main__':
    main()
