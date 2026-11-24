"""Record one evaluation task of compose/failure_study.py executed by one controller: the joint trajectory up to the end of
the episode in the format of compose.record (so the render scripts can draw it), with the normalised joint positions,
the progress, the constraint residual and the outcome.
    python -m compose.record_case hard brush_line 123 ref_gpm compose/runs/failure/cases/x_gpm.npz
"""
import sys, numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from compose.failure_study import law, N, SEED, dev, Agent

D, fam, idx, name, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
ref = name.startswith('ref_')
kw = yaml.safe_load(open(f'compose/configs/{"tr_" + D + "_pen_plane_s0" if ref else name}.yaml'))['env']; kw.pop('kind', None)
env = ComposeEnv(ComposeConfig(**dict(kw, n_envs=N, seed=SEED, families=[fam])))
if not ref:
    ag = Agent(env.obs_dim, env.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
    ag.load_state_dict(torch.load(f'compose/runs/{name}/agent_final.pt', map_location=dev)); ag.eval()
env.gen.manual_seed(SEED); obs = env.reset(); i = idx
task = dict(r_tool=env.r_tool[i], p_act=env.p_act[i], eq_type=env.eq_type[i], s_pt=env.s_pt[i], s_dir=env.s_dir[i], s_rad=env.s_rad[i], prog_dir=env.prog_dir[i],
            prog_c=env.prog_c[i], ch_act=env.ch_act[i], ch_a=env.ch_a[i], ch_c=env.ch_c[i], ch_r=env.ch_r[i], sph_c=env.sph_c[i], sph_r=env.sph_r[i], sph_act=env.sph_act[i])
task = {k: v.cpu().numpy().copy() for k, v in task.items()}; prog_type = int(env.prog_type[i])
qs = [env.q[i].clone()]; prog = [0.0]; resid = [0.0]; outcome = 'timeout'
with torch.no_grad():
    for t in range(env.cfg.max_steps):
        a = law(env, name == 'ref_gpm_margin') if ref else ag.actor_mean(obs)
        obs, r, term, trunc, info = env.step(a, auto_reset=False)
        qs.append(env.q[i].clone()); prog.append(float(info['progress'][i]))
        p, R, J = env._fk(env.q); x, Jx = env._points(p, R, J); _, res = env._eq_rows(x, Jx); resid.append(float(res[i].norm()))
        if bool(info['success'][i]) or bool(info['died_jl'][i]) or bool(info['died_drift'][i]):
            outcome = 'success' if bool(info['success'][i]) else ('joint limit' if bool(info['died_jl'][i]) else 'constraint left'); break
Q = torch.stack(qs); qn = (2 * (Q - env.lo) / (env.hi - env.lo) - 1).cpu().numpy()
np.savez(out, q=Q.cpu().numpy(), qn=qn, progress=np.array(prog), residual=np.array(resid), outcome=outcome, controller=name, family=fam, index=idx, level=D,
         prog_type=prog_type, floor_z=env.cfg.floor_z, L0=env.cfg.L0, tcp_offset=env.cfg.tcp_offset, dt=env.cfg.dt, drift_tol=env.cfg.drift_tol, **task)
print(f'{name} on {fam} #{idx} ({D}): {outcome} after {len(qs) - 1} steps, progress {prog[-1]:.2f}, largest |q_bar| {np.abs(qn[-1]).max():.3f} at joint {int(np.abs(qn[-1]).argmax()) + 1} -> {out}')
