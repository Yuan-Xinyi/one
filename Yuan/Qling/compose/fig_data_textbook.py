"""Data for the textbook-style report figures (saved to reports/fig_textbook/data.npz):
  equivalence of the two line representations (projector and policy-output differences per configuration,
  dihedral angle), and the sensitivity of the exact vs damped projector to the angle between two rows.
    python -m compose.fig_data_textbook
"""
import math, numpy as np, torch, yaml
from compose.env import ComposeEnv, ComposeConfig
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.stage2_traj.ppo import Agent  # noqa: E402
dev = 'cuda'; N = 2048
kw = yaml.safe_load(open('compose/configs/ineq_fb_b.yaml'))['env']; kw.pop('kind')
e2 = ComposeEnv(ComposeConfig(**dict(kw, n_envs=N, seed=7, families=['pen_planes']))); e2.reset()
e1 = ComposeEnv(ComposeConfig(**dict(kw, n_envs=N, seed=7, families=['pen_line']))); e1.reset()
e1.q[:] = e2.q; e1.s_pt[:, 0] = e2.s_pt[:, 0]; e1.s_dir[:, 0] = e2.prog_dir; e1.prog_dir[:] = e2.prog_dir; e1.prog_c[:] = e2.prog_c
e1.prog_e1[:] = e2.prog_e1; e1.phi0[:] = e2.phi0; e1.phi[:] = e2.phi; e1.q_prev[:] = e2.q_prev; e1.phi_prev[:] = e2.phi_prev
o1 = e1._obs(); o2 = e2._obs()
ag = Agent(e1.obs_dim, e1.act_dim, hidden_dim=512, init_log_std=-0.5, squashed_entropy=True).to(dev)
ag.load_state_dict(torch.load('compose/runs/ineq_fb_b/agent_final.pt', map_location=dev)); ag.eval()
with torch.no_grad():
    a1 = ag.actor_mean(o1); a2 = ag.actor_mean(o2)
P1 = e1._cache[0]; P2 = e2._cache[0]
dP = (P1 - P2).abs().amax(dim=(1, 2)); da = (a1 - a2).abs().amax(dim=1)
dih = torch.rad2deg(torch.acos((e2.s_dir[:, 0] * e2.s_dir[:, 1]).sum(-1).abs().clamp(max=1)))
# projector sensitivity: rows n1^T J and (cos b n1 + sin b n2)^T J at the same configurations
p, R, J = e1._fk(e1.q); x, Jx = e1._points(p, R, J); A, _ = e1._eq_rows(x, Jx); A = A[:256, :2]
P_ref = torch.eye(7, device=dev) - torch.linalg.pinv(A) @ A
angles = np.logspace(math.log10(0.01), math.log10(90), 40)
ex, dm = [], []
for b in angles:
    br = math.radians(b); T = torch.tensor([[1.0, 0.0], [math.cos(br), math.sin(br)]], device=dev)
    A2 = T.unsqueeze(0) @ A
    P_ex = torch.eye(7, device=dev) - torch.linalg.pinv(A2) @ A2
    Pd, _ = e1._projector(A2); Pd0, _ = e1._projector(A)
    ex.append(float((P_ex - P_ref).abs().amax(dim=(1, 2)).median())); dm.append(float((Pd - Pd0).abs().amax(dim=(1, 2)).median()))
np.savez('reports/fig_textbook/data.npz', dP=dP.cpu().numpy(), da=da.cpu().numpy(), dih=dih.cpu().numpy(),
         angles=angles, exact=np.array(ex), damped=np.array(dm))
print('saved; dP median %.1e, da median %.1e' % (float(dP.median()), float(da.median())))
