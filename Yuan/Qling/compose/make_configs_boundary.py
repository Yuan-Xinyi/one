"""Configs of the boundary study (which part of the result is due to the interface, the training set, the difficulty level):
every config is the transfer-study config of the same level and seed with a few keys changed.
    python -m compose.make_configs_boundary
Names: <prefix>_<std|hard>_<tag>_s<seed>, listed per group in compose/configs/bd_<group>.txt
  atacom / e2e  : the two baselines of the standard level, repeated at the hard level
  task          : end-effector action (6-D twist, minimum-norm joint velocity), no projection, tolerance 3 mm / 20 mm
  rowobs        : projected action, the policy observes the raw rows instead of the projector
  e2ep          : end-to-end action, the projector added to the observation
  res           : projected action written as a residual on the projected progress direction
  tr ... face_line / gen4 / gen5 : a five-row specialist and generalists whose training set contains the tightest family
  long          : the proposed interface at the hard level with four times the training steps (seed 0)
"""
import yaml
SPEC = ['pen_plane', 'pen_line', 'brush_plane', 'face_plane', 'brush_line']
GEN3 = ['pen_plane', 'pen_line', 'face_plane']
groups = {}


def make(prefix, diff, tag, seed, fams, group, total=None, **env_kw):
    c = yaml.safe_load(open(f'compose/configs/tr_{diff}_pen_plane_s{seed}.yaml'))
    c['env']['families'] = list(fams); c['env'].update(env_kw)
    if total: c['ppo']['total_timesteps'] = total
    name = f'{prefix}_{diff}_{tag}_s{seed}'
    yaml.safe_dump(c, open(f'compose/configs/{name}.yaml', 'w'), sort_keys=False); groups.setdefault(group, []).append(name)


E2E = dict(interface='e2e', obs_projector=False, obs_rows_all=True)
for seed in (0, 1, 2):
    for tag, fams in [(f, [f]) for f in SPEC] + [('gen3', GEN3)]:
        make('atacom', 'hard', tag, seed, fams, 'atacom_hard', interface='atacom', atacom_newton=True)
    make('e2e', 'hard', 'gen3_tol3', seed, GEN3, 'e2e_hard', **E2E)
    make('e2e', 'hard', 'gen3_tol20', seed, GEN3, 'e2e_hard', **E2E, drift_tol=0.02)
    for diff in ('std', 'hard'):
        g = 'probe' if seed == 0 else 'probe_s12'
        make('task', diff, 'gen3_tol3', seed, GEN3, g, interface='task', obs_projector=False, obs_task_rows=True)
        make('task', diff, 'gen3_tol20', seed, GEN3, g, interface='task', obs_projector=False, obs_task_rows=True, drift_tol=0.02)
        make('rowobs', diff, 'gen3', seed, GEN3, g, obs_projector=False, obs_rows_all=True)
        make('e2ep', diff, 'gen3_tol20', seed, GEN3, g, interface='e2e', obs_projector=True, obs_rows_all=True, drift_tol=0.02)
        for tag, fams in (('pen_plane', ['pen_plane']), ('brush_line', ['brush_line']), ('gen3', GEN3)):
            make('res', diff, tag, seed, fams, g, act_residual=1.0)
        make('tr', diff, 'face_line', seed, ['face_line'], g)
        make('tr', diff, 'gen4', seed, GEN3 + ['brush_line'], g)
        make('tr', diff, 'gen5', seed, GEN3 + ['brush_line', 'face_line'], g)
for tag, fams in (('pen_plane', ['pen_plane']), ('brush_line', ['brush_line']), ('gen4', GEN3 + ['brush_line'])):
    make('long', 'hard', tag, 0, fams, 'long', total=160000000)
    for seed in (() if tag == 'gen4' else (1, 2)):          # two further seeds of the two specialists
        make('long', 'hard', tag, seed, fams, 'long_s12', total=160000000)
for seed in (0, 1, 2):          # the ATACOM generalist with the tightest family in its training set (counterpart of tr ... gen4)
    for diff in ('std', 'hard'):
        make('atacom', diff, 'gen4', seed, GEN3 + ['brush_line'], 'atacom_gen4', interface='atacom', atacom_newton=True)
for g, names in groups.items():
    open(f'compose/configs/bd_{g}.txt', 'w').write('\n'.join(names) + '\n'); print(g, len(names))
