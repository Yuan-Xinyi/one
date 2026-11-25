"""Configs of experiment F1 of the plan of 11-25 (a constraint that tightens on the way, xArm7, hard level, everything behind
the correction layer).  Base: the generalist trained behind the layer (rblayer_xarm7_hard_gen3_s<seed>.yaml).
  sw_when_s<k>    trained on the changing task; observes the phase and the progress left before the change, not the coming block
  sw_what_s<k>    + the null-space projector under the coming block (at the current configuration)
The coming block is drawn among brush_line, face_plane, brush_plane, pen_line, none; the change happens at 30-70 % of 0.8 m.
    python -m compose.make_configs_switch        # writes compose/configs/sw_*.yaml and compose/configs/night_switch.txt
"""
import yaml
KINDS = ['brush_line', 'face_plane', 'brush_plane', 'pen_line', 'none']
names = []
for tag, obs in (('when', 1), ('what', 2)):
    for s in (0, 1, 2):
        y = yaml.safe_load(open(f'compose/configs/rblayer_xarm7_hard_gen3_s{s}.yaml'))
        y['env'].update(families=['pen_plane'], L0=0.8, max_steps=400, switch_kinds=KINDS, switch_lo=0.3, switch_hi=0.7, obs_switch=obs)
        n = f'sw_{tag}_s{s}'; yaml.safe_dump(y, open(f'compose/configs/{n}.yaml', 'w'), sort_keys=False); names.append(n)
open('compose/configs/night_switch.txt', 'w').write('\n'.join(names) + '\n')
print(names)
