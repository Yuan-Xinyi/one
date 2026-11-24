"""The three manipulators of the cross-robot study and how a task is scaled to each.

The tools are the same on every robot (pen of 0.15 m, brush and plate of half length 0.04 m).  The sets scale with the
size of the workspace: the task length and the radii of spheres and cylinders are multiplied by the ratio of the rms
spread of the tool tip over uniform joint samples (xArm7 0.62 m, Cobotta 0.36 m, Luna 0.87 m).  The joint speed bound is
half the smallest joint speed limit of the robot, and the step budget keeps the time a straight task needs at full speed
in the same proportion.  Constraints besides the task's rows are the joint limits only, on all three robots (no floor,
self-collision or balance condition on the Luna).
"""
ROBOTS = dict(xarm7=dict(scale=1.0, qd_max=1.57, steps=1.0),
              cobotta=dict(scale=0.6, qd_max=1.57, steps=1.0),
              luna=dict(scale=1.4, qd_max=0.567, steps=1.5))
LEVELS = dict(std=dict(L0=0.4, max_steps=200, jl_start_margin=0.15), hard=dict(L0=0.8, max_steps=300, jl_start_margin=0.05))
LABEL = dict(xarm7='xArm7 (7 joints)', cobotta='Cobotta (6 joints)', luna='Luna (13 joints)')


def env_kwargs(robot, level):
    """Environment keywords of a robot at a difficulty level (the xArm7 ones are those of the transfer study)."""
    r = ROBOTS[robot]; lv = LEVELS[level]
    kw = dict(L0=round(lv['L0'] * r['scale'], 3), max_steps=int(round(lv['max_steps'] * r['steps'])), jl_start_margin=lv['jl_start_margin'])
    if robot != 'xarm7':
        kw.update(robot=robot, qd_max=r['qd_max'], sphere_r_lo=round(0.15 * r['scale'], 3), sphere_r_hi=round(0.35 * r['scale'], 3))
    return kw
