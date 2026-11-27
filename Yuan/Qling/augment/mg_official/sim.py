"""Execution side of the official-MimicGen baseline.  Runs in the official environment (python 3.8, /home/lqin/ext/mimicgen_official/env)
as a script; it imports nothing of the augment package.  Official code used unchanged: mimicgen (pose transform of the source
segment, waypoint trajectory with its interpolation segment, execution loop, robosuite interface), robomimic's robosuite wrapper,
robosuite v1.4.1 (operational-space pose controller, MuJoCo 2.3.2).  Added here, because robosuite v1.4.1 has no xArm7 and no
drawing task: the xArm7 model file of robosuite's own master branch (xarm7_assets, joint ranges set to the study's), the marker
as a tool without actuation (marker.xml), an empty-arena task, and the MimicGen interface of that task (one object: the pattern frame).
    python sim.py fk                       # control-site poses at fixed joint values (compared with the study's kinematics by judge.py)
    python sim.py run <in.npz> <out.npz> <i0> <i1>
Settings: reports/augment_mimic_official_settings_1128_zh.md.
"""
import json, os, sys, time
import numpy as np
import robosuite
from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import EmptyArena
from robosuite.models.grippers import GRIPPER_MAPPING
from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
from robosuite.models.tasks import ManipulationTask
from robosuite.robots import ROBOT_CLASS_MAPPING, SingleArm
from robosuite.utils.observables import Observable, sensor
import robomimic.utils.obs_utils as ObsUtils
from robomimic.envs.env_robosuite import EnvRobosuite
import mimicgen.utils.pose_utils as PoseUtils
from mimicgen.datagen.waypoint import WaypointSequence, WaypointTrajectory
from mimicgen.env_interfaces.robosuite import RobosuiteInterface

HERE = os.path.dirname(os.path.abspath(__file__)); ASSETS = os.environ.get('MG_XARM7', '/home/lqin/ext/mimicgen_official/xarm7_assets')
LO = (-np.pi, -2.18, -np.pi, -0.11, -np.pi, -1.75, -np.pi); UP = (np.pi, 2.18, np.pi, np.pi, np.pi, np.pi, np.pi)          # augment/scene.py
TOOL = os.environ.get('MG_TOOL', 'marker')          # marker | plate
CFG = dict(friction=os.environ.get('MG_FRICTION', 'file'), n_interp=int(os.environ.get('MG_INTERP', '5')), n_fixed=int(os.environ.get('MG_FIXED', '0')), n_hold=int(os.environ.get('MG_HOLD', '20')),
           noise=float(os.environ.get('MG_NOISE', '0.0')), init_noise=os.environ.get('MG_INIT_NOISE', 'default'))


class XArm7Aug(ManipulatorModel):
    INIT = np.zeros(7)

    def __init__(self, idn=0):
        super().__init__(os.path.join(ASSETS, 'robot.xml'), idn=idn)
        for j, lo, hi in zip(self._elements['joints'], LO, UP):
            j.set('range', '{} {}'.format(lo, hi)); j.set('limited', 'true')
            if CFG['friction'] != 'file':
                j.set('frictionloss', CFG['friction'])

    @property
    def default_mount(self):
        return None

    @property
    def default_gripper(self):
        return 'MarkerTool'

    @property
    def default_controller_config(self):
        return 'default_panda'

    @property
    def init_qpos(self):
        return np.array(XArm7Aug.INIT)

    @property
    def base_xpos_offset(self):
        return {'bins': (0, 0, 0), 'empty': (0, 0, 0), 'table': lambda table_length: (0, 0, 0)}

    @property
    def top_offset(self):
        return np.array((0, 0, 1.0))

    @property
    def _horizontal_radius(self):
        return 0.5

    @property
    def arm_type(self):
        return 'single'


class MarkerTool(GripperModel):
    def __init__(self, idn=0):
        super().__init__(os.path.join(HERE, TOOL + '.xml'), idn=idn)

    def format_action(self, action):
        return action

    @property
    def init_qpos(self):
        return None

    @property
    def _important_geoms(self):
        return {'left_finger': [], 'right_finger': [], 'left_fingerpad': [], 'right_fingerpad': []}


ROBOT_CLASS_MAPPING['XArm7Aug'] = SingleArm; GRIPPER_MAPPING['MarkerTool'] = MarkerTool


class DrawFree(SingleArmEnv):
    """xArm7 with the marker over an empty arena; the table surface is the arena floor (z = 0 = the base plane).  The task has
    no success test of its own: the executed joint path is judged afterwards by the study's verifier."""

    def __init__(self, robots, use_object_obs=True, **kw):
        self.pattern_pose = np.eye(4); super().__init__(robots=robots, env_configuration='default', mount_types=None, gripper_types='MarkerTool', **kw)

    def reward(self, action=None):
        return 0.0

    def _load_model(self):
        super()._load_model(); self.robots[0].robot_model.set_base_xpos(self.robots[0].robot_model.base_xpos_offset['empty'])
        arena = EmptyArena(); arena.set_origin([0, 0, 0]); self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=[r.robot_model for r in self.robots], mujoco_objects=None)

    def _setup_observables(self):
        obs = super()._setup_observables()          # robomimic's wrapper asks for an object observation: the pattern frame's origin

        @sensor(modality='object')
        def pattern_pos(obs_cache):
            return np.array(self.pattern_pose[:3, 3])

        obs['pattern_pos'] = Observable(name='pattern_pos', sensor=pattern_pos, sampling_rate=self.control_freq); return obs

    def _check_success(self):
        return False


class MG_DrawFree(RobosuiteInterface):
    def get_object_poses(self):
        return dict(pattern=np.array(self.env.pattern_pose))

    def get_subtask_term_signals(self):
        return dict()

    def action_to_gripper_action(self, action):
        return action[6:]


def make():
    ObsUtils.initialize_obs_utils_with_obs_specs(obs_modality_specs=dict(obs=dict(low_dim=['robot0_eef_pos'], rgb=[])))
    kw = dict(robots='XArm7Aug', controller_configs=load_controller_config(default_controller='OSC_POSE'), control_freq=20, hard_reset=False, horizon=100000)
    if CFG['init_noise'] != 'default':
        kw['initialization_noise'] = None if CFG['init_noise'] == 'none' else dict(magnitude=float(CFG['init_noise']), type='gaussian')
    env = EnvRobosuite(env_name='DrawFree', render=False, render_offscreen=False, use_image_obs=False, **kw); return env, MG_DrawFree(env.env)


def joints(env):
    return np.array(env.env.sim.data.qpos[env.env.robots[0]._ref_joint_pos_indexes])


def run_one(env, iface, q0, pos, rot, src_obj, obj):
    """One generation attempt, in the order of mimicgen's DataGenerator.generate for one object-centric subtask."""
    XArm7Aug.INIT = np.array(q0); env.env.robots[0].init_qpos = np.array(q0); env.env.pattern_pose = np.array(obj); env.reset(); cur = iface.get_datagen_info()
    tg = np.tile(np.eye(4), (len(pos), 1, 1)); tg[:, :3, :3] = rot; tg[:, :3, 3] = pos; src = np.concatenate([tg[0:1], tg], 0); g = np.zeros((len(src), 0))
    tr = PoseUtils.transform_source_data_segment_using_object_pose(obj_pose=cur.object_poses['pattern'], src_eef_poses=src, src_obj_pose=np.array(src_obj))
    traj = WaypointTrajectory(); traj.add_waypoint_sequence(WaypointSequence.from_poses(poses=cur.eef_pose[None], gripper_actions=g[0:1], action_noise=CFG['noise']))
    seg = WaypointTrajectory(); seg.add_waypoint_sequence(WaypointSequence.from_poses(poses=tr, gripper_actions=g, action_noise=CFG['noise']))
    traj.merge(seg, num_steps_interp=CFG['n_interp'], num_steps_fixed=CFG['n_fixed'], action_noise=0.0); traj.pop_first()
    if CFG['n_hold']:
        traj.add_waypoint_sequence_for_target_pose(pose=tr[-1], gripper_action=g[0], num_steps=CFG['n_hold'], skip_interpolation=True, action_noise=0.0)
    res = traj.execute(env=env, env_interface=iface); i0 = CFG['n_interp'] + 1 + CFG['n_fixed'] - 1          # index of the state in which the first target of the segment has been commanded for the last time before the segment moves on
    Q = np.array([s[1:8] for s in res['states']] + [joints(env)]); tip = np.array([d.eef_pose[:3, 3] for d in res['datagen_infos']] + [iface.get_robot_eef_pose()[:3, 3]])
    return Q[i0:], tip[i0:], len(res['states'])


def main():
    env, iface = make()
    if sys.argv[1] == 'fk':
        rng = np.random.default_rng(0); out = []
        for _ in range(4):
            q = rng.uniform(np.maximum(LO, -2.0), np.minimum(UP, 2.0)); env.env.sim.data.qpos[env.env.robots[0]._ref_joint_pos_indexes] = q; env.env.sim.forward(); out.append(dict(q=q.tolist(), pose=iface.get_robot_eef_pose().tolist()))
        print('FK ' + json.dumps(out)); return
    z = np.load(sys.argv[2]); i0, i1 = int(sys.argv[4]), int(sys.argv[5]); off = z['off']; Qs, Ts, n, tt, idx = [], [], [], [], []
    for i in range(i0, min(i1, len(off) - 1)):
        t0 = time.perf_counter(); np.random.seed(i); a, b = off[i], off[i + 1]
        try:
            Q, tip, steps = run_one(env, iface, z['q0'][i], z['pos'][a:b], z['rot'][a:b], z['src_obj'], z['obj'][i])
        except Exception as e:          # an unstable simulation ends the attempt
            print('request', i, 'failed:', type(e).__name__, str(e)[:120], flush=True); Q, tip, steps = np.zeros((0, 7)), np.zeros((0, 3)), 0; env, iface = make()
        Qs.append(Q); Ts.append(tip); n.append(len(Q)); tt.append(time.perf_counter() - t0); idx.append(i)
    np.savez_compressed(sys.argv[3], idx=np.array(idx), n=np.array(n), Q=np.concatenate(Qs) if Qs else np.zeros((0, 7)), tip=np.concatenate(Ts) if Ts else np.zeros((0, 3)), t=np.array(tt), cfg=json.dumps(CFG))
    print('done', i0, i1, 'time', float(np.sum(tt)), flush=True)


if __name__ == '__main__':
    main()
