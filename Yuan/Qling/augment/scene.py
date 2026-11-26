"""Scene, robot limits and tool of the augmentation study: development candidate of 2026-11-26, to be frozen before the
formal tests.  Parameters only (shared by the generator and by the independent verifier; the two share no code).

Real layout (whiteboard/common.py, whiteboard/marker_calib.json of 2026-11-17, emg/real/onestroke.py): the base plate of the
xArm7 sits on the table, the table surface is z = 0 of the base frame (calibrated tip heights -3 .. -15 mm over the board),
the whiteboard lies flat on the table, the marker tip is 0.132 m from the flange face along the flange z axis.

Three things are kept apart (plan, section 5):
  geometric reference plane   PLANE_Z, PLANE_N: where the task path lies and what the tool-point residuals refer to;
  collision world             the table as the half-space z < PLANE_Z, the arm's own links, the tool body;
  contact rule                which bodies may touch the table.  Arm links >= GROUND_FROM_LINK keep CLEAR above it (links 0 and 1
                              stand on it by construction); the tool body may touch it (no clearance required) and may not penetrate it.
The same tool body and the same contact rule hold for every constraint level of a tool; the levels differ by rows only.
"""
import math, os

L_REACH = 0.70                         # manufacturer's nominal reach of the xArm7 [m]: normalisation of scale and position only
SRC_DIAM = 0.10 * L_REACH              # diameter (largest distance of two path points) of every source pattern [m]
PLANE_Z = 0.0                          # reference plane and table surface, base frame [m]
PLANE_N = (0.0, 0.0, 1.0)
AXIS_T = (0.0, 0.0, -1.0)              # nominal tool axis (flange z) on the plane: pointing into the table
CLEAR = 0.005                          # required clearance of non-contact pairs [m]
GROUND_FROM_LINK = 2
SPHERE_DIR = '/home/lqin/sustained-line-following/emg/kinematics/spheres/xarm7'      # the arm's sphere sets (read only)
N_LINKS = 8

# joint limits of the model used so far (line-following repository, recovered from the xArm7 URDF) [rad]
LMT_LO = (-math.pi, -2.18, -math.pi, -0.11, -math.pi, -1.75, -math.pi)
LMT_UP = (math.pi, 2.18, math.pi, math.pi, math.pi, math.pi, math.pi)

# manufacturer's modified DH table of the xArm7 (alpha_{i-1} [rad], a_{i-1} [m], d_i [m]); used by the verifier only
MDH = ((0.0, 0.0, 0.267), (-math.pi / 2, 0.0, 0.0), (math.pi / 2, 0.0, 0.293), (math.pi / 2, 0.0525, 0.0),
       (math.pi / 2, 0.0775, 0.3425), (math.pi / 2, 0.0, 0.0), (-math.pi / 2, 0.076, 0.097))

# tool 'marker': reference point and axis in the flange frame, body as spheres on the axis (z [m], radius [m]).
# The holder file of the real tool is not at hand: the body below (a 12 mm sleeve that ends 19 mm before the tip, widening to
# the flange plate) is a placeholder to be replaced by the measured part before the freeze.
TOOLS = dict(
    marker=dict(tip=(0.0, 0.0, 0.132), axis=(0.0, 0.0, 1.0),
                spheres=tuple((0.0, 0.0, z, 0.012) for z in (0.113, 0.101, 0.089, 0.077, 0.065, 0.053, 0.041, 0.029)) + ((0.0, 0.0, 0.015, 0.025),)),
)

# Things the table pipeline needs per robot: area of the tables on the plane (x0, x1, y0, y1) [m], end of the radial table [m],
# the two class bits of a configuration as (joint index, threshold) (the shoulder side and the wrist side of the arm), and the
# table of random configurations the start projections take their seeds from.
ROBOT = os.environ.get('AUG_ROBOT', 'xarm7')
AREA = (-0.14, 0.92, -0.60, 0.60); R_TABLE = 1.10; CLS = ((1, 0.0), (5, 0.0)); SEED_TABLE = '/home/lqin/sustained-line-following/runs/paper_fill/ratio_assets/fk_table_xarm7.npz'

if ROBOT == 'fr3':
    # Replication on the FR3 (plan, section 4): the chain, limits and sphere sets of the line-following repository
    # (emg/robots/fr3, read only; its link frames are the modified DH frames below), the same marker on the flange face
    # (0.107 m along the axis of joint 7), base on the table, the same plane, clearance and contact rule.  Nominal reach 0.855 m.
    FLANGE = 0.107; L_REACH = 0.855; SRC_DIAM = 0.10 * L_REACH; SPHERE_DIR = '/home/lqin/sustained-line-following/emg/robots/fr3/collision_spheres'
    LMT_LO = (-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159); LMT_UP = (2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159)
    MDH = ((0.0, 0.0, 0.333), (-math.pi / 2, 0.0, 0.0), (math.pi / 2, 0.0, 0.316), (math.pi / 2, 0.0825, 0.0), (-math.pi / 2, -0.0825, 0.384), (math.pi / 2, 0.0, 0.0), (math.pi / 2, 0.088, 0.0))
    TOOLS = dict(marker=dict(tip=(0.0, 0.0, FLANGE + 0.132), axis=(0.0, 0.0, 1.0),
                             spheres=tuple((0.0, 0.0, FLANGE + z, 0.012) for z in (0.113, 0.101, 0.089, 0.077, 0.065, 0.053, 0.041, 0.029)) + ((0.0, 0.0, FLANGE + 0.015, 0.025),)))
    # class bits: joint 2 positive, joint 6 past pi (the axes of joints 5 and 7 are parallel at pi: the wrist's two sides)
    AREA = (-0.20, 1.10, -0.76, 0.76); R_TABLE = 1.36; CLS = ((1, 0.0), (5, math.pi)); SEED_TABLE = None          # no table in the repository: 300,000 uniform random configurations (augment/starts.py)
