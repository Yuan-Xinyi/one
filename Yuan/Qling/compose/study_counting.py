"""Dimension counting of composed point-on-set constraints on the xArm7
chain: for random configurations the target sets are placed through the
current tool points (so the constraint holds), the equality rows are
stacked and their rank gives the number of independent constraints; the
rigid-body freedom is 6 - rank, the arm's null space 7 - rank.  Generic
cases confirm the counting table; the degenerate cases show where stacking
loses rank.

    python -m compose.study_counting
"""
import math
import torch
from drag.ijrr_root import add_ijrr_path
add_ijrr_path()
from Yuan.IJRR.kinematics.batched_chain_kin import BatchedChainKinematics  # noqa: E402
from compose import Plane, Line, Point, Sphere, Disc, PointOn, Composite, point_jacobian  # noqa: E402

torch.manual_seed(0)
dev = 'cpu'
kin = BatchedChainKinematics('xarm7', device=dev, dtype=torch.float64, tcp_offset=0.15)
B = 64
q = kin.lmt_lo + (kin.lmt_up - kin.lmt_lo) * torch.rand((B, 7), dtype=torch.float64) * 0.6 + 0.2 * (kin.lmt_up - kin.lmt_lo)
p, R, J, _ = kin.tcp_fk_jac(q)


def rnd_dir():
    v = torch.randn(3, dtype=torch.float64)
    return v / v.norm()


def tool_pt(x, y, z):
    return torch.tensor([x, y, z], dtype=torch.float64)


def through(r_tool, i, kind, **kw):
    """A set of the given kind passing through tool point r_tool at batch element i."""
    x, _ = point_jacobian(p[i:i + 1], R[i:i + 1], J[i:i + 1], r_tool)
    x = x[0]
    if kind == 'plane':
        return Plane(x, kw.get('normal', rnd_dir()))
    if kind == 'line':
        return Line(x, kw.get('direction', rnd_dir()))
    if kind == 'point':
        return Point(x)
    if kind == 'sphere':
        return Sphere(x + 0.3 * rnd_dir(), 0.3)


def analyse(builder, label):
    ranks = []
    for i in range(B):
        comp = Composite(builder(i))
        a = comp.analyse(p[i:i + 1], R[i:i + 1], J[i:i + 1], tol=1e-8)
        ranks.append(int(a['rank'][0]))
    ranks = torch.tensor(ranks)
    rows = Composite(builder(0)).n_eq
    print(f'{label:52s} rows {rows}  rank {int(ranks.min())}..{int(ranks.max())}  body free {6 - int(ranks.max())}  arm null {7 - int(ranks.max())}')


tip = tool_pt(0, 0, 0)
brush = [tool_pt(-0.03, 0, 0), tool_pt(0.03, 0, 0)]
plate3 = [tool_pt(-0.03, 0, 0), tool_pt(0.03, 0, 0), tool_pt(0, 0.04, 0)]
plate4 = plate3 + [tool_pt(0, -0.04, 0)]
print('=== generic placements (sets through the current tool points, random normals/directions)')
analyse(lambda i: [PointOn(tip, through(tip, i, 'plane'))], 'pen on a surface')
analyse(lambda i: [PointOn(tip, through(tip, i, 'line'))], 'pen on a line')
analyse(lambda i: [PointOn(tip, through(tip, i, 'plane')), PointOn(tip, through(tip, i, 'plane'))], 'pen on two surfaces (= line)')
analyse(lambda i: [PointOn(tip, through(tip, i, 'point'))], 'pen tip at a point')
analyse(lambda i: [PointOn(tip, through(tip, i, 'sphere'))], 'pen on a sphere')
analyse(lambda i: (lambda n: [PointOn(r, through(r, i, 'plane', normal=n)) for r in brush])(rnd_dir()), 'brush: 2 points on one surface')
analyse(lambda i: (lambda d: [PointOn(r, through(r, i, 'line', direction=d)) for r in brush])(rnd_dir()), 'brush edge on a line: 2 points x line')
analyse(lambda i: (lambda n: [PointOn(r, through(r, i, 'plane', normal=n)) for r in plate3])(rnd_dir()), 'face on a surface: 3 points x surface')
analyse(lambda i: (lambda n: [PointOn(r, through(r, i, 'plane', normal=n)) for r in plate4])(rnd_dir()), 'face on a surface: 4 points x surface (1 redundant)')
analyse(lambda i: [PointOn(tip, through(tip, i, 'point')), PointOn(tool_pt(0, 0, -0.1), through(tool_pt(0, 0, -0.1), i, 'point'))],
        'two points fixed (5 independent of 6 rows)')


print('=== degenerate placements')
# two points on the same line but the line passes through both: the brush edge IS the line direction
analyse(lambda i: (lambda d: [PointOn(r, through(r, i, 'line', direction=d)) for r in brush])(
    (R[i] @ torch.tensor([1.0, 0, 0], dtype=torch.float64))), 'brush edge on a line ALONG the edge (rank 3 of 4)')
# three collinear points on a surface
col3 = [tool_pt(-0.03, 0, 0), tool_pt(0, 0, 0), tool_pt(0.03, 0, 0)]
analyse(lambda i: (lambda n: [PointOn(r, through(r, i, 'plane', normal=n)) for r in col3])(rnd_dir()), 'three COLLINEAR points on a surface (rank 2 of 3)')
# pen exactly normal to the surface encoded as the axis point on the offset plane
def normal_pen(i):
    n = R[i] @ torch.tensor([0, 0, 1.0], dtype=torch.float64)        # surface normal = current tool axis
    return [PointOn(tip, through(tip, i, 'plane', normal=n)), PointOn(tool_pt(0, 0, -0.1), through(tool_pt(0, 0, -0.1), i, 'plane', normal=n))]
analyse(normal_pen, 'pen EXACTLY normal: tip + axis point on parallel planes (rank 1 of 2)')
def tilted_pen(i):
    n = R[i] @ torch.tensor([math.sin(0.3), 0, math.cos(0.3)], dtype=torch.float64)   # 17 deg off the axis
    return [PointOn(tip, through(tip, i, 'plane', normal=n)), PointOn(tool_pt(0, 0, -0.1), through(tool_pt(0, 0, -0.1), i, 'plane', normal=n))]
analyse(tilted_pen, 'pen tilted 17 deg: tip + axis point on parallel planes (rank 2)')
# the same point constrained to the same plane twice
analyse(lambda i: (lambda n: [PointOn(tip, through(tip, i, 'plane', normal=n)), PointOn(tip, through(tip, i, 'plane', normal=n))])(rnd_dir()),
        'pen on the SAME surface twice (rank 1 of 2)')
