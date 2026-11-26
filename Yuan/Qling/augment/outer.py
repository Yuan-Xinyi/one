"""A kinematic outer bound used as evidence of infeasibility (plan, section 6: "infeasible with evidence" needs a necessary
condition that actual path points violate, with the tool offset and the tolerance counted).

The first two joint axes of the xArm7 meet at the shoulder point S = (0, 0, 0.267) of the base frame, which no joint moves.
The flange is at most R = 0.293 + 0.0525 + |(0.0775, 0.3425)| + |(0.076, 0.097)| from S (sum of the lengths of the link offsets
after S, triangle inequality).  With the tool point on the plane z = 0 and the tool axis within theta of the plane normal, the
flange is at height 0.132 cos(tilt) <= 0.132 and at most 0.132 sin(theta) from the tool point horizontally, so a tool point at
horizontal distance r from the base axis can only be reached when
    r <= 0.132 sin(theta) + sqrt(R^2 - (0.267 - 0.132)^2)                (0.820 m at 5 deg, 0.875 m at 30 deg)
A request is infeasible with evidence when one of its path points lies further out than this bound plus the position tolerance.
The bound ignores joint ranges and collisions, so it is loose: requests inside it are not thereby feasible.
"""
import math
import numpy as np
from . import scene as SC

S_Z = SC.MDH[0][2]; R_FLANGE = SC.MDH[2][2] + SC.MDH[3][1] + math.hypot(SC.MDH[4][1], SC.MDH[4][2]) + math.hypot(SC.MDH[6][1], SC.MDH[6][2])


def bound(cone_deg, tool='marker'):
    t = SC.TOOLS[tool]['tip'][2]; return t * math.sin(math.radians(cone_deg)) + math.sqrt(R_FLANGE ** 2 - (S_Z - t) ** 2)


def beyond(req, tol=0.003):
    """Largest horizontal distance of a path point from the base axis minus the bound (positive: infeasible with evidence)."""
    p = req.at(np.linspace(0.0, req.length, max(2, int(req.length / 0.002) + 1)))[0]; return float(np.hypot(p[:, 0], p[:, 1]).max() - bound(req.cone, req.tool) - tol)
