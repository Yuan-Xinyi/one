"""The plate tool and the constraint levels C1-C4 (plan, section 5): constants and the request type, without torch, shared by the
reference implementation (augment/levels.py) and the lean core (augment/fast.py).  See augment/levels.py for the definitions.
"""
import math
import numpy as np
from . import scene as SC, task as T

HX, HY, FZ = 0.05, 0.025, 0.12
SC.TOOLS.setdefault('plate', dict(tip=(HX, HY, FZ), axis=(0.0, 0.0, 1.0), pts=((HX, HY, FZ), (-HX, HY, FZ), (HX, -HY, FZ), (-HX, -HY, FZ)),
                                  # the four face corners as points, then the body: two spheres 1 mm above the face, the stem
                                  spheres=((HX, HY, FZ, 0.0), (-HX, HY, FZ, 0.0), (HX, -HY, FZ, 0.0), (-HX, -HY, FZ, 0.0), (0.025, 0.0, 0.095, 0.024), (-0.025, 0.0, 0.095, 0.024), (0.0, 0.0, 0.055, 0.02), (0.0, 0.0, 0.02, 0.025))))
LEVELS = ('C1', 'C2', 'C3', 'C4'); NROW = dict(C1=3, C2=4, C3=5, C4=6)
FREE = dict(C1=(1, 2, 3), C2=(2, 3), C3=(), C4=())          # face corners still subject to the penetration test (indices into pts)
TOL_PLANE, TOL_HEAD = 0.003, math.radians(1.0)
TOOL_SAFE = 3e-4          # [m] offset of the tool-table barrier for free corners (with zero offset the height decays to the end test's bound)


class LRequest(T.Request):
    """A request with a constraint level and, for C4, the in-plane direction of the long edge (angle to the base x axis [deg],
    before the request's own rotation psi is added)."""

    def __init__(self, family, inst, a, c, cone, level='C1', heading=90.0, psi=0.0, split='dev', tool='plate', uid=None):
        super().__init__(family, inst, a, c, cone, psi=psi, split=split, tool=tool, uid=uid); self.level, self.heading = level, float(heading)

    @property
    def id(self):
        return super().id + f'-{self.level}' + (f'-h{self.heading:g}' if self.level == 'C4' else '')

    @property
    def dir(self):
        a = math.radians(self.heading + self.psi); return np.array([math.cos(a), math.sin(a), 0.0])
