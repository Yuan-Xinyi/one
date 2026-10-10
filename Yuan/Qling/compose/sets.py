"""Target sets S in the world. Each set gives, at a query point x (B,3):

  residual(x) -> (B,k)   signed distances whose zero set is S (k = codimension);
  normals(x)  -> (B,k,3) gradients of those residuals (the constraint rows in
                 Cartesian space);
for a region (inequality constraint) k rows are margins >= 0 instead.

Equality sets:  Plane (k=1), Line (k=2), Point (k=3), Sphere (k=1), Cylinder (k=1).
Regions:        Disc (point within radius of a centre inside a plane: 1 equality row + 1 margin),
                Band (within distance of a line: 1 margin), Cone (direction within a half-angle,
                written as the second axis point lying in a Disc of the offset plane).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


@dataclass
class Plane:
    point: torch.Tensor      # (3,)
    normal: torch.Tensor     # (3,)
    kind = 'eq'
    codim = 1

    def residual(self, x):
        n = _unit(self.normal)
        return ((x - self.point) * n).sum(-1, keepdim=True)

    def normals(self, x):
        n = _unit(self.normal)
        return n.view(1, 1, 3).expand(x.shape[0], 1, 3)


@dataclass
class Line:
    point: torch.Tensor      # (3,)
    direction: torch.Tensor  # (3,)
    kind = 'eq'
    codim = 2

    def _frame(self):
        d = _unit(self.direction)
        a = torch.tensor([1.0, 0, 0], device=d.device, dtype=d.dtype)
        if float(torch.abs(d @ a)) > 0.9:
            a = torch.tensor([0, 1.0, 0], device=d.device, dtype=d.dtype)
        e1 = _unit(torch.cross(d, a, dim=0))
        e2 = torch.cross(d, e1, dim=0)
        return torch.stack([e1, e2])              # (2,3) normal-plane basis

    def residual(self, x):
        E = self._frame()
        return (x - self.point) @ E.T

    def normals(self, x):
        return self._frame().view(1, 2, 3).expand(x.shape[0], 2, 3)


@dataclass
class Point:
    point: torch.Tensor
    kind = 'eq'
    codim = 3

    def residual(self, x):
        return x - self.point

    def normals(self, x):
        return torch.eye(3, device=x.device, dtype=x.dtype).view(1, 3, 3).expand(x.shape[0], 3, 3)


@dataclass
class Sphere:
    centre: torch.Tensor
    radius: float
    kind = 'eq'
    codim = 1

    def residual(self, x):
        return (x - self.centre).norm(dim=-1, keepdim=True) - self.radius

    def normals(self, x):
        return _unit(x - self.centre).unsqueeze(1)


@dataclass
class Cylinder:
    point: torch.Tensor
    axis: torch.Tensor
    radius: float
    kind = 'eq'
    codim = 1

    def _radial(self, x):
        a = _unit(self.axis)
        r = x - self.point
        return r - (r * a).sum(-1, keepdim=True) * a

    def residual(self, x):
        return self._radial(x).norm(dim=-1, keepdim=True) - self.radius

    def normals(self, x):
        return _unit(self._radial(x)).unsqueeze(1)


@dataclass
class Disc:
    """Point inside a disc: on the plane (equality) and within `radius` of
    `centre` (margin >= 0).  The tolerance cone of a tool axis is this set for
    the axis point at distance d: radius = d * tan(theta_max)."""
    centre: torch.Tensor
    normal: torch.Tensor
    radius: float
    kind = 'mixed'
    codim = 1

    def residual(self, x):
        n = _unit(self.normal)
        return ((x - self.centre) * n).sum(-1, keepdim=True)

    def normals(self, x):
        n = _unit(self.normal)
        return n.view(1, 1, 3).expand(x.shape[0], 1, 3)

    def margin(self, x):
        n = _unit(self.normal)
        r = x - self.centre
        r = r - (r * n).sum(-1, keepdim=True) * n
        return self.radius - r.norm(dim=-1, keepdim=True)

    def margin_normals(self, x):
        n = _unit(self.normal)
        r = x - self.centre
        r = r - (r * n).sum(-1, keepdim=True) * n
        return (-_unit(r)).unsqueeze(1)


@dataclass
class Band:
    """Point within `radius` of a line (inequality only)."""
    point: torch.Tensor
    direction: torch.Tensor
    radius: float
    kind = 'ineq'
    codim = 0

    def _radial(self, x):
        d = _unit(self.direction)
        r = x - self.point
        return r - (r * d).sum(-1, keepdim=True) * d

    def margin(self, x):
        return self.radius - self._radial(x).norm(dim=-1, keepdim=True)

    def margin_normals(self, x):
        return (-_unit(self._radial(x))).unsqueeze(1)


def Cone(apex_set, axis, d, theta_max_deg):
    """The tolerance cone 'tool axis within theta_max of `axis`', expressed as
    a Disc for the tool point at distance d along the tool axis: the disc
    lies in the plane offset by d along `axis` from the apex set's reference
    point (centre moves with the tip; see Composite for the moving version)."""
    a = _unit(axis)
    return Disc(centre=apex_set.point + d * a, normal=a, radius=d * math.tan(math.radians(theta_max_deg)))
