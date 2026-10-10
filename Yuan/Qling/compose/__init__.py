"""Composable geometric constraints for the null-space framework.

A basic constraint is (p, S): a point p fixed in the tool frame must lie on
a geometric set S in the world (plane, line, point, sphere, cylinder, or a
region with tolerance).  A task constraint is a conjunction of basic
constraints; its Jacobian rows are stacked and the admissible motion is the
intersection of the null spaces.
"""
from .sets import Plane, Line, Point, Sphere, Cylinder, Disc, Band, Cone
from .constraint import PointOn, Composite, point_jacobian

__all__ = ['Plane', 'Line', 'Point', 'Sphere', 'Cylinder', 'Disc', 'Band', 'Cone',
           'PointOn', 'Composite', 'point_jacobian']
