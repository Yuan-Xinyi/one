"""Task definition of the augmentation study: source patterns, the geometric transform of a request, the target path.
Numpy only; read by the generators and by the independent verifier (it is the specification, not a solver).

A source pattern is a planar parametric curve, normalised so that its diameter (largest distance of two of its points) is 1 and
its bounding box is centred at the origin.  A request places it on the reference plane:
    p(s) = c + a * SRC_DIAM * Rot(psi) * xy(s),      s = arc length of the transformed path [m], 0 .. length
with one scale a, one in-plane rotation psi and one centre c for the whole path.  Progress is the arc length along the path in
its own order (a self-intersecting path keeps its order; nothing here is matched by nearest point).
Families (parameters in PAR; corners are explicit arcs):
  s_curve    one period of a sine                       amp
  arc        open circular arc                          angle [deg]
  spiral     Archimedean spiral from r0 to 1            turns, r0
  round_rect closed rectangle with circular corners     aspect, corner (radius / short side); starts at the middle of a long side
  switchback parallel passes joined by half circles     passes, pitch (pitch / pass length)
  loops      prolate trochoid (a row of loops)          loops, k (> 1: the curve crosses itself once per loop)
"""
import math
import numpy as np
from . import scene as SC

ND = 40001          # samples of the dense table of a pattern


def _arcs(segs, n):
    """Polyline pieces ('L', p0, p1) and arcs ('A', centre, radius, a0, a1) -> n points uniform in the piecewise parameter."""
    lens = [np.linalg.norm(np.subtract(s[2], s[1])) if s[0] == 'L' else abs(s[4] - s[3]) * s[2] for s in segs]
    cum = np.concatenate([[0.0], np.cumsum(lens)]); t = np.linspace(0.0, cum[-1], n); out = np.zeros((n, 2))
    for i, s in enumerate(segs):
        m = (t >= cum[i]) & (t <= cum[i + 1]) if i == len(segs) - 1 else (t >= cum[i]) & (t < cum[i + 1])
        f = (t[m] - cum[i]) / max(lens[i], 1e-12)
        if s[0] == 'L':
            out[m] = np.asarray(s[1])[None] + f[:, None] * (np.asarray(s[2]) - np.asarray(s[1]))[None]
        else:
            a = s[3] + f * (s[4] - s[3]); out[m] = np.asarray(s[1])[None] + s[2] * np.stack([np.cos(a), np.sin(a)], 1)
    return out


def raw(family, par, n=ND):
    u = np.linspace(0.0, 1.0, n)
    if family == 's_curve':
        return np.stack([u, par['amp'] * np.sin(2 * math.pi * u)], 1)
    if family == 'arc':
        a = math.radians(par['angle']) * (u - 0.5); return np.stack([np.sin(a), -np.cos(a)], 1)
    if family == 'spiral':
        th = 2 * math.pi * par['turns'] * u; r = par['r0'] + (1.0 - par['r0']) * u; return np.stack([r * np.cos(th), r * np.sin(th)], 1)
    if family == 'round_rect':
        w, h = 1.0, par['aspect']; r = par['corner'] * h; x, y = w / 2, h / 2; hp = math.pi / 2
        return _arcs([('L', (0, -y), (x - r, -y)), ('A', (x - r, -y + r), r, -hp, 0.0), ('L', (x, -y + r), (x, y - r)), ('A', (x - r, y - r), r, 0.0, hp),
                      ('L', (x - r, y), (-x + r, y)), ('A', (-x + r, y - r), r, hp, 2 * hp), ('L', (-x, y - r), (-x, -y + r)), ('A', (-x + r, -y + r), r, 2 * hp, 3 * hp),
                      ('L', (-x + r, -y), (0, -y))], n)
    if family == 'switchback':
        k, d = int(par['passes']), par['pitch']; r = d / 2; segs = []
        for i in range(k):
            y = i * d; a, b = ((0.0, y), (1.0, y)) if i % 2 == 0 else ((1.0, y), (0.0, y)); segs.append(('L', a, b))
            if i < k - 1:
                segs.append(('A', (1.0, y + r), r, -math.pi / 2, math.pi / 2) if i % 2 == 0 else ('A', (0.0, y + r), r, 1.5 * math.pi, 0.5 * math.pi))
        return _arcs(segs, n)
    if family == 'loops':
        t = 2 * math.pi * (par['loops'] * u + 0.25); return np.stack([t - par['k'] * np.sin(t), -par['k'] * np.cos(t)], 1)
    raise KeyError(family)


# development sources: 6 families x 2 instances (parameters fixed here; instance 0 of each family is used by E0)
DEV = {'s_curve': (dict(amp=0.22), dict(amp=0.34)), 'arc': (dict(angle=240.0), dict(angle=150.0)), 'spiral': (dict(turns=2.5, r0=0.12), dict(turns=3.25, r0=0.2)),
       'round_rect': (dict(aspect=0.62, corner=0.18), dict(aspect=0.85, corner=0.3)), 'switchback': (dict(passes=4, pitch=0.16), dict(passes=3, pitch=0.24)),
       'loops': (dict(loops=3, k=1.7), dict(loops=2, k=2.3))}
FAMILIES = tuple(DEV)


class Pattern:
    """Normalised pattern: dense table of points over its own arc length (diameter 1, bounding box centred)."""

    def __init__(self, family, par):
        self.family, self.par = family, dict(par); xy = raw(family, par)
        sub = xy[:: max(1, len(xy) // 1500)]; diam = np.sqrt(((sub[:, None] - sub[None]) ** 2).sum(-1).max())
        xy = (xy - 0.5 * (xy.min(0) + xy.max(0))) / diam
        self.xy = xy; self.s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]); self.length = float(self.s[-1])
        # curvature of the normalised pattern on the dense table (central differences in arc length, smoothed over 9 samples)
        d1 = np.gradient(xy, self.s, axis=0); d1 /= np.linalg.norm(d1, axis=1, keepdims=True).clip(1e-12); d2 = np.gradient(d1, self.s, axis=0)
        self.kappa = np.convolve(np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]), np.ones(9) / 9, mode='same')

    def at(self, sn):
        """Points (n,2) and unit tangents (n,2) at normalised arc lengths sn."""
        sn = np.clip(np.asarray(sn, float), 0.0, self.length); i = np.clip(np.searchsorted(self.s, sn, side='right') - 1, 0, len(self.s) - 2)
        f = ((sn - self.s[i]) / (self.s[i + 1] - self.s[i]))[:, None]; d = self.xy[i + 1] - self.xy[i]
        return self.xy[i] + f * d, d / np.linalg.norm(d, axis=1, keepdims=True)


_PAT = {}


def pattern(family, inst, split='dev'):
    key = (split, family, inst)
    if key not in _PAT:
        _PAT[key] = Pattern(family, {'dev': DEV}[split][family][inst])
    return _PAT[key]


class Request:
    """One augmentation request: source pattern, scale a, in-plane rotation psi [deg], centre c (x, y) [m], cone half-angle [deg]."""

    def __init__(self, family, inst, a, c, cone, psi=0.0, split='dev', tool='marker'):
        self.family, self.inst, self.a, self.c, self.cone, self.psi, self.split, self.tool = family, int(inst), float(a), (float(c[0]), float(c[1])), float(cone), float(psi), split, tool
        self.pat = pattern(family, inst, split); self.k = self.a * SC.SRC_DIAM; self.length = self.k * self.pat.length
        cs, sn = math.cos(math.radians(psi)), math.sin(math.radians(psi)); self.R2 = np.array([[cs, -sn], [sn, cs]])

    @property
    def id(self):
        return f'{self.split}-{self.family}{self.inst}-a{self.a:g}-x{self.c[0] / SC.L_REACH:.2f}-y{self.c[1] / SC.L_REACH:+.2f}-r{self.psi:g}-c{self.cone:g}'

    def at(self, s):
        """Target points (n,3) and unit tangents (n,3) at arc lengths s [m] of the transformed path."""
        xy, t = self.pat.at(np.asarray(s, float) / self.k); p = np.zeros((len(xy), 3)); tt = np.zeros((len(xy), 3))
        p[:, :2] = np.asarray(self.c)[None] + self.k * xy @ self.R2.T; p[:, 2] = SC.PLANE_Z; tt[:, :2] = t @ self.R2.T
        return p, tt

    def sample(self, ds=0.002, chord=2e-5):
        """Arc lengths of the path samples handed to every algorithm: at most ds apart, denser where the curvature is large
        (chord error of the polyline at most `chord`)."""
        h = np.minimum(ds, np.sqrt(8.0 * chord / np.maximum(self.pat.kappa / self.k, 1e-9))); s = self.pat.s * self.k
        cnt = np.concatenate([[0.0], np.cumsum(0.5 * (1.0 / h[1:] + 1.0 / h[:-1]) * np.diff(s))]); n = int(math.ceil(cnt[-1]))
        return np.interp(np.linspace(0.0, cnt[-1], n + 1), cnt, s)

    def spec(self):
        return dict(family=self.family, inst=self.inst, a=self.a, cx=self.c[0], cy=self.c[1], cone=self.cone, psi=self.psi, split=self.split, tool=self.tool)


# request grid of the plan (section 6): scales and centres in units of L_REACH; E0 uses six of the 25 centres
SCALES = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0)
GRID_X = (0.25, 0.40, 0.55, 0.70, 0.85); GRID_Y = (-0.40, -0.20, 0.0, 0.20, 0.40)
SRC_CENTRE = (0.55 * SC.L_REACH, 0.0)
E0_CENTRES = dict(middle=(0.55, 0.0), near=(0.25, 0.0), outer=(0.85, 0.0), left=(0.55, 0.40), right=(0.55, -0.40), corner=(0.85, 0.40))


def e0_requests():
    """The 432 development requests of E0: instance 0 of the six families x six scales x six centres x cone 5 / 30 deg."""
    return [Request(f, 0, a, (cx * SC.L_REACH, cy * SC.L_REACH), cone) for f in FAMILIES for a in SCALES for cx, cy in E0_CENTRES.values() for cone in (5.0, 30.0)]
