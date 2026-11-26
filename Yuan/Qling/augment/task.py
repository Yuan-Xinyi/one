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
# formal test sources: 6 families x 4 instances, parameters drawn once (numpy default_rng(20261126), uniform in the ranges
# s_curve amp 0.15-0.40; arc angle 120-300 deg; spiral turns 2-3.5, r0 0.10-0.25; round_rect aspect 0.5-0.95, corner 0.12-0.35;
# switchback passes 3-5, pitch 0.12-0.26; loops loops 2-4, k 1.4-2.5) and written out here; fixed on 2026-11-26 before any method was run on them
TEST = {
    's_curve': (dict(amp=0.375), dict(amp=0.156), dict(amp=0.266), dict(amp=0.23)),
    'arc': (dict(angle=209.41), dict(angle=189.088), dict(angle=186.353), dict(angle=198.308)),
    'spiral': (dict(turns=3.274, r0=0.185), dict(turns=3.464, r0=0.206), dict(turns=3.225, r0=0.199), dict(turns=2.835, r0=0.168)),
    'round_rect': (dict(aspect=0.714, corner=0.123), dict(aspect=0.734, corner=0.166), dict(aspect=0.844, corner=0.245), dict(aspect=0.575, corner=0.273)),
    'switchback': (dict(passes=3, pitch=0.226), dict(passes=4, pitch=0.15), dict(passes=5, pitch=0.188), dict(passes=4, pitch=0.233)),
    'loops': (dict(loops=2, k=1.9), dict(loops=4, k=2.28), dict(loops=4, k=1.472), dict(loops=2, k=1.703)),
}
# second test batch (2026-11-26 23:25), for the table pipeline after its return rule was changed on the first batch's result: same
# families and ranges, drawn once in this order (per family four instances; numpy default_rng(20261127), uniform, rounded to
# three decimals; passes from integers 3-5, loops from integers 2-4) and written out before any method was run on them
TEST2 = {
    's_curve': (dict(amp=0.242), dict(amp=0.19), dict(amp=0.271), dict(amp=0.23)),
    'arc': (dict(angle=288.783), dict(angle=156.598), dict(angle=236.101), dict(angle=255.749)),
    'spiral': (dict(turns=2.617, r0=0.18), dict(turns=2.217, r0=0.147), dict(turns=3.363, r0=0.12), dict(turns=2.563, r0=0.126)),
    'round_rect': (dict(aspect=0.83, corner=0.323), dict(aspect=0.753, corner=0.249), dict(aspect=0.928, corner=0.155), dict(aspect=0.673, corner=0.263)),
    'switchback': (dict(passes=4, pitch=0.133), dict(passes=4, pitch=0.2), dict(passes=3, pitch=0.135), dict(passes=3, pitch=0.246)),
    'loops': (dict(loops=4, k=1.609), dict(loops=3, k=2.269), dict(loops=4, k=1.906), dict(loops=2, k=1.69)),
}
# third test batch (2026-11-27 05:15), for the fourth version of the stepper (reports/augment_overnight_settings_1127_zh.md, section 10):
# the same draw as TEST2 (checked: the draw with seed 20261127 gives TEST2 exactly) with numpy default_rng(20261130), written out
# before any method was run on them
TEST3 = {
    's_curve': (dict(amp=0.314), dict(amp=0.231), dict(amp=0.27), dict(amp=0.151)),
    'arc': (dict(angle=198.521), dict(angle=203.102), dict(angle=211.293), dict(angle=242.69)),
    'spiral': (dict(turns=3.206, r0=0.237), dict(turns=3.352, r0=0.19), dict(turns=3.108, r0=0.157), dict(turns=3.014, r0=0.209)),
    'round_rect': (dict(aspect=0.662, corner=0.282), dict(aspect=0.546, corner=0.215), dict(aspect=0.527, corner=0.316), dict(aspect=0.758, corner=0.176)),
    'switchback': (dict(passes=5, pitch=0.143), dict(passes=3, pitch=0.175), dict(passes=3, pitch=0.239), dict(passes=5, pitch=0.195)),
    'loops': (dict(loops=2, k=2.327), dict(loops=4, k=1.804), dict(loops=2, k=2.414), dict(loops=4, k=1.697)),
}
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
        _PAT[key] = Pattern(family, {'dev': DEV, 'test': TEST, 'test2': TEST2, 'test3': TEST3}[split][family][inst])
    return _PAT[key]


class Request:
    """One augmentation request: source pattern, scale a, in-plane rotation psi [deg], centre c (x, y) [m], cone half-angle [deg]."""

    def __init__(self, family, inst, a, c, cone, psi=0.0, split='dev', tool='marker', uid=None):
        self.family, self.inst, self.a, self.c, self.cone, self.psi, self.split, self.tool = family, int(inst), float(a), (float(c[0]), float(c[1])), float(cone), float(psi), split, tool
        self.uid = uid          # identifier of a request with continuous parameters (the grid requests are named by their rounded parameters)
        self.pat = pattern(family, inst, split); self.k = self.a * SC.SRC_DIAM; self.length = self.k * self.pat.length
        cs, sn = math.cos(math.radians(psi)), math.sin(math.radians(psi)); self.R2 = np.array([[cs, -sn], [sn, cs]])

    @property
    def id(self):
        return self.uid or f'{self.split}-{self.family}{self.inst}-a{self.a:g}-x{self.c[0] / SC.L_REACH:.2f}-y{self.c[1] / SC.L_REACH:+.2f}-r{self.psi:g}-c{self.cone:g}'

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


def e1rot_requests():
    """The rotation subset of E1 (576 requests): for every test source six scale-position combinations fixed here (one per scale,
    its centre drawn once from the 25 with numpy default_rng(20261128)), each at in-plane rotations of 45, 90, 135 and 180 deg."""
    rng = np.random.default_rng(20261128); out = []
    for f in FAMILIES:
        for i in range(4):
            for a in SCALES:
                cx, cy = GRID_X[rng.integers(5)], GRID_Y[rng.integers(5)]
                out += [Request(f, i, a, (cx * SC.L_REACH, cy * SC.L_REACH), 15.0, psi=psi, split='test') for psi in (45.0, 90.0, 135.0, 180.0)]
    return out


def stream(n, sources, seed=0, cone=15.0, split='dev'):
    """Request stream of the throughput experiment (plan, section 13): four classes in equal shares, continuous parameters.
      mild   scale 0.8-1.2, centre within 0.10 L of the source centre        large  scale 4-8, centre within 0.10 L
      far    scale 0.8-1.2, centre in the main rectangle at least 0.30 L away  both   scale 4-8, far centre
    In-plane rotation uniform over the full turn in every class; the source uniform among `sources` [(family, instance), ...].
    Returns the requests and their class indices (0 mild, 1 large, 2 far, 3 both)."""
    rng = np.random.default_rng([seed, 20261126]); out = []; cls = rng.integers(0, 4, n); L = SC.L_REACH
    for i in range(n):
        f, inst = sources[rng.integers(len(sources))]; a = rng.uniform(4.0, 8.0) if cls[i] in (1, 3) else rng.uniform(0.8, 1.2)
        if cls[i] in (2, 3):
            while True:
                c = (rng.uniform(GRID_X[0], GRID_X[-1]) * L, rng.uniform(GRID_Y[0], GRID_Y[-1]) * L)
                if math.hypot(c[0] - SRC_CENTRE[0], c[1] - SRC_CENTRE[1]) >= 0.30 * L:
                    break
        else:
            r, th = 0.10 * L * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi); c = (SRC_CENTRE[0] + r * math.cos(th), SRC_CENTRE[1] + r * math.sin(th))
        out.append(Request(f, inst, a, c, cone, psi=rng.uniform(-180.0, 180.0), split=split, uid=f'{split}-stream{seed}-{i:06d}'))
    return out, cls


def e1_requests():
    """The 3600 requests of the main grid of E1: the 24 test sources x six scales x the 25 centres, cone 15 deg, no rotation."""
    return [Request(f, i, a, (cx * SC.L_REACH, cy * SC.L_REACH), 15.0, split='test') for f in FAMILIES for i in range(4) for a in SCALES for cx in GRID_X for cy in GRID_Y]


def e1b_requests():
    """The main grid of E1 on the second test batch: the 24 sources of TEST2 x six scales x the 25 centres, cone 15 deg, no rotation."""
    return [Request(f, i, a, (cx * SC.L_REACH, cy * SC.L_REACH), 15.0, split='test2') for f in FAMILIES for i in range(4) for a in SCALES for cx in GRID_X for cy in GRID_Y]


def e1c_requests():
    """The main grid of E1 on the third test batch: the 24 sources of TEST3 x six scales x the 25 centres, cone 15 deg, no rotation."""
    return [Request(f, i, a, (cx * SC.L_REACH, cy * SC.L_REACH), 15.0, split='test3') for f in FAMILIES for i in range(4) for a in SCALES for cx in GRID_X for cy in GRID_Y]


def e1b_cone_requests(cone):
    """The main grid of the second test batch at another cone half-angle (strictness runs at 5 and 30 deg)."""
    return [Request(f, i, a, (cx * SC.L_REACH, cy * SC.L_REACH), float(cone), split='test2') for f in FAMILIES for i in range(4) for a in SCALES for cx in GRID_X for cy in GRID_Y]


def rep_requests():
    """Replication on a second robot (plan, sections 4 and 6): the first two instances of each family of the formal test set x six
    scales x the 25 centres (in units of that robot's nominal reach), cone 15 deg, no rotation: 1800 requests."""
    return [Request(f, i, a, (cx * SC.L_REACH, cy * SC.L_REACH), 15.0, split='test') for f in FAMILIES for i in (0, 1) for a in SCALES for cx in GRID_X for cy in GRID_Y]


def e0_requests():
    """The 432 development requests of E0: instance 0 of the six families x six scales x six centres x cone 5 / 30 deg."""
    return [Request(f, 0, a, (cx * SC.L_REACH, cy * SC.L_REACH), cone) for f in FAMILIES for a in SCALES for cx, cy in E0_CENTRES.values() for cone in (5.0, 30.0)]
