//! Compiled copy of the independent verifier (augment/verify.py): the same checks, the same refinement of every segment, the same
//! thresholds, and its own forward kinematics from the manufacturer's modified DH table.  It shares no code with the generator
//! core (augment/fast).  augment/verify.py stays the reference; augment/fastver_check.py compares the two verdict by verdict.

const DS_MAX: f64 = 0.001;
const NEAR: f64 = 0.2;
const CAP: f64 = 0.10;
const TOL_ANG: f64 = 1e-6;
const TOL_Q: f64 = 1e-9;
const TOL_PEN: f64 = 1e-6;
const TOL_S: f64 = 1e-9;

type V3 = [f64; 3];
type M4 = [[f64; 4]; 4];

pub struct Ver {
    mdh: [[f64; 3]; 7], lo: [f64; 7], hi: [f64; 7], tip: V3, axis: V3, nt: V3,
    c: Vec<V3>, r: Vec<f64>, link: Vec<usize>, is_tool: Vec<bool>, plane_z: f64, clear: f64, ground_from: usize,
    bc: Vec<V3>, br: Vec<f64>, by_link: Vec<Vec<usize>>,
    // constraint level of a tool with face corners (augment/levels.py): tool spheres under the penetration test, corner points in the
    // flange frame, number of equality rows (3: point tool or C1), tolerances of the plane residual and of the heading
    tab: Vec<bool>, pts: [V3; 3], nrow: usize, tol_plane: f64, tol_head: f64,
}

fn mul(a: &M4, b: &M4) -> M4 {
    let mut o = [[0.0; 4]; 4];
    for i in 0..3 { for j in 0..4 { o[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + if j == 3 { a[i][3] } else { 0.0 }; } }
    o[3][3] = 1.0; o
}
fn apply(t: &M4, v: &V3) -> V3 { [t[0][0] * v[0] + t[0][1] * v[1] + t[0][2] * v[2] + t[0][3], t[1][0] * v[0] + t[1][1] * v[1] + t[1][2] * v[2] + t[1][3], t[2][0] * v[0] + t[2][1] * v[1] + t[2][2] * v[2] + t[2][3]] }
fn rotate(t: &M4, v: &V3) -> V3 { [t[0][0] * v[0] + t[0][1] * v[1] + t[0][2] * v[2], t[1][0] * v[0] + t[1][1] * v[1] + t[1][2] * v[2], t[2][0] * v[0] + t[2][1] * v[1] + t[2][2] * v[2]] }
fn dist(a: &V3, b: &V3) -> f64 { ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() }

impl Ver {
    /// tool point, tool axis, smallest pair clearance (capped), smallest arm-table clearance, smallest tool-table distance,
    /// world positions of the face corners r1 and r2 (zero for a point tool)
    fn measure(&self, q: &[f64]) -> (V3, V3, f64, f64, f64, V3, V3) {
        let mut t: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]; let mut links = [t; 8];
        for i in 0..7 {
            let (al, a, d) = (self.mdh[i][0], self.mdh[i][1], self.mdh[i][2]); let (sa, ca) = al.sin_cos(); let (s, c) = q[i].sin_cos();
            let m: M4 = [[c, -s, 0.0, a], [s * ca, c * ca, -sa, -sa * d], [s * sa, c * sa, ca, ca * d], [0.0, 0.0, 0.0, 1.0]];
            t = mul(&t, &m); links[i + 1] = t;
        }
        let tip = apply(&links[7], &self.tip); let ax = rotate(&links[7], &self.axis);
        let ns = self.c.len(); let mut x = vec![[0.0; 3]; ns];
        for s in 0..ns { x[s] = apply(&links[self.link[s]], &self.c[s]); }
        let mut cp = CAP;
        for la in 0..8 {
            let ca_ = apply(&links[la], &self.bc[la]);
            for lb in la + 3..8 {
                if dist(&ca_, &apply(&links[lb], &self.bc[lb])) - self.br[la] - self.br[lb] < CAP {
                    for &a in &self.by_link[la] { for &b in &self.by_link[lb] { let d = dist(&x[a], &x[b]) - self.r[a] - self.r[b]; if d < cp { cp = d; } } }
                }
            }
        }
        let (mut carm, mut ctool) = (f64::INFINITY, f64::INFINITY);
        for s in 0..ns {
            let h = x[s][2] - self.r[s] - self.plane_z;
            if self.is_tool[s] { if self.tab[s] && h < ctool { ctool = h; } } else if self.link[s] >= self.ground_from && h < carm { carm = h; }
        }
        let (x1, x2) = if self.nrow > 3 { (apply(&links[7], &self.pts[1]), apply(&links[7], &self.pts[2])) } else { ([0.0; 3], [0.0; 3]) };
        (tip, ax, cp, carm, ctool, x1, x2)
    }
}

unsafe fn sl<'a>(p: *const f64, n: usize) -> &'a [f64] { std::slice::from_raw_parts(p, n) }
fn v3(p: &[f64]) -> V3 { [p[0], p[1], p[2]] }

#[no_mangle]
pub unsafe extern "C" fn ver_new(mdh: *const f64, lo: *const f64, hi: *const f64, tip: *const f64, axis: *const f64, nt: *const f64,
                                 cen: *const f64, rad: *const f64, link: *const f64, is_tool: *const f64, ns: usize, scene: *const f64) -> *mut Ver {
    let (md, cs, rs, ls, ts, sc) = (sl(mdh, 21), sl(cen, 3 * ns), sl(rad, ns), sl(link, ns), sl(is_tool, ns), sl(scene, 3));
    let mut m = [[0.0; 3]; 7]; for i in 0..7 { m[i] = [md[3 * i], md[3 * i + 1], md[3 * i + 2]]; }
    let mut l7 = [0.0; 7]; l7.copy_from_slice(sl(lo, 7)); let mut h7 = [0.0; 7]; h7.copy_from_slice(sl(hi, 7));
    let c: Vec<V3> = (0..ns).map(|s| v3(&cs[3 * s..])).collect(); let link: Vec<usize> = ls.iter().map(|v| *v as usize).collect();
    let by_link: Vec<Vec<usize>> = (0..8).map(|l| (0..ns).filter(|&s| link[s] == l).collect()).collect();
    let mut bc = vec![[0.0; 3]; 8]; let mut br = vec![0.0; 8];
    for l in 0..8 {
        let k = by_link[l].len().max(1) as f64;
        for &s in &by_link[l] { for i in 0..3 { bc[l][i] += c[s][i] / k; } }
        for &s in &by_link[l] { br[l] = f64::max(br[l], dist(&c[s], &bc[l]) + rs[s]); }
    }
    let is_tool: Vec<bool> = ts.iter().map(|v| *v > 0.5).collect();
    Box::into_raw(Box::new(Ver { mdh: m, lo: l7, hi: h7, tip: v3(sl(tip, 3)), axis: v3(sl(axis, 3)), nt: v3(sl(nt, 3)), c, r: rs.to_vec(), link, tab: is_tool.clone(), is_tool,
                                 plane_z: sc[0], clear: sc[1], ground_from: sc[2] as usize, bc, br, by_link, pts: [[0.0; 3]; 3], nrow: 3, tol_plane: 0.0, tol_head: 0.0 }))
}

/// Constraint level: the corner points r0, r1, r2 (flange frame, 9 values), the number of equality rows (3 .. 6), per sphere whether
/// it is under the tool-table penetration test at this level (ns values), the tolerances of the plane residual [m] and heading [rad].
#[no_mangle]
pub unsafe extern "C" fn ver_set_level(v: *mut Ver, pts: *const f64, nrow: usize, tab: *const f64, tol_plane: f64, tol_head: f64) {
    let ver = &mut *v; let p = sl(pts, 9); for k in 0..3 { ver.pts[k] = v3(&p[3 * k..]); }
    let ns = ver.r.len(); ver.tab = sl(tab, ns).iter().map(|x| *x > 0.5).collect(); ver.nrow = nrow; ver.tol_plane = tol_plane; ver.tol_head = tol_head;
}

#[no_mangle]
pub unsafe extern "C" fn ver_free(v: *mut Ver) { if !v.is_null() { drop(Box::from_raw(v)); } }

/// Path of a request: dense table of the normalised pattern (s_tab, xy_tab, n_tab), transform tr = [k, r00, r01, r10, r11, cx, cy, length].
/// Returned path: S (n), Q (n x 7).  out (12): reason index (0 ok, 1 incomplete, 2 path, 3 cone, 4 joint, 5 self-collision, 6 table clearance,
/// 7 tool penetration), progress of the first violation, points checked, points of the finer pass, largest tool-point error, largest tilt [rad],
/// smallest joint margin (fraction of the range), smallest pair clearance, smallest arm-table clearance, smallest tool-table distance,
/// largest joint increment between returned points [rad], joint travel [rad].
#[no_mangle]
pub unsafe extern "C" fn ver_check(v: *const Ver, s_tab: *const f64, xy_tab: *const f64, n_tab: usize, tr: *const f64, cone: f64, dq_max: f64,
                                   s_in: *const f64, q_in: *const f64, n: usize, tol_pos: f64, out: *mut f64) {
    let mut o14 = [0.0; 14]; let zero = [0.0; 3];
    ver_check_lv(v, s_tab, xy_tab, n_tab, tr, cone, dq_max, s_in, q_in, n, tol_pos, zero.as_ptr(), o14.as_mut_ptr());
    std::slice::from_raw_parts_mut(out, 12).copy_from_slice(&o14[..12]);
}

/// The same with the level's rows (augment/levels.py, verify): on the points of the first pass, the plane residual of the corners the
/// level puts on the plane and, at six rows, the angle of the long edge r0 -> r1 to the direction dir.  out (14): as above, then the
/// largest plane residual [m] and the largest heading error [rad]; reason 8 = plane, 9 = heading.
#[no_mangle]
pub unsafe extern "C" fn ver_check_lv(v: *const Ver, s_tab: *const f64, xy_tab: *const f64, n_tab: usize, tr: *const f64, cone: f64, dq_max: f64,
                                      s_in: *const f64, q_in: *const f64, n: usize, tol_pos: f64, dir: *const f64, out: *mut f64) {
    let ver = &*v; let (st, xy, t, s, q, o) = (sl(s_tab, n_tab), sl(xy_tab, 2 * n_tab), sl(tr, 8), sl(s_in, n), sl(q_in, 7 * n), std::slice::from_raw_parts_mut(out, 14));
    let dr = v3(sl(dir, 3));
    for x in o.iter_mut() { *x = 0.0; }
    let length = t[7]; let finite = q.iter().all(|x| x.is_finite());
    if n < 2 || !finite || s[0] > TOL_S || s[n - 1] < length - TOL_S || (1..n).any(|i| s[i] - s[i - 1] < -TOL_S) {
        o[0] = 1.0; o[1] = if n > 0 && s[n - 1].is_finite() { s[n - 1] } else { 0.0 }; return;
    }
    let target = |sv: f64| -> V3 {
        let sn = (sv / t[0]).clamp(0.0, st[n_tab - 1]);
        let mut i = st.partition_point(|x| *x <= sn); i = if i == 0 { 0 } else { i - 1 }; if i > n_tab - 2 { i = n_tab - 2; }
        let f = (sn - st[i]) / (st[i + 1] - st[i]); let x = xy[2 * i] + f * (xy[2 * i + 2] - xy[2 * i]); let y = xy[2 * i + 1] + f * (xy[2 * i + 3] - xy[2 * i + 1]);
        [t[5] + t[0] * (t[1] * x + t[2] * y), t[6] + t[0] * (t[3] * x + t[4] * y), ver.plane_z]
    };
    let lim = [tol_pos, cone + TOL_ANG, TOL_Q, -ver.clear, -ver.clear, TOL_PEN]; let scale = [tol_pos, cone.max(1e-9), 1.0, ver.clear, ver.clear, 0.002];
    let vals = |sv: f64, qv: &[f64]| -> ([f64; 6], f64, f64) {
        let (tip, ax, cp, ca, ct, x1, x2) = ver.measure(qv); let tg = target(sv);
        let ang = (ax[0] * ver.nt[0] + ax[1] * ver.nt[1] + ax[2] * ver.nt[2]).clamp(-1.0, 1.0).acos();
        let mut jx = f64::NEG_INFINITY; for j in 0..7 { jx = jx.max(ver.lo[j] - qv[j]).max(qv[j] - ver.hi[j]); }
        let (mut pl, mut hd) = (0.0f64, 0.0f64);
        if ver.nrow > 3 {
            pl = (x1[2] - ver.plane_z).abs(); if ver.nrow > 4 { pl = pl.max((x2[2] - ver.plane_z).abs()); }
            if ver.nrow == 6 { let e = [x1[0] - tip[0], x1[1] - tip[1], x1[2] - tip[2]]; let ne = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt(); hd = ((e[0] * dr[0] + e[1] * dr[1] + e[2] * dr[2]) / ne).clamp(-1.0, 1.0).acos(); }
        }
        ([dist(&tip, &tg), ang, jx, -cp, -ca, -ct], pl, hd)
    };
    // the level's rows, first pass only: largest values and the first violating point in path order
    let (mut pl_max, mut hd_max) = (0.0f64, 0.0f64); let mut lv_first: Option<(f64, usize)> = None;
    let mut rows = |sv: f64, pl: f64, hd: f64| {
        if pl > pl_max { pl_max = pl; } if hd > hd_max { hd_max = hd; }
        if ver.nrow > 3 && lv_first.is_none() && (pl > ver.tol_plane || hd > ver.tol_head) { lv_first = Some((sv, if pl > ver.tol_plane { 8 } else { 9 })); }
    };
    let mut worst = [f64::NEG_INFINITY; 6]; let mut first_s = f64::INFINITY; let mut first_reason = 0usize; let mut checked = 0usize; let mut refined = 0usize;
    let take = |sv: f64, vv: &[f64; 6], worst: &mut [f64; 6], first_s: &mut f64, first_reason: &mut usize| -> bool {
        let mut close = false;
        for k in 0..6 { if vv[k] > worst[k] { worst[k] = vv[k]; } if lim[k] - vv[k] < NEAR * scale[k] { close = true; } }
        if let Some(k) = (0..6).find(|&k| vv[k] > lim[k]) { if sv < *first_s { *first_s = sv; *first_reason = 2 + k; } }
        close
    };
    let pieces = |i: usize| -> usize {
        let ds = s[i + 1] - s[i]; let mut dq = 0.0f64; for j in 0..7 { dq = dq.max((q[7 * (i + 1) + j] - q[7 * i + j]).abs()); }
        let k = ((ds / DS_MAX).max(dq / dq_max) - 1e-9).ceil(); if k < 1.0 { 1 } else { k as usize }
    };
    let mut close_seg = vec![false; n - 1]; let mut qv = [0.0; 7];
    let (v0, p0, h0) = vals(s[0], &q[..7]); checked += 1; rows(s[0], p0, h0); if take(s[0], &v0, &mut worst, &mut first_s, &mut first_reason) { close_seg[0] = true; }
    for i in 0..n - 1 {
        let k = pieces(i);
        for j in 1..=k {
            let f = j as f64 / k as f64; for c in 0..7 { qv[c] = q[7 * i + c] + f * (q[7 * (i + 1) + c] - q[7 * i + c]); }
            let sv = s[i] + f * (s[i + 1] - s[i]); let (vv, pl, hd) = vals(sv, &qv); checked += 1; rows(sv, pl, hd);
            if take(sv, &vv, &mut worst, &mut first_s, &mut first_reason) { close_seg[i] = true; }
        }
    }
    // the first pass decides which violation is reported first among equal progress values; the finer pass can only add later candidates with a strictly smaller progress
    let (fs1, fr1) = (first_s, first_reason);
    for i in 0..n - 1 {
        if !close_seg[i] { continue; }
        let k = pieces(i) * 4;
        for j in 1..=k {
            let f = j as f64 / k as f64; for c in 0..7 { qv[c] = q[7 * i + c] + f * (q[7 * (i + 1) + c] - q[7 * i + c]); }
            let sv = s[i] + f * (s[i + 1] - s[i]); let (vv, _, _) = vals(sv, &qv); checked += 1; refined += 1;
            take(sv, &vv, &mut worst, &mut first_s, &mut first_reason);
        }
    }
    if first_s == fs1 { first_reason = fr1; }
    let (mut jm, mut dmax, mut travel) = (f64::INFINITY, 0.0f64, 0.0f64);
    for i in 0..n { for j in 0..7 { let x = q[7 * i + j]; jm = jm.min((x - ver.lo[j]).min(ver.hi[j] - x) / (ver.hi[j] - ver.lo[j])); if i > 0 { let d = (x - q[7 * (i - 1) + j]).abs(); dmax = dmax.max(d); travel += d; } } }
    o[12] = pl_max; o[13] = hd_max;
    if let Some((ls, lr)) = lv_first { if first_reason == 0 || ls < first_s { first_reason = lr; first_s = ls; } }
    o[0] = first_reason as f64; o[1] = if first_reason == 0 { length } else { first_s }; o[2] = checked as f64; o[3] = refined as f64; o[4] = worst[0]; o[5] = worst[1]; o[6] = jm;
    o[7] = -worst[3]; o[8] = -worst[4]; o[9] = -worst[5]; o[10] = dmax; o[11] = travel;
}
