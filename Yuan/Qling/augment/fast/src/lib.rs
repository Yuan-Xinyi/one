//! Lean generator core of the augmentation study: the same model and the same arc-length stepper as augment/gen.py
//! (margin ascent behind the correction layer, no time limits), one request row at a time, no dependencies.
//! Used for single-request timing on the CPU; augment/gen.py remains the reference implementation and the two are
//! compared in augment/fast.py.  The independent verifier does not use this code.

type V3 = [f64; 3];
type M3 = [[f64; 3]; 3];
const NJ: usize = 7;
const EPS_Q: f64 = 1e-5;
const EPS_ANG: f64 = 1e-4;
const EPS_C: f64 = 1e-4;
const BOX_Q: f64 = 2e-3;
const MAXS: usize = 256;

#[derive(Clone, Copy)]
struct Tf { r: M3, t: V3 }

fn dot(a: &V3, b: &V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: &V3, b: &V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn sub(a: &V3, b: &V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn add(a: &V3, b: &V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn norm(a: &V3) -> f64 { dot(a, a).sqrt() }
fn mv(m: &M3, v: &V3) -> V3 { [dot(&m[0], v), dot(&m[1], v), dot(&m[2], v)] }
fn mm(a: &M3, b: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 { for j in 0..3 { o[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]; } }
    o
}
fn compose(a: &Tf, b: &Tf) -> Tf { Tf { r: mm(&a.r, &b.r), t: add(&mv(&a.r, &b.t), &a.t) } }
fn rot(ax: &V3, th: f64) -> M3 {
    let (s, c) = th.sin_cos();
    let k = [[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]];
    let k2 = mm(&k, &k);
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 { for j in 0..3 { o[i][j] = (if i == j { 1.0 } else { 0.0 }) + s * k[i][j] + (1.0 - c) * k2[i][j]; } }
    o
}
fn inv3(a: &M3) -> M3 {
    let d = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    let i = 1.0 / d;
    [[(a[1][1] * a[2][2] - a[1][2] * a[2][1]) * i, (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * i, (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * i],
     [(a[1][2] * a[2][0] - a[1][0] * a[2][2]) * i, (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * i, (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * i],
     [(a[1][0] * a[2][1] - a[1][1] * a[2][0]) * i, (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * i, (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * i]]
}

pub struct Model {
    zero: [Tf; NJ], axes: [V3; NJ], lo: [f64; NJ], hi: [f64; NJ], tip: V3, tool_axis: V3, nt: V3,
    c: Vec<V3>, r: Vec<f64>, link: Vec<usize>, is_tool: Vec<bool>, plane_z: f64, clear: f64, ground_from: usize,
    by_link: Vec<Vec<usize>>, bc: [V3; 8], br: [f64; 8], lpairs: Vec<(usize, usize)>,
    // constraint levels on a tool with face corners (augment/levels.py): corner offsets r1 - r0, r2 - r0, r3 - r0 in the flange frame,
    // number of equality rows (3 .. 6), corners the level leaves free, offset of the tool-table barrier, tool spheres in the tool-table channel
    npt: usize, rel: [V3; 3], level: usize, free: [bool; 3], tool_safe: f64, chan: Vec<bool>,
}

#[derive(Clone, Copy)]
struct Pack {
    p: V3, jp: [[f64; NJ]; 3], jw: [[f64; NJ]; 3], z: V3, ang: f64, clear: f64, tool: f64,
    g_ang: [f64; NJ], g_clear: [f64; NJ], g_tool: [f64; NJ],
    ch: [f64; 3], cg: [[f64; NJ]; 3], rho1: V3,          // corner heights above the table, their gradients, and r1 - r0 in the world frame
}

impl Model {
    fn eval(&self, q: &[f64; NJ], grad: bool) -> Pack { self.eval_opt(q, grad, true) }

    /// coll = false: kinematic quantities only (the reference implementation's `lite`).
    fn eval_opt(&self, q: &[f64; NJ], grad: bool, coll: bool) -> Pack {
        let id = Tf { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], t: [0.0; 3] };
        let mut links = [id; 8]; let mut axw = [[0.0; 3]; NJ]; let mut org = [[0.0; 3]; NJ];
        for i in 0..NJ {
            let tj = compose(&links[i], &self.zero[i]);
            axw[i] = mv(&tj.r, &self.axes[i]); org[i] = tj.t;
            links[i + 1] = Tf { r: mm(&tj.r, &rot(&self.axes[i], q[i])), t: tj.t };
        }
        let p = add(&mv(&links[7].r, &self.tip), &links[7].t); let z = mv(&links[7].r, &self.tool_axis);
        let mut jp = [[0.0; NJ]; 3]; let mut jw = [[0.0; NJ]; 3];
        for i in 0..NJ {
            let v = cross(&axw[i], &sub(&p, &org[i]));
            for k in 0..3 { jp[k][i] = v[k]; jw[k][i] = axw[i][k]; }
        }
        let ang = dot(&z, &self.nt).clamp(-1.0, 1.0).acos();
        let mut ch = [0.0; 3]; let mut cg = [[0.0; NJ]; 3]; let mut rho1 = [0.0; 3];
        if self.npt > 0 {
            for i in 0..3 {
                let rho = mv(&links[7].r, &self.rel[i]); ch[i] = p[2] + rho[2] - self.plane_z; if i == 0 { rho1 = rho; }
                for j in 0..NJ { cg[i][j] = jp[2][j] - (-rho[1] * jw[0][j] + rho[0] * jw[1][j]); }          // Jp_z - (n x rho)^T Jw with n = (0, 0, 1)
            }
        }
        if !coll { return Pack { p, jp, jw, z, ang, clear: f64::INFINITY, tool: f64::INFINITY, g_ang: [0.0; NJ], g_clear: [0.0; NJ], g_tool: [0.0; NJ], ch, cg, rho1 }; }
        let ns = self.c.len(); let mut x = [[0.0f64; 3]; MAXS];
        for s in 0..ns { let l = &links[self.link[s]]; x[s] = add(&mv(&l.r, &self.c[s]), &l.t); }
        // non-contact clearance: arm spheres above the table, sphere pairs of links more than two apart (link pairs in the order of their bounding-sphere distance)
        let mut best = f64::INFINITY; let mut arg: (usize, usize) = (usize::MAX, usize::MAX);
        for s in 0..ns {
            if !self.is_tool[s] && self.link[s] >= self.ground_from {
                let h = x[s][2] - self.r[s] - self.plane_z - self.clear;
                if h < best { best = h; arg = (s, usize::MAX); }
            }
        }
        let mut cw = [[0.0; 3]; 8];
        for l in 0..8 { cw[l] = add(&mv(&links[l].r, &self.bc[l]), &links[l].t); }
        let np = self.lpairs.len(); let mut lb = [(0.0f64, 0usize); 32];
        for (k, (a, b)) in self.lpairs.iter().enumerate() { lb[k] = (norm(&sub(&cw[*a], &cw[*b])) - self.br[*a] - self.br[*b] - self.clear, k); }
        lb[..np].sort_by(|u, v| u.0.partial_cmp(&v.0).unwrap());
        for k in 0..np {
            if lb[k].0 >= best { break; }
            let (la, lbk) = self.lpairs[lb[k].1];
            for &a in &self.by_link[la] {
                for &b in &self.by_link[lbk] {
                    let d = norm(&sub(&x[a], &x[b])) - self.r[a] - self.r[b] - self.clear;
                    if d < best { best = d; arg = (a, b); }
                }
            }
        }
        let mut tool = f64::INFINITY; let mut st = usize::MAX;
        for s in 0..ns { if self.is_tool[s] && self.chan[s] { let h = x[s][2] - self.r[s] - self.plane_z; if h < tool { tool = h; st = s; } } }
        let mut pk = Pack { p, jp, jw, z, ang, clear: best, tool, g_ang: [0.0; NJ], g_clear: [0.0; NJ], g_tool: [0.0; NJ], ch, cg, rho1 };
        if !grad { return pk; }
        let zxn = cross(&z, &self.nt); let sn = norm(&zxn).max(1e-9); let u = [zxn[0] / sn, zxn[1] / sn, zxn[2] / sn];
        for j in 0..NJ { pk.g_ang[j] = -(jw[0][j] * u[0] + jw[1][j] * u[1] + jw[2][j] * u[2]); }
        let ptg = |s: usize, u: &V3| -> [f64; NJ] {
            let mut g = [0.0; NJ];
            for j in 0..NJ { if j < self.link[s] { g[j] = dot(&axw[j], &cross(&sub(&x[s], &org[j]), u)); } }
            g
        };
        let ez = [0.0, 0.0, 1.0];
        if arg.0 != usize::MAX {
            if arg.1 == usize::MAX { pk.g_clear = ptg(arg.0, &ez); } else {
                let dv = sub(&x[arg.0], &x[arg.1]); let dn = norm(&dv).max(1e-12); let u = [dv[0] / dn, dv[1] / dn, dv[2] / dn];
                let ga = ptg(arg.0, &u); let gb = ptg(arg.1, &u);
                for j in 0..NJ { pk.g_clear[j] = ga[j] - gb[j]; }
            }
        }
        if st != usize::MAX { pk.g_tool = ptg(st, &ez); }
        pk
    }

    fn legal(&self, q: &[f64; NJ], cone: f64) -> bool {
        for j in 0..NJ { if q[j] < self.lo[j] + EPS_Q || q[j] > self.hi[j] - EPS_Q { return false; } }
        let pk = self.eval(q, false);
        for i in 0..3 { if self.free[i] && pk.ch[i] < EPS_C { return false; } }
        pk.ang <= cone - EPS_ANG && pk.clear >= EPS_C && pk.tool >= EPS_C
    }
}

/// Non-negative least squares (Lawson & Hanson): min |A x - b|, x >= 0, A given by columns (each of length m).
fn nnls(cols: &[[f64; 8]], m: usize, b: &[f64; 8], maxit: usize) -> Vec<f64> {
    let n = cols.len(); let mut x = vec![0.0; n]; let mut passive = vec![false; n]; let mut it = 0;
    let scale = cols.iter().map(|c| c[..m].iter().map(|v| v.abs()).sum::<f64>()).fold(0.0, f64::max).max(1e-300);
    let tol = 10.0 * (n.max(m) as f64) * f64::EPSILON * scale;
    let resid = |x: &Vec<f64>| -> [f64; 8] { let mut r = *b; for j in 0..n { if x[j] != 0.0 { for i in 0..m { r[i] -= cols[j][i] * x[j]; } } } r };
    // least squares on the passive columns by modified Gram-Schmidt
    let lsq = |passive: &Vec<bool>| -> Vec<f64> {
        let idx: Vec<usize> = (0..n).filter(|&j| passive[j]).collect(); let k = idx.len();
        let mut qm = vec![[0.0f64; 8]; k]; let mut rm = vec![vec![0.0f64; k]; k];
        for (a, &j) in idx.iter().enumerate() {
            let mut v = cols[j];
            for c in 0..a { let d: f64 = (0..m).map(|i| qm[c][i] * v[i]).sum(); rm[c][a] = d; for i in 0..m { v[i] -= d * qm[c][i]; } }
            let nv = (0..m).map(|i| v[i] * v[i]).sum::<f64>().sqrt(); rm[a][a] = nv;
            for i in 0..m { qm[a][i] = if nv > 0.0 { v[i] / nv } else { 0.0 }; }
        }
        let mut y = vec![0.0; k];
        for a in 0..k { y[a] = (0..m).map(|i| qm[a][i] * b[i]).sum(); }
        let mut s = vec![0.0; n];
        for a in (0..k).rev() {
            let mut v = y[a]; for c in a + 1..k { v -= rm[a][c] * s[idx[c]]; }
            s[idx[a]] = if rm[a][a].abs() > 1e-300 { v / rm[a][a] } else { 0.0 };
        }
        s
    };
    loop {
        let r = resid(&x); let mut t = usize::MAX; let mut wmax = tol;
        for j in 0..n { if !passive[j] { let w: f64 = (0..m).map(|i| cols[j][i] * r[i]).sum(); if w > wmax { wmax = w; t = j; } } }
        if t == usize::MAX || it >= maxit { break; }
        passive[t] = true;
        loop {
            it += 1;
            let s = lsq(&passive);
            let smin = (0..n).filter(|&j| passive[j]).map(|j| s[j]).fold(f64::INFINITY, f64::min);
            if smin > 0.0 || it >= maxit { for j in 0..n { x[j] = if passive[j] { s[j].max(0.0) } else { 0.0 }; } break; }
            let mut alpha = f64::INFINITY;
            for j in 0..n { if passive[j] && s[j] <= 0.0 { let a = x[j] / (x[j] - s[j]); if a < alpha { alpha = a; } } }
            for j in 0..n { if passive[j] { x[j] += alpha * (s[j] - x[j]); } }
            for j in 0..n { if passive[j] && x[j].abs() < tol { passive[j] = false; x[j] = 0.0; } }
        }
    }
    x
}

/// min |y| s.t. G y >= h  (G rows of length 7); None when the constraints are inconsistent.
fn ldp(g: &[[f64; NJ]], h: &[f64]) -> Option<[f64; NJ]> {
    let m = g.len(); let mut cols = vec![[0.0f64; 8]; m];
    for k in 0..m { for j in 0..NJ { cols[k][j] = g[k][j]; } cols[k][NJ] = h[k]; }
    let mut f = [0.0; 8]; f[NJ] = 1.0;
    let u = nnls(&cols, 8, &f, 50 * m);
    let mut res = [0.0; 8];
    for i in 0..8 { res[i] = -f[i]; for k in 0..m { res[i] += cols[k][i] * u[k]; } }
    let rn = res.iter().map(|v| v * v).sum::<f64>().sqrt();
    if rn < 1e-9 || res[NJ].abs() < 1e-12 { return None; }
    let mut y = [0.0; NJ];
    for j in 0..NJ { y[j] = -res[j] / res[NJ]; }
    for k in 0..m { let v: f64 = (0..NJ).map(|j| g[k][j] * y[j]).sum::<f64>() - h[k]; if v <= -1e-7 { return None; } }
    Some(y)
}

struct Par { ks: f64, alpha: f64, m_safe: f64, tau: f64, coll_scale: f64, jl_scale: f64, dq_max: f64, tol_num: f64, h_min: f64, lam: f64, rule: bool, layer: bool, recheck: bool }

fn pinv(jp: &[[f64; NJ]; 3], lam: f64) -> [[f64; 3]; NJ] {
    let mut a = [[0.0; 3]; 3];
    for i in 0..3 { for k in 0..3 { a[i][k] = (0..NJ).map(|j| jp[i][j] * jp[k][j]).sum::<f64>() + if i == k { lam } else { 0.0 }; } }
    let ai = inv3(&a); let mut o = [[0.0; 3]; NJ];
    for j in 0..NJ { for k in 0..3 { o[j][k] = jp[0][j] * ai[0][k] + jp[1][j] * ai[1][k] + jp[2][j] * ai[2][k]; } }
    o
}

/// Equality rows of the model's level at a configuration: the tool point to its target, the heights of the constrained corners to
/// zero and, with six rows, the long edge r0 -> r1 onto the direction dir.  Rows beyond the level are zero.
fn rows(m: &Model, pk: &Pack, pt: &V3, dir: &V3) -> ([[f64; NJ]; 6], [f64; 6]) {
    let mut a = [[0.0; NJ]; 6]; let mut b = [0.0; 6];
    for i in 0..3 { a[i] = pk.jp[i]; b[i] = pt[i] - pk.p[i]; }
    let nc = (m.level - 3).min(2);
    for i in 0..nc { a[3 + i] = pk.cg[i]; b[3 + i] = -pk.ch[i]; }
    if m.level == 6 {
        let e = [-dir[1], dir[0], 0.0]; let ln = norm(&pk.rho1).max(1e-12); let v = cross(&pk.rho1, &e);
        for j in 0..NJ { a[5][j] = (v[0] * pk.jw[0][j] + v[1] * pk.jw[1][j] + v[2] * pk.jw[2][j]) / ln; }
        b[5] = -dot(&e, &pk.rho1) / ln;
    }
    (a, b)
}

/// A^T (A A^T + lam I)^-1 for the first k rows of A (k = 3: the closed-form inverse, as before; k > 3: Gauss-Jordan).
fn pinv_k(a: &[[f64; NJ]; 6], k: usize, lam: f64) -> [[f64; 6]; NJ] {
    let mut o = [[0.0; 6]; NJ];
    if k == 3 {
        let jp = [a[0], a[1], a[2]]; let p3 = pinv(&jp, lam);
        for j in 0..NJ { for c in 0..3 { o[j][c] = p3[j][c]; } }
        return o;
    }
    let mut g = [[0.0f64; 12]; 6];
    for i in 0..k { for c in 0..k { g[i][c] = (0..NJ).map(|j| a[i][j] * a[c][j]).sum::<f64>() + if i == c { lam } else { 0.0 }; } g[i][6 + i] = 1.0; }
    for c in 0..k {
        let mut piv = c; for r in c + 1..k { if g[r][c].abs() > g[piv][c].abs() { piv = r; } }
        g.swap(c, piv); let d = g[c][c]; if d.abs() < 1e-300 { continue; }
        for x in 0..12 { g[c][x] /= d; }
        for r in 0..k { if r != c { let f = g[r][c]; if f != 0.0 { for x in 0..12 { g[r][x] -= f * g[c][x]; } } } }
    }
    for j in 0..NJ { for c in 0..k { o[j][c] = (0..k).map(|i| a[i][j] * g[i][6 + c]).sum(); } }
    o
}

fn viol(m: &Model, pk: &Pack, q: &[f64; NJ], th: f64) -> i32 {
    for j in 0..NJ { if q[j] < m.lo[j] + EPS_Q || q[j] > m.hi[j] - EPS_Q { return 1; } }
    if pk.ang > th - EPS_ANG { return 2; }
    if pk.clear < EPS_C { return 3; }
    if pk.tool < EPS_C { return 5; }
    for i in 0..3 { if m.free[i] && pk.ch[i] < EPS_C { return 5; } }
    0
}

/// The stepper for one start.  Returns the index of the end reason (0 complete, 1 joint, 2 cone, 3 collision, 4 step, 5 tool).
fn rollout(m: &Model, s_path: &[f64], p_path: &[f64], th: f64, q0: &[f64; NJ], dir: &V3, pr: &Par, s_out: &mut [f64], q_out: &mut [f64], n_out: &mut usize, stat: &mut [f64; 4]) -> i32 {
    let n = s_path.len(); let cap = s_out.len(); let pt_at = |k: usize| -> V3 { [p_path[3 * k], p_path[3 * k + 1], p_path[3 * k + 2]] };
    let kr = m.level; let step = |ji: &[[f64; 6]; NJ], b: &[f64; 6], j: usize| -> f64 { let mut v = 0.0; for r in 0..kr { v += ji[j][r] * b[r]; } v };
    let mut q = *q0;
    for _ in 0..3 {
        let pk = m.eval_opt(&q, false, false); let (a, b) = rows(m, &pk, &pt_at(0), dir); let ji = pinv_k(&a, kr, pr.lam);
        for j in 0..NJ { q[j] += step(&ji, &b, j); }
    }
    let mut pk = m.eval(&q, true); let mut k = 1usize; let mut s = 0.0; let mut hcap = 1e9f64; let mut cnt = 0usize; let (mut iters, mut solves, mut layfail) = (0.0, 0.0, 0.0);
    s_out[0] = 0.0; q_out[..NJ].copy_from_slice(&q); cnt += 1;
    let v0 = viol(m, &pk, &q, th);
    if v0 != 0 { *n_out = cnt; *stat = [0.0, 0.0, 0.0, 0.0]; return v0; }
    loop {
        iters += 1.0;
        let (s_hi, s_lo) = (s_path[k], s_path[k - 1]); let st = s_hi.min(s + hcap); let f = (st - s_lo) / (s_hi - s_lo).max(1e-12);
        let (pa, pb) = (pt_at(k - 1), pt_at(k)); let pt = [pa[0] + f * (pb[0] - pa[0]), pa[1] + f * (pb[1] - pa[1]), pa[2] + f * (pb[2] - pa[2])]; let h = st - s;
        let (ar, br) = rows(m, &pk, &pt, dir); let ji = pinv_k(&ar, kr, pr.lam);
        let mut pn = [[0.0; NJ]; NJ];
        for a in 0..NJ { for b in 0..NJ { let mut v = 0.0; for r in 0..kr { v += ji[a][r] * ar[r][b]; } pn[a][b] = (if a == b { 1.0 } else { 0.0 }) - v; } }
        let mut dq_des = [0.0; NJ];
        for j in 0..NJ { dq_des[j] = step(&ji, &br, j); }
        let m_cone = (th - pk.ang) / th; let m_coll = pk.clear / pr.coll_scale;
        let mut g_cone = [0.0; NJ]; let mut g_coll = [0.0; NJ]; let mut g_tool = [0.0; NJ];
        for j in 0..NJ { g_cone[j] = -pk.g_ang[j] / th; g_coll[j] = pk.g_clear[j] / pr.coll_scale; g_tool[j] = pk.g_tool[j] / pr.coll_scale; }
        if pr.rule {
            // soft minimum of the margins (cone, clearance, seven joint limits) and its gradient, projected onto the null space
            let mut ms = [0.0; 9]; ms[0] = m_cone; ms[1] = m_coll; let mut gj = [0.0; NJ];
            for j in 0..NJ { let half = 0.5 * (m.hi[j] - m.lo[j]); let qb = (q[j] - 0.5 * (m.hi[j] + m.lo[j])) / half; ms[2 + j] = (1.0 - qb.abs()) / pr.jl_scale; gj[j] = -(if qb > 0.0 { 1.0 } else if qb < 0.0 { -1.0 } else { 0.0 }) / (half * pr.jl_scale); }
            let mmin = ms.iter().cloned().fold(f64::INFINITY, f64::min); let mut w = [0.0; 9]; let mut ws = 0.0;
            for i in 0..9 { w[i] = (-(ms[i] - mmin) / pr.tau).exp(); ws += w[i]; }
            let mut d = [0.0; NJ];
            for j in 0..NJ { d[j] = (w[0] * g_cone[j] + w[1] * g_coll[j] + w[2 + j] * gj[j]) / ws; }
            let mut dp = [0.0; NJ];
            for a in 0..NJ { dp[a] = (0..NJ).map(|b| pn[a][b] * d[b]).sum(); }
            let dn = dp.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
            for j in 0..NJ { dq_des[j] += pr.ks * h * dp[j] / dn; }
        }
        let mut dq = dq_des;
        if pr.layer {
            let mut lo_e = [0.0; NJ]; let mut hi_e = [0.0; NJ]; let mut need = false;
            for j in 0..NJ { lo_e[j] = (m.lo[j] + BOX_Q - q[j]).min(0.0); hi_e[j] = (m.hi[j] - BOX_Q - q[j]).max(0.0); if dq_des[j] < lo_e[j] || dq_des[j] > hi_e[j] { need = true; } }
            // barriers: cone, clearance, tool body above the table, and one per corner the level leaves free
            let mut gb = [[0.0; NJ]; 6]; let mut bb = [0.0; 6]; let mut nb = 3usize;
            gb[0] = g_cone; gb[1] = g_coll; gb[2] = g_tool; bb[0] = -pr.alpha * h * (m_cone - pr.m_safe); bb[1] = -pr.alpha * h * (m_coll - pr.m_safe); bb[2] = -pr.alpha * h * ((pk.tool - m.tool_safe) / pr.coll_scale);
            for i in 0..3 { if m.free[i] { for j in 0..NJ { gb[nb][j] = pk.cg[i][j] / pr.coll_scale; } bb[nb] = -pr.alpha * h * (pk.ch[i] - m.tool_safe) / pr.coll_scale; nb += 1; } }
            let mut gd = [0.0; 6];
            for r in 0..nb { gd[r] = (0..NJ).map(|j| gb[r][j] * dq_des[j]).sum(); if gd[r] < bb[r] { need = true; } }
            if need {
                solves += 1.0;
                let mut g: Vec<[f64; NJ]> = Vec::with_capacity(20); let mut hh: Vec<f64> = Vec::with_capacity(20);
                for a in 0..NJ { g.push(pn[a]); hh.push(lo_e[a] - dq_des[a]); }
                for a in 0..NJ { let mut row = pn[a]; for b in 0..NJ { row[b] = -row[b]; } g.push(row); hh.push(dq_des[a] - hi_e[a]); }
                let mut gfull = g.clone(); let mut hfull = hh.clone();
                for r in 0..nb { let mut row = [0.0; NJ]; for b in 0..NJ { row[b] = (0..NJ).map(|a| gb[r][a] * pn[a][b]).sum(); } gfull.push(row); hfull.push(bb[r] - gd[r]); }
                let mut y = ldp(&gfull, &hfull);
                if y.is_none() { layfail += 1.0; y = ldp(&g, &hh); }
                if let Some(yy) = y { for a in 0..NJ { dq[a] = dq_des[a] + (0..NJ).map(|b| pn[a][b] * yy[b]).sum::<f64>(); } }
            }
        }
        let mut q_try = [0.0; NJ]; for j in 0..NJ { q_try[j] = q[j] + dq[j]; }
        let mut pk2 = m.eval(&q_try, true); let (a2, b2) = rows(m, &pk2, &pt, dir); let res = (0..kr).map(|r| b2[r] * b2[r]).sum::<f64>().sqrt(); let mut v = viol(m, &pk2, &q_try, th);
        let dmax = dq.iter().map(|x| x.abs()).fold(0.0, f64::max); let num_bad = dmax > pr.dq_max || res > pr.tol_num || !dmax.is_finite();
        let ji2 = pinv_k(&a2, kr, pr.lam); let mut q_new = q_try;
        for j in 0..NJ { q_new[j] += step(&ji2, &b2, j); }
        if v == 0 { for j in 0..NJ { if q_new[j] < m.lo[j] + EPS_Q || q_new[j] > m.hi[j] - EPS_Q { v = 1; } } }
        if pr.recheck && !num_bad && v == 0 { let pk3 = m.eval(&q_new, false); let v3 = viol(m, &pk3, &q_new, th); if v3 != 0 { v = v3; } }          // the hard conditions once more at the corrected configuration
        if !num_bad && v == 0 {
            if m.npt > 0 { let l = m.eval_opt(&q_new, false, false); pk2.p = l.p; pk2.jp = l.jp; pk2.jw = l.jw; pk2.ch = l.ch; pk2.cg = l.cg; pk2.rho1 = l.rho1; } else { pk2.p = pt; }          // the row quantities of the corrected configuration
            pk = pk2; q = q_new; s = st; if st >= s_hi - 1e-12 { k += 1; }
            hcap *= 2.0;
            if cnt >= cap { *n_out = cnt; *stat = [iters, solves, layfail, s]; return 4; }
            s_out[cnt] = s; q_out[cnt * NJ..(cnt + 1) * NJ].copy_from_slice(&q); cnt += 1;
            if k >= n { *n_out = cnt; *stat = [iters, solves, layfail, s]; return 0; }
        } else {
            hcap = 0.5 * h;
            if hcap < pr.h_min { *n_out = cnt; *stat = [iters, solves, layfail, s]; return if v > 0 { v } else { 4 }; }
        }
    }
}

fn q7(p: &[f64]) -> [f64; NJ] { let mut q = [0.0; NJ]; q.copy_from_slice(&p[..NJ]); q }

/// Projection of a seed onto (tool point p, tool axis z, free rotation about the axis): the damped-least-squares iteration of
/// the line-following repository's batched projection in its z-axis mode with the seed's null-space offsets kept.
fn project(m: &Model, seed: &[f64; NJ], p0: &V3, zt: &V3, eps_pos: f64, theta_max: f64, max_iters: usize, damping: f64) -> ([f64; NJ], bool) {
    let mut q = *seed; for j in 0..NJ { q[j] = q[j].clamp(m.lo[j], m.hi[j]); }
    let errs = |q: &[f64; NJ]| -> (V3, V3, f64, f64, Pack) {
        let pk = m.eval(q, false); let dp = sub(p0, &pk.p); let cr = cross(&pk.z, zt); let th = dot(&pk.z, zt).clamp(-1.0, 1.0).acos(); let sn = norm(&cr);
        let axis = if sn > 1e-6 { [cr[0] / sn, cr[1] / sn, cr[2] / sn] } else {
            let r = if pk.z[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }; let c = cross(&pk.z, &r); let cn = norm(&c).max(1e-12); [c[0] / cn, c[1] / cn, c[2] / cn] };
        (dp, [axis[0] * th, axis[1] * th, axis[2] * th], norm(&dp), th, pk)
    };
    for _ in 0..max_iters {
        let (mut dp, mut dth, pe, re, pk) = errs(&q);
        let inl = (0..NJ).all(|j| q[j] >= m.lo[j] - 1e-5 && q[j] <= m.hi[j] + 1e-5);
        if pe <= eps_pos && re <= theta_max && inl { return (q, true); }
        if pe > 0.1 { for k in 0..3 { dp[k] *= 0.1 / pe.max(1e-12); } }
        if re > 0.3 { for k in 0..3 { dth[k] *= 0.3 / re.max(1e-12); } }
        // dq = J^T (J J^T + damping^2 I)^-1 dx with the 6 x 7 Jacobian [jp; jw]
        let mut a = [[0.0f64; 7]; 6];
        let row = |i: usize| -> &[f64; NJ] { if i < 3 { &pk.jp[i] } else { &pk.jw[i - 3] } };
        for i in 0..6 { for k in 0..6 { a[i][k] = (0..NJ).map(|j| row(i)[j] * row(k)[j]).sum::<f64>() + if i == k { damping * damping } else { 0.0 }; } a[i][6] = if i < 3 { dp[i] } else { dth[i - 3] }; }
        let mut ok = true;
        for c in 0..6 {
            let mut piv = c; for r in c + 1..6 { if a[r][c].abs() > a[piv][c].abs() { piv = r; } }
            if a[piv][c].abs() < 1e-300 { ok = false; break; }
            a.swap(c, piv);
            for r in 0..6 { if r != c { let f = a[r][c] / a[c][c]; if f != 0.0 { for k in c..7 { a[r][k] -= f * a[c][k]; } } } }
        }
        if !ok { return (q, false); }
        for j in 0..NJ { let dqj: f64 = (0..6).map(|i| row(i)[j] * a[i][6] / a[i][i]).sum(); q[j] = (q[j] + dqj).clamp(m.lo[j], m.hi[j]); }
    }
    let (_, _, pe, re, _) = errs(&q);
    let inl = (0..NJ).all(|j| q[j] >= m.lo[j] - 1e-5 && q[j] <= m.hi[j] + 1e-5);
    (q, pe <= eps_pos && re <= theta_max && inl)
}

/// The projection above followed, for a level with more than three rows, by Newton steps on the level's rows inside the joint
/// range (augment/levels.py, pools): converged when the base projection converged, the rows' residuals are below 1e-5 and, with
/// six rows, the long edge points along dir (not against it).
fn project_level(m: &Model, seed: &[f64; NJ], p0: &V3, zt: &V3, dir: &V3, eps_pos: f64, theta_max: f64, max_iters: usize, iters_level: usize) -> ([f64; NJ], bool) {
    let (mut q, mut conv) = project(m, seed, p0, zt, eps_pos, theta_max, max_iters, 1e-4);
    if m.npt > 0 && m.level > 3 {
        for _ in 0..iters_level {
            let pk = m.eval_opt(&q, false, false); let (a, b) = rows(m, &pk, p0, dir); let ji = pinv_k(&a, m.level, 1e-10);
            for j in 0..NJ { let mut v = 0.0; for r in 0..m.level { v += ji[j][r] * b[r]; } q[j] = (q[j] + v).clamp(m.lo[j], m.hi[j]); }
        }
        let pk = m.eval_opt(&q, false, false); let (_, b) = rows(m, &pk, p0, dir);
        if (0..m.level).map(|r| b[r].abs()).fold(0.0, f64::max) >= 1e-5 { conv = false; }
        if m.level == 6 && (dot(&pk.rho1, dir) / norm(&pk.rho1).max(1e-12)).clamp(-1.0, 1.0).acos() >= 1e-3 { conv = false; }
    }
    (q, conv)
}

// ------------------------------------------------------------------ C interface
unsafe fn sl<'a>(p: *const f64, n: usize) -> &'a [f64] { std::slice::from_raw_parts(p, n) }
unsafe fn slm<'a>(p: *mut f64, n: usize) -> &'a mut [f64] { std::slice::from_raw_parts_mut(p, n) }

/// zero_tfs: 7 x 16 (row-major 4 x 4), axes 7 x 3, lo / hi 7, tip 3, tool_axis 3, nt 3, spheres: centres ns x 3, radii ns, link ns (as f64),
/// is_tool ns (as f64), scene: [plane_z, clear, ground_from_link].
#[no_mangle]
pub unsafe extern "C" fn aug_new(zero: *const f64, axes: *const f64, lo: *const f64, hi: *const f64, tip: *const f64, tool_axis: *const f64, nt: *const f64,
                                 cen: *const f64, rad: *const f64, link: *const f64, is_tool: *const f64, ns: usize, scene: *const f64) -> *mut Model {
    let (z, a, cs, rs, ls, ts, sc) = (sl(zero, 112), sl(axes, 21), sl(cen, 3 * ns), sl(rad, ns), sl(link, ns), sl(is_tool, ns), sl(scene, 3));
    let id = Tf { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], t: [0.0; 3] };
    let mut zt = [id; NJ]; let mut ax = [[0.0; 3]; NJ];
    for i in 0..NJ {
        for r in 0..3 { for c in 0..3 { zt[i].r[r][c] = z[16 * i + 4 * r + c]; } zt[i].t[r] = z[16 * i + 4 * r + 3]; }
        ax[i] = [a[3 * i], a[3 * i + 1], a[3 * i + 2]];
    }
    assert!(ns <= MAXS);
    let c: Vec<V3> = (0..ns).map(|s| [cs[3 * s], cs[3 * s + 1], cs[3 * s + 2]]).collect(); let link: Vec<usize> = ls.iter().map(|v| *v as usize).collect();
    let by_link: Vec<Vec<usize>> = (0..8).map(|l| (0..ns).filter(|&s| link[s] == l).collect()).collect();
    let mut bc = [[0.0; 3]; 8]; let mut br = [0.0; 8];
    for l in 0..8 {
        let k = by_link[l].len().max(1) as f64;
        for &s in &by_link[l] { for i in 0..3 { bc[l][i] += c[s][i] / k; } }
        for &s in &by_link[l] { br[l] = f64::max(br[l], norm(&sub(&c[s], &bc[l])) + rs[s]); }
    }
    let mut lpairs = vec![]; for la in 0..8 { for lb in la + 3..8 { lpairs.push((la, lb)); } }
    Box::into_raw(Box::new(Model { zero: zt, axes: ax, lo: q7(sl(lo, 7)), hi: q7(sl(hi, 7)), tip: [*tip, *tip.add(1), *tip.add(2)], tool_axis: [*tool_axis, *tool_axis.add(1), *tool_axis.add(2)],
                                   nt: [*nt, *nt.add(1), *nt.add(2)], c, r: rs.to_vec(), link, is_tool: ts.iter().map(|v| *v > 0.5).collect(), plane_z: sc[0], clear: sc[1], ground_from: sc[2] as usize, by_link, bc, br, lpairs,
                                   npt: 0, rel: [[0.0; 3]; 3], level: 3, free: [false; 3], tool_safe: 0.0, chan: ts.iter().map(|v| *v > 0.5 && *v < 1.5).collect() }))
}

/// A tool with face corners and a constraint level: rel 3 x 3 (r1 - r0, r2 - r0, r3 - r0 in the flange frame), level = number of equality
/// rows (3 .. 6), free 3 (1.0: the corner is left free by the level), offset of the tool-table barrier.  The corner points are the
/// tool spheres given to aug_new with the flag 2.0 (they take part in the pair distances, not in the tool-table channel).
#[no_mangle]
pub unsafe extern "C" fn aug_set_level(m: *mut Model, rel: *const f64, level: usize, free: *const f64, tool_safe: f64) {
    let (r, f) = (sl(rel, 9), sl(free, 3)); let md = &mut *m;
    for i in 0..3 { md.rel[i] = [r[3 * i], r[3 * i + 1], r[3 * i + 2]]; md.free[i] = f[i] > 0.5; }
    md.npt = 4; md.level = level; md.tool_safe = tool_safe;
}

#[no_mangle]
pub unsafe extern "C" fn aug_free(m: *mut Model) { if !m.is_null() { drop(Box::from_raw(m)); } }

/// out (33): p 3, ang, clear, tool, g_ang 7, g_clear 7, g_tool 7, z 3, heights of the corners r1, r2, r3 above the table (0 without corners)
#[no_mangle]
pub unsafe extern "C" fn aug_pack(m: *const Model, q: *const f64, out: *mut f64) {
    let pk = (*m).eval(&q7(sl(q, 7)), true); let o = slm(out, 33);
    o[..3].copy_from_slice(&pk.p); o[3] = pk.ang; o[4] = pk.clear; o[5] = pk.tool; o[6..13].copy_from_slice(&pk.g_ang); o[13..20].copy_from_slice(&pk.g_clear); o[20..27].copy_from_slice(&pk.g_tool); o[27..30].copy_from_slice(&pk.z);
    o[30..33].copy_from_slice(&pk.ch);
}

/// par (15): ks, alpha, m_safe, tau, coll_scale, jl_scale, dq_max, tol_num, h_min, lam, rule (0 / 1), layer (0 / 1), heading direction 3 (six rows only).  stat: iterations, layer solves, steps whose barriers could not be kept, progress reached.
#[no_mangle]
pub unsafe extern "C" fn aug_rollout(m: *const Model, s_path: *const f64, p_path: *const f64, n: usize, cone: f64, q0: *const f64, par: *const f64,
                                     s_out: *mut f64, q_out: *mut f64, cap: usize, n_out: *mut usize, stat: *mut f64) -> i32 {
    let p = sl(par, 16); let pr = Par { ks: p[0], alpha: p[1], m_safe: p[2], tau: p[3], coll_scale: p[4], jl_scale: p[5], dq_max: p[6], tol_num: p[7], h_min: p[8], lam: p[9], rule: p[10] > 0.5, layer: p[11] > 0.5, recheck: p[15] > 0.5 };          // p[12..15]: heading direction; p[15]: the hard conditions once more after the Newton correction of a step
    let mut st = [0.0; 4]; let mut no = 0usize; let d = sl(par, 15); let dir = [d[12], d[13], d[14]];
    let t = rollout(&*m, sl(s_path, n), sl(p_path, 3 * n), cone, &q7(sl(q0, 7)), &dir, &pr, slm(s_out, cap), slm(q_out, cap * NJ), &mut no, &mut st);
    *n_out = no; slm(stat, 4).copy_from_slice(&st); t
}

/// Projection of k seeds onto the point p with the axes z (k x 3), then onto the rows of the model's level (dir: heading direction, used
/// with six rows); q_out k x 7, ok k (1.0: converged and legal for the cone).
#[no_mangle]
pub unsafe extern "C" fn aug_project(m: *const Model, seeds: *const f64, k: usize, p: *const f64, z: *const f64, cone: f64, eps_pos: f64, theta_max: f64, max_iters: usize, q_out: *mut f64, ok: *mut f64, dir: *const f64) {
    let (sd, zz, qo, oo) = (sl(seeds, 7 * k), sl(z, 3 * k), slm(q_out, 7 * k), slm(ok, k)); let p0 = [*p, *p.add(1), *p.add(2)]; let dv = [*dir, *dir.add(1), *dir.add(2)];
    for i in 0..k {
        let (q, conv) = project_level(&*m, &q7(&sd[7 * i..]), &p0, &[zz[3 * i], zz[3 * i + 1], zz[3 * i + 2]], &dv, eps_pos, theta_max, max_iters, 40);
        qo[7 * i..7 * i + 7].copy_from_slice(&q); oo[i] = if conv && (*m).legal(&q, cone) { 1.0 } else { 0.0 };
    }
}
