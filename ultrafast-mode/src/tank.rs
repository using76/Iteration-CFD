// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! A tank that is not the box round it (THEORY.md 12): how much of every cell
//! and face lies in it, the volumes the small cells borrow, the plates, and
//! the first natural frequency of the liquid. All on the host, once, in f64.
//!
//! Written from:
//!   C. W. Hirt, J. M. Sicilian, 4th Int. Conf. Numer. Ship Hydrodynamics
//!     (1985) 450 - open shares of cells and faces
//!   C. Batty, F. Bertails, R. Bridson, ACM Trans. Graph. 26 (2007) 100 - the
//!     pressure from the kinetic energy of the open part of a cell
//! No GPL-licensed source was consulted.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use crate::case::Thermal;
use crate::{fail, Result};

/// Below this share a cell is closed; its volume goes to its neighbours.
const CLOSED: f64 = 0.01;
/// A cell holds at least this share of the mean opening of its faces.
const KAPPA: f64 = 0.5;

#[derive(Debug, Clone, PartialEq)]
pub enum Hole {
    Round { centre: [f64; 3], radius: f64 },
    Box { min: [f64; 3], max: [f64; 3] },
}

/// A thin plate across the axis `normal`, over a box of the other two.
#[derive(Debug, Clone, PartialEq)]
pub struct Plate {
    pub normal: usize,
    pub at: f64,
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub holes: Vec<Hole>,
}

impl Plate {
    /// Where the plate lies on a mesh: the nearest face.
    pub fn face(&self, min: [f64; 3], max: [f64; 3], n: [usize; 3]) -> f64 {
        let d = self.normal;
        let h = (max[d] - min[d]) / n[d] as f64;
        min[d] + ((self.at - min[d]) / h).round() * h
    }
    fn covers(&self, x: [f64; 3]) -> bool {
        let others = || (0..3).filter(|d| *d != self.normal);
        let within = |min: &[f64; 3], max: &[f64; 3]| others().all(|d| min[d] <= x[d] && x[d] <= max[d]);
        within(&self.min, &self.max)
            && !self.holes.iter().any(|h| match h {
                Hole::Round { centre, radius } => others().map(|d| (x[d] - centre[d]).powi(2)).sum::<f64>() < radius * radius,
                Hole::Box { min, max } => within(min, max),
            })
    }
}

/// What the tank is inside: every shape is symmetric about its centre in each
/// axis and convex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    /// The case's whole box; for a box with plates.
    Box { half: [f64; 3] },
    /// A cylinder with heads that bulge by `depth`: 0 flat, the radius
    /// hemispheres. A sphere has no cylinder between its heads.
    Round { axis: usize, radius: f64, half: f64, depth: f64 },
}

/// Kept apart from the others, so that two questions are worked out at once.
type Answer = Arc<OnceLock<Rest>>;

/// What was worked out before in this program for the same question: the runs
/// of a map ask the same of the same tank over and over, a fifth of a second
/// each time. Those that ask the same at once wait for the one that works it out.
fn once(asked: String, work: impl FnOnce() -> Rest) -> Rest {
    static KNOWN: LazyLock<Mutex<HashMap<String, Answer>>> = LazyLock::new(Default::default);
    let one = KNOWN.lock().unwrap_or_else(|e| e.into_inner()).entry(asked).or_default().clone();
    *one.get_or_init(work)
}

fn dot(a: &[f64], c: &[f64]) -> f64 {
    a.iter().zip(c).map(|(a, c)| a * c).sum::<f64>()
}

/// Makes a small symmetric matrix diagonal by Jacobi's rotations; their product.
fn jacobi<const M: usize>(t: &mut [[f64; M]; M]) -> [[f64; M]; M] {
    let mut turn = [[0.0; M]; M];
    (0..M).for_each(|m| turn[m][m] = 1.0);
    for _ in 0..12 {
        for p in 0..M {
            for q in p + 1..M {
                if t[p][q].abs() < 1e-300 {
                    continue;
                }
                let (s, c) = (0.5 * (2.0 * t[p][q]).atan2(t[q][q] - t[p][p])).sin_cos();
                for row in t.iter_mut().chain(turn.iter_mut()) {
                    (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
                }
                let (a, z) = t.split_at_mut(q);
                for (u, v) in a[p].iter_mut().zip(z[0].iter_mut()) {
                    (*u, *v) = (c * *u - s * *v, s * *u + c * *v);
                }
            }
        }
    }
    turn
}

/// The liquid at rest as cells joined by conductances: A of A phi = K B phi, and
/// B, the areas of the level surface (THEORY.md 12.4).
struct Links {
    /// (a, b, conductance)
    pairs: Vec<(usize, usize, f64)>,
    diag: Vec<f64>,
    top: Vec<f64>,
    /// Of a cell along the two level axes, from the middle, over `long`.
    place: Vec<[f64; 2]>,
    long: f64,
    /// The cells' height.
    h_up: f64,
}

impl Links {
    /// (A + shift b) v
    fn apply(&self, v: &[f64], b: &[f64], shift: f64) -> Vec<f64> {
        let mut y: Vec<f64> = v.iter().zip(b).map(|(v, b)| shift * b * v).collect();
        for (p, q, g) in &self.pairs {
            let f = g * (v[*p] - v[*q]);
            y[*p] += f;
            y[*q] -= f;
        }
        y
    }

    /// (A + shift b) y = f by conjugate gradients from `y`, until the residual's
    /// square is `tight` of the start's.
    fn solve(&self, b: &[f64], shift: f64, f: &[f64], mut y: Vec<f64>, tight: f64, most: usize) -> Vec<f64> {
        let ay = self.apply(&y, b, shift);
        let mut r: Vec<f64> = f.iter().zip(&ay).map(|(f, a)| f - a).collect();
        let pre = |r: &[f64]| -> Vec<f64> { r.iter().enumerate().map(|(c, r)| if self.diag[c] > 0.0 { r / (self.diag[c] + shift * b[c]) } else { 0.0 }).collect() };
        let mut z = pre(&r);
        let mut p = z.clone();
        let (mut rz, stop) = (dot(&r, &z), tight * dot(f, &pre(f)));
        for _ in 0..most {
            if rz <= stop {
                break;
            }
            let q = self.apply(&p, b, shift);
            let a = rz / dot(&p, &q);
            for c in 0..y.len() {
                y[c] += a * p[c];
                r[c] -= a * q[c];
            }
            z = pre(&r);
            let next = dot(&r, &z);
            for c in 0..p.len() {
                p[c] = z[c] + next / rz * p[c];
            }
            rz = next;
        }
        y
    }

    /// omega^2/g, 1/m, of the lowest wave that a push along the level axis `e` (0
    /// or 1) starts, `None` if it starts none. Lanczos' steps from the level that
    /// the push would hold give each wave's share of it.
    fn started(&self, e: usize) -> Option<f64> {
        const STEPS: usize = 10;
        let (b, shift) = (&self.top, 1.0 / self.long);
        let within = |a: &[f64], c: &[f64]| a.iter().zip(b).zip(c).map(|((a, b), c)| a * b * c).sum::<f64>();
        let all = b.iter().sum::<f64>();
        let mean = self.place.iter().zip(b).map(|(p, b)| p[e] * b).sum::<f64>() / all;
        let mut v: Vec<f64> = self.place.iter().zip(b).map(|(p, b)| if *b > 0.0 { p[e] - mean } else { 0.0 }).collect();
        let (mut waves, mut t) = (Vec::<Vec<f64>>::new(), [[0.0; STEPS]; STEPS]);
        let mut size = within(&v, &v).sqrt();
        let whole = size;
        while waves.len() < STEPS && size > 1e-9 * whole {
            v.iter_mut().for_each(|v| *v /= size);
            let f: Vec<f64> = v.iter().zip(b).map(|(v, b)| v * b).collect();
            let start = v.iter().map(|v| 0.5 * v / shift).collect();
            waves.push(v);
            v = self.solve(b, shift, &f, start, 1e-12, 2000);
            let last = waves.len() - 1;
            // twice, for the first pass leaves its rounding
            for _ in 0..2 {
                for (m, w) in waves.iter().enumerate() {
                    let share = within(&v, w);
                    v.iter_mut().zip(w).for_each(|(v, w)| *v -= share * w);
                    if m == last {
                        t[m][m] += share;
                    }
                }
            }
            size = within(&v, &v).sqrt();
            if last + 1 < STEPS {
                (t[last][last + 1], t[last + 1][last]) = (size, size);
            }
        }
        let n = waves.len();
        if n < STEPS {
            (t[n - 1][n], t[n][n - 1]) = (0.0, 0.0);
        }
        let turn = jacobi(&mut t);
        // 0 is the level that rises as a whole in a part a plate cuts off
        let k = (0..STEPS).filter(|m| t[*m][*m] > 0.0 && turn[0][*m].powi(2) > STARTED).map(|m| 1.0 / t[m][m] - shift).filter(|k| *k > 1e-3 / self.long);
        let k = k.fold(f64::INFINITY, f64::min);
        // the potential at the surface is half a cell above the top centre
        let half = 0.5 * self.h_up;
        k.is_finite().then(|| if half * k < 1.0 { k / (1.0 + half * k) } else { 0.5 * k })
    }
}

/// Of the level that a push along an axis holds, the share a wave has at least to
/// be called one of that direction; the first wave along a box has 0.986.
const STARTED: f64 = 0.05;

/// The largest square of a wave's height over its mean square on the surface
/// `top`. Of two waves of one frequency every mixture is a wave too, and which of
/// them the iteration ends on is chance: of all their mixtures the one with the
/// least crest is taken, the wave that goes straight along a side or, in a round
/// tank, any. A wave alone is given twice.
fn crest_of(top: &[f64], [a, b]: [&[f64]; 2]) -> f64 {
    let area: f64 = top.iter().sum();
    let on: Vec<[f64; 3]> = top.iter().zip(a.iter().zip(b)).filter(|(t, _)| **t > 0.0).map(|(t, (a, b))| [t / area, *a, *b]).collect();
    let crest = |angle: f64| {
        let (s, c) = angle.sin_cos();
        let (mean, most) = on.iter().map(|[t, a, b]| (t, (c * a + s * b).powi(2))).fold((0.0, 0.0f64), |(m, h), (t, y)| (m + t * y, h.max(y)));
        most / mean
    };
    if std::ptr::eq(a, b) {
        return crest(0.0);
    }
    let step = std::f64::consts::PI / 180.0;
    let best = (0..180).map(|i| step * f64::from(i)).min_by(|p, q| crest(*p).total_cmp(&crest(*q))).unwrap_or(0.0);
    // the least one is a kink, which the degree before or after may miss by 2 %
    let (mut from, mut to) = (best - step, best + step);
    for _ in 0..24 {
        let (p, q) = (from + (to - from) / 3.0, to - (to - from) / 3.0);
        if crest(p) < crest(q) { to = q } else { from = p }
    }
    crest(0.5 * (from + to))
}

/// Of a liquid at rest: its first natural frequency, 1/s, the area of its surface,
/// and how much larger the square of that wave's height is at the wall than in
/// the mean over the surface (THEORY.md 12.4).
pub type Rest = (f64, f64, f64);

/// A volume and what `Case::at_rest` says of it.
type Still = (f64, Rest);

#[derive(Debug, Clone)]
pub struct Tank {
    pub shape: Shape,
    pub centre: [f64; 3],
    pub plates: Vec<Plate>,
    /// `T` of the wall, for a case with phase change.
    pub wall: Thermal,
    /// The last answer of `Case::still` and the volume it was for.
    pub rest: Arc<Mutex<Option<Still>>>,
}

/// The open shares on a mesh; arrays of (nx+1)(ny+1)(nz+1), x fastest.
pub struct Open {
    pub n: [usize; 3],
    /// 2 or 3.
    dims: usize,
    /// Of the cells, exact, and what they hold after the small-cell rule.
    pub volume: Vec<f64>,
    pub capacity: Vec<f64>,
    /// Of the low face of a cell along each axis, with the plates.
    pub face: [Vec<f64>; 3],
    /// The same without the plates and closed cells: the wall's own.
    shell: [Vec<f64>; 3],
    /// The wall's area in every cell over the cell's volume, 1/m; that in closed
    /// cells is their neighbours'.
    area: Vec<f64>,
    /// Faces that a plate closes for the surface's normals, one bit an axis.
    plate: Vec<u8>,
    /// What plates close: the face by the cell above it, its axis, the share, the plate.
    pub plated: Vec<(usize, usize, f64, usize)>,
    /// Borrowed volume that no neighbour had, and the volume so moved, cells.
    pub missing: f64,
    pub moved: f64,
}

/// A cell that is not whole and open, or a closed one next to those.
#[derive(Debug, Clone, Copy)]
pub struct WallCell {
    pub at: [usize; 3],
    /// The wall as a plane: the tank is where m.x < w, x in cells from the
    /// cell's centre; m is 0 without a wall.
    pub m: [f64; 3],
    pub w: f64,
    /// The wall's area over the cell's volume, 1/m.
    pub area: f64,
    /// 0 in the tank; 1 and 2 count cells into the solid.
    pub layer: i32,
    /// Bits: a plate at the low or high face along each axis.
    pub shut: i32,
}

/// Volume of { x in the unit cube : m.x < t }, m >= 0 of sum 1.
fn cut_volume(m: [f64; 3], t: f64) -> f64 {
    let m = m.map(|v| v.max(1e-6));
    let p = |a: f64| a.max(0.0).powi(3);
    let v = p(t) - p(t - m[0]) - p(t - m[1]) - p(t - m[2]) + p(t - m[0] - m[1]) + p(t - m[0] - m[2]) + p(t - m[1] - m[2]);
    (v / (6.0 * m[0] * m[1] * m[2])).clamp(0.0, 1.0)
}

fn bisect(mut lo: f64, mut hi: f64, below: impl Fn(f64) -> bool) -> f64 {
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if below(mid) { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// Two Gauss points in each of `m` pieces of [0, 1].
fn points(m: usize) -> impl Iterator<Item = f64> + Clone {
    let g = 0.5 / 3f64.sqrt();
    (0..2 * m).map(move |i| ((i / 2) as f64 + 0.5 + if i % 2 == 0 { -g } else { g }) / m as f64)
}

impl Tank {
    /// A plate lies between two cells; on a side of the box it does nothing.
    pub fn check_plates(&self, min: [f64; 3], max: [f64; 3], n: [usize; 3]) -> Result<()> {
        for (i, p) in self.plates.iter().enumerate() {
            let (d, on) = (p.normal, p.face(min, max, n));
            let h = (max[d] - min[d]) / n[d] as f64;
            if !(on > min[d] + 0.5 * h && on < max[d] - 0.5 * h) {
                return fail(format!("vof.tank.baffles[{i}].at: {} lies on or outside the box's sides on this mesh", p.at));
            }
        }
        Ok(())
    }

    /// Half the length of the tank along `d` on the line through x, whose own
    /// coordinate along `d` is not read; below 0 the line misses it.
    fn half(&self, d: usize, x: [f64; 3]) -> f64 {
        let r: [f64; 3] = std::array::from_fn(|e| x[e] - self.centre[e]);
        match self.shape {
            Shape::Box { half } => if (0..3).all(|e| e == d || r[e].abs() <= half[e]) { half[d] } else { -1.0 },
            Shape::Round { axis, radius, half, depth } => {
                let across = |skip: usize| (0..3).filter(|e| *e != axis && *e != skip).map(|e| r[e] * r[e]).sum::<f64>();
                if d == axis {
                    let s = 1.0 - across(3) / (radius * radius);
                    if s < 0.0 { -1.0 } else { half + depth * s.sqrt() }
                } else {
                    let over = r[axis].abs() - half;
                    let s = if over <= 0.0 { 1.0 } else if over < depth { 1.0 - (over / depth).powi(2) } else { return -1.0 };
                    let q = radius * radius * s - across(d);
                    if q < 0.0 { -1.0 } else { q.sqrt() }
                }
            }
        }
    }

    /// The part of [lo, hi] along `d` that is in the tank.
    fn length(&self, d: usize, x: [f64; 3], lo: f64, hi: f64) -> f64 {
        let (h, c) = (self.half(d, x), self.centre[d]);
        if h < 0.0 { 0.0 } else { (hi.min(c + h) - lo.max(c - h)).max(0.0) }
    }

    fn inside(&self, x: [f64; 3]) -> bool {
        self.half(0, x) >= (x[0] - self.centre[0]).abs()
    }

    /// The axis along which the wall near x has the largest part of its
    /// normal, among those `of` allows: lines along it end smoothly.
    fn steepest(&self, x: [f64; 3], h: [f64; 3], of: impl Fn(usize) -> bool) -> usize {
        let r: [f64; 3] = std::array::from_fn(|e| x[e] - self.centre[e]);
        let g: [f64; 3] = std::array::from_fn(|e| match self.shape {
            Shape::Box { half } => 1.0 / (1e-9 + (half[e] - r[e].abs()).abs() / h[e]),
            Shape::Round { axis, radius, half, depth } => {
                if e != axis {
                    r[e].abs() / (radius * radius)
                } else if depth > 0.0 {
                    (r[e].abs() - half).max(0.0) / (depth * depth)
                } else if (r[e].abs() - half).abs() < h[e] && (0..3).filter(|o| *o != axis).map(|o| r[o] * r[o]).sum::<f64>().sqrt() < radius - h.iter().fold(0.0, |m, v| v.max(m)) {
                    1e30
                } else {
                    0.0
                }
            }
        });
        (0..3).filter(|e| of(*e)).max_by(|a, b| g[*a].total_cmp(&g[*b])).unwrap_or(0)
    }

    /// One line for the reader of a run.
    pub fn describe(&self, min: [f64; 3], max: [f64; 3]) -> String {
        let c = self.centre;
        let shape = match self.shape {
            Shape::Box { .. } => "the box".to_string(),
            Shape::Round { half, depth, radius, .. } if half == 0.0 && depth == radius => format!("a sphere of radius {radius} m about {c:?}"),
            Shape::Round { axis, radius, half, depth } => format!(
                "a cylinder along {} of radius {radius} m and length {} m about {c:?}, {}",
                ["x", "y", "z"][axis], 2.0 * half, if depth > 0.0 { format!("with heads {depth} m deep") } else { "flat at its ends".into() }
            ),
        };
        let plates = if self.plates.is_empty() { String::new() } else { format!(", {} plate(s)", self.plates.len()) };
        format!("{shape}, {:.6} m3{plates}; a cell with less than {CLOSED} of it open is closed, a small one borrows volume from its neighbours", self.whole(min, max))
    }

    /// Half the tank's own extent along each axis.
    pub fn extent(&self) -> [f64; 3] {
        match self.shape {
            Shape::Box { half } => half,
            Shape::Round { axis, radius, half, depth } => std::array::from_fn(|d| if d == axis { half + depth } else { radius }),
        }
    }

    /// Share of the box lo..hi that is in the tank.
    fn share(&self, lo: [f64; 3], hi: [f64; 3]) -> f64 {
        // The nearest and the furthest point from the centre decide most.
        let near: [f64; 3] = std::array::from_fn(|d| self.centre[d].clamp(lo[d], hi[d]));
        if !self.inside(near) {
            return 0.0;
        }
        let far: [f64; 3] = std::array::from_fn(|d| if (hi[d] - self.centre[d]).abs() > (lo[d] - self.centre[d]).abs() { hi[d] } else { lo[d] });
        if self.inside(far) {
            return 1.0;
        }
        let h: [f64; 3] = std::array::from_fn(|d| hi[d] - lo[d]);
        let d = self.steepest(std::array::from_fn(|e| lo[e] + 0.5 * h[e]), h, |_| true);
        let (p, q) = ((d + 1) % 3, (d + 2) % 3);
        let mut sum = 0.0;
        for a in points(12) {
            for b in points(12) {
                let mut x = lo;
                x[p] += a * h[p];
                x[q] += b * h[q];
                sum += self.length(d, x, lo[d], hi[d]);
            }
        }
        sum / (576.0 * h[d])
    }

    /// Share of the rectangle across `d` at x[d] = lo[d] that is in the tank.
    fn share_of_face(&self, d: usize, lo: [f64; 3], hi: [f64; 3]) -> f64 {
        let mut near: [f64; 3] = std::array::from_fn(|e| self.centre[e].clamp(lo[e], hi[e]));
        near[d] = lo[d];
        if !self.inside(near) {
            return 0.0;
        }
        let mut far: [f64; 3] = std::array::from_fn(|e| if (hi[e] - self.centre[e]).abs() > (lo[e] - self.centre[e]).abs() { hi[e] } else { lo[e] });
        far[d] = lo[d];
        if self.inside(far) {
            return 1.0;
        }
        let h: [f64; 3] = std::array::from_fn(|e| hi[e] - lo[e]);
        let mut mid: [f64; 3] = std::array::from_fn(|e| lo[e] + 0.5 * h[e]);
        mid[d] = lo[d];
        let e = self.steepest(mid, h, |e| e != d);
        let f = 3 - d - e;
        let sum: f64 = points(48).map(|a| { let mut x = lo; x[f] += a * h[f]; self.length(e, x, lo[e], hi[e]) }).sum();
        sum / (96.0 * h[e])
    }

    /// Area of the level section at `y` along `up`, m2, inside the box.
    fn section(&self, up: usize, y: f64, min: [f64; 3], max: [f64; 3]) -> f64 {
        let (e, f) = ((up + 1) % 3, (up + 2) % 3);
        // along the narrower side of the section, whose ends the lines meet squarely
        let mut x = min;
        x[up] = y;
        let m = 200;
        let sum: f64 = points(m)
            .map(|a| {
                x[f] = min[f] + a * (max[f] - min[f]);
                self.length(e, x, min[e], max[e])
            })
            .sum();
        sum / (2 * m) as f64 * (max[f] - min[f])
    }

    /// The volume of the tank inside the box, m3.
    pub fn whole(&self, min: [f64; 3], max: [f64; 3]) -> f64 {
        self.up_to(1, max[1], min, max)
    }

    /// What of the tank lies below `y`, m3.
    pub fn up_to(&self, up: usize, y: f64, min: [f64; 3], max: [f64; 3]) -> f64 {
        let (lo, hi) = self.span(up, min, max);
        let y = y.clamp(lo, hi);
        points(100).map(|a| self.section(up, lo + a * (y - lo), min, max)).sum::<f64>() / 200.0 * (y - lo)
    }

    /// How high `volume` m3 stands, by `rounds` halvings.
    fn level_of(&self, up: usize, volume: f64, min: [f64; 3], max: [f64; 3], rounds: usize) -> f64 {
        let mut level = self.span(up, min, max);
        for _ in 0..rounds {
            let mid = 0.5 * (level.0 + level.1);
            if self.up_to(up, mid, min, max) < volume { level.0 = mid } else { level.1 = mid }
        }
        0.5 * (level.0 + level.1)
    }

    /// Where the liquid stands that fills `share` of the tank.
    pub fn filled(&self, up: usize, share: f64, min: [f64; 3], max: [f64; 3]) -> f64 {
        let asked = format!("filled {:?}", (&self.shape, self.centre, up, share.to_bits(), min, max));
        once(asked, || (self.level_of(up, share * self.up_to(up, max[up], min, max), min, max, 40), 0.0, 0.0)).0
    }

    /// Where the tank begins and ends along `up`.
    pub fn span(&self, up: usize, min: [f64; 3], max: [f64; 3]) -> (f64, f64) {
        let e = self.extent();
        ((self.centre[up] - e[up]).max(min[up]), (self.centre[up] + e[up]).min(max[up]))
    }

    /// `volume` m3 of liquid at rest under the gravity `g`; its surface in m2.
    /// Zeros without a free surface.
    pub fn still(&self, up: usize, volume: f64, g: f64, min: [f64; 3], max: [f64; 3], two_d: bool) -> Rest {
        // the wall's temperature moves nothing here
        let asked = format!("{:?}", (&self.shape, self.centre, &self.plates, up, volume.to_bits(), g, min, max, two_d));
        once(asked, || self.at_rest(up, volume, g, min, max, two_d))
    }

    fn at_rest(&self, up: usize, volume: f64, g: f64, min: [f64; 3], max: [f64; 3], two_d: bool) -> Rest {
        let (_, hi) = self.span(up, min, max);
        if !(volume > 0.0 && volume < 0.999_99 * self.up_to(up, hi, min, max)) {
            return (0.0, 0.0, 0.0);
        }
        let level = self.level_of(up, volume, min, max, 30);
        let area = self.section(up, level, min, max);
        let (k, crest) = self.first_mode(up, level, min, max, two_d);
        ((g * k).sqrt(), area, crest)
    }

    /// The box of the liquid under a level surface, and 32 cells along its longest side.
    fn basin(&self, up: usize, level: f64, min: [f64; 3], max: [f64; 3], two_d: bool) -> ([f64; 3], [f64; 3], [usize; 3]) {
        let (mut lo, mut hi) = (min, max);
        for d in 0..3 {
            if d != 2 || !two_d {
                (lo[d], hi[d]) = self.span(d, min, max);
            }
        }
        hi[up] = level;
        let long = (0..3).filter(|d| *d != up && !(*d == 2 && two_d)).fold(0.0f64, |m, d| m.max(hi[d] - lo[d]));
        let cells = |d: usize| if d == 2 && two_d { 1 } else { (((hi[d] - lo[d]) / long * 32.0).ceil() as usize).max(if d == up { 4 } else { 6 }) };
        (lo, hi, [cells(0), cells(1), cells(2)])
    }

    fn links(&self, up: usize, lo: [f64; 3], hi: [f64; 3], n: [usize; 3], two_d: bool) -> Links {
        let long = (0..3).filter(|d| *d != up && !(*d == 2 && two_d)).fold(0.0f64, |m, d| m.max(hi[d] - lo[d]));
        let o = self.open(lo, hi, n, two_d, false);
        let h: [f64; 3] = std::array::from_fn(|d| (hi[d] - lo[d]) / n[d] as f64);
        let s = [1, n[0] + 1, (n[0] + 1) * (n[1] + 1)];
        let mut pairs = Vec::new();
        let mut top = vec![0.0; o.volume.len()];
        let mut diag = vec![0.0; o.volume.len()];
        let mut place = vec![[0.0f64; 2]; o.volume.len()];
        let level_axes: Vec<usize> = (0..3).filter(|d| *d != up).collect();
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let (c, at) = (i + s[1] * j + s[2] * k, [i, j, k]);
                    if o.capacity[c] <= 0.0 {
                        continue;
                    }
                    place[c] = std::array::from_fn(|e| { let d = level_axes[e]; ((at[d] as f64 + 0.5) * h[d] + lo[d] - 0.5 * (lo[d] + hi[d])) / long });
                    for d in 0..3 {
                        if at[d] > 0 && o.face[d][c] > 0.0 {
                            let w = 0.5 * (o.capacity[c] + o.capacity[c - s[d]]);
                            let g = o.face[d][c].powi(2) / w * h[(d + 1) % 3] * h[(d + 2) % 3] / h[d];
                            pairs.push((c, c - s[d], g));
                            diag[c] += g;
                            diag[c - s[d]] += g;
                        }
                    }
                    if at[up] == n[up] - 1 {
                        top[c] = o.face[up][c + s[up]] * h[(up + 1) % 3] * h[(up + 2) % 3];
                    }
                }
            }
        }
        Links { pairs, diag, top, place, long, h_up: h[up] }
    }

    /// The first natural frequencies, 1/s, of the waves that a push along each
    /// level axis starts, in the axes' order; 0 where there is none, and along z in
    /// a slice. The lowest of all is `still`'s to the last bit (THEORY.md 12.4).
    pub fn ways(&self, up: usize, volume: f64, g: f64, min: [f64; 3], max: [f64; 3], two_d: bool) -> [f64; 2] {
        let asked = format!("ways {:?}", (&self.shape, self.centre, &self.plates, up, volume.to_bits(), g, min, max, two_d));
        let (a, b, _) = once(asked, || {
            let first = self.still(up, volume, g, min, max, two_d).0;
            if first <= 0.0 {
                return (0.0, 0.0, 0.0);
            }
            let level = self.level_of(up, volume, min, max, 30);
            let (lo, hi, n) = self.basin(up, level, min, max, two_d);
            let coarse = self.links(up, lo, hi, n, two_d);
            let axes: Vec<usize> = (0..3).filter(|d| *d != up).collect();
            let w = |k: Option<f64>| k.map_or(0.0, |k| (g * k).sqrt());
            let same = |w: f64| (w / first - 1.0).abs() < 1e-4;
            let mut out = [0.0; 2];
            // The longest side first: it mostly has the lowest wave.
            for e in if n[axes[1]] > n[axes[0]] { [1, 0] } else { [0, 1] } {
                let d = axes[e];
                if d == 2 && two_d {
                    continue;
                }
                let whole = n[d] >= 32;
                if whole || !out.contains(&first) {
                    out[e] = w(coarse.started(e));
                    if same(out[e]) {
                        out[e] = first; // the same wave, one number
                    }
                }
                if !whole && out[e] != first {
                    // the shorter side has few of those cells: a mesh of its own
                    let mut fine = [32; 3];
                    fine[up] = (((hi[up] - lo[up]) / (hi[d] - lo[d]) * 32.0).ceil() as usize).clamp(4, 96);
                    out[e] = w(self.links(up, lo, hi, fine, two_d).started(e));
                }
            }
            (out[0], out[1], 0.0)
        });
        [a, b]
    }

    /// omega^2/g of the lowest wave on a level surface at `level`, 1/m, from
    /// the equations of THEORY.md 12.1 on 32 cells of their own along the
    /// longest side: the smallest K > 0 with A phi = K B phi, B the surface's;
    /// and `crest_of` that wave.
    fn first_mode(&self, up: usize, level: f64, min: [f64; 3], max: [f64; 3], two_d: bool) -> (f64, f64) {
        let (lo, hi, n) = self.basin(up, level, min, max, two_d);
        let q = self.links(up, lo, hi, n, two_d);
        let (Links { diag, top, place, .. }, long) = (&q, q.long);
        // Inverse iteration on six waves at once, from polynomials of the place.
        const M: usize = 6;
        let mut x: Vec<Vec<f64>> = (0..M)
            .map(|m| place.iter().zip(diag).map(|([a, b], d)| if *d == 0.0 { 0.0 } else { [1.0, *a, *b, a * b, a * a - b * b, a * a * a][m] }).collect())
            .collect();
        let shift = 1.0 / long;
        let mut waves = [0.0; M];
        let mut first = 2.0 / long;
        for round in 0..12 {
            // the potential at the surface is half a cell above the top centre
            let lift = 1.0 / (1.0 - (0.5 * q.h_up * first).min(0.5));
            let b: Vec<f64> = top.iter().map(|t| t * lift).collect();
            for v in &mut x {
                // (A + shift B) y = B v by conjugate gradients from y = v/(2 shift)
                let f: Vec<f64> = v.iter().zip(&b).map(|(v, b)| v * b).collect();
                let y: Vec<f64> = v.iter().map(|v| 0.5 * v / shift).collect();
                *v = q.solve(&b, shift, &f, y, 1e-10, 400);
            }
            // The waves in the span of the six: B-orthogonal, then Jacobi's
            // rotations on A.
            for m in 0..M {
                for o in 0..m {
                    let bx: Vec<f64> = x[o].iter().zip(&b).map(|(v, b)| v * b).collect();
                    let share = dot(&x[m], &bx);
                    let (a, c) = x.split_at_mut(m);
                    c[0].iter_mut().zip(&a[o]).for_each(|(v, u)| *v -= share * u);
                }
                let size = x[m].iter().zip(&b).map(|(v, b)| v * v * b).sum::<f64>().sqrt();
                let by = if size > 1e-12 { 1.0 / size } else { 0.0 };
                x[m].iter_mut().for_each(|v| *v *= by);
            }
            let ax: Vec<Vec<f64>> = x.iter().map(|v| q.apply(v, &b, 0.0)).collect();
            let mut t = [[0.0; M]; M];
            for m in 0..M {
                for o in 0..M {
                    t[m][o] = dot(&x[m], &ax[o]);
                }
            }
            let turn = jacobi(&mut t);
            x = (0..M).map(|m| (0..diag.len()).map(|c| (0..M).map(|o| x[o][c] * turn[o][m]).sum()).collect()).collect();
            (0..M).for_each(|m| waves[m] = t[m][m]);
            // 0 is the level that rises as a whole, once for every part a plate cuts off
            let next = waves.iter().zip(&x).filter(|(k, v)| **k > 1e-3 / long && v.iter().any(|v| *v != 0.0)).fold(f64::INFINITY, |m, (k, _)| m.min(*k));
            if !next.is_finite() {
                return (0.0, 0.0);
            }
            let done = (next / first - 1.0).abs() < 1e-5;
            first = next;
            if done && round > 0 {
                break;
            }
        }
        let mut low: Vec<usize> = (0..M).filter(|m| waves[*m] >= first && waves[*m] <= 1.01 * first).collect();
        low.sort_by(|a, b| waves[*a].total_cmp(&waves[*b]));
        let twin = low.get(1).map_or(&x[low[0]], |m| &x[*m]);
        (first, crest_of(top, [&x[low[0]], twin]))
    }

    /// The open shares of a mesh of `n` cells over min..max; with `rule` small
    /// cells borrow volume from their neighbours.
    pub fn open(&self, min: [f64; 3], max: [f64; 3], n: [usize; 3], two_d: bool, rule: bool) -> Open {
        let h: [f64; 3] = std::array::from_fn(|d| (max[d] - min[d]) / n[d] as f64);
        let s = [1, n[0] + 1, (n[0] + 1) * (n[1] + 1)];
        let size = s[2] * (n[2] + 1);
        let dims = if two_d { 2 } else { 3 };
        // lengths that are whole but for rounding are whole
        let snap = |v: f64| if v < 1e-9 { 0.0 } else if v > 1.0 - 1e-9 { 1.0 } else { v };
        let mut all = vec![[0.0f64; 4]; size];
        let threads = std::thread::available_parallelism().map_or(4, |t| t.get().min(16));
        let slabs = (n[2] + 1).div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, part) in all.chunks_mut(slabs * s[2]).enumerate() {
                scope.spawn(move || {
                    for (c, out) in part.iter_mut().enumerate() {
                        let c = c + t * slabs * s[2];
                        let at = [c % s[1], c / s[1] % (n[1] + 1), c / s[2]];
                        let lo: [f64; 3] = std::array::from_fn(|d| min[d] + at[d] as f64 * h[d]);
                        let hi: [f64; 3] = std::array::from_fn(|d| min[d] + (at[d] + 1) as f64 * h[d]);
                        if (0..3).all(|d| at[d] < n[d]) {
                            out[3] = snap(self.share(lo, hi));
                        }
                        for d in 0..dims {
                            if (0..3).all(|e| e == d || at[e] < n[e]) {
                                // a wall on the box's side is met from inside
                                let mut lo = lo;
                                lo[d] = lo[d].clamp(min[d] + 1e-7 * h[d], max[d] - 1e-7 * h[d]);
                                out[d] = snap(self.share_of_face(d, lo, hi));
                            }
                        }
                    }
                });
            }
        });
        let volume: Vec<f64> = all.iter().map(|v| v[3]).collect();
        let shell: [Vec<f64>; 3] = std::array::from_fn(|d| all.iter().map(|v| v[d]).collect());
        let mut face = shell.clone();
        let mut plate = vec![0u8; size];
        let mut plated = Vec::new();
        for (which, p) in self.plates.iter().enumerate() {
            let d = p.normal;
            if !(min[d]..=max[d]).contains(&p.at) {
                continue;
            }
            let near = ((p.at - min[d]) / h[d]).round() as usize;
            let (e, f) = ((d + 1) % 3, (d + 2) % 3);
            for b in 0..n[f] {
                for a in 0..n[e] {
                    let mut at = [0; 3];
                    (at[d], at[e], at[f]) = (near, a, b);
                    let c = at[0] + s[1] * at[1] + s[2] * at[2];
                    let mut covered = 0;
                    for u in 0..32 {
                        for v in 0..if f == 2 && two_d { 1 } else { 32 } {
                            let mut x: [f64; 3] = std::array::from_fn(|o| min[o] + at[o] as f64 * h[o]);
                            x[e] += (f64::from(u) + 0.5) / 32.0 * h[e];
                            x[f] += if f == 2 && two_d { 0.5 } else { (f64::from(v) + 0.5) / 32.0 } * h[f];
                            covered += i32::from(p.covers(x));
                        }
                    }
                    let part = f64::from(covered) / if f == 2 && two_d { 32.0 } else { 1024.0 };
                    if part * face[d][c] > 0.0 {
                        plated.push((c, d, part * face[d][c], which));
                    }
                    face[d][c] *= 1.0 - part;
                    if part > 0.5 {
                        plate[c] |= 1 << d;
                    }
                }
            }
        }
        let mut o = Open { n, dims, capacity: volume.clone(), volume, face, shell, area: vec![0.0; size], plate, plated, missing: 0.0, moved: 0.0 };
        // The wall is what the openings of opposite faces differ by. A flat
        // head stands square to the shell, and each has its own.
        let flat = matches!(self.shape, Shape::Round { depth, .. } if depth == 0.0) || matches!(self.shape, Shape::Box { .. });
        let lone = |d: usize| flat && !matches!(self.shape, Shape::Round { axis, .. } if axis != d);
        for (c, _) in o.cells() {
            if o.volume[c] > 0.0 {
                let part: [f64; 3] = std::array::from_fn(|d| if d < dims { (o.shell[d][c] - o.shell[d][c + s[d]]) / h[d] } else { 0.0 });
                let slant = (0..3).filter(|d| !lone(*d)).map(|d| part[d] * part[d]).sum::<f64>().sqrt();
                o.area[c] = slant + (0..3).filter(|d| lone(*d)).map(|d| part[d].abs()).sum::<f64>();
            }
        }
        o.close();
        if rule {
            o.borrow_volume();
        }
        o
    }
}

impl Open {
    fn stride(&self) -> [usize; 3] {
        [1, self.n[0] + 1, (self.n[0] + 1) * (self.n[1] + 1)]
    }

    pub fn cells(&self) -> impl Iterator<Item = (usize, [usize; 3])> {
        let (n, s) = (self.n, self.stride());
        (0..n[2]).flat_map(move |k| (0..n[1]).flat_map(move |j| (0..n[0]).map(move |i| (i + s[1] * j + s[2] * k, [i, j, k]))))
    }

    /// Closes the cells under the least share, and every face of a closed cell.
    fn close(&mut self) {
        let s = self.stride();
        for (c, at) in self.cells() {
            let v = self.capacity[c];
            if v > 0.0 && v < CLOSED {
                self.capacity[c] = 0.0;
                // its volume to the neighbours by the openings between them
                let mut to = Vec::new();
                for d in 0..3 {
                    if at[d] > 0 && self.volume[c - s[d]] >= CLOSED {
                        to.push((c - s[d], self.face[d][c]));
                    }
                    if at[d] + 1 < self.n[d] && self.volume[c + s[d]] >= CLOSED {
                        to.push((c + s[d], self.face[d][c + s[d]]));
                    }
                }
                let sum: f64 = to.iter().map(|t| t.1).sum();
                if sum > 0.0 {
                    let wall = std::mem::take(&mut self.area[c]);
                    to.iter().for_each(|(q, a)| {
                        self.capacity[*q] += v * a / sum;
                        self.area[*q] += wall * a / sum;
                    });
                } else {
                    self.missing += v;
                }
            }
        }
        for (c, _) in self.cells() {
            if self.capacity[c] <= 0.0 {
                for (face, s) in self.face.iter_mut().zip(s) {
                    face[c] = 0.0;
                    face[c + s] = 0.0;
                }
            }
        }
        // beside a closed cell the solid is the tank's wall
        let has = &self.capacity;
        self.plated.retain(|(c, d, ..)| *c >= s[*d] && has[*c] > 0.0 && has[*c - s[*d]] > 0.0);
    }

    /// The small-cell rule (THEORY.md 12.1). Every round asks and gives at
    /// once, so no order of the cells shows in the answer.
    fn borrow_volume(&mut self) {
        let (s, dims) = (self.stride(), self.dims);
        let size = self.capacity.len();
        let mut need = vec![0.0f64; size];
        let mut strips = Vec::new(); // direction, the face that widens, the one that gives, by how much
        for (c, _) in self.cells() {
            if self.capacity[c] > 0.0 {
                need[c] = KAPPA * (0..dims).fold(0.0f64, |m, d| m.max(0.5 * (self.face[d][c] + self.face[d][c + s[d]])));
            }
        }
        for _ in 0..8 {
            let mut asked = vec![0.0; size];
            let mut asks = Vec::new();
            for (c, at) in self.cells() {
                let lack = need[c] - self.capacity[c];
                if self.capacity[c] <= 0.0 || lack <= 1e-12 {
                    continue;
                }
                let mut from = Vec::new();
                for d in 0..dims {
                    for (q, open) in [(at[d] > 0).then(|| (c - s[d], self.face[d][c])), (at[d] + 1 < self.n[d]).then(|| (c + s[d], self.face[d][c + s[d]]))].into_iter().flatten() {
                        let room = self.capacity[q] - need[q];
                        if open > 0.0 && room > 1e-12 {
                            from.push((q, room, d));
                        }
                    }
                }
                let rooms: f64 = from.iter().map(|f| f.1).sum();
                for (q, room, d) in from {
                    let ask = lack.min(rooms) * room / rooms;
                    asked[q] += ask;
                    asks.push((c, q, d, ask));
                }
            }
            if asks.is_empty() {
                break;
            }
            let before = self.capacity.clone();
            for (c, q, along, ask) in asks {
                let give = ask * ((before[q] - need[q]) / asked[q]).min(1.0);
                self.capacity[c] += give;
                self.capacity[q] -= give;
                self.moved += give;
                for d in (0..dims).filter(|d| *d != along) {
                    strips.extend([(c, q), (c + s[d], q + s[d])].into_iter().filter(|(f, g)| self.face[d][*f] > 0.0 && self.face[d][*g] > 0.0).map(|(f, g)| (d, f, g, 0.5 * give)));
                }
            }
        }
        // A strip of the neighbour was lent, not volume alone: the openings
        // across it go with it, or the surface of the cell would move slower
        // than the liquid that lifts it and swing by itself. No opening gets
        // wider than what the cells beside it hold.
        let mut asked: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; size]);
        strips.iter().for_each(|(d, f, _, a)| asked[*d][*f] += a);
        let old = self.face.clone();
        for (d, f, g, a) in strips {
            let held = 0.5 * (self.capacity[f] + if f >= s[d] { self.capacity[f - s[d]] } else { self.capacity[f] });
            let a = a * ((held - old[d][f]) / asked[d][f]).clamp(0.0, 1.0);
            let a = a.min(self.face[d][g] - 1e-3 * old[d][g]).max(0.0);
            self.face[d][f] += a;
            self.face[d][g] -= a;
        }
        self.missing += self.cells().map(|(c, _)| if self.capacity[c] > 0.0 { (need[c] - self.capacity[c]).max(0.0) } else { 0.0 }).sum::<f64>();
    }

    /// Every cell the walls' rules are for, x fastest, and the two layers of
    /// closed cells round them. `h` is the spacing, m; `wall` the box's sides
    /// that are walls.
    pub fn wall_cells(&self, h: [f64; 3], wall: [bool; 6]) -> Vec<WallCell> {
        let (s, n) = (self.stride(), self.n);
        let mut layer = vec![-1i32; self.capacity.len()];
        let mut out = Vec::new();
        for (c, at) in self.cells() {
            if self.capacity[c] <= 0.0 {
                continue;
            }
            let (mut m, mut shut, mut part) = ([0.0; 3], 0, false);
            for d in 0..self.dims {
                let (lo, hi) = (self.shell[d][c], self.shell[d][c + s[d]]);
                m[d] = lo - hi;
                shut |= i32::from(self.plate[c] >> d & 1) << (2 * d) | i32::from(self.plate[c + s[d]] >> d & 1) << (2 * d + 1);
                part |= self.face[d][c] != 1.0 || self.face[d][c + s[d]] != 1.0;
            }
            let mut area = self.area[c];
            let mut side = false;
            for d in 0..self.dims {
                for (e, f) in [(0, self.shell[d][c]), (1, self.shell[d][c + s[d]])] {
                    if wall[2 * d + e] && at[d] == e * (n[d] - 1) {
                        area += f / h[d];
                        side = true;
                    }
                }
            }
            if !(part || side || shut != 0 || self.capacity[c] != 1.0) {
                continue;
            }
            let sum = m.iter().map(|v| v.abs()).sum::<f64>();
            let mut w = 1.0;
            if self.volume[c] < 1.0 && sum > 1e-9 {
                m = m.map(|v| v / sum);
                w = bisect(0.0, 1.0, |t| cut_volume(m.map(f64::abs), t) < self.volume[c]) - 0.5;
            } else {
                m = [0.0; 3];
            }
            layer[c] = 0;
            out.push(WallCell { at, m, w, area, layer: 0, shut });
        }
        for l in 1..=2 {
            let mut new = Vec::new();
            for (c, at) in self.cells() {
                if self.capacity[c] > 0.0 || layer[c] >= 0 {
                    continue;
                }
                let r = |d: usize| at[d].saturating_sub(1)..=(at[d] + 1).min(n[d] - 1);
                let near = r(2).any(|k| r(1).any(|j| r(0).any(|i| { let q = i + s[1] * j + s[2] * k; if l == 1 { self.capacity[q] > 0.0 } else { layer[q] == 1 } })));
                if near {
                    let shut = (0..3).fold(0, |b, d| b | i32::from(self.plate[c] >> d & 1) << (2 * d) | i32::from(self.plate[c + s[d]] >> d & 1) << (2 * d + 1));
                    new.push((c, WallCell { at, m: [0.0; 3], w: 1.0, area: 0.0, layer: l, shut }));
                }
            }
            for (c, w) in new {
                layer[c] = l;
                out.push(w);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tank(shape: Shape) -> Tank {
        Tank { shape, centre: [0.5; 3], plates: Vec::new(), wall: Thermal::Insulated, rest: Default::default() }
    }
    fn crest(shape: Shape, up: usize, volume: f64) -> f64 {
        tank(shape).still(up, volume, 9.81, [0.0; 3], [1.0; 3], false).2
    }

    /// Of a cosine along a box 2; of J1(k r) cos in an upright cylinder
    /// 2/(1 - 1/(k R)^2), k R = 1.8412 (THEORY.md 12.4).
    #[test]
    fn the_crest_of_the_first_wave() {
        let mut worst = 0.0f64;
        for (what, shape, up, volume, exact) in [
            ("a square box", Shape::Box { half: [0.5; 3] }, 1, 0.5, 2.0),
            ("an upright cylinder", Shape::Round { axis: 1, radius: 0.5, half: 0.5, depth: 0.0 }, 1, 0.4, 2.0 / (1.0 - 1.841_183_781f64.powi(-2))),
            ("the same along z", Shape::Round { axis: 2, radius: 0.5, half: 0.5, depth: 0.0 }, 2, 0.4, 2.0 / (1.0 - 1.841_183_781f64.powi(-2))),
        ] {
            let own = crest(shape, up, volume);
            println!("{what}: {own:.4}, exact {exact:.4}, mean square {:.4} of that at the wall", 1.0 / own);
            worst = worst.max((own / exact - 1.0).abs());
        }
        for (what, shape) in [
            ("a sphere half full", Shape::Round { axis: 2, radius: 0.5, half: 0.0, depth: 0.5 }),
            ("a lying cylinder half full", Shape::Round { axis: 0, radius: 0.15, half: 0.5, depth: 0.0 }),
        ] {
            println!("{what}: {:.4}", crest(shape, 1, 0.5 * tank(shape).whole([0.0; 3], [1.0; 3])));
        }
        assert!(worst < 0.02, "{worst}");
    }

    /// Two waves of one frequency, and two others that are their mixtures: the
    /// same number, where the crest of the first alone goes from 2 to 4 in a
    /// square box.
    #[test]
    fn it_is_no_matter_which_of_two_waves_was_found() {
        let n = 32;
        let place = |i: usize| (i as f64 + 0.5) / n as f64 - 0.5;
        let field = |f: &dyn Fn(f64, f64) -> f64| (0..n * n).map(|c| f(place(c % n), place(c / n))).collect::<Vec<_>>();
        let pi = std::f64::consts::PI;
        let disc = |x: f64, z: f64| x.hypot(z) < 0.5;
        for (what, top, a, b) in [
            ("square box", field(&|_, _| 1.0), field(&|x, _| (pi * x).sin()), field(&|_, z| (pi * z).sin())),
            // near enough to J1 for this
            ("disc", field(&|x, z| f64::from(u8::from(disc(x, z)))), field(&|x, z| x * (1.0 - 1.13 * (x * x + z * z))), field(&|x, z| z * (1.0 - 1.13 * (x * x + z * z)))),
        ] {
            let (mut all, mut alone) = (Vec::new(), Vec::new());
            for i in 0..12 {
                let (s, c) = (0.131 * f64::from(i)).sin_cos();
                let mix = |p: f64, q: f64| a.iter().zip(&b).map(|(a, b)| p * a + q * b).collect::<Vec<_>>();
                let (u, v) = (mix(c, s), mix(-s, c));
                all.push(crest_of(&top, [&u, &v]));
                alone.push(crest_of(&top, [&u, &u]));
            }
            let ends = |v: &[f64]| (v.iter().copied().fold(f64::MAX, f64::min), v.iter().copied().fold(0.0, f64::max));
            let ((lo, hi), one) = (ends(&all), ends(&alone));
            println!("{what}: {lo:.4} to {hi:.4}; of one wave alone {:.4} to {:.4}", one.0, one.1);
            assert!(hi / lo - 1.0 < 2e-3, "{what}: {lo} to {hi}");
        }
    }
}
