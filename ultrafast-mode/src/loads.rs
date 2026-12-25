// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! What the fluid does to the tank (THEORY.md 18; cuda/loads.h): the list of
//! the walls' faces, `tankLoads.csv` and `tankPressures.csv`, and what a run
//! says of them at its end.

use std::io::Write;
use std::path::Path;

use crate::abi::{Face, Level, Point};
use crate::case::{Case, Side};
use crate::tank::Shape;
use crate::{fail, Error, Result};

/// `vof.loads`.
#[derive(Debug, Clone, PartialEq)]
pub struct Loads {
    /// The point the moments are about, m, in the tank's axes.
    pub about: [f64; 3],
    /// The walls with columns of their own; `None`: all.
    pub patches: Option<Vec<String>>,
}

/// One of `vof.pressurePoints`.
#[derive(Debug, Clone, PartialEq)]
pub struct Probe {
    pub name: String,
    pub position: [f64; 3],
}

/// Values of a row before those of the patches; `loadRow` writes them: t, dt,
/// the kick, the gas's pressure, the pose, g_eff, the angular velocity and
/// its rate, then what `loadFluid` adds up.
const HEAD: usize = FLUID + 11;
const FLUID: usize = 19;
/// Faces of a block of `loadFaces`.
const BLOCK: usize = 256;

/// The names of the walls: the sides of the box, or "tank"; then the plates.
pub fn names(case: &Case) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if round(case) {
        out.push("tank".into());
    } else {
        for s in (0..6).filter(|s| case.sides[*s] == Side::Wall) {
            if !out.contains(&case.side_names[s]) {
                out.push(case.side_names[s].clone());
            }
        }
    }
    out.extend((0..case.tank.as_ref().map_or(0, |t| t.plates.len())).map(|i| format!("baffle{i}")));
    out
}

fn round(case: &Case) -> bool {
    case.tank.as_ref().is_some_and(|t| matches!(t.shape, Shape::Round { .. }))
}

/// A tank that is not its box, as the device has it: the openings, the cells'
/// shares, and of every face a plate closes the cell above it, the axis, the
/// share and the plate.
pub struct Openings<'a> {
    pub open: &'a [Vec<f32>; 3],
    pub cap: &'a [f32],
    pub plated: &'a [(usize, usize, f64, usize)],
    /// Of every cell its place among those of the wall, or below 0; the first
    /// `cuts` are those a slanted wall cuts.
    pub slot: &'a [i32],
    pub cuts: i32,
}

/// The walls' faces for the device, and what the host needs to read its rows.
pub struct Map {
    pub faces: Vec<Face>,
    /// The first block of every patch, and the number of blocks.
    pub first: Vec<i32>,
    pub points: Vec<Point>,
    pub names: Vec<String>,
    /// Is the last patch the open sides?
    pub open: bool,
    /// Of every patch the integral of the normal, m2, and of r x normal, m3:
    /// what a pressure of 1 Pa everywhere does.
    level: Vec<[f64; 6]>,
}

impl Map {
    /// `n` cells of the device, `pad` of them before the case's.
    pub fn new(case: &Case, l: &Level, n: [usize; 3], pad: [usize; 3], mid: [f64; 3], shaped: Option<Openings>) -> Result<Self> {
        let (h, dims) = (case.spacing(), if case.two_d() { 2 } else { 3 });
        let s = l.s.map(|v| v as usize);
        let names = names(case);
        let walls = names.len() - case.tank.as_ref().map_or(0, |t| t.plates.len());
        let mut of: Vec<Vec<Face>> = vec![Vec::new(); names.len() + 1];
        let side = |c: usize, high: bool, d: usize, share: f64, open: bool| {
            let mut n = [0.0; 3];
            n[d] = if high { 1.0 } else { -1.0 };
            let (lo, hi) = if high { (0.0, -share) } else { (-share, 0.0) };
            Face { id: c as i32, d: d as i16, open: i16::from(open), lo: lo as f32, hi: hi as f32, cap: 0.0, n }
        };
        for q in 0..2 * dims {
            let (d, high) = (q / 2, q % 2 == 1);
            let open = matches!(case.sides[q], Side::Open(_));
            if !open && (case.sides[q] != Side::Wall || round(case)) {
                continue;
            }
            let p = if open { names.len() } else { names.iter().position(|n| *n == case.side_names[q]).expect("a wall has a name") };
            let (e, f) = ((d + 1) % 3, (d + 2) % 3);
            for b in 0..case.cells[f] {
                for a in 0..case.cells[e] {
                    let mut at = [0; 3];
                    (at[d], at[e], at[f]) = (if high { case.cells[d] - 1 } else { 0 }, a, b);
                    let c: usize = (0..3).map(|d| (at[d] + pad[d]) * s[d]).sum();
                    let share = if open { shaped.as_ref().map_or(1.0, |t| f64::from(t.open[d][c + if high { s[d] } else { 0 }])) } else { 1.0 };
                    if share > 0.0 {
                        of[p].push(side(c, high, d, share, open));
                    }
                }
            }
        }
        if let Some(t) = &shaped {
            let full = t.cap.len();
            let mut shut: [Vec<f64>; 3] = std::array::from_fn(|_| if round(case) { vec![0.0; full] } else { Vec::new() });
            for (c, d, share, plate) in t.plated {
                of[walls + plate].extend([side(c - s[*d], true, *d, *share, false), side(*c, false, *d, *share, false)]);
                if round(case) {
                    shut[*d][*c] += share;
                }
            }
            let cut = |c: usize| (0..t.cuts).contains(&t.slot[c]) || t.cap[c] > 0.0 && t.cap[c] != 1.0;
            for c in (0..full).filter(|c| round(case) && t.cap[*c] > 0.0) {
                let of_wall = |d: usize, c: usize| f64::from(t.open[d][c]) + shut[d][c];
                let sides: Vec<[f64; 2]> = (0..dims).map(|d| [of_wall(d, c), of_wall(d, c + s[d])]).collect();
                let normal: [f64; 3] = std::array::from_fn(|d| sides.get(d).map_or(0.0, |[lo, hi]| (lo - hi) / h[d]));
                let size = normal.iter().map(|v| v * v).sum::<f64>().sqrt();
                for (d, [lo, hi]) in sides.iter().enumerate() {
                    let cap = f64::from(t.cap[c]);
                    // A cell that is not whole, and one beside it, has a face whose liquid that one
                    // sees in its own way: what the weight and the two faces then
                    // differ by is the wall's too.
                    let beside = cut(c) || cut(c - s[d]) || cut(c + s[d]);
                    if beside || (lo - hi).abs() > 1e-7 || (cap - 0.5 * (lo + hi)).abs() > 1e-7 {
                        let n = normal.map(|v| if size > 1e-9 { (v / size) as f32 } else { 0.0 });
                        of[0].push(Face { id: c as i32, d: d as i16, open: 0, lo: *lo as f32, hi: *hi as f32, cap: cap as f32, n });
                    }
                }
            }
        }
        let open = !of[names.len()].is_empty();
        if !open {
            of.pop();
        }
        let volume: f64 = h.iter().product();
        let place = |id: i32| -> [f64; 3] {
            let c = id as usize;
            let at = [c % s[1], c % s[2] / s[1], c / s[2]];
            std::array::from_fn(|d| (at[d] as f64 + 0.5 - 0.5 * n[d] as f64) * h[d])
        };
        let level = of
            .iter()
            .map(|list| {
                list.iter().fold([0.0; 6], |mut v, f| {
                    let (d, x) = (f.d as usize, place(f.id));
                    let (e, o) = ((d + 1) % 3, (d + 2) % 3);
                    let a = (f64::from(f.lo) - f64::from(f.hi)) * volume / h[d];
                    v[d] += a;
                    v[3 + e] += a * x[o];
                    v[3 + o] -= a * x[e];
                    v
                })
            })
            .collect();
        let points = case.probes.iter().enumerate().map(|(i, p)| point(i, p, case, &of[..names.len()], place, mid)).collect::<Result<_>>()?;
        let (mut faces, mut first) = (Vec::new(), vec![0]);
        for list in of {
            faces.extend(list);
            faces.resize(faces.len().next_multiple_of(BLOCK), Face { id: -1, d: 0, open: 0, lo: 0.0, hi: 0.0, cap: 0.0, n: [0.0; 3] });
            first.push((faces.len() / BLOCK) as i32);
        }
        Ok(Self { faces, first, points, names, open, level })
    }

    pub fn patches(&self) -> usize {
        self.first.len() - 1
    }
    /// Values of a step's row.
    pub fn len(&self) -> usize {
        HEAD + 12 * self.patches() + self.points.len()
    }
    pub fn is_empty(&self) -> bool {
        self.faces.is_empty()
    }
}

/// The wall's face nearest to a stated point. At a plate the side the point is
/// on, and on a flat wall the place across from it.
fn point(i: usize, p: &Probe, case: &Case, of: &[Vec<Face>], place: impl Fn(i32) -> [f64; 3], mid: [f64; 3]) -> Result<Point> {
    let (h, dims) = (case.spacing(), if case.two_d() { 2 } else { 3 });
    let x: [f64; 3] = std::array::from_fn(|d| if d < dims { p.position[d] - mid[d] } else { 0.0 });
    let mut best: Option<(f64, f64, &Face)> = None;
    for f in of.iter().flatten() {
        let c = place(f.id);
        let out = |d: usize| ((x[d] - c[d]).abs() - 0.5 * h[d]).max(0.0);
        let cell = (0..dims).map(|d| out(d).powi(2)).sum::<f64>().sqrt();
        let to = if f.cap > 0.0 {
            cell
        } else {
            let d = f.d as usize;
            let face = c[d] + if f.hi < 0.0 { 0.5 } else { -0.5 } * h[d];
            (0..dims).map(|e| if e == d { x[d] - face } else { out(e) }.powi(2)).sum::<f64>().sqrt()
        };
        let far = to + 1e-3 * cell;
        if best.is_none_or(|b| far < b.0 - 1e-9 * h[0]) {
            best = Some((far, to, f));
        }
    }
    let most = h[..dims].iter().fold(0.0f64, |m, v| m.max(*v));
    match best {
        Some((_, to, f)) if to <= most * (1.0 + 1e-6) => {
            let mut x = x;
            if f.cap == 0.0 {
                let d = f.d as usize;
                x[d] = place(f.id)[d] + if f.hi < 0.0 { 0.5 } else { -0.5 } * h[d];
            }
            Ok(Point { id: f.id, x: x.map(|v| v as f32), n: f.n })
        }
        Some((_, to, _)) => fail(format!("vof.pressurePoints[{i}].position: {:?} is {to:.4} m from the nearest wall, more than a cell; the pressure is given at the walls", p.position)),
        None => fail("vof.pressurePoints: the tank has no wall"),
    }
}

/// A step's loads, SI. Forces and moments are the fluid's on the walls.
#[derive(Debug, Clone, Default)]
pub struct Row {
    /// The start of the step: the pressure is that of this moment's surface.
    pub t: f64,
    pub dt: f64,
    /// The time over which the pressure changed the velocity, s.
    pub kick: f64,
    /// Force and moment, pressure and friction together, then friction's alone.
    pub all: [f64; 12],
    /// The force along the axes of the ground.
    pub inertial: [f64; 3],
    /// The force that the fluid's momentum and weight ask for (THEORY.md 18.4).
    pub balance: [f64; 3],
    pub each: Vec<[f64; 12]>,
    /// Pa, against the gas's.
    pub points: Vec<f64>,
    /// The gas's own pressure in a closed tank, Pa.
    pub gas: Option<f64>,
}

/// Reads the device's rows one after the other: the momentum's change needs
/// the one before.
pub struct Reader {
    momentum: Option<[f64; 3]>,
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|d| a[(d + 1) % 3] * b[(d + 2) % 3] - a[(d + 2) % 3] * b[(d + 1) % 3])
}
fn size(v: [f64; 3]) -> f64 {
    v.iter().map(|v| v * v).sum::<f64>().sqrt()
}
fn three(v: &[f64]) -> [f64; 3] {
    [v[0], v[1], v[2]]
}

/// From the tank's axes to the ground's: Rz Ry Rx (THEORY.md 1).
fn to_ground(pose: [f64; 3], f: [f64; 3]) -> [f64; 3] {
    let [(sa, ca), (sb, cb), (sc, cc)] = pose.map(f64::sin_cos);
    let (x, y, z) = (f[0], ca * f[1] - sa * f[2], sa * f[1] + ca * f[2]);
    let (x, z) = (cb * x + sb * z, cb * z - sb * x);
    [cc * x - sc * y, sc * x + cc * y, z]
}

impl Reader {
    pub fn new(case: &Case) -> Self {
        // A stated velocity is not yet one that the walls allow: nothing is
        // known of the momentum before the first projection.
        Self { momentum: (case.velocity == [0.0; 3]).then_some([0.0; 3]) }
    }

    pub fn row(&mut self, case: &Case, map: &Map, mid: [f64; 3], v: &[f64]) -> Row {
        let cell: f64 = case.spacing().iter().product();
        let sums = &v[FLUID..HEAD];
        let patch = |p: usize| -> [f64; 12] { v[HEAD + 12 * p..HEAD + 12 * p + 12].try_into().expect("twelve values") };
        // Against the gas: its mean, or what an open side has outside; without
        // either the mean of all.
        let last = map.patches() - 1;
        let gas = if map.open {
            let o = patch(last);
            o[6] / o[7]
        } else if sums[7] > 0.0 {
            sums[8] / sums[7]
        } else {
            sums[10] / sums[9]
        };
        let about = case.loads.as_ref().map_or(mid, |l| l.about);
        let arm: [f64; 3] = std::array::from_fn(|d| about[d] - mid[d]);
        let mut each: Vec<[f64; 12]> = (0..map.patches())
            .map(|p| {
                let mut q = patch(p);
                (0..6).for_each(|m| q[m] -= gas * map.level[p][m]);
                if map.open && p == last {
                    return q;
                }
                (0..6).for_each(|m| q[m] += q[6 + m]);
                for part in [0, 6] {
                    let turn = cross(arm, three(&q[part..]));
                    (0..3).for_each(|d| q[part + 3 + d] -= turn[d]);
                }
                q
            })
            .collect();
        let through = if map.open { three(&each.pop().expect("the open sides")) } else { [0.0; 3] };
        let mut all = [0.0; 12];
        each.iter().for_each(|q| all.iter_mut().zip(q).for_each(|(a, b)| *a += b));
        // THEORY.md 18.4
        let (mass, momentum, kick) = (sums[0] * cell, three(&sums[4..]).map(|m| m * cell), v[2]);
        let from: [f64; 3] = std::array::from_fn(|d| sums[1 + d] * cell - mass * case.motion.as_ref().map_or(0.0, |m| m.centre[d] - mid[d]));
        let (geff, om, omd) = (three(&v[10..]), three(&v[13..]), three(&v[16..]));
        let (spun, turned) = (cross(om, cross(om, from)), cross(omd, from));
        let before = self.momentum.replace(momentum);
        let mean: [f64; 3] = std::array::from_fn(|d| before.map_or(momentum[d], |b| 0.5 * (b[d] + momentum[d])));
        let aside = cross(om, mean);
        let mut balance: [f64; 3] = std::array::from_fn(|d| {
            let gained = before.map_or(f64::NAN, |b| (momentum[d] - b[d]) / kick);
            mass * geff[d] - turned[d] - spun[d] - 2.0 * aside[d] - gained - through[d]
        });
        if case.two_d() {
            balance[2] = 0.0;
        }
        let points = v[HEAD + 12 * map.patches()..].iter().map(|p| p - gas).collect();
        Row { t: v[0], dt: v[1], kick, all, inertial: to_ground(three(&v[7..]), three(&all)), balance, each, points, gas: case.gas.is_some().then_some(v[3]) }
    }
}

/// A name as a part of a column's: letters and digits as they are. Two that
/// come out alike get their number.
fn columns_of(names: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for n in names {
        let plain: String = n.chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect();
        out.push(if out.contains(&plain) { format!("{plain}_{}", out.len()) } else { plain });
    }
    out
}

const TWELVE: [&str; 12] = ["Fx", "Fy", "Fz", "Mx", "My", "Mz", "frictionFx", "frictionFy", "frictionFz", "frictionMx", "frictionMy", "frictionMz"];

/// A force or a pressure and when it was.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Peak {
    pub value: f64,
    pub t: f64,
}

/// What a series of pressures at a point had.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Peaks {
    pub largest: Peak,
    /// A peak is the largest value between two times at which the pressure
    /// rises through its own mean over the run.
    pub count: usize,
    /// The mean of the highest tenth of them, one at least.
    pub tenth: f64,
    /// Steps in a row above half of the largest, and the time they took, s.
    pub steps: usize,
    pub lasts: f64,
}

/// `series`: the time, the step's length and the pressure.
pub fn peaks(series: &[(f64, f64, f64)]) -> Peaks {
    let Some(top) = (0..series.len()).max_by(|a, b| series[*a].2.total_cmp(&series[*b].2).then(b.cmp(a))) else { return Peaks::default() };
    let all: f64 = series.iter().map(|s| s.1).sum();
    let mean = series.iter().map(|s| s.1 * s.2).sum::<f64>() / all;
    let mut found: Vec<f64> = Vec::new();
    let mut under = true;
    for (_, _, p) in series {
        if *p > mean {
            if under { found.push(*p) }
            let last = found.last_mut().expect("just begun");
            *last = last.max(*p);
        }
        under = *p <= mean;
    }
    let count = found.len();
    found.sort_by(|a, b| b.total_cmp(a));
    let best = &found[..count.div_ceil(10)];
    let half = 0.5 * series[top].2;
    let near = |m: &usize| series[*m].2 > half;
    let (from, to) = ((0..=top).rev().take_while(near).count(), (top + 1..series.len()).take_while(near).count());
    let span = top + 1 - from.max(1)..top + 1 + to;
    Peaks {
        largest: Peak { value: series[top].2, t: series[top].0 },
        count,
        tenth: if best.is_empty() { series[top].2 } else { best.iter().sum::<f64>() / best.len() as f64 },
        steps: span.len(),
        lasts: series[span].iter().map(|s| s.1).sum(),
    }
}

/// How far the force of the walls is from what the fluid's momentum and weight
/// ask for: both as means over a window, their difference over the mean size
/// of the force in the whole run.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Balance {
    pub worst: Peak,
    pub window: f64,
    /// Over the whole run as one window.
    pub all: f64,
}

pub fn balance(rows: &[(f64, f64, [f64; 3], [f64; 3])], window: f64) -> Balance {
    let rows: Vec<_> = rows.iter().filter(|r| r.3[0].is_finite()).collect();
    let time: f64 = rows.iter().map(|r| r.1).sum();
    let scale = rows.iter().map(|r| r.1 * size(r.2)).sum::<f64>();
    if rows.is_empty() || scale <= 0.0 {
        return Balance { window, ..Balance::default() };
    }
    let scale = scale / time;
    let (mut b, mut sum, mut whole, mut held) = (Balance { window, ..Balance::default() }, [0.0; 3], [0.0; 3], 0.0);
    for r in &rows {
        for d in 0..3 {
            sum[d] += r.1 * (r.2[d] - r.3[d]);
            whole[d] += r.1 * (r.2[d] - r.3[d]);
        }
        held += r.1;
        if held >= window * (1.0 - 1e-9) {
            let e = size(sum) / held / scale;
            if e > b.worst.value {
                b.worst = Peak { value: e, t: r.0 };
            }
            (sum, held) = ([0.0; 3], 0.0);
        }
    }
    b.all = size(whole) / time / scale;
    b
}

type File = std::io::BufWriter<std::fs::File>;

/// The two files of a run, and its summary.
pub struct Record {
    forces: Option<File>,
    pressures: Option<File>,
    /// Which patches have columns.
    shown: Vec<usize>,
    names: Vec<String>,
    has: [bool; 2],
    force: Peak,
    moment: Peak,
    series: Vec<Vec<(f64, f64, f64)>>,
    rows: Vec<(f64, f64, [f64; 3], [f64; 3])>,
}

impl Record {
    /// `dir`: where the files go; `None` writes none.
    pub fn create(dir: Option<&Path>, case: &Case, map: &Map) -> Result<Self> {
        let open = |name: &str, head: String| -> Result<Option<File>> {
            let Some(dir) = dir else { return Ok(None) };
            let p = dir.join(name);
            let mut w = std::io::BufWriter::new(std::fs::File::create(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?);
            writeln!(w, "{head}").map_err(|e| Error(e.to_string()))?;
            Ok(Some(w))
        };
        let shown: Vec<usize> = (0..map.names.len())
            .filter(|p| case.loads.as_ref().and_then(|l| l.patches.as_ref()).is_none_or(|l| l.contains(&map.names[*p])))
            .collect();
        let called = columns_of(&map.names);
        let forces = if case.loads.is_some() {
            let mut head = format!("t,{},groundFx,groundFy,groundFz,balanceFx,balanceFy,balanceFz", TWELVE.join(","));
            if case.gas.is_some() {
                head += ",gasPressureLeftOut";
            }
            for p in &shown {
                TWELVE.iter().for_each(|c| head += &format!(",{c}_{}", called[*p]));
            }
            open("tankLoads.csv", head)?
        } else {
            None
        };
        let pressures = if case.probes.is_empty() {
            None
        } else {
            let names = case.probes.iter().map(|p| p.name.clone()).collect::<Vec<_>>();
            let mut head = "t,dt".to_string();
            names.iter().for_each(|n| head += &format!(",pGauge_{n}"));
            if case.gas.is_some() {
                names.iter().for_each(|n| head += &format!(",pAbsolute_{n}"));
            }
            open("tankPressures.csv", head)?
        };
        Ok(Self {
            forces, pressures, shown, names: called, has: [case.loads.is_some(), !case.probes.is_empty()],
            force: Peak::default(), moment: Peak::default(), series: vec![Vec::new(); case.probes.len()], rows: Vec::new(),
        })
    }

    pub fn row(&mut self, r: &Row) -> Result<()> {
        let say = |w: &mut Option<File>, values: Vec<f64>| -> Result<()> {
            let Some(w) = w else { return Ok(()) };
            // not known before the first step: empty, as elsewhere
            let more: String = values.iter().map(|v| if v.is_nan() { ",".into() } else { format!(",{v:e}") }).collect();
            writeln!(w, "{}{more}", r.t).map_err(|e| Error(e.to_string()))
        };
        if self.has[0] {
            let each = self.shown.iter().flat_map(|p| r.each[*p]);
            say(&mut self.forces, r.all.into_iter().chain(r.inertial).chain(r.balance).chain(r.gas).chain(each).collect())?;
            for (most, v) in [(&mut self.force, three(&r.all)), (&mut self.moment, three(&r.all[3..]))] {
                if size(v) > most.value {
                    *most = Peak { value: size(v), t: r.t };
                }
            }
            self.rows.push((r.t, r.kick, three(&r.all), r.balance));
        }
        if self.has[1] {
            let own = r.gas.iter().flat_map(|g| r.points.iter().map(move |p| p + g));
            say(&mut self.pressures, [r.dt].into_iter().chain(r.points.iter().copied()).chain(own).collect())?;
            self.series.iter_mut().zip(&r.points).for_each(|(s, p)| s.push((r.t, r.dt, *p)));
        }
        Ok(())
    }

    /// The largest force and moment so far, and how the force balances over
    /// the natural period of `liquid` m3; `None` without `vof.loads`.
    pub fn most(&self, case: &Case, liquid: f64) -> Option<(Peak, Peak, Balance)> {
        let w = case.still(liquid).0;
        let window = if w > 0.0 { 2.0 * std::f64::consts::PI / w } else { f64::INFINITY };
        self.has[0].then(|| (self.force, self.moment, balance(&self.rows, window)))
    }

    /// Closes the files; the lines that a run ends with.
    pub fn finish(mut self, case: &Case, liquid: f64) -> Result<Vec<String>> {
        for w in [&mut self.forces, &mut self.pressures].into_iter().flatten() {
            w.flush().map_err(|e| Error(e.to_string()))?;
        }
        let mut out = Vec::new();
        if let Some((f, m, b)) = self.most(case, liquid) {
            out.push(format!("loads: largest force {:.4e} N at {:.4} s; largest moment {:.4e} N m at {:.4} s; by gauge pressure, against the gas's", f.value, f.t, m.value, m.t));
            let window = if b.window.is_finite() && b.worst.t > 0.0 {
                format!("{:.2e} at most over a natural period of {:.4} s, the one that ends at {:.4} s; ", b.worst.value, b.window, b.worst.t)
            } else {
                String::new()
            };
            out.push(format!("forceBalance: {window}{:.2e} over the run; the walls' force against the fluid's weight, the frame's forces and the change of its momentum", b.all));
        }
        for (s, p) in self.series.iter().zip(&case.probes) {
            let q = peaks(s);
            out.push(format!(
                "pressure {}: largest {:.4e} Pa at {:.4} s, above half of it for {} step(s), {:.2e} s; {} peak(s), the highest tenth {:.4e} Pa in the mean",
                p.name, q.largest.value, q.largest.t, q.steps, q.lasts, q.count, q.tenth
            ));
        }
        Ok(out)
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }
}
