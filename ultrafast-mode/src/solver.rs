// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The run: the device's memory, the list of kernels of a step, and the loop
//! that queues batches of steps without waiting for the one that runs.

use std::cell::RefCell;
use std::sync::Arc;
use std::time::Instant;

use crate::abi::*;
use crate::case::{Case, Side, Thermal};
use crate::device::{self, Device};
use crate::gpu::{Buf, Event, Gpu, Pinned};
use crate::loads::{Map, Openings};
use crate::motion::Path6;
use crate::tank::{Tank, WallCell};
use crate::program::{walk, Arg, Graph, Kernel, Op};
use crate::{fail, Error, Result};
use crate::wall::{self, Patch};

/// Rows the ring holds, so the most steps of one batch.
const RING: usize = 64;
/// Wall time a batch is aimed at, s.
const BATCH_S: f64 = 0.2;
const BLOCK: [u32; 3] = [32, 8, 1];
/// Of the kernels over the wall's list.
const LIST: [u32; 3] = [128, 1, 1];
/// The grid of a kernel over a list.
fn over(cells: i32) -> [u32; 3] {
    [(cells as u32).div_ceil(LIST[0]).max(1), 1, 1]
}
/// From this size down the V-cycle runs inside one kernel.
const TAIL_CELLS: usize = 4096;

#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Largest Courant number, sum over the directions, of a flow step.
    pub max_co: f64,
    /// The pressure's residual over the right-hand side's.
    pub tol_rel: f64,
    /// Or: the root mean square of dt div u.
    pub tol_abs: f64,
    pub it_max: i32,
    pub graph: bool,
    /// Longest step, s.
    pub max_dt: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self { max_co: 2.0, tol_rel: 1e-5, tol_abs: 5e-6, it_max: 60, graph: true, max_dt: 1e30 }
    }
}

/// What the run did, from the device's own counters.
#[derive(Debug, Clone, Copy, Default)]
pub struct Totals {
    pub steps: i64,
    pub iterations: i64,
    pub most_iterations: i32,
    pub most_pairs: i32,
    /// Steps whose pressure stalled, stopped at the iteration limit, or left
    /// more than twice the tolerance in the velocity.
    pub unconverged: i32,
    pub batches: u64,
    /// `-noGraph` alone counts them one by one.
    pub launches: u64,
}

/// What takes the rows of a run, and beside each that of its loads.
pub type Sink<'a> = &'a mut dyn FnMut(&Row, &[f64]) -> Result<()>;

struct Slot {
    ctl: Pinned<Ctl>,
    rows: Pinned<Row>,
    loads: Pinned<f64>,
    done: Event,
}

pub struct Solver {
    pub case: Case,
    pub g: Globals,
    ops: Vec<Op>,
    first_row: Vec<Op>,
    graph: Option<Graph>,
    slots: [Slot; 2],
    pub totals: Totals,
    /// Parts of the tank that no opening joins.
    pub rooms: usize,
    /// With `vof.loads` or `vof.pressurePoints`: what its rows hold.
    pub loads: Option<Arc<Map>>,
    parts: i32,
    batch: i32,
    /// Closed cells the device has before the case's mesh, along each axis.
    pad: [usize; 3],
    // Freed in this order: memory before the context's last holder.
    floats: Buf<f32>,
    _bytes: Buf<u8>,
    _doubles: Buf<f64>,
    _longs: Buf<i64>,
    _shorts: Buf<u16>,
    _slots: Buf<i32>,
    _walls: Buf<Wall>,
    _near: Buf<i32>,
    skins: Buf<Skin>,
    _skin_cells: Buf<i32>,
    _gains: Buf<i64>,
    _boil: Buf<f32>,
    _steam: Buf<Steam>,
    _faces: Buf<Face>,
    _points: Buf<Point>,
    _first: Buf<i32>,
    _load_sums: Buf<f64>,
    load_ring: Buf<f64>,
    awake: Buf<i32>,
    ctl: Buf<Ctl>,
    _ring: Buf<Row>,
    pub gpu: Gpu,
}

fn up(n: usize, m: usize) -> usize {
    n.div_ceil(m) * m
}

/// The levels: a direction is made coarser only while its coupling is not far
/// below the strongest, so flat cells become cubes first (THEORY.md 5.2).
fn levels(n: [usize; 3], w: [f64; 3], three: bool) -> Vec<Level> {
    let mut out = Vec::new();
    let (mut n, mut s) = (n, w);
    loop {
        let mut l = Level::zeroed();
        let (sx, sy) = (up(n[0] + 1, 32), n[1] + 1);
        l.n = n.map(|v| v as i32);
        l.s = [1, sx as i32, (sx * sy) as i32];
        l.cells = (n[0] * n[1] * n[2]) as i32;
        if n.iter().all(|v| *v <= 2) || out.len() + 1 == MAX_LEVELS {
            out.push(l);
            return out;
        }
        let most = (0..3).filter(|d| n[*d] > 1).fold(0.0f64, |m, d| m.max(s[d]));
        for d in 0..3 {
            l.co[d] = i32::from(n[d] > 1 && s[d] > 0.3 * most && (three || d < 2));
            let v = l.n[d];
            // pairs from both ends; an odd count leaves one or three in the middle
            (l.mid[d], l.sh[d]) = match v % 4 {
                1 => ((v - 1) / 4, -1),
                3 => ((v - 3) / 4, 1),
                _ => (0, 0),
            };
        }
        out.push(l);
        let co = l.co;
        for d in 0..3 {
            if co[d] == 1 {
                n[d] = if n[d] % 4 == 3 { n[d] / 2 } else { n[d].div_ceil(2) };
                s[d] *= 0.5;
            }
            for (o, joined) in co.iter().enumerate() {
                if o != d && *joined == 1 {
                    s[d] *= 2.0;
                }
            }
        }
    }
}

/// Code of `slot` for a whole cell, as in cuda/common.h.
const WHOLE: i32 = -8;

/// The openings of a tank that is not its box, as the device has them.
struct Shaped {
    open: [Vec<f32>; 3],
    cap: Vec<f32>,
    slot: Vec<i32>,
    /// `Open::plated` on the device's mesh.
    plated: Vec<(usize, usize, f64, usize)>,
    walls: Vec<Wall>,
    cuts: i32,
    opens: i32,
    second: i32,
    rim: Vec<i32>,
    near: Vec<i32>,
    nears: [i32; 5],
    counted: f64,
}

impl Shaped {
    /// How many parts of the tank no opening joins, with liquid in them or not;
    /// and how many of them have no open side.
    fn rooms(&self, l: &Level, sides: &[Side; 6]) -> [usize; 2] {
        let mut seen: Vec<bool> = self.cap.iter().map(|c| *c <= 0.0).collect();
        let shares = |c: usize| self.cap.get(c).is_some_and(|v| *v > 0.0);
        let (mut rooms, mut shut, mut next) = (0, 0, Vec::new());
        for from in 0..seen.len() {
            if std::mem::replace(&mut seen[from], true) {
                continue;
            }
            rooms += 1;
            let mut out = false;
            next.push(from);
            while let Some(c) = next.pop() {
                for d in 0..3 {
                    let s = l.s[d] as usize;
                    // through the low face of the cell, and of the one after it
                    for (side, (face, to)) in [(c, c.wrapping_sub(s)), (c + s, c + s)].into_iter().enumerate() {
                        let open = self.open[d].get(face).is_some_and(|v| *v > 0.0);
                        out |= open && !shares(to) && matches!(sides[2 * d + side], Side::Open(_));
                        if to < seen.len() && open && !std::mem::replace(&mut seen[to], true) {
                            next.push(to);
                        }
                    }
                }
            }
            shut += usize::from(!out);
        }
        [rooms, shut]
    }

    fn new(case: &Case, t: &Tank, (low, high, n): ([f64; 3], [f64; 3], [usize; 3]), l: &Level, full: usize) -> Self {
        let o = t.open(low, high, n, case.two_d(), true);
        let at = |i: usize, j: usize, k: usize| i + l.s[1] as usize * j + l.s[2] as usize * k;
        let wall: [bool; 6] = std::array::from_fn(|s| case.sides[s] == Side::Wall);
        let mut s = Self { open: std::array::from_fn(|_| vec![0.0; full]), cap: vec![0.0; full], slot: vec![-2; full], plated: Vec::new(), walls: Vec::new(), cuts: 0, opens: 0, second: 0, rim: Vec::new(), near: Vec::new(), nears: [0; 5], counted: 0.0 };
        let mut from = 0;
        for k in 0..=n[2] {
            for j in 0..=n[1] {
                for i in 0..=n[0] {
                    let (c, p) = (at(i, j, k), [i, j, k]);
                    if k < n[2] || !case.two_d() {
                        for d in 0..if case.two_d() { 2 } else { 3 } {
                            // a side that is a wall is closed
                            let shut = p[d] == 0 && wall[2 * d] || p[d] == n[d] && wall[2 * d + 1];
                            s.open[d][c] = if shut { 0.0 } else { o.face[d][from] as f32 };
                        }
                        if o.capacity[from] > 0.0 {
                            (s.cap[c], s.slot[c]) = (o.capacity[from] as f32, -1);
                            s.counted += 1.0;
                        }
                    }
                    from += 1;
                }
            }
        }
        let row = [n[0] + 1, (n[0] + 1) * (n[1] + 1)];
        s.plated = o.plated.iter().map(|(c, d, share, plate)| (at(c % row[0], c % row[1] / row[0], c / row[1]), *d, *share, *plate)).collect();
        // Those that a slanted wall cuts come first (Globals::cuts), and with them
        // those that lent volume: they hold less than their box as well.
        let mut cells = o.wall_cells(case.spacing(), wall);
        let less = |w: &WallCell| w.m != [0.0; 3] || w.layer == 0 && s.cap[at(w.at[0], w.at[1], w.at[2])] != 1.0;
        cells.sort_by_key(|w| (w.layer, !less(w)));
        s.cuts = cells.iter().filter(|w| less(w)).count() as i32;
        (s.opens, s.second) = (cells.iter().filter(|w| w.layer == 0).count() as i32, cells.iter().filter(|w| w.layer < 2).count() as i32);
        for w in cells {
            let id = at(w.at[0], w.at[1], w.at[2]);
            s.slot[id] = s.walls.len() as i32;
            let listed = 0;
            s.walls.push(Wall { listed, m: w.m.map(|v| v as f32), w: w.w as f32, area: w.area as f32, id: id as i32, layer: w.layer as i16, shut: w.shut as i16 });
        }
        for w in &mut s.walls {
            let (c, strides) = (w.id as usize, l.s.map(|v| v as usize));
            let at = [c % strides[1], c % strides[2] / strides[1], c / strides[2]];
            for m in 0..27 {
                let o = [m % 3, m / 3 % 3, m / 9];
                let q: usize = (0..3).map(|e| (at[e] + o[e]).saturating_sub(1).min(n[e] - 1) * strides[e]).sum();
                w.listed |= i32::from(s.slot[q] >= 0) << m;
            }
        }
        // Whole cells: which are next to one of the list, and which kernels
        // read a share other than 1 for them (WHOLE in cuda/common.h).
        let dims = if case.two_d() { 2 } else { 3 };
        let stride = l.s.map(|v| v as usize);
        let clear = |s: &Self, c: usize, p: [usize; 3], d: usize| {
            let one = |e: usize, q: usize| q >= full || s.open[e][q] == 1.0;
            let below = |e: usize| if p[e] > 0 { c - stride[e] } else { c };
            (0..dims).all(|e| one(e, c) && s.cap[below(e)] == 1.0) && (0..dims).all(|e| {
                if d < 3 {
                    // the sweep: is any face beside this one closed
                    return e == d || [-2i64, -1, 1, 2].iter().all(|o| {
                        let to = p[d] as i64 + o;
                        to < 0 || to >= n[d] as i64 || s.open[e][(c as i64 + o * stride[d] as i64) as usize] > 0.0
                    });
                }
                (0..dims).filter(|o| *o != e).all(|o| {
                    let (lo, hi) = (below(e), c + stride[o]);
                    one(o, lo) && one(o, lo + stride[o]) && one(o, hi)
                        && (p[o] == 0 || s.open[e][c - stride[o]] > 0.0) && (p[o] + 1 == n[o] || s.open[e][hi] > 0.0)
                })
            })
        };
        let whole: Vec<bool> = s.slot.iter().map(|v| *v == -1).collect();
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let (c, p) = (at(i, j, k), [i, j, k]);
                    if !whole[c] {
                        continue;
                    }
                    let bits: i32 = (0..4).map(|m| i32::from(!clear(&s, c, p, m)) << m).sum();
                    let r = |d: usize| p[d].saturating_sub(1)..=(p[d] + 1).min(n[d] - 1);
                    let rim = r(2).any(|k| r(1).any(|j| r(0).any(|i| !whole[at(i, j, k)])));
                    if rim {
                        s.rim.push(c as i32);
                    }
                    s.slot[c] = WHOLE - bits - if rim { 16 * s.rim.len() as i32 } else { 0 };
                }
            }
        }
        // For each of those kernels the cells it reads shares for: of the others
        // those that have an open face or are the upper side of a cell in the
        // tank; what it would write in the rest is 0 and stays so. With each the
        // closed faces beside its own (bitOf in cuda/uf.cu).
        let shut = |s: &Self, c: usize| {
            let mut bits = 0;
            for e in 0..3 {
                for d in (0..3).filter(|d| *d != e) {
                    for (b, o) in [-2, -1, 1, 2].into_iter().enumerate() {
                        let q = (c as i64 + o * l.s[d] as i64) as usize;
                        bits |= i32::from(q >= full || s.open[e][q] == 0.0) << (4 * (2 * e + usize::from(d != (e + 1) % 3)) + b);
                    }
                }
            }
            bits
        };
        for kernel in 0..4 {
            for c in 0..full {
                let reads = if s.slot[c] <= WHOLE {
                    (WHOLE - s.slot[c]) >> kernel & 1 == 1
                } else {
                    s.cap[c] > 0.0 || s.open.iter().any(|o| o[c] > 0.0) || stride.iter().any(|v| c >= *v && s.cap[c - v] > 0.0)
                };
                if reads {
                    let bits = shut(&s, c);
                    s.near.extend([c as i32, bits]);
                }
            }
            s.nears[kernel + 1] = s.near.len() as i32 / 2;
        }
        s
    }
}

/// The largest viscosity over density a face can meet, scanned over the
/// fractions round it.
fn worst_viscosity(rho: [f64; 2], mu: [f64; 2]) -> f64 {
    let at = |i: usize| i as f64 / 20.0;
    let m = |a: f64| mu[1] + (mu[0] - mu[1]) * a;
    let mut worst = 0.0f64;
    for p in 0..=20 {
        for n in p..=20 {
            let r = rho[1] + (rho[0] - rho[1]) * 0.5 * (at(p) + at(n));
            for q in [0.0, 1.0] {
                let edge = if m(at(p)).min(m(at(n))).min(m(q)) <= 0.0 { 0.0 } else { 4.0 / (1.0 / m(at(p)) + 1.0 / m(at(n)) + 2.0 / m(q)) };
                worst = worst.max(edge.max(0.5 * (m(at(p)) + m(at(n)))) / r);
            }
        }
    }
    worst
}

const FULL: &str = "vof.gasSpace: the tank is full; there is no gas to hold the pressure";

/// The density at which the gas of a closed tank starts: that of its pressure
/// and of the mean temperature of what the cells hold.
fn gas_density(case: &Case, shaped: Option<&Shaped>, l: &Level, pad: [usize; 3]) -> Result<Option<f64>> {
    let (Some(g), Some(q)) = (&case.gas, &case.heat) else { return Ok(None) };
    let (a, th, n) = (case.fractions(), &case.superheats()[1], case.cells);
    let (mut heat, mut room) = (0.0, 0.0);
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let c = i + n[0] * (j + n[1] * k);
                let cap = shaped.map_or(1.0, |s| s.cap[i + pad[0] + l.s[1] as usize * (j + pad[1]) + l.s[2] as usize * (k + pad[2])]);
                let v = f64::from((1.0 - a[c]) * cap);
                (heat, room) = (heat + v * f64::from(th[c]), room + v);
            }
        }
    }
    if room < 1.0 {
        return fail(FULL);
    }
    g.law.density(g.pressure, q.t_sat + heat / room).map(Some)
}

/// Boiling has the vapour go to a gas, and the liquid near saturation at its
/// depth (THEORY.md 17.5).
fn may_boil(case: &Case, shaped: Option<&Shaped>, l: &Level, pad: [usize; 3]) -> Result<()> {
    let Some(b) = case.heat.as_ref().and_then(|q| q.boiling.as_ref()) else { return Ok(()) };
    let (f, warm, h, n) = (case.fractions(), &case.superheats()[0], case.spacing(), case.cells);
    let at = |c: usize| [c % n[0], c / n[0] % n[1], c / n[0] / n[1]];
    let cap = |c: usize| {
        let [i, j, k] = at(c);
        shaped.map_or(1.0, |s| s.cap[i + pad[0] + l.s[1] as usize * (j + pad[1]) + l.s[2] as usize * (k + pad[2])])
    };
    let a: Vec<f32> = f.iter().enumerate().map(|(c, a)| a * cap(c)).collect();
    let gas: f64 = f.iter().enumerate().map(|(c, a)| f64::from((1.0 - a) * cap(c))).sum();
    if gas < 1.0 {
        return fail("vof.phaseChange.boiling: the tank is full; there is no gas for the vapour to go to");
    }
    let g = case.gravity.iter().map(|v| v * v).sum::<f64>().sqrt();
    let up = |c: usize| -> f64 { (0..3).map(|d| -case.gravity[d] / g * (case.min[d] + (at(c)[d] as f64 + 0.5) * h[d])).sum() };
    let wet = |c: &usize| a[*c] > 0.5;
    let top = (0..a.len()).filter(wet).map(up).fold(f64::NEG_INFINITY, f64::max);
    let most = (0..a.len()).filter(wet).map(|c| (f64::from(warm[c]) - b.t_sat(b.pressure + case.rho[0] * g * (top - up(c))), top - up(c))).fold((0.0, 0.0), |m, v| if v.0 > m.0 { v } else { m });
    if most.0 > b.bulk + 1e-3 {
        return fail(format!(
            "initial.T: {:.3} m below the surface there is liquid {:.3} K above saturation at its depth, more than vof.phaseChange.bulkSuperheat ({} K): \
             it would boil by itself, which is not solved",
            most.1, most.0, b.bulk
        ));
    }
    Ok(())
}

/// The device's mesh of a case and the shape of its tank on it, worked out on
/// the host.
struct Start {
    n: [usize; 3],
    pad: [usize; 3],
    low: [f64; 3],
    high: [f64; 3],
    w: [f64; 3],
    lev: Vec<Level>,
    /// Values of one padded field.
    full: usize,
    shaped: Option<Shaped>,
    rooms: usize,
    /// The density the gas of a closed tank starts at.
    gas: Option<f64>,
}

impl Start {
    /// Refuses what a run cannot start from.
    fn of(case: &Case) -> Result<Self> {
        let h = case.spacing();
        // Closed cells round every wall of a tank that is not its box: a side
        // is then a wall like any other (THEORY.md 12.2).
        let pads: [usize; 6] = std::array::from_fn(|s| if case.tank.is_some() && case.sides[s] == Side::Wall { 2 } else { 0 });
        let pad: [usize; 3] = std::array::from_fn(|d| pads[2 * d]);
        let n: [usize; 3] = std::array::from_fn(|d| pads[2 * d] + case.cells[d] + pads[2 * d + 1]);
        let low: [f64; 3] = std::array::from_fn(|d| case.min[d] - pads[2 * d] as f64 * h[d]);
        let high: [f64; 3] = std::array::from_fn(|d| case.max[d] + pads[2 * d + 1] as f64 * h[d]);
        let three = !case.two_d();
        let dims = if three { 3 } else { 2 };
        let hmin = h[..dims].iter().fold(f64::INFINITY, |m, v| m.min(*v));
        let mut w = [0.0f64; 3];
        for d in 0..dims {
            w[d] = (hmin / h[d]).powi(2);
        }
        let lev = levels(n, w, three);
        let full = field_size(&lev[0], three);
        // A tank that is not its box (THEORY.md 12).
        let shaped = case.tank.as_ref().map(|t| Shaped::new(case, t, (low, high, n), &lev[0], full));
        let [rooms, shut] = shaped.as_ref().map_or([1, 0], |t| t.rooms(&lev[0], &case.sides));
        if rooms > 1 && shut > 0 && case.gas.is_some() {
            return fail(format!(
                "vof.tank.baffles: part the closed tank into {rooms} rooms that share no opening, and vof.gasSpace is one gas at one pressure; \
                 a hole in the plate, of a cell or more, joins them"
            ));
        }
        if rooms > 1 && shut > 0 {
            return fail(format!(
                "vof.tank.baffles: part the tank into {rooms} rooms that share no opening, {shut} of them closed all round, and the pressure is \
                 solved as that of one room; a hole in the plate, of a cell or more, joins them"
            ));
        }
        let gas = gas_density(case, shaped.as_ref(), &lev[0], pad)?;
        may_boil(case, shaped.as_ref(), &lev[0], pad)?;
        Ok(Self { n, pad, low, high, w, lev, full, shaped, rooms, gas })
    }

    /// The faces and points of the walls that the loads need (THEORY.md 18).
    fn loads(&self, case: &Case) -> Result<Option<Map>> {
        if case.loads.is_none() && case.probes.is_empty() {
            return Ok(None);
        }
        let mid = std::array::from_fn(|d| 0.5 * (self.low[d] + self.high[d]));
        let shaped = self.shaped.as_ref().map(|t| Openings { open: &t.open, cap: &t.cap, plated: &t.plated, slot: &t.slot, cuts: t.cuts });
        Map::new(case, &self.lev[0], self.n, self.pad, mid, shaped).map(Some)
    }
}

fn field_size(l: &Level, three: bool) -> usize {
    l.s[2] as usize * if three { l.n[2] as usize + 1 } else { 1 }
}

/// What a run refuses as it starts, found without a card.
pub fn check(case: &Case) -> Result<()> {
    Start::of(case)?.loads(case).map(drop)
}

impl Solver {
    pub fn new(mut case: Case, o: Options) -> Result<Self> {
        let start = Start::of(&case)?;
        let loads = start.loads(&case)?;
        let Start { n, pad, low, high, w, mut lev, full, shaped, rooms, gas } = start;
        let gpu = Gpu::new(case.tank.is_some(), case.gas.is_some())?;
        let h = case.spacing();
        let three = !case.two_d();
        let dims = if three { 3 } else { 2 };
        let hmin = h[..dims].iter().fold(f64::INFINITY, |m, v| m.min(*v));
        let mut g = Globals::zeroed();

        // One pool for every f32 field, each on a 256-byte line.
        let mut used = 0usize;
        let mut take = |len: usize| {
            let at = used;
            used += up(len, 64);
            at as u64 * 4
        };
        for l in &mut lev {
            let z = field_size(l, three);
            for d in 0..dims {
                l.b[d] = take(z);
            }
            l.di = take(z);
            l.r = take(z);
            l.x = take(z);
            l.t = take(z);
        }
        for s in 0..2 {
            g.a[s] = take(full);
            for d in 0..dims {
                g.q[s][d] = take(full);
            }
        }
        for d in 0..dims {
            g.u[d] = take(full);
        }
        g.f = take(full);
        g.phi = take(full);
        g.p = take(full);
        g.pd = take(full);
        g.ap = take(full);
        // Phase change alone; `rate` is of integers as wide.
        let mut heat_fields = [0u64; 10];
        if case.heat.is_some() {
            heat_fields = std::array::from_fn(|_| take(full));
        }
        let space = shaped.as_ref().map_or(n.iter().product::<usize>() as f64, |t| t.cap.iter().map(|v| f64::from(*v)).sum());
        if let Some(rho) = gas {
            case.rho[1] = rho; // what the flow and the heat reckon with from here on
        }
        // A closed tank (THEORY.md 14).
        let gas_field = if case.gas.is_some() { take(full) } else { 0 };
        // The gas's layer has an age of its own there, and where waves mix the liquid's.
        let two_ages = case.gas.is_some() || case.heat.as_ref().is_some_and(|q| q.mixing);
        let gas_ages: [u64; 2] = if two_ages { std::array::from_fn(|_| take(full)) } else { [0; 2] };
        let load_field = if case.gas.is_some() && (case.loads.is_some() || !case.probes.is_empty()) { take(full) } else { 0 };
        let mut tank_fields = [0u64; 9];
        if let Some(t) = &shaped {
            tank_fields = std::array::from_fn(|i| take(if i < 6 { full } else { 4 * if i < 8 { t.walls.len() } else { t.rim.len() } }));
        }
        let floats = gpu.zeros::<f32>(used)?;
        let base = floats.at;
        for l in &mut lev {
            for p in l.b[..dims].iter_mut().chain([&mut l.di, &mut l.r, &mut l.x, &mut l.t]) {
                *p += base;
            }
        }
        for s in 0..2 {
            g.a[s] += base;
            g.q[s][..dims].iter_mut().for_each(|p| *p += base);
        }
        g.u[..dims].iter_mut().for_each(|p| *p += base);
        for p in [&mut g.f, &mut g.phi, &mut g.p, &mut g.pd, &mut g.ap] {
            *p += base;
        }
        let bytes = gpu.zeros::<u8>(full)?;
        g.c = bytes.at;
        let awake = gpu.zeros::<i32>(n[0].div_ceil(32) * n[1].div_ceil(8) * n[2])?;
        g.counted = n.iter().product::<usize>() as f64;
        let slots = gpu.zeros::<i32>(if shaped.is_some() { full } else { 0 })?;
        let near = gpu.zeros::<i32>(shaped.as_ref().map_or(0, |t| t.near.len() + t.rim.len() + t.walls.len()))?;
        let walls = gpu.zeros::<Wall>(shaped.as_ref().map_or(0, |t| t.walls.len()))?;
        if let Some(t) = &shaped {
            let [a, b, c, d, e, f, p, q, r] = tank_fields.map(|p| p + base);
            (g.open, g.cap, g.real, g.plane, g.rim_plane) = ([a, b, c], d, [e, f], [p, q], r);
            slots.write(&gpu, &t.slot)?;
            walls.write(&gpu, &t.walls)?;
            near.write(&gpu, &[&t.near[..], &t.rim].concat())?;
            (g.near, g.rim) = (near.at, near.at + 4 * t.near.len() as u64);
            g.busy = g.rim + 4 * t.rim.len() as u64;
            (g.nears, g.cuts, g.opens, g.second, g.rims) = (t.nears, t.cuts, t.opens, t.second, t.rim.len() as i32);
            (g.slot, g.wall, g.walls, g.counted) = (slots.at, walls.at, t.walls.len() as i32, t.counted);
        }
        // Walls with a history (THEORY.md 16).
        let skins_on = wall::with_history(&case);
        let patches = wall::patches(&case);
        let skins = match &shaped {
            Some(t) => wall::of_tank(&t.walls, &t.cap, &t.open, &lev[0], h, !three, &patches.0),
            None => wall::of_box(n, &lev[0], h, &patches),
        };
        let mut beside: Vec<i32> = skins.iter().flat_map(|s| [s.id, s.inner]).filter(|c| *c >= 0).collect();
        beside.sort_unstable();
        beside.dedup();
        let skin_list = gpu.zeros::<Skin>(skins.len())?;
        let skin_cells = gpu.zeros::<i32>(beside.len())?;
        let gains = gpu.zeros::<i64>(if skins_on { 2 * full } else { 0 })?;
        let (mut boil, mut steam) = (gpu.zeros::<f32>(0)?, gpu.zeros::<Steam>(0)?);
        if skins_on {
            skin_list.write(&gpu, &skins)?;
            skin_cells.write(&gpu, &beside)?;
            (g.skin, g.skin_cell, g.gain) = (skin_list.at, skin_cells.at, [gains.at, gains.at + 8 * full as u64]);
            (g.skins, g.skin_cells) = (skins.len() as i32, beside.len() as i32);
            patches.0.iter().enumerate().for_each(|(i, p): (usize, &Patch)| g.outside[i] = p.outside);
            let (m, q) = (wall::modes(), case.heat.as_ref().expect("a temperature"));
            (g.mode_rate, g.mode_share) = (m.rate.map(|v| v as f32), m.share.map(|v| v as f32));
            (g.mode_far, g.modes_rest) = (m.far.map(|v| v as f32), m.rest as f32);
            (g.kappa, g.cell_volume) = (q.kappa.map(|v| v as f32), h.iter().product::<f64>() as f32);
            if let Some(b) = &q.boiling {
                let nodes = b.nodes();
                (boil, steam) = (gpu.zeros::<f32>(nodes.len())?, gpu.zeros::<Steam>(skins.len())?);
                boil.write(&gpu, &nodes)?;
                (g.boil, g.steam) = (boil.at, steam.at);
                (g.boil_p0, g.boil_dp, g.boil_x0, g.boil_dx) = (b.p0 as f32, b.dp as f32, b.x0 as f32, b.dx as f32);
                (g.p_gas, g.bulk) = (b.pressure as f32, b.bulk as f32);
            }
        }
        // What the fluid does to the walls (THEORY.md 18).
        let blocks_of = n[0].div_ceil(32) * n[1].div_ceil(8) * n[2];
        let of = |len: &dyn Fn(&Map) -> usize| loads.as_ref().map_or(0, len);
        let load_faces = gpu.zeros::<Face>(of(&|m| m.faces.len()))?;
        let points = gpu.zeros::<Point>(of(&|m| m.points.len()))?;
        let first = gpu.zeros::<i32>(of(&|m| m.first.len()))?;
        let load_sums = gpu.zeros::<f64>(of(&|m| 11 * blocks_of + 12 * (m.faces.len() / 256 + m.patches())))?;
        let load_ring = gpu.zeros::<f64>(of(&|m| RING * m.len()))?;
        if let Some(m) = &loads {
            load_faces.write(&gpu, &m.faces)?;
            points.write(&gpu, &m.points)?;
            first.write(&gpu, &m.first)?;
            (g.load_face, g.load_point, g.load_first) = (load_faces.at, points.at, first.at);
            (g.load_part, g.load_ring) = (load_sums.at, load_ring.at);
            g.load_sum = g.load_part + 8 * (11 * blocks_of + 12 * (m.faces.len() / 256)) as u64;
            (g.load_faces, g.load_patches, g.load_points) = (m.faces.len() as i32, m.patches() as i32, m.points.len() as i32);
            (g.load_len, g.load_blocks) = (m.len() as i32, blocks_of as i32);
            g.load_phi = if case.gas.is_some() { base + load_field } else { g.phi };
            g.load_area = h.map(|v| (h.iter().product::<f64>() / v) as f32);
        }
        let shorts = gpu.zeros::<u16>(if case.heat.is_some() { full } else { 0 })?;

        let grid = |n: [usize; 3]| [n[0].div_ceil(32) as u32, n[1].div_ceil(8) as u32, n[2] as u32];
        let cells = grid(n);
        let parts = cells.iter().product::<u32>() as i32;
        let table = match case.motion.as_ref().map(|m| &m.path) {
            Some(Path6::Table { t, columns, .. }) => {
                let mut v = t.clone();
                columns.iter().for_each(|(y, m)| v.extend(y.iter().chain(m)));
                v
            }
            _ => Vec::new(),
        };
        let law: Vec<f64> = case.gas.iter().flat_map(|g| g.law.nodes()).collect();
        let doubles = gpu.zeros::<f64>(4 * parts as usize + table.len() + law.len())?;
        // the sums a block, the history's nine or phase change's fifteen, then
        // what is owed, and in a closed tank the vapour made
        let owed_at = up(15 * parts as usize, 32);
        let kept = if case.gas.is_some() { 3 } else { 2 };
        let longs = gpu.zeros::<i64>(if case.heat.is_some() { owed_at + kept * full } else { 10 * parts as usize })?;
        let ctl = gpu.zeros::<Ctl>(1)?;
        let ring = gpu.zeros::<Row>(RING)?;
        (g.part, g.ipart, g.ctl, g.ring) = (doubles.at, longs.at, ctl.at, ring.at);

        g.nlev = lev.len() as i32;
        g.l[..lev.len()].copy_from_slice(&lev);
        g.tail = (1..lev.len()).find(|v| lev[*v].cells as usize <= TAIL_CELLS).unwrap_or(lev.len() - 1) as i32;
        g.three = i32::from(three);
        g.it_max = o.it_max;
        for s in 0..6 {
            (g.side[s], g.pfix[s]) = match case.sides[s] {
                Side::Wall => (WALL, 0.0),
                Side::Open(p) => (OPEN, p as f32),
                Side::Empty => (NONE, 0.0),
            };
        }
        g.h = h.map(|v| v as f32);
        g.rh = h.map(|v| (1.0 / v) as f32);
        g.w = w.map(|v| v as f32);
        g.hmin = hmin as f32;
        (g.rho1, g.rho2) = (case.rho[0] as f32, case.rho[1] as f32);
        (g.mu1, g.mu2) = (case.mu[0] as f32, case.mu[1] as f32);
        g.grav = case.gravity;
        let mid: [f64; 3] = std::array::from_fn(|d| 0.5 * (low[d] + high[d]));
        g.mid = mid;
        g.xmid = mid.map(|v| v as f32);
        if let Some(m) = &case.motion {
            g.centre = m.centre;
            g.rc = std::array::from_fn(|d| (m.centre[d] - mid[d]) as f32);
        }
        g.max_co = o.max_co;
        // THEORY.md 6.2: omega dt at the shortest wave, at most half the
        // Courant number and at most 1.
        g.wave_h = (0.5 * o.max_co).min(1.0) * (hmin / std::f64::consts::PI).sqrt();
        let lap: f64 = h[..dims].iter().map(|v| 1.0 / (v * v)).sum();
        let nu = worst_viscosity(case.rho, case.mu);
        // A cut cell holds half the mean opening of its faces at least.
        let lap = if shaped.is_some() { 2.0 * lap } else { lap };
        g.visc_dt = if nu > 0.0 { 0.225 / (nu * lap) } else { 1e30 };
        g.sealed = i32::from(!g.side[..2 * dims].contains(&OPEN));
        if let Some(q) = &case.heat {
            g.heat = 1;
            let [a, b, c, d, e, f, i, j, k, l] = heat_fields.map(|p| p + base);
            (g.th, g.th0, g.tau, g.area, g.rate) = ([[a, b], [c, d]], e, [f, i], j, [k, l]);
            g.face = shorts.at;
            g.awake = awake.at;
            g.grid = [cells[0] as i32, cells[1] as i32];
            g.owed = [0, 1].map(|m| longs.at + 8 * (owed_at + m * full) as u64);
            let cap: [f64; 2] = std::array::from_fn(|p| case.rho[p] * q.cp[p]);
            let kd: [f64; 2] = std::array::from_fn(|p| q.kappa[p] / cap[p]);
            g.kd = kd.map(|v| v as f32);
            if q.renewal {
                g.renew = (0.08 * std::f64::consts::PI / (case.mu[0] / case.rho[0]).sqrt()) as f32;
            }
            g.vol = cap.map(|c| (c / (case.rho[0] * q.latent)) as f32);
            for (s, t) in q.sides.iter().enumerate() {
                (g.tbc[s], g.tval[s]) = match t {
                    // a wall with a history is solved by itself, once a step
                    _ if skins_on && case.sides[s] == Side::Wall => (0, [0.0; 2]),
                    Thermal::Behind(_) => (0, [0.0; 2]),
                    Thermal::Insulated => (0, [0.0; 2]),
                    Thermal::Held(t) => (1, [(t - q.t_sat) as f32; 2]),
                    Thermal::Flux(w) => (2, cap.map(|c| (w / c) as f32)),
                    Thermal::Inflow(t) => (3, [(t - q.t_sat) as f32; 2]),
                };
            }
            // conduction between cells is explicit: stable to 1/2, a side held
            // at a temperature counts twice
            g.visc_dt = g.visc_dt.min(0.25 / (kd[0].max(kd[1]) * lap));
            g.lap = lap;
            if two_ages {
                g.gas_age = gas_ages.map(|p| base + p);
            }
            if let Some(s) = &case.gas {
                g.law = doubles.at + 8 * (4 * parts as usize + table.len()) as u64;
                (g.law_p0, g.law_dp, g.law_drho, (g.p_low, g.p_high)) = (s.law.p0, s.law.dp, s.law.drho, s.law.range);
                (g.t_start, g.latent, g.rho_l, g.rho_g, g.cp_g, g.cv_g) = (q.t_sat, q.latent, case.rho[0], case.rho[1], q.cp[1], s.law.cv);
                g.space = space;
                g.p_vent = s.vent.unwrap_or(0.0);
                g.src = base + gas_field;
                g.made = longs.at + 8 * (owed_at + 2 * full) as u64;
            }
        }
        if let (Some(beta), Some(q)) = (case.expansion, &case.heat) {
            // The mean of each phase's cells at the start. The place of this zero
            // moves only the pressure, but for the surface, whose jump of density
            // it is a part of.
            let (a, th) = (case.fractions(), case.superheats());
            let mean = [0, 1].map(|ph| {
                let share = |c: usize| if ph == 0 { f64::from(a[c]) } else { 1.0 - f64::from(a[c]) };
                let (heat, room) = (0..a.len()).fold((0.0, 0.0), |(h, r), c| (h + share(c) * f64::from(th[ph][c]), r + share(c)));
                if room > 0.0 { heat / room } else { 0.0 }
            });
            g.level = mean.map(|m| m as f32);
            g.expand = [beta as f32, (1.0 / (q.t_sat + mean[1])) as f32];
        }
        if let (Some(t), Some(q)) = (&case.tank, &case.heat) {
            for s in 0..6 {
                if g.side[s] != OPEN {
                    g.tbc[s] = 0;
                }
            }
            (g.wbc, g.wval) = match t.wall {
                _ if skins_on => (0, [0.0; 2]),
                Thermal::Held(t) => (1, [(t - q.t_sat) as f32; 2]),
                Thermal::Flux(w) => (2, std::array::from_fn(|p| (w / (case.rho[p] * q.cp[p])) as f32)),
                _ => (0, [0.0; 2]),
            };
        }
        (g.pad, g.user) = (pad.map(|v| v as i32), case.cells.map(|v| v as i32));
        g.motion_dt = case.motion.as_ref().map_or(1e30, |m| m.step());
        g.dt_max = o.max_dt;
        (g.tol_rel, g.tol_abs) = (o.tol_rel, o.tol_abs);
        // Faster than sound in air no incompressible gas is worth a number.
        g.u_bound = 340.0;
        if let Some(m) = &case.motion {
            g.mot.table = doubles.at + 32 * parts as u64;
            match &m.path {
                Path6::Harmonics { ramp, dofs } => {
                    g.mot.kind = 1;
                    g.mot.ramp = *ramp;
                    for (a, list) in dofs.iter().enumerate() {
                        g.mot.count[a] = list.len() as i32;
                        for (k, x) in list.iter().enumerate() {
                            (g.mot.amp[a][k], g.mot.period[a][k], g.mot.phase[a][k]) = (x.amplitude, x.period, x.phase);
                        }
                    }
                }
                Path6::Table { t, .. } => (g.mot.kind, g.mot.rows) = (2, t.len() as i32),
            }
        }

        let k = |name, grid, block, args: &[Arg]| Kernel::new(&gpu, name, grid, block, args).map(Op::Run);
        let one = [1, 1, 1];
        let faces = grid([n[0] + 1, n[1] + 1, if three { n[2] + 1 } else { 1 }]);
        let on = |name, args: &[Arg]| k(name, cells, BLOCK, args);
        let onf = |name, args: &[Arg]| k(name, faces, BLOCK, args);
        let reduce = |what: i32| k("reduceParts", one, BLOCK, &[Arg::I(what), Arg::I(parts)]);
        let lgrid = |v: usize| grid(lev[v].n.map(|x| x as usize));
        let lfaces = |v: usize| {
            let m = lev[v].n.map(|x| x as usize);
            grid([m[0] + 1, m[1] + 1, if three { m[2] + 1 } else { 1 }])
        };

        let list = over(g.walls);
        let along = |kernel: usize| over(g.nears[kernel + 1] - g.nears[kernel]);
        let mut step = vec![k("stepBegin", one, one, &[])?, on("interfacePotential", &[])?];
        if shaped.is_some() {
            step.push(k("cutWet", over(2 * dims as i32 * g.cuts), LIST, &[])?);
        }
        step.push(onf("predictor", &[])?);
        if shaped.is_some() {
            step.push(k("predictorNear", along(3), LIST, &[])?);
        }
        if case.expansion.is_some() {
            step.push(onf("buoyancy", &[])?);
        }
        if loads.is_some() && case.gas.is_some() {
            step.push(on("loadPotential", &[])?);
        }
        step.extend([on("pressureSetup", &[])?, reduce(0)?]);
        for v in 1..lev.len() {
            step.push(k("coarsen", lfaces(v), BLOCK, &[Arg::I(v as i32)])?);
            step.push(k("coarsenDiagonal", lgrid(v), BLOCK, &[Arg::I(v as i32)])?);
        }
        let mut cg = Vec::new();
        let tail = g.tail as usize;
        for v in 0..tail {
            cg.push(k("down", lgrid(v), BLOCK, &[Arg::I(v as i32)])?);
            cg.push(k("restriction", lgrid(v + 1), BLOCK, &[Arg::I(v as i32 + 1)])?);
        }
        cg.push(k("tail", one, [512, 1, 1], &[])?);
        for v in (0..tail).rev() {
            cg.push(k("up", lgrid(v), BLOCK, &[Arg::I(v as i32)])?);
            cg.push(if v > 0 { k("upLast", lgrid(v), BLOCK, &[Arg::I(v as i32)])? } else { on("upLastDot", &[])? });
        }
        cg.extend([reduce(1)?, on("cgDirection", &[])?, reduce(2)?, on("cgUpdate", &[])?, reduce(3)?]);
        step.extend([Op::While(C_PCG, cg), onf("project", &[])?, on("courant", &[])?, reduce(4)?]);
        if let Some(m) = &loads {
            step.push(on("loadFluid", &[])?);
            step.push(k("loadFaces", [(m.faces.len() / 256) as u32, 1, 1], BLOCK, &[])?);
            step.push(k("loadPatches", [m.patches() as u32, 1, 1], BLOCK, &[])?);
            step.push(k("loadRow", one, BLOCK, &[])?);
        }
        // Two substeps, the second with the directions in the other order, so
        // that the pair is symmetric and the fields end where they began.
        let order: &[i32] = if three { &[0, 1, 2, 2, 1, 0] } else { &[0, 1, 1, 0] };
        let mut pair = Vec::new();
        for (m, d) in order.iter().enumerate() {
            let (src, last) = (Arg::I(m as i32 % 2), Arg::I(i32::from(m + 1 == order.len())));
            if shaped.is_some() {
                pair.push(k("cutFlux", over(2 * g.cuts), LIST, &[Arg::I(*d), src])?);
            }
            pair.push(onf("liquidFlux", &[Arg::I(*d), src, Arg::I(i32::from(m % dims == 0))])?);
            let first = Arg::I(i32::from(m % dims == 0));
            if case.heat.is_some() {
                pair.push(onf("transportHeat", &[Arg::I(*d), src, first, last])?);
                if shaped.is_some() {
                    pair.push(k("transportHeatNear", along(*d as usize), LIST, &[Arg::I(*d), src, first, last])?);
                }
            } else {
                pair.push(onf("transport", &[Arg::I(*d), src, last])?);
                if shaped.is_some() {
                    pair.push(k("transportNear", along(*d as usize), LIST, &[Arg::I(*d), src, last])?);
                }
            }
            if shaped.is_some() {
                let dst = Arg::I(1 - m as i32 % 2);
                pair.push(k("rimPlanes", over(up((g.opens + g.rims) as usize, 32) as i32 + g.walls), LIST, &[dst, Arg::I(0)])?);
                pair.push(k("continueSurface", list, LIST, &[dst, Arg::I(0)])?);
            }
        }
        pair.push(k("pairEnd", one, one, &[])?);
        let row = |initial: i32| k("stepEnd", one, BLOCK, &[Arg::I(parts), Arg::I(initial)]);
        step.push(Op::While(C_PAIR, pair));
        if g.wbc != 0 {
            step.push(k("wallHeat", list, LIST, &[])?);
        }
        if g.skins > 0 {
            step.push(k(if g.boil == 0 { "skinHeat" } else { "skinBoil" }, [(g.skins as u32).div_ceil(256), 1, 1], BLOCK, &[])?);
            step.push(k("skinGive", over(g.skin_cells), LIST, &[])?);
        }
        if case.heat.is_some() {
            for name in ["surfaceAge", "surfaceHeat", "exchangeHeat", "evaporate"] {
                step.push(on(name, &[])?);
                if name == "surfaceAge" && g.boil != 0 {
                    step.push(k("steamRises", over(g.skins), LIST, &[])?);
                }
            }
            step.push(k("heatEnd", one, BLOCK, &[Arg::I(parts)])?);
            if g.boil != 0 {
                step.push(on("bulkHeat", &[])?);
            }
        }
        step.extend([on("tankSums", &[])?, row(0)?]);
        let ops = vec![k("batchBegin", one, one, &[])?, Op::While(C_STEP, step)];
        let first_row = vec![on("tankSums", &[])?, row(1)?];

        // The structs, before anything trusts them.
        let sizes = gpu.zeros::<i32>(5)?;
        Kernel::new(&gpu, "abiSizes", one, one, &[Arg::P(sizes.at)])?.launch(&gpu)?;
        let host = [size_of::<Level>(), size_of::<Motion>(), size_of::<Ctl>(), size_of::<Row>(), size_of::<Globals>()];
        let dev = sizes.read(&gpu)?;
        if dev.iter().zip(host).any(|(d, h)| *d as usize != h) {
            return fail(format!("src/abi.rs and cuda/common.h disagree: {host:?} bytes here, {dev:?} on the device"));
        }

        let graph = if o.graph { Some(Graph::new(&gpu, &ops, &mut g.handle)?) } else { None };
        let slot = || -> Result<Slot> { Ok(Slot { ctl: Pinned::new(1)?, rows: Pinned::new(RING)?, loads: Pinned::new(load_ring.len.max(1))?, done: Event::new()? }) };
        let mut c = Ctl::zeroed();
        c.t_end = case.end_time;
        c.batch_max = 16;
        (c.exchange, c.too_old, c.mix) = (1.0, 1.0, 1.0);
        ctl.write(&gpu, &[c])?;
        if !table.is_empty() || !law.is_empty() {
            let mut all = vec![0.0; 4 * parts as usize];
            all.extend(table.iter().chain(&law));
            doubles.write(&gpu, &all)?;
        }
        let cells_all: usize = n.iter().product();
        let mut s = Self {
            ops, first_row, graph, slots: [slot()?, slot()?], totals: Totals::default(), rooms, loads: loads.map(Arc::new), parts, pad,
            // On the processor a step may take a second: from one step up.
            batch: if device::chosen() == Device::Cpu { 1 } else if cells_all < 8_000_000 { 16 } else { 4 },
            floats, _bytes: bytes, _doubles: doubles, _longs: longs, _shorts: shorts, _slots: slots, _walls: walls, _near: near, skins: skin_list, _skin_cells: skin_cells, _gains: gains, _boil: boil, _steam: steam, _faces: load_faces, _points: points, _first: first, _load_sums: load_sums, load_ring, awake, ctl, _ring: ring, gpu, g, case,
        };
        if let Some(t) = &shaped {
            for d in 0..3 {
                s.put(s.g.open[d], &t.open[d])?;
            }
            s.put(s.g.cap, &t.cap)?;
        }
        let a = s.case.fractions();
        s.set_fractions(&a)?;
        s.set_velocity(s.case.velocity)?;
        if s.case.heat.is_some() {
            let th = s.case.superheats();
            s.set_superheats([&th[0], &th[1]])?;
        }
        Ok(s)
    }

    /// The curve of boiling as the device has it, for gates: of every superheat,
    /// pressure and gravity the flux, W/m2, T_sat less that of the start, and the
    /// superheats of the peak and of the least film boiling.
    pub fn curve(&self, at: &[[f32; 3]]) -> Result<Vec<f32>> {
        let (input, out) = (self.gpu.zeros::<f32>(3 * at.len())?, self.gpu.zeros::<f32>(4 * at.len())?);
        input.write(&self.gpu, at.as_flattened())?;
        self.launch("boilTest", [at.len().div_ceil(256) as u32, 1, 1], [256, 1, 1], &[Arg::P(input.at), Arg::P(out.at), Arg::I(at.len() as i32)])?;
        out.read(&self.gpu)
    }

    /// Bytes on the device.
    pub fn memory(&self) -> usize {
        self.floats.len * 4 + self._bytes.len + self._doubles.len * 8 + self._longs.len * 8 + self._shorts.len * 2 + self._slots.len * 4 + self._walls.len * size_of::<Wall>() + self._near.len * 4 + self.skin_memory() + self.load_memory()
    }

    /// Bytes of that which walls with a history need.
    pub fn skin_memory(&self) -> usize {
        self.skins.len * size_of::<Skin>() + self._skin_cells.len * 4 + self._gains.len * 8 + self._boil.len * 4 + self._steam.len * size_of::<Steam>()
    }

    /// Bytes of that which the loads need, but for a closed tank's one field.
    pub fn load_memory(&self) -> usize {
        self._faces.len * size_of::<Face>() + self._points.len * size_of::<Point>() + self._first.len * 4 + (self._load_sums.len + self.load_ring.len) * 8
    }

    /// The walls with a history, as they are now.
    pub fn skins(&self) -> Result<Vec<Skin>> {
        self.skins.read(&self.gpu)
    }

    /// Bytes of that which a tank that is not its box needs more than the box.
    pub fn tank_memory(&self) -> usize {
        if self.g.walls == 0 { 0 } else { 28 * self.padded() + self._walls.len * (size_of::<Wall>() + 32) + self._near.len * 4 + self.g.rims as usize * 16 }
    }

    /// The liquid in every cell, in cells, padded.
    pub fn liquid(&self) -> Result<Vec<f64>> {
        Ok(self.parts_of(0)?.into_iter().map(f64::from).collect())
    }

    /// What every cell holds of a phase, in cells, padded.
    fn parts_of(&self, ph: usize) -> Result<Vec<f32>> {
        let share = |a: f32| if ph == 0 { a } else { 1.0 - a };
        if self.case.tank.is_none() {
            return Ok(self.field(self.g.a[0])?.into_iter().map(share).collect());
        }
        let cap = self.field(self.g.cap)?;
        Ok(self.field(self.g.real[0])?.into_iter().zip(cap).map(|(a, c)| share(a) * c).collect())
    }

    fn padded(&self) -> usize {
        self._bytes.len
    }

    /// One padded f32 field, as it lies on the device.
    pub fn field(&self, at: Ptr) -> Result<Vec<f32>> {
        let from = (at - self.floats.at) as usize / 4;
        Ok(self.floats.read(&self.gpu)?[from..from + self.padded()].to_vec())
    }

    /// All f32 fields as they lie on the device, from the first level's on.
    pub fn pool(&self) -> Result<Vec<f32>> {
        self.floats.read(&self.gpu)
    }

    /// `len` values of the pool from the address `at`, a coarse level's field.
    pub fn field_len(&self, at: Ptr, len: usize) -> Result<Vec<f32>> {
        let from = (at - self.floats.at) as usize / 4;
        Ok(self.floats.read(&self.gpu)?[from..from + len].to_vec())
    }

    fn put(&self, at: Ptr, v: &[f32]) -> Result<()> {
        self.gpu.sync()?;
        // SAFETY: `at` is one of the pool's fields, `padded` long.
        let r = unsafe { cudarc::driver::sys::cuMemcpyHtoD_v2(at, v.as_ptr().cast(), size_of_val(v)) };
        crate::gpu::ok(r, "cuMemcpyHtoD")
    }

    pub fn index(&self, i: usize, j: usize, k: usize) -> usize {
        let (s, p) = (self.g.l[0].s, self.pad);
        i + p[0] + s[1] as usize * (j + p[1]) + s[2] as usize * (k + p[2])
    }

    /// Cell values, x fastest, from a padded field.
    pub fn packed(&self, f: &[f32]) -> Vec<f32> {
        let n = self.case.cells;
        let mut out = Vec::with_capacity(n.iter().product());
        for k in 0..n[2] {
            for j in 0..n[1] {
                let at = self.index(0, j, k);
                out.extend_from_slice(&f[at..at + n[0]]);
            }
        }
        out
    }

    /// The centre of the case's box from that of the device's, m.
    fn off_centre(&self, d: usize) -> f64 {
        if self.case.tank.is_some() { 0.5 * (self.case.min[d] + self.case.max[d]) - self.g.mid[d] } else { 0.0 }
    }

    /// Cells of the device's mesh along each axis, as blocks.
    pub fn blocks(&self) -> [u32; 3] {
        let n = self.g.l[0].n.map(|v| v as u32);
        [n[0].div_ceil(32), n[1].div_ceil(8), n[2]]
    }

    /// Sets the volume fractions (cells, x fastest) and the point the
    /// potential is counted from: the mean place of the faces between cells
    /// on either side of one half.
    pub fn set_fractions(&mut self, a: &[f32]) -> Result<()> {
        let n = self.case.cells;
        assert_eq!(a.len(), n.iter().product::<usize>());
        let mut v = vec![0.0f32; self.padded()];
        let step = [1, n[0], n[0] * n[1]];
        let (mut sum, mut count) = ([0i64; 3], 0i64);
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let (c, at) = (i + n[0] * (j + n[1] * k), [i, j, k]);
                    v[self.index(i, j, k)] = a[c];
                    for d in 0..3 {
                        if at[d] + 1 < n[d] && (a[c] >= 0.5) != (a[c + step[d]] >= 0.5) {
                            for e in 0..3 {
                                sum[e] += 2 * at[e] as i64 + 1 + i64::from(e == d) - n[e] as i64;
                            }
                            count += 1;
                        }
                    }
                }
            }
        }
        let h = self.case.spacing();
        self.g.xref = std::array::from_fn(|d| if count > 0 { (0.5 * sum[d] as f64 / count as f64 * h[d] + self.off_centre(d)) as f32 } else { 0.0 });
        self.put(self.g.a[0], &v)?;
        let mut volume = a.iter().map(|a| f64::from(*a)).sum::<f64>();
        if self.case.tank.is_some() {
            // `a` is of whole cells; the device takes what the tank has of them.
            self.put(self.g.a[1], &v)?;
            for (v, cap) in v.iter_mut().zip(self.field(self.g.cap)?) {
                if cap == 0.0 {
                    *v = 0.0;
                }
            }
            for at in [self.g.real[0], self.g.real[1]] {
                self.put(at, &v)?;
            }
            self.push_globals()?;
            for round in 0..32 {
                let dst = Arg::I(1 - round % 2);
                self.launch("rimPlanes", over(self.g.opens + self.g.rims), LIST, &[dst, Arg::I(1)])?;
                self.launch("continueSurface", over(self.g.walls), LIST, &[dst, Arg::I(1)])?;
            }
            volume = self.liquid()?.iter().sum();
        }
        let volume = volume * h.iter().product::<f64>();
        (self.g.w1, self.g.still) = self.case.still(volume);
        self.g.whole = self.case.unbroken(volume);
        self.g.mixes = self.case.mixes(volume);
        self.push_globals()
    }

    /// Sets each phase's temperature above saturation (cells, x fastest), far
    /// from the surface, and gives any surface the case's age and its layer. After `set_fractions`: the books of
    /// volume and heat start here.
    pub fn set_superheats(&mut self, th: [&[f32]; 2]) -> Result<()> {
        let n = self.case.cells;
        let mut c = self.control()?;
        for (ph, th) in th.iter().enumerate() {
            assert_eq!(th.len(), n.iter().product::<usize>());
            let mut v = vec![0.0f32; self.padded()];
            for k in 0..n[2] {
                for j in 0..n[1] {
                    let from = n[0] * (j + n[1] * k);
                    let at = self.index(0, j, k);
                    v[at..at + n[0]].copy_from_slice(&th[from..from + n[0]]);
                }
            }
            self.put(self.g.th[0][ph], &v)?;
            self.put(self.g.th[1][ph], &v)?;
            let a = self.parts_of(ph)?;
            if ph == 0 {
                c.volume0 = a.iter().map(|a| (f64::from(*a) * 16777216.0).round_ties_even()).sum::<f64>() / 16777216.0;
            }
            c.content[ph] = a.iter().zip(&v).map(|(a, t)| f64::from(*a) * f64::from(*t)).sum();
        }
        let age = self.case.heat.as_ref().map_or(0.0, |q| q.initial_age);
        self.put(self.g.tau[0], &vec![age as f32; self.padded()])?;
        // The age above is written in every block, so every block has to be
        // gone through once before it may sleep.
        self.awake.write(&self.gpu, &vec![1; self.awake.len])?;
        c.age = age;
        if self.g.gas_age[0] != 0 {
            self.put(self.g.gas_age[0], &vec![age as f32; self.padded()])?;
        }
        if self.case.gas.is_some() {
            self.start_gas(&mut c)?;
        }
        if age > 0.0 {
            // A step of no length finds the surface; then the cells near it
            // get what an old layer has left them.
            let dt = std::mem::replace(&mut c.dt, 0.0);
            self.write_control(&c)?;
            let grid = self.blocks();
            self.launch("surfaceAge", grid, [32, 8, 1], &[])?;
            for ph in 0..2 {
                for name in ["layerStart", "layerStartEnd"] {
                    self.launch(name, grid, [32, 8, 1], &[Arg::I(ph)])?;
                }
            }
            c.dt = dt;
            for ph in 0..2 {
                let a = self.parts_of(ph)?;
                let v = self.field(self.g.th[0][ph])?;
                self.put(self.g.th[1][ph], &v)?;
                c.content[ph] = a.iter().zip(&v).map(|(a, t)| f64::from(*a) * f64::from(*t)).sum();
            }
        }
        c.due = c.content;
        if self.case.gas.is_some() {
            self.start_gas(&mut c)?;
        }
        self.write_control(&c)
    }

    /// The gas of a closed tank, from what its cells hold and the pressure the
    /// case starts at.
    fn start_gas(&self, c: &mut Ctl) -> Result<()> {
        let (g, s) = (&self.g, self.case.gas.as_ref().expect("a closed tank"));
        let room = g.space - c.volume0;
        if room < 1.0 {
            return fail(FULL);
        }
        let mean = c.content[1] / room;
        let t = g.t_start + mean;
        let rho = s.law.density(s.pressure, t)?;
        let thin = g.rho_g / rho;
        c.gas = Gas {
            p: s.pressure, rho, mass: rho * room, energy: rho * room * s.law.energy(rho, t), t, mean, enthalpy: s.law.enthalpy(s.pressure),
            thin: thin as f32, kd: g.kd[1] * thin as f32, vol: [g.vol[0], g.vol[1] / thin as f32],
            ..Gas::zeroed()
        };
        Ok(())
    }

    pub fn push_globals(&self) -> Result<()> {
        self.gpu.sync()?;
        self.gpu.set_global("G", &self.g)
    }

    /// One velocity everywhere but on the walls; the first projection makes
    /// it free of divergence.
    pub fn set_velocity(&mut self, u: [f64; 3]) -> Result<()> {
        let n = self.case.cells;
        for d in 0..if self.g.three == 1 { 3 } else { 2 } {
            let open = if self.case.tank.is_some() { Some(self.field(self.g.open[d])?) } else { None };
            let mut v = vec![0.0f32; self.padded()];
            for k in 0..n[2] {
                for j in 0..n[1] {
                    for i in 0..n[0] {
                        let at = [i, j, k][d];
                        if (at > 0 || self.g.side[2 * d] == OPEN) && open.as_ref().is_none_or(|o| o[self.index(i, j, k)] > 0.0) {
                            v[self.index(i, j, k)] = u[d] as f32;
                        }
                    }
                }
            }
            self.put(self.g.q[0][d], &v)?;
        }
        Ok(())
    }

    /// The device's scalars, waiting for it.
    pub fn control(&self) -> Result<Ctl> {
        Ok(self.ctl.read(&self.gpu)?[0])
    }

    fn cond(&self, i: usize) -> Result<bool> {
        Ok(self.control()?.cond[i] != 0)
    }

    /// The row of the state as it is, for the head of the history.
    pub fn initial_row(&mut self) -> Result<Row> {
        for op in &self.first_row {
            if let Op::Run(k) = op {
                k.launch(&self.gpu)?;
            }
        }
        Ok(self._ring.read(&self.gpu)?[0])
    }

    /// Steps until time `stop`, which the last step meets; every step's row
    /// goes to `sink`. The device always has a batch to go on with while the
    /// host reads the one before.
    pub fn run_to(&mut self, stop: f64, sink: &mut dyn FnMut(&Row) -> Result<()>) -> Result<Ctl> {
        self.run_with(stop, &mut |r, _| sink(r))
    }

    /// The same with the step's loads as the device has them (`loads::Reader`);
    /// empty without `vof.loads` and `vof.pressurePoints`.
    pub fn run_with(&mut self, stop: f64, sink: Sink) -> Result<Ctl> {
        self.gpu.ctx.bind_to_thread().map_err(|e| Error(format!("{e:?}")))?;
        let mut c = self.control()?;
        c.t_stop = stop;
        self.ctl.write(&self.gpu, &[c])?;
        if self.graph.is_none() {
            return self.walk_to(sink);
        }
        let (mut queued, mut read) = (0u64, 0u64);
        let mut finished = false;
        let mut last = c;
        let len_of = self.loads.as_ref().map_or(0, |m| m.len());
        let mut clock = Instant::now();
        while !finished || read < queued {
            while !finished && queued < read + 2 {
                let len = self.batch as u32;
                let at = self.ctl.at + std::mem::offset_of!(Ctl, batch_max) as u64;
                // SAFETY: one i32 of the control block, in the stream's order.
                crate::gpu::ok(unsafe { cudarc::driver::sys::cuMemsetD32Async(at, len, 1, self.gpu.stream) }, "cuMemsetD32Async")?;
                self.graph.as_ref().expect("checked").launch(&self.gpu)?;
                let s = &mut self.slots[queued as usize % 2];
                s.ctl.copy_from(self.ctl.at, 1, self.gpu.stream)?;
                s.rows.copy_from(self._ring.at, RING, self.gpu.stream)?;
                if len_of > 0 {
                    s.loads.copy_from(self.load_ring.at, RING * len_of, self.gpu.stream)?;
                }
                s.done.record(self.gpu.stream)?;
                queued += 1;
            }
            let s = &self.slots[read as usize % 2];
            s.done.wait()?;
            read += 1;
            last = s.ctl.slice()[0];
            for (m, r) in s.rows.slice()[..last.n_batch as usize].iter().enumerate() {
                sink(r, &s.loads.slice()[m * len_of..(m + 1) * len_of])?;
            }
            // Windows stops a program that holds the card for seconds, and the
            // screen waits meanwhile: batches of about a fifth of a second.
            let took = clock.elapsed().as_secs_f64() / f64::from(last.n_batch.max(1));
            clock = Instant::now();
            if last.n_batch > 0 && read > 1 {
                self.batch = ((BATCH_S / took) as i32).clamp((self.batch / 2).max(1), (2 * self.batch).min(RING as i32));
            }
            finished |= last.diverged != 0 || last.t >= last.t_stop;
        }
        self.totals.batches += queued;
        self.finish(&last)
    }

    fn walk_to(&mut self, sink: Sink) -> Result<Ctl> {
        let len = self.loads.as_ref().map_or(0, |m| m.len());
        let launches = RefCell::new(0u64);
        loop {
            walk(&self.gpu, &self.ops, &|i| self.cond(i), &mut launches.borrow_mut())?;
            let c = self.control()?;
            let loads = self.load_ring.read(&self.gpu)?;
            for (m, r) in self._ring.read(&self.gpu)?[..c.n_batch as usize].iter().enumerate() {
                sink(r, &loads[m * len..(m + 1) * len])?;
            }
            self.totals.batches += 1;
            if c.diverged != 0 || c.t >= c.t_stop {
                self.totals.launches += launches.into_inner();
                return self.finish(&c);
            }
        }
    }

    fn finish(&mut self, c: &Ctl) -> Result<Ctl> {
        let t = &mut self.totals;
        (t.steps, t.iterations, t.most_iterations) = (c.step, c.iters, c.it_peak);
        (t.most_pairs, t.unconverged) = (c.pairs_peak, c.unconverged);
        if let (2 | 3, Some(g)) = (c.diverged, &self.case.gas) {
            let low = c.diverged == 2;
            return fail(format!(
                "the pressure of the gas space passed {} at t = {:.6} s: {:.1} Pa, and the tables end at {:.1} Pa, {}",
                if low { "below what there are properties for" } else { "above what there are properties for" },
                c.t, c.gas.p, if low { g.law.range.0 } else { g.law.range.1 }, g.law.bounds[usize::from(!low)]
            ));
        }
        if c.diverged != 0 {
            return fail(format!(
                "the run diverged at t = {:.6} s, step {}: a speed of {:.3e} m/s, above the speed of sound in air, where an \
                 incompressible gas has no meaning. Try a smaller -maxCo",
                c.t, c.step, c.u_max
            ));
        }
        Ok(*c)
    }

    /// Launches one kernel by name, for the tests of single operators.
    pub fn launch(&self, name: &'static str, grid: [u32; 3], block: [u32; 3], args: &[Arg]) -> Result<()> {
        Kernel::new(&self.gpu, name, grid, block, args)?.launch(&self.gpu)
    }

    /// The kernels of the pressure loop with the scalars it starts from: for
    /// the tests, which set the system themselves.
    pub fn pressure_loop(&self) -> &[Op] {
        let Op::While(_, step) = &self.ops[1] else { unreachable!("the step loop is second") };
        let at = step.iter().position(|o| matches!(o, Op::While(C_PCG, _))).expect("a step has a pressure loop");
        &step[4..=at]
    }

    pub fn walk(&self, ops: &[Op]) -> Result<()> {
        walk(&self.gpu, ops, &|i| self.cond(i), &mut 0)
    }

    pub fn write_control(&self, c: &Ctl) -> Result<()> {
        self.ctl.write(&self.gpu, &[*c])
    }

    pub fn put_field(&self, at: Ptr, v: &[f32]) -> Result<()> {
        assert_eq!(v.len(), self.padded());
        self.put(at, v)
    }

    /// Of every cell, x fastest: the surface's area (1/m) and its age (s).
    /// For the tests.
    pub fn surface(&self) -> Result<Vec<[f64; 2]>> {
        let n = self.case.cells;
        let cells: usize = n.iter().product();
        let out = self.gpu.zeros::<f32>(2 * cells)?;
        self.launch("surfaceTest", self.blocks(), BLOCK, &[Arg::P(out.at)])?;
        let v = out.read(&self.gpu)?;
        Ok((0..cells).map(|c| std::array::from_fn(|m| f64::from(v[c + m * cells]))).collect())
    }

    pub fn parts(&self) -> i32 {
        self.parts
    }

    /// Nodes of the graph, for the report.
    pub fn nodes(&self) -> usize {
        self.graph.as_ref().map_or(0, |g| g.nodes)
    }
}
