// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The run: the device's memory, the list of kernels of a step, and the loop
//! that queues batches of steps without waiting for the one that runs.

use std::cell::RefCell;
use std::time::Instant;

use crate::abi::*;
use crate::case::{Case, Side, Thermal};
use crate::gpu::{Buf, Event, Gpu, Pinned};
use crate::motion::Path6;
use crate::program::{walk, Arg, Graph, Kernel, Op};
use crate::{fail, Error, Result};

/// Rows the ring holds, so the most steps of one batch.
const RING: usize = 64;
/// Wall time a batch is aimed at, s.
const BATCH_S: f64 = 0.2;
const BLOCK: [u32; 3] = [32, 8, 1];
/// From this size down the V-cycle runs inside one kernel.
const TAIL_CELLS: usize = 4096;
/// Constant of the dissipation below the cell, (EDDY Delta)^2 |vorticity|^3.
const EDDY: f64 = 0.17;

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
    /// Steps whose pressure stopped at the iteration limit or stalled.
    pub unconverged: i32,
    pub batches: u64,
    /// `-noGraph` alone counts them one by one.
    pub launches: u64,
}

struct Slot {
    ctl: Pinned<Ctl>,
    rows: Pinned<Row>,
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
    parts: i32,
    batch: i32,
    // Freed in this order: memory before the context's last holder.
    floats: Buf<f32>,
    _bytes: Buf<u8>,
    _doubles: Buf<f64>,
    _longs: Buf<i64>,
    _shorts: Buf<u16>,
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

impl Solver {
    pub fn new(case: Case, o: Options) -> Result<Self> {
        let gpu = Gpu::new()?;
        let (h, n) = (case.spacing(), case.cells);
        let three = !case.two_d();
        let dims = if three { 3 } else { 2 };
        let hmin = h[..dims].iter().fold(f64::INFINITY, |m, v| m.min(*v));
        let mut g = Globals::zeroed();
        let mut w = [0.0f64; 3];
        for d in 0..dims {
            w[d] = (hmin / h[d]).powi(2);
        }
        let mut lev = levels(n, w, three);

        // One pool for every f32 field, each on a 256-byte line.
        let mut used = 0usize;
        let mut take = |len: usize| {
            let at = used;
            used += up(len, 64);
            at as u64 * 4
        };
        let size = |l: &Level| l.s[2] as usize * if three { l.n[2] as usize + 1 } else { 1 };
        let full = size(&lev[0]);
        for l in &mut lev {
            let z = size(l);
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
        let awake = gpu.zeros::<i32>(case.cells[0].div_ceil(32) * case.cells[1].div_ceil(8) * case.cells[2])?;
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
        let doubles = gpu.zeros::<f64>(3 * parts as usize + table.len())?;
        // the sums a block, the history's six or phase change's eleven, then
        // what is owed
        let owed_at = up(11 * parts as usize, 32);
        let longs = gpu.zeros::<i64>(if case.heat.is_some() { owed_at + 2 * full } else { 6 * parts as usize })?;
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
        let mid: [f64; 3] = std::array::from_fn(|d| 0.5 * (case.min[d] + case.max[d]));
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
        g.visc_dt = if nu > 0.0 { 0.225 / (nu * lap) } else { 1e30 };
        if let Some(q) = &case.heat {
            g.heat = 1;
            g.balance = i32::from(!g.side[..2 * dims].contains(&OPEN));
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
                let size = h.iter().product::<f64>().cbrt();
                g.renew = (0.08 * std::f64::consts::PI * EDDY * size / (case.mu[0] / case.rho[0]).sqrt()) as f32;
            }
            g.vol = cap.map(|c| (c / (case.rho[0] * q.latent)) as f32);
            for (s, t) in q.sides.iter().enumerate() {
                (g.tbc[s], g.tval[s]) = match t {
                    Thermal::Insulated => (0, [0.0; 2]),
                    Thermal::Held(t) => (1, [(t - q.t_sat) as f32; 2]),
                    Thermal::Flux(w) => (2, cap.map(|c| (w / c) as f32)),
                    Thermal::Inflow(t) => (3, [(t - q.t_sat) as f32; 2]),
                };
            }
            // conduction between cells is explicit: stable to 1/2, a side held
            // at a temperature counts twice
            g.visc_dt = g.visc_dt.min(0.25 / (kd[0].max(kd[1]) * lap));
        }
        g.motion_dt = case.motion.as_ref().map_or(1e30, |m| m.step());
        g.dt_max = o.max_dt;
        (g.tol_rel, g.tol_abs) = (o.tol_rel, o.tol_abs);
        // Faster than sound in air no incompressible gas is worth a number.
        g.u_bound = 340.0;
        if let Some(m) = &case.motion {
            g.mot.table = doubles.at + 24 * parts as u64;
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

        let mut step = vec![k("stepBegin", one, one, &[])?, on("interfacePotential", &[])?, onf("predictor", &[])?, on("pressureSetup", &[])?, reduce(0)?];
        if g.balance == 1 {
            step.push(on("balance", &[])?);
        }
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
        // Two substeps, the second with the directions in the other order, so
        // that the pair is symmetric and the fields end where they began.
        let order: &[i32] = if three { &[0, 1, 2, 2, 1, 0] } else { &[0, 1, 1, 0] };
        let mut pair = Vec::new();
        for (m, d) in order.iter().enumerate() {
            let (src, last) = (Arg::I(m as i32 % 2), Arg::I(i32::from(m + 1 == order.len())));
            pair.push(onf("liquidFlux", &[Arg::I(*d), src, Arg::I(i32::from(m % dims == 0))])?);
            pair.push(if case.heat.is_some() {
                onf("transportHeat", &[Arg::I(*d), src, Arg::I(i32::from(m % dims == 0)), last])?
            } else {
                onf("transport", &[Arg::I(*d), src, last])?
            });
        }
        pair.push(k("pairEnd", one, one, &[])?);
        let row = |initial: i32| k("stepEnd", one, BLOCK, &[Arg::I(parts), Arg::I(initial)]);
        step.push(Op::While(C_PAIR, pair));
        if case.heat.is_some() {
            for name in ["surfaceAge", "surfaceHeat", "exchangeHeat", "evaporate"] {
                step.push(on(name, &[])?);
            }
            step.push(k("heatEnd", one, BLOCK, &[Arg::I(parts)])?);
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
        let slot = || -> Result<Slot> { Ok(Slot { ctl: Pinned::new(1)?, rows: Pinned::new(RING)?, done: Event::new()? }) };
        let mut c = Ctl::zeroed();
        c.t_end = case.end_time;
        c.batch_max = 16;
        ctl.write(&gpu, &[c])?;
        if !table.is_empty() {
            let mut all = vec![0.0; 3 * parts as usize];
            all.extend(&table);
            doubles.write(&gpu, &all)?;
        }
        let cells_all: usize = n.iter().product();
        let mut s = Self {
            ops, first_row, graph, slots: [slot()?, slot()?], totals: Totals::default(), parts,
            batch: if cells_all < 8_000_000 { 16 } else { 4 },
            floats, _bytes: bytes, _doubles: doubles, _longs: longs, _shorts: shorts, awake, ctl, _ring: ring, gpu, g, case,
        };
        let a = s.case.fractions();
        s.set_fractions(&a)?;
        s.set_velocity(s.case.velocity)?;
        if s.case.heat.is_some() {
            let th = s.case.superheats();
            s.set_superheats([&th[0], &th[1]])?;
        }
        Ok(s)
    }

    /// Bytes on the device.
    pub fn memory(&self) -> usize {
        self.floats.len * 4 + self._bytes.len + self._doubles.len * 8 + self._longs.len * 8 + self._shorts.len * 2
    }

    fn padded(&self) -> usize {
        self._bytes.len
    }

    /// One padded f32 field, as it lies on the device.
    pub fn field(&self, at: Ptr) -> Result<Vec<f32>> {
        let from = (at - self.floats.at) as usize / 4;
        Ok(self.floats.read(&self.gpu)?[from..from + self.padded()].to_vec())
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
        let s = self.g.l[0].s;
        i + s[1] as usize * j + s[2] as usize * k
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
        self.g.xref = std::array::from_fn(|d| if count > 0 { (0.5 * sum[d] as f64 / count as f64 * h[d]) as f32 } else { 0.0 });
        self.put(self.g.a[0], &v)?;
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
            let a = self.field(self.g.a[0])?;
            let part = |a: f32| f64::from(if ph == 0 { a } else { 1.0 - a });
            if ph == 0 {
                c.volume0 = a.iter().map(|a| (f64::from(*a) * 16777216.0).round_ties_even()).sum::<f64>() / 16777216.0;
            }
            c.content[ph] = a.iter().zip(&v).map(|(a, t)| part(*a) * f64::from(*t)).sum();
        }
        let age = self.case.heat.as_ref().map_or(0.0, |q| q.initial_age);
        self.put(self.g.tau[0], &vec![age as f32; self.padded()])?;
        // The age above is written in every block, so every block has to be
        // gone through once before it may sleep.
        self.awake.write(&self.gpu, &vec![1; self.awake.len])?;
        c.age = age;
        if age > 0.0 {
            // A step of no length finds the surface; then the cells near it
            // get what an old layer has left them.
            let dt = std::mem::replace(&mut c.dt, 0.0);
            self.write_control(&c)?;
            let grid = [n[0].div_ceil(32) as u32, n[1].div_ceil(8) as u32, n[2] as u32];
            self.launch("surfaceAge", grid, [32, 8, 1], &[])?;
            for ph in 0..2 {
                for name in ["layerStart", "layerStartEnd"] {
                    self.launch(name, grid, [32, 8, 1], &[Arg::I(ph)])?;
                }
            }
            c.dt = dt;
            let a = self.field(self.g.a[0])?;
            for ph in 0..2 {
                let v = self.field(self.g.th[0][ph])?;
                self.put(self.g.th[1][ph], &v)?;
                c.content[ph] = a.iter().zip(&v).map(|(a, t)| f64::from(if ph == 0 { *a } else { 1.0 - *a }) * f64::from(*t)).sum();
            }
        }
        c.due = c.content;
        self.write_control(&c)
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
            let mut v = vec![0.0f32; self.padded()];
            for k in 0..n[2] {
                for j in 0..n[1] {
                    for i in 0..n[0] {
                        let at = [i, j, k][d];
                        if at > 0 || self.g.side[2 * d] == OPEN {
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
                s.done.record(self.gpu.stream)?;
                queued += 1;
            }
            let s = &self.slots[read as usize % 2];
            s.done.wait()?;
            read += 1;
            last = s.ctl.slice()[0];
            for r in &s.rows.slice()[..last.n_batch as usize] {
                sink(r)?;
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

    fn walk_to(&mut self, sink: &mut dyn FnMut(&Row) -> Result<()>) -> Result<Ctl> {
        let launches = RefCell::new(0u64);
        loop {
            walk(&self.gpu, &self.ops, &|i| self.cond(i), &mut launches.borrow_mut())?;
            let c = self.control()?;
            for r in &self._ring.read(&self.gpu)?[..c.n_batch as usize] {
                sink(r)?;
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

    /// Of every cell, x fastest: the surface's area (1/m), the renewal by
    /// smaller eddies (1/s), the age (s), the strain (1/s), and 1 where there
    /// is liquid to take them from. For the tests.
    pub fn surface(&self) -> Result<Vec<[f64; 5]>> {
        let n = self.case.cells;
        let cells: usize = n.iter().product();
        let out = self.gpu.zeros::<f32>(5 * cells)?;
        self.launch("renewTest", [n[0].div_ceil(32) as u32, n[1].div_ceil(8) as u32, n[2] as u32], BLOCK, &[Arg::P(out.at)])?;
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
