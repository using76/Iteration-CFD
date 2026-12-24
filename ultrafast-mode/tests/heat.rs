// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Evaporation (THEORY.md 9): H1 a half space on any cells, H2 a liquid
//! carried bodily, H3 the age of the layer, H4 the ledger, H5 a tank at rest
//! and at resonance.

mod common;

use std::f64::consts::PI;

use common::{below, Gate, Tank, G};
use ofgpu_ultrafast::abi::Ctl;
use ofgpu_ultrafast::case::Case;
use ofgpu_ultrafast::history::{columns, heat_columns, HeatRow};
use ofgpu_ultrafast::program::Arg;
use ofgpu_ultrafast::solver::{Options, Solver};

/// Nitrogen at 1 atm (rust/tests/vof_interface_heat.rs): cp, kappa, and the
/// latent heat.
const CP: [f64; 2] = [2041.0, 1124.0];
const KAPPA: [f64; 2] = [0.146, 0.0075];
const RHO: [f64; 2] = [806.1, 4.612];
const LATENT: f64 = 1.992e5;
const T_SAT: f64 = 77.355;
const HOT: f64 = 2.0;

fn nitrogen(size: [f64; 3], cells: [usize; 3], end: f64) -> Tank {
    Tank {
        size, cells, end, two_d: cells[2] == 1, rho: RHO, mu: [1.6e-4, 5.4e-6],
        phase: std::array::from_fn(|i| format!(r#", "cp": {}, "kappa": {}"#, CP[i], KAPPA[i])),
        vof: format!(r#", "phaseChange": {{ "model": "InterfaceHeat", "TSat": {T_SAT}, "latentHeat": {LATENT} }}"#),
        t: Some(T_SAT),
        ..Tank::default()
    }
}

/// What a half space of nitrogen HOT above saturation evaporates by conduction
/// alone, kg/m2.
fn half_space(time: f64) -> f64 {
    let a = KAPPA[0] / (RHO[0] * CP[0]);
    2.0 * KAPPA[0] * HOT * (time / (PI * a)).sqrt() / LATENT
}

struct Ran {
    rows: Vec<[f64; 15]>,
    heat: Vec<HeatRow>,
    solver: Solver,
}

fn with_renewal(mut c: Case, on: bool) -> Case {
    c.heat.as_mut().expect("a case with phase change").renewal = on;
    c
}

/// Runs the liquid of `alpha` at `th` above saturation, the gas at saturation.
fn go(case: Case, o: Options, alpha: &[f32], th: f64) -> Ran {
    let end = case.end_time;
    let mut s = Solver::new(case, o).expect("the solver starts");
    s.set_fractions(alpha).expect("the fractions");
    s.set_superheats([&vec![th as f32; alpha.len()], &vec![0.0; alpha.len()]]).expect("the temperatures");
    let case = s.case.clone();
    let first = s.initial_row().expect("the first row");
    let v0 = columns(&case, &first)[10];
    let (mut rows, mut heat) = (vec![columns(&case, &first)], vec![heat_columns(&case, &first, v0).unwrap()]);
    s.run_to(end, &mut |r| {
        rows.push(columns(&case, r));
        heat.push(heat_columns(&case, r, v0).unwrap());
        Ok(())
    })
    .expect("the run");
    Ran { rows, heat, solver: s }
}

impl Ran {
    fn last(&self) -> HeatRow {
        self.heat[self.heat.len() - 1]
    }
    /// Rows of the ledger, H4.
    fn ledger(&self, g: &mut Gate, what: &str) {
        let (q, first) = (self.last(), self.heat[0]);
        let dt = |i: usize| self.rows[i][0] - self.rows[i - 1][0];
        let heat: f64 = (1..self.rows.len()).map(|i| dt(i) * (self.heat[i].liquid_heat + self.heat[i].vapour_heat)).sum();
        g.below(&format!("{what}: heat over L against the mass"), (heat / LATENT / (q.evaporated + q.owed) - 1.0).abs(), 1e-4);
        let lost = RHO[0] * (self.rows[0][10] - self.rows[self.rows.len() - 1][10]);
        g.below(&format!("{what}: mass against the liquid's volume"), (lost / q.evaporated - 1.0).abs(), 1e-3);
        let kept = (0..2).map(|i| first.content[i] - q.content[i]).sum::<f64>();
        g.below(&format!("{what}: enthalpy given against the heat"), (kept / heat - 1.0).abs(), 1e-4);
        g.note(&format!(
            "{what}: the flow's own error, mended: {:+.1e} of the liquid's volume, {:+.1e} of the heat",
            q.mended[0] / self.rows[0][10], q.mended[1] / heat
        ));
    }
}

#[test]
fn h1_half_space() {
    let mut g = Gate::new("H1");
    let time = 2.6;
    let mut spread = std::collections::BTreeMap::<String, Vec<f64>>::new();
    for (mm, bar) in [(50, 0.02), (20, 0.02), (10, 0.02), (5, 0.02), (2, 0.05)] {
        let h = 1e-3 * mm as f64;
        let n = [8, if mm >= 20 { 12 } else { 24 }, 1];
        let size = [n[0] as f64 * h, n[1] as f64 * h, h];
        for part in [0.0, 0.1, 0.5, 0.9] {
            let depth = ((n[1] / 2) as f64 + part) * h;
            let t = nitrogen(size, n, time);
            let r = go(t.case(), Options::default(), &below(n, [h; 3], |_, _| depth), HOT);
            let ratio = r.last().evaporated / (half_space(time) * size[0] * size[2]);
            g.below(&format!("{mm} mm, surface at {part} of a cell, {} steps: |mass / half space - 1| ({ratio:.4})", r.rows.len() - 1), (ratio - 1.0).abs(), bar);
            spread.entry(format!("{mm} mm")).or_default().push(ratio);
            if part == 0.1 {
                r.ledger(&mut g, &format!("{mm} mm at rest"));
            }
        }
    }
    for (mm, v) in spread {
        let (lo, hi) = v.iter().fold((f64::MAX, 0.0f64), |m, r| (m.0.min(*r), m.1.max(*r)));
        g.below(&format!("{mm}: spread over the places of the surface"), hi - lo, 0.01);
    }
    for deg in [10.0f64, 30.0] {
        for mm in [50, 20, 10, 5, 2] {
            let h = 1e-3 * mm as f64;
            for three in [false, true] {
                let n = [16, 20, if three { 6 } else { 1 }];
                let size = n.map(|v| v as f64 * h);
                let s = deg.to_radians().tan();
                let t = Tank { gravity: [G * s, -G, 0.0], ..nitrogen(size, n, time) };
                let a = below(n, [h; 3], |x, _| 0.49 * size[1] + s * (x - 0.5 * size[0]));
                let r = go(t.case(), Options::default(), &a, HOT);
                let area = size[0] * size[2] / deg.to_radians().cos();
                let ratio = r.last().evaporated / (half_space(time) * area);
                let what = format!("{mm} mm, tilted {deg} degrees, {}", if three { "3-D" } else { "2-D" });
                g.note(&format!("{what}: area {:.4} of the true one, {} steps", r.last().area / area, r.rows.len() - 1));
                g.below(&format!("{what}: |mass / half space - 1| ({ratio:.4})"), (ratio - 1.0).abs(), 0.03);
            }
        }
    }
    g.judge(&[]);
}

/// The first sloshing mode of a tank `l` wide and `d` deep, rad/s.
fn first_mode(l: f64, d: f64) -> f64 {
    let k = PI / l;
    (G * k * (k * d).tanh()).sqrt()
}

#[test]
fn h5_at_rest_and_at_resonance() {
    let mut g = Gate::new("H5");
    let (w, depth) = (0.2, 0.1);
    let period = 2.0 * PI / first_mode(w, depth);
    let time = 5.0 * period;
    let mut masses = Vec::new();
    for nx in [25usize, 50, 100, 200] {
        let n = [nx, 4 * nx / 5, 1];
        let size = [w, 0.16, 0.01];
        let whole = half_space(time) * size[0] * size[2];
        let mut pair = [0.0; 2];
        for (m, what) in ["at rest", "at resonance"].into_iter().enumerate() {
            let mut t = nitrogen(size, n, time);
            t.open = true;
            if m == 1 {
                t.vof += &format!(r#", "motion": {{ "centre": [0,0,0], "translation": {{ "x": [ {{ "amplitude": 2e-3, "period": {period}, "phase": 90 }} ] }} }}"#);
            }
            let h = t.case().spacing();
            if m == 1 { // K2: a wave that does not break has no eddies
                let small = go(with_renewal(t.case(), true), Options::default(), &below(n, h, |_, _| depth), HOT).last().evaporated;
                let none = go(with_renewal(t.case(), false), Options::default(), &below(n, h, |_, _| depth), HOT).last().evaporated;
                g.note(&format!("K2 {nx} cells: smallEddy {small:.4e} kg, none {none:.4e}"));
                g.below(&format!("K2 {nx} cells: smallEddy against none"), (small / none - 1.0).abs(), 0.05);
            }
            let r = go(with_renewal(t.case(), false), Options::default(), &below(n, h, |_, _| depth), HOT);
            let q = r.last();
            pair[m] = q.evaporated;
            let area = r.heat.iter().skip(1).map(|q| q.area).sum::<f64>() / (r.heat.len() - 1) as f64 / (size[0] * size[2]);
            g.note(&format!(
                "{nx} cells {what}: {:.4e} kg, {:.4} of the half space, mean area {area:.4}, age {:.3} s, {} steps {} it",
                q.evaporated, q.evaporated / whole, q.age, r.rows.len() - 1, r.solver.totals.iterations
            ));
            if m == 0 {
                g.below(&format!("{nx} cells at rest: |mass / half space - 1|"), (q.evaporated / whole - 1.0).abs(), 0.03);
            }
            r.ledger(&mut g, &format!("{nx} cells {what}"));
        }
        g.note(&format!("{nx} cells: resonance over rest {:.3}", pair[1] / pair[0]));
        masses.push(pair[1]);
    }
    for (nx, m) in [25, 50, 100].into_iter().zip(&masses) {
        g.below(&format!("{nx} cells at resonance against 200"), (m / masses[3] - 1.0).abs(), 0.10);
    }
    // The flow makes vorticity of its own at the surface: THEORY.md 9.4.
    let known = [25, 50, 100, 200].map(|n| format!("K2 {n} cells: smallEddy against none"));
    g.judge(&known.iter().map(String::as_str).collect::<Vec<_>>());
}

/// A run in which the test sets the velocity: the transport and the heat
/// without the flow, in a 2-D box whose sides the surface does not feel.
struct Driven {
    s: Solver,
    n: [usize; 3],
    h: f64,
}

impl Driven {
    fn new(n: [usize; 3], h: f64, alpha: &[f32], th: f64) -> Self {
        let mut s = Solver::new(nitrogen(n.map(|v| v as f64 * h), n, 1.0).case(), Options::default()).unwrap();
        s.set_fractions(alpha).unwrap();
        s.set_superheats([&vec![th as f32; alpha.len()], &vec![0.0; alpha.len()]]).unwrap();
        Self { s, n, h }
    }
    /// Puts `u(d, x, y)` on the faces; gives each cell's sum of |u|/h.
    fn freeze(&self, u: impl Fn(usize, f64, f64) -> f64) -> Vec<f64> {
        let (s, n, h) = (&self.s, self.n, self.h);
        let zero = s.field(s.g.u[0]).unwrap().len();
        let mut sums = vec![0.0f64; n[0] * n[1]];
        for d in 0..2 {
            let mut v = vec![0.0f32; zero];
            for j in 0..n[1] + usize::from(d == 1) {
                for i in 0..n[0] + usize::from(d == 0) {
                    let half = |m: usize, c: usize, on_face: bool| (m as f64 + if on_face { 0.0 } else { 0.5 } - 0.5 * c as f64) * h;
                    let w = u(d, half(i, n[0], d == 0), half(j, n[1], d == 1));
                    v[s.index(i, j, 0)] = w as f32;
                    let (lo, hi) = if d == 0 { (i.wrapping_sub(1), i) } else { (j.wrapping_sub(1), j) };
                    for m in [lo, hi] {
                        let (a, b) = if d == 0 { (m, j) } else { (i, m) };
                        if a < n[0] && b < n[1] {
                            sums[a + n[0] * b] += w.abs() / h;
                        }
                    }
                }
            }
            s.put_field(s.g.u[d], &v).unwrap();
        }
        sums
    }
    /// One step with the frozen velocity `u(d, x, y)` at the faces, x and y
    /// from the box's centre. What the box's sides would let in is put there
    /// after the transport: cells with a `fill` hold that much liquid, HOT.
    fn step(&mut self, dt: f64, u: impl Fn(usize, f64, f64) -> f64, fill: impl Fn(usize, usize) -> Option<f32>) {
        let sums = self.freeze(u);
        let (s, n) = (&self.s, self.n);
        // twice the mean of a cell's two faces is no less than the larger
        let pairs = (dt * sums.iter().fold(0.0f64, |m, v| m.max(*v))).ceil().max(1.0) as usize;
        let mut c = s.control().unwrap();
        (c.dt, c.lam) = (dt, (dt / (2 * pairs) as f64) as f32);
        s.write_control(&c).unwrap();
        let grid = |a: usize| [(n[0] + a).div_ceil(32) as u32, (n[1] + a).div_ceil(8) as u32, 1];
        for _ in 0..pairs {
            for (m, d) in [0, 1, 1, 0].into_iter().enumerate() {
                let (src, first) = (Arg::I(m as i32 % 2), Arg::I(i32::from(m % 2 == 0)));
                s.launch("liquidFlux", grid(1), [32, 8, 1], &[Arg::I(d), src, first]).unwrap();
                s.launch("transportHeat", grid(1), [32, 8, 1], &[Arg::I(d), src, first, Arg::I(0)]).unwrap();
            }
        }
        self.edit(s.g.a[0], |i, j, v| fill(i, j).unwrap_or(v));
        self.edit(s.g.th[0][0], |i, j, v| if fill(i, j).is_some() { HOT as f32 } else { v });
        for name in ["surfaceAge", "surfaceHeat", "exchangeHeat", "evaporate"] {
            s.launch(name, grid(0), [32, 8, 1], &[]).unwrap();
        }
        s.launch("heatEnd", [1, 1, 1], [32, 8, 1], &[Arg::I(s.parts())]).unwrap();
        // what the test puts in or takes out is none of the books' business
        let mut c = s.control().unwrap();
        c.due = c.content;
        (c.side, c.mend_heat) = ([0; 2], [0.0; 2]);
        s.write_control(&c).unwrap();
    }
    fn control(&self) -> Ctl {
        self.s.control().unwrap()
    }
    /// Rewrites one field cell by cell.
    fn edit(&self, at: u64, mut f: impl FnMut(usize, usize, f32) -> f32) {
        let mut v = self.s.field(at).unwrap();
        for j in 0..self.n[1] {
            for i in 0..self.n[0] {
                let q = &mut v[self.s.index(i, j, 0)];
                *q = f(i, j, *q);
            }
        }
        self.s.put_field(at, &v).unwrap();
    }
}

fn erf(x: f64) -> f64 {
    if x > 6.0 {
        return 1.0;
    }
    // the series with positive terms: 2/sqrt(pi) exp(-x^2) sum 2^n x^(2n+1)/(2n+1)!!
    let (mut term, mut sum, mut n) = (x, x, 1.0);
    while term > 1e-18 * sum {
        term *= 2.0 * x * x / (2.0 * n + 1.0);
        sum += term;
        n += 1.0;
    }
    2.0 / PI.sqrt() * (-x * x).exp() * sum
}

#[test]
fn h3_the_law_on_the_device() {
    let mut g = Gate::new("H3");
    let s = Solver::new(nitrogen([0.4, 0.4, 0.1], [4, 4, 1], 1.0).case(), Options::default()).unwrap();
    let mut seed = 7u64;
    let mut any = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as f64 / (1u64 << 31) as f64
    };
    let n = 20000;
    let mut q = Vec::new();
    for _ in 0..n {
        let (a, tau) = (10f64.powf(-8.0 + 3.0 * any()), 10f64.powf(-5.0 + 8.0 * any()));
        let xi = 10f64.powf(-4.0 + 7.0 * any());
        let dt = 10f64.powf(-5.0 + 4.0 * any());
        let b = (2.0 * any() - 1.0) * 10f64.powf(-4.0 + 3.5 * any()) / dt;
        q.extend([2.0 * xi * (a * tau).sqrt(), a, tau.sqrt(), tau, b, dt].map(|v| v as f32));
    }
    let input = s.gpu.zeros::<f32>(6 * n).unwrap();
    let out = s.gpu.zeros::<f32>(2 * n).unwrap();
    input.write(&s.gpu, &q).unwrap();
    s.launch("lawTest", [n.div_ceil(256) as u32, 1, 1], [256, 1, 1], &[Arg::P(input.at), Arg::P(out.at), Arg::I(n as i32)]).unwrap();
    let got = out.read(&s.gpu).unwrap();
    let mut worst = [0.0f64; 2];
    for (q, got) in q.chunks(6).zip(got.chunks(2)) {
        let [l, a, r, tau, b, dt] = std::array::from_fn(|i| f64::from(q[i]));
        let xi = l / (2.0 * a.sqrt() * r);
        let gap = if xi < 0.05 {
            // 1/sqrt(pi) times the series of the bracket
            (xi - xi.powi(3) / 6.0 + xi.powi(5) / 30.0 - xi.powi(7) / 168.0) / PI.sqrt()
        } else {
            erf(xi) + (-xi * xi).exp_m1() / (xi * PI.sqrt())
        };
        let x = 2.0 * b * dt;
        let age = tau * (-x).exp() + dt * if x == 0.0 { 1.0 } else { -(-x).exp_m1() / x };
        for (w, (v, want)) in worst.iter_mut().zip([(got[0], gap * (PI * a).sqrt() * r), (got[1], age)]) {
            *w = w.max((f64::from(v) / want - 1.0).abs());
        }
    }
    g.below("distance over which the layer conducts, against f64", worst[0], 1e-5);
    g.below("one step of the age, against f64", worst[1], 1e-5);
    g.judge(&[]);
}

#[test]
fn h3_the_age_under_strain() {
    let mut g = Gate::new("H3");
    let (n, h) = ([24, 48, 1], 0.01);
    for (what, slope) in [("level", 0.0f64), ("slope 1/2", 0.5), ("slope 1", 1.0)] {
        let (nx, ny) = (-slope / slope.hypot(1.0), 1.0 / slope.hypot(1.0));
        let alpha = below(n, [h; 3], |x, _| 0.2434 + slope * (x - 0.12));
        for (kind, b0, w, dt) in [("steady", 2.0, 0.0, 0.02), ("steady, compressed", -0.5, 0.0, 0.02), ("oscillating", 3.0, 6.0, 0.02), ("oscillating", 3.0, 6.0, 0.005)] {
            let mut d = Driven::new(n, h, &alpha, HOT);
            let b = |t: f64| if w > 0.0 { b0 * (w * t).sin() } else { b0 };
            let steps = (3.0 / dt) as usize;
            let (mut tau, mut worst) = (0.0f64, 0.0f64);
            for m in 0..steps {
                let t = m as f64 * dt;
                // the exact solution, by small steps of the law
                for q in 0..200 {
                    let e = dt / 200.0;
                    let x = 2.0 * b(t + (q as f64 + 0.5) * e);
                    tau = tau * (-x * e).exp() + if x == 0.0 { e } else { -(-x * e).exp_m1() / x };
                }
                let s = b(t + 0.5 * dt);
                // -b along the normal, +b along the surface
                d.step(dt, |c, x, y| {
                    let (a, q) = (x * nx + (y - 0.0034) * ny, x * ny - (y - 0.0034) * nx);
                    s * (q * [ny, -nx][c] - a * [nx, ny][c])
                }, |i, j| Some(alpha[i + n[0] * j]));
                let f = d.s.field(d.s.g.tau[0]).unwrap();
                let mut seen = 0;
                for j in 4..n[1] - 4 {
                    for i in 6..n[0] - 6 {
                        let v = f64::from(f[d.s.index(i, j, 0)]);
                        if v >= 0.0 {
                            worst = worst.max((v / tau - 1.0).abs());
                            seen += 1;
                        }
                    }
                }
                assert!(seen >= 6, "{seen} cells with a surface");
                // Compressed, the surface comes in through the sides, where the
                // mesh has no neighbours to take its normal from.
                d.edit(d.s.g.tau[0], |i, _, v| if v >= 0.0 && !(3..n[0] - 3).contains(&i) { tau as f32 } else { v });
            }
            g.below(&format!("{what}, {kind}, steps of {dt} s: age against the exact one"), worst, 0.02);
        }
    }
    g.judge(&[]);
}

#[test]
fn h3_the_surface_carries_its_age() {
    let mut g = Gate::new("H3");
    let (n, h) = ([64, 32, 1], 0.01);
    for (what, slope) in [("level", 0.0f64), ("slope 1/2", 0.5)] {
        let alpha = below(n, [h; 3], |x, _| 0.1034 + slope * (x - 0.32));
        for part in [false, true] {
            let mut d = Driven::new(n, h, &alpha, HOT);
            let young = |i: usize| part && (20..28).contains(&i);
            d.edit(d.s.g.tau[0], |i, _, _| if young(i) { 1.0 } else { 2.0 });
            // 12 cells to the right and 8 up at 0.7 of a cell a step
            let (dt, u, v) = (0.01, 0.7, 0.7 * 2.0 / 3.0);
            let steps = 17;
            for _ in 0..steps {
                d.step(dt, |c, _, _| [u, v][c], |i, j| if j < 4 { Some(1.0) } else if i < 4 && slope == 0.0 { Some(f32::from(j < 10)) } else { None });
            }
            let f = d.s.field(d.s.g.tau[0]).unwrap();
            let old = 2.0 + steps as f64 * dt;
            let (mut lo, mut hi, mut sum, mut at) = (f64::MAX, f64::MIN, 0.0, 0.0);
            for j in 0..n[1] {
                for i in 20..56 {
                    let t = f64::from(f[d.s.index(i, j, 0)]);
                    if t >= 0.0 {
                        (lo, hi) = (lo.min(t), hi.max(t));
                        sum += old - t;
                        at += (old - t) * (i as f64 + 0.5);
                    }
                }
            }
            if part {
                g.below(&format!("{what}: a younger patch, new extremes"), (hi - old).max(old - 1.0 - lo).max(0.0), 1e-5);
                g.below(&format!("{what}: a younger patch, its place, cells from the true one"), (at / sum - 24.0 - steps as f64 * dt * u / h).abs(), 0.5);
            } else {
                g.below(&format!("{what}: a uniform age carried over 12 cells"), (hi - old).max(old - lo), 1e-5);
            }
        }
    }
    g.judge(&[]);
}

#[test]
fn h2_a_column_carried_bodily() {
    let mut g = Gate::new("H2");
    let period = 0.52865;
    let time = 5.0 * period;
    let w = 2.0 * PI / period;
    for mm in [20, 10, 5] {
        let h = 1e-3 * mm as f64;
        for (amplitude, drift) in [(0.0, 0.0), (0.01, 0.0), (0.03, 0.0), (0.0, 0.01), (0.03, 0.02)] {
            let n = [4, (0.3 / h) as usize, 1];
            let y0 = 0.1253;
            let y = |t: f64| amplitude * (w * t).sin() + drift * t;
            for co in [0.5, 1.7] {
                let mut d = Driven::new(n, h, &below(n, [h; 3], |_, _| y0), HOT);
                let steps = ((time * (amplitude * w + drift) / (co * h)).ceil() as usize).max(100);
                let dt = time / steps as f64;
                let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                for m in 0..steps {
                    let v = (y((m + 1) as f64 * dt) - y(m as f64 * dt)) / dt;
                    d.step(dt, |c, _, _| if c == 1 { v } else { 0.0 }, |_, j| (j < 4).then_some(1.0));
                    let th = d.s.field(d.s.g.th[0][0]).unwrap();
                    let a = d.s.field(d.s.g.a[0]).unwrap();
                    for (a, t) in a.iter().zip(&th) {
                        if *a > 1e-6 {
                            (lo, hi) = (lo.min(*t), hi.max(*t));
                        }
                    }
                }
                let cell = h * h * h;
                let ratio = d.control().evaporated * RHO[0] * cell / (half_space(time) * 4.0 * h * h);
                let what = format!("{mm} mm, {:.0} mm up and down, {:.0} mm/s, {steps} steps", 1e3 * amplitude, 1e3 * drift);
                g.below(&format!("{what}: |mass / half space - 1| ({ratio:.4})"), (ratio - 1.0).abs(), 0.03);
                g.below(&format!("{what}: above the warmest of the start, K ({lo:.3} to {hi:.3})"), f64::from(hi) - HOT, 1e-2 * HOT);
            }
        }
    }
    g.judge(&[]);
}

#[test]
fn h2_a_uniform_temperature_stays_uniform() {
    let mut g = Gate::new("H2");
    let n = [50, 40, 1];
    for end in [1.0, 3.0] {
        let mut t = nitrogen([1.0, 0.8, 0.02], n, end);
        t.phase = std::array::from_fn(|i| format!(r#", "cp": {}, "kappa": 1e-14"#, CP[i]));
        t.vof += r#", "motion": { "centre": [0,0,0], "translation": { "x": [ { "amplitude": 0.03, "period": 1.2 } ] } }"#;
        let mut s = Solver::new(t.case(), Options::default()).unwrap();
        let a = below(n, t.case().spacing(), |_, _| 0.4);
        s.set_fractions(&a).unwrap();
        s.set_superheats([&vec![3.0; a.len()], &vec![7.0; a.len()]]).unwrap();
        s.run_to(end, &mut |_| Ok(())).unwrap();
        let a = s.packed(&s.field(s.g.a[0]).unwrap());
        for (ph, was) in [(0, 3.0f32), (1, 7.0)] {
            let th = s.packed(&s.field(s.g.th[0][ph]).unwrap());
            for least in [1e-6, 1e-2] {
                let worst = a.iter().zip(&th).filter(|(a, _)| (if ph == 0 { **a } else { 1.0 - **a }) > least).fold(0.0f32, |m, (_, t)| m.max((t / was - 1.0).abs()));
                g.below(&format!("{end} s, phase {}: off the uniform temperature where more than {least:.0e} of a cell", ph + 1), f64::from(worst), 1e-5);
            }
        }
    }
    g.judge(&[]);
}

/// H6: a tank of a ship's size, sealed, rolling about its long axis, on cells
/// of 200, 100 and 67 mm. No bar: it shows that such a run is possible and
/// what it takes, and how far the mass depends on the mesh. Its boil-off is
/// not to be quoted.
#[test]
#[ignore = "recorded run: up to 12 million cells, no bar"]
fn h6_a_tank_of_a_ships_size() {
    let mut g = Gate::new("H6");
    let (size, depth) = ([20.0, 15.0, 12.0], 9.0);
    let period = 2.0 * PI / first_mode(size[2], depth);
    let time = 10.0 * period;
    let still = half_space(time) * size[0] * size[2];
    for on in [true, false] {
        for m in [1usize, 2, 3] {
            let n = [100 * m, 75 * m, 60 * m];
            let mut t = nitrogen(size, n, time);
            t.vof += &format!(
                r#", "motion": {{ "centre": [10, 7.5, 6], "rampTime": {period}, "rotation": {{ "x": [ {{ "amplitude": 5, "period": {period} }} ] }} }}"#
            );
            let clock = std::time::Instant::now();
            let what = format!("{:.0} mm, {}", 200.0 / m as f64, if on { "smallEddy" } else { "none" });
            let r = go(with_renewal(t.case(), on), Options::default(), &below(n, [0.2 / m as f64; 3], |_, _| depth), HOT);
            let wall = clock.elapsed().as_secs_f64();
            let (q, s) = (r.last(), &r.solver.totals);
            let area = r.heat.iter().zip(&r.rows).skip(1).zip(&r.rows).map(|((q, b), a)| q.area * (b[0] - a[0])).sum::<f64>() / time;
            g.note(&format!(
                "{what}: {} cells, ten periods of {period:.3} s in {wall:.1} s of wall time, {} steps; {:.3} kg, {:.3} of a half space's at rest ({still:.3} kg), \
                 {:.3e} kg/s in the mean; surface {:.3} of the flat one in the mean; layer age {:.3} s at the end; gas speed left out {:.1e} m/s",
                n.iter().product::<usize>(), s.steps, q.evaporated, q.evaporated / still, q.evaporated / time, area / 240.0, q.age, q.left_out
            ));
            r.ledger(&mut g, &what);
        }
    }
}

/// A wall held 1 K warmer, and one with a heat flux: what the liquid takes up
/// by conduction, against the half space and against q t. Nothing moves and
/// there is no surface near.
#[test]
fn walls_give_their_heat() {
    let mut g = Gate::new("walls");
    let (n, h, time, kappa) = ([64usize, 8, 1], 0.01, 40.0, 146.0);
    let size = n.map(|v| v as f64 * h);
    let area = size[1] * size[2];
    let exact = 2.0 * (kappa * RHO[0] * CP[0] * time / PI).sqrt() * area;
    for (what, bc, want) in [
        ("held 1 K above saturation", format!(r#"{{ "type": "fixedValue", "value": {} }}"#, T_SAT + 1.0), exact),
        ("50 W/m2", r#"{ "type": "fixedFluxTemperature", "q": 50 }"#.to_string(), 50.0 * area * time),
    ] {
        let mut t = nitrogen(size, n, time);
        t.phase[0] = format!(r#", "cp": {}, "kappa": {kappa}"#, CP[0]);
        t.first_wall = format!(r#", "T": {bc}"#);
        let r = go(t.case(), Options::default(), &vec![1.0; n.iter().product()], 0.0);
        let q = r.last();
        g.below(&format!("{what}: |heat taken up / exact - 1|"), (q.content[0] / want - 1.0).abs(), 0.01);
        g.below(&format!("{what}: evaporated, of what the heat could"), q.evaporated.abs() * LATENT / want, 1e-6);
    }
    g.judge(&[]);
}

/// K3: the dissipation below the cell and the renewal it makes, in flows whose
/// vorticity is known, under a level and a tilted surface: a shear, eddies
/// (Taylor and Green's), and a potential flow, which has none.
#[test]
fn k3_the_renewal_in_a_known_flow() {
    let mut g = Gate::new("K3");
    let (n, h) = ([64usize, 48, 1], 0.01f64);
    let nu = 1.6e-4 / RHO[0];
    let rate = |w: f64| {
        let eps = (0.17 * h).powi(2) * w.abs().powi(3); // cubes: Delta is h
        0.08 * PI * (eps / nu).sqrt()
    };
    let (u0, k) = (0.3, 2.0 * PI / 0.32);
    type Flow = Box<dyn Fn(usize, f64, f64) -> f64>;
    type Vorticity = Box<dyn Fn(f64, f64) -> f64>;
    let flows: [(&str, Flow, Vorticity); 3] = [
        ("shear", Box::new(|d, _, y| if d == 0 { 5.0 * y } else { 0.0 }), Box::new(|_, _| 5.0)),
        (
            "eddies",
            Box::new(move |d, x, y| u0 * if d == 0 { (k * x).sin() * (k * y).cos() } else { -(k * x).cos() * (k * y).sin() }),
            Box::new(move |x, y| 2.0 * u0 * k * (k * x).sin() * (k * y).sin()),
        ),
        ("potential", Box::new(|d, x, y| if d == 0 { 3.0 * x + 2.0 * y } else { 2.0 * x - 3.0 * y }), Box::new(|_, _| 0.0)),
    ];
    for slope in [0.0, 0.5] {
        for (name, u, w) in &flows {
            let alpha = below(n, [h; 3], |x, _| 0.2434 + slope * (x - 0.32));
            let mut size = nitrogen(n.map(|v| v as f64 * h), n, 1.0);
            size.vof = size.vof.replace("\"model\"", "\"renewal\": \"smallEddy\", \"model\"");
            let mut s = Solver::new(size.case(), Options::default()).unwrap();
            s.set_fractions(&alpha).unwrap();
            s.set_superheats([&vec![2.0; alpha.len()], &vec![0.0; alpha.len()]]).unwrap();
            let d = Driven { s, n, h };
            d.freeze(u);
            d.s.launch("surfaceAge", [2, 6, 1], [32, 8, 1], &[]).unwrap();
            let q = d.s.surface().unwrap();
            // Compared as means over the surface: the eddies' vorticity has
            // zeros, where a relative error says nothing.
            let (mut got, mut want, mut most) = (0.0, 0.0, 0.0f64);
            for j in 1..n[1] - 1 {
                for i in 2..n[0] - 2 {
                    let [area, bt, ..] = q[i + n[0] * j];
                    if area <= 0.0 {
                        continue;
                    }
                    // the first whole cell under it, as the kernel finds it
                    let under = (1..4).find(|m| alpha[i + n[0] * (j - m)] >= 1.0 - 1e-6).unwrap();
                    let (x, y) = ((i as f64 - 31.5) * h, ((j - under) as f64 - 23.5) * h);
                    // the mean of |w|^2 over the edges with liquid all round
                    let whole = |a: usize, b: usize| alpha[a + n[0] * b] >= 1.0 - 1e-6;
                    let (mut w2, mut c) = (0.0, 0.0f64);
                    for (se, so) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (a, b) = (i + se, j - under + so);
                        if whole(a, b) && whole(a - 1, b) && whole(a, b - 1) && whole(a - 1, b - 1) {
                            w2 += w(x + (se as f64 - 0.5) * h, y + (so as f64 - 0.5) * h).powi(2);
                            c += 1.0;
                        }
                    }
                    let by_hand = if c > 0.0 { rate((w2 / c).sqrt()) } else { 0.0 };
                    got += area * bt;
                    want += area * by_hand;
                    most = most.max(bt);
                }
            }
            if *name == "potential" {
                g.below(&format!("slope {slope}, {name}: largest b_t, 1/s, where a shear of 5 1/s has {:.2}", rate(5.0)), most, 1e-3);
            } else {
                g.below(&format!("slope {slope}, {name}: b_t against the value by hand ({want:.4e})"), (got / want - 1.0).abs(), 0.02);
            }
        }
    }
    g.judge(&[]);
}

/// Mass a level surface evaporates from t = 0 to `time` if its layer is `age`
/// old at the start, kg/m2.
fn aged(f: &Fluid, d: [f64; 2], age: f64, time: f64) -> f64 {
    (0..2)
        .map(|i| {
            let a = f.kappa[i] / (f.rho[i] * f.cp[i]);
            2.0 * f.kappa[i] * d[i] / f.latent * ((time + age).sqrt() - age.sqrt()) / (PI * a).sqrt()
        })
        .sum()
}

struct Fluid {
    name: &'static str,
    rho: [f64; 2],
    mu: [f64; 2],
    cp: [f64; 2],
    kappa: [f64; 2],
    t_sat: f64,
    latent: f64,
}

/// Nitrogen, hydrogen and carbon dioxide: round values of the liquid and its
/// vapour near 1 atm (carbon dioxide near 0.7 MPa).
const FLUIDS: [Fluid; 3] = [
    Fluid { name: "LN2", rho: RHO, mu: [1.6e-4, 5.4e-6], cp: CP, kappa: KAPPA, t_sat: T_SAT, latent: LATENT },
    Fluid { name: "LH2", rho: [70.85, 1.338], mu: [1.32e-5, 1.1e-6], cp: [9700.0, 12000.0], kappa: [0.1035, 0.0169], t_sat: 20.3, latent: 4.46e5 },
    Fluid { name: "LCO2", rho: [1155.0, 18.0], mu: [2.2e-4, 1.13e-5], cp: [1970.0, 950.0], kappa: [0.172, 0.0122], t_sat: 223.0, latent: 3.39e5 },
];

fn tank_of(f: &Fluid, size: [f64; 3], cells: [usize; 3], end: f64, more: &str) -> Tank {
    Tank {
        size, cells, end, two_d: cells[2] == 1, rho: f.rho, mu: f.mu,
        phase: std::array::from_fn(|i| format!(r#", "cp": {}, "kappa": {}"#, f.cp[i], f.kappa[i])),
        vof: format!(r#", "phaseChange": {{ "model": "InterfaceHeat", "TSat": {}, "latentHeat": {}{more} }}"#, f.t_sat, f.latent),
        t: Some(f.t_sat),
        ..Tank::default()
    }
}

/// K4: a surface whose layer is 5 s old at the start, liquid and gas.
#[test]
fn k4_a_layer_with_an_age() {
    let mut g = Gate::new("K4");
    let (age, time) = (5.0, 5.0);
    for f in &FLUIDS {
        for mm in [50, 20, 10, 5] {
            for (what, d) in [("liquid 2 K", [2.0, 0.0]), ("gas 20 K", [0.0, 20.0]), ("both", [1.0, -3.0])] {
                let h = 1e-3 * mm as f64;
                let half = (0.08 / h).ceil().max(6.0) as usize;
                let n = [8, 2 * half, 1];
                let size = n.map(|v| v as f64 * h);
                let c = tank_of(f, size, n, time, r#", "initialAge": 5, "renewal": "smallEddy""#).case();
                let mut s = Solver::new(c, Options::default()).unwrap();
                let a = below(n, [h; 3], |_, _| (half as f64 + 0.37) * h);
                s.set_fractions(&a).unwrap();
                s.set_superheats([&vec![d[0] as f32; a.len()], &vec![d[1] as f32; a.len()]]).unwrap();
                let case = s.case.clone();
                let end = s.run_to(time, &mut |_| Ok(())).unwrap();
                let mass = end.evaporated * case.rho[0] * h * h * h / (size[0] * size[2]);
                let want = aged(f, d, age, time);
                g.note(&format!("{:.4} of the exact mass:", mass / want));
                g.below(&format!("{} {mm} mm, {what} from saturation: |mass / exact - 1|", f.name), (mass / want - 1.0).abs(), 0.02);
            }
        }
    }
    // A gas layer of 8 mm on cells of 5: THEORY.md 9.7.
    g.judge(&["LN2 5 mm, gas 20 K from saturation: |mass / exact - 1|"]);
}

/// K1: a sealed tank whose surface breaks. The mass over that at rest, and
/// what makes it: the surface, the renewal under it, and how much of the
/// surface has no whole cell of liquid to sample.
#[test]
fn k1_a_surface_that_breaks() {
    let mut g = Gate::new("K1");
    let known = k1(&mut g, &[24, 48, 96]);
    g.judge(&known.iter().map(String::as_str).collect::<Vec<_>>());
}

#[test]
#[ignore = "recorded run: 144 cells too"]
fn k1_on_a_finer_mesh() {
    let mut g = Gate::new("K1");
    k1(&mut g, &[24, 48, 96, 144]);
}

/// Gives back the rows, all of which are known to miss with the finest mesh.
fn k1(g: &mut Gate, meshes: &[usize]) -> Vec<String> {
    let mut rows = Vec::new();
    for f in &FLUIDS[..2] {
        for on in [true, false] {
            let mut ratios = Vec::new();
            for &nx in meshes {
                let n = [nx, nx * 2 / 3, nx * 2 / 3];
                let mut mass = [0.0; 2];
                for (m, mass) in mass.iter_mut().enumerate() {
                    let mut t = tank_of(f, [1.2, 0.8, 0.8], n, 8.0, "");
                    if m == 1 {
                        t.vof += r#", "motion": { "centre": [0.6, 0, 0.4], "rampTime": 1, "translation": { "z": [ { "amplitude": 0.03, "period": 1.1 } ] },
                            "rotation": { "z": [ { "amplitude": 4, "period": 1.403 } ] } }"#;
                    }
                    let mut s = Solver::new(with_renewal(t.case(), on), Options::default()).unwrap();
                    let a = below(n, [1.2 / nx as f64; 3], |_, _| 0.4);
                    s.set_fractions(&a).unwrap();
                    s.set_superheats([&vec![HOT as f32; a.len()], &vec![0.0; a.len()]]).unwrap();
                    if m == 0 {
                        *mass = s.run_to(8.0, &mut |_| Ok(())).unwrap().evaporated;
                        continue;
                    }
                    let (mut area, mut inverse, mut eps, mut bare, mut wet) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    let nu = f.mu[0] / f.rho[0];
                    for i in 1..=16 {
                        let c = s.run_to(0.5 * i as f64, &mut |_| Ok(())).unwrap();
                        *mass = c.evaporated;
                        if i < 8 {
                            continue;
                        }
                        inverse += c.age.powf(-0.5) * c.area;
                        for q in s.surface().unwrap() {
                            let [a, bt, _, _, sampled] = q;
                            area += a;
                            if sampled > 0.0 { // eps^(1/4), as it enters the flux
                                eps += a * ((bt / (0.08 * PI)).powi(2) * nu).powf(0.25);
                                wet += a;
                            } else {
                                bare += a;
                            }
                        }
                    }
                    let flat = 9.0 * nx as f64 / 1.2 * (n[0] * n[2]) as f64;
                    g.note(&format!(
                        "{} {nx} cells, {}, from 4 to 8 s: area {:.3} of the flat one, age {:.4} s, eps {:.2e} m2/s3 under the surface, {:.0} % of the surface without liquid to sample",
                        f.name, if on { "smallEddy" } else { "none" }, area / flat, (area / inverse).powi(2), (eps / f64::max(wet, 1e-30)).powi(4), 100.0 * bare / area
                    ));
                }
                g.note(&format!("{} {nx} cells, {}: sloshing over rest {:.3}", f.name, if on { "smallEddy" } else { "none" }, mass[1] / mass[0]));
                ratios.push(mass[1] / mass[0]);
            }
            if on {
                for (r, m) in ratios.windows(2).zip(meshes.windows(2)) {
                    let what = format!("{}: {} against {} cells", f.name, m[0], m[1]);
                    g.below(&what, (r[1] / r[0] - 1.0).abs(), 0.25);
                    rows.push(what);
                }
                let (lo, hi) = ratios.iter().fold((f64::MAX, 0.0f64), |m, r| (m.0.min(*r), m.1.max(*r)));
                let what = format!("{}: all meshes", f.name);
                g.below(&what, hi / lo - 1.0, 0.40);
                rows.push(what);
            }
        }
    }
    rows
}

/// A sealed tank at rest on small cells, where a step evaporates less than the
/// pressure's tolerance sees. Before the residual's mean was taken off, 1 run
/// in 10 of these began to move, up to metres a second (THEORY.md 9.5).
#[test]
fn a_sealed_tank_at_rest_stays_at_rest() {
    let mut g = Gate::new("rest");
    let (mut fastest, mut most) = (0.0f64, 0);
    for f in &FLUIDS {
        for h in [5e-3, 2e-3] {
            for part in [0.0, 0.1, 0.37, 0.5, 0.8] {
                let n = [8, 32, 1];
                let c = tank_of(f, n.map(|v| v as f64 * h), n, 5.0, r#", "initialAge": 5"#).case();
                let mut s = Solver::new(c, Options::default()).unwrap();
                let a = below(n, [h; 3], |_, _| (16.0 + part) * h);
                s.set_fractions(&a).unwrap();
                s.set_superheats([&vec![HOT as f32; a.len()], &vec![0.0; a.len()]]).unwrap();
                s.run_to(5.0, &mut |r| {
                    fastest = fastest.max(r.v[18]);
                    Ok(())
                })
                .unwrap();
                most = most.max(s.totals.most_iterations);
            }
        }
    }
    g.note(&format!("at most {most} iterations of the pressure in a step"));
    g.below("largest speed of 30 runs, m/s", fastest, 1e-3);
    g.judge(&[]);
}

/// H1 again with the renewal by small eddies: at rest there are none.
#[test]
fn k4_no_eddies_at_rest() {
    let mut g = Gate::new("K4");
    for (deg, mm) in [(0.0f64, 50), (0.0, 10), (10.0, 20), (30.0, 10)] {
        let h = 1e-3 * mm as f64;
        let n = [16, 20, 1];
        let (size, s) = (n.map(|v| v as f64 * h), deg.to_radians().tan());
        let t = Tank { gravity: [G * s, -G, 0.0], ..nitrogen(size, n, 2.6) };
        let a = below(n, [h; 3], |x, _| 0.49 * size[1] + s * (x - 0.5 * size[0]));
        let [on, off] = [true, false].map(|on| go(with_renewal(t.case(), on), Options::default(), &a, HOT).last().evaporated);
        let exact = half_space(2.6) * size[0] * size[2] / deg.to_radians().cos();
        g.note(&format!("{deg} degrees, {mm} mm: smallEddy over none {:.5}", on / off));
        g.below(&format!("{deg} degrees, {mm} mm, smallEddy: |mass / half space - 1|"), (on / exact - 1.0).abs(), if deg > 0.0 { 0.03 } else { 0.02 });
    }
    g.judge(&[]);
}
