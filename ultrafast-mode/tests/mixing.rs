// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Waves that do not break mix the layer under them (THEORY.md 9.10): M1 a
//! layer at rest whose diffusivity jumps, M2 a diffusivity that holds against a
//! liquid that conducts as much better, M3 waves that do not mix, M4 waves that
//! do, M5 a surface that breaks, M6 the gas keeps the age it had, M7 waves whose
//! height at the wall is measured there, in round tanks.

mod common;

use std::f64::consts::PI;
use std::path::Path;

use common::*;
use ofgpu_ultrafast::abi::Row;
use ofgpu_ultrafast::case::Case;
use ofgpu_ultrafast::history::{columns, heat_columns, HeatRow};
use ofgpu_ultrafast::solver::{Options, Solver};

const WAVES: &str = r#", "mixing": "waves""#;

fn on(mut c: Case, mixing: bool) -> Case {
    c.heat.as_mut().expect("a case with phase change").mixing = mixing;
    c
}

/// A run in which the test gives the diffusivity of every stretch of time.
struct Held {
    s: Solver,
    rows: Vec<Row>,
}

impl Held {
    /// Liquid and gas at `th` above saturation. Without a first natural frequency
    /// the device never works the diffusivity out, and keeps what it is given.
    fn new(case: Case, alpha: Option<&[f32]>, th: [f64; 2]) -> Self {
        let mut s = Solver::new(case, Options::default()).expect("the solver starts");
        if let Some(a) = alpha {
            s.set_fractions(a).expect("the fractions");
            s.set_superheats(th.map(|t| vec![t as f32; a.len()]).each_ref().map(|v| &v[..])).expect("the temperatures");
        }
        s.g.w1 = 0.0;
        s.push_globals().unwrap();
        let first = s.initial_row().expect("the first row");
        Self { s, rows: vec![first] }
    }
    fn go(&mut self, mix: f64, until: f64) -> &mut Self {
        let mut c = self.s.control().unwrap();
        c.mix = mix as f32;
        self.s.write_control(&c).unwrap();
        let rows = &mut self.rows;
        self.s.run_to(until, &mut |r| { rows.push(*r); Ok(()) }).expect("the run");
        self
    }
    fn heat(&self) -> Vec<HeatRow> {
        self.rows.iter().map(|r| heat_columns(&self.s.case, r, 1.0).unwrap()).collect()
    }
    /// Gone into the vapour by the time `t`, kg.
    fn mass(&self, t: f64) -> f64 {
        let m = self.heat();
        let i = self.rows.partition_point(|r| r.v[0] < t).clamp(1, self.rows.len() - 1);
        let (a, b) = (self.rows[i - 1].v[0], self.rows[i].v[0]);
        m[i - 1].evaporated + (m[i].evaporated - m[i - 1].evaporated) * (t - a) / (b - a)
    }
}

/// M1. The heat that a half space of the diffusivity Nu(t) a gives by the time t is
/// that of a constant a by the integral of Nu: exact, whatever Nu does.
#[test]
fn m1_a_diffusivity_that_jumps() {
    let mut g = Gate::new("M1");
    let f = &FLUIDS[0];
    let a = f.kappa[0] / (f.rho[0] * f.cp[0]);
    // Nu and the time it holds to; the last layer is thicker than a small cell.
    for (what, stretches) in [("8", [(1.0, 1.3), (8.0, 2.6), (1.0, 5.2)]), ("50", [(1.0, 2.0), (50.0, 10.0), (1.0, 20.0)])] {
        for mm in [5usize, 10, 20, 50] {
            let h = 1e-3 * mm as f64;
            let n = [8, if mm >= 20 { 12 } else { 24 }, 1];
            let size = [8.0 * h, n[1] as f64 * h, h];
            let alpha = below(n, [h; 3], |_, _| ((n[1] / 2) as f64 + 0.1) * h);
            let mut r = Held::new(on(tank_of(f, size, n, 20.0, "").case(), true), Some(&alpha), [HOT, 0.0]);
            stretches.iter().for_each(|(mix, until)| { r.go(*mix, *until); });
            let clock = |t: f64| stretches.iter().fold((0.0, 0.0), |(s, from), (mix, to)| (s + mix * (t.min(*to) - from).max(0.0), *to)).0;
            let exact = |t: f64| 2.0 * f.kappa[0] * HOT * (clock(t) / (PI * a)).sqrt() / f.latent * size[0] * size[2];
            let mut from = 0.0;
            for (i, (mix, to)) in stretches.into_iter().enumerate() {
                let what = format!("Nu {what}, {mm} mm, to {to} s at {mix}");
                g.below(&format!("{what}: heat so far"), (r.mass(to) / exact(to) - 1.0).abs(), 0.02);
                for part in [0.0, 0.5] { // the flux after the change, and in the middle
                    let (t0, t1) = (from + part * (to - from), from + (part + 0.2) * (to - from));
                    if i > 0 || part > 0.0 {
                        g.below(&format!("{what}: flux from {t0:.2} to {t1:.2} s"), ((r.mass(t1) - r.mass(t0)) / (exact(t1) - exact(t0)) - 1.0).abs(), 0.02);
                    }
                }
                from = to;
            }
        }
    }
    g.judge(&[]);
}

/// M2. In a box, a round tank and both of them shut: held at Nu, the run is that of
/// a liquid whose conductivity is Nu times as large.
#[test]
fn m2_a_liquid_that_conducts_as_much_better() {
    let mut g = Gate::new("M2");
    let nu = 8.0;
    let case = |round: bool, shut: bool, better: f64| {
        let f = &FLUIDS[1];
        let f = Fluid { kappa: [f.kappa[0] * better, f.kappa[1]], name: "", ..*f };
        let mut t = tank_of(&f, [0.3; 3], [24; 3], 5.0, WAVES);
        (t.two_d, t.t) = (false, Some(f.t_sat + 1.0));
        t.regions = r#"{ "box": { "min": [-1,-1,-1], "max": [2,0.14,2] }, "alpha": 1 }"#.into();
        if round {
            t.vof += r#", "tank": { "shape": "sphere", "centre": [0.15, 0.15, 0.15], "radius": 0.15 }"#;
        }
        if shut {
            t.vof += r#", "gasSpace": { "pressure": 101325 }"#;
        }
        t.case()
    };
    for (round, shut) in [(false, false), (true, false), (false, true), (true, true)] {
        let what = format!("{}, {}", if round { "sphere" } else { "box" }, if shut { "shut" } else { "at one pressure" });
        let [a, b, none] = [(nu, 1.0), (1.0, nu), (1.0, 1.0)].map(|(mix, better)| {
            let mut r = Held::new(case(round, shut, better), None, [0.0; 2]);
            r.go(mix, 5.0);
            r.heat()[r.rows.len() - 1]
        });
        g.above(&format!("{what}: the liquid's evaporation over that without"), a.evaporated / none.evaporated, 1.5);
        g.below(&format!("{what}: evaporated"), (a.evaporated / b.evaporated - 1.0).abs(), 1e-4);
        g.below(&format!("{what}: the liquid's heat"), (a.liquid_heat / b.liquid_heat - 1.0).abs(), 1e-3);
        // The same flux of a liquid that conducts Nu times less takes a layer Nu times younger.
        g.below(&format!("{what}: age of a still layer of that flux"), (a.age * nu / b.age - 1.0).abs(), 1e-3);
    }
    g.judge(&[]);
}

/// A 2-D tank of nitrogen with a wave `high` mm high at the start, swayed at `off`
/// times its first frequency.
struct Sway { w: f64, depth: f64, nx: usize, high: f64, mm: f64, periods: f64, off: f64 }
impl Sway {
    fn period(&self) -> f64 {
        let k = PI / self.w;
        2.0 * PI / (G * k * (k * self.depth).tanh()).sqrt()
    }
    fn run(&self, mixing: bool) -> (Run, Vec<HeatRow>) {
        let (f, h) = (&FLUIDS[0], self.w / self.nx as f64);
        let n = [self.nx, self.nx, 1];
        let mut t = tank_of(f, [self.w, self.w, h], n, self.periods * self.period(), "");
        t.vof += &format!(
            r#", "motion": {{ "centre": [0,0,0], "rampTime": {}, "translation": {{ "x": [ {{ "amplitude": {}, "period": {} }} ] }} }}"#,
            2.0 * self.period(), 1e-3 * self.mm, self.period() / self.off
        );
        let r = run(on(t.case(), mixing), Options::default(), Some(&below(n, [h; 3], |x, _| self.depth + 1e-3 * self.high * (PI * x / self.w).cos())));
        let heat = r.raw.iter().map(|q| heat_columns(&r.solver.case, q, r.rows[0][10]).unwrap()).collect();
        (r, heat)
    }
}

/// M3. Under the waves of W3, below the critical Reynolds number, nothing changes.
#[test]
fn m3_waves_that_do_not_mix() {
    let mut g = Gate::new("M3");
    for (nx, mm) in [(25, 1.0), (50, 1.0)] {
        let t = Sway { w: 0.2, depth: 0.12, nx, high: 0.0, mm, periods: 20.0, off: 0.8 };
        let [(a, x), (_, y)] = [true, false].map(|m| t.run(m));
        g.below(&format!("{nx} cells: largest Nu"), a.raw.iter().fold(0.0, |m, r| m.max(r.v[65])), 1.0);
        g.above(&format!("{nx} cells: least Nu"), a.raw.iter().fold(9.0, |m, r| m.min(r.v[65])), 1.0);
        g.below(&format!("{nx} cells: evaporated, on against off"), (x[x.len() - 1].evaporated / y[y.len() - 1].evaporated - 1.0).abs(), 1e-3);
    }
    g.judge(&[]);
}

/// M4. A wave whose height the centroid tells, left to itself or driven beside
/// its own frequency: the Nu the solver uses against the law's, and the mass
/// against the integral of that Nu.
#[test]
fn m4_waves_that_do() {
    let mut g = Gate::new("M4");
    let (w, depth) = (1.0, 0.5);
    let f = &FLUIDS[0];
    let a = f.kappa[0] / (f.rho[0] * f.cp[0]);
    let (nu, pr) = (f.mu[0] / f.rho[0], f.mu[0] * f.cp[0] / f.kappa[0]);
    let mut masses = Vec::new();
    for (nx, high, mm, off) in [(25, 25.0, 0.0, 1.0), (50, 25.0, 0.0, 1.0), (100, 25.0, 0.0, 1.0), (50, 0.0, 6.0, 0.8), (50, 0.0, 6.0, 1.25)] {
        let t = Sway { w, depth, nx, high, mm, periods: 16.0, off };
        let what = if mm > 0.0 { format!("{nx} cells, driven at {off} of its frequency") } else { format!("{nx} cells, left to itself") };
        let (r, heat) = t.run(true);
        let omega = 2.0 * PI / t.period();
        let from = 8.0 * t.period();
        let late = || (0..r.rows.len()).filter(|i| r.rows[*i][0] > from);
        let mean = |f: &dyn Fn(usize) -> f64| late().map(|i| f(i) * r.raw[i].v[15]).sum::<f64>() / late().map(|i| r.raw[i].v[15]).sum::<f64>();
        // The mean square of the height is half b^2.
        let b2 = 2.0 * mean(&|i| ((r.rows[i][11] - 0.5 * w) * (PI / w).powi(2) * w * depth / 2.0).powi(2));
        let (law, used) = ((off * omega * b2 / nu / 4.0e3).powf(0.69) * pr.cbrt(), mean(&|i| r.raw[i].v[65]));
        g.note(&format!("{what}: a wave of {:.1} mm, Nu {used:.2}, the law's {law:.2}; it broke for {} s", 1e3 * b2.sqrt(), heat[heat.len() - 1].broke));
        g.above(&format!("{what}: the law's Nu"), law, 1.5);
        g.below(&format!("{what}: Nu against the law's"), (used / law - 1.0).abs(), if mm > 0.0 { 0.25 } else { 0.05 });
        let clock: f64 = r.raw.iter().map(|q| q.v[65] * q.v[15]).sum();
        let exact = 2.0 * f.kappa[0] * HOT * (clock / (PI * a)).sqrt() / f.latent * w * (w / nx as f64);
        let mass = heat[heat.len() - 1].evaporated;
        g.below(&format!("{what}: mass against that Nu's"), (mass / exact - 1.0).abs(), 0.03);
        if mm == 0.0 {
            masses.push(mass * nx as f64);
        }
    }
    g.below("masses on three meshes: spread", masses.iter().fold(0.0f64, |m, v| m.max(*v)) / masses.iter().fold(f64::MAX, |m, v| m.min(*v)) - 1.0, 0.05);
    g.judge(&[]);
}

/// M5. While the surface breaks the law of 9.4 has it alone.
#[test]
fn m5_a_surface_that_breaks() {
    let mut g = Gate::new("M5");
    let (r, heat) = Sway { w: 1.0, depth: 0.5, nx: 50, high: 0.0, mm: 40.0, periods: 8.0, off: 1.0 }.run(true);
    let after = (1..heat.len()).filter(|i| heat[i - 1].breaking > 0.0).map(|i| r.raw[i].v[65]);
    let (count, most) = after.fold((0, 0.0f64), |(n, m), v| (n + 1, m.max(v)));
    g.above("steps after one that broke", count as f64, 100.0);
    g.below("their largest Nu", most, 1.0);
    g.above("the largest Nu before", r.raw.iter().fold(0.0, |m, q| m.max(q.v[65])), 1.5);
    g.judge(&[]);
}

/// M6. The law is the liquid's: in a tank at one pressure the gas's layer goes on
/// with its own age.
#[test]
fn m6_the_gas_keeps_its_age() {
    let mut g = Gate::new("M6");
    let n = [8, 24, 1];
    let alpha = below(n, [5e-3; 3], |_, _| 60.5e-3);
    let [a, b] = [8.0, 1.0].map(|mix| {
        let mut r = Held::new(on(tank_of(&FLUIDS[0], [0.04, 0.12, 5e-3], n, 5.0, "").case(), true), Some(&alpha), [0.0, 20.0]);
        r.go(mix, 5.0);
        r.heat()[r.rows.len() - 1]
    });
    g.above("evaporated by the gas's heat, mg", 1e6 * b.evaporated, 0.1);
    g.below("evaporated, Nu 8 against 1", (a.evaporated / b.evaporated - 1.0).abs(), 1e-3);
    g.judge(&[]);
}

/// M7. A wave left to itself in round tanks: the Nu the solver uses, from the
/// liquid's energy and the shape of the tank's first mode (THEORY.md 12.4),
/// against the law's with the height that the liquid has at the wall.
#[test]
fn m7_round_tanks() {
    let mut g = Gate::new("M7");
    let f = &FLUIDS[0];
    let (nu, pr) = (f.mu[0] / f.rho[0], f.mu[0] * f.cp[0] / f.kappa[0]);
    let high = 0.025;
    // J1(1.8412 s)/J1(1.8412), s the radius over the wall's
    let bessel = |s: f64| 1.8412 * s * (1.0 - (1.8412 * s).powi(2) / 8.0 + (1.8412 * s).powi(4) / 192.0 - (1.8412 * s).powi(6) / 9216.0) / 2.0 / 0.581_87;
    for (what, axis, size, cells, level) in [("upright cylinder", "y", [1.0, 0.75, 1.0], [32, 24, 32], 0.5), ("lying cylinder, along it", "x", [1.0, 0.5, 0.5], [48, 24, 24], 0.25)] {
        let r = 0.5 * size[2];
        let h: [f64; 3] = std::array::from_fn(|d| size[d] / cells[d] as f64);
        let long = size[if axis == "x" { 0 } else { 1 }];
        let mut t = tank_of(f, size, cells, 1.0, WAVES);
        t.vof += &format!(r#", "tank": {{ "shape": "cylinder", "axis": "{axis}", "centre": {:?}, "radius": {r}, "length": {long}, "heads": "flat" }}"#, size.map(|v| 0.5 * v));
        let alpha = below(cells, h, |x, z| {
            let q = (x - 0.5).hypot(z - r);
            level + high * if axis == "x" { (PI * x).cos() } else { bessel((q / r).min(1.1)) * (x - 0.5) / q.max(1e-9) }
        });
        let mut s = Solver::new(t.case(), Options::default()).unwrap();
        s.set_fractions(&alpha).unwrap();
        s.set_superheats([&vec![HOT as f32; alpha.len()], &vec![0.0; alpha.len()]]).unwrap();
        let first = s.initial_row().unwrap();
        let v = columns(&s.case, &first)[10];
        let omega = s.case.still(v).0;
        let share = s.packed(&s.field(s.g.cap).unwrap());
        // the column at the wall, in the middle: how high the liquid stands in it
        let at = |j: usize| cells[0] * (j + cells[1] * (cells[2] / 2));
        let mut wall: Vec<[f64; 2]> = Vec::new();
        let (mut used, mut time, mut last) = (0.0, 0.0, first);
        for i in 0..16 * 24 {
            s.run_to(f64::from(i + 1) / 24.0 * 2.0 * PI / omega, &mut |r| {
                if i >= 8 * 24 { used += r.v[65] * r.v[15]; time += r.v[15]; }
                last = *r;
                Ok(())
            }).unwrap();
            if i >= 8 * 24 {
                let a = s.packed(&s.liquid().unwrap().iter().map(|v| *v as f32).collect::<Vec<_>>());
                let open = share[at(cells[1] / 2)];
                wall.push([(0..cells[1]).map(|j| f64::from(a[at(j)] / open)).sum::<f64>() * h[1], 0.0]);
            }
        }
        let mean = wall.iter().map(|w| w[0]).sum::<f64>() / wall.len() as f64;
        let b2 = 2.0 * wall.iter().map(|w| (w[0] - mean).powi(2)).sum::<f64>() / wall.len() as f64;
        let (law, used) = ((omega * b2 / nu / 4.0e3).powf(0.69) * pr.cbrt(), used / time);
        g.note(&format!("{what}: {:.1} mm at the wall, Nu {used:.2}, the law's {law:.2}; the square at the wall {:.3} of the mean", 1e3 * b2.sqrt(), s.case.at_rest(v).2));
        g.above(&format!("{what}: the law's Nu"), law, 1.5);
        g.below(&format!("{what}: Nu against the law's"), (used / law - 1.0).abs(), 0.1);
        g.below(&format!("{what}: time it broke, s"), heat_columns(&s.case, &last, v).unwrap().broke, 0.0);
    }
    g.judge(&[]);
}

/// The option, what it needs, and its column, the last of all.
#[test]
fn the_option_and_its_column() {
    let text = |more: &str| {
        let t = tank_of(&FLUIDS[0], [1.0, 1.0, 0.1], [10, 10, 1], 1.0, "");
        let c = t.case();
        assert!(!c.heat.unwrap().mixing, "off unless it is asked for");
        std::panic::catch_unwind(|| tank_of(&FLUIDS[0], [1.0, 1.0, 0.1], [10, 10, 1], 1.0, more).case().heat.unwrap().mixing)
    };
    assert!(text(WAVES).unwrap());
    assert!(!text(r#", "mixing": "none""#).unwrap());
    for (more, says) in [(r#", "mixing": "eddies""#, "\"waves\" and \"none\""), (r#", "mixing": "waves", "renewal": "none""#, "\"renewal\": \"breaking\"")] {
        let e = text(more).unwrap_err();
        let said = e.downcast_ref::<String>().unwrap();
        assert!(said.contains("vof.phaseChange.mixing") && said.contains(&says.replace('"', "\\\"")), "{said}");
    }
    let dir = std::env::temp_dir().join(format!("ofgpu_mixing_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (mixing, last) in [(true, "layerMixing"), (false, "breakingRatio")] {
        let c = on(tank_of(&FLUIDS[0], [1.0, 1.0, 0.1], [10, 10, 1], 1.0, "").case(), mixing);
        let mut h = ofgpu_ultrafast::history::History::create(Path::new(&dir), &c).unwrap();
        let mut r = Row { v: [0.0; 66] };
        r.v[65] = 2.5;
        h.row(&c, &r, 0.5).unwrap();
        h.close().unwrap();
        let text = std::fs::read_to_string(dir.join("tankHistory.csv")).unwrap();
        let v: Vec<Vec<&str>> = text.lines().map(|l| l.split(',').collect()).collect();
        assert_eq!(v[0].len(), v[1].len());
        assert_eq!(*v[0].last().unwrap(), last);
        assert!(!mixing || *v[1].last().unwrap() == "2.5e0");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
