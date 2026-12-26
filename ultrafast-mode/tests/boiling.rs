// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gates of boiling at a wall (THEORY.md 17): W4, the curve the device has
//! against the correlations worked out here, and against the figures and the
//! measurements of the report they are from; B2, a wall that cools through all
//! branches against the same curve integrated here; B4, an open tank's balance,
//! and vapour under a roof; the refusals; the graph against the kernels one by
//! one. B3, sealed rolling tanks, is in closed.rs.

mod common;

use std::f64::consts::PI;
use std::path::Path;

use common::Gate;
use ofgpu_ultrafast::case::Case;
use ofgpu_ultrafast::abi::Row;
use ofgpu_ultrafast::history::{boiled, columns, gas_columns, heat_columns, skin_columns};
use ofgpu_ultrafast::saturation::{Fluid, Saturated};
use ofgpu_ultrafast::solver::{Options, Solver};

const G0: f64 = 9.80;
const ATM: f64 = 101325.0;

/// The correlations as their sources print them (THEORY.md 17.1), W/m2.
struct Curve {
    f: Fluid,
    s: Saturated,
    g: f64,
}

impl Curve {
    fn new(f: Fluid, p: f64, g: f64) -> Self {
        Self { f, s: f.at_pressure(p).unwrap(), g }
    }
    /// NBS TN 317 (2.1): h L/k = 3.25e-4 (q cp rho L/(lambda rho_v k))^0.6
    /// (g (rho/mu)^2 L^3)^0.125 (P/sqrt(sigma g rho))^0.7, solved for q by bisection.
    fn nucleate(&self, dt: f64) -> f64 {
        let (l, v, s) = (self.s.liquid, self.s.vapour, &self.s);
        let len = (s.sigma / (G0 * l.rho)).sqrt();
        let h = |q: f64| {
            l.kappa / len * 3.25e-4 * (q * l.cp * l.rho * len / (s.latent * v.rho * l.kappa)).powf(0.6)
                * (G0 * (l.rho / l.mu).powi(2) * len.powi(3)).powf(0.125) * (s.p / (s.sigma * G0 * l.rho).sqrt()).powf(0.7)
        };
        let (mut a, mut b) = (1e-6f64, 1e9f64);
        for _ in 0..200 {
            let m = (a * b).sqrt();
            if m < h(m) * dt { a = m } else { b = m }
        }
        a
    }
    /// (2.2).
    fn peak(&self) -> f64 {
        let (l, v) = (self.s.liquid.rho, self.s.vapour.rho);
        0.16 * self.s.latent * v.sqrt() * (self.s.sigma * self.g * (l - v)).powf(0.25)
    }
    /// (2.3) and (2.4), a large wall.
    fn film(&self, dt: f64) -> f64 {
        let v = self.f.vapour(self.s.p, self.s.t + 0.5 * dt).unwrap();
        let less = self.s.liquid.rho - v.rho;
        let l = (self.s.latent + 0.34 * v.cp * dt).powi(2) / self.s.latent;
        let left = (self.s.sigma / (self.g * less)).powf(0.125) * (v.mu * dt / (v.kappa.powi(3) * v.rho * less * self.g * l)).powf(0.25);
        0.37 / left * dt
    }
    /// Lienhard and Dhir (3).
    fn least(&self) -> f64 {
        let (l, v) = (self.s.liquid.rho, self.s.vapour.rho);
        self.s.latent * v * 0.09 * (self.s.sigma * self.g * (l - v) / (l + v).powi(2)).powf(0.25)
    }
    /// The superheats of the peak and of the least flux.
    fn ends(&self) -> [f64; 2] {
        let root = |f: &dyn Fn(f64) -> f64, want: f64| {
            let (mut a, mut b) = (0.01, 300.0);
            for _ in 0..100 {
                let m = 0.5 * (a + b);
                if f(m) < want { a = m } else { b = m }
            }
            a
        };
        [root(&|t| self.nucleate(t), self.peak()), root(&|t| self.film(t), self.least())]
    }
    fn flux(&self, dt: f64, [a, b]: [f64; 2]) -> f64 {
        if dt <= a {
            self.nucleate(dt)
        } else if dt >= b {
            self.film(dt)
        } else {
            (self.peak().ln() + (dt / a).ln() / (b / a).ln() * (self.least() / self.peak()).ln()).exp()
        }
    }
}

/// A tank of a fluid by its name with walls that boil.
struct Pool {
    fluid: Fluid,
    p: f64,
    size: [f64; 3],
    cells: [usize; 3],
    level: f64,
    /// K over saturation, of the liquid at the start.
    warm: f64,
    gravity: [f64; 3],
    floor: String,
    others: String,
    open: bool,
    change: String,
    more: String,
    end: f64,
}

impl Pool {
    fn new(fluid: Fluid, size: [f64; 3], cells: [usize; 3], level: f64, end: f64) -> Self {
        Self {
            fluid, p: ATM, size, cells, level, warm: 0.0, gravity: [0.0, -G0, 0.0], floor: String::new(), others: String::new(), open: false,
            change: r#", "boiling": "poolBoiling""#.into(), more: String::new(), end,
        }
    }
    fn text(&self) -> String {
        let ([a, b, c], [nx, ny, nz], t) = (self.size, self.cells, self.fluid.at_pressure(self.p).unwrap().t);
        let of = |t: &str| if t.is_empty() { String::new() } else { format!(r#", "T": {{ {t} }}"#) };
        format!(
            r#"{{ "name": "pool",
            "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0,0,0], "max": [{a},{b},{c}] }}, "cells": [{nx},{ny},{nz}],
              "boundaries": {{ "xmin": "x0", "xmax": "x1", "ymin": "floor", "ymax": "top", "zmin": "z0", "zmax": "z1" }} }},
            "physics": {{ "gravity": {:?}, "buoyancy": "densityRatio" }},
            "vof": {{ "fluid": "{}", "pressure": {}, "phaseChange": {{ "model": "InterfaceHeat"{} }} {} }},
            "patches": [ {{ "match": "floor", "kind": "wall"{} }}, {{ "match": "top", {} }}, {{ "match": ".*", "kind": "wall"{} }} ],
            "initial": {{ "U": [0,0,0], "p": 0, "alpha": 0, "T": {t}, "regions": [
              {{ "box": {{ "min": [-1,-1,-1], "max": [9,{},9] }}, "alpha": 1, "T": {} }} ] }}, "run": {{ "endTime": {} }} }}"#,
            self.gravity, self.fluid.name(), self.p, self.change, self.more, of(&self.floor),
            if self.open { r#""kind": "open", "p": { "type": "fixedValue", "value": 0 }"#.into() } else { format!(r#""kind": "wall"{}"#, of(&self.others)) },
            of(&self.others), self.level, t + self.warm, self.end
        )
    }
    fn parse(&self) -> Result<Case, String> {
        Case::parse(&self.text(), Path::new(".")).map_err(|e| e.to_string())
    }
    fn case(&self) -> Case {
        self.parse().expect("the test's case")
    }
}

fn warm(t: f64) -> String {
    format!(r#""type": "fixedValue", "value": {t}"#)
}

#[test]
fn w4_the_curve_on_the_device() {
    let mut g = Gate::new("W4");
    for f in [Fluid::Nitrogen, Fluid::Parahydrogen] {
        let mut t = Pool::new(f, [0.1; 3], [4; 3], 0.05, 1.0);
        t.floor = warm(100.0);
        let s = Solver::new(t.case(), Options::default()).unwrap();
        let start = f.at_pressure(ATM).unwrap().t;
        let mut asked = Vec::new();
        for (p, gravity) in [(ATM, G0), (1.5e5, G0), (ATM, 3.0), (ATM, 20.0)] {
            let c = Curve::new(f, p, gravity);
            let e = c.ends();
            // nucleate twice, between, near the least, film
            for dt in [0.3 * e[0], 0.9 * e[0], (e[0] * e[1]).sqrt(), 1.2 * e[1], 150.0] {
                asked.push((dt, p, gravity, c.flux(dt, e), c.s.t - start, e));
            }
        }
        let got = s.curve(&asked.iter().map(|a| [a.0 as f32, a.1 as f32, a.2 as f32]).collect::<Vec<_>>()).unwrap();
        let mut sat = 0.0f64;
        for (a, d) in asked.iter().zip(got.chunks(4)) {
            g.below(&format!("{}, {:.0} Pa, {} m/s2, {:.2} K: {:.4e} W/m2", f.name(), a.1, a.2, a.0, a.3), (f64::from(d[0]) / a.3 - 1.0).abs(), 1e-2);
            sat = sat.max((f64::from(d[1]) - a.4).abs());
        }
        g.below(&format!("{}: saturation at the pressure, K", f.name()), sat, 2e-3);
    }
    g.judge(&[]);
}

/// What the report the curve is from draws and marks at 1 atm: its figures 2.2
/// (nitrogen) and 2.3 (hydrogen), read off the scan to some 5 %.
#[test]
fn w4_against_the_report_and_measurements() {
    let mut g = Gate::new("W4 figures");
    let n = Curve::new(Fluid::Nitrogen, ATM, G0);
    println!("nitrogen, critical flux at 1 atm: {:.4e} W/m2", n.peak());
    assert!((1.6e5..2.0e5).contains(&n.peak()));
    struct Seen {
        f: Fluid,
        peak: f64,
        line: [f64; 2],
        least: [f64; 2],
        film: [[f64; 2]; 2],
        measured: &'static [f64],
    }
    for s in [
        Seen { f: Fluid::Nitrogen, peak: 2.0e5, line: [1.32, 1e3], least: [44.0, 7.3e3], film: [[100.0, 1.6e4], [300.0, 4.6e4]], measured: &[2.2e5, 2.0e5, 1.55e5, 1.25e5, 0.83e5] },
        Seen { f: Fluid::Parahydrogen, peak: 8.8e4, line: [0.185, 1e2], least: [23.5, 6.8e3], film: [[100.0, 3.0e4], [300.0, 1.05e5]], measured: &[9.8e4, 5.0e4] },
    ] {
        let (c, name) = (Curve::new(s.f, ATM, G0), s.f.name());
        let mut near = |what: &str, a: f64, b: f64, bar: f64| {
            println!("{name}, {what}: {a:.4e}, the figure's {b:.3e}, {:+.0} %", 100.0 * (a / b - 1.0));
            g.below(&format!("{name}, {what}"), (a / b - 1.0).abs(), bar);
        };
        near("critical flux", c.peak(), s.peak, 0.1);
        near("nucleate line", c.nucleate(s.line[0]), s.line[1], 0.25);
        near("least flux", c.least(), s.least[1], 0.1);
        near("superheat of the least flux", c.ends()[1], s.least[0], 0.25);
        for [t, q] in s.film {
            near(&format!("film at {t} K"), c.film(t), q, 0.15);
        }
        println!("{name}: critical fluxes measured, W/m2: {:?}", s.measured);
    }
    // THEORY.md 17.1 states these.
    g.judge(&[
        "nitrogen, least flux",
        "nitrogen, superheat of the least flux",
        "nitrogen, film at 100 K",
        "nitrogen, film at 300 K",
        "parahydrogen, superheat of the least flux",
        "parahydrogen, film at 100 K",
    ]);
}

/// A floor of finite heat, insulated outside, under saturated liquid: against
/// C dT/dt = -max(conduction, curve), film and transition alone, integrated here.
#[test]
fn b2_a_wall_that_cools_through_all_branches() {
    let mut g = Gate::new("B2");
    let level = 0.08;
    for (f, over, heat, dt, end) in [
        (Fluid::Nitrogen, 30.0, 500.0, 2e-3, 1.0),
        (Fluid::Nitrogen, 30.0, 20000.0, 1e-2, 12.0),
        (Fluid::Nitrogen, 100.0, 5000.0, 1e-2, 40.0),
        (Fluid::Parahydrogen, 30.0, 300.0, 1e-3, 1.0),
        (Fluid::Parahydrogen, 60.0, 3000.0, 1e-2, 15.0),
    ] {
        let at = f.at_pressure(ATM).unwrap();
        let mut t = Pool::new(f, [0.04, 0.12, 0.04], [4, 12, 4], level, end);
        t.floor = format!(r#""type": "zeroGradient", "wall": {{ "rhoCpDelta": {heat}, "TStart": {} }}"#, at.t + over);
        let mut s = Solver::new(t.case(), Options { max_dt: dt, ..Options::default() }).unwrap();
        let case = s.case.clone();
        let mut seen = Vec::new();
        let mut last = None;
        s.run_to(end, &mut |r| {
            seen.push([r.v[0], skin_columns(&case, r).unwrap().1.unwrap()]);
            last = Some(*r);
            Ok(())
        })
        .unwrap();
        // the liquid is at the surface's saturation; the floor boils at its depth's
        let c = Curve::new(f, ATM + at.liquid.rho * G0 * level, G0);
        let ends = c.ends();
        let lift = c.s.t - at.t;
        let e = (at.liquid.kappa * at.liquid.rho * at.liquid.cp).sqrt();
        // From the wetting on, conduction by the wall's history: e/sqrt(pi) of
        // the sum of dT/sqrt(t - s). Heun's steps, `fine` times as many.
        let cooled = |fine: f64| {
            let (mut time, mut x) = (0.0, at.t + over - c.s.t);
            let mut path = vec![[0.0, x + c.s.t]];
            let mut wet: Vec<[f64; 2]> = Vec::new();
            while time < end - 1e-9 {
                let flux = |time: f64, x: f64| {
                    if x > ends[0] { return c.flux(x, ends) }
                    let mut q = 0.0;
                    if let Some(w) = wet.first() {
                        q = (w[1] + lift) / (time - w[0]).max(1e-9).sqrt();
                        for w in wet.windows(2) {
                            q += (w[1][1] - w[0][1]) / (time - 0.5 * (w[0][0] + w[1][0])).sqrt();
                        }
                    }
                    let q = (e / PI.sqrt() * q).min(c.peak());
                    if x > 0.0 { q.max(c.flux(x, ends)) } else { q }
                };
                let q = flux(time, x);
                let step = (end / 1000.0).min(0.02 * x.abs().max(0.1) * heat / q.abs().max(1e-9)) / fine;
                let step = step.min(end - time);
                let q = 0.5 * (q + flux(time + step, x - q * step / heat));
                x -= q * step / heat;
                time += step;
                if x <= ends[0] { wet.push([time, x]) }
                path.push([time, x + c.s.t]);
            }
            path
        };
        let path = cooled(2.0);
        let coarse = cooled(1.0);
        let on = |path: &[[f64; 2]], t: f64| {
            let i = path.partition_point(|p| p[0] < t).clamp(1, path.len() - 1);
            let (a, b) = (path[i - 1], path[i]);
            a[1] + (t - a[0]) / (b[0] - a[0]) * (b[1] - a[1])
        };
        let (mut worst, mut when, mut own) = (0.0f64, 0.0, 0.0f64);
        for r in &seen {
            own = own.max((on(&coarse, r[0]) - on(&path, r[0])).abs());
            let d = (r[1] - on(&path, r[0])).abs();
            if d > worst { (worst, when) = (d, r[0]) }
        }
        let name = format!("{}, {over} K above, {heat} J/(m2 K), steps of {dt} s", f.name());
        let kg = boiled(&case, last.as_ref().unwrap()).unwrap();
        let left = seen.last().unwrap()[1];
        g.note(&format!(
            "{name}: peak at {:.2} K, least at {:.2} K; ends {:.3} K above; boiled {kg:.4e} kg, {:.3} of the wall's heat",
            ends[0], ends[1], left - c.s.t, kg * at.latent / (heat * 0.04 * 0.04 * (at.t + over - left))
        ));
        g.note(&format!("{name}: the reference on half as many steps differs by {:.1e}", own / over));
        g.below(&format!("{name}: wall's T, worst at {when:.3} s, over the start's superheat"), worst / over, 1e-2);
    }
    g.judge(&[]);
}

#[test]
fn b4_an_open_tank_and_a_roof() {
    let mut g = Gate::new("B4");
    // Open above: what the walls gave is in the liquid, the gas and the vapour.
    let f = Fluid::Nitrogen;
    let at = f.at_pressure(ATM).unwrap();
    let mut t = Pool::new(f, [0.4, 0.3, 0.2], [16, 12, 8], 0.15, 3.0);
    t.open = true;
    t.floor = format!(r#""type": "externalConvection", "h": 50, "TInf": 300, "wall": {{ "rhoCpDelta": 4000, "TStart": {} }}"#, at.t + 8.0);
    let mut s = Solver::new(t.case(), Options::default()).unwrap();
    let case = s.case.clone();
    let cell: f64 = case.spacing().iter().product();
    let first = s.initial_row().unwrap();
    let (mut came, mut last) = (0.0, first);
    s.run_to(3.0, &mut |r| {
        came += skin_columns(&case, r).unwrap().0.iter().sum::<f64>() * r.v[15];
        last = *r;
        Ok(())
    })
    .unwrap();
    let kg = boiled(&case, &last).unwrap();
    let volume = |r: &Row| columns(&case, r)[10];
    let h = heat_columns(&case, &last, volume(&first)).unwrap();
    g.note(&format!("open tank: {came:.1} J, {kg:.4e} kg boiled, {:.4} of the heat", kg * at.latent / came));
    let kept = (h.evaporated + h.owed) * at.latent + h.content[0] + h.content[1];
    g.below("open tank: the walls' heat against the vapour's and what the phases hold", (kept / came - 1.0).abs(), 1e-2);
    let gone = (volume(&first) - volume(&last)) * at.liquid.rho - last.v[24] * cell * at.liquid.rho;
    g.below("open tank: liquid lost against what evaporated", (gone / h.evaporated - 1.0).abs(), 1e-3);
    // Nearly full and tilted: under the roof the vapour gathers at the highest
    // cell, with no gas above most of the floor. The same without boiling shows
    // what the liquid's rounding alone makes of a gas that weighs a thousandth.
    for boils in [true, false] {
        let mut t = Pool::new(f, [0.4, 0.2, 0.1], [32, 16, 8], 0.18, 0.5);
        t.floor = format!(r#""type": "zeroGradient", "wall": {{ "rhoCpDelta": 4000, "TStart": {} }}"#, at.t + 10.0);
        t.gravity = [2.0, -9.5, 0.0];
        t.more = r#", "gasSpace": {}"#.into();
        if !boils { t.change.clear() }
        let mut s = Solver::new(t.case(), Options::default()).unwrap();
        let (case, first) = (s.case.clone(), s.initial_row().unwrap());
        let mut rows = vec![first];
        s.run_to(0.5, &mut |r| { rows.push(*r); Ok(()) }).unwrap();
        let last = rows.last().unwrap();
        let gas = |r: &Row| gas_columns(&case, r).unwrap();
        let (a, b) = (gas(&first), gas(last));
        let kg = boiled(&case, last).unwrap_or(0.0);
        let all = |r: &Row| gas(r)[2] + columns(&case, r)[10] * at.liquid.rho;
        let off = |r: &Row| (all(r) - all(&first)).abs() / a[2];
        let name = if boils { "roof" } else { "roof, no boiling" };
        g.note(&format!("{name}: {:.0} to {:.0} Pa, gas {:.4e} to {:.4e} kg of {:.3} kg in all, {kg:.4e} kg boiled", a[0], b[0], a[2], b[2], all(&first)));
        g.below(&format!("{name}: total mass at the end, over the gas's"), off(last), 1e-6);
        g.note(&format!("{name}: total mass at any step, over the gas's {:.2e}", rows.iter().map(off).fold(0.0, f64::max)));
        assert!(!boils || kg > 0.0 && b[2] > a[2]);
    }
    g.judge(&["roof: total mass at the end, over the gas's", "roof, no boiling: total mass at the end, over the gas's"]);
}

/// Liquid of one temperature, 20 cm deep: how far it is above saturation at its
/// depth, most of all in the first full cells.
#[test]
fn b5_liquid_above_saturation_at_its_depth() {
    let mut g = Gate::new("B5");
    let f = Fluid::Nitrogen;
    let mut t = Pool::new(f, [0.2, 0.4, 0.2], [8, 16, 8], 0.2, 1.0);
    (t.floor, t.warm) = (warm(77.4), 1.0);
    t.change += r#", "bulkSuperheat": 1.2"#;
    let mut s = Solver::new(t.case(), Options { max_dt: 1e-3, ..Options::default() }).unwrap();
    let mut seen = Vec::new();
    s.run_to(0.01, &mut |r| { seen.push(r.v[63]); Ok(()) }).unwrap();
    assert!(seen.iter().all(|v| *v == 0.0), "{seen:?}");
    let n = 8 * 16 * 8;
    s.set_superheats([&vec![1.5; n], &vec![0.0; n]]).unwrap();
    s.run_to(0.02, &mut |r| { seen.push(r.v[63]); Ok(()) }).unwrap();
    let at = f.at_pressure(ATM).unwrap();
    // the first cell, half of it under the surface; in 10 ms it loses 2 mK
    let want = 1.5 - (f.t_sat(ATM + at.liquid.rho * G0 * 0.5 * 0.025).unwrap() - at.t);
    let got = *seen.last().unwrap();
    g.below(&format!("{got:.4} K against {want:.4} K"), (got - want).abs(), 5e-3);
    g.judge(&[]);
}

#[test]
fn graph_and_launches_agree() {
    let rows = |graph| {
        let mut t = Pool::new(Fluid::Nitrogen, [0.6, 0.4, 0.4], [24, 16, 16], 0.2, 1.0);
        let wall = r#""type": "externalConvection", "h": 5, "TInf": 300, "wall": { "rhoCpDelta": 2000, "TStart": 120 }"#;
        (t.floor, t.others) = (wall.into(), wall.into());
        t.more = r#", "gasSpace": {}, "motion": { "centre": [0.3, 0, 0.2], "rampTime": 0.4, "rotation": { "z": [ { "amplitude": 6, "period": 0.9 } ] } }"#.into();
        common::run(t.case(), Options { graph, ..Options::default() }, None).raw.iter().map(|r| r.v.map(f64::to_bits)).collect::<Vec<_>>()
    };
    let (a, b) = (rows(true), rows(false));
    assert!(a.len() > 20 && a == b, "{} and {} rows", a.len(), b.len());
}

#[test]
fn refusals_of_boiling() {
    let new = || {
        let mut t = Pool::new(Fluid::Nitrogen, [0.1; 3], [4; 3], 0.05, 1.0);
        t.floor = warm(80.0);
        t
    };
    new().parse().unwrap();
    let say = |set: &dyn Fn(&mut Pool), word: &str| {
        let mut t = new();
        set(&mut t);
        let e = t.parse().and_then(|c| Solver::new(c, Options::default()).map(|_| ()).map_err(|e| e.to_string())).expect_err(word);
        println!("{e}");
        assert!(e.contains(word), "{word}: {e}");
    };
    say(&|t| t.change = r#", "boiling": "rohsenow""#.into(), "rohsenow");
    say(&|t| t.change = r#", "bulkSuperheat": 3"#.into(), "bulkSuperheat");
    say(&|t| t.change = r#", "boiling": "poolBoiling", "bulkSuperheat": 0"#.into(), "bulkSuperheat");
    say(&|t| t.gravity = [0.0; 3], "gravity");
    say(&|t| t.floor.clear(), "pass heat");
    say(&|t| t.level = 1.0, "full");
    say(&|t| t.warm = 2.5, "above saturation at its depth");
    let mut t = new();
    (t.warm, t.change) = (2.5, r#", "boiling": "poolBoiling", "bulkSuperheat": 3"#.into());
    Solver::new(t.case(), Options::default()).map(|_| ()).unwrap();
}
