// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gates of a closed tank (THEORY.md 14): P1, gas alone that is heated; P2,
//! mass and energy of tanks at rest and in violent motion, from the files a run
//! writes; P3, the state a tank ends in; P5, the layer under a surface whose
//! temperature moves; P7, the graph against the kernels one by one; P8, the
//! price; T1 and T2, traces of a phase: gas beside a wall where the next cell is
//! a hair over full, and a film whose liquid says nothing of the liquid far below. The references are worked out here, from the fluids' equations and
//! balances over the whole tank, not from the solver's tables.

mod common;

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Command;

use common::*;
use ofgpu_ultrafast::case::Case;
use ofgpu_ultrafast::history::gas_columns;
use ofgpu_ultrafast::saturation::{Fluid, Saturated};
use ofgpu_ultrafast::solver::{Options, Solver};

/// A closed tank of a fluid by its name, SI.
struct Closed {
    fluid: Fluid,
    p: f64,
    size: [f64; 3],
    cells: [usize; 3],
    /// Height of the liquid.
    level: f64,
    /// Of the liquid and the gas, from saturation.
    warm: [f64; 2],
    end: f64,
    gravity: f64,
    /// More JSON inside `vof`, and for the wall at the lowest x.
    more: String,
    wall: String,
    /// The same for all others.
    every_wall: String,
    /// `vof.gasSpace`, and more JSON inside `vof.phaseChange`.
    space: String,
    change: String,
}

impl Closed {
    fn new(fluid: Fluid, p: f64, size: [f64; 3], cells: [usize; 3], level: f64) -> Self {
        Self { fluid, p, size, cells, level, warm: [0.0; 2], end: 1.0, gravity: G, more: String::new(), wall: String::new(), every_wall: String::new(), space: "{}".into(), change: String::new() }
    }
    fn at(&self) -> Saturated {
        self.fluid.at_pressure(self.p).unwrap()
    }
    fn text(&self) -> String {
        let ([a, b, c], [nx, ny, nz], t) = (self.size, self.cells, self.at().t);
        format!(
            r#"{{ "name": "closed",
            "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0,0,0], "max": [{a},{b},{c}] }}, "cells": [{nx},{ny},{nz}],
              "boundaries": {{ "xmin": "x0", "xmax": "x1", "ymin": "y0", "ymax": "y1", "zmin": "z0", "zmax": "z1" }} }},
            "physics": {{ "gravity": [0, {}, 0], "buoyancy": "densityRatio" }},
            "vof": {{ "fluid": "{}", "pressure": {}, "gasSpace": {}, "phaseChange": {{ "model": "InterfaceHeat"{} }} {} }},
            "patches": [ {{ "match": "x0", "kind": "wall" {} }}, {{ "match": "z.", "kind": "{}"{} }}, {{ "match": ".*", "kind": "wall"{} }} ],
            "initial": {{ "U": [0,0,0], "p": 0, "alpha": 0, "T": {}, "regions": [
              {{ "box": {{ "min": [-1,-1,-1], "max": [9,{},9] }}, "alpha": {}, "T": {} }} ] }},
            "run": {{ "endTime": {} }} }}"#,
            -self.gravity, self.fluid.name(), self.p, self.space, self.change, self.more, if self.wall.is_empty() { &self.every_wall } else { &self.wall }, if nz == 1 { "empty" } else { "wall" },
            if nz == 1 { "" } else { &self.every_wall }, self.every_wall,
            t + self.warm[1], self.level, u8::from(self.level > 0.0), t + self.warm[if self.level > 0.0 { 0 } else { 1 }], self.end
        )
    }
    fn case(&self) -> Case {
        Case::parse(&self.text(), Path::new(".")).expect("the test's case")
    }
    /// Runs the program and reads the history it writes, by the columns' names.
    fn files(&self, name: &str) -> (PathBuf, Vec<String>, Vec<Vec<f64>>) {
        let dir = std::env::temp_dir().join(format!("ofgpu_closed_{}_{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("case.jsonc"), self.text()).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_ofgpu-ultrafast")).arg(dir.join("case.jsonc")).arg("-out").arg(dir.join("out")).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let text = std::fs::read_to_string(dir.join("out/tankHistory.csv")).unwrap();
        let mut lines = text.lines();
        let head = lines.next().unwrap().split(',').map(String::from).collect();
        let rows = lines.map(|l| l.split(',').map(|w| w.parse().unwrap_or(f64::NAN)).collect()).collect();
        (dir, head, rows)
    }
}

/// `f` over 0..1 by Simpson's rule.
fn integral(f: impl Fn(f64) -> f64) -> f64 {
    let n = 200;
    (0..=n).map(|i| f(i as f64 / n as f64) * if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 }).sum::<f64>() / (3 * n) as f64
}

/// Internal energy of a gas over that at (t0, r0), J/kg, by the equation: at t0
/// from r0 to r, then at r from t0 to t.
fn energy(f: Fluid, (t0, r0): (f64, f64), (t, r): (f64, f64)) -> f64 {
    let along = integral(|x| {
        let r = r0 + (r - r0) * x;
        let g = f.gas(t0, r);
        (g.p - t0 * g.slope) / (r * r)
    });
    along * (r - r0) + integral(|x| f.gas(t0 + (t - t0) * x, r).cv) * (t - t0)
}

/// Gas alone, warmed through a wall: its energy grows by what came in, at one
/// density; the pressure of the equation.
#[test]
fn p1_gas_alone_that_is_heated() {
    let mut g = Gate::new("P1");
    for (fluid, p, flux) in [(Fluid::Nitrogen, 101325.0, 60.0), (Fluid::Parahydrogen, 1e5, 60.0), (Fluid::CarbonDioxide, 7e5, 600.0)] {
        let mut t = Closed::new(fluid, p, [0.1, 0.1, 0.02], [32, 32, 1], 0.0);
        t.wall = format!(r#", "T": {{ "type": "fixedFluxTemperature", "q": {flux} }}"#);
        (t.end, t.warm[1]) = (20.0, 1.0);
        let r = run(t.case(), Options::default(), None);
        let at = t.at();
        let (t0, rho) = (at.t + 1.0, r.solver.case.rho[1]);
        g.below(&format!("{}: density at the start against the equation", fluid.name()), (fluid.gas(t0, rho).p / p - 1.0).abs(), 1e-3);
        let mut worst = 0.0f64;
        let mut last = [0.0; 2];
        for row in r.raw.iter().step_by(r.raw.len().div_ceil(20)) {
            let q = flux * row.v[0] / t.size[0] / rho; // J/kg: the wall over the volume
            let mut hot = t0;
            for _ in 0..30 {
                hot -= (energy(fluid, (t0, rho), (hot, rho)) - q) / fluid.gas(hot, rho).cv;
            }
            let rise = fluid.gas(hot, rho).p - p;
            last = [gas_columns(&r.solver.case, row).unwrap()[0] - p, rise];
            worst = worst.max((last[0] - last[1]).abs());
        }
        g.note(&format!("{}: +{:.0} Pa of {p} Pa towards the end, the balance +{:.0}", fluid.name(), last[0], last[1]));
        g.below(&format!("{}: pressure against the balance", fluid.name()), worst / (p + last[1]), 5e-3);
    }
    g.judge(&[]);
}

fn p2(g: &mut Gate, name: &str, t: Closed) {
    let (dir, head, rows) = t.files(name);
    let col = |k: &str| head.iter().position(|h| h == k).unwrap_or_else(|| panic!("no column {k}"));
    let (time, volume, mass, p) = (col("t"), col("liquidVolume"), col("gasMass"), col("p0"));
    let (heat, gone) = (col("liquidHeat"), col("evaporatedMass"));
    let at = t.at();
    let total = |r: &Vec<f64>| r[volume] * at.liquid.rho + r[mass];
    let off: Vec<f64> = rows.iter().map(|r| (total(r) - total(&rows[0])) / rows[0][mass]).collect();
    let u = t.energy_of(&rows, &col);
    let exchanged: f64 = rows.windows(2).map(|w| (w[1][time] - w[0][time]) * w[1][heat].abs()).sum();
    let worst = |f: &dyn Fn(&Vec<f64>) -> f64| rows.iter().fold(0.0f64, |m, r| m.max((f(r) - f(&rows[0])).abs())) / exchanged;
    let end = rows.last().unwrap();
    g.note(&format!(
        "{name}: {} steps, {:.0} to {:.0} Pa, {:.3e} kg evaporated of {:.3e} kg of gas, {exchanged:.0} J exchanged",
        rows.len() - 1, rows[0][p], end[p], end[gone], rows[0][mass]
    ));
    g.below(&format!("{name}: total mass at the end, over the gas's"), off.last().unwrap().abs(), 1e-6);
    g.below(&format!("{name}: total mass at any step, over the gas's"), off.iter().fold(0.0f64, |m, v| m.max(v.abs())), 1e-6);
    // Heat that has left the cells for liquid that is still in the volume is in
    // neither phase; the column owedMass has it.
    g.below(&format!("{name}: energy of the two phases alone, over the heat exchanged"), worst(&u), 1e-2);
    g.below(&format!("{name}: total energy, with what is owed, over the heat exchanged"), worst(&|r| u(r) + at.latent * r[col("owedMass")]), 1e-2);
    std::fs::remove_dir_all(dir).ok();
}

/// W5: what a sealed tank gains is what its walls gave it, by the file's own
/// columns; and what came from outside is that and what the walls keep.
#[test]
fn w5_a_sealed_tank_in_the_warm() {
    let mut g = Gate::new("W5");
    let roll = r#", "motion": { "centre": [0.6, 0, 0.4], "rampTime": 1, "rotation": { "z": [ { "amplitude": 4, "period": 1.4 } ] } }"#;
    let round = r#", "tank": { "shape": "cylinder", "axis": "x", "centre": [0.6, 0.4, 0.4], "radius": 0.38, "length": 1.1, "T": "#;
    let film = |h: f64, more: &str| format!(r#"{{ "type": "externalConvection", "h": {h}, "TInf": 300{more} }}"#);
    let thick = r#", "wall": { "rhoCpDelta": 4000, "TStart": 90 }"#;
    for (name, fluid, p, h, more, tank) in [
        ("nitrogen, thin walls", Fluid::Nitrogen, 101325.0, 0.5, "", false),
        ("nitrogen, warm walls of steel", Fluid::Nitrogen, 101325.0, 0.5, thick, false),
        ("nitrogen, a lying cylinder with warm walls", Fluid::Nitrogen, 101325.0, 0.5, thick, true),
        ("hydrogen, thin walls", Fluid::Parahydrogen, 1e5, 0.5, "", false),
    ] {
        let mut t = Closed::new(fluid, p, [1.2, 0.8, 0.8], [24, 16, 16], 0.4);
        (t.end, t.warm) = (6.0, [0.0, 0.0]);
        t.more = roll.into();
        if tank { t.more += &format!("{round}{} }}", film(h, more)) }
        t.every_wall = format!(r#", "T": {}"#, film(h, more));
        let (dir, head, rows) = t.files(&name.replace([' ', ','], "_"));
        let col = |k: &str| head.iter().position(|h| h == k).unwrap_or_else(|| panic!("no column {k}"));
        let u = t.energy_of(&rows, &col);
        let (walls, owed, latent) = (col("wallHeat"), col("owedMass"), t.at().latent);
        let mut came = 0.0;
        let mut worst = 0.0f64;
        for w in rows.windows(2) {
            came += (w[1][0] - w[0][0]) * w[1][walls];
            worst = worst.max((u(&w[1]) + latent * w[1][owed] - u(&rows[0]) - came).abs());
        }
        let end = rows.last().unwrap();
        g.note(&format!("{name}: {came:.1} J through the walls, {:.0} to {:.0} Pa, walls at {:.2} K", rows[0][col("p0")], end[col("p0")], end[col("wallTemperature")]));
        g.below(&format!("{name}: energy gained against the walls' heat, worst over the run"), worst / came.abs(), 1e-2);
        if more.is_empty() {
            // Without a store of their own the walls pass on what they get.
            let r = &rows[rows.len() / 2];
            let area = 2.0 * (1.2 * 0.8 * 2.0 + 0.8 * 0.8);
            g.below(&format!("{name}: the film's heat against the walls'"), (h * area * (300.0 - r[col("wallTemperature")]) / r[walls] - 1.0).abs(), 1e-2);
        }
        std::fs::remove_dir_all(dir).ok();
    }
    g.judge(&[]);
}

/// B3: the same balance with walls that boil, and the mass of the tank.
#[test]
fn b3_a_sealed_rolling_tank_that_boils() {
    let mut g = Gate::new("B3");
    let roll = r#", "motion": { "centre": [0.6, 0, 0.4], "rampTime": 1, "rotation": { "z": [ { "amplitude": 4, "period": 1.4 } ] } }"#;
    let round = r#", "tank": { "shape": "cylinder", "axis": "x", "centre": [0.6, 0.4, 0.4], "radius": 0.38, "length": 1.1, "T": "#;
    for (name, fluid, p, start, tank) in [
        ("nitrogen, walls that start 12.6 K above", Fluid::Nitrogen, 101325.0, 90.0, false),
        ("nitrogen, the same walls without boiling", Fluid::Nitrogen, 101325.0, 90.0, false),
        ("nitrogen, walls that start in film boiling", Fluid::Nitrogen, 101325.0, 170.0, false),
        ("nitrogen, a lying cylinder", Fluid::Nitrogen, 101325.0, 90.0, true),
        ("hydrogen, walls that start in film boiling", Fluid::Parahydrogen, 1e5, 70.0, false),
    ] {
        let mut t = Closed::new(fluid, p, [1.2, 0.8, 0.8], [24, 16, 16], 0.4);
        let wall = format!(r#"{{ "type": "externalConvection", "h": 0.5, "TInf": 300, "wall": {{ "rhoCpDelta": 4000, "TStart": {start} }} }}"#);
        t.end = 6.0;
        let boils = !name.contains("without");
        if boils { t.change = r#", "boiling": "poolBoiling""#.into() }
        t.more = roll.into();
        if tank { t.more += &format!("{round}{wall} }}") }
        t.every_wall = format!(r#", "T": {wall}"#);
        let (dir, head, rows) = t.files(&name.replace([' ', ',', '.'], "_"));
        let col = |k: &str| head.iter().position(|h| h == k).unwrap_or_else(|| panic!("no column {k}"));
        let u = t.energy_of(&rows, &col);
        let (walls, owed, latent) = (col("wallHeat"), col("owedMass"), t.at().latent);
        let mass = |r: &Vec<f64>| r[col("gasMass")] + r[col("liquidVolume")] * t.at().liquid.rho;
        let (mut came, mut worst, mut drift) = (0.0, 0.0f64, 0.0f64);
        for w in rows.windows(2) {
            came += (w[1][0] - w[0][0]) * w[1][walls];
            worst = worst.max((u(&w[1]) + latent * w[1][owed] - u(&rows[0]) - came).abs());
            drift = drift.max((mass(&w[1]) - mass(&rows[0])).abs() / rows[0][col("gasMass")]);
        }
        let end = rows.last().unwrap();
        g.note(&format!(
            "{name}: {came:.4e} J through the walls, {:.4e} kg boiled of {:.4e} kg evaporated, {:.0} to {:.0} Pa, walls at {:.2} K",
            if boils { end[col("wallBoiled")] } else { 0.0 }, end[col("evaporatedMass")], rows[0][col("p0")], end[col("p0")], end[col("wallTemperature")]
        ));
        assert!(!boils || end[col("wallBoiled")] > 0.0);
        g.below(&format!("{name}: energy gained against the walls' heat, worst over the run"), worst / came.abs(), 1e-2);
        g.below(&format!("{name}: total mass at the end, over the gas's"), (mass(end) - mass(&rows[0])).abs() / rows[0][col("gasMass")], 1e-6);
        g.note(&format!("{name}: total mass at any step, over the gas's {drift:.2e}"));
        std::fs::remove_dir_all(dir).ok();
    }
    // The liquid's f32 rounding, as in P2; the second tank shows it without
    // boiling.
    g.judge(&[
        "nitrogen, walls that start 12.6 K above: total mass at the end, over the gas's",
        "nitrogen, the same walls without boiling: total mass at the end, over the gas's",
        "nitrogen, walls that start in film boiling: total mass at the end, over the gas's",
        "nitrogen, a lying cylinder: total mass at the end, over the gas's",
        "hydrogen, walls that start in film boiling: total mass at the end, over the gas's",
    ]);
}

impl Closed {
    /// J that the two phases hold beyond the liquid at saturation of the start,
    /// from a row of the file: the vapour has the latent heat less the work of
    /// making its volume.
    fn energy_of(&self, rows: &[Vec<f64>], col: &dyn Fn(&str) -> usize) -> impl Fn(&Vec<f64>) -> f64 {
        let (volume, mass, p) = (col("liquidVolume"), col("gasMass"), col("p0"));
        let (tg, tl) = (col("gasTemperature"), col("liquidTemperature"));
        let (at, fluid) = (self.at(), self.fluid);
        let whole = rows[0][mass] / self.fluid_density(&rows[0], [p, tg]) + rows[0][volume];
        let make = at.latent - at.p * (1.0 / at.vapour.rho - 1.0 / at.liquid.rho);
        move |r| {
            let rho = r[mass] / (whole - r[volume]);
            r[volume] * at.liquid.rho * at.liquid.cp * (r[tl] - at.t) + r[mass] * (make + energy(fluid, (at.t, at.vapour.rho), (r[tg], rho)))
        }
    }
    /// The density the equation gives a row's gas.
    fn fluid_density(&self, r: &[f64], [p, t]: [usize; 2]) -> f64 {
        let (mut lo, mut hi) = (0.0, 1.3 * self.at().vapour.rho);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if self.fluid.gas(r[t], mid).p < r[p] { lo = mid } else { hi = mid }
        }
        lo
    }
}

#[test]
fn p2_mass_and_energy_of_a_closed_tank() {
    let mut g = Gate::new("P2");
    let mut t = Closed::new(Fluid::Nitrogen, 101325.0, [0.6, 0.4, 0.4], [24, 16, 16], 0.2);
    (t.warm[0], t.end) = (2.0, 10.0);
    p2(&mut g, "at rest", t);
    let sway = |x: f64, z: f64, a: f64, p: f64| {
        format!(r#", "motion": {{ "centre": [{x}, 0, {z}], "rampTime": {p}, "translation": {{ "x": [ {{ "amplitude": {a}, "period": {p} }} ] }} }}"#)
    };
    let mut t = Closed::new(Fluid::Nitrogen, 101325.0, [1.2, 0.8, 0.8], [48, 32, 32], 0.4);
    (t.warm[0], t.end) = (2.0, 10.0);
    t.more = r#", "motion": { "centre": [0.6, 0, 0.4], "rampTime": 1, "translation": { "z": [ { "amplitude": 0.03, "period": 1.1 } ] },
        "rotation": { "z": [ { "amplitude": 4, "period": 1.403 } ] } }"#.into();
    p2(&mut g, "violent", t);
    let mut t = Closed::new(Fluid::Parahydrogen, 1.2e5, [1.6, 1.0, 1.0], [48, 32, 32], 0.5);
    (t.warm[0], t.end) = (0.8, 10.0);
    t.more = r#", "tank": { "shape": "cylinder", "axis": "x", "radius": 0.5, "length": 1.1, "heads": { "ellipsoid": 0.25 } }"#.into();
    t.more += &sway(0.8, 0.5, 0.05, 1.5);
    p2(&mut g, "domed cylinder", t);
    let mut t = Closed::new(Fluid::CarbonDioxide, 7e5, [0.8, 0.5, 0.5], [32, 24, 24], 0.25);
    (t.warm[0], t.end) = (-2.0, 10.0);
    t.more = sway(0.4, 0.25, 0.02, 1.1);
    p2(&mut g, "subcooled, condensing", t);
    // THEORY.md 14.2: a step's f32 rounding of the liquid's volume, mended in the
    // next one; and what is owed after the first step.
    g.judge(&[
        "at rest: total mass at any step, over the gas's",
        "violent: total mass at the end, over the gas's",
        "violent: total mass at any step, over the gas's",
        "domed cylinder: total mass at the end, over the gas's",
        "domed cylinder: total mass at any step, over the gas's",
        "subcooled, condensing: total mass at any step, over the gas's",
        "subcooled, condensing: energy of the two phases alone, over the heat exchanged",
    ]);
}

/// Liquid that starts away from saturation, and its vapour, at rest until both
/// have one temperature: mass and energy of the whole tank give it, with the
/// density of the vapour and the latent heat of the fluid's equation and, as the
/// solver has them, one density and one heat capacity of the liquid.
#[test]
fn p3_the_state_a_tank_ends_in() {
    let mut g = Gate::new("P3");
    for (fluid, p, warm, fill) in [
        (Fluid::Nitrogen, 101325.0, 2.0, 0.25), (Fluid::Nitrogen, 101325.0, -2.0, 0.25),
        (Fluid::Parahydrogen, 1.2e5, 1.0, 0.25), (Fluid::CarbonDioxide, 8e5, 2.0, 0.25), (Fluid::CarbonDioxide, 8e5, -2.0, 0.25),
    ] {
        let high = 1.6e-3;
        let mut t = Closed::new(fluid, p, [high, high, high], [8, 32, 1], fill * high);
        (t.warm[0], t.end) = (warm, 12.0);
        let r = run(t.case(), Options::default(), None);
        let s0 = t.at();
        let (v1, v2) = (fill, 1.0 - fill); // of a tank of 1 m3
        let (l0, g0) = (v1 * s0.liquid.rho, v2 * s0.vapour.rho);
        let make = |s: &Saturated| s.latent - s.p * (1.0 / s.vapour.rho - 1.0 / s0.liquid.rho);
        // the liquid's energy cp (T - T0), the vapour's that and what it takes to make it
        let start = l0 * s0.liquid.cp * warm + g0 * make(&s0);
        let left = |temp: f64| {
            let s = fluid.at_temperature(temp).unwrap();
            // m_l/rho_l + m_g/rho_g = 1, m_l + m_g the same
            let gas = (1.0 - (l0 + g0) / s0.liquid.rho) / (1.0 / s.vapour.rho - 1.0 / s0.liquid.rho);
            (l0 + g0) * s0.liquid.cp * (temp - s0.t) + gas * make(&s) - start
        };
        let (mut lo, mut hi) = (s0.t - 2.5, s0.t + 2.5);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if left(mid) > 0.0 { hi = mid } else { lo = mid }
        }
        let want = fluid.at_temperature(lo).unwrap().p;
        let row = gas_columns(&r.solver.case, r.raw.last().unwrap()).unwrap();
        let what = format!("{} {warm:+} K", fluid.name());
        g.note(&format!("{what}: {p} Pa to {:.0}, the balances {want:.0}; saturation {:.4} K, gas {:.4}, liquid {:.4}", row[0], row[1], row[3], row[4]));
        assert!((row[0] > p) == (warm > 0.0));
        g.below(&format!("{what}: pressure at the end"), (row[0] / want - 1.0).abs(), 1e-2);
    }
    g.judge(&[]);
}

/// The heat a flat layer passes while the surface's temperature goes as `f(t)`
/// from the liquid's, K, over cells `h` high: J/m2 per step against the time.
/// The test sets the surface's temperature after every step.
fn driven(h: f64, dt: f64, steps: usize, f: impl Fn(f64) -> f64) -> Vec<[f64; 2]> {
    let mut t = Closed::new(Fluid::Nitrogen, 101325.0, [4.0 * h, 48.0 * h, h], [4, 48, 1], 40.5 * h);
    t.end = 1e9;
    let mut s = Solver::new(t.case(), Options::default()).unwrap();
    let mut out = Vec::new();
    for i in 0..steps {
        // the surface's temperature in the middle of the step
        let (now, before) = (f((i as f64 + 0.5) * dt), if i > 0 { f((i as f64 - 0.5) * dt) } else { 0.0 });
        let mut c = s.control().unwrap();
        (c.gas.surf[0], c.gas.moved[0]) = (now as f32, (now - before) as f32);
        (c.gas.exact[0], c.gas.moved[1]) = (now, 0.0);
        c.dt_free = dt;
        s.write_control(&c).unwrap();
        let (mut heat, mut n) = (0.0, 0);
        s.run_to((i + 1) as f64 * dt, &mut |r| {
            (heat, n) = (heat + r.v[27], n + 1);
            Ok(())
        })
        .unwrap();
        assert_eq!(n, 1, "the step is too long for these cells");
        let at = t.at().liquid;
        out.push([(i as f64 + 0.5) * dt, heat * at.rho * at.cp * h / 4.0 / dt]);
    }
    out
}

#[test]
fn p5_a_surface_whose_temperature_moves() {
    let mut g = Gate::new("P5");
    let at = Fluid::Nitrogen.at_pressure(101325.0).unwrap().liquid;
    let a = at.kappa / (at.rho * at.cp);
    // k dT/sqrt(pi a t) under a step; under c t: 2 k c sqrt(t/(pi a))
    let rate = 0.05;
    for (h, dt) in [(5e-3, 0.01), (4e-4, 0.00125)] {
        let v = driven(h, dt, (10.0 / dt) as usize, |t| rate * t);
        let error = |t: f64| {
            let [t, q] = v[(t / dt) as usize];
            q / (-2.0 * at.kappa * rate * (t / (PI * a)).sqrt()) - 1.0
        };
        g.note(&format!("a ramp, cells of {} mm: heat {:+.1} % at 1 s, {:+.1} % at 5 s, {:+.1} % at 9.9 s", 1e3 * h, 100.0 * error(1.0), 100.0 * error(5.0), 100.0 * error(9.9)));
        if h > 1e-3 {
            // sqrt(3)/2 - 1 by THEORY.md 14.3
            g.below("a ramp: heat against the law's own -13.4 %", (error(9.9) + 0.1340).abs(), 0.01);
        }
        g.below(&format!("a ramp, cells of {} mm: heat against the exact one", 1e3 * h), error(9.9).abs(), 0.02);
    }
    let (w, size) = (2.0 * PI / 10.0, 0.1);
    for (h, dt) in [(5e-3, 0.01), (4e-4, 0.00125)] {
        let v = driven(h, dt, (25.0 / dt) as usize, |t| size * (w * t).sin());
        // the last period: amplitude and lead of the first harmonic, and the peak
        let (mut s, mut c, mut peak) = (0.0, 0.0, 0.0f64);
        for [t, q] in &v[(15.0 / dt) as usize..] {
            s += q * (w * t).sin() * dt / 5.0;
            c += q * (w * t).cos() * dt / 5.0;
            peak = peak.max(q.abs());
        }
        let exact = at.kappa * size * (w / a).sqrt();
        g.note(&format!(
            "a sine of 10 s, cells of {} mm: first harmonic {:.3} of the exact one, {:.1} degrees ahead of the temperature (exact 45); peak {:.3}",
            1e3 * h, s.hypot(c) / exact, (-c).atan2(-s).to_degrees(), peak / exact
        ));
        g.below(&format!("a sine of 10 s, cells of {} mm: amplitude", 1e3 * h), (s.hypot(c) / exact - 1.0).abs(), 0.15);
        g.below(&format!("a sine of 10 s, cells of {} mm: peak", 1e3 * h), (peak / exact - 1.0).abs(), 0.15);
    }
    // THEORY.md 14.3: the law's own shortfall, and what it does where the cells
    // themselves hold the layer of before the change of sign.
    g.judge(&[
        "a ramp, cells of 5 mm: heat against the exact one",
        "a ramp, cells of 0.4 mm: heat against the exact one",
        "a sine of 10 s, cells of 5 mm: amplitude",
        "a sine of 10 s, cells of 0.4 mm: peak",
    ]);
}

/// T1: a trace of gas beside a wall with a history, where the cell further in holds
/// a hair more liquid than fits. The wall's slab takes the mean of the two cells'
/// gas; a share below nothing would make that mean of any size (THEORY.md 16.1).
#[test]
fn t1_a_trace_of_gas_beside_a_wall() {
    let mut g = Gate::new("T1");
    let mut t = Closed::new(Fluid::Nitrogen, 101325.0, [0.4, 0.4, 0.4], [16, 16, 16], 0.3);
    let wall = r#"{ "type": "externalConvection", "h": 0, "TInf": 77, "wall": { "rhoCpDelta": 4000 } }"#;
    t.more = format!(r#", "tank": {{ "shape": "cylinder", "axis": "x", "centre": [0.2, 0.2, 0.2], "radius": 0.19, "length": 0.39, "T": {wall} }}"#);
    t.every_wall = format!(r#", "T": {wall}"#);
    let s = Solver::new(t.case(), Options::default()).unwrap();
    let (cap, mut a) = (s.field(s.g.cap).unwrap(), s.field(s.g.real[0]).unwrap());
    let one = *s.skins().unwrap().iter().find(|q| q.inner >= 0 && a[q.id as usize] == 1.0 && a[q.inner as usize] == 1.0).expect("a small cell under the liquid");
    let (at, inner) = (one.id as usize, one.inner as usize);
    // 1e-3 of a cell of gas at the wall, and 0.99e-3 too much liquid in the next one
    a[at] = 1.0 - 1e-3 / cap[at];
    a[inner] = 1.0 + 0.99e-3 / cap[inner];
    s.put_field(s.g.real[0], &a).unwrap();
    s.put_field(s.g.a[0], &a).unwrap();
    let mut th = vec![0.0f32; a.len()];
    (th[at], th[inner]) = (5.0, 1.0);
    s.put_field(s.g.th[0][1], &th).unwrap();
    let mut c = s.control().unwrap();
    c.dt = 0.1;
    s.write_control(&c).unwrap();
    s.launch("skinHeat", [(s.g.skins as u32).div_ceil(256), 1, 1], [32, 8, 1], &[]).unwrap();
    s.launch("skinGive", [(s.g.skin_cells as u32).div_ceil(128), 1, 1], [128, 1, 1], &[]).unwrap();
    let after = f64::from(s.field(s.g.th[0][1]).unwrap()[at]);
    g.note(&format!("the gas in the cell at the wall: 5 K above saturation before the step, {after:.3} K after it; the wall is as warm as the fluid beside it"));
    g.below("warmer than the warmest there was, K", after - 5.0, 1e-3);
    g.above("not colder than the coldest there was, K", after, -1e-3);
    g.judge(&[]);
}

/// T2: a film on the floor, at saturation, beside a pool that is colder. As the
/// pool condenses the gas the surface's temperature falls, and the ages follow
/// `dT` far below the surface (THEORY.md 14.3). In a film there is no far below.
#[test]
fn t2_a_film_keeps_its_age() {
    let mut g = Gate::new("T2");
    let n = [32, 16, 1];
    let mut t = Closed::new(Fluid::Nitrogen, 101325.0, [0.32, 0.16, 0.01], n, 0.05);
    (t.gravity, t.end, t.change) = (0.0, 0.5, r#", "initialAge": 100"#.into());
    let film = |i: usize| i > 16;
    let mut a = vec![0.0f32; n[0] * n[1]];
    let mut th = a.clone();
    for j in 0..n[1] {
        for i in 0..n[0] {
            if i < 10 && j < 8 {
                (a[i + n[0] * j], th[i + n[0] * j]) = (1.0, -2.0);
            } else if film(i) && j == 0 {
                a[i + n[0] * j] = 0.02;
            }
        }
    }
    let mut s = Solver::new(t.case(), Options::default()).unwrap();
    s.set_fractions(&a).unwrap();
    s.set_superheats([&th, &vec![0.0; a.len()]]).unwrap();
    let (case, mut last) = (t.case(), 0.0);
    for step in 1..=50 {
        s.run_to(0.01 * step as f64, &mut |r| {
            last = gas_columns(&case, r).unwrap()[0];
            Ok(())
        })
        .unwrap();
    }
    let v = s.surface().unwrap();
    let ages: Vec<f64> = (0..n[0]).filter(|i| film(*i) && v[*i][0] > 0.0).map(|i| v[i][1]).collect();
    let (least, most) = ages.iter().fold((f64::MAX, 0.0f64), |(l, m), a| (l.min(*a), m.max(*a)));
    g.note(&format!("{} cells of film, {least:.3} to {most:.3e} s old after {} s; {last:.1} Pa, 101325 at the start", ages.len(), t.end));
    g.above("cells of film", ages.len() as f64, 12.0);
    g.above("the youngest of the film, s", least, 95.0);
    g.below("the oldest of the film, s", most, 105.0);
    g.judge(&[]);
}

/// What a case may not state beside vof.gasSpace, each refused by its key.
#[test]
fn refusals_of_a_closed_tank() {
    let text = Closed::new(Fluid::Nitrogen, 101325.0, [0.6, 0.4, 0.4], [24, 16, 16], 0.2).text();
    let refused = |from: &str, to: &str, word: &str| {
        assert!(text.contains(from), "{from}");
        let e = Case::parse(&text.replace(from, to), Path::new(".")).map(|_| ()).expect_err(to).to_string();
        assert!(e.contains(word), "{to}: {e}");
    };
    let space = r#""gasSpace": {}"#;
    refused(space, r#""gasSpace": { "pressure": 1e5 }"#, "vof.pressure states it");
    refused(space, r#""gasSpace": { "vent": {} }"#, "setPressure");
    refused(space, r#""gasSpace": { "vent": { "setPressure": 1e5 } }"#, "starts above it");
    refused(space, r#""gasSpace": { "vent": { "setPressure": 9e6 } }"#, "tables of the gas end");
    refused(space, r#""gasSpace": { "vent": { "setPressure": 2e5, "mode": "cycle" } }"#, "hold");
    refused(space, r#""gasSpace": { "gasGamma": 1.4 }"#, "gasGamma");
    refused(space, r#""gasSpace": {}, "phases": [ {}, { "rho": 4 } ]"#, "vof.phases[1].rho");
    refused(r#", "phaseChange": { "model": "InterfaceHeat" }"#, "", "vof.phaseChange");
    let wall = r#"{ "match": ".*", "kind": "wall" }"#;
    refused(wall, &format!(r#"{{ "match": "y1", "kind": "open", "p": {{ "type": "fixedValue", "value": 0 }} }}, {wall}"#), "make every side a wall");
    let rises = text.replace(space, &format!(r#"{space}, "buoyancy": true"#));
    let beta = |s: &str| Case::parse(s, Path::new(".")).map(|c| c.expansion).map_err(|e| e.to_string());
    assert_eq!(beta(&text), Ok(None));
    assert!(beta(&rises).unwrap().is_some_and(|b| (0.005..0.006).contains(&b)));
    let stated = rises.replace(space, r#""gasSpace": {}, "phases": [ { "beta": 0.004 }, {} ]"#);
    assert_eq!(beta(&stated), Ok(Some(0.004)));
    assert!(beta(&stated.replace(", \"buoyancy\": true", "")).unwrap_err().contains("vof.buoyancy"));
    assert!(beta(&stated.replace("0.004 }, {}", "0.004 }, { \"beta\": 0.01 }")).unwrap_err().contains("1/T"));
    // `verify` against ofgpu-vof, which holds the pressure
    let dir = std::env::temp_dir().join(format!("ofgpu_closed_{}_verify", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("case.jsonc"), &text).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_ofgpu-ultrafast")).arg("verify").arg(dir.join("case.jsonc")).arg("-with").arg(env!("CARGO_BIN_EXE_ofgpu-ultrafast")).output().unwrap();
    let said = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(!out.status.success() && said.contains("vof.gasSpace") && said.contains("-fine"), "{said}");
    std::fs::remove_dir_all(dir).ok();
}

/// Without a fluid by its name: the gas law from what the case states.
#[test]
fn a_gas_by_its_stated_values() {
    let mut g = Gate::new("stated");
    let mut t = Closed::new(Fluid::Nitrogen, 101325.0, [1.6e-3; 3], [8, 32, 1], 0.4e-3);
    (t.warm[0], t.end) = (2.0, 12.0);
    let s = t.at();
    let phase = |f: &ofgpu_ultrafast::saturation::Phase| format!(r#"{{ "name": "p", "rho": {}, "nu": {}, "cp": {}, "kappa": {} }}"#, f.rho, f.mu / f.rho, f.cp, f.kappa);
    let text = t.text().replace(
        r#""fluid": "nitrogen", "pressure": 101325, "gasSpace": {}, "phaseChange": { "model": "InterfaceHeat" }"#,
        &format!(
            r#""phases": [ {}, {} ], "gasSpace": {{ "pressure": 101325 }}, "phaseChange": {{ "model": "InterfaceHeat", "TSat": {}, "latentHeat": {} }}"#,
            phase(&s.liquid), phase(&s.vapour), s.t, s.latent
        ),
    );
    assert!(!text.contains("fluid"));
    let r = run(Case::parse(&text, Path::new(".")).expect("the case"), Options::default(), None);
    let [p, sat, ..] = gas_columns(&r.solver.case, r.raw.last().unwrap()).unwrap();
    // Clausius and Clapeyron with the vapour's own p/(rho T) as its gas constant
    let gas = s.p / (s.vapour.rho * s.t);
    g.below("ln p against Clausius and Clapeyron at the end", ((p / s.p).ln() - s.latent / gas * (1.0 / s.t - 1.0 / sat)).abs(), 1e-6);
    // one nitrogen, two laws: near, not equal
    let named = run(t.case(), Options::default(), None);
    let [q, ..] = gas_columns(&named.solver.case, named.raw.last().unwrap()).unwrap();
    g.note(&format!("nitrogen +2 K ends at {p:.0} Pa by the stated values, {q:.0} Pa by its equation"));
    g.below("the rise of the pressure, stated over by its name, less 1", ((p - s.p) / (q - s.p) - 1.0).abs(), 0.1);
    g.judge(&[]);
}

/// The vent: the pressure it holds, and the books from the file. Gas alone,
/// heated at a held pressure, against the equation of the fluid.
#[test]
fn p4_a_vent_that_holds_the_pressure() {
    let mut g = Gate::new("P4");
    let sway = r#", "motion": { "centre": [0.6, 0, 0.4], "rampTime": 1, "translation": { "z": [ { "amplitude": 0.03, "period": 1.1 } ] },
        "rotation": { "z": [ { "amplitude": 4, "period": 1.403 } ] } }"#;
    for (name, set, more) in [("at rest", 101325.0, ""), ("violent", 105000.0, sway)] {
        let mut t = Closed::new(Fluid::Nitrogen, 101325.0, [1.2, 0.8, 0.8], [48, 32, 32], 0.4);
        (t.warm[0], t.end, t.more) = (2.0, 10.0, more.into());
        t.space = format!(r#"{{ "vent": {{ "setPressure": {set}, "mode": "hold" }} }}"#);
        let (dir, head, rows) = t.files(&format!("vent {name}"));
        let col = |k: &str| head.iter().position(|h| h == k).unwrap();
        let (time, p, mass, gone, out, rate) = (col("t"), col("p0"), col("gasMass"), col("evaporatedMass"), col("ventedMass"), col("ventRate"));
        let over = rows.iter().fold(0.0f64, |m, r| m.max(r[p] / set - 1.0));
        let open: Vec<_> = rows.iter().filter(|r| r[rate] > 0.0).collect();
        let held = open.iter().fold(0.0f64, |m, r| m.max((r[p] / set - 1.0).abs()));
        let end = rows.last().unwrap();
        g.note(&format!("{name}: {:.4e} kg evaporated, {:.4e} kg vented, open in {} of {} steps", end[gone], end[out], open.len(), rows.len() - 1));
        assert!(end[out] > 0.0);
        g.below(&format!("{name}: pressure above the set one"), over, 1e-4);
        g.below(&format!("{name}: pressure while the vent is open"), held, 1e-4);
        g.below(&format!("{name}: vented, against the gas's balance"), ((rows[0][mass] + end[gone] - end[mass]) / end[out] - 1.0).abs(), 1e-5);
        let sum: f64 = rows.windows(2).map(|w| w[1][rate] * (w[1][time] - w[0][time])).sum();
        g.below(&format!("{name}: the rates' sum against what was vented"), (sum / end[out] - 1.0).abs(), 1e-5);
        std::fs::remove_dir_all(dir).ok();
    }
    // At one pressure dQ = m cp dT, and what does not fit leaves.
    for (fluid, p, flux) in [(Fluid::Nitrogen, 101325.0, 60.0), (Fluid::Parahydrogen, 1e5, 60.0), (Fluid::CarbonDioxide, 7e5, 600.0)] {
        let mut t = Closed::new(fluid, p, [0.1, 0.1, 0.02], [32, 32, 1], 0.0);
        t.wall = format!(r#", "T": {{ "type": "fixedFluxTemperature", "q": {flux} }}"#);
        t.space = format!(r#"{{ "vent": {{ "setPressure": {p} }} }}"#);
        (t.end, t.warm[1]) = (20.0, 1.0);
        let r = run(t.case(), Options::default(), None);
        let row = gas_columns(&r.solver.case, r.raw.last().unwrap()).unwrap();
        let most = 1.3 * t.at().vapour.rho;
        let density = |t: f64| {
            let (mut lo, mut hi) = (0.0, most);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if fluid.gas(t, mid).p < p { lo = mid } else { hi = mid }
            }
            lo
        };
        let (volume, n) = (t.size.iter().product::<f64>(), 200);
        let dq = flux * t.size[1] * t.size[2] * t.end / f64::from(n);
        let start = t.at().t + 1.0;
        let slope = |t: f64| { let rho = density(t); dq / (volume * rho * fluid.gas(t, rho).cp) };
        let mut hot = start;
        for _ in 0..n {
            hot += slope(hot + 0.5 * slope(hot));
        }
        let want = volume * (density(start) - density(hot));
        g.note(&format!("{} heated at a held pressure: {:.4e} kg vented, {want:.4e} by the equation", fluid.name(), row[5]));
        // the same with the tables' straight lines and one cv: what is left is the vent's
        let law = &r.solver.case.gas.as_ref().unwrap().law;
        let state = |t: f64| { let rho = law.density(p, t).unwrap(); (rho, law.energy(rho, t) + p / rho) };
        let slope = |t: f64| { let ((_, a), (_, b)) = (state(t - 0.01), state(t + 0.01)); dq / (volume * state(t).0 * (b - a) / 0.02) };
        let mut hot = start;
        for _ in 0..n {
            hot += slope(hot + 0.5 * slope(hot));
        }
        let by_law = volume * (state(start).0 - state(hot).0);
        g.below(&format!("{}: gas alone, vented against the tables' law", fluid.name()), (row[5] / by_law - 1.0).abs(), 1e-3);
        g.below(&format!("{}: gas alone, vented against the equation", fluid.name()), (row[5] / want - 1.0).abs(), 1e-2);
    }
    // THEORY.md 14.1: one heat capacity cv for all temperatures
    g.judge(&["carbonDioxide: gas alone, vented against the equation"]);
}

/// A square of liquid without a surface, one side warm and one cold.
fn cavity(ra: f64, n: usize, end: f64) -> Case {
    // Pr = nu/a = 0.71, Ra = g beta dT L3/(nu a)
    let a = (9.81 * 1e-3 * 1e-3 / (0.71 * ra)).sqrt();
    let text = format!(
        r#"{{ "name": "cavity",
        "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0,0,0], "max": [0.1,0.1,0.01] }}, "cells": [{n},{n},1],
          "boundaries": {{ "xmin": "warm", "xmax": "cold", "ymin": "y0", "ymax": "y1", "zmin": "z0", "zmax": "z1" }} }},
        "physics": {{ "gravity": [0, -9.81, 0], "buoyancy": "densityRatio" }},
        "vof": {{ "phases": [ {{ "name": "l", "rho": 1000, "nu": {}, "cp": 1000, "kappa": {}, "beta": 1e-3 }}, {{ "name": "g", "rho": 1, "nu": 1e-5, "cp": 1000, "kappa": 0.02 }} ],
          "buoyancy": true, "phaseChange": {{ "model": "InterfaceHeat", "TSat": 300, "latentHeat": 2e5, "renewal": "none" }} }},
        "patches": [ {{ "match": "warm", "kind": "wall", "T": {{ "type": "fixedValue", "value": 300.5 }} }}, {{ "match": "cold", "kind": "wall", "T": {{ "type": "fixedValue", "value": 299.5 }} }},
          {{ "match": "z.", "kind": "empty" }}, {{ "match": ".*", "kind": "wall", "T": {{ "type": "zeroGradient" }} }} ],
        "initial": {{ "U": [0,0,0], "p": 0, "alpha": 1, "T": 300 }},
        "run": {{ "endTime": {} }} }}"#,
        0.71 * a, a * 1e6, end * 0.01 / a
    );
    Case::parse(&text, Path::new(".")).expect("the cavity")
}

/// The heated cavity of de Vahl Davis: mean Nusselt number, by the heat that the
/// wall's cells take over half a cell.
#[test]
fn p6_a_heated_cavity() {
    let mut g = Gate::new("P6");
    for (ra, known) in [(1e4, 2.243), (1e5, 4.519)] {
        for n in [32, 64] {
            let r = run(cavity(ra, n, 0.5), Options::default(), None);
            let th = r.solver.field(r.solver.g.th[0][0]).unwrap();
            let nu = |warm: bool| {
                (0..n).map(|j| if warm { 0.5 - f64::from(th[r.solver.index(0, j, 0)]) } else { 0.5 + f64::from(th[r.solver.index(n - 1, j, 0)]) }).sum::<f64>() * 2.0
            };
            let (warm, cold) = (nu(true), nu(false));
            g.note(&format!("Ra {ra:.0e}, {n} cells: Nu {warm:.3} at the warm wall, {cold:.3} at the cold one, known {known}; {} steps", r.raw.len() - 1));
            let what = format!("Ra {ra:.0e}, {n} cells: mean Nusselt number");
            if n == 64 {
                g.below(&what, ((0.5 * (warm + cold)) / known - 1.0).abs(), 0.03);
                g.below(&format!("Ra {ra:.0e}: the two walls, steady"), (warm / cold - 1.0).abs(), 0.01);
            }
        }
    }
    g.judge(&[]);
}

/// Liquid at rest whose upper half is 1 K warmer than the lower stays so; one
/// half beside the other does not.
#[test]
fn layers_of_liquid_with_buoyancy() {
    let mut g = Gate::new("layers");
    let mut speed = [0.0; 2];
    for (m, cold) in ["[9,0.1,9]", "[0.2,0.2,9]"].into_iter().enumerate() {
        let mut t = Closed::new(Fluid::Nitrogen, 101325.0, [0.4, 0.4, 0.4], [32, 32, 32], 0.2);
        (t.end, t.more) = (4.0, r#", "buoyancy": true"#.into());
        let (text, end) = (t.text(), " ] },\n            \"run\"");
        assert!(text.contains(end));
        let region = format!(r#", {{ "box": {{ "min": [-1,-1,-1], "max": {cold} }}, "T": {} }}"#, t.at().t - 1.0);
        let r = run(Case::parse(&text.replace(end, &format!("{region}{end}")), Path::new(".")).unwrap(), Options::default(), None);
        speed[m] = r.raw.iter().fold(0.0f64, |m, r| m.max(r.v[18]));
    }
    // half of what 1 K weighs over the depth, all made motion
    let at = Fluid::Nitrogen.at_pressure(101325.0).unwrap();
    let fast = (G * Fluid::Nitrogen.expansion(&at) * 0.2).sqrt();
    g.note(&format!("largest speed in 4 s: {:.2e} m/s one above the other, {:.2e} side by side, sqrt(g beta dT H) {fast:.2e}", speed[0], speed[1]));
    g.below("warm above cold: speed over the scale", speed[0] / fast, 0.05);
    g.below("side by side: scale over the speed", fast / speed[1], 4.0);
    g.judge(&[]);
}

/// The graph and the kernels launched one by one give the same bits.
#[test]
fn p7_graph_and_launches_agree() {
    let mut t = Closed::new(Fluid::Nitrogen, 101325.0, [1.2, 0.8, 0.8], [24, 16, 16], 0.4);
    (t.warm[0], t.end) = (2.0, 2.0);
    t.more = r#", "motion": { "centre": [0.6, 0, 0.4], "rampTime": 1, "rotation": { "z": [ { "amplitude": 4, "period": 1.403 } ] } }"#.into();
    let rows = |graph| run(t.case(), Options { graph, ..Options::default() }, None).raw.iter().map(|r| r.v.map(f64::to_bits)).collect::<Vec<_>>();
    assert!(rows(true) == rows(false));
}

/// A step of a closed tank against one of the same tank with an open top.
#[test]
#[ignore = "a timing: on a machine with nothing else to do"]
fn p8_price() {
    let mut g = Gate::new("P8");
    let mut best = [f64::INFINITY; 2];
    let mut steps = [0; 2];
    for _ in 0..3 {
        for closed in [false, true] {
            let mut t = Closed::new(Fluid::Nitrogen, 101325.0, [1.2, 0.8, 0.8], [96, 64, 64], 0.4);
            (t.warm[0], t.end) = (2.0, 6.0);
            t.more = r#", "motion": { "centre": [0.6, 0, 0.4], "rampTime": 1, "rotation": { "z": [ { "amplitude": 2, "period": 1.4 } ] } }"#.into();
            let mut text = t.text();
            if !closed {
                text = text.replace(r#""gasSpace": {},"#, "").replace(r#"{ "match": ".*", "kind": "wall" }"#, r#"{ "match": "y1", "kind": "open", "p": { "type": "fixedValue", "value": 0 } }, { "match": ".*", "kind": "wall" }"#);
            }
            let mut s = Solver::new(Case::parse(&text, Path::new(".")).unwrap(), Options::default()).unwrap();
            let clock = std::time::Instant::now();
            s.run_to(t.end, &mut |_| Ok(())).unwrap();
            let m = usize::from(closed);
            best[m] = best[m].min(clock.elapsed().as_secs_f64() / s.totals.steps as f64);
            steps[m] = s.totals.steps;
        }
    }
    g.note(&format!("0.39 M cells: {:.3} ms a step with an open top ({} steps), {:.3} ms closed ({} steps)", 1e3 * best[0], steps[0], 1e3 * best[1], steps[1]));
    g.below("a step, closed over open, less 1", best[1] / best[0] - 1.0, 0.05);
    g.judge(&["a step, closed over open, less 1"]); // THEORY.md 14.4
}
