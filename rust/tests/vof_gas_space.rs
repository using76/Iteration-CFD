// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gates of a closed tank (SPEC-LIT §20.21): P1, gas alone that is heated;
//! P2, mass and energy from the file a run writes; P3, the state a tank ends in;
//! P4, the vent; P6, the heated cavity and layers at rest; a run cut in two; the
//! refusals. The references are worked out here, from the fluids' equations and
//! balances over the whole tank, not from the solver's tables. The same gates as
//! the fast solver's, in smaller tanks.
//!
//! Provenance: ORIGINAL. G. de Vahl Davis, Int. J. Numer. Methods Fluids 3
//! (1983) 249, for the cavity's Nusselt numbers. No GPL-licensed source was
//! consulted.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use ofgpu::saturation::{Fluid, Saturated};

const SINGLE: bool = cfg!(feature = "single");

/// Bounds of one gate: each is printed, and what is not met says MISSED. A miss
/// that is known is named to [`Gate::judge`].
struct Gate {
    name: &'static str,
    missed: Vec<String>,
}

impl Gate {
    fn new(name: &'static str) -> Self {
        Self { name, missed: Vec::new() }
    }
    fn note(&self, s: &str) {
        println!("{}: {s}", self.name);
    }
    fn below(&mut self, what: &str, v: f64, bound: f64) {
        let ok = v <= bound;
        println!("{}: {what}: {v:.3e}, bound {bound:.1e} {}", self.name, if ok { "met" } else { "MISSED" });
        if !ok {
            self.missed.push(what.into());
        }
    }
    fn judge(self, known: &[&str]) {
        let new: Vec<_> = self.missed.iter().filter(|m| !known.contains(&m.as_str())).collect();
        assert!(new.is_empty(), "{}: MISSED {new:?}", self.name);
        let met: Vec<_> = known.iter().filter(|k| !self.missed.iter().any(|m| m == *k)).collect();
        if !met.is_empty() {
            println!("{}: named as missed, and met: {met:?}", self.name);
        }
    }
}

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
    /// The first step and the longest, s.
    dt: [f64; 2],
    /// More JSON inside `vof`, for the wall at the lowest x, and for all others.
    more: String,
    wall: String,
    every_wall: String,
    /// `vof.gasSpace`, and more regions.
    space: String,
    regions: String,
}

const INSULATED: &str = r#", "T": { "type": "zeroGradient" }"#;

impl Closed {
    fn new(fluid: Fluid, p: f64, size: [f64; 3], cells: [usize; 3], level: f64) -> Self {
        Self {
            fluid,
            p,
            size,
            cells,
            level,
            warm: [0.0; 2],
            end: 1.0,
            dt: [1e-3, 0.02],
            more: String::new(),
            wall: INSULATED.into(),
            every_wall: INSULATED.into(),
            space: "{}".into(),
            regions: String::new(),
        }
    }
    fn at(&self) -> Saturated {
        self.fluid.at_pressure(self.p).unwrap()
    }
    fn text(&self) -> String {
        let ([a, b, c], [nx, ny, nz], t) = (self.size, self.cells, self.at().t);
        let liquid = match self.level {
            y if y > 0.0 => format!(r#"{{ "box": {{ "min": [-1,-1,-1], "max": [9,{y},9] }}, "alpha": 1, "T": {} }}"#, t + self.warm[0]),
            _ => String::new(),
        };
        format!(
            r#"{{ "name": "closed",
            "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0,0,0], "max": [{a},{b},{c}] }}, "cells": [{nx},{ny},{nz}],
              "boundaries": {{ "xmin": "x0", "xmax": "x1", "ymin": "y0", "ymax": "y1", "zmin": "z0", "zmax": "z1" }} }},
            "physics": {{ "gravity": [0, -9.81, 0], "fluid": {{ "nu": 2e-7, "Pr": 0.71, "Prt": 0.85, "TRef": {t} }}, "buoyancy": "densityRatio" }},
            "vof": {{ "fluid": "{}", "pressure": {}, "gasSpace": {}, "phaseChange": {{ "model": "InterfaceHeat" }} {} }},
            "patches": [ {{ "match": "x0", "kind": "wall" {} }}, {{ "match": "z.", "kind": "{}"{} }}, {{ "match": ".*", "kind": "wall"{} }} ],
            "initial": {{ "U": [0,0,0], "p": 0, "alpha": 0, "T": {}, "regions": [ {}{} ] }},
            {}, "run": {{ "endTime": {}, "deltaT": {}, "maxDeltaT": {}, "adjustTimeStep": true, "maxCo": 0.4 }} }}"#,
            self.fluid.name(),
            self.p,
            self.space,
            self.more,
            self.wall,
            if nz == 1 { "empty" } else { "wall" },
            if nz == 1 { "" } else { &self.every_wall },
            self.every_wall,
            t + self.warm[1],
            liquid,
            self.regions,
            NUMERICS,
            self.end,
            self.dt[0],
            self.dt[1]
        )
    }
    fn run(&self, name: &str) -> History {
        History::of(&self.text(), name, &[])
    }
}

/// `numerics` of `cases/nitrogenTankAccurate.jsonc`, for a mesh of boxes; with
/// DIC the single build does not hold a closed box still (SPEC-LIT 20.21).
const NUMERICS: &str = r#""numerics": {
  "algorithm": { "kind": "PIMPLE", "correctors": 2 }, "ddt": "Euler",
  "div": { "default": "Gauss upwind", "div(rhoPhi,U)": "Gauss linearUpwind grad(U)" }, "grad": "Gauss linear",
  "laplacian": { "snGrad": "uncorrected", "nonOrthogonalCorrectors": 0 }, "relaxation": { "U": 1 },
  "solvers": [
    { "match": "p_rgh", "solver": "PCG", "preconditioner": "cartesianMG", "tolerance": 1e-8, "relTol": 0, "maxIter": 2000 },
    { "match": "(U|T)", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-9, "relTol": 0, "maxIter": 400 } ] }"#;

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ofgpu_vof_closed_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn program(case: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ofgpu-vof")).arg(case).args(["-tankHistory"]).args(args).output().unwrap()
}

/// `tankHistory.csv` by its columns' names, and what the run said.
struct History {
    dir: PathBuf,
    head: Vec<String>,
    rows: Vec<Vec<f64>>,
    said: String,
}

impl History {
    fn of(text: &str, name: &str, args: &[&str]) -> Self {
        let dir = folder(name);
        std::fs::write(dir.join("case.jsonc"), text).unwrap();
        let out = program(&dir.join("case.jsonc"), args);
        let said = String::from_utf8_lossy(&out.stdout).to_string();
        assert!(out.status.success(), "{name}: {said}\n{}", String::from_utf8_lossy(&out.stderr));
        let text = std::fs::read_to_string(dir.join("case_jsonc/tankHistory.csv")).unwrap();
        let mut lines = text.lines();
        let head = lines.next().unwrap().split(',').map(String::from).collect();
        let rows = lines.map(|l| l.split(',').map(|w| w.parse().unwrap_or(f64::NAN)).collect()).collect();
        Self { dir, head, rows, said }
    }
    fn col(&self, k: &str) -> usize {
        self.head.iter().position(|h| h == k).unwrap_or_else(|| panic!("no column {k}"))
    }
    fn end(&self, k: &str) -> f64 {
        self.rows.last().unwrap()[self.col(k)]
    }
    fn done(self) {
        std::fs::remove_dir_all(self.dir).ok();
    }
}

/// `f` over 0..1 by Simpson's rule.
fn integral(f: impl Fn(f64) -> f64) -> f64 {
    let n = 200;
    let weight = |i: usize| if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
    (0..=n).map(|i| f(i as f64 / n as f64) * weight(i)).sum::<f64>() / (3 * n) as f64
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

/// The density the equation gives a gas.
fn density(f: Fluid, p: f64, t: f64, most: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, most);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if f.gas(t, mid).p < p {
            lo = mid
        } else {
            hi = mid
        }
    }
    lo
}

const GASES: [(Fluid, f64, f64); 3] =
    [(Fluid::Nitrogen, 101325.0, 60.0), (Fluid::Parahydrogen, 1e5, 60.0), (Fluid::CarbonDioxide, 7e5, 600.0)];

/// Gas alone, 1 K above saturation, warmed through a wall by `flux`, W/m^2.
fn heated(fluid: Fluid, p: f64, flux: f64) -> Closed {
    let mut t = Closed::new(fluid, p, [0.1, 0.1, 0.02], [32, 32, 1], 0.0);
    t.wall = format!(r#", "T": {{ "type": "fixedFluxTemperature", "q": {flux} }}"#);
    (t.end, t.warm[1], t.dt) = (20.0, 1.0, [0.02, 0.05]);
    t
}

/// Its energy grows by what came in, at one density; the pressure of the
/// equation.
#[test]
fn p1_gas_alone_that_is_heated() {
    let mut g = Gate::new("P1");
    for (fluid, p, flux) in GASES {
        let t = heated(fluid, p, flux);
        let h = t.run(&format!("p1 {}", fluid.name()));
        let (at, time) = (t.at(), h.col("t"));
        let t0 = at.t + 1.0;
        let rho = density(fluid, p, t0, 1.3 * at.vapour.rho);
        let volume: f64 = t.size.iter().product();
        g.below(&format!("{}: mass at the start against the equation", fluid.name()), (h.rows[0][h.col("gasMass")] / (rho * volume) - 1.0).abs(), 1e-3);
        let (mut worst, mut last) = (0.0f64, [0.0; 2]);
        for row in h.rows.iter().step_by(h.rows.len().div_ceil(20)) {
            let q = flux * row[time] / t.size[0] / rho; // J/kg: the wall over the volume
            let mut hot = t0;
            for _ in 0..30 {
                hot -= (energy(fluid, (t0, rho), (hot, rho)) - q) / fluid.gas(hot, rho).cv;
            }
            last = [row[h.col("p0")] - p, fluid.gas(hot, rho).p - p];
            worst = worst.max((last[0] - last[1]).abs());
        }
        g.note(&format!("{}: +{:.0} Pa of {p} Pa late in the run, the balance +{:.0}", fluid.name(), last[0], last[1]));
        g.below(&format!("{}: pressure against the balance", fluid.name()), worst / (p + last[1]), 5e-3);
        h.done();
    }
    g.judge(&[]);
}

impl Closed {
    /// J that the two phases hold beyond the liquid at saturation of the start,
    /// from a row of the file: the vapour has the latent heat less the work of
    /// making its volume.
    fn energy_of(&self, h: &History) -> impl Fn(&Vec<f64>) -> f64 {
        let (volume, mass, tg, tl) = (h.col("liquidVolume"), h.col("gasMass"), h.col("gasTemperature"), h.col("liquidTemperature"));
        let (at, fluid, whole) = (self.at(), self.fluid, self.size.iter().product::<f64>());
        let make = at.latent - at.p * (1.0 / at.vapour.rho - 1.0 / at.liquid.rho);
        move |r| {
            let rho = r[mass] / (whole - r[volume]);
            r[volume] * at.liquid.rho * at.liquid.cp * (r[tl] - at.t)
                + r[mass] * (make + energy(fluid, (at.t, at.vapour.rho), (r[tg], rho)))
        }
    }
}

const SWAY: &str = r#", "motion": { "centre": [0.6, 0, 0], "rampTime": 1, "rotation": { "z": [ { "amplitude": 8, "period": 1.403 } ] } }"#;

/// A 2-D cut of the tank of 1.2 m by 0.8 m, half full, 2 K warm.
fn tank(n: usize, end: f64, more: &str) -> Closed {
    let mut t = Closed::new(Fluid::Nitrogen, 101325.0, [1.2, 0.8, 0.025], [3 * n, 2 * n, 1], 0.4);
    (t.warm[0], t.end, t.more) = (2.0, end, more.into());
    t
}

#[test]
fn p2_mass_and_energy_of_a_closed_tank() {
    let mut g = Gate::new("P2");
    let mut known: Vec<String> = Vec::new();
    let mut carbon = Closed::new(Fluid::CarbonDioxide, 7e5, [0.8, 0.5, 0.025], [32, 20, 1], 0.25);
    (carbon.warm[0], carbon.end) = (-2.0, 4.0);
    let warm = r#", "buoyancy": true"#;
    for (name, t) in [
        ("at rest", tank(12, 5.0, "")),
        ("violent, buoyant", tank(16, 5.0, &format!("{SWAY}{warm}"))),
        ("subcooled, condensing", carbon),
    ] {
        let h = t.run(&format!("p2 {name}"));
        let (time, volume, mass) = (h.col("t"), h.col("liquidVolume"), h.col("gasMass"));
        let (heat, owed, at) = (h.col("liquidHeat"), h.col("owedMass"), t.at());
        let first = &h.rows[0];
        let total = |r: &Vec<f64>| r[volume] * at.liquid.rho + r[mass];
        let off: Vec<f64> = h.rows.iter().map(|r| ((total(r) - total(first)) / first[mass]).abs()).collect();
        let u = t.energy_of(&h);
        let exchanged: f64 = h.rows.windows(2).map(|w| (w[1][time] - w[0][time]) * w[1][heat].abs()).sum();
        let worst = |f: &dyn Fn(&Vec<f64>) -> f64| h.rows.iter().fold(0.0f64, |m, r| m.max((f(r) - f(first)).abs())) / exchanged;
        g.note(&format!(
            "{name}: {} steps, {:.0} to {:.0} Pa, {:.3e} kg evaporated beside {:.3e} kg of gas, {exchanged:.1} J exchanged",
            h.rows.len() - 1,
            first[h.col("p0")],
            h.end("p0"),
            h.end("evaporatedMass"),
            first[mass]
        ));
        let whole = format!("{name}: total mass at any step, over the gas's");
        let off = off.iter().fold(0.0, |m: f64, v| m.max(*v));
        g.below(&whole, off, 1e-6);
        g.below(&format!("{name}: energy with what is owed, over the heat exchanged"), worst(&|r| u(r) + at.latent * r[owed]), 1e-2);
        // The liquid loses what evaporated and nothing else.
        let gone = h.col("evaporatedMass");
        let lost = h.rows.iter().fold(0.0f64, |m, r| m.max(((first[volume] - r[volume]) * at.liquid.rho - r[gone]).abs()));
        let liquid = format!("{name}: liquid lost less what evaporated, over the gas's mass");
        g.below(&liquid, lost / first[mass], 1e-6);
        if SINGLE {
            // Its alpha carries a liquid of many times the gas's mass in f32.
            let tank = first[mass] + first[volume] * at.liquid.rho;
            g.below(&format!("{name}: total mass at any step, over the tank's"), off * first[mass] / tank, 1e-5);
            known.extend([whole, liquid]);
        }
        h.done();
    }
    g.judge(&known.iter().map(String::as_str).collect::<Vec<_>>());
}

/// No surface tension: on cells of 0.1 mm what it stirs up of itself rules the step.
const STILL: &str = r#", "sigma": 0"#;

/// Liquid that starts away from saturation, and its vapour, at rest until both
/// have one temperature: mass and energy of the whole tank give it, with the
/// density of the vapour and the latent heat of the fluid's equation and, as the
/// solver has them, one density and one heat capacity of the liquid.
#[test]
fn p3_the_state_a_tank_ends_in() {
    let mut g = Gate::new("P3");
    for (fluid, p, warm) in [
        (Fluid::Nitrogen, 101325.0, 2.0),
        (Fluid::Nitrogen, 101325.0, -2.0),
        (Fluid::Parahydrogen, 1.2e5, 1.0),
        (Fluid::CarbonDioxide, 8e5, 2.0),
        (Fluid::CarbonDioxide, 8e5, -2.0),
    ] {
        let (high, fill) = (1.6e-3, 0.25);
        let mut t = Closed::new(fluid, p, [high, high, high], [4, 16, 1], fill * high);
        (t.warm[0], t.end, t.dt, t.more) = (warm, 6.0, [1e-3, 0.05], STILL.into());
        let what = format!("{} {warm:+} K", fluid.name());
        let h = t.run(&format!("p3 {what}"));
        let s0 = t.at();
        let (l0, g0) = (fill * s0.liquid.rho, (1.0 - fill) * s0.vapour.rho); // of a tank of 1 m3
        let make = |s: &Saturated| s.latent - s.p * (1.0 / s.vapour.rho - 1.0 / s0.liquid.rho);
        let start = l0 * s0.liquid.cp * warm + g0 * make(&s0);
        let left = |temp: f64| {
            let s = fluid.at_temperature(temp).unwrap();
            let gas = (1.0 - (l0 + g0) / s0.liquid.rho) / (1.0 / s.vapour.rho - 1.0 / s0.liquid.rho);
            (l0 + g0) * s0.liquid.cp * (temp - s0.t) + gas * make(&s) - start
        };
        let (mut lo, mut hi) = (s0.t - 2.5, s0.t + 2.5);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if left(mid) > 0.0 {
                hi = mid
            } else {
                lo = mid
            }
        }
        let want = fluid.at_temperature(lo).unwrap().p;
        let got = h.end("p0");
        g.note(&format!(
            "{what}: {p} Pa to {got:.0}, the balances {want:.0}; saturation {:.4} K, gas {:.4}, liquid {:.4}",
            h.end("TSat"),
            h.end("gasTemperature"),
            h.end("liquidTemperature")
        ));
        assert!((got > p) == (warm > 0.0));
        g.below(&format!("{what}: pressure at the end"), (got / want - 1.0).abs(), 1e-2);
        h.done();
    }
    g.judge(&[]);
}

/// The vent: the pressure it holds, and the books from the file. Gas alone,
/// heated at a held pressure, against the tables' law.
#[test]
fn p4_a_vent_that_holds_the_pressure() {
    let mut g = Gate::new("P4");
    for (name, set, more) in [("at rest", 101325.0, ""), ("violent", 101800.0, SWAY)] {
        let mut t = tank(12, 5.0, more);
        t.space = format!(r#"{{ "vent": {{ "setPressure": {set}, "mode": "hold" }} }}"#);
        let h = t.run(&format!("vent {name}"));
        let (time, p, mass, gone, out, rate) =
            (h.col("t"), h.col("p0"), h.col("gasMass"), h.col("evaporatedMass"), h.col("ventedMass"), h.col("ventRate"));
        let over = h.rows.iter().fold(0.0f64, |m, r| m.max(r[p] / set - 1.0));
        let open: Vec<_> = h.rows.iter().filter(|r| r[rate] > 0.0).collect();
        let held = open.iter().fold(0.0f64, |m, r| m.max((r[p] / set - 1.0).abs()));
        let end = h.rows.last().unwrap();
        g.note(&format!("{name}: {:.4e} kg evaporated, {:.4e} kg vented, open in {} of {} steps", end[gone], end[out], open.len(), h.rows.len() - 1));
        assert!(end[out] > 0.0 && h.said.contains("boil-off: ") && h.said.contains("it holds for this motion and this age of the layer alone"));
        g.below(&format!("{name}: pressure above the set one"), over, 1e-4);
        g.below(&format!("{name}: pressure while the vent is open"), held, 1e-4);
        g.below(&format!("{name}: vented, against the gas's balance"), ((h.rows[0][mass] + end[gone] - end[mass]) / end[out] - 1.0).abs(), 1e-5);
        let sum: f64 = h.rows.windows(2).map(|w| w[1][rate] * (w[1][time] - w[0][time])).sum();
        g.below(&format!("{name}: the rates' sum against what was vented"), (sum / end[out] - 1.0).abs(), 1e-5);
        h.done();
    }
    for (fluid, p, flux) in GASES {
        let mut t = heated(fluid, p, flux);
        t.space = format!(r#"{{ "vent": {{ "setPressure": {p} }} }}"#);
        let h = t.run(&format!("p4 {}", fluid.name()));
        assert!(h.said.contains("vent: ") && h.said.contains("let out at"));
        let law = ofgpu::gas_law::Law::of(fluid, p).unwrap();
        // At one pressure dQ = m d(u + p/rho), and what does not fit leaves.
        let state = |t: f64| {
            let rho = law.density(p, t).unwrap();
            (rho, law.energy(rho, t) + p / rho)
        };
        let (volume, n) = (t.size.iter().product::<f64>(), 200);
        let dq = flux * t.size[1] * t.size[2] * t.end / f64::from(n);
        let slope = |t: f64| {
            let ((_, a), (_, b)) = (state(t - 0.01), state(t + 0.01));
            dq / (volume * state(t).0 * (b - a) / 0.02)
        };
        let start = t.at().t + 1.0;
        let mut hot = start;
        for _ in 0..n {
            hot += slope(hot + 0.5 * slope(hot));
        }
        let by_law = volume * (state(start).0 - state(hot).0);
        g.note(&format!("{} heated at a held pressure: {:.4e} kg vented, {by_law:.4e} by the law", fluid.name(), h.end("ventedMass")));
        g.below(&format!("{}: gas alone, vented against the tables' law", fluid.name()), (h.end("ventedMass") / by_law - 1.0).abs(), 1e-3);
        h.done();
    }
    g.judge(&[]);
}

/// A closed run cut in two is the whole one, to the bit, with the vent open, the
/// tank moving and buoyancy on; and a checkpoint without the gas is refused.
#[test]
fn a_closed_run_cut_in_two_is_the_whole_one() {
    let mut t = tank(8, 0.625, &format!(r#"{SWAY}, "buoyancy": true"#));
    t.space = r#"{ "vent": { "setPressure": 101330 } }"#.into();
    // Fixed steps that floating point adds up exactly, for a checkpoint in the middle.
    let whole = t.text().replace(r#""adjustTimeStep": true, "maxCo": 0.4"#, r#""adjustTimeStep": false"#).replace(r#""deltaT": 0.001"#, r#""deltaT": 0.00390625"#);
    let one = History::of(&whole, "whole", &["-restartWrite", "80"]);
    // The first half alone, then the rest from its checkpoint.
    let half = History::of(&whole.replace(r#""endTime": 0.625"#, r#""endTime": 0.3125"#), "half", &["-restartWrite", "80"]);
    let from = folder("half").join("case_jsonc/restart.mcr");
    let kept = half.rows.len();
    assert!(half.end("ventedMass") > 0.0, "the vent is to be open by then");
    let rest = History::of(&whole, "half", &["-restartFrom", from.to_str().unwrap()]);
    assert_eq!(rest.rows.len(), one.rows.len());
    for (i, (a, b)) in one.rows.iter().zip(&rest.rows).enumerate() {
        for (k, (a, b)) in one.head.iter().zip(a.iter().zip(b)) {
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "row {i} (cut at {kept}), {k}: {a:e} whole, {b:e} cut in two");
        }
    }
    let written = |dir: &str, f: &str| std::fs::read(folder(dir).join("case_jsonc/0.625").join(f)).unwrap_or_else(|e| panic!("{dir} {f}: {e}"));
    for f in ["U", "p_rgh", "T"] {
        assert!(written("whole", f) == written("half", f), "{f} of the end differs");
    }
    // The same tank with its vapour let go: no gas in its checkpoint.
    let open = whole
        .replace(r#""gasSpace": { "vent": { "setPressure": 101330 } }, "phaseChange": { "model": "InterfaceHeat" }"#, r#""phaseChange": { "model": "InterfaceHeat", "layer": "age" }"#)
        .replace(r#"{ "match": "x0","#, r#"{ "match": "y1", "kind": "open", "p": { "type": "fixedValue", "value": 0 } }, { "match": "x0","#)
        .replace(r#""endTime": 0.625"#, r#""endTime": 0.1"#);
    assert!(!open.contains("gasSpace"));
    History::of(&open, "open", &["-restartWrite", "20"]);
    let from = folder("open").join("case_jsonc/restart.mcr");
    let out = program(&folder("whole").join("case.jsonc"), &["-restartFrom", from.to_str().unwrap()]);
    let said = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(!out.status.success() && said.contains("gasSpace"), "{said}");
    for dir in ["whole", "half", "open"] {
        std::fs::remove_dir_all(folder(dir)).ok();
    }
}

/// What a case may not state beside `vof.gasSpace` and `vof.buoyancy`, each
/// refused by its key, before a step.
#[test]
fn refusals_of_a_closed_tank() {
    let text = tank(4, 0.01, "").text();
    let dir = folder("refusals");
    let refused = |text: &str, word: &str| {
        std::fs::write(dir.join("case.jsonc"), text).unwrap();
        let out = program(&dir.join("case.jsonc"), &["-noWrite"]);
        let said = String::from_utf8_lossy(&out.stderr).to_string();
        assert!(!out.status.success() && said.contains(word), "{word}: {said}");
    };
    let change = |from: &str, to: &str| {
        assert!(text.contains(from), "{from}");
        text.replace(from, to)
    };
    let (space, model) = (r#""gasSpace": {}"#, r#""phaseChange": { "model": "InterfaceHeat" }"#);
    let with = |more: &str| format!(r#""phaseChange": {{ "model": "InterfaceHeat", {more} }}"#);
    refused(&change(space, r#""gasSpace": { "pressure": 1e5 }"#), "vof.pressure states it");
    refused(&change(space, r#""gasSpace": { "vent": {} }"#), "setPressure");
    refused(&change(space, r#""gasSpace": { "vent": { "setPressure": 1e5 } }"#), "starts above it");
    refused(&change(space, r#""gasSpace": { "vent": { "setPressure": 9e6 } }"#), "tables of the gas end");
    refused(&change(space, r#""gasSpace": { "vent": { "setPressure": 2e5, "mode": "cycle" } }"#), "hold");
    refused(&change(space, r#""gasSpace": { "gasGamma": 1.4 }"#), "gasGamma");
    refused(&change(space, r#""gasSpace": {}, "phases": [ { "name": "a" }, { "name": "b", "rho": 4 } ]"#), "vof.phases[1].rho");
    refused(&change(&format!(", {model}"), ""), "vof.phaseChange");
    refused(&change(model, r#""phaseChange": { "model": "Lee", "rEvap": 0.1, "rCond": 0.1 }"#), "InterfaceHeat");
    refused(&change(model, &with(r#""layer": "none""#)), "vof.phaseChange.layer");
    refused(&change(model, &with(r#""kinetics": "Tanasawa", "sigma": 0.5"#)), "vof.phaseChange.kinetics");
    refused(&change(r#""kind": "PIMPLE""#, r#""kind": "PIMPLE", "outerCorrectors": 2"#), "nOuterCorrectors");
    let open = r#"{ "match": "y1", "kind": "open", "p": { "type": "fixedValue", "value": 0 } }, { "match": "x0","#;
    refused(&change(r#"{ "match": "x0","#, open), "make every side a wall");
    refused(&change(space, r#""phases": [ { "name": "a", "beta": 0.004 }, { "name": "b" } ]"#), "read with vof.buoyancy: true alone");
    refused(&change(space, r#""buoyancy": true, "phases": [ { "name": "a" }, { "name": "b", "beta": 0.01 } ]"#), "1/T");
    refused(&change(&format!("{space}, {model}"), r#""buoyancy": true"#), "vof.buoyancy: what is warm rises");
    // Neither has kernels a step is recorded from (SPEC-LIT 81.16).
    let vented = change(&format!("{space}, {model}"), &format!(r#""buoyancy": true, {model}"#)).replace(r#"{ "match": "x0","#, open);
    for (text, word) in [(&text, "-graph: vof.gasSpace"), (&vented, "-graph: vof.buoyancy")] {
        std::fs::write(dir.join("case.jsonc"), text).unwrap();
        let out = program(&dir.join("case.jsonc"), &["-noWrite", "-graph"]);
        let said = String::from_utf8_lossy(&out.stderr).to_string();
        assert!(!out.status.success() && said.contains(if SINGLE { "-graph: the single build" } else { word }), "{word}: {said}");
    }
    refused(&change(r#""max": [9,0.4,9]"#, r#""max": [9,9,9]"#), "the tank is full");
    std::fs::remove_dir_all(dir).ok();
}

/// Without a fluid by its name: the gas law from what the case states.
#[test]
fn a_gas_by_its_stated_values() {
    let mut g = Gate::new("stated");
    let mut t = Closed::new(Fluid::Nitrogen, 101325.0, [1.6e-3; 3], [4, 16, 1], 0.4e-3);
    (t.warm[0], t.end, t.dt, t.more) = (2.0, 1.5, [1e-3, 0.05], STILL.into());
    let s = t.at();
    let phase = |name: &str, f: &ofgpu::saturation::Phase| format!(r#"{{ "name": "{name}", "rho": {}, "nu": {}, "cp": {}, "kappa": {} }}"#, f.rho, f.mu / f.rho, f.cp, f.kappa);
    let named = r#""fluid": "nitrogen", "pressure": 101325, "gasSpace": {}, "phaseChange": { "model": "InterfaceHeat" }"#;
    assert!(t.text().contains(named));
    let stated = |pressure: &str| {
        t.text().replace(
            named,
            &format!(
                r#""phases": [ {}, {} ], "gasSpace": {{ {pressure} }}, "phaseChange": {{ "model": "InterfaceHeat", "TSat": {}, "latentHeat": {} }}"#,
                phase("a", &s.liquid),
                phase("b", &s.vapour),
                s.t,
                s.latent
            ),
        )
    };
    let h = History::of(&stated(r#""pressure": 101325"#), "stated", &[]);
    let (p, sat) = (h.end("p0"), h.end("TSat"));
    // Clausius and Clapeyron with the vapour's own p/(rho T) as its gas constant
    let gas = s.p / (s.vapour.rho * s.t);
    let off = ((p / s.p).ln() - s.latent / gas * (1.0 / s.t - 1.0 / sat)).abs();
    g.below("ln p against Clausius and Clapeyron", off, if SINGLE { 1e-5 } else { 1e-6 });
    let by_name = t.run("by name");
    let q = by_name.end("p0");
    g.note(&format!("nitrogen +2 K is at {p:.0} Pa by the stated values, {q:.0} Pa by its equation"));
    g.below("the rise of the pressure, stated over by its name, less 1", ((p - s.p) / (q - s.p) - 1.0).abs(), 0.1);
    let dir = folder("stated");
    std::fs::write(dir.join("case.jsonc"), stated("")).unwrap();
    let said = String::from_utf8_lossy(&program(&dir.join("case.jsonc"), &["-noWrite"]).stderr).to_string();
    assert!(said.contains("vof.gasSpace.pressure: missing"), "{said}");
    h.done();
    by_name.done();
    g.judge(&[]);
}

/// The cells' values of a scalar field the run wrote.
fn field(dir: &Path, time: &str, name: &str) -> Vec<f64> {
    let path = dir.join("case_jsonc").join(time).join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let from = text.split("internalField").nth(1).expect("internalField");
    let list = &from[from.find('(').expect("a list") + 1..];
    list[..list.find(')').expect("its end")].split_whitespace().map(|w| w.parse().unwrap()).collect()
}

/// The heated cavity of de Vahl Davis, all liquid: mean Nusselt number, by the
/// heat that the wall's cells take over half a cell. One face of the floor has
/// the pressure's level; what leaves through it is nothing, for nothing comes in.
#[test]
fn p6_a_heated_cavity() {
    let mut g = Gate::new("P6");
    for (ra, known) in [(1e4, 2.243), (1e5, 4.519)] {
        let n = 64;
        // Pr = nu/a = 0.71, Ra = g beta dT L3/(nu a)
        let a = (9.81 * 1e-3 * 1e-3 / (0.71 * ra) as f64).sqrt();
        let end = format!("{:.0}", 0.3 * 0.01 / a);
        let cell = 0.1 / n as f64;
        let text = format!(
            r#"{{ "name": "cavity",
            "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0,0,0], "max": [0.1,0.1,0.01] }}, "cells": [{n},{n},1],
              "boundaries": {{ "xmin": "warm", "xmax": "cold", "ymin": "y0", "ymax": "y1", "zmin": "z0", "zmax": "z1" }},
              "regions": [ {{ "name": "level", "on": "ymin", "shape": {{ "kind": "box", "min": [0.05,0,0], "max": [{},0,0.01] }} }} ] }},
            "physics": {{ "gravity": [0, -9.81, 0], "fluid": {{ "nu": 2e-7, "Pr": 0.71, "Prt": 0.85, "TRef": 300 }}, "buoyancy": "densityRatio" }},
            "vof": {{ "phases": [ {{ "name": "l", "rho": 1000, "nu": {}, "cp": 1000, "kappa": {}, "beta": 1e-3 }}, {{ "name": "g", "rho": 1, "nu": 1e-5, "cp": 1000, "kappa": 0.02 }} ],
              "sigma": 0, "buoyancy": true, "phaseChange": {{ "model": "InterfaceHeat", "TSat": 300, "latentHeat": 2e5 }} }},
            "patches": [ {{ "match": "warm", "kind": "wall", "T": {{ "type": "fixedValue", "value": 300.5 }} }}, {{ "match": "cold", "kind": "wall", "T": {{ "type": "fixedValue", "value": 299.5 }} }},
              {{ "match": "level", "kind": "wall", "p": {{ "type": "fixedValue", "value": 0 }}, "T": {{ "type": "zeroGradient" }} }},
              {{ "match": "z.", "kind": "empty" }}, {{ "match": ".*", "kind": "wall", "T": {{ "type": "zeroGradient" }} }} ],
            "initial": {{ "U": [0,0,0], "p": 0, "alpha": 1, "T": 300 }},
            {}, "run": {{ "endTime": {end}, "deltaT": 0.05, "maxDeltaT": 1, "adjustTimeStep": true, "maxCo": 0.5 }} }}"#,
            0.05 + cell,
            0.71 * a,
            a * 1e6,
            NUMERICS
        );
        let h = History::of(&text, &format!("cavity {ra}"), &[]);
        let th = field(&h.dir, &end, "T");
        let side = |x: usize, wall: f64| (0..n).map(|j| (wall - th[x + n * j]).abs()).sum::<f64>() * 2.0;
        let (warm, cold) = (side(0, 300.5), side(n - 1, 299.5));
        let what = format!("Ra {ra:.0e}, {n} cells");
        g.note(&format!("{what}: Nu {warm:.3} at the warm wall, {cold:.3} at the cold one, known {known}; {} steps", h.rows.len() - 1));
        g.below(&format!("{what}: mean Nusselt number"), ((0.5 * (warm + cold)) / known - 1.0).abs(), 0.03);
        g.below(&format!("{what}: the two walls, steady"), (warm / cold - 1.0).abs(), 0.01);
        h.done();
    }
    g.judge(&[]);
}

/// Liquid at rest whose upper half is 1 K warmer than the lower stays so, with
/// either of the two gravities; one half beside the other does not.
#[test]
fn layers_of_liquid_with_buoyancy() {
    let mut g = Gate::new("layers");
    let at = Fluid::Nitrogen.at_pressure(101325.0).unwrap();
    // half of what 1 K weighs over the depth, all made motion
    let fast = (9.81 * Fluid::Nitrogen.expansion(&at) * 0.2).sqrt();
    for (how, cold) in [("mixture", "[9,0.1,9]"), ("sharp", "[9,0.1,9]"), ("mixture", "[0.2,0.2,9]"), ("sharp", "[0.2,0.2,9]")] {
        let mut t = Closed::new(Fluid::Nitrogen, 101325.0, [0.4, 0.4, 0.0125], [32, 32, 1], 0.2);
        (t.end, t.more) = (2.0, r#", "buoyancy": true"#.into());
        t.regions = format!(r#", {{ "box": {{ "min": [-1,-1,-1], "max": {cold} }}, "alpha": 1, "T": {} }}"#, at.t - 1.0);
        let still = cold.starts_with("[9");
        t.more += &format!(r#", "interfaceGravity": "{how}""#);
        let h = History::of(&t.text(), &format!("layers {how} {still}"), &[]);
        let path = h.dir.join("case_jsonc/2/U");
        let u = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let u = u.split("internalField").nth(1).unwrap().split("boundaryField").next().unwrap().to_string();
        let words: Vec<f64> = u.split(['(', ')', ' ', '\n']).filter_map(|w| w.parse().ok()).collect();
        let speed = words.iter().skip(1).fold(0.0f64, |m, v| m.max(v.abs()));
        g.note(&format!("{how}: {speed:.2e} m/s after 2 s, {}, sqrt(g beta dT H) {fast:.2e}", if still { "warm above cold" } else { "side by side" }));
        if still {
            g.below(&format!("{how}, warm above cold: speed over the scale"), speed / fast, 0.05);
        } else {
            g.below(&format!("{how}, side by side: scale over the speed"), fast / speed, 4.0);
        }
        h.done();
    }
    g.judge(&[]);
}

/// The heat a flat layer passes while the surface's temperature goes as `f(t)`
/// from the liquid's, K, over cells `h` high: W/m2 against the time. The test
/// sets the surface's temperature before every step.
fn driven(h: f64, dt: f64, steps: usize, f: impl Fn(f64) -> f64) -> Vec<[f64; 2]> {
    use ofgpu::io::case_vof as cv;
    use ofgpu::{Gpu, GpuMesh, Scalar};
    let t = Closed::new(Fluid::Nitrogen, 101325.0, [4.0 * h, 48.0 * h, h], [4, 48, 1], 40.5 * h);
    let dir = folder(&format!("driven {h} {dt} {steps}"));
    std::fs::write(dir.join("case.jsonc"), t.text()).unwrap();
    let json = ofgpu::io::case_json::read_case_jsonc(&dir.join("case.jsonc")).unwrap();
    let l = cv::lower_for_vof(&json).unwrap();
    let gpu = Gpu::new(0).unwrap();
    let hm = ofgpu::io::polymesh::build_host_mesh(&cv::vof_raw_mesh(&l).unwrap()).unwrap();
    let m = GpuMesh::upload(&gpu, &hm).unwrap();
    let props = cv::vof_properties(&l).unwrap();
    let mut change = cv::vof_phase_change(&l).unwrap().unwrap();
    if let ofgpu::vof::PhaseChangeModel::InterfaceHeat { layer, .. } = &mut change {
        *layer = layer.settled(&props, false).unwrap().0;
    }
    let mut vof = ofgpu::vof::Vof::new(&gpu, &hm, &m, props, cv::vof_controls(&l).unwrap()).unwrap();
    vof.enable_energy(&gpu, cv::vof_thermal(&l, &props).unwrap().unwrap()).unwrap();
    vof.enable_phase_change(&gpu, change).unwrap();
    vof.enable_gas_space(&gpu, &cv::vof_gas_space(&l).unwrap().0.unwrap()).unwrap();
    let raw = cv::vof_fields(&l, &hm).unwrap();
    use ofgpu::field_setup::{setup_scalar_field, setup_vector_field};
    setup_scalar_field(&gpu, vof.alpha_mut(), &raw.alpha, &hm).unwrap();
    setup_vector_field(&gpu, vof.u_mut(), &raw.u, &hm).unwrap();
    setup_scalar_field(&gpu, vof.p_rgh_mut(), &raw.p_rgh, &hm).unwrap();
    setup_scalar_field(&gpu, vof.temperature_mut().unwrap(), raw.t.as_ref().unwrap(), &hm).unwrap();
    vof.initialise(&gpu).unwrap();
    let mut out = Vec::new();
    for i in 0..steps {
        // the surface's temperature in the middle of the step
        let (now, before) = (f((i as f64 + 0.5) * dt), if i > 0 { f((i as f64 - 0.5) * dt) } else { 0.0 });
        let (mut s, age) = vof.gas_state(&gpu).unwrap().map(|(s, age)| (s, gpu.download(age).unwrap())).unwrap();
        (s.surf[0], s.moved) = (now, [now - before, 0.0]);
        vof.restore_gas_state(&gpu, &s, &age).unwrap();
        vof.step(&gpu, dt as Scalar).unwrap();
        let k = vof.interface_heat(&gpu).unwrap().unwrap();
        out.push([(i as f64 + 0.5) * dt, k.liquid_heat / k.area]);
    }
    std::fs::remove_dir_all(dir).ok();
    out
}

/// The age's law under a surface whose temperature moves, and its own shortfall:
/// THEORY 14.3 has 13.4 % under a ramp, a quarter under a sine.
#[test]
fn p5_a_surface_whose_temperature_moves() {
    use std::f64::consts::PI;
    let mut g = Gate::new("P5");
    let at = Fluid::Nitrogen.at_pressure(101325.0).unwrap().liquid;
    let a = at.kappa / (at.rho * at.cp);
    let (h, dt, rate) = (5e-3, 0.01, 0.05);
    // k dT/sqrt(pi a t) under a step; under c t: 2 k c sqrt(t/(pi a))
    let v = driven(h, dt, 1000, |t| rate * t);
    let error = |t: f64| {
        let [t, q] = v[(t / dt) as usize];
        q / (-2.0 * at.kappa * rate * (t / (PI * a)).sqrt()) - 1.0
    };
    g.note(&format!("a ramp, cells of 5 mm: heat {:+.1} % at 1 s, {:+.1} % at 5 s, {:+.1} % at 9.9 s", 100.0 * error(1.0), 100.0 * error(5.0), 100.0 * error(9.9)));
    g.below("a ramp: heat against the law's own -13.4 %", (error(9.9) + 0.1340).abs(), 0.01);
    g.below("a ramp: heat against the exact one", error(9.9).abs(), 0.02);
    let (w, size) = (2.0 * PI / 10.0, 0.1);
    let v = driven(h, dt, 2500, |t| size * (w * t).sin());
    // the last period: amplitude and lead of the first harmonic, and the peak
    let (mut s, mut c, mut peak) = (0.0, 0.0, 0.0f64);
    for [t, q] in &v[1500..] {
        s += q * (w * t).sin() * dt / 5.0;
        c += q * (w * t).cos() * dt / 5.0;
        peak = peak.max(q.abs());
    }
    let exact = at.kappa * size * (w / a).sqrt();
    let lead = (-c).atan2(-s).to_degrees();
    g.note(&format!("a sine of 10 s: first harmonic {:.3} of the exact one, {lead:.1} degrees ahead (exact 45); peak {:.3}", s.hypot(c) / exact, peak / exact));
    g.below("a sine: amplitude", (s.hypot(c) / exact - 1.0).abs(), 0.15);
    g.below("a sine: amplitude against the fast solver's 25 % low", (s.hypot(c) / exact - 0.75).abs(), 0.03);
    g.below("a sine: peak", (peak / exact - 1.0).abs(), 0.15);
    g.judge(&["a ramp: heat against the exact one", "a sine: amplitude"]);
}
