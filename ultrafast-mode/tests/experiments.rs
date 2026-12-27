// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Three published experiments against this solver (THEORY.md 9.9 and 9.11), from the case files and
//! the read-off curves of `experiments/`: a tank of liquid hydrogen whose gas is pressed up,
//! shut and shaken (Moran and others 1994), and the sideways force of water in a lying
//! cylinder (Kirar and others 2027), and water under its own steam in a lying tank that is
//! turned end over end (Grotle and Aesoy 2017). Nothing here is tuned; what is missed is printed.
//!
//! `cargo test --release --test experiments -- --ignored --nocapture`

mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use common::Gate;

const PSI: f64 = 6894.757;

/// What is missed, as THEORY.md 9.9 states it.
const KNOWN_A: [&str; 3] = ["869, pressure at 100 s, psi off", "869, pressure at 250 s, psi off", "869, steepest fall, factor off"];
const KNOWN_MIXING: [&str; 1] = ["869, three meshes, points apart"];
const KNOWN_B: [&str; 2] = ["0.8 Hz, 25 %: rms, % off", "1.6 Hz, 75 %: rms, % off"];

/// What is missed, as THEORY.md 9.11 states it.
const KNOWN_C: [&str; 8] = [
    "0.29 Hz, 10 s: with, factor off", "0.29 Hz, 30 s: with, factor off", "0.29 Hz, 60 s: with, factor off",
    "0.40 Hz, 10 s: with further off than without, points", "0.40 Hz, 30 s: with further off than without, points", "0.40 Hz, 60 s: with further off than without, points",
    "0.57 Hz, 5 s: with, factor off", "0.57 Hz, 5 s: without, factor off",
];
/// Lost of its pressure by the lying tank at 0.29 Hz after 10 s, second start, 64 cells, with `mixing`.
const LOST_10: f64 = 0.0121;

/// Test 869 on 32 cells 50 s after the valve closed, psia.
const AFTER_50: f64 = 34.69;

/// The columns of a table, the lines that begin with # left out.
struct Table(HashMap<String, Vec<f64>>);
impl Table {
    fn read(p: &Path) -> Self {
        let text = std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        let mut lines = text.lines().filter(|l| !l.starts_with('#'));
        let names: Vec<&str> = lines.next().expect("a head").split(',').collect();
        let mut v = vec![Vec::new(); names.len()];
        for l in lines {
            l.split(',').zip(&mut v).for_each(|(w, v)| v.push(w.parse().unwrap_or(f64::NAN)));
        }
        Self(names.iter().map(|n| n.to_string()).zip(v).collect())
    }
    fn get(&self, name: &str) -> &[f64] {
        self.0.get(name).unwrap_or_else(|| panic!("no column {name}"))
    }
}

fn at(x: &[f64], y: &[f64], q: f64) -> f64 {
    let i = x.partition_point(|v| *v < q).clamp(1, x.len() - 1);
    let s = ((q - x[i - 1]) / (x[i] - x[i - 1])).clamp(0.0, 1.0);
    y[i - 1] + s * (y[i] - y[i - 1])
}

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("experiments")
}

/// More options for every run, as `UF_EXPERIMENTS="-maxCo 1"`.
fn extra() -> Vec<String> {
    std::env::var("UF_EXPERIMENTS").unwrap_or_default().split_whitespace().map(String::from).collect()
}

/// Runs a case of `experiments/` as a user would; `cells` across its first axis, `growth` of
/// the sway in s in place of the case's own; `mixing`: with waves that mix the layer (THEORY.md 9.10).
fn run(name: &str, cells: usize, end: Option<f64>, growth: Option<f64>, mixing: bool) -> Result<PathBuf, String> {
    run_as(name, cells, mixing, "", &|case| {
        if let Some(end) = end {
            case["run"]["endTime"] = end.into();
        }
        if let Some(s) = growth {
            case["vof"]["motion"]["rampTime"] = s.into();
        }
    })
}

/// The same with whatever `edit` does to the case; `tag` tells its folder from the others.
fn run_as(name: &str, cells: usize, mixing: bool, tag: &str, edit: &dyn Fn(&mut serde_json::Value)) -> Result<PathBuf, String> {
    let text = std::fs::read_to_string(data().join(format!("{name}.jsonc"))).expect("the case");
    let text: String = text.lines().filter(|l| !l.starts_with("//")).collect();
    let mut case: serde_json::Value = serde_json::from_str(&text).expect("json");
    let own: Vec<f64> = case["mesh"]["cells"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    case["mesh"]["cells"] = own.iter().map(|n| (n * cells as f64 / own[0]).round() as usize).collect();
    edit(&mut case);
    if mixing {
        case["vof"]["phaseChange"]["mixing"] = "waves".into();
    }
    let dir = std::env::temp_dir().join(format!("uf_experiments_{}_{name}_{cells}{tag}{}", std::process::id(), if mixing { "_mixing" } else { "" }));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("case.json"), case.to_string()).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_ofgpu-ultrafast")).arg(dir.join("case.json")).args(extra()).arg("-out").arg(dir.join("out")).output().unwrap();
    if !out.status.success() {
        let said = String::from_utf8_lossy(&out.stderr).into_owned();
        return Err(said.lines().last().unwrap_or_default().to_string());
    }
    Ok(dir.join("out"))
}

/// What a test of the hydrogen tank gave: pressures in psia over the time since the valve closed,
/// and the mean of time of the layer's diffusivity over the molecular one.
struct Shaken { t: Vec<f64>, p: Vec<f64>, mixing: f64 }
impl Shaken {
    fn of(dir: &Path) -> Self {
        let h = Table::read(&dir.join("tankHistory.csv"));
        let t = h.get("t").to_vec();
        let mixed = h.0.get("layerMixing").map_or(0.0, |m| (1..t.len()).map(|i| m[i] * (t[i] - t[i - 1])).sum::<f64>());
        Self { mixing: mixed / t[t.len() - 1], p: h.get("p0").iter().map(|p| p / PSI).collect(), t }
    }
    fn at(&self, t: f64) -> f64 {
        at(&self.t, &self.p, t)
    }
    fn lowest(&self) -> f64 {
        self.p.iter().copied().fold(f64::MAX, f64::min)
    }
    /// The steepest fall over a second, for their data are once a second.
    fn steepest(&self) -> f64 {
        let end = self.t[self.t.len() - 1] - 1.0;
        (0..(end * 20.0) as usize).map(|i| 0.05 * i as f64).fold(0.0, |m, t| f64::max(m, self.at(t) - self.at(t + 1.0)))
    }
}

/// `(collapse in %, the run)` of one reading of Table I.
fn reading(table: &Table, i: usize, cells: usize, mixing: bool) -> (f64, Shaken) {
    let n = table.get("reading")[i] as usize;
    let run = Shaken::of(&run(&format!("ksite_{n}"), cells, None, None, mixing).expect("a run"));
    let (before, after) = (table.get("before")[i], table.get("after")[i]);
    (100.0 * (after - run.lowest()) / (after - before), run)
}

#[test]
#[ignore = "some twenty minutes"]
fn a_hydrogen_shaken_in_a_shut_tank() {
    let mut g = Gate::new("SLO-08 A");
    let table = Table::read(&data().join("ksite.csv"));
    let get = |n: &str, i: usize| table.get(n)[i];
    let (mut near, mut shaken) = (0, Vec::new());
    println!("reading  inch  gas %  | lowest, psia   | collapse, %  | steepest, psi/s   (solver, measured)");
    for i in 0..table.get("reading").len() {
        let (collapse, run) = reading(&table, i, 48, false);
        let n = get("reading", i);
        println!(
            "{n:7}  {:4}  {:5}  | {:6.2} {:6.2}  | {collapse:5.0} {:5.0}  | {:6.2} {:6.2}",
            get("inch", i), get("gas", i), run.lowest(), get("lowest", i), get("collapse", i), run.steepest(), get("steepest", i)
        );
        near += usize::from((collapse - get("collapse", i)).abs() <= 20.0);
        if n == 870.0 || n == 869.0 {
            let curve = Table::read(&data().join(format!("ksite_{n}.csv")));
            let fig = |t: f64| at(curve.get("t"), curve.get("psia"), t);
            for t in [10.0, 20.0, 50.0, 100.0, 150.0, 250.0].into_iter().filter(|t| *t <= run.t[run.t.len() - 1] + 0.1) {
                println!("         {t:4} s: {:.2} psia, measured {:.2}", run.at(t), fig(t));
            }
            let factor = (run.steepest() / get("steepest", i)).ln().abs().exp();
            if n == 870.0 {
                g.below("870, lowest pressure, psi off", (run.lowest() - 18.0).abs(), 2.0);
                g.below("870, steepest fall, factor off", factor, 2.0);
            } else {
                g.below("869, pressure at 100 s, psi off", (run.at(100.0) - fig(100.0)).abs(), 1.5);
                g.below("869, pressure at 250 s, psi off", (run.at(250.0) - fig(250.0)).abs(), 1.5);
                g.below("869, steepest fall, factor off", factor, 2.0);
            }
        }
        shaken.push((get("inch", i), get("gas", i), collapse));
    }
    g.above("readings whose collapse is within 20 points", near as f64, 7.0);
    // Like volumes of gas: 13 to 15, 31 to 36 and 51 to 54 %.
    let class = |gas: f64| if gas < 20.0 { 0 } else if gas < 45.0 { 1 } else { 2 };
    let wrong = shaken.iter().filter(|a| a.0 < 1.0).flat_map(|a| shaken.iter().filter(move |b| b.0 > 1.0 && class(a.1) == class(b.1) && b.2 <= a.2)).count();
    g.below("pairs of like gas where 0.5 in falls further than 1.5 in", wrong as f64, 0.0);
    for i in (0..shaken.len()).filter(|i| matches!(get("reading", *i) as usize, 869 | 870)) {
        let all = [reading(&table, i, 32, false).0, shaken[i].2, reading(&table, i, 64, false).0];
        println!("{} on 32, 48 and 64 cells: collapse {:.0}, {:.0}, {:.0} %", get("reading", i), all[0], all[1], all[2]);
        let spread = all.iter().copied().fold(f64::MIN, f64::max) - all.iter().copied().fold(f64::MAX, f64::min);
        g.below(if get("reading", i) == 870.0 { "870, three meshes, points apart" } else { "869, three meshes, points apart" }, spread, 10.0);
    }
    g.judge(&KNOWN_A);
}

/// The same nine with waves that mix the layer, beside them as they are without. 869 and 870 are
/// among the nine points the law was made from (THEORY.md 9.10): they cannot test it.
#[test]
#[ignore = "some fifty minutes"]
fn a_hydrogen_with_waves_that_mix() {
    let mut g = Gate::new("UF-14");
    let table = Table::read(&data().join("ksite.csv"));
    println!("reading  inch  gas %  | collapse, %: without, with, measured | steepest, psi/s: the same three | mean Nu");
    for i in 0..table.get("reading").len() {
        let get = |n: &str| table.get(n)[i];
        let (n, measured) = (get("reading"), get("collapse"));
        let [(before, old), (now, new)] = [false, true].map(|m| reading(&table, i, 48, m));
        println!(
            "{n:7}  {:4}  {:5}  | {before:5.1} {now:5.1} {measured:3.0} | {:5.2} {:5.2} {:5.2} | {:.2}",
            get("inch"), get("gas"), old.steepest(), new.steepest(), get("steepest"), new.mixing
        );
        if get("inch") > 1.0 {
            g.below(&format!("{n}: further off than without, points"), (now - measured).abs() - (before - measured).abs(), 3.0);
        } else if n != 869.0 {
            g.below(&format!("{n}: collapse, points off"), (now - measured).abs(), 20.0);
        } else {
            let curve = Table::read(&data().join("ksite_869.csv"));
            for t in [100.0, 250.0] {
                let fig = at(curve.get("t"), curve.get("psia"), t);
                println!("         {t:4} s: {:.2} psia, without {:.2}, measured {fig:.2}", new.at(t), old.at(t));
                g.below(&format!("869, pressure at {t} s, psi off"), (new.at(t) - fig).abs(), 1.5);
            }
            g.below("869, steepest fall, factor off", (new.steepest() / get("steepest")).ln().abs().exp(), 2.0);
            g.above("869, mean Nu", new.mixing, 5.7);
            g.below("869, mean Nu", new.mixing, 9.7);
            let all = [reading(&table, i, 32, true).0, now, reading(&table, i, 64, true).0];
            println!("869 on 32, 48 and 64 cells: collapse {:.1}, {:.1}, {:.1} %", all[0], all[1], all[2]);
            let spread = all.iter().copied().fold(f64::MIN, f64::max) - all.iter().copied().fold(f64::MAX, f64::min);
            g.below("869, three meshes, points apart", spread, 5.0);
        }
    }
    g.judge(&KNOWN_MIXING);
}

/// The sideways force over (mass of the liquid x largest acceleration), solver against measurement.
struct Force {
    /// rms from the sixth period on: measured, and of the run.
    settled: [f64; 2],
    /// Of the six periods before: rms of the difference over the measured rms.
    first: f64,
    /// Equation 7 of the paper, over the whole signal; the same with the clock shifted by the
    /// time beside it, s, at which it is least.
    whole: f64,
    shifted: [f64; 2],
    /// Mean and largest `breakingRatio` from the sixth period on.
    ratio: [f64; 2],
}

fn rms(v: &[f64]) -> f64 {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
}

fn force(name: &str, cells: usize, periods: Option<f64>, growth: Option<f64>) -> Result<Force, String> {
    let hertz: f64 = name.split('_').nth(1).and_then(|w| w.parse().ok()).expect("cylinder_hertz_fill");
    let dir = run(name, cells, periods.map(|p| p / hertz), growth, false)?;
    let (loads, history) = (Table::read(&dir.join("tankLoads.csv")), Table::read(&dir.join("tankHistory.csv")));
    let curve = Table::read(&data().join(format!("{name}.csv")));
    let unit = 997.561 * history.get("liquidVolume")[0] * 0.01 * (2.0 * std::f64::consts::PI * hertz).powi(2);
    let last = loads.get("t").last().unwrap() * hertz + 1e-6;
    let (p, m): (Vec<f64>, Vec<f64>) = curve.get("periods").iter().zip(curve.get("force")).filter(|(p, _)| **p <= last).unzip();
    let own = |later: f64| p.iter().map(|p| at(loads.get("t"), loads.get("Fx"), p / hertz + later) / unit).collect::<Vec<_>>();
    let apart = |a: &[f64], b: &[f64]| (a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / a.len() as f64).sqrt();
    let range = m.iter().copied().fold(f64::MIN, f64::max) - m.iter().copied().fold(f64::MAX, f64::min);
    let (f, six) = (own(0.0), p.partition_point(|p| *p < 6.0));
    let shifted = (-60..=60).map(|i| 0.004 * i as f64).map(|s| [apart(&own(s), &m) / range, s]).min_by(|a, b| a[0].total_cmp(&b[0])).unwrap();
    let ratio: Vec<f64> = history.get("t").iter().zip(history.get("breakingRatio")).filter(|(t, r)| **t * hertz >= 6.0 && r.is_finite()).map(|(_, r)| *r).collect();
    Ok(Force {
        settled: [rms(&m[six..]), rms(&f[six..])],
        first: apart(&f[..six], &m[..six]) / rms(&m[..six]),
        whole: apart(&f, &m) / range,
        shifted,
        ratio: [ratio.iter().sum::<f64>() / ratio.len() as f64, ratio.iter().copied().fold(0.0, f64::max)],
    })
}

/// The sway grows in 4 s, chosen by the first six periods of the measured curves; what is
/// judged is the rest. Then, not judged, the growth of two periods chosen before the first run.
#[test]
#[ignore = "half an hour"]
fn b_water_in_a_lying_cylinder() {
    let mut g = Gate::new("SLO-08 B");
    for judged in [true, false] {
        println!("{}", if judged { "growth of 4 s" } else { "growth of two periods, not judged" });
        println!("Hz   full  cells | rms of the force: measured, solver | first six periods | eq. 7, shifted by | breakingRatio: mean, largest");
        for hertz in ["0.8", "1.2", "1.6", "2.4"] {
            for full in [25, 50, 75] {
                let meshes: &[usize] = if full == 50 && judged { &[48, 72, 96] } else { &[72] };
                for &cells in meshes {
                    let growth = (!judged).then(|| 2.0 / hertz.parse::<f64>().unwrap());
                    match force(&format!("cylinder_{hertz}_{full}"), cells, None, growth) {
                        Ok(q) => {
                            let ([m, s], [least, by], [mean, most]) = (q.settled, q.shifted, q.ratio);
                            let off = 100.0 * (s / m - 1.0);
                            println!("{hertz}  {full:3}   {cells:3}   | {m:.4}  {s:.4}  {off:+6.1} %           | {:.3}             | {:.3}  {least:.3}  {by:+.3} s | {mean:.2}  {most:.2}", q.first, q.whole);
                            if judged && cells == 72 {
                                let bar = if matches!(hertz, "0.8" | "1.6") { 10.0 } else { 20.0 };
                                g.below(&format!("{hertz} Hz, {full} %: rms, % off"), off.abs(), bar);
                            }
                        }
                        Err(why) => {
                            println!("{hertz}  {full:3}   {cells:3}   | {why}");
                            g.below(&format!("{hertz} Hz, {full} %, {cells} cells: runs that diverged"), 1.0, 0.0);
                        }
                    }
                }
            }
        }
    }
    g.judge(&KNOWN_B);
}

/// The first minute of the gently shaken tank and ten periods of the easiest cylinder on
/// coarse cells: that the cases still run and give what they gave.
#[test]
fn both_in_short() {
    let mut g = Gate::new("SLO-08 short");
    let table = Table::read(&data().join("ksite_869.csv"));
    let measured = at(table.get("t"), table.get("psia"), 50.0);
    let [still, mixed] = [false, true].map(|m| Shaken::of(&run("ksite_869", 32, Some(50.0), None, m).expect("a run")));
    println!("869 after 50 s: {:.2} psia, with waves that mix {:.2}, mean Nu {:.2}", still.at(50.0), mixed.at(50.0), mixed.mixing);
    g.below("869, pressure at 50 s, psi off", (still.at(50.0) - measured).abs(), 1.5);
    g.below("869, pressure at 50 s against that of numerics 13, psi", (still.at(50.0) - AFTER_50).abs(), 0.1);
    g.below("869 with waves that mix, pressure at 50 s, psi off", (mixed.at(50.0) - measured).abs(), 1.5);
    let [m, s] = force("cylinder_0.8_75", 48, Some(10.0), None).expect("a run").settled;
    g.below("0.8 Hz, 75 %, to 10 periods: rms, % off", 100.0 * (s / m - 1.0).abs(), 20.0);
    g.judge(&["869, pressure at 50 s, psi off"]);
}

/// Air in the steam of the lying tank, Pa: what was measured at the start less the steam's.
const AIR: f64 = 302_000.0 - 291_974.0;

/// What the lying tank lost of its pressure, measured or in a run.
/// `jump`: the largest change of the pressure in a step over what `most_a_step_can` allows it.
struct Steam { t: Vec<f64>, lost: Vec<f64>, mixing: f64, ratio: f64, jump: f64 }
impl Steam {
    /// `second`: the start that their Fig. 5 alone gives, 120 C with a layer 1280 s old.
    /// `more`: the angle this part of itself larger, to see what is chance.
    fn run(hertz: &str, cells: usize, end: f64, mixing: bool, second: bool, more: f64) -> Result<Self, String> {
        let tag = format!("{}{}", if second { "_second" } else { "" }, if more > 0.0 { format!("_{more:e}") } else { String::new() });
        let dir = run_as(&format!("grotle_{hertz}"), cells, mixing, &tag, &|case| {
            if more > 0.0 {
                case["vof"]["motion"]["rotation"]["z"][0]["amplitude"] = (3.0 * (1.0 + more)).into();
            }
            case["run"]["endTime"] = end.into();
            if second {
                case["vof"]["phaseChange"]["initialAge"] = 1280.0.into();
                case["initial"]["regions"].as_array_mut().unwrap().truncate(1);
            }
        })?;
        let h = Table::read(&dir.join("tankHistory.csv"));
        let (t, p) = (h.get("t").to_vec(), h.get("p0"));
        let mixed = h.0.get("layerMixing").map_or(0.0, |m| (1..t.len()).map(|i| m[i] * (t[i] - t[i - 1])).sum::<f64>());
        Ok(Self {
            lost: p.iter().map(|q| 1.0 - (q + AIR) / (p[0] + AIR)).collect(),
            mixing: mixed / t[t.len() - 1],
            ratio: h.get("breakingRatio").iter().copied().fold(0.0, f64::max),
            jump: (1..t.len()).map(|i| (p[i] - p[i - 1]).abs() / Self::most_a_step_can(&h, i)).fold(0.0, f64::max),
            t,
        })
    }
    /// Pa, the most that the pressure can move in the step to row `i` (THEORY.md 14.7): the heat
    /// that layers of age 0 at its start pass, in the liquid and in the gas at the surface and at
    /// the wall, all of the surface and the coldest liquid counted.
    fn most_a_step_can(h: &Table, i: usize) -> f64 {
        use std::f64::consts::PI;
        let ([rho, cp, kappa, nu], latent) = ([943.11, 4243.5, 0.68224, 0.00023203 / 943.11], 2179300.0);
        let ([rho_g, cp_g, kappa_g], p0, t0) = ([1.6094, 2256.6, 0.028104], 291974.0, 405.75);
        let (r, v) = (p0 / (rho_g * t0), h.get("gasMass")[0] / rho_g);
        let larger = |n: &str| h.get(n)[i].max(h.get(n)[i - 1]);
        let dt = h.get("t")[i] - h.get("t")[i - 1];
        // the integral of dt/sqrt(tau) from tau = 0 under the renewal b, THEORY.md 9.4
        let b = 0.08 * PI * (h.get("breakingLoss")[i - 1].max(0.0) / nu).sqrt();
        let young = if b * dt > 1e-6 { (2.0 / b).sqrt() * ((1.0 - (-2.0 * b * dt).exp()).sqrt().ln_1p() + b * dt) } else { 2.0 * dt.sqrt() };
        let mixed = h.0.get("layerMixing").map_or(1.0, |m| m[i]);
        let area = larger("interfaceArea");
        let liquid = (kappa * rho * cp * mixed / PI).sqrt() * (larger("TSat") - 393.15) * area * young;
        let (gas, wall) = (h.get("gasTemperature")[i], 2.0 * PI * 0.17365 * (0.89 + 0.17365));
        let own = (kappa_g * rho_g * cp_g / PI).sqrt() * 2.0 * dt.sqrt() * (area * (gas - h.get("TSat")[i]).abs() + wall * (gas - h.get("wallTemperature")[i]).abs());
        r / (cp_g - r) / v * (liquid / latent * cp_g * t0 + own)
    }
    /// To 30 s from their Fig. 11, after it and at rest from Fig. 6.
    fn measured(hertz: &str) -> Self {
        let column = format!("hz{}", hertz.replace('.', ""));
        let [short, long] = ["30s", "60s"].map(|n| Table::read(&data().join(format!("../tests/data/grotle2017_{n}.csv"))));
        let (mut t, mut lost) = (Vec::new(), Vec::new());
        if hertz != "rest" {
            let p = short.get(&column);
            t.extend(short.get("t"));
            lost.extend(p.iter().map(|q| 1.0 - q / p[0]));
        }
        let from = t.last().copied().unwrap_or(-1.0);
        for (at, p) in long.get("t").iter().zip(long.get(if hertz == "rest" { hertz } else { &column })) {
            if *at > from && p.is_finite() {
                t.push(*at);
                lost.push(1.0 - p);
            }
        }
        Self { t, lost, mixing: 0.0, ratio: 0.0, jump: 0.0 }
    }
    fn at(&self, t: f64) -> f64 {
        at(&self.t, &self.lost, t)
    }
}

/// The mixing by waves against measurements its law was not made from (THEORY.md 9.11). What
/// was chosen freely was chosen by the tank at rest and the temperatures at the start.
#[test]
#[ignore = "some twenty minutes"]
fn c_water_under_its_steam_turned_end_over_end() {
    let mut g = Gate::new("UF-15");
    let factor = |a: f64, b: f64| (a / b).ln().abs().exp();
    println!("Hz    start  cells mixing | lost, %, after 5, 10, 20, 30, 60 s | mean factor, largest breakingRatio");
    for (hertz, end, judged) in [("rest", 30.0, &[30.0][..]), ("0.29", 60.0, &[10.0, 30.0, 60.0]), ("0.40", 60.0, &[10.0, 30.0, 60.0]), ("0.57", 30.0, &[5.0, 10.0])] {
        let row = |s: &Steam| [5.0, 10.0, 20.0, 30.0, 60.0].iter().map(|t| if *t <= end { format!("{:5.1}", 100.0 * s.at(*t)) } else { "    -".into() }).collect::<Vec<_>>().join(" ");
        let fig = Steam::measured(hertz);
        println!("{hertz:5} measured            | {} |", row(&fig));
        for second in [false, true] {
            let mut found: Vec<[Option<Steam>; 2]> = Vec::new();
            for cells in [64usize, 96] {
                found.push([false, true].map(|mixing| {
                    let what = format!("{hertz:5} {}  {cells}    {}", if second { "second" } else { "first " }, if mixing { "waves" } else { "none " });
                    match Steam::run(hertz, cells, end, mixing, second, 0.0) {
                        Ok(s) => {
                            println!("{what} | {} | {:.2}, {:.2}", row(&s), s.mixing, s.ratio);
                            Some(s)
                        }
                        Err(why) => {
                            println!("{what} | {why}");
                            None
                        }
                    }
                }));
                if hertz == "rest" && cells == 64 && !second {
                    let s = found[0][0].as_ref().expect("a run");
                    g.below("at rest: P/P0 at 30 s", (s.at(30.0) - fig.at(30.0)).abs(), 0.01);
                }
            }
            if second || hertz == "rest" {
                continue;
            }
            if hertz == "0.29" {
                // neighbours, one of which lost twice as much before numerics 15 (THEORY.md 14.7)
                for more in [1e-5, 2e-5, 3e-5] {
                    let s = Steam::run(hertz, 64, end, true, false, more).expect("a run");
                    println!("{hertz:5} first   64    waves | {} | {:.2}, {:.2}, the angle {more:e} of itself larger", row(&s), s.mixing, s.ratio);
                }
            }
            let [without, with] = &found[0];
            for &t in judged {
                let (m, a, b) = (fig.at(t), without.as_ref().map(|s| s.at(t)), with.as_ref().map(|s| s.at(t)));
                let what = format!("{hertz} Hz, {t} s");
                g.below(&format!("{what}: with, factor off"), b.map_or(f64::NAN, |b| factor(b, m)), 1.5);
                if hertz == "0.57" {
                    g.below(&format!("{what}: without, factor off"), a.map_or(f64::NAN, |a| factor(a, m)), 1.5);
                } else {
                    let nearer = a.zip(b).map_or(f64::NAN, |(a, b)| 100.0 * ((b - m).abs() - (a - m).abs()));
                    g.below(&format!("{what}: with further off than without, points"), nearer, 0.0);
                }
            }
            if hertz != "0.57" {
                for (i, what) in [(0, "without"), (1, "with")] {
                    let two = found[0][i].as_ref().zip(found[1][i].as_ref()).map_or(f64::NAN, |(a, b)| factor(a.at(30.0), b.at(30.0)) - 1.0);
                    g.below(&format!("{hertz} Hz, 64 and 96 cells, 30 s, {what}: apart"), two, 0.15);
                }
            }
        }
    }
    g.judge(&KNOWN_C);
}

/// The two faults that THEORY.md 9.11 found (14.7): the pressure that ran away at 0.40 Hz on 96
/// cells, on four meshes and for all four cases, and at 0.29 Hz seven runs with next to the same
/// angle, one of which lost twice what the others did.
#[test]
#[ignore = "some twenty minutes"]
fn d_the_lying_tank_on_four_meshes() {
    let mut g = Gate::new("UF-17");
    println!("Hz    cells mixing | lost, %, after 10 and 30 s | largest step of the pressure over the most it can be");
    for hertz in ["rest", "0.29", "0.40", "0.57"] {
        for mixing in [false, true] {
            let (mut stopped, mut jump) = (0, 0.0f64);
            for cells in [64, 80, 96, 104] {
                match Steam::run(hertz, cells, 30.0, mixing, false, 0.0) {
                    Ok(s) => {
                        println!("{hertz:5} {cells:4}  {mixing:5}  | {:5.2} {:5.2} | {:.3}", 100.0 * s.at(10.0), 100.0 * s.at(30.0), s.jump);
                        jump = jump.max(s.jump);
                    }
                    Err(why) => {
                        println!("{hertz:5} {cells:4}  {mixing:5}  | {why}");
                        stopped += 1;
                    }
                }
            }
            let what = format!("{hertz} Hz, mixing {mixing}");
            g.below(&format!("{what}: runs of four that stopped"), stopped as f64, 0.0);
            g.below(&format!("{what}: a step of the pressure over the most it can be"), jump, 1.0);
        }
    }
    let lost: Vec<f64> = (0..7).map(|i| Steam::run("0.29", 64, 60.0, true, false, 1e-5 * i as f64).expect("a run").at(60.0)).collect();
    println!("0.29 Hz, 64 cells, mixing, lost after 60 s with the angle 0 to 6e-5 larger: {:.2?} %", lost.iter().map(|v| 100.0 * v).collect::<Vec<_>>());
    let (least, most) = lost.iter().fold((f64::MAX, 0.0f64), |(l, m), v| (l.min(*v), m.max(*v)));
    g.below("0.29 Hz, seven neighbours after 60 s: the largest over the least, less 1", most / least - 1.0, 0.1);
    g.judge(&[]);
}

/// The lying tank on the coarse mesh: its first natural frequency (THEORY.md 12.4) against the
/// time between the crests of a wave left to itself, and that the gentlest case gives what it gave.
#[test]
fn c_in_short() {
    let mut g = Gate::new("UF-15 short");
    // half a tank 8 mm higher than the other half: a step, which the first wave has most of
    let dir = run_as("grotle_rest", 64, false, "_free", &|case| {
        let r = 0.17365;
        case["initial"]["regions"] = serde_json::json!([
            { "box": { "min": [-1, -1, -1], "max": [0, r + 0.004, 1] }, "alpha": 1, "T": 393.15 },
            { "box": { "min": [0, -1, -1], "max": [1, r - 0.004, 1] }, "alpha": 1, "T": 393.15 }
        ]);
    })
    .expect("a run");
    let h = Table::read(&dir.join("tankHistory.csv"));
    let (t, x) = (h.get("t"), h.get("cx"));
    let up: Vec<f64> = (1..t.len()).filter(|i| x[i - 1] < 0.0 && x[*i] >= 0.0).map(|i| t[i - 1] - x[i - 1] * (t[i] - t[i - 1]) / (x[i] - x[i - 1])).collect();
    let found = (up.len() - 1) as f64 / (up[up.len() - 1] - up[0]);
    let case = ofgpu_ultrafast::case::Case::read(&data().join("grotle_rest.jsonc")).expect("the case");
    let own = case.still(h.get("liquidVolume")[0]).0 / (2.0 * std::f64::consts::PI);
    println!("a wave left to itself: {found:.4} Hz over {} periods; the first mode {own:.4} Hz", up.len() - 1);
    g.above("periods", (up.len() - 1) as f64, 5.0);
    g.below("the first mode against the free wave", (own / found - 1.0).abs(), 0.03);
    // this one ran away from 8 s on (THEORY.md 14.7)
    let s = Steam::run("0.40", 96, 10.0, false, false, 0.0).expect("a run");
    println!("0.40 Hz on 96 cells after 10 s: {:.2} % lost; no step moved the pressure by more than {:.3} of the most it can", 100.0 * s.at(10.0), s.jump);
    g.below("0.40 Hz on 96 cells: a step of the pressure over the most it can be", s.jump, 1.0);
    let s = Steam::run("0.29", 64, 10.0, true, true, 0.0).expect("a run");
    println!("0.29 Hz after 10 s: {:.3} % lost, mean factor {:.2}; measured {:.2} %", 100.0 * s.at(10.0), s.mixing, 100.0 * Steam::measured("0.29").at(10.0));
    g.below("0.29 Hz, lost after 10 s against that of numerics 14, points", 100.0 * (s.at(10.0) - LOST_10).abs(), 0.05);
    g.judge(&[]);
}
