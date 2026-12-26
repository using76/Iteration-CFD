// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gates of a sea as the tank's motion (THEORY.md 20): S1, the wave of the
//! made series against the spectrum; S2, the roll against the integral of the
//! spectrum times the ship's response squared; S3, one harmonic against a table
//! written by hand, in each lie of the ship's axes; S4, a run in a sea against
//! the run of its table; the largest acceleration; what is refused; and a map
//! over seeds.

mod common;

use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::Gate;
use ofgpu_ultrafast::case::Case;
use ofgpu_ultrafast::motion::{Path6, TankMotion};
use ofgpu_ultrafast::sea::{Sea, Wave};

const EXE: &str = env!("CARGO_BIN_EXE_ofgpu-ultrafast");

fn place(name: &str) -> PathBuf {
    let p = Path::new(env!("CARGO_TARGET_TMPDIR")).join("sea").join(name);
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}
fn said(o: &Output) -> String {
    String::from_utf8_lossy(&[&o.stdout[..], &o.stderr[..]].concat()).into_owned()
}

/// A tank of nitrogen, half full, of `[24, 16, 16]` cells or a slice of it.
fn tank(up: &str, motion: &str, end: f64) -> String {
    let (gravity, size, floor, cells, far) = match up {
        "z" => ("[0,0,-9.81]", "[12,8,8]", "[99,99,4]", "[24,16,16]", "wall"),
        "y" => ("[0,-9.81,0]", "[12,8,8]", "[99,4,99]", "[24,16,16]", "wall"),
        _ => ("[0,-9.81,0]", "[12,8,1]", "[99,4,99]", "[24,16,1]", "empty"),
    };
    format!(
        r#"{{ "name": "sea",
      "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0,0,0], "max": {size} }}, "cells": {cells},
        "boundaries": {{ "xmin": "x0", "xmax": "x1", "ymin": "y0", "ymax": "y1", "zmin": "z0", "zmax": "z1" }} }},
      "physics": {{ "gravity": {gravity}, "buoyancy": "densityRatio" }},
      "vof": {{ "fluid": "nitrogen", "pressure": 101325, "phaseChange": {{ "model": "InterfaceHeat" }}, "motion": {motion} }},
      "patches": [ {{ "match": "z.", "kind": "{far}" }}, {{ "match": ".*", "kind": "wall", "T": {{ "type": "zeroGradient" }} }} ],
      "initial": {{ "U": [0,0,0], "p": 0, "alpha": 0, "T": 77.355, "regions": [ {{ "box": {{ "min": [-1,-1,-1], "max": {floor} }}, "alpha": 1, "T": 78.355 }} ] }},
      "run": {{ "endTime": {end} }} }}"#
    )
}

fn motion(dir: &Path, case: &str) -> Result<TankMotion, String> {
    Case::parse(case, dir).map(|c| c.motion.unwrap()).map_err(|e| e.0)
}

/// The columns of a table: t, then the six.
fn columns(m: &TankMotion) -> (Vec<f64>, Vec<Vec<f64>>) {
    let Path6::Table { t, columns, .. } = &m.path else { panic!("a sea is a table") };
    (t.clone(), columns.iter().map(|c| c.0.clone()).collect())
}

/// A ship as a table: amplitudes and phases of the six at every period.
fn ship(dir: &Path, name: &str, periods: impl Iterator<Item = f64>, headings: &[f64], of: impl Fn(f64, f64) -> [[f64; 2]; 6]) {
    let mut s = String::from("# period heading, six amplitudes, six phases\n");
    for t in periods {
        for b in headings {
            let a = of(t, *b);
            let words: Vec<String> = [t, *b].into_iter().chain(a.map(|v| v[0])).chain(a.map(|v| v[1])).map(|v| v.to_string()).collect();
            s += &(words.join(" ") + "\n");
        }
    }
    std::fs::write(dir.join(name), s).unwrap();
}

/// JONSWAP in the angular frequency, m2 s, written out here: 1.0 of Hs^2/16 once
/// `m0` divides it.
fn spectrum(w: f64, tp: f64, gamma: f64) -> f64 {
    let wp = TAU / tp;
    let s = if w > wp { 0.09 } else { 0.07 };
    let peak = (-(w - wp).powi(2) / (2.0 * s * s * wp * wp)).exp();
    w.powi(-5) * (-1.25 * (wp / w).powi(4)).exp() * gamma.powf(peak)
}
/// Its integral with a weight of w, by the middle of many strips.
fn integral(from: f64, to: f64, f: impl Fn(f64) -> f64) -> f64 {
    let n = 200_000;
    let h = (to - from) / n as f64;
    (0..n).map(|i| f(from + (i as f64 + 0.5) * h)).sum::<f64>() * h
}

/// S1: the ship is a cork, whose sway and heave are the wave itself.
#[test]
fn s1_the_wave_against_the_spectrum() {
    let mut g = Gate::new("S1");
    let dir = place("s1");
    ship(&dir, "cork.txt", [1.5, 40.0].into_iter(), &[0.0, 180.0], |_, _| [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]);
    for (hs, tp, gamma, peaks, seed) in [(4.0, 10.0, 3.3, 100.0, 1), (4.0, 10.0, 3.3, 100.0, 2), (2.0, 7.0, 1.0, 60.0, 3), (6.0, 13.0, 5.0, 62.5, 4), (4.0, 10.0, 3.3, 12.0, 5)] {
        let end = peaks * tp;
        let m = motion(&dir, &tank("z", &format!(
            r#"{{ "centre": [6,4,4], "rampTime": 0, "spectrum": {{ "Hs": {hs}, "Tp": {tp}, "gamma": {gamma}, "heading": 30, "rao": "cork.txt", "seed": {seed} }} }}"#), end)).unwrap();
        let sea = m.sea.clone().unwrap();
        let (t, y) = columns(&m);
        let what = format!("Hs {hs} m, Tp {tp} s, gamma {gamma}, {peaks} Tp, seed {seed}");
        // over one round of the harmonics, or as much of it as there is
        let n = t.iter().take_while(|t| **t < end).count();
        let y = &y[1][..n];
        let mean = y.iter().sum::<f64>() / n as f64;
        let variance = y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        // the periodogram, and with it the peak by its fourth power, as of the spectrum
        let dt = t[1];
        let power = |f: f64| {
            let (c, s) = y.iter().enumerate().fold((0.0, 0.0), |m, (i, v)| { let (s, c) = (TAU * f * i as f64 * dt).sin_cos(); (m.0 + v * c, m.1 + v * s) });
            c * c + s * s
        };
        let df = 1.0 / end;
        let line: Vec<(f64, f64)> = ((0.6 / tp / df) as usize..(1.6 / tp / df) as usize).map(|k| (k as f64 * df, power(k as f64 * df))).collect();
        let largest = line.iter().fold((0.0, 0.0), |m, v| if v.1 > m.1 { *v } else { m }).0;
        let fourth = line.iter().map(|v| v.0 * v.1.powi(4)).sum::<f64>() / line.iter().map(|v| v.1.powi(4)).sum::<f64>();
        let of = |k: i32| integral(0.6 * TAU / tp, 1.6 * TAU / tp, |w| w.powi(k) * spectrum(w, tp, gamma).powi(4));
        let want = of(1) / of(0) / TAU;
        g.note(&format!("{what}: {} harmonics repeat after {:.0} s; Hs of the series {:.4} m, its peak period {:.3} s", sea.waves.len(), sea.repeat, 4.0 * variance.sqrt(), 1.0 / largest));
        assert!(sea.waves.len() >= 64 && sea.repeat >= end * (1.0 - 1e-12));
        if peaks > 50.0 {
            g.below(&format!("{what}: variance"), (variance / (hs * hs / 16.0) - 1.0).abs(), 0.03);
            g.below(&format!("{what}: peak period"), (1.0 / largest / tp - 1.0).abs(), 0.03);
            g.below(&format!("{what}: peak period by the fourth power"), (fourth / want - 1.0).abs(), 0.03);
        }
        // the harmonics themselves, whatever the length
        let m = |k: i32| sea.waves.iter().map(|w| 0.5 * w.amplitude * w.amplitude * w.frequency.powi(k)).sum::<f64>();
        g.below(&format!("{what}: variance of the harmonics"), (m(0) / (hs * hs / 16.0) - 1.0).abs(), 0.03);
        if gamma == 3.3 {
            // Apsley's lecture notes: Te = 0.903 Tp for gamma 3.3
            let te = sea.waves.iter().map(|w| 0.5 * w.amplitude * w.amplitude / w.frequency).sum::<f64>() / m(0);
            g.below(&format!("{what}: energy period over Tp, 0.903"), (te / tp / 0.903 - 1.0).abs(), 0.01);
        }
    }
    g.judge(&[]);
}

/// A ship that rolls as one mass on a spring: response and lead at period `t`.
fn rolls(t: f64, own: f64, damping: f64) -> [f64; 2] {
    let x = own / t;
    let (re, im) = (1.0 - x * x, 2.0 * damping * x);
    [2.0 / re.hypot(im), (-im.atan2(re)).to_degrees()]
}

/// S2: the roll of the table against the integral of S |RAO|^2.
#[test]
fn s2_the_roll_against_the_integral() {
    let mut g = Gate::new("S2");
    let dir = place("s2");
    let none = [0.0, 0.0];
    for (own, damping, step) in [(12.0, 0.08, 0.25), (8.0, 0.15, 0.5), (20.0, 0.05, 0.5)] {
        ship(&dir, "ship.txt", (0..).map(|i| 3.0 + step * i as f64).take_while(|t| *t <= 30.0), &[90.0], |t, _| [none, none, none, rolls(t, own, damping), none, none]);
        for (tp, seed) in [(10.0, 1), (14.0, 2)] {
            let end = 200.0 * tp;
            let m = motion(&dir, &tank("y", &format!(
                r#"{{ "centre": [6,0,4], "rampTime": 0, "spectrum": {{ "Hs": 3, "Tp": {tp}, "heading": 90, "rao": "ship.txt", "seed": {seed} }} }}"#), end)).unwrap();
            let (t, y) = columns(&m);
            let n = t.iter().take_while(|t| **t < end).count();
            let roll = y[3][..n].iter().map(|v| v * v).sum::<f64>() / n as f64 * (180.0 / PI).powi(2);
            let m0 = integral(0.3 * TAU / tp, 60.0 * TAU / tp, |w| spectrum(w, tp, 3.3));
            let want = 9.0 / 16.0 / m0 * integral(TAU / 30.0, TAU / 3.0, |w| spectrum(w, tp, 3.3) * rolls(TAU / w, own, damping)[0].powi(2));
            let what = format!("a ship of {own} s and damping {damping}, rows {step} s apart, Tp {tp} s");
            g.note(&format!("{what}: roll {:.3} degrees, the integral {:.3}", roll.sqrt(), want.sqrt()));
            g.below(&format!("{what}: variance of the roll"), (roll / want - 1.0).abs(), 0.03);
            g.below(&format!("{what}: what is printed"), (m.sea.unwrap().deviation(3).powi(2) / want - 1.0).abs(), 0.03);
        }
    }
    g.judge(&[]);
}

/// S3: one harmonic. The wave is `1.5 cos(w t)` m; the motions are written out
/// by hand from the convention: a lead of 90 degrees makes `-sin`.
#[test]
fn s3_one_harmonic_by_hand() {
    let mut g = Gate::new("S3");
    let dir = place("s3");
    let six = [[0.5, 0.0], [0.8, 90.0], [0.9, 180.0], [2.0, -90.0], [1.0, 60.0], [0.4, 0.0]];
    ship(&dir, "ship.txt", [2.0, 30.0].into_iter(), &[45.0], |_, _| six);
    let w = TAU / 8.0;
    // surge, sway, heave (m), roll, pitch, yaw (degrees), a metre and a half of wave
    let ship_moves = |t: f64| {
        let (s, c) = (w * t).sin_cos();
        [0.75 * c, -1.2 * s, -1.35 * c, 3.0 * s, 1.5 * (0.5 * c - 0.75f64.sqrt() * s), 0.6 * c]
    };
    // which of them each column tx ty tz rx ry rz is: port is y where z points
    // up, -z where y does, and x in a slice across the ship
    type Lie = [Option<(usize, f64)>; 6];
    let lies: [(&str, Lie); 3] = [
        ("z", [Some((0, 1.0)), Some((1, 1.0)), Some((2, 1.0)), Some((3, 1.0)), Some((4, 1.0)), Some((5, 1.0))]),
        ("y", [Some((0, 1.0)), Some((2, 1.0)), Some((1, -1.0)), Some((3, 1.0)), Some((5, 1.0)), Some((4, -1.0))]),
        ("2-D", [Some((1, 1.0)), Some((2, 1.0)), None, None, None, Some((3, 1.0))]),
    ];
    for (up, lie) in lies {
        let sea = r#"{ "centre": [6,4,0.5], "rampTime": 0, "spectrum": { "Hs": 2, "Tp": 8, "heading": 45, "rao": "ship.txt", "duration": 40 } }"#;
        let mut one: Sea = motion(&dir, &tank(up, sea, 40.0)).unwrap().sea.unwrap();
        one.waves = vec![Wave { frequency: 0.125, amplitude: 1.5, phase: 0.0, ship: one.waves[0].ship }];
        std::fs::write(dir.join("made.txt"), one.table()).unwrap();
        let mut hand = String::new();
        for i in 0..110 {
            let t = 0.4 * f64::from(i);
            let q = ship_moves(t);
            let row: Vec<String> = lie.iter().map(|c| c.map_or(0.0, |(m, s)| s * q[m]).to_string()).collect();
            hand += &format!("{t} {}\n", row.join(" "));
        }
        std::fs::write(dir.join("hand.txt"), hand).unwrap();
        let read = |name: &str| columns(&motion(&dir, &tank(up, &format!(r#"{{ "centre": [6,4,0.5], "table": "{name}" }}"#), 40.0)).unwrap());
        let ((t, a), (u, b)) = (read("made.txt"), read("hand.txt"));
        assert!((t[1] - u[1]).abs() < 1e-12);
        for d in 0..6 {
            let far = a[d].iter().zip(&b[d]).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
            g.below(&format!("{up}: column {} against the hand's", ["tx", "ty", "tz", "rx", "ry", "rz"][d]), far, 1e-9);
        }
    }
    g.judge(&[]);
}

/// Between two headings whose phases pass 360 degrees, and at a row itself.
#[test]
fn a_response_between_the_rows() {
    let dir = place("between");
    let of = |t: f64, b: f64| [[t / 10.0, if b == 0.0 { 350.0 } else { 10.0 }]; 6];
    ship(&dir, "ship.txt", [2.0, 5.0, 30.0].into_iter(), &[0.0, 30.0], of);
    let at = |heading: f64| {
        let s = format!(r#"{{ "centre": [6,4,4], "spectrum": {{ "Hs": 2, "Tp": 8, "heading": {heading}, "rao": "ship.txt" }} }}"#);
        motion(&dir, &tank("z", &s, 800.0)).unwrap().sea.unwrap()
    };
    for (heading, amplitude, phase) in [(0.0, 1.0, -10.0), (15.0, 10f64.to_radians().cos(), 0.0), (30.0, 1.0, 10.0)] {
        for w in at(heading).waves {
            let [c, s] = w.ship[3];
            assert!((c.hypot(s) - amplitude / w.frequency / 10.0).abs() < 1e-9 && (s.atan2(c).to_degrees() - phase).abs() < 1e-9, "{heading}: {c} {s}");
        }
    }
}

/// The largest acceleration at the middle of the tank against second
/// differences of where that point is.
#[test]
fn the_largest_acceleration() {
    let mut g = Gate::new("acceleration");
    let dir = place("acceleration");
    ship(&dir, "ship.txt", [4.0, 9.0, 30.0].into_iter(), &[60.0], |t, _| [[0.3, 0.0], [0.7, 90.0], [0.9, 10.0], [90.0 / t, 40.0], [1.0, -80.0], [0.5, 120.0]]);
    for up in ["z", "y"] {
        let s = r#"{ "centre": [-20,3,7], "spectrum": { "Hs": 4, "Tp": 10, "heading": 60, "rao": "ship.txt", "seed": 7 } }"#;
        let m = motion(&dir, &tank(up, s, 500.0)).unwrap();
        let (t, y) = columns(&m);
        let r = [26.0, 1.0, -3.0];
        let at = |i: usize| {
            let turn = |(a, b): (usize, usize), q: f64, v: [f64; 3]| { let mut w = v; w[a] = q.cos() * v[a] - q.sin() * v[b]; w[b] = q.sin() * v[a] + q.cos() * v[b]; w };
            let v = turn((0, 1), y[5][i], turn((2, 0), y[4][i], turn((1, 2), y[3][i], r)));
            [v[0] + y[0][i], v[1] + y[1][i], v[2] + y[2][i]]
        };
        let h = t[1];
        let most = (1..t.len() - 1).filter(|i| t[*i] <= 500.0).map(|i| {
            let (a, b, c) = (at(i - 1), at(i), at(i + 1));
            ((0..3).map(|d| ((a[d] - 2.0 * b[d] + c[d]) / (h * h)).powi(2)).sum::<f64>().sqrt(), t[i])
        }).fold((0.0, 0.0), |m, v| if v.0 > m.0 { v } else { m });
        let told = m.sea.unwrap().largest;
        g.note(&format!("{up} up: {:.3} m/s2 at {:.1} s; by differences {:.3} at {:.1}", told.0, told.1, most.0, most.1));
        g.below(&format!("{up} up: size"), (told.0 / most.0 - 1.0).abs(), 0.02);
        g.below(&format!("{up} up: time, s"), (told.1 - most.1).abs(), 0.5);
    }
    g.judge(&[]);
}

const SHIP: [[f64; 2]; 6] = [[0.1, 0.0], [0.4, 90.0], [0.5, 0.0], [1.5, -90.0], [0.6, 90.0], [0.1, 0.0]];

/// S4: a run in a sea is the run of the table that `Sea::table` writes; the
/// same seed gives the same bytes, another others.
#[test]
fn s4_a_run_in_a_sea_is_that_of_its_table() {
    let dir = place("s4");
    ship(&dir, "ship.txt", [3.0, 25.0].into_iter(), &[90.0], |_, _| SHIP);
    let sea = |seed: u32| format!(r#"{{ "centre": [6,0,4], "rampTime": 2, "spectrum": {{ "Hs": 2, "Tp": 6, "heading": 90, "rao": "ship.txt", "seed": {seed} }} }}"#);
    let run = |name: &str, motion: &str| {
        let case = dir.join(format!("{name}.jsonc"));
        std::fs::write(&case, tank("y", motion, 8.0)).unwrap();
        let o = Command::new(EXE).args([case.to_str().unwrap(), "-out", dir.join(name).to_str().unwrap()]).output().unwrap();
        assert!(o.status.success(), "{}", said(&o));
        std::fs::read(dir.join(name).join("tankHistory.csv")).unwrap()
    };
    let a = run("sea", &sea(1));
    let m = motion(&dir, &tank("y", &sea(1), 8.0)).unwrap();
    std::fs::write(dir.join("motion.txt"), m.sea.unwrap().table()).unwrap();
    assert!(a == run("table", r#"{ "centre": [6,0,4], "table": "motion.txt" }"#), "the table's run is another");
    assert!(a == run("again", &sea(1)), "the same seed, other bytes");
    assert!(a != run("other", &sea(2)), "another seed, the same bytes");
    println!("[S4] a sea and its table: the same bytes, {} rows", a.iter().filter(|b| **b == b'\n').count());
}

#[test]
fn a_sea_that_is_refused() {
    let dir = place("refused");
    ship(&dir, "ship.txt", [4.0, 25.0].into_iter(), &[90.0, 180.0], |_, _| SHIP);
    for (name, text) in [
        ("short.txt", "5 90 1 1 1\n"), ("hole.txt", "5 90 1 1 1 1 1 1 0 0 0 0 0 0\n9 90 1 1 1 1 1 1 0 0 0 0 0 0\n9 180 1 1 1 1 1 1 0 0 0 0 0 0\n"),
        ("twice.txt", "5 90 1 1 1 1 1 1 0 0 0 0 0 0\n5 90 1 1 1 1 1 1 0 0 0 0 0 0\n"), ("minus.txt", "5 90 1 1 1 -1 1 1 0 0 0 0 0 0\n"),
        ("one.txt", "5 90 1 1 1 1 1 1 0 0 0 0 0 0\n"),
    ] {
        std::fs::write(dir.join(name), text).unwrap();
    }
    let of = |more: &str, sea: &str| motion(&dir, &tank("z", &format!(r#"{{ "centre": [6,4,4], {more} "spectrum": {{ {sea} }} }}"#), 100.0)).map(drop);
    let good = r#""Hs": 2, "Tp": 9, "heading": 90, "rao": "ship.txt""#;
    assert_eq!(of("", good), Ok(()));
    for (more, sea, want) in [
        ("", r#""Hs": 2, "Tp": 9, "heading": 90"#.to_string(), "vof.motion.spectrum.rao: missing."),
        ("", good.replace("ship", "nothing"), "vof.motion.spectrum.rao: "),
        ("", good.replace("90", "80"), "vof.motion.spectrum.heading: 80 degrees; "),
        ("", good.replace("9,", "4,"), "of the wave's energy lies at periods outside"),
        ("", good.replace("2,", "0,"), "vof.motion.spectrum.Hs: 0 is not above zero"),
        ("", format!(r#"{good}, "gamma": 0.5"#), "vof.motion.spectrum.gamma: 0.5"),
        ("", format!(r#"{good}, "seed": 1.5"#), "vof.motion.spectrum.seed: 1.5"),
        ("", format!(r#"{good}, "duration": 50"#), "the sea is made for 50 s and the run goes to 100 s"),
        ("", format!(r#"{good}, "duration": 1e8"#), "takes more than 1000000 rows"),
        ("", format!(r#"{good}, "Hmax": 5"#), "Hmax"),
        (r#""table": "x.txt","#, good.into(), "vof.motion.spectrum beside harmonics or a table"),
        ("", good.replace("ship", "short"), "short.txt line 1: a row is fourteen finite numbers"),
        ("", good.replace("ship", "hole"), "no row for 5 s at 180 degrees"),
        ("", good.replace("ship", "twice"), "twice.txt line 2: a second row for 5 s at 90 degrees"),
        ("", good.replace("ship", "minus"), "minus.txt line 1: a period is above zero and an amplitude not below it"),
        ("", good.replace("ship", "one"), "1 periods; the ship's response takes two at least"),
    ] {
        // whether a run outlasts its motion is told where the run's end is known
        let case = Case::parse(&tank("z", &format!(r#"{{ "centre": [6,4,4], {more} "spectrum": {{ {sea} }} }}"#), 100.0), &dir);
        let e = case.and_then(|c| c.motion.as_ref().unwrap().check_end(c.end_time)).expect_err(&sea).0;
        assert!(e.contains(want), "{sea}: {e}");
    }
    let e = Case::parse(&tank("z", &format!(r#"{{ "spectrum": {{ {good} }} }}"#), 100.0), &dir).unwrap_err().0;
    assert!(e.contains("vof.motion.centre is missing"), "{e}");
}

/// `-check` shows the ship without a card; a map over seeds tells their spread.
#[test]
fn a_check_and_a_map_over_seeds() {
    let dir = place("map");
    ship(&dir, "ship.txt", [3.0, 25.0].into_iter(), &[90.0], |_, _| SHIP);
    let case = dir.join("c.jsonc");
    let sea = r#"{ "centre": [6,0,4], "spectrum": { "Hs": 2, "Tp": 6, "heading": 90, "rao": "ship.txt", "seed": 1 } }"#;
    std::fs::write(&case, tank("y", sea, 12.0)).unwrap();
    let o = Command::new(EXE).args([case.to_str().unwrap(), "-check"]).env("CUDA_VISIBLE_DEVICES", "-1").output().unwrap();
    let words = said(&o);
    assert!(o.status.success(), "{words}");
    // 1.5 degrees a metre of a wave of 0.5 m standard deviation, twice, less what lies outside the table
    let roll = words.split("deviation: roll ").nth(1).and_then(|w| w.split(' ').next()).unwrap().parse::<f64>().unwrap();
    assert!((1.46..=1.5).contains(&roll), "{words}");
    for w in ["largest acceleration at the middle of the tank", "the run is 2.0 peak periods long", "shorter than 100 peak periods"] {
        assert!(words.contains(w), "{w}: {words}");
    }
    let args = |out: &str| ["map", case.to_str().unwrap(), "-lang", "en", "-over", "vof.motion.spectrum.Hs=1,2", "-over", "vof.motion.spectrum.seed=1:3:1", "-out", dir.join(out).to_str().unwrap()].map(String::from);
    let o = Command::new(EXE).args(args("m")).output().unwrap();
    assert!(o.status.success(), "{}", said(&o));
    let csv = std::fs::read_to_string(dir.join("m/map.csv")).unwrap();
    let rows: Vec<Vec<&str>> = csv.lines().map(|l| l.split(',').collect()).collect();
    let at = |k: &str| rows[0].iter().position(|n| *n == k).unwrap();
    assert_eq!(rows.len(), 7);
    let mass: Vec<f64> = rows[4..].iter().map(|r| r[at("borPerDay")].parse().unwrap()).collect();
    assert!(rows[1..].iter().all(|r| r[at("lengthInTp")] == "2e0" && r[at("trust")] == "no" && r[at("warnings")].contains("underHundredTp")), "{csv}");
    let mean = mass.iter().sum::<f64>() / 3.0;
    let sd = (mass.iter().map(|m| (m - mean).powi(2)).sum::<f64>() / 2.0).sqrt();
    let md = std::fs::read_to_string(dir.join("m/map.md")).unwrap();
    // the table of the worst has such a row too, where seed 3 is the worst
    let line = md.lines().skip_while(|l| !l.starts_with("## The spread")).find(|l| l.starts_with("| boil-off, % a day | 2 | 3 |")).unwrap_or_else(|| panic!("{md}"));
    let told: Vec<f64> = line.split('|').skip(4).take(2).map(|w| w.trim().parse().unwrap()).collect();
    let most = mass.iter().fold(0.0f64, |m, v| m.max(*v));
    let row = md.lines().find(|l| l.starts_with("| 2 | ") && l.ends_with(" * |")).unwrap_or_else(|| panic!("{md}"));
    assert!((row.split(['|', '*']).nth(2).unwrap().trim().parse::<f64>().unwrap() / most - 1.0).abs() < 1e-2, "{row}");
    // so gentle a sea does not break; the liquid's own balance once took two of the six for broken (THEORY.md 9.4)
    assert!(rows[1..].iter().all(|r| r[at("brokenShare")] == "0e0"), "{csv}");
    println!("{line}\nmean {mean}, deviation {sd}");
    assert!((told[0] / mean - 1.0).abs() < 1e-2 && (told[1] / sd - 1.0).abs() < 1e-2);
    // the ship's file is part of what a row stands on
    ship(&dir, "ship.txt", [3.0, 25.0].into_iter(), &[90.0], |_, _| SHIP.map(|v| [0.5 * v[0], v[1]]));
    let o = Command::new(EXE).args(args("m")).output().unwrap();
    assert!(!said(&o).contains("done already"), "{}", said(&o));
}
