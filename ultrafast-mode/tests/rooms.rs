// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gates of a tank that plates part into rooms (THEORY.md 12.6): R1, the
//! closed tank that diverged; R2, plates, holes and shapes at random, the rooms
//! counted here from the geometry; R3, a sealed tank of two rooms whose pressure
//! is held, against one room alone. And R4, no sliver of a step at the end; and
//! what is said of `T` in a case without phase change.

mod common;

use std::path::Path;
use std::process::Command;

use common::Gate;
use ofgpu_ultrafast::case::Case;
use ofgpu_ultrafast::history::gas_columns;
use ofgpu_ultrafast::solver::{Options, Solver};

/// Numbers in [0, 1), the same in every run (a linear congruence).
struct Dice(u64);
impl Dice {
    fn throw(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f64 / (1u64 << 24) as f64
    }
}

struct Parted {
    size: [f64; 3],
    cells: [usize; 3],
    /// `vof.tank`, all of it.
    tank: String,
    motion: String,
    space: bool,
    level: f64,
    end: f64,
}

impl Parted {
    fn text(&self) -> String {
        let ([a, b, c], [nx, ny, nz]) = (self.size, self.cells);
        format!(
            r#"{{ "name": "parted",
            "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0,0,0], "max": [{a},{b},{c}] }}, "cells": [{nx},{ny},{nz}],
              "boundaries": {{ "xmin": "x0", "xmax": "x1", "ymin": "y0", "ymax": "y1", "zmin": "z0", "zmax": "z1" }} }},
            "physics": {{ "gravity": [0, 0, -9.81], "buoyancy": "densityRatio" }},
            "vof": {{ "fluid": "nitrogen", "pressure": 101325, {} "phaseChange": {{ "model": "InterfaceHeat" }}, {} "tank": {} }},
            "patches": [ {{ "match": ".*", "kind": "wall" }} ],
            "initial": {{ "U": [0,0,0], "p": 0, "T": 77.354995, "alpha": 0,
              "regions": [ {{ "box": {{ "min": [-1,-1,-1], "max": [9,9,{}] }}, "alpha": 1, "T": 78.354995 }} ] }}, "run": {{ "endTime": {} }} }}"#,
            if self.space { r#""gasSpace": {},"# } else { "" }, self.motion, self.tank, self.level, self.end
        )
    }
    fn solver(&self) -> Result<Solver, String> {
        let c = Case::parse(&self.text(), Path::new(".")).map_err(|e| e.to_string())?;
        Solver::new(c, Options::default()).map_err(|e| e.to_string())
    }
}

const ROLL: &str = r#""motion": { "centre": [0.75, 0.5, 0], "rampTime": 2, "rotation": { "x": [ { "amplitude": 3, "period": 2 } ] } },"#;

fn lying(plate: &str) -> String {
    format!(r#"{{ "shape": "cylinder", "axis": "x", "centre": [0.75, 0.5, 0.5], "radius": 0.5, "length": 1, "heads": {{ "ellipsoid": 0.25 }}, "baffles": [{plate}] }}"#)
}

/// A lying cylinder with a plate along it, rolling. On the first mesh the gas
/// came to 3.5e11 Pa within 0.6 s, on the second the run went through.
#[test]
fn r1_a_closed_tank_of_two_rooms() {
    for cells in [[30, 20, 20], [45, 30, 30]] {
        let mut t = Parted { size: [1.5, 1.0, 1.0], cells, tank: lying(r#"{ "normal": "y", "at": 0.5 }"#), motion: ROLL.into(), space: true, level: 0.5, end: 1.0 };
        let e = t.solver().map(|_| ()).expect_err("two rooms");
        println!("{e}");
        assert!(e.contains("vof.tank.baffles") && e.contains("2 rooms"), "{e}");
        t.tank = lying(r#"{ "normal": "y", "at": 0.5, "holes": [ { "centre": [0.75, 0.5, 0.8], "radius": 0.1 } ] }"#);
        let mut s = t.solver().unwrap();
        assert_eq!(s.rooms, 1);
        let case = s.case.clone();
        let mut p = [f64::MAX, 0.0f64];
        s.run_to(1.0, &mut |r| {
            let v = gas_columns(&case, r).unwrap()[0];
            p = [p[0].min(v), p[1].max(v)];
            Ok(())
        })
        .unwrap();
        println!("{cells:?} with a hole: {:.0} to {:.0} Pa", p[0], p[1]);
        assert!(p[0] > 1.0e5 && p[1] < 1.03e5);
    }
}

/// Rooms of a box of `n` cells with plates on the faces `at` across `axis`,
/// each short of the far wall of the next axis by `gap` cells and a part of one.
fn count(n: [usize; 3], plates: &[(usize, usize, Option<usize>)]) -> usize {
    let id = |c: [usize; 3]| c[0] + n[0] * (c[1] + n[1] * c[2]);
    let mut of: Vec<usize> = (0..n.iter().product()).collect();
    fn top(of: &mut [usize], mut c: usize) -> usize {
        while of[c] != c { of[c] = of[of[c]]; c = of[c] }
        c
    }
    for m in 0..of.len() {
        let c = [m % n[0], m / n[0] % n[1], m / n[0] / n[1]];
        for d in 0..3 {
            let mut to = c;
            to[d] += 1;
            let shut = plates.iter().any(|(axis, at, upto)| *axis == d && *at == to[d] && upto.is_none_or(|u| c[(d + 1) % 3] < u));
            if to[d] < n[d] && !shut {
                let (a, b) = (top(&mut of, m), top(&mut of, id(to)));
                of[a] = b;
            }
        }
    }
    (0..of.len()).filter(|c| of[*c] == *c).count()
}

/// Shapes, plates and holes at random: a box with up to six plates, some short
/// of a wall; a round tank with one plate, whole or with a hole.
#[test]
fn r2_the_rooms_of_random_tanks() {
    let mut d = Dice(7);
    let (mut refused, mut joined) = (0, 0);
    for m in 0..60 {
        let n: [usize; 3] = std::array::from_fn(|_| 12 + (d.throw() * 14.0) as usize);
        let h = 0.05;
        let size = n.map(|n| n as f64 * h);
        let shape = m % 4;
        let mut want = 1;
        let mut plates = Vec::new();
        let hole = |d: &mut Dice, axis: usize, at: f64, mid: bool| {
            // two cells and more across, clear of the walls
            let c: [f64; 3] = std::array::from_fn(|k| if k == axis { at } else if mid { 0.5 * size[k] } else { (0.25 + 0.5 * d.throw()) * size[k] });
            if d.throw() < 0.5 {
                format!(r#""holes": [ {{ "centre": {c:?}, "radius": {} }} ]"#, 1.5 * h)
            } else {
                format!(r#""holes": [ {{ "min": {:?}, "max": {:?} }} ]"#, c.map(|v| v - 1.5 * h), c.map(|v| v + 1.5 * h))
            }
        };
        let tank = if shape == 0 {
            let mut laid = Vec::new();
            for axis in 0..3 {
                let whole = (d.throw() * 2.5) as usize; // 0 to 2 plates
                for p in 0..whole {
                    let face = (n[axis] as f64 * if whole == 1 { 0.3 + 0.4 * d.throw() } else { [0.3, 0.7][p] }).round() as usize;
                    let k = (axis + 1) % 3;
                    let upto = (d.throw() < 0.5).then(|| 0.87 * n[k] as f64);
                    let max: [f64; 3] = std::array::from_fn(|q| if q == k { upto.unwrap_or(n[q] as f64) * h } else { size[q] });
                    laid.push((axis, face, upto.map(|u| u as usize)));
                    plates.push(format!(r#"{{ "normal": "{}", "at": {}, "max": {max:?} }}"#, ["x", "y", "z"][axis], face as f64 * h));
                }
            }
            want = count(n, &laid);
            r#"{ "shape": "box""#.to_string()
        } else {
            let axis = (d.throw() * 3.0) as usize;
            let at = size[axis] * (0.3 + 0.4 * d.throw());
            let more = if d.throw() < 0.5 { format!(", {}", hole(&mut d, axis, at, true)) } else { want = 2; String::new() };
            plates.push(format!(r#"{{ "normal": "{}", "at": {at}{more} }}"#, ["x", "y", "z"][axis]));
            let c = size.map(|v| 0.5 * v);
            let least = |k: &[usize]| k.iter().fold(f64::MAX, |m, q| m.min(0.499 * size[*q]));
            match shape {
                1 => format!(r#"{{ "shape": "sphere", "centre": {c:?}, "radius": {}"#, least(&[0, 1, 2])),
                2 => format!(r#"{{ "shape": "cylinder", "axis": "x", "centre": {c:?}, "radius": {}, "length": {}, "heads": "flat""#, least(&[1, 2]), 0.95 * size[0]),
                _ => format!(r#"{{ "shape": "cylinder", "axis": "z", "centre": {c:?}, "radius": {}, "length": {}, "heads": {{ "ellipsoid": {} }}"#, least(&[0, 1]), 0.6 * size[2], 0.15 * size[2]),
            }
        };
        let mut t = Parted { size, cells: n, tank: format!(r#"{tank}, "baffles": [{}] }}"#, plates.join(", ")), motion: String::new(), space: true, level: 0.45 * size[2], end: 0.1 };
        let closed = t.solver();
        t.space = false;
        let rooms = t.solver().unwrap_or_else(|e| panic!("{e}\n{}", t.tank)).rooms;
        assert_eq!(rooms, want, "tank {m}, {n:?}: {}", t.tank);
        match closed {
            Ok(s) => { assert!(want == 1 && s.rooms == 1, "{}", t.tank); joined += 1 }
            Err(e) => { assert!(want > 1 && e.contains(&format!("{want} rooms")), "{e}\n{}", t.tank); refused += 1 }
        }
    }
    println!("{refused} tanks refused, {joined} with one room");
    assert!(refused > 12 && joined > 12);
}

/// Volume and centre of the liquid between two heights of y, in cells.
fn half(s: &Solver, n: [usize; 3], from: usize, to: usize) -> [f64; 3] {
    let a = s.liquid().unwrap();
    let mut v = [0.0; 3];
    for k in 0..n[2] {
        for j in from..to {
            for i in 0..n[0] {
                let q = a[s.index(i, j, k)];
                v = [v[0] + q, v[1] + q * (j - from) as f64, v[2] + q * k as f64];
            }
        }
    }
    [v[0], v[1] / v[0], v[2] / v[0]]
}

/// The pressure held: each room of a parted box is to do what it does alone.
#[test]
fn r3_two_rooms_at_one_pressure() {
    let mut g = Gate::new("R3");
    let end = 8.0;
    let sway = r#""motion": { "centre": [0, 0, 0], "rampTime": 1, "translation": { "y": [ { "amplitude": 0.02, "period": 1.13 } ] } },"#;
    let n = [8, 48, 24];
    for (what, at, level) in [("halves", 24, 0.31), ("a third and two", 16, 0.31), ("nearly full", 24, 0.55)] {
        let h = 0.025;
        let make = |cells: [usize; 3], plate: &str| Parted {
            size: cells.map(|n| n as f64 * h), cells, tank: format!(r#"{{ "shape": "box", "baffles": [{plate}] }}"#), motion: sway.into(), space: false, level, end,
        };
        let mut both = make(n, &format!(r#"{{ "normal": "y", "at": {} }}"#, at as f64 * h)).solver().unwrap();
        assert_eq!(both.rooms, 2);
        let mut alone = [at, n[1] - at].map(|w| make([n[0], w, n[2]], "").solver().unwrap());
        let start = [half(&both, n, 0, at), half(&both, n, at, n[1])];
        // How far a room alone gets from itself on steps a tenth shorter.
        let mut other = [at, n[1] - at].map(|w| {
            let c = Case::parse(&make([n[0], w, n[2]], "").text(), Path::new(".")).unwrap();
            Solver::new(c, Options { max_co: 0.9 * Options::default().max_co, ..Options::default() }).unwrap()
        });
        let mut own = 0.0f64;
        let (mut apart, mut moved, mut lost) = (0.0f64, 0.0f64, 0.0f64);
        for q in 1..=32 {
            let t = end * q as f64 / 32.0;
            both.run_to(t, &mut |_| Ok(())).unwrap();
            for (m, s) in alone.iter_mut().enumerate() {
                s.run_to(t, &mut |_| Ok(())).unwrap();
                let w = [at, n[1] - at][m];
                let (a, b) = (half(&both, n, [0, at][m], [at, n[1]][m]), half(s, [n[0], w, n[2]], 0, w));
                other[m].run_to(t, &mut |_| Ok(())).unwrap();
                let o = half(&other[m], [n[0], w, n[2]], 0, w);
                own = own.max((o[1] - b[1]).hypot(o[2] - b[2]));
                apart = apart.max((a[1] - b[1]).hypot(a[2] - b[2]));
                moved = moved.max((b[1] - start[m][1]).hypot(b[2] - start[m][2]));
                lost = lost.max((a[0] / b[0] - 1.0).abs());
            }
        }
        let c = both.control().unwrap();
        g.note(&format!("{what}: centre moves {moved:.3} cells; {} steps short of the tolerance; largest speed {:.3} m/s; the rooms alone {:?} short, {:.1e} of the way apart by the step alone", both.totals.unconverged, c.u_max, alone.each_ref().map(|s| s.totals.unconverged), own / moved));
        g.below(&format!("{what}: steps short of the tolerance"), f64::from(both.totals.unconverged), 0.0);
        g.below(&format!("{what}: centre against the room alone, over its way"), apart / moved, 5e-2);
        g.below(&format!("{what}: liquid of a room against the room alone"), lost, 1e-5);
    }
    // THEORY.md 12.6: one level of the pressure is taken off two rooms.
    g.judge(&[
        "a third and two: steps short of the tolerance",
        "a third and two: centre against the room alone, over its way",
        "a third and two: liquid of a room against the room alone",
        "nearly full: centre against the room alone, over its way",
    ]);
}

/// Writing times that do not go into the end leave no sliver of a step.
#[test]
fn r4_no_sliver_of_a_step_at_the_end() {
    let dir = std::env::temp_dir().join(format!("ofgpu_rooms_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut t = Parted { size: [0.6, 0.4, 0.4], cells: [24, 16, 16], tank: r#"{ "shape": "box" }"#.into(), motion: String::new(), space: true, level: 0.2, end: 1.0 };
    t.motion = r#""motion": { "centre": [0.3, 0.2, 0], "rampTime": 0.5, "rotation": { "y": [ { "amplitude": 4, "period": 0.9 } ] } },"#.into();
    std::fs::write(dir.join("case.jsonc"), t.text()).unwrap();
    for write in ["0.333333", "0.3", "0.2499"] {
        let out = dir.join(write);
        let o = Command::new(env!("CARGO_BIN_EXE_ofgpu-ultrafast")).arg(dir.join("case.jsonc")).args(["-write", write, "-out"]).arg(&out).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let text = std::fs::read_to_string(out.join("tankHistory.csv")).unwrap();
        let head: Vec<&str> = text.lines().next().unwrap().split(',').collect();
        let col = |k: &str| head.iter().position(|h| *h == k).unwrap();
        let v: Vec<[f64; 2]> = text.lines().skip(1).map(|l| { let w: Vec<&str> = l.split(',').collect(); [w[0].parse().unwrap(), w[col("liquidMassRate")].parse().unwrap()] }).collect();
        let e = v.len() - 1;
        let steps: Vec<f64> = v.windows(2).map(|w| w[1][0] - w[0][0]).collect();
        let least = steps[3..].iter().fold(f64::MAX, |m, s| m.min(*s)) / steps[e - 2];
        println!("-write {write}: ends at {}, shortest step {least:.2} of the last but one, last rates {:.3e} and {:.3e} kg/s", v[e][0], v[e - 1][1], v[e][1]);
        assert!(v[e][0] == 1.0 && least > 0.2);
        assert!((v[e][1] / v[e - 1][1] - 1.0).abs() < 0.2);
    }
    std::fs::remove_dir_all(dir).ok();
}

/// `T` of a wall in a case without phase change, on `patches` and in `vof.tank`.
#[test]
fn r5_a_wall_s_heat_without_phase_change() {
    let say = |t: &str, tank: bool| {
        let mut c = Parted { size: [0.4; 3], cells: [8; 3], tank: r#"{ "shape": "box" }"#.into(), motion: String::new(), space: false, level: 0.2, end: 1.0 };
        if tank { c.tank = format!(r#"{{ "shape": "box", "T": {t} }}"#) }
        let mut text = c.text().replace(r#""phaseChange": { "model": "InterfaceHeat" },"#, "").replace(r#""T": 77.354995, "#, "").replace(r#", "T": 78.354995"#, "");
        if !tank { text = text.replace(r#""kind": "wall" }"#, &format!(r#""kind": "wall", "T": {t} }}"#)) }
        Case::parse(&text, Path::new(".")).map(|_| ()).expect_err(t).to_string()
    };
    for t in [
        r#"{ "type": "externalConvection", "h": 1, "TInf": 300 }"#,
        r#"{ "type": "zeroGradient", "wall": { "rhoCpDelta": 9 } }"#,
        r#"{ "type": "fixedValue", "value": 80, "layer": "age" }"#,
    ] {
        for tank in [false, true] {
            let e = say(t, tank);
            println!("{e}");
            assert!(e.contains(if tank { "vof.tank.T" } else { "patches" }) && e.contains("vof.phaseChange") && !e.contains("runs it"), "{e}");
        }
    }
    let plain = r#"{ "type": "fixedValue", "value": 80 }"#;
    println!("{}\n{}", say(plain, false), say(plain, true));
    assert!(say(plain, false).contains("ofgpu-vof runs it") && !say(plain, true).contains("runs it"));
}
