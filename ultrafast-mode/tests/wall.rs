// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gates of a wall with a history (THEORY.md 16): W1, a slab between a film
//! and a cold wall; W2, a thin wall alone; W3, the heat of a wall that liquid
//! has just covered, on cells far thicker than the layer and for up to an hour,
//! on a round wall and where the liquid comes back; W6, the graph against the
//! kernels one by one. W5, a sealed tank's energy, is in closed.rs. The
//! references are exact solutions worked out here.

mod common;

use std::f64::consts::PI;
use std::path::Path;

use common::*;
use ofgpu_ultrafast::case::Case;
use ofgpu_ultrafast::history::skin_columns;
use ofgpu_ultrafast::solver::{Options, Solver};

/// A box of nitrogen without weight, `t` K at the start, with `T` of the walls
/// at the lowest and the highest x; insulated all round else.
struct Slab {
    size: [f64; 3],
    cells: [usize; 3],
    kappa: f64,
    walls: [String; 2],
    alpha: f64,
    /// More JSON inside `vof`.
    more: String,
    end: f64,
}

const COLD: f64 = 70.0;

impl Slab {
    fn new(size: [f64; 3], cells: [usize; 3], end: f64) -> Self {
        Self { size, cells, kappa: KAPPA[0], walls: Default::default(), alpha: 1.0, more: String::new(), end }
    }
    fn text(&self) -> String {
        let ([a, b, c], [nx, ny, nz]) = (self.size, self.cells);
        let of = |m: &str, t: &str| if t.is_empty() { String::new() } else { format!(r#"{{ "match": "{m}", "kind": "wall", "T": {{ {t} }} }}, "#) };
        format!(
            r#"{{ "name": "slab",
            "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0,0,0], "max": [{a},{b},{c}] }}, "cells": [{nx},{ny},{nz}],
              "boundaries": {{ "xmin": "x0", "xmax": "x1", "ymin": "y0", "ymax": "y1", "zmin": "z0", "zmax": "z1" }} }},
            "physics": {{ "gravity": [0, 0, 0], "buoyancy": "densityRatio" }},
            "vof": {{ "phases": [ {{ "name": "LN2", "rho": {}, "mu": 1.6e-4, "cp": {}, "kappa": {} }},
                                 {{ "name": "GN2", "rho": {}, "mu": 5.4e-6, "cp": {}, "kappa": {} }} ],
                      "phaseChange": {{ "model": "InterfaceHeat", "TSat": {T_SAT}, "latentHeat": {LATENT} }} {} }},
            "patches": [ {}{}{{ "match": "z.", "kind": "{}" }}, {{ "match": ".*", "kind": "wall" }} ],
            "initial": {{ "U": [0,0,0], "p": 0, "alpha": {}, "T": {COLD} }}, "run": {{ "endTime": {} }} }}"#,
            RHO[0], CP[0], self.kappa, RHO[1], CP[1], KAPPA[1], self.more, of("x0", &self.walls[0]), of("x1", &self.walls[1]),
            if nz == 1 { "empty" } else { "wall" }, self.alpha, self.end
        )
    }
    fn case(&self) -> Case {
        Case::parse(&self.text(), Path::new(".")).expect("the test's case")
    }
    /// J into the fluid through all walls, and their mean temperature, at the
    /// end of every step.
    fn heat(&self, dt: f64) -> Vec<[f64; 3]> {
        let r = run(self.case(), Options { max_dt: dt, ..Options::default() }, None);
        heat_of(&r)
    }
}

fn heat_of(r: &Run) -> Vec<[f64; 3]> {
    let mut q = 0.0;
    r.raw[1..]
        .iter()
        .map(|row| {
            let (each, t, _) = skin_columns(&r.solver.case, row).expect("walls with a history");
            q += each.iter().sum::<f64>() * row.v[15];
            [row.v[0], q, t.expect("a step was made")]
        })
        .collect()
}

fn near(v: &[[f64; 3]], t: f64) -> [f64; 3] {
    v[v.partition_point(|r| r[0] < t - 1e-9).min(v.len() - 1)]
}

/// exp(x^2) erfc(x): the series, and from 2 on the continued fraction.
fn erfcx(x: f64) -> f64 {
    if x < 2.0 {
        let (mut term, mut sum) = (x, x);
        for n in 1..100 {
            term *= -x * x / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        return (x * x).exp() * (1.0 - 2.0 / PI.sqrt() * sum);
    }
    let mut f = 0.0;
    for n in (1..80).rev() {
        f = 0.5 * n as f64 / (x + f);
    }
    1.0 / (PI.sqrt() * (x + f))
}

const RC: f64 = RHO[0] * CP[0];

#[test]
fn w1_a_slab_between_a_film_and_a_cold_wall() {
    let mut g = Gate::new("W1");
    let (len, n, a) = (0.1, 50, 1e-5);
    let (kappa, biot, over) = (a * RC, 2.0, 10.0);
    let h = biot * kappa / len;
    for layer in ["age", "none"] {
        let mut s = Slab::new([len, 0.01, 0.01], [n, 2, 1], 2.0 * len * len / a);
        s.kappa = kappa;
        s.walls = [
            format!(r#""type": "externalConvection", "h": {h}, "TInf": {}, "layer": "{layer}""#, COLD + over),
            format!(r#""type": "fixedValue", "value": {COLD}"#),
        ];
        let r = run(s.case(), Options { max_dt: 0.04, ..Options::default() }, None);
        // theta = Bi/(1 + Bi) (1 - x) - sum c sin(mu (1 - x)) exp(-mu^2 F), tan mu = -mu/Bi
        let roots: Vec<f64> = (0..60)
            .map(|m| {
                let (mut lo, mut hi) = (PI * (m as f64 + 0.5) + 1e-12, PI * (m as f64 + 1.0));
                for _ in 0..80 {
                    let mid = 0.5 * (lo + hi);
                    if (mid * mid.cos() + biot * mid.sin() > 0.0) == (m % 2 == 0) { lo = mid } else { hi = mid }
                }
                0.5 * (lo + hi)
            })
            .collect();
        let steady = biot / (1.0 + biot);
        let flux = |fo: f64| {
            // at the film: Bi (1 - theta(0))
            let theta = steady - roots.iter().map(|u| {
                let c = steady * (u.sin() / (u * u) - u.cos() / u) / (0.5 - (2.0 * u).sin() / (4.0 * u));
                c * u.sin() * (-u * u * fo).exp()
            }).sum::<f64>();
            biot * (1.0 - theta)
        };
        let area = 0.01 * 0.01;
        for fo in [0.02, 0.1, 0.3, 1.0, 2.0] {
            let i = r.raw.partition_point(|q| q.v[0] < fo * len * len / a - 1e-6).min(r.raw.len() - 1);
            let q = r.raw[i].v[53] / area / (kappa * over / len);
            // a rate is the mean over its step
            g.below(&format!("layer {layer}: flux at Fourier {fo}, {q:.4}"), (q / flux(fo) - 1.0).abs(), 1e-2);
        }
        // The run's last two steps are half as long. Conduction and the wall take
        // turns, so a flux follows a change of the step within a few steps: 4.4,
        // 2.3 and 1.2 % on halving steps of 0.04, 0.02 and 0.01 s, with a history
        // or without. The balance is judged before that, and printed after it.
        let end = r.raw.last().unwrap();
        g.note(&format!("layer {layer}: the same in the last step, after the change of the step: {:.3e}", (end.v[54] / end.v[53] + 1.0).abs()));
        let last = &r.raw[r.raw.len() - 20];
        g.below(&format!("layer {layer}: steady, what leaves by the cold wall against what comes"), (last.v[54] / last.v[53] + 1.0).abs(), 1e-2);
    }
    g.judge(&[]);
}

#[test]
fn w2_a_thin_wall_alone() {
    let mut g = Gate::new("W2");
    let (h, c, t0, t1) = (25.0, 5000.0, 150.0, 300.0);
    for dt in [2.0, 40.0] {
        let mut s = Slab::new([0.1, 0.02, 0.02], [10, 2, 1], 600.0);
        s.kappa = 1e-12; // a fluid that takes nothing
        s.walls[0] = format!(r#""type": "externalConvection", "h": {h}, "TInf": {t1}, "wall": {{ "rhoCpDelta": {c}, "TStart": {t0} }}"#);
        let v = s.heat(dt);
        let worst = v.iter().fold(0.0f64, |m, r| m.max((r[2] - (t1 + (t0 - t1) * (-h * r[0] / c).exp())).abs()));
        g.below(&format!("steps of {dt} s ({}): largest error over the difference", v.len()), worst / (t1 - t0), 1e-3);
    }
    g.judge(&[]);
}

/// The wall at x = 0 meets liquid that is 10 K colder, on cells of `h`.
fn wetted(g: &mut Gate, h: f64, end: f64, dt: f64, from: f64, half: f64) {
    let a = KAPPA[0] / RC;
    let deep = (6.0 * (a * end).sqrt() / h).ceil() as usize + 3;
    let area = 0.02 * 0.02;
    let warm = COLD + 10.0;
    let e = (KAPPA[0] * RC).sqrt();
    let c = e * half.sqrt(); // b^2 t = 1 at `half`
    for finite in [false, true] {
        let mut s = Slab::new([h * deep as f64, 0.02, 0.02], [deep, 2, 1], end);
        s.walls[0] = if finite {
            format!(r#""type": "zeroGradient", "wall": {{ "rhoCpDelta": {c}, "TStart": {warm} }}"#)
        } else {
            format!(r#""type": "fixedValue", "value": {warm}, "layer": "age""#)
        };
        let v = s.heat(dt);
        let exact = |t: f64| area * 10.0 * if finite { c * (1.0 - erfcx(e / c * t.sqrt())) } else { 2.0 * e * (t / PI).sqrt() };
        let (mut worst, mut when) = (0.0f64, 0.0);
        for r in v.iter().filter(|r| r[0] >= from) {
            let q = (r[1] / exact(r[0]) - 1.0).abs();
            if q > worst { (worst, when) = (q, r[0]) }
        }
        let what = if finite { "of finite heat" } else { "held" };
        g.below(&format!("{:.0} mm, wall {what}: heat from {from} to {end} s, worst at {when:.3} s", 1e3 * h), worst, 3e-2);
        let r = v.last().unwrap();
        g.note(&format!("  at {end} s {:+.2} %; first step ({dt} s) {:+.2} %", 100.0 * (r[1] / exact(r[0]) - 1.0), 100.0 * (v[0][1] / exact(v[0][0]) - 1.0)));
    }
}

#[test]
fn w3_a_warm_wall_that_is_wetted() {
    let mut g = Gate::new("W3");
    for h in [0.01, 0.025, 0.05] {
        wetted(&mut g, h, 20.0, 2e-3, 0.02, 5.0);
        wetted(&mut g, h, 3600.0, 0.25, 2.5, 600.0);
    }
    g.judge(&[]);
}

#[test]
fn w3_where_the_liquid_comes_back() {
    let mut g = Gate::new("W3 again");
    // Gas for 2 s, then liquid all at once: the heat starts anew, whatever the
    // gas had taken.
    let (h, end, warm) = (0.025, 4.0, COLD + 10.0);
    let mut s = Slab::new([4.0 * h, 0.02, 0.02], [4, 2, 1], end);
    s.walls[0] = format!(r#""type": "fixedValue", "value": {warm}, "layer": "age""#);
    s.alpha = 0.0;
    let mut r = Solver::new(s.case(), Options { max_dt: 2e-3, ..Options::default() }).unwrap();
    let case = r.case.clone();
    let mut near_sum = 0.0;
    let heat = |r: &mut Solver, to: f64| {
        let mut q = 0.0;
        r.run_to(to, &mut |row| { q += skin_columns(&case, row).unwrap().0[0] * row.v[15]; Ok(()) }).unwrap();
        q
    };
    let area = 0.02 * 0.02;
    let gas = heat(&mut r, 2.0);
    let e = |i: usize| (KAPPA[i] * RHO[i] * CP[i]).sqrt();
    g.below("gas alone, 2 s", (gas / (area * 10.0 * 2.0 * e(1) * (2.0 / PI).sqrt()) - 1.0).abs(), 3e-2);
    r.set_fractions(&[1.0; 8]).unwrap();
    r.set_superheats([&[(COLD - T_SAT) as f32; 8], &[(COLD - T_SAT) as f32; 8]]).unwrap();
    for t in [0.1, 0.5, 2.0] {
        near_sum += heat(&mut r, 2.0 + t);
        g.below(&format!("liquid for {t} s"), (near_sum / (area * 10.0 * 2.0 * e(0) * (t / PI).sqrt()) - 1.0).abs(), 3e-2);
    }
    g.judge(&[]);
}

#[test]
fn w3_a_round_wall() {
    let mut g = Gate::new("W3 round");
    // A full cylinder: short of the axis its wall gives, for a unit of its area,
    // k dT (1/sqrt(pi a t) - 1/(2 R)), the first two terms of the heat
    // equation's expansion in sqrt(a t)/R (THEORY.md 16.6).
    let (r0, end, a) = (0.1, 20.0, KAPPA[0] / RC);
    for n in [10, 20, 40, 80] {
        let mut s = Slab::new([0.22, 0.22, 0.02], [n, n, 1], end);
        s.more = format!(r#", "tank": {{ "shape": "cylinder", "axis": "z", "radius": {r0}, "centre": [0.11, 0.11, 0.01],
            "T": {{ "type": "fixedValue", "value": {}, "layer": "age" }} }}"#, COLD + 10.0);
        let v = s.heat(2e-3);
        let area = 2.0 * PI * r0 * 0.02;
        for t in [0.1, 1.0, 20.0] {
            let exact = area * 10.0 * KAPPA[0] * (2.0 * (t / (PI * a)).sqrt() - t / (2.0 * r0));
            g.below(&format!("cells of {:.1} mm: heat after {t} s", 220.0 / n as f64), (near(&v, t)[1] / exact - 1.0).abs(), 3e-2);
        }
    }
    // Once the layer is a third of a cell the cells cut by the wall conduct it on,
    // and their conduction is of first order (THEORY.md 12.3).
    g.judge(&["cells of 5.5 mm: heat after 20 s", "cells of 2.8 mm: heat after 20 s"]);
}

#[test]
fn w6_graph_and_launches_agree() {
    let mut t = tank_of(&FLUIDS[0], [0.6, 0.4, 0.4], [24, 16, 16], 1.0, "");
    t.regions = format!(r#"{{ "box": {{ "min": [-1,-1,-1], "max": [9,0.2,9] }}, "alpha": 1, "T": {} }}"#, T_SAT + 1.0);
    t.vof += r#", "motion": { "centre": [0.3, 0, 0.2], "rampTime": 0.4, "rotation": { "z": [ { "amplitude": 6, "period": 0.9 } ] } }"#;
    t.first_wall = r#", "T": { "type": "externalConvection", "h": 5, "TInf": 300, "wall": { "rhoCpDelta": 2000, "TStart": 120 } }"#.into();
    let rows = |graph| run(t.case(), Options { graph, ..Options::default() }, None).raw.iter().map(|r| r.v.map(f64::to_bits)).collect::<Vec<_>>();
    let (a, b) = (rows(true), rows(false));
    assert!(a.len() > 20 && a == b, "{} and {} rows", a.len(), b.len());
}

#[test]
fn refusals_of_a_wall() {
    let say = |t: &str| {
        let mut s = Slab::new([0.1, 0.02, 0.02], [4, 2, 1], 1.0);
        s.walls[0] = t.into();
        Case::parse(&s.text(), Path::new(".")).map(|_| ()).map_err(|e| e.to_string())
    };
    for (t, word) in [
        (r#""type": "externalConvection", "h": -1, "TInf": 300"#, "T.h"),
        (r#""type": "externalConvection", "h": 1"#, "TInf"),
        (r#""type": "externalConvection", "h": 1, "TInf": 300, "emissivity": 1"#, "emissivity"),
        (r#""type": "externalConvection", "h": 1, "TInf": 300, "layer": "thick""#, "thick"),
        (r#""type": "externalConvection", "h": 1, "TInf": 300, "wall": { "rhoCpDelta": 0 }"#, "rhoCpDelta"),
        (r#""type": "externalConvection", "h": 1, "TInf": 300, "wall": { "rhoCpDelta": 1, "delta": 1 }"#, "delta"),
        (r#""type": "fixedValue", "value": 80, "wall": { "rhoCpDelta": 9 }"#, "T.wall"),
        (r#""type": "fixedFluxTemperature", "q": 80, "layer": "age""#, "T.layer"),
        (r#""type": "externalHeatTransfer", "U": 1, "TExternal": 300"#, "externalConvection"),
    ] {
        let e = say(t).expect_err(t);
        assert!(e.contains(word), "{t}\n{e}");
    }
    say(r#""type": "externalConvection", "h": 0, "TInf": 300, "layer": "none""#).unwrap();
    say(r#""type": "fixedFluxTemperature", "q": 8, "wall": { "rhoCpDelta": 9 }"#).unwrap();
}
