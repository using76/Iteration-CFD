// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! W1: a vortex in liquid alone keeps its energy, whatever the step. W2: a
//! pair of vortices under a surface, and a box that starts to turn, gain none.

mod common;

use std::f64::consts::PI;

use common::{below, Gate, Tank, G};
use ofgpu_ultrafast::solver::{Options, Solver};

/// Kinetic energy, and that of the liquid's weight above that of gas, J, from
/// the height of every column: the surface is single-valued here.
fn energy(s: &Solver) -> [f64; 2] {
    let (n, h, a) = (s.case.cells, s.case.spacing(), s.field(s.g.a[0]).unwrap());
    let rho = |c: f32| s.case.rho[1] + (s.case.rho[0] - s.case.rho[1]) * f64::from(c);
    let mut sum = [0.0; 2];
    for e in 0..if n[2] > 1 { 3 } else { 2 } {
        let (u, step) = (s.field(s.g.u[e]).unwrap(), s.g.l[0].s[e] as usize);
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let c = s.index(i, j, k);
                    if [i, j, k][e] > 0 {
                        sum[0] += 0.25 * (rho(a[c]) + rho(a[c - step])) * f64::from(u[c]).powi(2);
                    }
                }
            }
        }
    }
    for k in 0..n[2] {
        for i in 0..n[0] {
            let high: f64 = (0..n[1]).map(|j| f64::from(a[s.index(i, j, k)])).sum();
            sum[1] -= 0.5 * (s.case.rho[0] - s.case.rho[1]) * s.case.gravity[1] * high * high * h[1];
        }
    }
    sum.map(|v| v * h.iter().product::<f64>())
}

/// Nitrogen's density and viscosity; `u(direction, place)` at the start, made
/// free of divergence by a first step of 1 ms.
fn start(t: Tank, max_co: f64, alpha: &[f32], u: &dyn Fn(usize, [f64; 3]) -> f64) -> Solver {
    let t = Tank { rho: [806.1, 4.612], mu: [1.6e-4, 5.4e-6], two_d: t.cells[2] == 1, end: 1e3, ..t };
    let mut s = Solver::new(t.case(), Options { max_co, ..Options::default() }).unwrap();
    s.set_fractions(alpha).unwrap();
    let (n, h) = (s.case.cells, s.case.spacing());
    for e in 0..if n[2] > 1 { 3 } else { 2 } {
        let mut v = s.field(s.g.u[e]).unwrap();
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    if [i, j, k][e] > 0 {
                        let mut x: [f64; 3] = std::array::from_fn(|d| ([i, j, k][d] as f64 + 0.5) * h[d]);
                        x[e] -= 0.5 * h[e];
                        v[s.index(i, j, k)] = u(e, x) as f32;
                    }
                }
            }
        }
        s.put_field(s.g.q[0][e], &v).unwrap();
        s.put_field(s.g.u[e], &v).unwrap();
    }
    s.run_to(1e-3, &mut |_| Ok(())).unwrap();
    s
}

/// One vortex that fills the box (Taylor and Green's, a steady flow of a fluid
/// without viscosity), and in 3-D eight cells of a flow that breaks up.
#[test]
fn w1_a_vortex_keeps_its_energy() {
    let mut g = Gate::new("W1");
    let sines = |e: usize, x: [f64; 3], three: bool| {
        let (s, c) = ((PI * x[e]).sin(), |d: usize| (PI * x[d]).cos());
        match (three, e) {
            (false, 0) => s * c(1),
            (false, _) => -s * c(0),
            _ => s * (c((e + 1) % 3) - c((e + 2) % 3)),
        }
    };
    for three in [false, true] {
        let n = [64, 64, if three { 64 } else { 1 }];
        let mut kept = Vec::new();
        for co in [2.0, 1.0, 0.5, 0.25] {
            let t = Tank { size: n.map(|v| v as f64 / 64.0), cells: n, gravity: [0.0; 3], ..Tank::default() };
            let mut s = start(t, co, &vec![1.0; n.iter().product()], &|e, x| sines(e, x, three));
            let first = energy(&s)[0];
            let mut line = String::new();
            for t in [0.25, 1.0, 5.0] {
                s.run_to(t, &mut |_| Ok(())).unwrap();
                let k = energy(&s)[0] / first;
                line += &format!(" {k:.4}");
                if t == 1.0 {
                    kept.push(k);
                }
            }
            g.note(&format!("{}, maxCo {co}: energy left after 0.25, 1 and 5 s{line}", if three { "3-D" } else { "2-D" }));
        }
        // The exact decay in 1 s is 1e-5 of it, so what a small step loses is
        // the limiter's (and in 3-D the flow's own breaking up).
        let what = if three { "3-D" } else { "2-D" };
        g.below(&format!("{what}: energy at maxCo 2 against 0.25 after 1 s"), (kept[0] / kept[3] - 1.0).abs(), 0.03);
        g.below(&format!("{what}: energy gained in 1 s"), kept.iter().fold(0.0f64, |m, k| m.max(k - 1.0)), 1e-3);
        if !three {
            let order = ((kept[3] - kept[0]) / (kept[3] - kept[1])).log2();
            g.above("2-D: order in the step, from maxCo 2 and 1", order, 1.8);
        }
    }
    g.judge(&[]);
}

/// Two vortices that turn against one another below a surface at rest, for 20
/// turnovers: the energy, with the surface's, never exceeds the start's.
#[test]
fn w2_a_pair_under_a_surface() {
    let mut g = Gate::new("W2");
    let (n, r, u0) = ([128usize, 64, 1], 0.1, 0.3);
    for co in [2.0, 0.5] {
        let t = Tank { size: [2.0, 1.0, 1.0 / 64.0], cells: n, gravity: [0.0, -G, 0.0], ..Tank::default() };
        let a = below(n, [1.0 / 64.0; 3], |_, _| 0.75);
        // stream function u0 r exp(1/2 - d^2/(2 r^2)): u0 is the largest speed
        let mut s = start(t, co, &a, &|e, x| {
            [(0.5, 1.0), (0.3, -1.0)].iter().map(|(y, sign)| {
                let d = [x[0] - 0.5, x[1] - y];
                let f = if x[1] < 0.75 { sign * u0 / r * (0.5 - (d[0] * d[0] + d[1] * d[1]) / (2.0 * r * r)).exp() } else { 0.0 };
                if e == 0 { -d[1] * f } else { d[0] * f }
            }).sum()
        });
        let e0 = energy(&s);
        let turn = 2.0 * PI * r / u0;
        let (mut most, mut line, mut fastest) = (f64::MIN, String::new(), 0.0f64);
        for m in 1..=40 {
            s.run_to(0.5 * turn * m as f64, &mut |row| { fastest = fastest.max(row.v[18]); Ok(()) }).unwrap();
            let e = energy(&s);
            let all = (e[0] + e[1] - e0[1]) / e0[0];
            most = most.max(all - 1.0);
            if m % 10 == 0 {
                line += &format!(" {all:.3}");
            }
        }
        g.note(&format!("pair, maxCo {co}: energy over the start's after 5, 10, 15 and 20 turnovers{line}; largest speed {fastest:.2} m/s"));
        g.below(&format!("pair, maxCo {co}: energy gained, of the start's"), most, 1e-3);
    }
    g.judge(&[]);
}

/// A full square box that begins to turn about its middle, to one turn a
/// second in the first second. Seen from the box the liquid, which does not
/// follow, has the vorticity -2 W: a steady flow whose energy a unit depth is
/// rho W^2 J/2 with J = 0.140577 L^4, Saint-Venant's torsion constant.
#[test]
fn w2_a_box_that_turns() {
    let mut g = Gate::new("W2");
    let n = [64usize, 64, 1];
    let w = 2.0 * PI;
    let table = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("turns.csv");
    // the angle, in degrees in the file, whose rate goes from 0 to w as s^3 (10 - 15 s + 6 s^2)
    let angle = |t: f64| w * if t < 1.0 { t.powi(4) * (2.5 - 3.0 * t + t * t) } else { t - 0.5 };
    let text: String = (0..=1100).map(|i| 0.02 * f64::from(i)).map(|t| format!("{t},0,0,0,0,0,{}\n", angle(t).to_degrees())).collect();
    std::fs::write(&table, text).unwrap();
    for co in [2.0, 0.5] {
        let t = Tank {
            size: [1.0, 1.0, 1.0 / 64.0], cells: n, gravity: [0.0; 3],
            vof: format!(r#", "motion": {{ "centre": [0.5, 0.5, 0], "table": {:?} }}"#, table.to_str().unwrap()),
            ..Tank::default()
        };
        let mut s = start(t, co, &vec![1.0; n.iter().product()], &|_, _| 0.0);
        let exact = 0.5 * 806.1 * w * w * 0.140577 / 64.0;
        let mut kept = Vec::new();
        for m in 1..=21 {
            s.run_to(f64::from(m), &mut |_| Ok(())).unwrap();
            kept.push(energy(&s)[0] / exact);
        }
        g.note(&format!("box, maxCo {co}: energy over the exact one after 1, 2, 6, 11 and 21 s {:.4} {:.4} {:.4} {:.4} {:.4}", kept[0], kept[1], kept[5], kept[10], kept[20]));
        g.below(&format!("box, maxCo {co}: energy against the exact one when it has begun to turn"), (kept[0] - 1.0).abs(), 0.01);
        g.below(&format!("box, maxCo {co}: energy gained in 20 turnovers"), kept.iter().fold(0.0f64, |m, k| m.max(k / kept[0] - 1.0)), 1e-3);
    }
    g.judge(&[]);
}
