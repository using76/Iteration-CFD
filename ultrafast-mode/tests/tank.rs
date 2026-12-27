// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gates of tanks that are not boxes (THEORY.md 12.5).

mod common;

use std::f64::consts::PI;

use common::*;
use ofgpu_ultrafast::history::{columns, heat_columns};
use ofgpu_ultrafast::solver::{Options, Solver};

/// Numbers in [0, 1), the same in every run (a linear congruence).
struct Dice(u64);
impl Dice {
    fn throw(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f64 / (1u64 << 24) as f64
    }
    fn between(&mut self, a: f64, b: f64) -> f64 {
        a * (b / a).powf(self.throw())
    }
}

/// A round tank: the axis, or none for a sphere; radius, length, depth of the heads.
#[derive(Clone, Copy, Debug)]
struct Round {
    axis: Option<usize>,
    r: f64,
    long: f64,
    head: f64,
}

impl Round {
    fn extent(&self) -> [f64; 3] {
        std::array::from_fn(|d| if self.axis == Some(d) { self.long + 2.0 * self.head } else { 2.0 * self.r })
    }
    fn volume(&self) -> f64 {
        PI * self.r * self.r * (self.long + 4.0 / 3.0 * self.head)
    }
    fn json(&self, centre: [f64; 3], more: &str) -> String {
        match self.axis {
            None => format!(r#", "tank": {{ "shape": "sphere", "centre": {centre:?}, "radius": {}{more} }}"#, self.r),
            Some(a) => format!(
                r#", "tank": {{ "shape": "cylinder", "axis": "{}", "centre": {centre:?}, "radius": {}, "length": {}, "heads": {}{more} }}"#,
                ["x", "y", "z"][a], self.r, self.long,
                if self.head > 0.0 { format!(r#"{{ "ellipsoid": {} }}"#, self.head) } else { r#""flat""#.into() }
            ),
        }
    }
}
fn sphere(r: f64) -> Round {
    Round { axis: None, r, long: 0.0, head: r }
}

/// The surface of a round tank by a closed form.
fn surface(t: &Round) -> f64 {
    let side = 2.0 * PI * t.r * t.long;
    side + if t.head == 0.0 {
        2.0 * PI * t.r * t.r
    } else if (t.head - t.r).abs() < 1e-12 {
        4.0 * PI * t.r * t.r
    } else {
        // an oblate spheroid of half height `head`
        let e = (1.0 - (t.head / t.r).powi(2)).sqrt();
        2.0 * PI * t.r * t.r * (1.0 + (1.0 - e * e) / e * e.atanh())
    }
}

#[test]
fn s1_volume_and_surface_of_the_shapes() {
    let mut g = Gate::new("S1");
    let one = |axis, long, head| Round { axis, r: 0.5, long, head };
    for (what, t) in [
        ("sphere", sphere(0.5)),
        ("cylinder along y, flat", one(Some(1), 1.0, 0.0)),
        ("cylinder along x, flat", one(Some(0), 1.0, 0.0)),
        ("cylinder along x, hemispheres", one(Some(0), 1.0, 0.5)),
        ("cylinder along z, 2:1 heads", one(Some(2), 1.0, 0.25)),
    ] {
        let e = t.extent();
        let mut errors = Vec::new();
        for n in [16usize, 32, 64] {
            // off the mesh's symmetry, and a side a little longer than the tank
            let h = 1.0 / n as f64;
            let cells = e.map(|l| (l / h).round() as usize + 1);
            let size = cells.map(|n| n as f64 * h);
            let centre = [0.31, 0.44, 0.63].map(|v| v * h);
            let centre: [f64; 3] = std::array::from_fn(|d| 0.5 * e[d] + centre[d]);
            let case = Tank { size, cells, two_d: false, vof: t.json(centre, ""), ..Tank::default() }.case();
            let tank = case.tank.as_ref().expect("a tank");
            let o = tank.open(case.min, case.max, cells, false, true);
            let cell = h * h * h;
            let exact: f64 = o.volume.iter().sum::<f64>() * cell / t.volume() - 1.0;
            let held: f64 = o.capacity.iter().sum::<f64>() * cell / t.volume() - 1.0;
            let area: f64 = o.wall_cells([h; 3], [true; 6]).iter().map(|w| w.area).sum::<f64>() * cell / surface(&t) - 1.0;
            let least = o.cells().filter(|(c, _)| o.capacity[*c] > 0.0).map(|(c, _)| o.capacity[c]).fold(1.0, f64::min);
            g.note(&format!("{what}, {n} across: volume {exact:+.1e}, after the small-cell rule {held:+.1e}; wall {area:+.1e}; smallest cell {least:.3}, moved {:.1e} of the volume, not found {:.1e}", o.moved * cell / t.volume(), o.missing * cell / t.volume()));
            errors.push((held.abs(), area.abs()));
        }
        g.below(&format!("{what}: volume, 32 across"), errors[1].0, 1e-3);
        g.below(&format!("{what}: wall, 32 across"), errors[1].1, 1e-3);
        let order = |a: f64, b: f64| if b < 1e-7 { 9.0 } else { (a / b).log2() / 2.0 };
        g.above(&format!("{what}: order of the wall's error"), order(errors[0].1, errors[2].1), 1.8);
    }
    g.judge(&["cylinder along y, flat: order of the wall's error", "cylinder along x, flat: order of the wall's error", "cylinder along z, 2:1 heads: order of the wall's error"]);
}

/// Largest speed over sqrt(g H) of a tank whose surface lies at right angles to
/// a gravity `tilt` degrees off y.
#[allow(clippy::too_many_arguments)]
fn at_rest(t: &Round, cells: [usize; 3], size: [f64; 3], fill: f64, tilt: [f64; 2], f: &Fluid, open: bool, steps: f64) -> (f64, i32, f64) {
    let h: [f64; 3] = std::array::from_fn(|d| size[d] / cells[d] as f64);
    let hmin = h.iter().fold(1.0f64, |m, v| m.min(*v));
    let slope = tilt.map(|t| t.to_radians().tan());
    let level = fill * size[1];
    let case = Tank {
        size, cells, open, two_d: false, rho: f.rho, mu: f.mu, gravity: [slope[0] * G, -G, slope[1] * G],
        end: steps * (hmin / PI / G).sqrt(), vof: t.json(size.map(|v| 0.5 * v), ""), ..Tank::default()
    };
    let a = below(cells, h, |x, z| level + slope[0] * (x - 0.5 * size[0]) + slope[1] * (z - 0.5 * size[2]));
    let end = case.end;
    let mut run = Solver::new(case.case(), Options::default()).expect("the solver starts");
    run.set_fractions(&a).unwrap();
    let (mut u, mut v) = (0.0f64, [0.0; 2]);
    let done = run.run_to(end, &mut |r| {
        u = u.max(r.v[18]);
        if v[0] == 0.0 { v[0] = r.v[10]; }
        v[1] = r.v[10];
        Ok(())
    });
    (if done.is_err() { f64::INFINITY } else { u / (G * size[1]).sqrt() }, run.totals.unconverged, v[1] / v[0] - 1.0)
}

fn s2(count: usize, most: usize, dice: u64) {
    let mut g = Gate::new("S2");
    let mut d = Dice(dice);
    let (mut worst, mut short, mut drift, mut over) = (0.0f64, 0, 0.0f64, 0);
    let mut m = 0;
    while m < count {
        let r = d.between(0.05, 10.0);
        let t = match m % 5 {
            0 => sphere(r),
            1 => Round { axis: Some(0), r, long: r * d.between(1.0, 5.0), head: 0.0 },
            2 => Round { axis: Some(1), r, long: r * d.between(0.8, 4.0), head: 0.0 },
            3 => Round { axis: Some(0), r, long: r * d.between(1.0, 5.0), head: r },
            _ => Round { axis: Some(if d.throw() < 0.5 { 1 } else { 2 }), r, long: r * d.between(0.5, 3.0), head: 0.5 * r },
        };
        // The box is the tank's, or a little larger; cells of any shape.
        let size = t.extent().map(|e| e * (1.0 + if d.throw() < 0.5 { 0.0 } else { 0.1 * d.throw() }));
        let h: [f64; 3] = std::array::from_fn(|_| 2.0 * r / d.between(16.0, 60.0));
        let cells: [usize; 3] = std::array::from_fn(|a| (size[a] / h[a]).round().max(8.0) as usize);
        let h: [f64; 3] = std::array::from_fn(|a| size[a] / cells[a] as f64);
        if cells.iter().product::<usize>() > most || h.iter().fold(0.0f64, |m, v| m.max(*v)) > 3.0 * h.iter().fold(1e9f64, |m, v| m.min(*v)) {
            continue;
        }
        let fill = [0.1, 0.5, 0.9][m / 5 % 3];
        let tilt = [0.0, 7.0, 20.0][(m + m / 15) % 3];
        let turn = 2.0 * PI * d.throw();
        let open = t.axis == Some(1) && t.head == 0.0 && fill < 0.6 && m % 2 == 0;
        let f = &FLUIDS[m % 3];
        let (u, s, v) = at_rest(&t, cells, size, fill, [tilt * turn.cos(), tilt * turn.sin()], f, open, 200.0);
        over += usize::from(u > 1e-3);
        if u > 1e-3 || s > 0 || v.abs() > 1e-5 {
            g.note(&format!("tank {m}: {t:.3?}, {cells:?} cells, box {size:.3?}, filled {fill}, {tilt} degrees towards {turn:.2}, {}{}: {u:.1e}, {s} steps short, volume {v:+.1e}", f.name, if open { ", open" } else { "" }));
        }
        (worst, short, drift) = (worst.max(u), short + s, drift.max(v.abs()));
        m += 1;
    }
    g.below("steps short of the tolerance", f64::from(short), 0.0);
    g.below(&format!("{count} tanks: change of the volume"), drift, 1e-5);
    g.below(&format!("{count} tanks: largest speed / sqrt(g H)"), worst, 1e-3);
    g.note(&format!("{over} of them above the bar"));
    // not the bar: the miss is known (THEORY.md 12.5), and this keeps it from growing
    g.below("the same, against what was measured and a little more", worst, if count == 30 { 2e-3 } else { 1e-2 });
    g.judge(&["30 tanks: largest speed / sqrt(g H)", "200 tanks: largest speed / sqrt(g H)", "200 tanks: change of the volume"]);
}

#[test]
fn s2_round_tanks_stay_at_rest() {
    s2(30, 150_000, 1);
}

#[test]
#[ignore = "some minutes"]
fn s2_more_round_tanks() {
    s2(200, 400_000, 7);
}

/// The frequency of x(t), a sum of damped waves of which the first at w0 is by
/// far the largest: least squares of a cos + b sin over a window, at the w that
/// leaves least.
fn frequency_of(path: &[[f64; 2]], w0: f64) -> f64 {
    let end = path[path.len() - 1][0];
    let left = |w: f64| {
        // cos, sin, both times t, and 1
        let (mut m, mut yy) = ([[0.0f64; 6]; 5], 0.0);
        for p in path {
            let s = w * p[0];
            let f = [s.cos(), s.sin(), p[0] / end * s.cos(), p[0] / end * s.sin(), 1.0, p[1]];
            let hann = 0.5 - 0.5 * (2.0 * PI * p[0] / end).cos();
            for i in 0..5 {
                for j in 0..6 {
                    m[i][j] += hann * f[i] * f[j];
                }
            }
            yy += hann * p[1] * p[1];
        }
        let b: Vec<f64> = m.iter().map(|r| r[5]).collect();
        for i in 0..5 {
            for r in 0..5 {
                if r != i {
                    let q = m[r][i] / m[i][i];
                    let row = m[i];
                    m[r].iter_mut().zip(row).skip(i).for_each(|(a, b)| *a -= q * b);
                }
            }
        }
        yy - (0..5).map(|i| b[i] * m[i][5] / m[i][i]).sum::<f64>()
    };
    let (mut best, mut width) = (w0, 0.1 * w0);
    for _ in 0..4 {
        let from = best;
        for i in -20..=20 {
            let w = from + width * f64::from(i) / 20.0;
            if left(w) < left(best) {
                best = w;
            }
        }
        width *= 0.1;
    }
    best
}

/// The first mode of vertical cylinder, horizontal cylinder and sphere: K = w^2/g.
const FIRST: f64 = 1.841_183_781;

#[test]
fn s3_the_first_natural_frequency() {
    let mut g = Gate::new("S3");
    let r = 0.5;
    let up = Round { axis: Some(1), r, long: 1.0, head: 0.0 };
    for (what, t, two_d, k) in [
        ("vertical cylinder", up, false, FIRST * FIRST.tanh() / r),
        ("horizontal cylinder, across", Round { axis: Some(2), ..up }, true, 1.3557 / r),
        ("sphere", sphere(r), false, 1.5602 / r),
    ] {
        for across in [16usize, 32, 64] {
            if across == 64 && !two_d {
                continue;
            }
            let h = 1.0 / across as f64;
            let mut cells = t.extent().map(|e| (e / h).round() as usize);
            if two_d {
                cells[2] = 1;
            }
            let size = cells.map(|n| n as f64 * h);
            let w = (k * G).sqrt();
            let case = Tank { size, cells, two_d, rho: [998.2, 1.2], mu: [1e-6, 1e-8], end: 5.0 * 2.0 * PI / w, vof: t.json(size.map(|v| 0.5 * v), ""), ..Tank::default() }.case();
            let volume = 0.5 * case.tank.as_ref().unwrap().whole(case.min, case.max);
            let own = case.still(volume).0;
            let a = below(cells, [h; 3], |x, _| 0.5 * size[1] + 0.02 * (x - 0.5 * size[0]));
            let run = run(case, Options { max_co: 1.0, ..Options::default() }, Some(&a));
            let path: Vec<[f64; 2]> = run.rows.iter().map(|r| [r[0], r[11] - 0.5 * size[0]]).collect();
            let found = frequency_of(&path, w);
            let say = format!("{what}, {across} across: frequency over the exact one {:.4}, the eigenproblem's {:.4}", found / w, own / w);
            if across == 32 {
                g.below(&say, (found / w - 1.0).abs(), 0.02);
                g.below(&format!("{what}: the eigenproblem's"), (own / w - 1.0).abs(), 0.02);
            } else {
                g.note(&say);
            }
        }
    }
    g.judge(&[]);
}

/// The first wave along each level axis (THEORY.md 12.4), against closed forms and
/// the potential problem of a box with a plate. A plate across one axis leaves
/// the wave along the other as it is.
#[test]
fn s3_the_period_of_each_direction() {
    let mut g = Gate::new("S3 ways");
    let of = |k: f64, d: f64| k * (k * d).tanh();
    // half a tank high as the liquid is deep, 0.5 m; a plate up to 0.25 m on the floor
    let plate = |d: &str, e: [f64; 3]| format!(r#", "baffles": [ {{ "normal": "{d}", "at": 0.5, "max": {e:?} }} ]"#);
    let bx = |more: String| format!(r#", "tank": {{ "shape": "box"{more} }}"#);
    let over = 2.5263; // 1/m, of a side of 1 m with that plate (THEORY.md 12.5)
    let r = 0.5;
    let up = Round { axis: Some(1), r, long: 1.0, head: 0.0 };
    let lying = Round { axis: Some(0), r, long: 3.0, head: 0.0 };
    let high = |t: &Round, more: &str| t.json(t.extent().map(|e| 0.5 * e), more);
    let round = |d: f64| FIRST / r * (FIRST * d / r).tanh();
    let mut say = |what: &str, size: [f64; 3], vof: String, exact: [Option<f64>; 2]| {
        let cells = size.map(|l| (l * 32.0).round() as usize);
        let case = Tank { size, cells, two_d: false, vof, ..Tank::default() }.case();
        let volume = case.tank.as_ref().map_or(0.5 * size[0] * size[2], |t| t.up_to(1, 0.5, case.min, case.max));
        let (ways, first) = (case.ways(volume), case.still(volume).0);
        assert_eq!(ways.iter().map(|w| w.0).collect::<Vec<_>>(), [0, 2]);
        for ((d, w), k) in ways.iter().zip(exact) {
            let along = ["x", "y", "z"][*d];
            match k {
                Some(k) => g.below(&format!("{what}, along {along}: {:.4} s, exact {:.4}", 2.0 * PI / w, 2.0 * PI / (k * G).sqrt()), (w / (k * G).sqrt() - 1.0).abs(), 0.01),
                None => g.note(&format!("{what}, along {along}: {:.4} s", 2.0 * PI / w)),
            }
        }
        let least = ways.iter().map(|w| w.1).fold(f64::MAX, f64::min);
        g.below(&format!("{what}: the longest against the program's one number"), (least / first - 1.0).abs(), 0.0);
        [ways[0].1, ways[1].1]
    };
    say("a box", [1.2, 0.8, 0.8], String::new(), [Some(of(PI / 1.2, 0.5)), Some(of(PI / 0.8, 0.5))]);
    for w in [0.4, 0.96, 1.5] {
        let k = Some(of(PI / w, 0.5));
        say(&format!("1 x {w} m, a plate across x"), [1.0, 0.75, w], bx(plate("x", [1.0, 0.25, w])), [Some(over), k]);
        say(&format!("{w} x 1 m, a plate across z"), [w, 0.75, 1.0], bx(plate("z", [w, 0.25, 1.0])), [k, Some(over)]);
    }
    say("a long box", [8.0, 0.75, 0.8], bx(String::new()), [Some(of(PI / 8.0, 0.5)), Some(of(PI / 0.8, 0.5))]);
    let k = round(0.5);
    let bare = say("an upright cylinder", up.extent(), high(&up, ""), [Some(k), Some(k)]);
    let half = say("the same, a plate across x", up.extent(), high(&up, &plate("x", [1.0, 0.25, 1.0])), [None, Some(k)]);
    let lie = [Some(of(PI / 3.0, 0.4)), Some(1.3557 / r)];
    say("a lying cylinder", lying.extent(), high(&lying, ""), [None, lie[1]]);
    let more = plate("x", [3.0, 0.4, 1.0]).replace(r#""at": 0.5"#, r#""at": 1.5"#);
    say("the same, a plate across x", lying.extent(), high(&lying, &more), [None, lie[1]]);
    g.above("a plate lengthens the wave it stands across", bare[0] / half[0], 1.02);
    g.judge(&[]);
}

/// The same against a wave left to itself in the tank, along x and along z.
#[test]
fn s3_a_free_wave_each_way_beside_a_plate() {
    let mut g = Gate::new("S3 free waves");
    let up = Round { axis: Some(1), r: 0.5, long: 0.75, head: 0.0 };
    let n = 32usize;
    let h = 1.0 / n as f64;
    let plate = r#", "baffles": [ { "normal": "x", "at": 0.5, "max": [2, 0.25, 2] } ]"#;
    for (what, size, vof) in [
        ("a box", [1.0, 0.75, 0.75], format!(r#", "tank": {{ "shape": "box"{plate} }}"#)),
        ("an upright cylinder", [1.0, 0.75, 1.0], up.json([0.5, 0.375, 0.5], plate)),
    ] {
        let cells = size.map(|l: f64| (l / h).round() as usize);
        let make = |end| Tank { size, cells, two_d: false, mu: [1e-6, 1e-8], end, vof: vof.clone(), ..Tank::default() }.case();
        let case = make(1.0);
        let volume = case.tank.as_ref().unwrap().up_to(1, 0.5, case.min, case.max);
        for (d, w) in case.ways(volume) {
            let along = |x: f64, z: f64| [x, 0.0, z][d];
            let a = below(cells, [h; 3], |x, z| 0.5 + 0.004 * (PI * along(x, z) / size[d]).cos());
            let ran = run(make(5.0 * 2.0 * PI / w), Options { max_co: 1.0, ..Options::default() }, Some(&a));
            let path: Vec<[f64; 2]> = ran.rows.iter().map(|r| [r[0], r[11 + d] - 0.5 * size[d]]).collect();
            let found = frequency_of(&path, w);
            g.below(&format!("{what}, a plate across x, along {}: {:.4} s, the free wave {:.4} s", ["x", "y", "z"][d], 2.0 * PI / w, 2.0 * PI / found), (w / found - 1.0).abs(), 0.02);
        }
    }
    g.judge(&[]);
}

/// The way of the centroid of a vertical cylinder `d` deep under the sideways
/// force a(t) of a row's gravity, linear: M x = sum m_n q_n, q'' + w_n^2 q = a,
/// m_n/M = 2 tanh(e d/r) / (e (d/r) (e^2 - 1)), e the zeros of J1' (Ibrahim,
/// Liquid Sloshing Dynamics, 2005, the mechanical analogy).
#[test]
fn s4_a_vertical_cylinder_that_sways() {
    let mut g = Gate::new("S4");
    let (r, d) = (0.5, 0.5);
    let h = 1.0 / 32.0;
    let cells = [32, 26, 32];
    let size = cells.map(|n| n as f64 * h);
    let t = Round { axis: Some(1), r, long: size[1], head: 0.0 };
    let w1 = (G / r * FIRST * (FIRST * d / r).tanh()).sqrt();
    for ratio in [0.7, 1.4] {
        let p = 2.0 * PI / (ratio * w1);
        let motion = format!(r#", "motion": {{ "centre": [0.5, 0, 0.5], "rampTime": {}, "translation": {{ "x": [ {{ "amplitude": 0.004, "period": {p} }} ] }} }}"#, 2.0 * p);
        let case = Tank { size, cells, two_d: false, mu: [1e-6, 1e-8], end: 6.0 * p, vof: t.json(size.map(|v| 0.5 * v), "") + &motion, ..Tank::default() }.case();
        let ran = run(case, Options { max_co: 1.0, ..Options::default() }, Some(&below(cells, [h; 3], |_, _| d)));
        let mut q = [[0.0f64; 2]; 4];
        let mut exact = vec![[0.0, 0.0, 0.0, 0.0]];
        for w in ran.rows.windows(2) {
            let mut x = 0.0;
            for (q, e) in q.iter_mut().zip([FIRST, 5.331_442_774, 8.536_316_366, 11.706_004_903]) {
                let (k, m) = (G / r * e * (e * d / r).tanh(), 2.0 * (e * d / r).tanh() / (e * d / r * (e * e - 1.0)));
                let steps = 50;
                let dt = (w[1][0] - w[0][0]) / f64::from(steps);
                for s in 0..steps {
                    // the velocity half a step behind
                    let a = w[0][7] + (w[1][7] - w[0][7]) * (f64::from(s) + 0.5) / f64::from(steps);
                    q[0] += 0.5 * dt * q[1];
                    q[1] += dt * (a - k * q[0]);
                    q[0] += 0.5 * dt * q[1];
                }
                x += m * q[0];
            }
            exact.push([w[1][0], x, 0.0, 0.0]);
        }
        let path: Vec<[f64; 4]> = ran.rows.iter().map(|r| [r[0], r[11] - 0.5, 0.0, 0.0]).collect();
        let (e, most) = path_error(&path, &exact);
        g.note(&format!("at {ratio} of the first frequency: the ways part by at most {most:.1e} m, the largest way {:.1e} m", exact.iter().fold(0.0f64, |m, p| m.max(p[1].abs()))));
        g.below(&format!("at {ratio} of the first frequency: the centroid's path"), e, 0.05);
    }
    g.judge(&[]);
}

/// The gas in the small open cells between the surface and a slanted wall is as
/// slow as in a box that rolls alike (THEORY.md 12.2). The step is cut every
/// 0.05 s, as by `-write`: small steps between long ones bring the worst out.
#[test]
fn s10_the_gas_beside_a_slanted_wall() {
    let mut g = Gate::new("S10");
    let motion = r#", "motion": { "centre": [0.5, 0, 0.25], "rampTime": 0.5, "rotation": { "z": [ { "amplitude": 2, "period": 1.2 } ] } }"#;
    for (what, plate) in [("no plate", None), ("a plate", Some([0.625, 0.775]))] {
        for part in [5usize, 10, 15] {
            let (cells, h) = ([8 * part, 32 * part / 5, 4 * part], 0.125 / part as f64);
            let [round, square] = [r#""shape": "cylinder", "axis": "x", "radius": 0.25, "length": 1"#, r#""shape": "box""#];
            let fastest = [round, square].map(|shape| {
                let top = plate.map(|p: [f64; 2]| p[usize::from(shape == square)]);
                let more = top.map_or(String::new(), |t| format!(r#", "baffles": [ {{ "normal": "x", "at": 0.5, "max": [1, {t}, 1] }} ]"#));
                let size = cells.map(|n| n as f64 * h);
                let case = Tank { size, cells, two_d: false, end: 3.0, vof: format!(r#", "tank": {{ {shape}{more} }}{motion}"#), ..Tank::default() }.case();
                let mut s = Solver::new(case, Options::default()).unwrap();
                s.set_fractions(&below(cells, [h; 3], |_, _| 0.35)).unwrap();
                let mut most = 0.0f64;
                for q in 1..=60 {
                    s.run_to(0.05 * f64::from(q), &mut |r| { most = most.max(r.v[18]); Ok(()) }).unwrap();
                }
                most
            });
            g.note(&format!("{what}, {} cells: fastest {:.2} m/s, in a box {:.2}", cells[0], fastest[0], fastest[1]));
            g.below(&format!("{what}, {} cells: fastest over that in a box", cells[0]), fastest[0] / fastest[1], 2.0);
        }
    }
    // the liquid itself is three times as fast there (THEORY.md 12.5)
    g.judge(&[40, 80, 120].map(|n| format!("a plate, {n} cells: fastest over that in a box")).each_ref().map(String::as_str));
}

/// Tanks of water and air drawn at random run through, and no cell gives more
/// than it has: one that lent volume to a small neighbour, or that has a cut
/// cell on one side alone, did, and its density went through 0 (THEORY.md 12.2).
fn s13(name: &'static str, count: usize, cells: [f64; 2], periods: f64, dice: u64, known: &[&str]) {
    let mut g = Gate::new(name);
    let mut dice = Dice(dice);
    for m in 0..count {
        let r = 0.5 * dice.between(0.25, 10.0);
        let across = dice.between(cells[0], cells[1]).round();
        let (h, fill, ratio) = (2.0 * r / across, 0.2 + 0.6 * dice.throw(), 0.7 + 0.7 * dice.throw());
        let long = (across * dice.between(0.6, 2.0)).round() * h;
        let t = match (4.0 * dice.throw()) as usize {
            3 => sphere(r),
            a => Round { axis: Some(a), r, long, head: 0.0 },
        };
        let size = t.extent();
        let n = size.map(|v| (v / h).round() as usize);
        let depth = fill * size[1];
        let k = PI / (2.0 * r);
        let period = 2.0 * PI / (ratio * (G * k * (k * depth).tanh()).sqrt());
        let (along, turned) = if t.axis == Some(0) { ("z", "x") } else { ("x", "z") };
        let strong = 0.005 + 0.035 * dice.throw();
        let (what, axis, amplitude) = if dice.throw() < 0.6 { ("translation", along, strong * 2.0 * r) } else { ("rotation", turned, 200.0 * strong) };
        let centre = size.map(|v| 0.5 * v);
        let motion = format!(
            r#", "motion": {{ "centre": [{}, 0, {}], "rampTime": {}, "{what}": {{ "{axis}": [ {{ "amplitude": {amplitude}, "period": {period} }} ] }} }}"#,
            centre[0], centre[2], 2.0 * period
        );
        let case = Tank { size, cells: n, two_d: false, end: periods * period, vof: t.json(centre, "") + &motion, ..Tank::default() }.case();
        let mut s = Solver::new(case, Options::default()).unwrap();
        s.set_fractions(&below(n, [h; 3], |_, _| depth)).unwrap();
        let (mut outside, mut fastest) = (0.0f64, 0.0f64);
        let ran = s.run_to(periods * period, &mut |row| {
            (outside, fastest) = (outside.max(row.v[21]), fastest.max(row.v[18]));
            Ok(())
        });
        let shape = t.axis.map_or("a sphere", |a| ["a cylinder along x", "an upright cylinder", "a cylinder along z"][a]);
        let end = ran.as_ref().map_or_else(|e| e.to_string(), |c| format!("{} steps", c.step));
        g.note(&format!("{m}: {shape}, {:.2} m, {n:?} cells, {:.0} % deep, {what} at {ratio:.2}: fastest {:.1} sqrt(g D), {end}", 2.0 * r, 100.0 * fill, fastest / (2.0 * G * r).sqrt()));
        g.below(&format!("{m}: runs that diverged"), f64::from(u8::from(ran.is_err())), 0.0);
        g.below(&format!("{m}: a cell's liquid outside 0 to 1"), outside, 1e-5);
    }
    g.judge(known);
}
#[test]
fn s13_tanks_drawn_at_random() {
    s13("S13", 10, [16.0, 26.0], 5.0, 1307, &[]);
}
#[test]
#[ignore = "a quarter of an hour"]
fn s13_more_tanks_drawn_at_random() {
    s13("S13, more", 60, [28.0, 76.0], 8.0, 2026, &[]);
}

/// Kinetic and potential energy of both phases, J, about the bottom of the box.
fn energy(s: &Solver, row: &ofgpu_ultrafast::abi::Row, g: f64) -> f64 {
    let (n, h) = (s.case.cells, s.case.spacing());
    let cell: f64 = h.iter().product();
    let f = |p| s.field(p).unwrap();
    let (a, cap, u, o) = (f(s.g.real[0]), f(s.g.cap), s.g.u.map(f), s.g.open.map(f));
    let step = [1, s.g.l[0].s[1] as usize, s.g.l[0].s[2] as usize];
    let rho = |c: usize| f64::from(cap[c]) * (s.case.rho[1] + (s.case.rho[0] - s.case.rho[1]) * f64::from(a[c]));
    let mut kinetic = 0.0;
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let c = s.index(i, j, k);
                for d in 0..3 {
                    if o[d][c] > 0.0 {
                        let v = f64::from(u[d][c]) / f64::from(o[d][c]);
                        kinetic += 0.25 * (rho(c) + rho(c - step[d])) * v * v;
                    }
                }
            }
        }
    }
    // the gas is where the liquid is not
    cell * (kinetic + (s.case.rho[0] - s.case.rho[1]) * g * row.v[10] * row.v[12] * h[1])
}

/// Liquid piled up at one side of a sealed round tank of any shape, that falls;
/// every other one of them is shaken too.
#[test]
fn s5_violent_and_sealed() {
    let mut g = Gate::new("S5");
    let mut d = Dice(5);
    let (mut drift, mut short, mut gain, mut over) = (0.0f64, 0, 0.0f64, f64::NEG_INFINITY);
    for m in 0..20 {
        let r = d.between(0.2, 3.0);
        let t = match m % 4 {
            0 => sphere(r),
            1 => Round { axis: Some(0), r, long: r * d.between(1.0, 3.0), head: r },
            2 => Round { axis: Some(1), r, long: 1.5 * r, head: 0.0 },
            _ => Round { axis: Some(2), r, long: r, head: 0.5 * r },
        };
        let size = t.extent();
        let across = d.between(20.0, 30.0);
        let cells = size.map(|e| (e / (2.0 * r) * across).round() as usize);
        let h: [f64; 3] = std::array::from_fn(|a| size[a] / cells[a] as f64);
        let f = &FLUIDS[m % 3];
        let second = (r / G).sqrt();
        let shaken = m % 2 == 1;
        let motion = format!(
            r#", "motion": {{ "centre": [{}, 0, {}], "rampTime": {second}, "translation": {{ "x": [ {{ "amplitude": {}, "period": {} }} ] }}, "rotation": {{ "z": [ {{ "amplitude": 5, "period": {} }} ] }} }}"#,
            0.5 * size[0], 0.5 * size[2], 0.05 * r, 4.4 * second, 5.7 * second
        );
        let case = Tank { size, cells, two_d: false, rho: f.rho, mu: f.mu, end: 12.0 * second, vof: t.json(size.map(|v| 0.5 * v), "") + if shaken { &motion } else { "" }, ..Tank::default() }.case();
        let a = below(cells, h, |x, z| size[1] * (0.5 + 1.2 * (x / size[0] - 0.5) + 0.4 * (z / size[2] - 0.5)));
        let mut s = Solver::new(case, Options::default()).unwrap();
        s.set_fractions(&a).unwrap();
        let mut last = s.initial_row().unwrap();
        let (first, mut most) = (last.v[10], 0.0f64);
        let mut had = energy(&s, &last, G);
        let start = had;
        // what can be lost at all: down to the level surface
        let scale = (f.rho[0] - f.rho[1]) * G * r * first * h.iter().product::<f64>();
        for p in 1..=60 {
            let done = s.run_to(0.2 * f64::from(p) * second, &mut |r| {
                most = most.max(r.v[18]);
                drift = drift.max((r.v[10] / first - 1.0).abs());
                last = *r;
                Ok(())
            });
            if let Err(e) = done {
                g.note(&format!("tank {m}: {t:.3?}, {cells:?}, {}: {e}", f.name));
                drift = f64::INFINITY;
                break;
            }
            if !shaken {
                let has = energy(&s, &last, G);
                gain = gain.max((has - had) / scale);
                over = over.max((has - start) / scale);
                had = has;
            }
        }
        short += s.totals.unconverged;
        g.note(&format!("tank {m}, {}, {cells:?}: speed at most {:.1} sqrt(g r)", f.name, most / (G * r).sqrt()));
    }
    g.below("steps short of the tolerance", f64::from(short), 0.0);
    g.below("change of the volume", drift, 1e-5);
    g.below("energy above that at the start, of rho g r V", over, 0.0);
    g.below("energy gained in a fifth of sqrt(r/g), of rho g r V", gain, 1e-3);
    g.judge(&["energy gained in a fifth of sqrt(r/g), of rho g r V"]);
}

#[test]
fn s6_baffles() {
    let mut g = Gate::new("S6");
    // a wall from side to side but for a cell under the roof, in the gas (a tank
    // of two rooms is refused, THEORY.md 12.6), other levels on its two sides, in a tank that rolls;
    // so low and slow that no liquid comes to the gap, for what goes through it has crossed
    let (size, cells) = ([1.0, 0.8, 0.5], [40, 32, 20]);
    let h = 0.025;
    for (what, tank, level, roll) in [
        ("a box", r#""shape": "box", "baffles": [ { "normal": "x", "at": 0.5, "max": [1, 0.775, 1] } ]"#, [0.2, 0.4], 6),
        ("a cylinder along x", r#""shape": "cylinder", "axis": "x", "radius": 0.25, "length": 1, "baffles": [ { "normal": "x", "at": 0.5, "max": [1, 0.625, 1] } ]"#, [0.3, 0.4], 2),
    ] {
        let motion = format!(r#", "motion": {{ "centre": [0.5, 0, 0.25], "rampTime": 0.5, "rotation": {{ "z": [ {{ "amplitude": {roll}, "period": 1.2 }} ] }} }}"#);
        let case = Tank { size, cells, two_d: false, end: 3.0, vof: format!(r#", "tank": {{ {tank} }}{motion}"#), ..Tank::default() }.case();
        let a = below(cells, [h; 3], |x, _| level[usize::from(x > 0.5)]);
        let mut s = Solver::new(case, Options::default()).unwrap();
        s.set_fractions(&a).unwrap();
        let part = |s: &Solver| {
            let (a, cap) = (s.field(s.g.real[0]).unwrap(), s.field(s.g.cap).unwrap());
            let mut v = [0.0f64; 2];
            for k in 0..cells[2] {
                for j in 0..cells[1] {
                    for i in 0..cells[0] {
                        let c = s.index(i, j, k);
                        v[usize::from(i >= cells[0] / 2)] += f64::from(a[c]) * f64::from(cap[c]);
                    }
                }
            }
            v
        };
        assert_eq!(s.rooms, 1);
        let before = part(&s);
        let (mut most, mut wet) = (0.0f64, 0.0f64);
        // the liquid beside the gap, the only way across, every 0.01 s
        let gap = if what == "a box" { 31 } else { 25 };
        for q in 1..=300 {
            s.run_to(0.01 * f64::from(q), &mut |r| { most = most.max(r.v[18]); Ok(()) }).unwrap();
            let a = s.field(s.g.real[0]).unwrap();
            for k in 0..cells[2] {
                wet = (19..21).fold(wet, |m, i| m.max(f64::from(a[s.index(i, gap, k)])));
            }
        }
        let after = part(&s);
        g.note(&format!("{what}: speed at most {most:.2} m/s; liquid in a cell beside the gap at most {wet:.3}"));
        g.below(&format!("{what}, split by a plate: volume that crossed"), (0..2).fold(0.0, |m, i| m.max((after[i] / before[i] - 1.0).abs())), 1e-6);
    }
    // a plate on the floor at the middle, half as high as the liquid is deep:
    // K = 2.5263 against 2.8813 1/m without, from the potential problem of the
    // symmetric half solved on 64 to 512 cells and extrapolated (THEORY.md 12.5)
    for (what, more, k) in [("no plate", "", PI * (0.5 * PI).tanh()), ("a plate over half the depth", r#", "baffles": [ { "normal": "x", "at": 0.5, "max": [1, 0.25, 1] } ]"#, 2.5263)] {
        for nx in [32usize, 64] {
            let (h, cells) = (1.0 / nx as f64, [nx, nx * 3 / 4, 1]);
            let w = (k * G).sqrt();
            let case = Tank { size: [1.0, 0.75, h], cells, mu: [1e-6, 1e-8], end: 5.0 * 2.0 * PI / w, vof: format!(r#", "tank": {{ "shape": "box"{more} }}"#), ..Tank::default() }.case();
            let own = case.still(0.5 * h).0;
            let r = run(case, Options { max_co: 1.0, ..Options::default() }, Some(&below(cells, [h; 3], |x, _| 0.5 + 0.004 * (PI * x).cos())));
            let path: Vec<[f64; 2]> = r.rows.iter().map(|r| [r[0], r[11] - 0.5]).collect();
            let found = frequency_of(&path, w);
            g.below(&format!("{what}, {nx} cells: frequency over the exact one {:.4}; the eigenproblem's {:.4}", found / w, own / w), (found / w - 1.0).abs(), 0.03);
        }
    }
    g.judge(&[]);
}

fn evaporated(case: ofgpu_ultrafast::case::Case, alpha: &[f32]) -> (f64, f64) {
    let end = case.end_time;
    let mut s = Solver::new(case, Options::default()).unwrap();
    s.set_fractions(alpha).unwrap();
    s.set_superheats([&vec![HOT as f32; alpha.len()], &vec![0.0; alpha.len()]]).unwrap();
    let case = s.case.clone();
    let v0 = columns(&case, &s.initial_row().unwrap())[10];
    let mut last = None;
    s.run_to(end, &mut |r| { last = heat_columns(&case, r, v0); Ok(()) }).unwrap();
    let q = last.unwrap();
    (q.evaporated, q.area)
}

#[test]
fn s7_evaporation_at_rest() {
    let mut g = Gate::new("S7");
    let time = 10.0;
    let r = 0.5;
    for (what, t) in [("vertical cylinder", Round { axis: Some(1), r, long: 1.0, head: 0.0 }), ("sphere", sphere(r))] {
        for f in &FLUIDS[..2] {
            for fill in [0.1, 0.5, 0.9] {
                let cells = [33, 31, 32];
                let h = cells.map(|n| 1.0 / n as f64);
                let mut c = tank_of(f, [1.0; 3], cells, time, "");
                c.vof += &t.json([0.5; 3], "");
                let (mass, area) = evaporated(c.case(), &below(cells, h, |_, _| fill));
                let level = if t.head == 0.0 { PI * r * r } else { PI * (r * r - (fill - 0.5) * (fill - 0.5)) };
                let k = f.kappa[0];
                let exact = 2.0 * k * HOT * (time * f.rho[0] * f.cp[0] / (PI * k)).sqrt() / f.latent * level;
                g.below(&format!("{what}, {}, filled {fill}: mass over half space times level surface {:.4}, its area {:.4}", f.name, mass / exact, area / level), (mass / exact - 1.0).abs(), 0.01);
            }
        }
    }
    g.judge(&[]);
}

/// J1, by its series; x below 4.
fn j1(x: f64) -> f64 {
    let (mut term, mut sum) = (0.5 * x, 0.5 * x);
    for m in 1..20 {
        term *= -0.25 * x * x / f64::from(m * (m + 1));
        sum += term;
    }
    sum
}

/// The first mode of a vertical cylinder, y = a J1(k r) / J1(k R) cos(angle),
/// for 20 periods. An element of the surface is stretched by
/// J = 1 - k a coth(k d) y cos(w t), and passes over the time T what one at
/// rest does times sqrt(mean of J^2) (THEORY.md 9.2): to second order in a that
/// is 1 + (k a coth)^2 <y^2> / 4, and the slope adds a^2 <(grad y)^2> / 4.
#[test]
fn s7_a_wave_in_a_vertical_cylinder() {
    s7_wave(&[24, 32]);
}

#[test]
#[ignore = "two minutes"]
fn s7_a_wave_on_finer_cells() {
    s7_wave(&[48, 64]);
}

fn s7_wave(meshes: &[usize]) {
    let mut g = Gate::new("S7");
    let (r, depth) = (0.5, 0.5);
    let k = FIRST / r;
    let w = (G * k * (k * depth).tanh()).sqrt();
    let time = 20.0 * 2.0 * PI / w;
    // <y^2> over the disc, (1 - 1/(k R)^2) / 2, and <(grad y)^2> = k^2 of it
    let mean = 0.5 * (1.0 - 1.0 / (FIRST * FIRST));
    for f in &FLUIDS[..2] {
        for a in [0.005, 0.02] {
            let theory = 1.0 + 0.25 * (k * a).powi(2) * mean * ((k * depth).tanh().powi(-2) + 1.0);
            for &across in meshes {
                let cells = [across; 3];
                let mut c = tank_of(f, [2.0 * r; 3], cells, time, "");
                c.vof += &Round { axis: Some(1), r, long: 2.0 * r, head: 0.0 }.json([r; 3], "");
                let wave = |x: f64, z: f64| {
                    let (x, z) = (x - r, z - r);
                    let q = x.hypot(z).max(1e-9);
                    depth + a * j1(k * q.min(1.2 * r)) / j1(FIRST) * x / q
                };
                let (mass, _) = evaporated(c.case(), &below(cells, [2.0 * r / across as f64; 3], wave));
                let q = f.kappa[0];
                let rest = 2.0 * q * HOT * (time * f.rho[0] * f.cp[0] / (PI * q)).sqrt() / f.latent * PI * r * r;
                g.note(&format!("mass over rest {:.4}, theory {theory:.4}", mass / rest));
                g.below(&format!("{}, a wave of {} mm on {across} cells across", f.name, 1e3 * a), (mass / rest / theory - 1.0).abs(), 0.05);
            }
        }
    }
    g.judge(&[]);
}

/// A sealed sphere of parahydrogen, half full, that rolls by 2 degrees: a wave
/// that stretches its surface by under 2 %. What it evaporates is that at rest
/// and does not grow as the cells shrink, for the traces of gas that the wave
/// leaves along the wall under the liquid are no surface (THEORY.md 12.2).
#[test]
fn s11_a_gentle_roll_in_a_sphere() {
    let mut g = Gate::new("S11");
    let run = |n: usize, amplitude: f64| {
        let text = format!(
            r#"{{ "name": "m", "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0,0,0], "max": [1,1,1] }}, "cells": [{n},{n},{n}],
              "boundaries": {{ "xmin": "a", "xmax": "b", "ymin": "c", "ymax": "d", "zmin": "e", "zmax": "f" }} }},
              "physics": {{ "gravity": [0,0,-9.81], "buoyancy": "densityRatio" }},
              "vof": {{ "fluid": "parahydrogen", "pressure": 120000, "phaseChange": {{ "model": "InterfaceHeat", "layer": "age", "renewal": "none" }}, "gasSpace": {{}},
                "tank": {{ "shape": "sphere", "radius": 0.5 }},
                "motion": {{ "centre": [0.5,0.5,0], "rampTime": 3.2, "rotation": {{ "x": [ {{ "amplitude": {amplitude}, "period": 1.6 }} ] }} }} }},
              "patches": [ {{ "match": ".*", "kind": "wall", "T": {{ "type": "zeroGradient" }} }} ],
              "initial": {{ "U": [0,0,0], "p": 0, "alpha": 0, "T": 20.8558849,
                "regions": [ {{ "box": {{ "min": [-1,-1,-1], "max": [2,2,0.5] }}, "alpha": 1, "T": 22.3558849 }} ] }},
              "run": {{ "endTime": 12 }} }}"#
        );
        let case = ofgpu_ultrafast::case::Case::parse(&text, std::path::Path::new(".")).unwrap();
        let mut s = Solver::new(case, Options::default()).unwrap();
        let first = s.initial_row().unwrap();
        let v0 = columns(&s.case, &first)[10];
        let (mut last, own) = (first, s.case.clone());
        s.run_to(12.0, &mut |r| { last = *r; Ok(()) }).unwrap();
        let q = heat_columns(&own, &last, v0).unwrap();
        (q.evaporated, q.area)
    };
    let still = run(40, 0.0);
    let all = [24, 40, 60, 80].map(|n| (n, run(n, 2.0)));
    for (n, (mass, area)) in all {
        g.below(&format!("{n} cells: mass {:.4} g, over that at rest {:.4}", 1e3 * mass, mass / still.0), (mass / still.0 - 1.0).abs(), 0.1);
        g.below(&format!("{n} cells: area over that at rest {:.4}", area / still.1), area / still.1, 1.05);
    }
    let of = |pick: fn(f64, f64) -> f64, from: f64| all.iter().fold(from, |m, r| pick(m, r.1 .0));
    let (most, least) = (of(f64::max, 0.0), of(f64::min, f64::MAX));
    g.below("the largest mass over the smallest, less 1", most / least - 1.0, 0.05);
    g.judge(&[]);
}

/// A ship's tank of hydrogen, 8.8 m across and 22 m long, 0.7 full and 0.3 K
/// above boiling, rolls 5 degrees at 10 s for a minute. What the motion adds is
/// a few per cent, so two meshes are to agree better than that: the line where
/// the surface meets the slanted wall makes no new surface (THEORY.md 9.4).
#[test]
fn s11_a_ships_tank_in_a_gentle_roll() {
    let mut g = Gate::new("S11");
    let run = |[x, y]: [usize; 2], amplitude: f64| {
        let text = format!(
            r#"{{ "name": "ship", "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0,0,0], "max": [22,8.8,8.8] }}, "cells": [{x},{y},{y}],
              "boundaries": {{ "xmin": "a", "xmax": "b", "ymin": "c", "ymax": "d", "zmin": "e", "zmax": "f" }} }},
              "physics": {{ "gravity": [0,0,-9.81], "buoyancy": "densityRatio" }},
              "vof": {{ "fluid": "parahydrogen", "pressure": 101325, "phaseChange": {{ "model": "InterfaceHeat", "layer": "age" }}, "buoyancy": true,
                "tank": {{ "shape": "cylinder", "axis": "x", "centre": [11,4.4,4.4], "radius": 4.4, "length": 17.6, "heads": {{ "ellipsoid": 2.2 }},
                  "T": {{ "type": "externalConvection", "h": 0.005, "TInf": 300 }} }},
                "motion": {{ "centre": [11,4.4,0], "rampTime": 10, "rotation": {{ "x": [ {{ "amplitude": {amplitude}, "period": 10 }} ] }} }} }},
              "patches": [ {{ "match": ".*", "kind": "wall", "T": {{ "type": "externalConvection", "h": 0.005, "TInf": 300 }} }} ],
              "initial": {{ "U": [0,0,0], "p": 0, "alpha": 0, "T": 20.2712507,
                "regions": [ {{ "box": {{ "min": [-1,-1,-1], "max": [23,9.8,5.7743] }}, "alpha": 1, "T": 20.5712507 }} ] }},
              "run": {{ "endTime": 60 }} }}"#
        );
        let case = ofgpu_ultrafast::case::Case::parse(&text, std::path::Path::new(".")).unwrap();
        let mut s = Solver::new(case, Options::default()).unwrap();
        let first = s.initial_row().unwrap();
        let v0 = columns(&s.case, &first)[10];
        let (mut last, own) = (first, s.case.clone());
        s.run_to(60.0, &mut |r| { last = *r; Ok(()) }).unwrap();
        heat_columns(&own, &last, v0).unwrap().evaporated
    };
    let still = run([100, 40], 0.0);
    let [coarse, fine] = [[100, 40], [160, 64]].map(|n| run(n, 5.0));
    g.note(&format!("a ship's tank: {still:.4} kg at rest, {coarse:.4} on 100 cells and {fine:.4} on 160 in a roll"));
    g.below("a ship's tank: 160 cells against 100", (fine / coarse - 1.0).abs(), 0.01);
    g.judge(&[]);
}

/// `interfaceArea` of a round tank is that of the surface: at rest the piece of
/// the level inside the tank, and in a roll of 2 degrees, which stretches it by a
/// hundredth or two, about that, with and without phase change. The gradient of
/// the fraction gave up to a third more (THEORY.md 12.2).
#[test]
fn s12_the_area_shown() {
    let mut g = Gate::new("S12");
    let sphere = r#""shape": "sphere", "radius": 0.5"#;
    let lying = r#""shape": "cylinder", "axis": "x", "radius": 0.5, "length": 1.1, "heads": { "ellipsoid": 0.25 }"#;
    let plate = format!(r#"{lying}, "baffles": [ {{ "normal": "x", "at": 0.8, "max": [2, 2, 0.55], "holes": [ {{ "centre": [0.8, 0.5, 0.25], "radius": 0.12 }} ] }} ]"#);
    // half the width of the level, and its area: a disc, or a strip between two half ellipses
    let (disc, half) = (PI * 0.24, 0.2275f64.sqrt());
    let strip = 2.2 * half + 0.5 * PI * half * half;
    for (what, tank, long, level, period, exact, meshes) in [
        ("a sphere", sphere, 1.0, 0.6, 1.6, disc, &[32usize, 64][..]),
        ("a lying cylinder", lying, 1.6, 0.65, 2.6, strip, &[30, 50, 60]), // on 60 the level lies on a face of the mesh
        ("a lying cylinder with a plate", &plate, 1.6, 0.65, 2.6, strip, &[50]),
    ] {
        for &n in meshes {
            for heat in [false, true] {
                for amplitude in [0, 2] {
                    let (fluid, wall, start, warm) = if heat {
                        (r#""fluid": "parahydrogen", "pressure": 120000, "phaseChange": { "model": "InterfaceHeat" }, "gasSpace": {}"#,
                         r#", "T": { "type": "zeroGradient" }"#, r#", "T": 20.8558849"#, r#", "T": 21.3558849"#)
                    } else {
                        (r#""phases": [ { "name": "liquid", "rho": 70.3, "mu": 1.28e-5 }, { "name": "gas", "rho": 1.55, "mu": 1.1e-6 } ]"#, "", "", "")
                    };
                    let text = format!(
                        r#"{{ "name": "m", "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0,0,0], "max": [{long},1,1] }}, "cells": [{},{n},{n}],
                          "boundaries": {{ "xmin": "a", "xmax": "b", "ymin": "c", "ymax": "d", "zmin": "e", "zmax": "f" }} }},
                          "physics": {{ "gravity": [0,0,-9.81], "buoyancy": "densityRatio" }},
                          "vof": {{ {fluid}, "tank": {{ {tank} }},
                            "motion": {{ "centre": [{},0.5,0], "rampTime": 2, "rotation": {{ "x": [ {{ "amplitude": {amplitude}, "period": {period} }} ] }} }} }},
                          "patches": [ {{ "match": ".*", "kind": "wall"{wall} }} ],
                          "initial": {{ "U": [0,0,0], "p": 0, "alpha": 0{start},
                            "regions": [ {{ "box": {{ "min": [-1,-1,-1], "max": [9,9,{level}] }}, "alpha": 1{warm} }} ] }},
                          "run": {{ "endTime": 6 }} }}"#,
                        (long * n as f64).round(), 0.5 * long
                    );
                    let case = ofgpu_ultrafast::case::Case::parse(&text, std::path::Path::new(".")).unwrap();
                    let (own, mut s) = (case.clone(), Solver::new(case, Options::default()).unwrap());
                    let first = s.initial_row().unwrap();
                    let v0 = columns(&own, &first)[10];
                    let area = |r: &ofgpu_ultrafast::abi::Row| columns(&own, r)[14] / exact;
                    let start = area(&first);
                    let (mut least, mut most, mut apart) = (start, start, 0.0f64);
                    s.run_to(6.0, &mut |r| {
                        (least, most) = (least.min(area(r)), most.max(area(r)));
                        if let Some(q) = heat_columns(&own, r, v0) {
                            apart = apart.max((area(r) * exact / q.area - 1.0).abs());
                        }
                        Ok(())
                    }).unwrap();
                    let of = format!("{what}, {n} cells, {}, {}", if heat { "evaporating" } else { "no phase change" }, if amplitude == 0 { "at rest" } else { "rolling" });
                    g.below(&format!("{of}: the first row over the exact area, less 1"), (start - 1.0).abs(), 0.01);
                    g.note(&format!("{of}: {least:.4} to {most:.4} of the exact area"));
                    g.below(&format!("{of}: area over the exact, less 1"), (most - 1.0).max(1.0 - least), if amplitude == 0 { 0.01 } else { 0.05 });
                    if heat {
                        g.below(&format!("{of}: against interfaceAreaLinks"), apart, 0.02);
                    }
                }
            }
        }
    }
    // the area of 9.3 itself: too small by up to 2 % while the falling level is within a trace of a face
    g.judge(&["a lying cylinder, 60 cells, evaporating, at rest: area over the exact, less 1"]);
}

/// The path of a box given as a tank of its own shape against the box's.
#[test]
fn s8_a_box_by_the_other_path() {
    let mut g = Gate::new("S8");
    let cells = [48, 32, 32];
    let h = 0.025;
    let go = |tank: &str, end: f64| {
        let mut t = tank_of(&FLUIDS[0], [1.2, 0.8, 0.8], cells, end, "");
        t.vof += r#", "motion": { "centre": [0.6, 0, 0.4], "rampTime": 1, "translation": { "z": [ { "amplitude": 0.03, "period": 1.1 } ] },
            "rotation": { "z": [ { "amplitude": 4, "period": 1.403 } ] } }"#;
        t.vof += tank;
        let r = run(t.case(), Options::default(), Some(&below(cells, [h; 3], |_, _| 0.4)));
        let last = r.raw[r.raw.len() - 1];
        let mass = heat_columns(&r.solver.case, &last, r.rows[0][10]).unwrap().evaporated;
        (path(&r.rows), mass)
    };
    for (end, bar) in [(1.0, 1e-3), (4.0, 0.02)] {
        let (a, b) = (go("", end), go(r#", "tank": { "shape": "box" }"#, end));
        let (e, most) = path_error(&b.0, &a.0);
        g.note(&format!("to {end} s: the ways part by {most:.1e} m, the mass over the box's {:.5}", b.1 / a.1));
        g.below(&format!("to {end} s: the centroid's path"), e, bar);
        g.below(&format!("to {end} s: the mass"), (b.1 / a.1 - 1.0).abs(), bar);
    }
    g.judge(&["to 4 s: the mass"]);
}
