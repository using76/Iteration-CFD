// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gates of a tank with walls all round, whose pressure is known but for a
//! constant (THEORY.md 5.5): P1, tanks of every shape at rest; P2, tanks that
//! move. Tanks with an open top go along.

mod common;

use common::*;
use ofgpu_ultrafast::solver::{Options, Solver};

/// Numbers in [0, 1), the same in every run (a linear congruence).
struct Dice(u64);
impl Dice {
    fn throw(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f64 / (1u64 << 24) as f64
    }
    /// Between a and b, evenly in the logarithm.
    fn between(&mut self, a: f64, b: f64) -> f64 {
        a * (b / a).powf(self.throw())
    }
}

/// The worst of a class of tanks.
#[derive(Default)]
struct Class {
    tanks: usize,
    fastest: f64,
}

/// `count` tanks at rest for 200 steps, no more than `most` cells each. The
/// first four are of the kind that diverged at rest (THEORY.md 5.5).
fn p1(count: usize, most: usize, dice: u64) {
    let mut g = Gate::new("P1");
    let mut d = Dice(dice);
    let (mut short, mut left, mut open_ones, mut hot_ones) = (0, 0.0f64, 0, 0);
    let mut classes: [Class; 2] = Default::default();
    for m in 0..count {
        let old = m < 4;
        let (open, two_d) = (!old && m % 4 == 3, if old { m == 3 } else { m % 5 == 4 });
        let (hot, tilt) = (!old && m % 3 == 2, if old { 0.0 } else { [0.0f64, 10.0, 30.0][m / 2 % 3] });
        let mut n = loop {
            let mut n = [0; 3].map(|_| d.between(16.0, 201.0) as usize);
            if two_d {
                n[2] = 1;
            }
            let sides = &n[..if two_d { 2 } else { 3 }];
            if sides.iter().max().unwrap() <= &(8 * sides.iter().min().unwrap()) && n.iter().product::<usize>() <= most {
                break n;
            }
        };
        let (mut h, mut rho) = (d.between(5e-4, 0.2), [d.between(70.0, 1200.0), d.between(1.2, 45.0)]);
        let mut fill = 0.05 + 0.9 * d.throw();
        if old {
            (n, h) = ([[24, 77, 24], [48, 154, 48], [16, 154, 16], [48, 154, 1]][m], 3.377e-3);
            (rho, fill) = ([1141.0, 4.45], 0.692);
        }
        let size = n.map(|n| n as f64 * h);
        let slope = tilt.to_radians().tan();
        let (rise, mut level) = (0.5 * slope * size[0], fill * size[1]);
        // Over the edge of an open side nothing stays at rest.
        if open {
            level = level.min(size[1] - 2.0 * h - rise);
        }
        // Are all 27 cells round every cell of the surface inside?
        let clear = level - rise >= 2.0 * h && level + rise <= size[1] - 2.0 * h;
        if open && !clear {
            continue;
        }
        let mut t = Tank {
            size, cells: n, open, two_d, rho, mu: [1.6e-4, 5.4e-6], gravity: [slope * G, -G, 0.0],
            end: 200.0 * (h / std::f64::consts::PI / G).sqrt(), ..Tank::default()
        };
        if hot {
            t.vof = r#", "phaseChange": { "model": "InterfaceHeat", "TSat": 77.355, "latentHeat": 1.992e5 }"#.into();
            t.phase = [r#", "cp": 2041, "kappa": 0.146"#.into(), r#", "cp": 1124, "kappa": 0.0075"#.into()];
            t.t = Some(77.355);
        }
        let a = below(n, [h; 3], |x, _| level + slope * (x - 0.5 * size[0]));
        let end = t.end;
        let mut run = Solver::new(t.case(), Options::default()).expect("the solver starts");
        run.set_fractions(&a).unwrap();
        if hot {
            run.set_superheats([&vec![2.0; a.len()], &vec![0.0; a.len()]]).unwrap();
        }
        let mut u = 0.0f64;
        let done = run.run_to(end, &mut |r| {
            u = u.max(r.v[18]);
            left = left.max(r.v[17]);
            Ok(())
        });
        let u = if done.is_err() { f64::INFINITY } else { u / (G * size[1]).sqrt() };
        let c = &mut classes[usize::from(!clear)];
        (c.tanks, c.fastest) = (c.tanks + 1, c.fastest.max(u));
        (open_ones, hot_ones) = (open_ones + usize::from(open), hot_ones + usize::from(hot));
        short += run.totals.unconverged;
        if u > 1e-3 || run.totals.unconverged > 0 {
            g.note(&format!(
                "tank {m}: {n:?} cells of {:.2} mm, level {:.2} cells, rho {:.1}/{:.2}, {tilt} degrees{}{}{}: {u:.1e}, {} steps short",
                1e3 * h, level / h, rho[0], rho[1], if open { ", open" } else { "" }, if hot { ", phase change" } else { "" },
                if clear { "" } else { ", at the floor or top" }, run.totals.unconverged
            ));
        }
    }
    let [clear, edge] = classes;
    g.note(&format!(
        "{} tanks at rest, {open_ones} of them open and {hot_ones} with phase change; dt div u at most {left:.1e}",
        clear.tanks + edge.tanks
    ));
    g.below("steps short of the tolerance", f64::from(short), 0.0);
    g.below(&format!("{} tanks: largest speed / sqrt(g H)", clear.tanks), clear.fastest, 1e-3);
    // The normal beside a floor that the surface meets at a slant: THEORY.md 10.
    let what = format!("{} more, whose surface meets the floor or the top: largest speed / sqrt(g H)", edge.tanks);
    g.below(&what, edge.fastest, 1e-3);
    assert!(edge.fastest < 1.0, "no longer a ripple");
    g.judge(&[&what]);
}

#[test]
fn p1_tanks_of_every_shape_stay_at_rest() {
    p1(44, 200_000, 1);
}

#[test]
#[ignore = "recorded run: 240 tanks of up to 4 million cells"]
fn p1_many_more() {
    p1(240, 4_000_000, 2);
}

/// Sealed tanks pushed at the first mode's period: two tall cylinders' boxes of
/// liquid oxygen and nitrogen, a cube of hydrogen, and the tank of K1 that
/// breaks its surface.
#[test]
fn p2_a_sealed_tank_that_moves() {
    let mut g = Gate::new("P2");
    let sway = |x: f64, z: f64, a: f64, p: f64| {
        format!(r#", "motion": {{ "centre": [{x}, 0, {z}], "rampTime": {p}, "translation": {{ "x": [ {{ "amplitude": {a}, "period": {p} }} ] }} }}"#)
    };
    let k1 = r#", "motion": { "centre": [0.6, 0, 0.4], "rampTime": 1, "translation": { "z": [ { "amplitude": 0.03, "period": 1.1 } ] },
        "rotation": { "z": [ { "amplitude": 4, "period": 1.403 } ] } }"#;
    let tank = |width: f64, n: [usize; 3], rho, mu, end, vof| {
        let h = width / n[0] as f64;
        Tank { size: n.map(|n| n as f64 * h), cells: n, two_d: false, rho, mu, end, vof, ..Tank::default() }
    };
    let ln2 = ([806.1, 4.612], [1.6e-4, 5.4e-6]);
    for (what, t, level) in [
        ("oxygen, 24 x 77 x 24", tank(0.1621, [24, 77, 24], [1141.0, 4.45], [1.86e-4, 6.5e-6], 12.0, sway(0.08105, 0.08105, 0.003, 1.0 / 2.1)), 0.36),
        ("nitrogen, 24 x 37 x 24", tank(0.2474, [24, 37, 24], ln2.0, ln2.1, 14.4, sway(0.1237, 0.1237, 0.0119, 0.7222)), 0.29),
        ("hydrogen, 48 x 48 x 48", tank(1.18, [48; 3], [70.8, 1.338], [1.33e-5, 1.1e-6], 24.0, sway(0.59, 0.59, 0.0381, 1.351_351)), 0.6),
        ("nitrogen that breaks, 48 x 32 x 32", tank(1.2, [48, 32, 32], ln2.0, ln2.1, 8.0, k1.into()), 0.4),
    ] {
        let a = below(t.cells, t.case().spacing(), |_, _| level);
        let r = run(t.case(), Options::default(), Some(&a));
        let left = r.raw.iter().fold(0.0f64, |m, r| m.max(r.v[17]));
        g.note(&format!("{what}: {} steps, dt div u at most {left:.1e}, speed at most {:.2} m/s", r.raw.len() - 1, r.fastest()));
        g.below(&format!("{what}: steps short of the tolerance"), f64::from(r.solver.totals.unconverged), 0.0);
        g.below(&format!("{what}: change of the volume"), r.drift(), 1e-5);
    }
    g.judge(&[]);
}
