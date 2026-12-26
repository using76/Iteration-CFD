// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gates of the loads on the tank (THEORY.md 18): L1, at rest the weight and
//! the hydrostatic pressure; L2, a tank that stands aslant and one that speeds up
//! steadily; L3, force and moment of a small sway against linear theory; L4, the
//! force against the momentum in violent tanks; L5, SPHERIC's benchmark 10, whose data are not here;
//! L6, the graph, and that the loads change nothing; L9, no moment about the
//! centre of a sphere; and what is refused.

mod common;

use std::f64::consts::PI;
use std::path::Path;

use common::{below, tank_of, Gate, Tank, FLUIDS, G};
use ofgpu_ultrafast::case::Case;
use ofgpu_ultrafast::loads::{balance, peaks, Reader, Row};
use ofgpu_ultrafast::solver::{Options, Solver};

/// Every step's loads, and the bits of its row of the history.
fn go(case: Case, o: Options, alpha: Option<&[f32]>) -> (Vec<Row>, Vec<[u64; 65]>, Solver) {
    let end = case.end_time;
    let mut s = Solver::new(case, o).expect("the solver starts");
    if let Some(a) = alpha {
        s.set_fractions(a).expect("the fractions");
    }
    let (case, map, mid) = (s.case.clone(), s.loads.clone(), s.g.mid);
    let (mut reader, mut out, mut bits) = (Reader::new(&case), Vec::new(), Vec::new());
    s.run_with(end, &mut |r, v| {
        if let Some(m) = &map {
            out.push(reader.row(&case, m, mid, v));
        }
        bits.push(r.v.map(f64::to_bits));
        Ok(())
    })
    .expect("the run");
    (out, bits, s)
}

fn off(a: &[f64], b: [f64; 3]) -> f64 {
    let size = |v: [f64; 3]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
    size([a[0] - b[0], a[1] - b[1], a[2] - b[2]]) / size(b)
}

/// Mass of liquid and gas, kg, and their centre, by the cells.
fn mass(s: &Solver) -> (f64, [f64; 3]) {
    let (a, h, n) = (s.liquid().unwrap(), s.case.spacing(), s.case.cells);
    let cap = if s.case.tank.is_some() { s.field(s.g.cap).unwrap() } else { vec![1.0; a.len()] };
    let (mut m, mut x) = (0.0, [0.0; 3]);
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let c = s.index(i, j, k);
                let q = s.case.rho[0] * a[c] + s.case.rho[1] * (f64::from(cap[c]) - a[c]);
                m += q;
                for (d, i) in [i, j, k].into_iter().enumerate() {
                    x[d] += q * (s.case.min[d] + (i as f64 + 0.5) * h[d]);
                }
            }
        }
    }
    (m * h.iter().product::<f64>(), x.map(|v| v / m))
}

const LYING: &str = r#", "tank": { "shape": "cylinder", "axis": "x", "centre": [0.5, 0.25, 0.25], "radius": 0.25, "length": 0.6, "heads": { "ellipsoid": 0.2 }"#;

#[test]
fn l1_at_rest() {
    let mut g = Gate::new("L1");
    let points = |y: f64| format!(r#", "loads": {{ "about": [0.1, 0.2, 0.3] }}, "pressurePoints": [ {{ "name": "side", "position": [0, {y}, 0.23] }}, {{ "name": "floor", "position": [0.31, 0, 0.2] }} ]"#);
    let round = |more: &str| format!(r#"{LYING}{more} }}, "loads": {{ "about": [0.1, 0.2, 0.3] }}, "pressurePoints": [ {{ "name": "low", "position": [0.5, 0, 0.25] }} ]"#);
    let plate = r#", "baffles": [ { "normal": "x", "at": 0.5, "max": [1, 0.15, 1] } ]"#;
    // the level on a face of the cells, and inside a cell
    for (what, size, cells, vof, open, level) in [
        ("a box", [1.0, 0.5, 0.5], [40, 20, 20], points(0.07), false, 0.3),
        ("a box, the level in a cell", [1.0, 0.5, 0.5], [40, 20, 20], points(0.07), false, 0.31),
        ("a box with an open top", [1.0, 0.5, 0.5], [40, 20, 20], points(0.07), true, 0.31),
        ("a lying cylinder with round heads", [1.0, 0.5, 0.5], [40, 20, 20], round(""), false, 0.21),
        ("the same with a plate", [1.0, 0.5, 0.5], [40, 20, 20], round(plate), false, 0.21),
    ] {
        let f = &FLUIDS[0];
        let regions = format!(r#"{{ "box": {{ "min": [-1,-1,-1], "max": [9,{level},9] }}, "alpha": 1 }}"#);
        let (rows, _, s) = go(Tank { size, cells, open, two_d: false, rho: f.rho, mu: f.mu, end: 0.3, vof, regions, ..Tank::default() }.case(), Options::default(), None);
        let (m, x) = mass(&s);
        let weight = [0.0, -m * G, 0.0];
        let about = [0.1, 0.2, 0.3];
        let turn = [m * G * (x[2] - about[2]), 0.0, -m * G * (x[0] - about[0])]; // r x f
        let worst = |f: &dyn Fn(&Row) -> f64| rows.iter().map(f).fold(0.0, f64::max);
        g.below(&format!("{what}: force against the weight"), worst(&|r| off(&r.all, weight)), 1e-6);
        g.below(&format!("{what}: moment"), worst(&|r| off(&r.all[3..], turn)), 1e-6);
        g.below(&format!("{what}: force of friction over the weight"), worst(&|r| r.all[6..9].iter().fold(0.0f64, |m, v| m.max(v.abs())) / (m * G)), 1e-6);
        g.note(&format!("{what}: by the first, the middle and the last row {}; against the balance {:.2e}", [0, rows.len() / 2, rows.len() - 1].map(|i| format!("{:.2e}", off(&rows[i].all, weight))).join(" "), worst(&|r| off(&r.all, r.balance))));
        // Against the mean of the whole gas cells, or the opening's: how far those are above the surface.
        let h = 0.025f64;
        let first = (level / h - 1e-9).ceil() * h;
        let gas = if open { size[1] - level } else { 0.5 * (first + size[1]) - level };
        if what.starts_with("a box") {
            for (p, y) in [(0, 0.07), (1, 0.0)] {
                let exact = G * (f.rho[0] * (level - y) + f.rho[1] * gas);
                g.below(&format!("{what}: pressure at y = {y}"), worst(&|r| (r.points[p] / exact - 1.0).abs()), 1e-5);
            }
        } else {
            // the gas's mean place is not a box's; 1e-3 of the pressure at most
            g.below(&format!("{what}: pressure at the lowest point, less the liquid's"), worst(&|r| (r.points[0] / (G * f.rho[0] * level) - 1.0).abs()), 5e-3);
        }
        if s.case.tank.as_ref().is_some_and(|t| !t.plates.is_empty()) {
            g.below(&format!("{what}: force on the plate over the weight"), worst(&|r| r.each[1][..3].iter().fold(0.0f64, |m, v| m.max(v.abs())) / (m * G)), 1e-6);
        }
    }
    // The loads follow the balance to 1e-7; what is left is the resting liquid's
    // own motion in f32, 1e-6 of g at first and no more after 20 s.
    g.judge(&["a lying cylinder with round heads: force against the weight", "a lying cylinder with round heads: moment", "the same with a plate: force against the weight", "the same with a plate: moment"]);
}

fn table(name: &str, row: impl Fn(f64) -> [f64; 6]) -> String {
    let p = std::env::temp_dir().join(format!("ofgpu_loads_{}_{name}.csv", std::process::id()));
    let text: String = (-20..=120)
        .map(|i| {
            let t = 0.02 * f64::from(i);
            format!("{t} {}\n", row(t).map(|v| format!("{v:.15e}")).join(" "))
        })
        .collect();
    std::fs::write(&p, text).unwrap();
    p.display().to_string().replace('\\', "/")
}

#[test]
fn l2_steady_tilt_and_acceleration() {
    let mut g = Gate::new("L2");
    let more = r#", "loads": {}, "pressurePoints": [ { "name": "foot", "position": [0, 0.1, 0] } ]"#;
    let a = 2.0;
    let tilt = 15f64.to_radians();
    for (what, motion, slope, pull) in [
        ("aslant", table("tilt", |_| [0.0, 0.0, 0.0, 0.0, 0.0, 15.0]), -tilt.tan(), [-G * tilt.sin(), -G * tilt.cos(), 0.0]),
        ("speeding up", table("speed", |t| [0.5 * a * t * t, 0.0, 0.0, 0.0, 0.0, 0.0]), -a / G, [-a, -G, 0.0]),
    ] {
        let vof = format!(r#", "motion": {{ "centre": [0.5, 0, 0], "table": "{motion}" }}{more}"#);
        let level = |x: f64| 0.4 + slope * (x - 0.5);
        let alpha = below([50, 40, 1], [0.02; 3], |x, _| level(x));
        let (rows, _, s) = go(Tank { vof, end: 1.0, ..Tank::default() }.case(), Options::default(), Some(&alpha));
        std::fs::remove_file(&motion).ok();
        let (m, _) = mass(&s);
        let force = pull.map(|v| v * m);
        g.below(&format!("{what}: force"), rows.iter().map(|r| off(&r.all, force)).fold(0.0, f64::max), 1e-4);
        let ground = if what == "aslant" { [0.0, -m * G, 0.0] } else { force };
        g.below(&format!("{what}: force in the ground's axes"), rows.iter().map(|r| off(&r.inertial, ground)).fold(0.0, f64::max), 1e-4);
        // the gas adds what its own depth weighs
        let exact = 998.2 * -pull[1] * (level(0.0) - 0.1);
        g.below(&format!("{what}: pressure at a point of the wall"), rows.iter().map(|r| (r.points[0] / exact - 1.0).abs()).fold(0.0, f64::max), 5e-3);
    }
    g.judge(&[]);
}

/// The force and the moment `(Fx, Mz)` of a small sway `x = r(t) A sin(w t)` on
/// a tank of two layers, by linear theory, from rest, a time after the other.
/// The surface is the sum of b cos(k x), k = n pi/L with n odd, and the place in
/// the tank x - L/2 the sum of c cos(k x), c = -4/(L k^2). The potential in the
/// liquid is a cos(k x) cosh(k y)/cosh(k h), in the gas the same down from the
/// roof; b' = a1 k tanh(k h) = -a2 k tanh(k (H - h)), and one pressure at the surface
/// gives b'' (rho1 coth(k h) + rho2 coth(k (H - h))) = -k (rho1 - rho2) (g b + c x'').
/// p = -rho (a' cos(k x) f(y) + x'' (x - L/2)) on the sides, the floor and the roof,
/// the moment about `at`, less that at rest.
fn sway(times: &[f64], (size, depth, rho): ([f64; 3], f64, [f64; 2]), (amp, w, ramp): (f64, f64, f64), at: [f64; 2]) -> Vec<[f64; 2]> {
    let ground = |t: f64| {
        let (y, dy, ddy) = ((w * t).sin(), w * (w * t).cos(), -w * w * (w * t).sin());
        if t >= ramp {
            return amp * ddy;
        }
        let s = t / ramp;
        let (r, dr, ddr) = (s.powi(3) * (10.0 + s * (6.0 * s - 15.0)), 30.0 * (s * (1.0 - s)).powi(2) / ramp, 60.0 * s * (1.0 - s) * (1.0 - 2.0 * s) / (ramp * ramp));
        amp * (ddr * y + 2.0 * dr * dy + r * ddy)
    };
    let (long, high, over) = (size[0], size[1], size[1] - depth);
    let ks: Vec<f64> = (0..20).map(|n| f64::from(2 * n + 1) * PI / long).collect();
    let pull: Vec<[f64; 2]> = ks.iter().map(|k| [k * (rho[0] - rho[1]) / (rho[0] / (k * depth).tanh() + rho[1] / (k * over).tanh()), -4.0 / (long * k * k)]).collect();
    let mut b = vec![[0.0f64; 2]; ks.len()];
    let (mut t, dt) = (0.0f64, 2e-4f64);
    let speeds = |t: f64, b: &[[f64; 2]]| -> Vec<[f64; 2]> { b.iter().zip(&pull).map(|(b, [q, c])| [b[1], -q * (G * b[0] + c * ground(t))]).collect() };
    let loads = |t: f64, b: &[[f64; 2]]| {
        let a = ground(t);
        // the push along x of the two sides, that times y, the floor's and the roof's moment
        let mut push = -a * long * (rho[0] * depth + rho[1] * over);
        let mut lever = -a * long * (rho[0] * depth * depth + rho[1] * (high * high - depth * depth)) / 2.0;
        let mut ends = a * long.powi(3) / 12.0 * (rho[0] - rho[1]);
        for (k, v) in ks.iter().zip(speeds(t, b)) {
            let part = |d: f64| ((k * d).tanh() / k, d * (k * d).tanh() / k - (1.0 - 1.0 / (k * d).cosh()) / (k * k));
            let (low, up) = (part(depth), part(over));
            let (a1, a2) = (rho[0] * v[1] / (k * (k * depth).tanh()), -rho[1] * v[1] / (k * (k * over).tanh()));
            push += 2.0 * (a1 * low.0 + a2 * up.0);
            lever += 2.0 * (a1 * low.1 + a2 * (high * up.0 - up.1));
            ends -= 2.0 / (k * k) * (a1 / (k * depth).cosh() - a2 / (k * over).cosh());
        }
        [size[2] * push, size[2] * (ends - (lever - at[1] * push))]
    };
    let mut out = Vec::new();
    for to in times {
        while t < *to {
            let dt = dt.min(to - t).max(1e-12);
            let add = |v: &[[f64; 2]], k: &[[f64; 2]], f: f64| -> Vec<[f64; 2]> { v.iter().zip(k).map(|(v, k)| [v[0] + f * k[0], v[1] + f * k[1]]).collect() };
            let k1 = speeds(t, &b);
            let k2 = speeds(t + 0.5 * dt, &add(&b, &k1, 0.5 * dt));
            let k3 = speeds(t + 0.5 * dt, &add(&b, &k2, 0.5 * dt));
            let k4 = speeds(t + dt, &add(&b, &k3, dt));
            for (f, k) in [(1.0, &k1), (2.0, &k2), (2.0, &k3), (1.0, &k4)] {
                b = add(&b, k, f * dt / 6.0);
            }
            t += dt;
        }
        out.push(loads(t, &b));
    }
    out
}

#[test]
fn l3_a_small_sway() {
    let mut g = Gate::new("L3");
    let (size, depth, amp, at, rho) = ([1.0, 0.8, 0.02], 0.4, 0.002, [0.3, 0.1], [998.2, 1.2]);
    let first = (G * PI * (PI * depth).tanh()).sqrt();
    for (what, ratio) in [("0.6 of the first frequency", 0.6), ("1.2 of it", 1.2), ("1.4 of it", 1.4)] {
        for n in [50usize, 100] {
            let w = ratio * first;
            let period = 2.0 * PI / w;
            let h = 1.0 / n as f64;
            let vof = format!(r#", "motion": {{ "rampTime": {}, "translation": {{ "x": [ {{ "amplitude": {amp}, "period": {period} }} ] }} }}, "loads": {{ "about": [{}, {}, 0.01] }}"#, 2.0 * period, at[0], at[1]);
            let regions = format!(r#"{{ "box": {{ "min": [-1,-1,-1], "max": [9,{depth},9] }}, "alpha": 1 }}"#);
            let case = Tank { size, cells: [n, n * 4 / 5, 1], rho, mu: [1e-6, 1e-8], end: 8.0 * period, vof, regions, ..Tank::default() }.case();
            let (rows, _, _) = go(case, Options { max_dt: 0.25 * h.sqrt() * 0.2, ..Options::default() }, None);
            let times: Vec<f64> = rows.iter().map(|r| r.t).collect();
            let by = |rho: [f64; 2]| sway(&times, (size, depth, rho), (amp, w, 2.0 * period), at);
            let (exact, alone) = (by(rho), by([rho[0], 0.0]));
            // the last five periods: by the sine and the cosine of the sway
            let part = |f: &dyn Fn(usize) -> f64| {
                let (mut s, mut c) = (0.0, 0.0);
                for (i, r) in rows.iter().enumerate().filter(|(_, r)| r.t >= 3.0 * period) {
                    s += r.dt * f(i) * (w * r.t).sin();
                    c += r.dt * f(i) * (w * r.t).cos();
                }
                (s.hypot(c), c.atan2(s))
            };
            // the force, then the moment about a point off the middle, less that at rest (L3m)
            for (q, load) in ["force", "moment"].into_iter().enumerate() {
                let slot = [0, 5][q];
                let own = part(&|i| rows[i].all[slot] - if q == 1 { rows[0].all[slot] } else { 0.0 });
                let (theirs, liquid) = (part(&|i| exact[i][q]), part(&|i| alone[i][q]));
                g.below(&format!("{what}, {n} cells: size of the {load}"), (own.0 / theirs.0 - 1.0).abs(), 0.05);
                g.below(&format!("{what}, {n} cells: phase of the {load}, rad"), (own.1 - theirs.1).sin().abs(), 0.05);
                g.note(&format!("{what}, {n} cells: {load} over the theory's {:.4}, over that of the liquid alone {:.4}", own.0 / theirs.0, own.0 / liquid.0));
            }
        }
    }
    // At 1.4 the waves' push and the ground's all but cancel, so that a theory of
    // the liquid alone is 9 % off there by the gas it leaves out.
    g.judge(&[]);
}

/// Every normal of a sphere goes through its centre, and every normal of a
/// cylinder's side through its axis: the pressure has no moment about them.
#[test]
fn l9_no_moment_about_the_centre() {
    let mut g = Gate::new("L9");
    let regions = r#"{ "box": { "min": [-1,-1,-1], "max": [9,0.22,9] }, "alpha": 1 }"#.to_string();
    let n = 24;
    for (what, size, cells, tank, middle, axes) in [
        ("a sphere", [0.5; 3], [n; 3], r#""shape": "sphere""#, 0.25, 0..3),
        ("a lying cylinder, about its axis", [1.0, 0.5, 0.5], [2 * n, n, n], r#""shape": "cylinder", "axis": "x", "length": 1"#, 0.5, 0..1),
    ] {
        let c = format!("[{middle}, 0.25, 0.25]");
        let vof = format!(
            r#", "tank": {{ {tank}, "centre": {c}, "radius": 0.25 }}, "loads": {{ "about": {c} }}, "motion": {{ "centre": {c}, "rampTime": 0.5,
              "rotation": {{ "z": [ {{ "amplitude": 8, "period": 1 }} ], "x": [ {{ "amplitude": 10, "period": 0.9 }} ] }},
              "translation": {{ "x": [ {{ "amplitude": -0.05, "period": 1 }} ], "z": [ {{ "amplitude": 0.03, "period": 0.9 }} ] }} }}"#
        );
        let (rows, _, _) = go(Tank { size, cells, two_d: false, end: 3.0, vof, regions: regions.clone(), ..Tank::default() }.case(), Options::default(), None);
        let mean = |f: &dyn Fn(&Row) -> f64| rows.iter().map(|r| r.dt * f(r)).sum::<f64>() / rows.iter().map(|r| r.dt).sum::<f64>();
        let force = mean(&|r| (r.all[0].powi(2) + r.all[1].powi(2) + r.all[2].powi(2)).sqrt());
        let worst = axes.map(|d| mean(&|r| (r.all[3 + d] - r.all[9 + d]).powi(2)).sqrt()).fold(0.0, f64::max);
        g.below(&format!("{what}: the pressure's moment, rms, over the mean force and the radius"), worst / (force * 0.25), 2e-3);
    }
    g.judge(&[]);
}

const ROLL: &str = r#", "motion": { "centre": [0.5, 0, 0.2], "rampTime": 0.5, "rotation": { "z": [ { "amplitude": 8, "period": 1.4 } ] }, "translation": { "x": [ { "amplitude": -0.05, "period": 1.4 } ] } }"#;

#[test]
fn l4_the_force_against_the_momentum() {
    let mut g = Gate::new("L4");
    let regions = r#"{ "box": { "min": [-1,-1,-1], "max": [9,0.24,9] }, "alpha": 1 }"#.to_string();
    let round = r#", "tank": { "shape": "cylinder", "axis": "x", "centre": [0.5, 0.25, 0.25], "radius": 0.25, "length": 0.5, "heads": "hemisphere" }"#;
    let plate = r#", "tank": { "shape": "box", "baffles": [ { "normal": "x", "at": 0.5, "max": [1, 0.2, 1] } ] }"#;
    for (what, size, cells, tank) in [("a box", [1.0, 0.6, 0.4], [48, 28, 20], ""), ("a round tank", [1.0, 0.5, 0.5], [48, 24, 24], round), ("a box with a plate", [1.0, 0.6, 0.4], [48, 28, 20], plate)] {
        let vof = format!(r#"{ROLL}{tank}, "loads": {{}}"#);
        let (rows, _, s) = go(Tank { size, cells, two_d: false, end: 5.0, vof, regions: regions.clone(), ..Tank::default() }.case(), Options::default(), None);
        let v = s.liquid().unwrap().iter().sum::<f64>() * s.case.spacing().iter().product::<f64>();
        let b = balance(&rows.iter().map(|r| (r.t, r.kick, [r.all[0], r.all[1], r.all[2]], r.balance)).collect::<Vec<_>>(), 2.0 * PI / s.case.still(v).0);
        g.note(&format!("{what}: {} steps, window {:.3} s, over the run {:.2e}", rows.len(), b.window, b.all));
        g.below(&format!("{what}: worst window"), b.worst.value, 0.01);
    }
    g.judge(&[]);
}

/// SPHERIC benchmark 10, lateral impact of water. The archive is open to all at
/// spheric-sph.org/tests/test-10 and states no licence, so it is not here:
/// UF_SPHERIC10 names the folder it was unpacked in.
#[test]
#[ignore = "needs the benchmark's data"]
fn l5_a_measured_impact() {
    let mut g = Gate::new("L5");
    let Ok(dir) = std::env::var("UF_SPHERIC10") else { return g.note("UF_SPHERIC10 is not set") };
    let read = |n: &str| -> Vec<Vec<f64>> {
        let text = std::fs::read(Path::new(&dir).join(n)).unwrap();
        String::from_utf8_lossy(&text).lines().map(|l| l.split_whitespace().filter_map(|w| w.parse().ok()).collect::<Vec<f64>>()).filter(|v| v.len() >= 4).collect()
    };
    let measured = read("data_files/lateral_water_1x.txt");
    let runs = read("Repeatability_Files/Water_4first_peak_lateral_impact_tto_0_85_H93_B1X.txt");
    let roll = std::env::temp_dir().join(format!("ofgpu_loads_{}_roll.csv", std::process::id()));
    let mut text = "-0.005 0 0 0 0 0 0\n".to_string();
    measured.iter().step_by(100).for_each(|v| text += &format!("{:.6} 0 0 0 0 0 {:.8}\n", v[0], v[2]));
    std::fs::write(&roll, text).unwrap();
    let period = 1.6295;
    let window = |m: usize| (1.8 + m as f64 * period, 1.8 + (m as f64 + 0.9) * period);
    let push = |s: &mut dyn Iterator<Item = (f64, f64, f64)>| s.filter(|s| s.0 > 2.3 && s.0 < 2.6).map(|s| s.1 * s.2).sum::<f64>();
    let theirs = push(&mut measured.iter().map(|v| (v[0], 5e-5, 100.0 * v[1])));
    for n in [48usize, 96, 192] {
        let mut peak = vec![Vec::new(); 4];
        let mut pushes = Vec::new();
        for co in [2.0, 1.5, 1.0, 0.75, 0.5] {
            let text = format!(
                r#"{{ "name": "impact", "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [-0.45,0,0], "max": [0.45,0.508,0.062] }}, "cells": [{n},{},1],
                  "boundaries": {{ "xmin": "left", "xmax": "right", "ymin": "floor", "ymax": "top", "zmin": "z0", "zmax": "z1" }} }},
                "physics": {{ "gravity": [0,-9.81,0], "buoyancy": "densityRatio" }},
                "vof": {{ "phases": [ {{ "name": "water", "rho": 998, "mu": 8.94e-4 }}, {{ "name": "air", "rho": 1.2, "mu": 1.8e-5 }} ], "sigma": 0,
                  "motion": {{ "centre": [0,0,0], "table": "{}" }}, "pressurePoints": [ {{ "name": "sensor1", "position": [-0.45,0.093,0] }} ] }},
                "patches": [ {{ "match": "z.", "kind": "empty" }}, {{ "match": ".*", "kind": "wall" }} ],
                "initial": {{ "U": [0,0,0], "p": 0, "alpha": 0, "regions": [ {{ "box": {{ "min": [-9,-9,-9], "max": [9,0.093,9] }}, "alpha": 1 }} ] }}, "run": {{ "endTime": 8.1 }} }}"#,
                (n as f64 * 508.0 / 900.0).round(), roll.display().to_string().replace('\\', "/")
            );
            let (rows, _, _) = go(Case::parse(&text, Path::new(".")).unwrap(), Options { max_co: co, ..Options::default() }, None);
            for (m, p) in peak.iter_mut().enumerate() {
                let (from, to) = window(m);
                p.push(rows.iter().filter(|r| r.t > from && r.t < to).map(|r| r.points[0]).fold(0.0, f64::max));
            }
            pushes.push(push(&mut rows.iter().map(|r| (r.t, r.dt, r.points[0]))) / theirs);
        }
        for (m, p) in peak.iter().enumerate() {
            let of = |v: &mut dyn Iterator<Item = f64>| { let v: Vec<f64> = v.collect(); let a = v.iter().sum::<f64>() / v.len() as f64; (a, (v.iter().map(|x| (x - a).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()) };
            let (a, sd) = of(&mut runs.iter().map(|r| 100.0 * r[m]));
            let (b, own) = of(&mut p.iter().copied());
            g.below(&format!("{n} cells, peak {}: {b:.0} +- {own:.0} Pa in five runs against {a:.0} +- {sd:.0} in {}; deviations", m + 1, runs.len()), (b - a).abs() / sd, 2.0);
        }
        g.note(&format!("{n} cells: the first impact's pressure over its 0.3 s, of the measured {pushes:.3?}"));
    }
    std::fs::remove_file(&roll).ok();
}

fn closed(more: &str) -> Case {
    let mut t = tank_of(&FLUIDS[0], [1.0, 0.5, 0.5], [32, 16, 16], 1.5, "");
    t.regions = r#"{ "box": { "min": [-1,-1,-1], "max": [9,0.26,9] }, "alpha": 1 }"#.into();
    t.two_d = false;
    t.vof += &format!(r#", "gasSpace": {{ "pressure": 101325 }}{ROLL}{LYING}, "baffles": [ {{ "normal": "x", "at": 0.5, "max": [1, 0.2, 1] }} ] }}{more}"#);
    t.case()
}

#[test]
fn l6_graph_and_history() {
    let more = r#", "loads": {}, "pressurePoints": [ { "name": "a", "position": [0.5, 0, 0.25] }, { "name": "b", "position": [0.49, 0.1, 0.25] }, { "name": "c", "position": [0.51, 0.1, 0.25] } ]"#;
    let say = |r: &[Row]| r.iter().map(|r| format!("{r:?}")).collect::<Vec<_>>();
    for closed_too in [false, true] {
        let case = |more: &str| if closed_too { closed(more) } else {
            Tank { size: [1.0, 0.5, 0.5], cells: [32, 16, 16], two_d: false, end: 1.5, regions: r#"{ "box": { "min": [-1,-1,-1], "max": [9,0.26,9] }, "alpha": 1 }"#.into(), vof: format!("{ROLL}{}", more.replace("[0.49, 0.1, 0.25]", "[0, 0.1, 0.25]").replace("[0.51, 0.1, 0.25]", "[1, 0.1, 0.25]")), ..Tank::default() }.case()
        };
        let (rows, bits, _) = go(case(more), Options::default(), None);
        let (one, alike, _) = go(case(more), Options { graph: false, ..Options::default() }, None);
        assert!(say(&rows) == say(&one) && bits == alike, "the graph gives other bits");
        assert!(go(case(""), Options::default(), None).1 == bits, "the loads changed the run");
        assert_eq!(rows.len(), bits.len());
        assert_eq!(rows[0].gas.is_some(), closed_too);
        if closed_too {
            // the two sides of the plate: what they differ by is what pushes it
            let r = rows.iter().max_by(|a, b| a.each[1][0].abs().total_cmp(&b.each[1][0].abs())).unwrap();
            println!("plate {:.3} N at {:.3} s, its sides {:.1} and {:.1} Pa, gas {:.0} Pa", r.each[1][0], r.t, r.points[1], r.points[2], r.gas.unwrap());
            assert!(r.each[1][0] * (r.points[1] - r.points[2]) > 0.0);
        }
    }
}

#[test]
fn l7_peaks() {
    // four humps of 1, 2, 3 and 4 over a floor, and a half of the largest
    let s: Vec<(f64, f64, f64)> = (0..400).map(|i| { let t = f64::from(i) * 0.01; (t, 0.01, (t.floor() + 1.0) * (PI * t.fract()).sin().powi(4)) }).collect();
    let p = peaks(&s);
    assert_eq!((p.count, p.largest.t), (4, 3.5));
    assert!((p.tenth - 4.0).abs() < 1e-9 && (p.lasts - 2.0 * 0.5f64.powf(0.25).acos() / PI).abs() < 0.02, "{p:?}");
    let flat = peaks(&[(0.0, 0.1, 5.0), (0.1, 0.1, 5.0)]);
    assert_eq!((flat.count, flat.tenth, flat.steps), (0, 5.0, 2));
}

#[test]
fn l8_refusals() {
    let say = |more: &str| {
        let t = std::panic::catch_unwind(|| Tank { vof: more.to_string(), ..Tank::default() }.case());
        match t {
            Ok(c) => Solver::new(c, Options::default()).map(|_| String::new()).unwrap_or_else(|e| e.to_string()),
            Err(e) => e.downcast_ref::<String>().cloned().unwrap_or_default(),
        }
    };
    for (more, key) in [
        (r#", "loads": { "patches": ["roof"] }"#, "vof.loads.patches"),
        (r#", "loads": { "centre": [0,0,0] }"#, "vof.loads.centre"),
        (r#", "pressurePoints": []"#, "vof.pressurePoints"),
        (r#", "pressurePoints": [ { "name": "a b", "position": [0,0,0] } ]"#, "vof.pressurePoints[0].name"),
        (r#", "pressurePoints": [ { "name": "a", "position": [0,0,0] }, { "name": "a", "position": [0,0.1,0] } ]"#, "vof.pressurePoints[1].name"),
        (r#", "pressurePoints": [ { "name": "a", "position": [0.5,0.4,0] } ]"#, "vof.pressurePoints[0].position"),
    ] {
        let e = say(more);
        println!("{e}");
        assert!(e.contains(key), "{more}: {e}");
    }
    assert_eq!(say(r#", "loads": { "patches": ["x0", "y0"] }"#), "");
}
