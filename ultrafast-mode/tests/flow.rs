// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! V1: a surface at rest stays at rest, level or tilted. V2: a free standing
//! wave keeps the period of potential theory and its height.

mod common;

use common::{below, run, Gate, Run, Tank, G};
use ofgpu_ultrafast::solver::Options;

#[test]
fn v1_rest() {
    let mut g = Gate::new("V1");
    let three = |deg: f64| Tank { cells: [48, 40, 24], size: [0.96, 0.8, 0.48], two_d: false, ..slope(deg) };
    fn slope(deg: f64) -> Tank {
        Tank { gravity: [G * deg.to_radians().tan(), -G, 0.0], ..Tank::default() }
    }
    let mut cases = Vec::new();
    for deg in [0.0, 10.0, 30.0] {
        cases.push((format!("2-D, {deg} degrees"), slope(deg), 0.0));
        cases.push((format!("3-D, {deg} degrees"), three(deg), 0.0));
    }
    let mut both = three(20.0);
    both.gravity[2] = 0.3 * G;
    cases.push(("3-D, 20 degrees along x and slope 0.3 along z".into(), both, 0.3));
    for (what, mut t, sz) in cases {
        let (l, h) = (t.size, 0.41);
        let sx = t.gravity[0] / G;
        let a = below(t.cells, t.case().spacing(), |x, z| h + sx * (x - 0.5 * l[0]) + sz * (z - 0.5 * l[2]));
        // longer than 200 steps of the largest size
        t.end = 200.0 * (l[0] / t.cells[0] as f64 / std::f64::consts::PI / G).sqrt();
        let r = run(t.case(), Options::default(), Some(&a));
        assert!(r.raw.len() > 200);
        g.below(&format!("{what}: largest speed / sqrt(g h)"), r.fastest() / (G * h).sqrt(), 1e-3);
    }
    g.judge(&[]);
}

const DEPTH: f64 = 0.5;
const HEIGHT: f64 = 0.8;
const AMPLITUDE: f64 = 0.01;

/// Two layers of ideal fluid between two floors: w^2 = (rho1 - rho2) g k /
/// (rho1 coth k h1 + rho2 coth k h2), Lamb, Hydrodynamics, art. 231.
fn frequency(k: f64) -> f64 {
    let coth = |x: f64| 1.0 / x.tanh();
    ((998.2 - 1.2) * G * k / (998.2 * coth(k * DEPTH) + 1.2 * coth(k * (HEIGHT - DEPTH)))).sqrt()
}

/// The amplitude's decay rate from the laminar layers on the floor and the
/// two side walls and from the irrotational strain, water alone. The mean loss
/// of a Stokes layer is rho U^2 sqrt(nu w/2)/2 per unit area; the wave's energy
/// is rho g a^2 L/4 (Landau & Lifshitz, Fluid Mechanics, sections 24 and 25).
fn viscous_decay(k: f64, w: f64) -> f64 {
    let (nu, l) = (1.002e-3 / 998.2, 1.0);
    let s2 = (k * DEPTH).sinh().powi(2);
    let floor = l / 2.0 / s2;
    let walls = 2.0 * ((2.0 * k * DEPTH).sinh() / (4.0 * k) - DEPTH / 2.0) / s2;
    let loss = 0.5 * (nu * w / 2.0).sqrt() * w * w * (floor + walls);
    0.5 * loss / (G * l / 4.0) + 2.0 * nu * k * k
}

/// `(w, b)` of the best c e^(-b t) cos(w t + p) through the centroid's sway:
/// the amplitude and phase are linear, w and b found by shrinking steps.
fn fit(r: &Run, w0: f64, end: f64) -> (f64, f64) {
    let pts: Vec<(f64, f64)> = r.rows.iter().filter(|v| v[0] <= end).map(|v| (v[0], v[11] - 0.5)).collect();
    let miss = |w: f64, b: f64| {
        let (mut cc, mut ss, mut cs, mut yc, mut ys, mut yy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (t, y) in &pts {
            let e = (-b * t).exp();
            let (s, c) = (w * t).sin_cos();
            let (s, c) = (s * e, c * e);
            (cc, ss, cs) = (cc + c * c, ss + s * s, cs + c * s);
            (yc, ys, yy) = (yc + y * c, ys + y * s, yy + y * y);
        }
        let det = cc * ss - cs * cs;
        let (a, d) = ((yc * ss - ys * cs) / det, (ys * cc - yc * cs) / det);
        yy - a * yc - d * ys
    };
    let (mut w, mut b, mut dw, mut db) = (w0, 0.0, 0.05 * w0, 0.05);
    let mut best = miss(w, b);
    while dw > 1e-7 * w0 {
        let mut moved = false;
        for (x, y) in [(dw, 0.0), (-dw, 0.0), (0.0, db), (0.0, -db)] {
            let m = miss(w + x, b + y);
            if m < best {
                (w, b, best, moved) = (w + x, b + y, m, true);
            }
        }
        if !moved {
            (dw, db) = (0.5 * dw, 0.5 * db);
        }
    }
    (w, b)
}

#[test]
fn v2_free_standing_wave() {
    let mut g = Gate::new("V2");
    let k = std::f64::consts::PI;
    let w = frequency(k);
    let period = 2.0 * std::f64::consts::PI / w;
    let viscous = 1.0 - (-viscous_decay(k, w) * 5.0 * period).exp();
    g.note(&format!("two layers: period {period:.5} s; laminar loss over five periods {:.2} %", 100.0 * viscous));
    for nx in [25, 50, 100] {
        for part in [1.0, 0.25] {
            let t = Tank { cells: [nx, nx * 4 / 5, 1], end: 5.2 * period, ..Tank::default() };
            let a = below(t.cells, t.case().spacing(), |x, _| DEPTH + AMPLITUDE * (k * x).cos());
            let o = Options::default();
            let r = run(t.case(), Options { max_co: part * o.max_co, ..o }, Some(&a));
            let (wf, b) = fit(&r, w, 5.0 * period);
            let loss = 1.0 - (-b * 5.0 * period).exp();
            let what = format!("{nx} cells, maxCo {}", part * o.max_co);
            g.note(&format!("{what}: {} steps, amplitude lost {:+.2} %", r.raw.len() - 1, 100.0 * loss));
            g.below(&format!("{what}: |period - theory| / theory"), (w / wf - 1.0).abs(), 0.01);
            if nx == 50 {
                g.below(&format!("{what}: |loss| beyond the laminar one"), (loss - viscous).max(-loss), 0.05);
            }
        }
    }
    g.judge(&[]);
}
