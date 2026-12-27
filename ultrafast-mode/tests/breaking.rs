// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Evaporation under a surface that breaks (THEORY.md 9.4, 9.8): K1 the mass on
//! four meshes, X1 to X3 the renewal velocity against published experiments, X4
//! the energy the liquid loses, and the budget of the layer's age.

mod common;

use std::f64::consts::PI;

use common::{below, tank_of, with_renewal, Fluid, Gate, Tank, FLUIDS, HOT};
use ofgpu_ultrafast::case::{Case, UNBROKEN};
use ofgpu_ultrafast::history::{columns, heat_columns, HeatRow};
use ofgpu_ultrafast::solver::{Options, Solver};

/// The sum of A sqrt(tau) over the surface may only grow by conduction, of
/// sum A / (2 sqrt(tau)) a second: strain and transport make no missing heat.
/// Sampled; conduction over the time between two samples is taken as that of a
/// surface left alone, a little too small where a renewal holds it young. `dt`
/// is that of the layer's clock, which waves that mix it make faster (THEORY.md 9.2).
#[derive(Default)]
struct Budget {
    before: Vec<[f64; 2]>,
    sum: f64,
    allowed: f64,
    /// Largest sum over allowed after the first second.
    most: f64,
    /// After the first second: grown beyond conduction, and conduction.
    beyond: f64,
    conducted: f64,
}

impl Budget {
    fn sample(&mut self, s: &Solver, t: f64, dt: f64) {
        let q = s.surface().unwrap();
        let sum: f64 = q.iter().map(|q| q[0] * q[1].max(0.0).sqrt()).sum();
        let by: f64 = self.before.iter().map(|q| q[0] * ((q[1].max(0.0) + dt).sqrt() - q[1].max(0.0).sqrt())).sum();
        let by = if self.before.is_empty() { sum } else { by };
        self.allowed += by;
        if t > 1.0 {
            self.most = self.most.max(sum / self.allowed);
            self.beyond += (sum - self.sum - by).max(0.0);
            self.conducted += by;
        }
        (self.sum, self.before) = (sum, q);
    }
    /// Two rows, and what the total hides.
    fn rows(&self, g: &mut Gate, what: &str) {
        g.below(&format!("{what}: S/P at the end"), self.sum / self.allowed, 1.10);
        g.below(&format!("{what}: S/P, largest after the first second"), self.most, 1.10);
        g.note(&format!("{what}: grown beyond conduction after the first second, over all conducted then: {:.4}", self.beyond / self.conducted));
    }
}

struct Ran {
    rows: Vec<[f64; 15]>,
    heat: Vec<HeatRow>,
    budget: Budget,
}

/// `t` with its liquid `th` K above saturation under the level `depth`, by
/// samples every `every` s if there are to be any.
fn go(t: &Tank, on: bool, depth: f64, th: f64, every: Option<f64>) -> Ran {
    let case = with_renewal(t.case(), on);
    let (end, h) = (case.end_time, case.spacing());
    let mut s = Solver::new(case, Options::default()).unwrap();
    let a = below(t.cells, h, |_, _| depth);
    s.set_fractions(&a).unwrap();
    s.set_superheats([&vec![th as f32; a.len()], &vec![0.0; a.len()]]).unwrap();
    let case = s.case.clone();
    let first = s.initial_row().unwrap();
    let v0 = columns(&case, &first)[10];
    let (mut rows, mut heat) = (vec![columns(&case, &first)], vec![heat_columns(&case, &first, v0).unwrap()]);
    let mut budget = Budget::default();
    let count = every.map_or(1, |d| (end / d).round() as usize);
    for i in 1..=count {
        let stop = end * i as f64 / count as f64;
        let mut clock = 0.0;
        s.run_to(stop, &mut |r| {
            clock += r.v[65] * r.v[15];
            rows.push(columns(&case, r));
            heat.push(heat_columns(&case, r, v0).unwrap());
            Ok(())
        })
        .unwrap();
        if every.is_some() {
            budget.sample(&s, stop, clock);
        }
    }
    Ran { rows, heat, budget }
}

impl Ran {
    fn last(&self) -> &HeatRow {
        &self.heat[self.heat.len() - 1]
    }
    /// Mean over the time from `t0` on in which `when` holds; that time too.
    fn mean(&self, t0: f64, when: impl Fn(&HeatRow) -> bool, f: impl Fn(&HeatRow) -> f64) -> (f64, f64) {
        let (mut sum, mut time) = (0.0, 0.0);
        for i in 1..self.rows.len() {
            if self.rows[i][0] > t0 && when(&self.heat[i]) {
                let dt = self.rows[i][0] - self.rows[i - 1][0];
                sum += f(&self.heat[i]) * dt;
                time += dt;
            }
        }
        (sum / f64::max(time, 1e-30), time)
    }
    fn books(&self, g: &mut Gate, f: &Fluid, what: &str) {
        let (q, first) = (self.last(), &self.heat[0]);
        let heat: f64 = (1..self.rows.len()).map(|i| (self.rows[i][0] - self.rows[i - 1][0]) * (self.heat[i].liquid_heat + self.heat[i].vapour_heat)).sum();
        let lost = f.rho[0] * (self.rows[0][10] - self.rows[self.rows.len() - 1][10]);
        let kept = (0..2).map(|i| first.content[i] - q.content[i]).sum::<f64>();
        g.below(&format!("{what}: mass against the liquid's volume"), (lost / q.evaporated - 1.0).abs(), 1e-3);
        g.below(&format!("{what}: enthalpy given against the heat"), (kept / heat - 1.0).abs(), 1e-4);
    }
}

/// K1: a sealed tank that rolls and sways until its surface breaks.
fn violent(f: &Fluid, nx: usize, moves: bool) -> Tank {
    let mut t = tank_of(f, [1.2, 0.8, 0.8], [nx, nx * 2 / 3, nx * 2 / 3], 8.0, "");
    if moves {
        t.vof += r#", "motion": { "centre": [0.6, 0, 0.4], "rampTime": 1, "translation": { "z": [ { "amplitude": 0.03, "period": 1.1 } ] },
            "rotation": { "z": [ { "amplitude": 4, "period": 1.403 } ] } }"#;
    }
    t
}

#[test]
fn k1_a_surface_that_breaks() {
    k1(&[24, 48, 96]);
}

#[test]
#[ignore = "recorded run: 144 cells too"]
fn k1_on_a_finer_mesh() {
    k1(&[24, 48, 96, 144]);
}

/// The mass over that at rest, the books and the budget.
fn k1(meshes: &[usize]) {
    let mut g = Gate::new("K1");
    for f in &FLUIDS[..2] {
        for on in [true, false] {
            let kind = if on { "breaking" } else { "none" };
            let mut ratios = Vec::new();
            for &nx in meshes {
                let what = format!("{} {nx} cells, {kind}", f.name);
                let rest = go(&violent(f, nx, false), on, 0.4, HOT, None).last().evaporated;
                let r = go(&violent(f, nx, true), on, 0.4, HOT, Some(0.01));
                let ratio = r.last().evaporated / rest;
                let from = |f: &dyn Fn(&HeatRow) -> f64| r.mean(4.0, |_| true, f).0;
                g.note(&format!(
                    "{what}: sloshing over rest {ratio:.3}; from 4 to 8 s: area {:.3} of the flat one, age {:.3e} s, loss {:.3} W/kg, of it breaking {:.3}, k {:.2e} m/s; broke for {:.2} s",
                    from(&|q| q.area) / 0.96, from(&|q| q.age), from(&|q| q.loss), from(&|q| q.breaking), from(&|q| q.renewal.unwrap_or(0.0)), r.last().broke
                ));
                r.books(&mut g, f, &what);
                r.budget.rows(&mut g, &what);
                ratios.push(ratio);
            }
            if on {
                for (r, m) in ratios.windows(2).zip(meshes.windows(2)) {
                    g.below(&format!("{}: {} against {} cells", f.name, m[0], m[1]), (r[1] / r[0] - 1.0).abs(), 0.25);
                }
                let (lo, hi) = ratios.iter().fold((f64::MAX, 0.0f64), |m, r| (m.0.min(*r), m.1.max(*r)));
                g.below(&format!("{}: all meshes", f.name), hi / lo - 1.0, 0.40);
            }
        }
    }
    g.judge(&KNOWN);
}

/// Rows that THEORY.md 9.8 states as missed.
const KNOWN: [&str; 16] = [
    "LH2 144 cells, breaking: S/P, largest after the first second",
    "LN2 24 cells, none: S/P, largest after the first second",
    "LN2 48 cells, none: S/P, largest after the first second",
    "LN2 96 cells, none: S/P, largest after the first second",
    "LN2 144 cells, none: S/P, largest after the first second",
    "LH2 24 cells, none: S/P, largest after the first second",
    "LH2 48 cells, none: S/P, largest after the first second",
    "LH2 96 cells, none: S/P, largest after the first second",
    "LH2 144 cells, none: S/P, largest after the first second",
    "Moran 24 cells: S/P, largest after the first second",
    "Moran 48 cells: S/P, largest after the first second",
    "Moran 72 cells: S/P, largest after the first second",
    "Lacapere 72 cells: S/P, largest after the first second",
    "Lacapere 24 cells: the least of the band over k",
    "Lacapere 48 cells: the least of the band over k",
    "Lacapere 72 cells: the least of the band over k",
];

/// An experiment as a box: the fluid (diffusivity as stated with it), size,
/// depth, amplitude and period of the sway along x, and whether waves mix the
/// layer (THEORY.md 9.10).
struct Trial {
    fluid: Fluid,
    size: [f64; 2],
    depth: f64,
    sway: [f64; 2],
    end: f64,
    th: f64,
    mixing: bool,
}

impl Trial {
    fn run(&self, n: usize) -> Ran {
        let [l, top] = self.size;
        let h = l / n as f64;
        let ny = (top / h).round();
        let more = if self.mixing { r#", "mixing": "waves""# } else { "" };
        let mut t = tank_of(&self.fluid, [l, ny * h, l], [n, ny as usize, n], self.end, more);
        t.two_d = false;
        t.vof += &format!(
            r#", "motion": {{ "centre": [{}, 0, {}], "rampTime": {}, "translation": {{ "x": [ {{ "amplitude": {}, "period": {} }} ] }} }}"#,
            0.5 * l, 0.5 * l, self.sway[1], self.sway[0], self.sway[1]
        );
        go(&t, true, self.depth, self.th, Some(0.02))
    }
    /// Lamont and Scott's velocity for a loss `eps`.
    fn law(&self, eps: f64) -> f64 {
        let f = &self.fluid;
        0.4 * (f.kappa[0] / (f.rho[0] * f.cp[0])).sqrt() * (eps.max(0.0) * f.rho[0] / f.mu[0]).powf(0.25)
    }
    /// A mesh's figures; gives the mean k.
    fn report(&self, g: &mut Gate, what: &str, r: &Ran) -> f64 {
        let k = |q: &HeatRow| q.renewal.unwrap_or(0.0);
        let time = r.mean(0.0, |q| q.breaking > 0.0, |_| 1.0).1;
        // While it breaks; if it never does, all after the first period.
        let over = |f: &dyn Fn(&HeatRow) -> f64| if time > 0.0 { r.mean(0.0, |q| q.breaking > 0.0, f).0 } else { r.mean(self.sway[1], |_| true, f).0 };
        let (while_it, whole, part) = (over(&k), over(&|q| self.law(q.loss)), over(&|q| self.law(q.breaking)));
        let most = r.heat.iter().fold(0.0f64, |m, q| m.max(q.breaking));
        g.note(&format!(
            "{what}: breaks for {time:.2} of {} s; then k of the heat {while_it:.2e} m/s, of the law with the whole loss {whole:.2e}, with the breaking alone {part:.2e}; most breaking {most:.2e} W/kg",
            self.end
        ));
        let sixth = self.end / 6.0;
        let list = |f: &dyn Fn(&HeatRow) -> f64| -> String {
            (0..6)
                .map(|m| {
                    let (t0, t1) = (sixth * m as f64, sixth * (m + 1) as f64);
                    let (mut s, mut t) = (0.0, 0.0);
                    for i in 1..r.rows.len() {
                        if r.rows[i][0] > t0 && r.rows[i][0] <= t1 {
                            let dt = r.rows[i][0] - r.rows[i - 1][0];
                            s += dt * f(&r.heat[i]);
                            t += dt;
                        }
                    }
                    format!(" {:.1e}", s / t)
                })
                .collect()
        };
        g.note(&format!("{what}, by sixths: loss{}; breaking{}; k{}; law, whole{}; law, breaking{}", list(&|q| q.loss), list(&|q| q.breaking), list(&k), list(&|q| self.law(q.loss)), list(&|q| self.law(q.breaking))));
        r.books(g, &self.fluid, what);
        r.budget.rows(g, what);
        while_it
    }
}

#[allow(clippy::too_many_arguments)]
fn liquid(name: &'static str, rho: [f64; 2], mu: [f64; 2], cp: [f64; 2], diffusivity: f64, gas: f64, t_sat: f64, latent: f64) -> Fluid {
    Fluid { name, rho, mu, cp, kappa: [diffusivity * rho[0] * cp[0], gas], t_sat, latent }
}

/// X1 to X3 on 24, 48 and 72 cells.
fn against(g: &mut Gate, t: &Trial, name: &str, band: [f64; 2], neighbours: bool) {
    let ks: Vec<f64> = [24usize, 48, 72].iter().map(|n| t.report(g, &format!("{name} {n} cells"), &t.run(*n))).collect();
    for (k, n) in ks.iter().zip([24, 48, 72]) {
        g.below(&format!("{name} {n} cells: k {k:.2e} over the largest of the band"), k / band[1], 1.0);
        g.below(&format!("{name} {n} cells: the least of the band over k"), band[0] / k, 1.0);
    }
    if neighbours {
        for (k, n) in ks.windows(2).zip([[24, 48], [48, 72]]) {
            g.below(&format!("{name}: {} against {} cells", n[0], n[1]), (k[1] / k[0] - 1.0).abs(), 0.25);
        }
    }
}

/// X1: Moran and others, liquid hydrogen, a sphere of 0.75 m radius half
/// full, as a box.
#[test]
fn x1_hydrogen_in_chaotic_motion() {
    let mut g = Gate::new("X1");
    let fluid = liquid("LH2", [70.8, 1.338], [1.33e-5, 1.1e-6], [9700.0, 12000.0], 1.28e-7, 0.0169, 20.3, 4.46e5);
    let t = Trial { fluid, size: [1.18, 1.18], depth: 0.60, sway: [0.0381, 1.0 / 0.74], end: 24.0, th: 3.5, mixing: false };
    against(&mut g, &t, "Moran", [1.5e-3, 5e-3], true);
    g.judge(&KNOWN);
}

/// X2: Lacapere and others, liquid oxygen, a cylinder of 0.095 m radius.
#[test]
fn x2_oxygen_that_breaks_now_and_then() {
    let mut g = Gate::new("X2");
    let fluid = liquid("LOX", [1141.0, 4.45], [1.86e-4, 6.5e-6], [1700.0, 970.0], 7.34e-8, 0.0085, 90.2, 2.13e5);
    let t = Trial { fluid, size: [0.1621, 0.52], depth: 0.36, sway: [0.003, 1.0 / 2.1], end: 10.0, th: 3.0, mixing: false };
    against(&mut g, &t, "Lacapere", [0.7e-3, 2.8e-3], false);
    g.judge(&KNOWN);
}

/// X3: Arndt, liquid nitrogen, a cylinder of 0.145 m radius, in a wave that
/// does not break; and with waves that mix the layer.
#[test]
fn x3_nitrogen_that_does_not_break() {
    let mut g = Gate::new("X3");
    let fluid = liquid("LN2", [806.1, 4.612], [1.6e-4, 5.4e-6], [2041.0, 1124.0], 8.6e-8, 0.0075, 77.355, 1.992e5);
    let mut t = Trial { fluid, size: [0.2474, 0.38], depth: 0.29, sway: [0.0119, 0.7222], end: 14.4, th: 3.0, mixing: false };
    for (n, mixing) in [(24usize, false), (48, false), (72, false), (24, true), (48, true)] {
        t.mixing = mixing;
        let what = format!("Arndt {n} cells{}", if mixing { ", waves that mix" } else { "" });
        let r = t.run(n);
        t.report(&mut g, &what, &r);
        let late = r.mean(3.0 * t.sway[1], |q| q.breaking > 0.0, |_| 1.0).1;
        g.below(&format!("{what}: seconds of breaking after three periods"), late, 0.0);
        let k = r.mean(3.0 * t.sway[1], |_| true, |q| q.renewal.unwrap_or(0.0)).0;
        g.below(&format!("{what}: k {k:.2e} over the largest measured"), k / 1.7e-4, 2.0);
    }
    g.judge(&KNOWN);
}

/// X4: the loss of energy that the device keeps, against one made here in f64
/// from the fields of every step: the kinetic energy of both fluids on the
/// faces, and the power of each of the frame's forces on them.
#[test]
fn x4_the_loss_of_energy() {
    let mut g = Gate::new("X4");
    for nx in [24usize, 48] {
        let t = violent(&FLUIDS[0], nx, true);
        let (n, h) = (t.cells, 1.2 / nx as f64);
        let mut s = Solver::new(with_renewal(t.case(), false), Options::default()).unwrap();
        s.set_fractions(&below(n, [h; 3], |_, _| 0.4)).unwrap();
        s.set_superheats([&vec![HOT as f32; n.iter().product()], &vec![0.0; n.iter().product()]]).unwrap();
        s.run_to(4.0, &mut |_| Ok(())).unwrap();
        let dt = 0.004;
        let centre = [0.6, 0.0, 0.4];
        let thin = FLUIDS[0].rho[1] / FLUIDS[0].rho[0];
        let step = [1, s.g.l[0].s[1] as usize, s.g.l[0].s[2] as usize];
        // the mass of every face over that of the liquid, times what `f` makes of its place and velocity
        let over = |s: &Solver, a: &[f32], u: &[Vec<f32>; 3], f: &dyn Fn(usize, [f64; 3], f64) -> f64| -> f64 {
            let (mut sum, mut volume) = (0.0, 0.0);
            for k in 0..n[2] {
                for j in 0..n[1] {
                    for i in 0..n[0] {
                        let (id, at) = (s.index(i, j, k), [i, j, k]);
                        volume += f64::from(a[id]);
                        for d in 0..3 {
                            if at[d] > 0 {
                                let mut x: [f64; 3] = std::array::from_fn(|e| (at[e] as f64 + 0.5) * h - centre[e]);
                                x[d] -= 0.5 * h;
                                let wet = 0.5 * f64::from(a[id] + a[id - step[d]]);
                                sum += (wet + (1.0 - wet) * thin) * f(d, x, f64::from(u[d][id]));
                            }
                        }
                    }
                }
            }
            sum / volume
        };
        let velocity = |s: &Solver| [0, 1, 2].map(|d| s.field(s.g.u[d]).unwrap());
        let kinetic = |s: &Solver, a: &[f32], u: &[Vec<f32>; 3]| over(s, a, u, &|_, _, v| 0.5 * v * v);
        let centroid = |s: &Solver, a: &[f32]| {
            let mut sum = [0.0f64; 4];
            for (c, v) in s.packed(a).iter().enumerate() {
                let at = [c % n[0], c / n[0] % n[1], c / (n[0] * n[1]), 0];
                for (e, sum) in sum.iter_mut().enumerate() {
                    *sum += f64::from(*v) * if e < 3 { (at[e] as f64 + 0.5) * h } else { 1.0 };
                }
            }
            [0, 1, 2].map(|e| sum[e] / sum[3])
        };
        let mut a0 = s.field(s.g.a[0]).unwrap();
        let first = kinetic(&s, &a0, &velocity(&s));
        let (lost0, mut work, mut path, mut last) = (s.control().unwrap().lost, 0.0, 0.0, first);
        let mut c0 = s.control().unwrap();
        for m in 1..=1000 {
            s.run_to(4.0 + dt * m as f64, &mut |_| Ok(())).unwrap();
            let (c, a1, u) = (s.control().unwrap(), s.field(s.g.a[0]).unwrap(), velocity(&s));
            // the liquid in the middle of the step, and the frame there
            let a: Vec<f32> = a0.iter().zip(&a1).map(|(a, b)| 0.5 * (a + b)).collect();
            let mid = |p: &[f64; 3], q: &[f64; 3]| -> [f64; 3] { std::array::from_fn(|d| 0.5 * (p[d] + q[d])) };
            let (f, w, e) = (mid(&c0.geff, &c.geff), mid(&c0.om, &c.om), mid(&c0.omd, &c.omd));
            // gravity and sway by the way of the centroid, and by the power on the faces
            let (p, q) = (centroid(&s, &a0), centroid(&s, &a1));
            // the gas goes the other way: what works is the weight less that of the gas
            let way: f64 = (1.0 - thin) * (0..3).map(|d| f[d] * (q[d] - p[d])).sum::<f64>();
            let turn = (c.t - c0.t) * over(&s, &a, &u, &|d, x, v| {
                let (p, q) = ((d + 1) % 3, (d + 2) % 3);
                let along = (0..3).map(|m| w[m] * x[m]).sum::<f64>();
                let turning = w.iter().map(|w| w * w).sum::<f64>() * x[d] - w[d] * along;
                v * (turning - (e[p] * x[q] - e[q] * x[p]))
            });
            path += way + turn;
            work += turn + (c.t - c0.t) * over(&s, &a, &u, &|d, _, v| v * f[d]);
            last = kinetic(&s, &a1, &u);
            (a0, c0) = (a1, c);
        }
        let [by_way, by_faces] = [path, work].map(|w| (w - (last - first)) / 4.0);
        let there = (c0.lost - lost0) / 4.0;
        g.note(&format!("{nx} cells: 4 to 8 s in 1000 steps, W/kg: the device {there:.4}; from the fields {by_way:.4} by the centroid's way, {by_faces:.4} by the power on the faces"));
        // THEORY.md 9.8 tallies the loss by this power; the centroid's way has
        // the transport's error in the place of the liquid in it too
        g.below(&format!("{nx} cells: against the power on the faces"), (there / by_faces - 1.0).abs(), 0.05);
    }
    g.judge(&KNOWN);
}

/// X5: a gentle wave under heavier and heavier gas. What the liquid gives the
/// gas is not lost: when it was counted so, a tank at 3 bar broke at its first
/// natural period (THEORY.md 9.8).
#[test]
fn x5_a_heavy_gas_is_not_breaking() {
    let mut g = Gate::new("X5");
    for (fill, roll, period) in [(0.6, 3.0, 1.0), (0.3, 3.0, 1.0), (0.3, 2.0, 1.55)] {
        let losses = [1.15, 4.612, 12.7, 40.0].map(|gas| {
            let f = Fluid { rho: [FLUIDS[0].rho[0], gas], ..FLUIDS[0] };
            let mut t = tank_of(&f, [1.2, 0.8, 0.8], [36, 24, 24], 4.0, "");
            t.vof += &format!(r#", "motion": {{ "centre": [0.6, 0, 0.4], "rampTime": 1.4, "rotation": {{ "z": [ {{ "amplitude": {roll}, "period": {period} }} ] }} }}"#);
            let r = go(&t, true, 0.8 * fill, HOT, None);
            let what = format!("{fill} full, {roll} degrees in {period} s, gas of {gas} kg/m3");
            g.below(&format!("{what}: seconds of breaking"), r.last().broke, 0.0);
            r.mean(1.0, |_| true, |q| q.loss).0
        });
        g.note(&format!("{fill} full, {roll} degrees in {period} s: mean loss after 1 s {:.2e} {:.2e} {:.2e} {:.2e} W/kg", losses[0], losses[1], losses[2], losses[3]));
    }
    g.judge(&[]);
}

/// X6: hydrogen's gas a little warmer on one side stirs itself over a liquid that a
/// sway of 1 mm hardly moves. What the gas loses is no wave's: the layer, 30 s old at
/// the start, only grows older. When all that was not at rest could break, this one
/// broke for 7 of its 8 s and its layer was 0.2 s old (THEORY.md 9.4).
#[test]
fn x6_a_liquid_that_hardly_moves_does_not_break() {
    let mut g = Gate::new("X6");
    // the warmer half of the gas over the half of the liquid the sway starts from
    let gas = r#""T": 24"#;
    let warm = r#"{ "box": { "min": [-1,-1,0.6], "max": [0.5,2,2] }, "T": 24.2 }"#;
    still(&mut g, "", gas, warm, "x");
    g.judge(&[]);
}

/// X7: the same with one half of the gas at 40 K and the other at 24 K, which moves fast
/// enough to pass the bound of the steepness by itself. The liquid's own energy stays under
/// it (THEORY.md 9.4). By the energy of both fluids it broke, whichever half was the warm one.
#[test]
fn x7_a_gas_that_stirs_itself_breaks_nothing() {
    let mut g = Gate::new("X7");
    let half = |min: &str, max: &str| format!(r#"{{ "box": {{ "min": [{min},0.6], "max": [{max},2] }}, "T": 40 }}"#);
    for (what, warm, sway) in [
        ("warm at x-: ", half("-1,-1", "0.5,2"), "x"),
        ("warm at x+: ", half("0.5,-1", "2,2"), "x"),
        ("warm at y-: ", half("-1,-1", "2,0.5"), "y"),
    ] {
        still(&mut g, what, r#""T": 24"#, &warm, sway);
    }
    g.judge(&[]);
}

/// X8: X5's rolls at 1 s under an open top, through which the gas goes in and out. The motion
/// it carries out is gone from the tank but not lost (THEORY.md 9.4).
#[test]
fn x8_gas_that_leaves_with_its_motion_is_not_breaking() {
    let mut g = Gate::new("X8");
    for (fill, roll, period) in [(0.6, 3.0, 1.0), (0.3, 3.0, 1.0)] {
        for gas in [12.7, 40.0, 80.0] {
            let f = Fluid { rho: [FLUIDS[0].rho[0], gas], ..FLUIDS[0] };
            let mut t = tank_of(&f, [1.2, 0.8, 0.8], [36, 24, 24], 10.0, "");
            t.open = true;
            t.vof += &format!(r#", "motion": {{ "centre": [0.6, 0, 0.4], "rampTime": 1.4, "rotation": {{ "z": [ {{ "amplitude": {roll}, "period": {period} }} ] }} }}"#);
            let r = go(&t, true, 0.8 * fill, HOT, None);
            let what = format!("{fill} full, {roll} degrees in {period} s, gas of {gas} kg/m3");
            g.below(&format!("{what}: seconds of breaking"), r.last().broke, 0.0);
            let least = r.mean(1.0, |_| true, |q| q.loss).0;
            g.note(&format!("{what}: mean loss after 1 s {least:.2e} W/kg, largest ratio {:.2}", r.heat.iter().fold(0.0f64, |m, q| m.max(q.near))));
        }
    }
    // The mesh's own loss: with walls all round it is more, 8 s, and on 54 cells neither breaks.
    g.judge(&["0.3 full, 3 degrees in 1 s, gas of 80 kg/m3: seconds of breaking"]);
}

fn still(g: &mut Gate, what: &str, gas: &str, warm: &str, sway: &str) {
    let text = r#"{ "name": "m", "mesh": { "kind": "cartesian", "bounds": { "min": [0,0,0], "max": [1,1,1] }, "cells": [32,32,32],
        "boundaries": { "xmin": "a", "xmax": "b", "ymin": "c", "ymax": "d", "zmin": "e", "zmax": "f" } },
      "physics": { "gravity": [0,0,-9.81], "buoyancy": "densityRatio" },
      "vof": { "fluid": "parahydrogen", "pressure": 240000, "phaseChange": { "model": "InterfaceHeat", "initialAge": 30 }, "gasSpace": {}, "buoyancy": true,
        "tank": { "shape": "sphere", "radius": 0.5 },
        "motion": { "centre": [0.5,0.5,0], "rampTime": 10, "translation": { "SWAY": [ { "amplitude": 0.001, "period": 1 } ] } } },
      "patches": [ { "match": ".*", "kind": "wall", "T": { "type": "zeroGradient" } } ],
      "initial": { "U": [0,0,0], "p": 0, "alpha": 0, GAS, "regions": [
        { "box": { "min": [-1,-1,-1], "max": [2,2,0.6] }, "alpha": 1, "T": 20.3 }, WARM ] },
      "run": { "endTime": 8 } }"#.replace("SWAY", sway).replace("GAS", gas).replace("WARM", warm);
    let case = Case::parse(&text, std::path::Path::new(".")).unwrap();
    let (own, mut s) = (case.clone(), Solver::new(case, Options::default()).unwrap());
    let v0 = columns(&own, &s.initial_row().unwrap())[10];
    let (mut broke, mut loss, mut age) = (0.0, 0.0f64, 0.0);
    s.run_to(8.0, &mut |r| {
        let q = heat_columns(&own, r, v0).unwrap();
        (broke, loss, age) = (q.broke, loss.max(q.loss), q.age);
        Ok(())
    }).unwrap();
    g.note(&format!("{what}the gas loses up to {loss:.1e} W/kg of the liquid"));
    g.below(&format!("{what}seconds of breaking"), broke, 0.0);
    g.below(&format!("{what}the layer's age after 8 s against 38 s"), (age / 38.0 - 1.0).abs(), 0.05);
}

#[test]
fn breaking_needs_gravity_and_a_viscosity() {
    let ask = |mu: f64, gravity: [f64; 3]| {
        let t = Tank { gravity, ..tank_of(&FLUIDS[0], [1.2, 0.8, 0.01], [24, 16, 1], 1.0, r#", "renewal": "breaking""#) };
        let t = Tank { mu: [mu, 1e-5], ..t };
        std::panic::catch_unwind(|| t.case()).is_ok()
    };
    assert!(ask(1e-4, [0.0, -9.81, 0.0]) && !ask(0.0, [0.0, -9.81, 0.0]) && !ask(1e-4, [0.0; 3]));
}

#[test]
fn the_first_mode_is_the_cases() {
    let t = violent(&FLUIDS[0], 24, false);
    let k = PI / 1.2;
    let c = t.case();
    let (w, a) = c.still(0.4 * 0.96);
    assert!((w / (9.81 * k * (k * 0.4f64).tanh()).sqrt() - 1.0).abs() < 1e-12);
    assert!((a * c.spacing().iter().product::<f64>() / 0.96 - 1.0).abs() < 1e-12);
    assert_eq!(c.still(0.0), (0.0, 0.0));
    // the speed of a wave `a` high over the depth d, from the velocities of linear
    // theory: u2 is the mean over the tank and a period of |u|^2
    let (d, a) = (0.4, UNBROKEN * (k * 0.4f64).tanh() / k);
    let u2 = (0..4000).map(|i| (2.0 * k * d * (i as f64 + 0.5) / 4000.0).cosh() / 4000.0).sum::<f64>() * (a * w / (k * d).sinh()).powi(2) / 4.0;
    assert!((c.unbroken(0.4 * 0.96) / u2 - 1.0).abs() < 1e-5, "{} {u2}", c.unbroken(0.4 * 0.96));
    assert_eq!(c.unbroken(0.0), 0.0);
}
