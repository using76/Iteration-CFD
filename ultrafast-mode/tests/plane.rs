// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The plane in a cell, the volumes it cuts and the split fluxes, against the
//! f64 integrals.

mod common;

use common::Tank;
use ofgpu_ultrafast::program::Arg;
use ofgpu_ultrafast::solver::{Options, Solver};

/// Volume of the unit cube below m.x = t, by one exact integral and one of
/// many slices: independent of the closed form on the device.
fn volume(m: [f64; 3], t: f64) -> f64 {
    // area of the unit square below a x + b y = s
    let area = |a: f64, b: f64, s: f64| {
        let r = |v: f64| if v > 0.0 { v * v } else { 0.0 };
        if a + b <= 0.0 { return f64::from(s > 0.0); }
        let (a, b) = (a.min(b), a.max(b));
        if a < 1e-9 * b { return (s / b).clamp(0.0, 1.0); }
        ((r(s) - r(s - a) - r(s - b) + r(s - a - b)) / (2.0 * a * b)).clamp(0.0, 1.0)
    };
    // slices along the axis on which the area varies least: no jump
    let mut m = m;
    m.sort_by(f64::total_cmp);
    let n = 4000;
    (0..n).map(|i| area(m[1], m[2], t - m[0] * (i as f64 + 0.5) / n as f64)).sum::<f64>() / n as f64
}

#[test]
fn planes_and_slabs() {
    let s = Solver::new(Tank::default().case(), Options { graph: false, ..Options::default() }).unwrap();
    let mut q = Vec::new();
    let mut seed = 12345u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as f64 / (1u64 << 31) as f64
    };
    for m in 0..3000 {
        let mut n = [random() - 0.5, random() - 0.5, random() - 0.5];
        match m % 5 {
            0 => n[m / 5 % 3] = 0.0,
            1 => n[m / 5 % 3] *= 1e-3,
            2 => { n[m / 5 % 3] = 0.0; n[(m / 5 + 1) % 3] = 0.0; }
            _ => {}
        }
        let sum: f64 = n.iter().map(|v| v.abs()).sum();
        let a = match m % 7 { 0 => 1e-5 * random(), 1 => 1.0 - 1e-5 * random(), _ => random() };
        q.extend(n.map(|v| (v / sum) as f32));
        q.extend([a as f32, (0.5 * random()) as f32, (m % 6) as f32]);
    }
    let n = q.len() / 6;
    let (inp, out) = (s.gpu.zeros::<f32>(q.len()).unwrap(), s.gpu.zeros::<f32>(3 * n).unwrap());
    inp.write(&s.gpu, &q).unwrap();
    s.launch("planeTest", [n.div_ceil(256) as u32, 1, 1], [256, 1, 1], &[Arg::P(inp.at), Arg::P(out.at), Arg::I(n as i32)]).unwrap();
    let r = out.read(&s.gpu).unwrap();
    let (mut back, mut plane, mut slab) = (0.0f64, 0.0f64, 0.0f64);
    for m in 0..n {
        let v: Vec<f64> = q[6 * m..6 * m + 6].iter().map(|v| f64::from(*v)).collect();
        let (t, a) = (f64::from(r[3 * m]), v[3]);
        let k = [v[0].abs(), v[1].abs(), v[2].abs()];
        back = back.max((f64::from(r[3 * m + 1]) - a).abs());
        plane = plane.max((volume(k, t) - a).abs());
        // the slab: what the plane leaves in the whole less what it leaves in
        // the rest of the cell
        let (d, hi, w) = (v[5] as usize / 2, v[5] as usize % 2 == 1, v[4]);
        let far = (v[d] > 0.0) == hi;
        let mut c = k;
        c[d] *= w;
        let want = w * volume(c, if far { t - k[d] * (1.0 - w) } else { t });
        let got = f64::from(r[3 * m + 2]);
        assert!(got >= 0.0 && got <= a.min(w) && got >= a - (1.0 - w) - 1e-7, "a slab holds what the cell has");
        if a > 1e-6 && a < 1.0 - 1e-6 {
            slab = slab.max((got - want).abs());
        }
    }
    println!("[plane] {n} planes: fraction back {back:.1e}, plane against the f64 integral {plane:.1e}, slab {slab:.1e} (bar 2e-6)");
    assert!(back < 2e-6 && plane < 2e-6 && slab < 2e-6);
}

#[test]
fn the_normal_of_a_plane() {
    // A plane through the whole box: the reconstruction returns its normal.
    // Exact for columns of 3 cells that the plane crosses; the bar is for the
    // steeper ones, where the estimate is an approximation.
    let n = [24, 24, 24];
    let t = Tank { size: [0.24; 3], cells: n, two_d: false, ..Tank::default() };
    let mut s = Solver::new(t.case(), Options { graph: false, ..Options::default() }).unwrap();
    for (sx, sz, bar) in [(0.0, 0.0, 1e-6), (0.3, 0.2, 2e-6), (-0.45, 0.1, 2e-6), (0.8, -0.7, 0.06)] {
        let a = common::below(n, [0.01; 3], |x, z| 0.121 + sx * (x - 0.12) + sz * (z - 0.12));
        s.set_fractions(&a).unwrap();
        let out = s.gpu.zeros::<f32>(3 * a.len()).unwrap();
        s.launch("normalTest", [1, 3, 24], [32, 8, 1], &[Arg::P(out.at)]).unwrap();
        let r = out.read(&s.gpu).unwrap();
        let sum = 1.0 + f64::abs(sx) + f64::abs(sz);
        let want = [-sx / sum, 1.0 / sum, -sz / sum];
        let mut most = 0.0f64;
        for (c, _) in a.iter().enumerate().filter(|(_, v)| **v > 0.0 && **v < 1.0) {
            let at = [c % 24, c / 24 % 24, c / 576];
            if at.iter().all(|x| (2..22).contains(x)) {
                for d in 0..3 {
                    most = most.max((f64::from(r[3 * c + d]) - want[d]).abs());
                }
            }
        }
        println!("[plane] slopes {sx}, {sz}: normal off by {most:.1e} (bar {bar:.0e})");
        // `below` samples each cell by 16 x 16 columns: 1 part in 512
        assert!(most <= bar + 2e-3 * f64::from(u8::from(sx != 0.0)));
    }
}

#[test]
fn split_sweeps_carry_a_ball_round() {
    // A ball in a solid rotation, whose divergence the split sweeps must
    // cancel between themselves: the volume is kept to rounding and the ball
    // comes back to where it was.
    let n = [64, 64, 2];
    let (h, turns) = (1.0 / 64.0, 1.0);
    let t = Tank { size: [1.0, 1.0, 2.0 * h], cells: n, two_d: false, ..Tank::default() };
    let mut s = Solver::new(t.case(), Options { graph: false, ..Options::default() }).unwrap();
    let a = common::below(n, [h; 3], |x, _| {
        let r2 = 0.15f64.powi(2) - (x - 0.5).powi(2);
        if r2 > 0.0 { 0.7 + r2.sqrt() } else { 0.0 }
    });
    let b = common::below(n, [h; 3], |x, _| {
        let r2 = 0.15f64.powi(2) - (x - 0.5).powi(2);
        if r2 > 0.0 { 0.7 - r2.sqrt() } else { 0.0 }
    });
    let a: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a - b).collect();
    s.set_fractions(&a).unwrap();
    // u from the stream function, so the discrete divergence is 0 but for the
    // walls' faces, which the ball never sees
    let len = s.field(s.g.p).unwrap().len();
    let w = 2.0 * std::f64::consts::PI;
    let (mut u, mut v) = (vec![0.0f32; len], vec![0.0f32; len]);
    for k in 0..2 {
        for j in 0..64 {
            for i in 0..64 {
                let c = |m: usize| (m as f64 + 0.5) * h - 0.5;
                let id = s.index(i, j, k);
                u[id] = (-w * c(j)) as f32;
                v[id] = (w * c(i)) as f32;
            }
        }
    }
    s.put_field(s.g.u[0], &u).unwrap();
    s.put_field(s.g.u[1], &v).unwrap();
    let steps = 1000;
    let mut c = s.control().unwrap();
    c.lam = (turns / steps as f64) as f32;
    s.write_control(&c).unwrap();
    let grid = [3, 9, 3];
    for _ in 0..steps / 2 {
        for (m, d) in [0, 1, 1, 0].into_iter().enumerate() {
            let src = Arg::I(m as i32 % 2);
            s.launch("liquidFlux", grid, [32, 8, 1], &[Arg::I(d), src, Arg::I(i32::from(m % 2 == 0))]).unwrap();
            s.launch("transport", grid, [32, 8, 1], &[Arg::I(d), src, Arg::I(0)]).unwrap();
        }
    }
    let end = s.packed(&s.field(s.g.a[0]).unwrap());
    let sum = |v: &[f32]| v.iter().map(|x| f64::from(*x)).sum::<f64>();
    let off = end.iter().zip(&a).map(|(x, y)| f64::from((x - y).abs())).sum::<f64>() / sum(&a);
    let drift = sum(&end) / sum(&a) - 1.0;
    let (lo, hi) = end.iter().fold((1.0f32, 0.0f32), |m, v| (m.0.min(*v), m.1.max(*v)));
    println!("[sweeps] one turn, {steps} substeps: volume {drift:+.1e} (bar 1e-6), shape off by {:.2} % (bar 3), alpha in [{lo:e}, 1 + {:e}]", 100.0 * off, hi - 1.0);
    assert!(drift.abs() < 1e-6 && off < 0.03 && lo >= -1e-6 && hi <= 1.0 + 1e-6);
}
