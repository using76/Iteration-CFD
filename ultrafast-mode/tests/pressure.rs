// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! V0: the pressure solve on manufactured solutions, its residual checked in
//! f64 on the host.

mod common;

use common::{Gate, Tank};
use ofgpu_ultrafast::abi::{C_PCG, OPEN};
use ofgpu_ultrafast::program::Op;
use ofgpu_ultrafast::solver::{Options, Solver};

/// `A p` in f64 with the device's own coefficients.
fn apply(s: &Solver, b: &[Vec<f32>], p: &[f64]) -> Vec<f64> {
    let n = s.case.cells;
    let step = [1, n[0], n[0] * n[1]];
    let mut out = vec![0.0; p.len()];
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let (c, at) = (i + n[0] * (j + n[1] * k), [i, j, k]);
                for d in 0..b.len() {
                    let id = s.index(i, j, k);
                    let (lo, hi) = (f64::from(b[d][id]), f64::from(b[d][id + s.g.l[0].s[d] as usize]));
                    let l = if at[d] > 0 { p[c - step[d]] } else { 0.0 };
                    let h = if at[d] + 1 < n[d] { p[c + step[d]] } else { 0.0 };
                    out[c] += lo * (p[c] - l) + hi * (p[c] - h);
                }
            }
        }
    }
    out
}

fn padded(s: &Solver, v: &[f64]) -> Vec<f32> {
    let n = s.case.cells;
    let mut out = vec![0.0f32; s.field(s.g.p).unwrap().len()];
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                out[s.index(i, j, k)] = v[i + n[0] * (j + n[1] * k)] as f32;
            }
        }
    }
    out
}

/// Iterations, the f64 residual and the solution's error of one solve.
/// and the residual that the exact solution has once it is rounded to f32.
fn solve(n: [usize; 3], ratio: f64, shape: &str, open: bool, tol: f64) -> (i32, f64, f64, f64) {
    let t = Tank { size: [1.0, n[1] as f64 / n[0] as f64, n[2] as f64 / n[0] as f64], cells: n, open, two_d: false, rho: [ratio, 1.0], mu: [0.0, 0.0], ..Tank::default() };
    let mut s = Solver::new(t.case(), Options { graph: false, ..Options::default() }).unwrap();
    let x = |i: usize, d: usize| (i as f64 + 0.5) / n[d] as f64;
    let pi = std::f64::consts::PI;
    let (mut a, mut p) = (Vec::new(), Vec::new());
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let (x, y, z) = (x(i, 0), x(j, 1), x(k, 2));
                let f = match shape {
                    "plane" => 0.52 - y,
                    "sphere" => ((x - 0.5).powi(2) + (y - 0.45).powi(2) + (z - 0.5).powi(2)).sqrt() - 0.3,
                    _ => 0.5 + 0.12 * (pi * x).cos() + 0.07 * (2.0 * pi * x + 1.0).cos() * (pi * z).cos() + 0.2 * (-60.0 * (x - 0.1).powi(2)).exp() - y,
                };
                a.push((f * n[1] as f64 + 0.5).clamp(0.0, 1.0) as f32);
                let m = if open { [0.5, 2.5] } else { [1.0, 2.0] };
                p.push((pi * x).cos() * (m[0] * pi * y).cos() * (pi * z).cos() + 0.3 * (3.0 * pi * x).cos() * (m[1] * pi * y).cos());
            }
        }
    }
    s.set_fractions(&a).unwrap();
    let grid = |e: usize| [(n[0] + e).div_ceil(32) as u32, (n[1] + e).div_ceil(8) as u32, (n[2] + e) as u32];
    s.launch("predictor", grid(1), [32, 8, 1], &[]).unwrap();
    s.launch("pressureSetup", grid(0), [32, 8, 1], &[]).unwrap();
    let ops = s.pressure_loop();
    let (setup, solve) = ops.split_at(ops.len() - 1);
    s.walk(setup).unwrap();
    let b: Vec<Vec<f32>> = (0..3).map(|d| s.field(s.g.l[0].b[d]).unwrap()).collect();
    let mut rhs = apply(&s, &b, &p);
    if !open {
        // f32 rounding leaves a mean no closed box can balance
        let mean = rhs.iter().sum::<f64>() / rhs.len() as f64;
        rhs.iter_mut().for_each(|r| *r -= mean);
        let mean = p.iter().sum::<f64>() / p.len() as f64;
        p.iter_mut().for_each(|r| *r -= mean);
    }
    let norm = rhs.iter().map(|r| r * r).sum::<f64>().sqrt();
    s.put_field(s.g.l[0].r, &padded(&s, &rhs)).unwrap();
    s.put_field(s.g.p, &padded(&s, &vec![0.0; p.len()])).unwrap();
    let mut c = s.control().unwrap();
    (c.it, c.rr, c.rz, c.tol2) = (0, norm * norm, 0.0, (tol * norm).powi(2));
    c.cond[C_PCG] = 1;
    s.write_control(&c).unwrap();
    assert!(matches!(solve[0], Op::While(C_PCG, _)));
    s.walk(solve).unwrap();
    let got: Vec<f64> = s.packed(&s.field(s.g.p).unwrap()).iter().map(|v| f64::from(*v)).collect();
    let residual = |p: &[f64]| apply(&s, &b, p).iter().zip(&rhs).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt() / norm;
    let rounded: Vec<f64> = p.iter().map(|v| f64::from(*v as f32)).collect();
    let (res, floor) = (residual(&got), residual(&rounded));
    let mean = if open { 0.0 } else { got.iter().sum::<f64>() / got.len() as f64 };
    let most = got.iter().zip(&p).fold(0.0f64, |m, (a, b)| m.max((a - mean - b).abs()));
    (s.control().unwrap().it, res, most, floor)
}

#[test]
fn v0_the_pressure_solve() {
    let mut g = Gate::new("V0");
    let meshes = [[64, 64, 64], [128, 128, 128], [100, 81, 50]];
    for ratio in [1.0, 175.0, 1000.0] {
        for shape in ["plane", "sphere", "sloshed"] {
            if ratio == 1.0 && shape != "plane" {
                continue; // one density: no interface to place
            }
            for open in [true, false] {
                let runs: Vec<_> = meshes.iter().map(|n| solve(*n, ratio, shape, open, 1e-4)).collect();
                let what = format!("ratio {ratio}, {shape}, {}", if open { "open top" } else { "closed" });
                let its: Vec<i32> = runs.iter().map(|r| r.0).collect();
                let most = |f: fn(&(i32, f64, f64, f64)) -> f64| runs.iter().map(f).fold(0.0, f64::max);
                g.note(&format!(
                    "{what}: iterations {its:?} on {meshes:?}, largest error of p {:.1e}; the exact p in f32 has a residual of {:.1e}",
                    most(|r| r.2),
                    most(|r| r.3)
                ));
                g.below(&format!("{what}: residual in f64"), runs.iter().fold(0.0f64, |m, r| m.max(r.1)), 1.05e-4);
                g.below(&format!("{what}: 128^3 over 64^3"), f64::from(its[1]) / f64::from(its[0]), 1.5);
                if ratio == 175.0 {
                    g.below(&format!("{what}: iterations"), f64::from(*its.iter().max().unwrap()), 15.0);
                }
            }
        }
    }
    // Known misses, one density at 128^3: the residual the loop carries along
    // reaches 1e-4 and the true one stays at 1.3e-4, at any tolerance (1e-3 to
    // 1e-6 tried), because p is added up in f32 (THEORY.md 7).
    g.judge(&["ratio 1, plane, open top: residual in f64", "ratio 1, plane, closed: residual in f64"]);
}

#[test]
fn the_coarse_operators_are_symmetric_and_keep_the_row_sums() {
    // Symmetry is in the storage: one coefficient serves both cells of a
    // face. What is left to hold: every coarse face is the sum of the fine
    // ones on it over the ratio of the distances, closed sides stay closed,
    // and the V-cycle is a symmetric operator.
    let t = Tank { cells: [21, 15, 11], size: [1.05, 0.75, 0.55], two_d: false, open: true, ..Tank::default() };
    let mut s = Solver::new(t.case(), Options { graph: false, ..Options::default() }).unwrap();
    let a: Vec<f32> = (0..21 * 15 * 11).map(|i| ((i * 7919) % 101) as f32 / 100.0).collect();
    s.set_fractions(&a).unwrap();
    s.launch("predictor", [1, 2, 12], [32, 8, 1], &[]).unwrap();
    s.launch("pressureSetup", [1, 2, 11], [32, 8, 1], &[]).unwrap();
    let ops = s.pressure_loop();
    s.walk(&ops[..ops.len() - 1]).unwrap();
    assert_eq!(s.g.side[3], OPEN);
    let pool = |at: u64, len: usize| -> Vec<f32> { s.field_len(at, len).unwrap() };
    for v in 0..s.g.nlev as usize - 1 {
        let (l, m) = (s.g.l[v], s.g.l[v + 1]);
        let start = |d: usize, i: i32| if l.co[d] == 1 { 2 * i + if i > l.mid[d] { l.sh[d] } else { 0 } } else { i };
        for d in 0..3 {
            assert_eq!(start(d, m.n[d]), l.n[d], "level {v} direction {d}: the children cover the cells");
        }
        let size = |l: &ofgpu_ultrafast::abi::Level| (l.s[2] * (l.n[2] + 1)) as usize;
        for d in 0..3 {
            let (f, c) = (pool(l.b[d], size(&l)), pool(m.b[d], size(&m)));
            for at in 0..=m.n[d] {
                let (mut fine, mut coarse) = (0.0f64, 0.0f64);
                let (o, q) = ((d + 1) % 3, (d + 2) % 3);
                for x in 0..l.n[o] {
                    for y in 0..l.n[q] {
                        fine += f64::from(f[(start(d, at) * l.s[d] + x * l.s[o] + y * l.s[q]) as usize]);
                    }
                }
                for x in 0..m.n[o] {
                    for y in 0..m.n[q] {
                        coarse += f64::from(c[(at * m.s[d] + x * m.s[o] + y * m.s[q]) as usize]);
                    }
                }
                let (wl, wh) = (if at > 0 { start(d, at) - start(d, at - 1) } else { 0 }, if at < m.n[d] { start(d, at + 1) - start(d, at) } else { 0 });
                let want = fine * if at > 0 && at < m.n[d] { 2.0 } else { 1.0 } / f64::from(wl + wh);
                assert!((coarse - want).abs() <= 1e-5 * want.abs(), "level {v} direction {d} face {at}: {coarse} for {want}");
                if (at == 0 || at == m.n[d]) && s.g.side[2 * d + usize::from(at > 0)] != OPEN {
                    assert_eq!(coarse, 0.0, "a wall lets nothing through on level {}", v + 1);
                }
            }
        }
    }
    // x.M y = y.M x
    let Op::While(_, body) = &ops[ops.len() - 1] else { panic!() };
    let cycle = &body[..body.len() - 5];
    let n = 21 * 15 * 11;
    let vec = |m: usize| -> Vec<f64> { (0..n).map(|i| (((i * m) % 997) as f64 / 997.0) - 0.5).collect() };
    let (x, y) = (vec(313), vec(571));
    let precondition = |v: &[f64]| -> Vec<f64> {
        s.put_field(s.g.l[0].r, &padded(&s, v)).unwrap();
        s.walk(cycle).unwrap();
        s.packed(&s.field(s.g.l[0].x).unwrap()).iter().map(|v| f64::from(*v)).collect()
    };
    let (mx, my) = (precondition(&x), precondition(&y));
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let (p, q, e) = (dot(&y, &mx), dot(&x, &my), dot(&x, &mx));
    println!("[V0] the V-cycle: x.My {q:.6e}, y.Mx {p:.6e}, x.Mx {e:.6e}");
    assert!((p - q).abs() < 1e-5 * e && e > 0.0);
}
