// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 20.15 (SLO-01b) - `interfaceGravity sharp` in `ofgpu-vof`,
//! through the public API, in both builds, each case beside the same run
//! without the key:
//!
//! * T4 - a level surface at rest, whatever the fraction of its row, and the
//!   static pressure the cavitation models read there;
//! * G1 - the plane of a steady acceleration, at four slopes;
//! * G2 - the paraboloid of a steady rotation;
//! * G3 - the forced sway and the free oscillation of 20.14's S3 and S4;
//! * G4 - what the free oscillation loses over five periods, and where;
//! * G5 - a dam break: its volume, its bounds and its front.
//!
//! A row that misses prints `[20.15] MISSED` and the test goes on; what fails
//! a test is a run that stops, a field that is not finite, and T4 in f64. A
//! machine without a card passes vacuously.
//!
//! No GPL-licensed source was consulted.

use std::f64::consts::PI;

use ofgpu::tank_motion::{FrameState, Pose};
use ofgpu::vof::Vof;
use ofgpu::vof_interface_gravity::InterfaceGravity::{self, Mixture, Sharp};
use ofgpu::{DVec3, Gpu, GpuMesh, HostMesh, Result, Scalar, Vec3};

#[path = "shared/vof_tank_cases.rs"]
mod tank_cases;
use tank_cases::*;

const BOTH: [(InterfaceGravity, &str); 2] = [(Sharp, "sharp"), (Mixture, "mixture")];
const DOWN: Vec3 = Vec3 { x: 0.0, y: -G as Scalar, z: 0.0 };
const FLAT: [&str; 6] = ["wall", "wall", "wall", "wall", "empty", "empty"];

/// A row with a bar; `mixture` rows are printed only.
fn row(gate: &str, key: &str, what: &str, v: f64, tol: f64) {
    println!("[20.15] {gate} {key} {what}: {v:.4e} (tol {tol:.1e})");
    if key == "sharp" && !(v <= tol) {
        println!("[20.15] MISSED: {gate} {what}: {v:.4e} > {tol:.1e}");
    }
}

/// The largest error of `p = p_rgh + rho g . x` (SPEC-LIT 20.8) in the cells
/// of one phase against the pressure of still water up to `level`, over
/// `rho1 g level`.
fn off_hydrostatic(gpu: &Gpu, vof: &Vof<'_>, hm: &HostMesh, level: f64) -> Result<f64> {
    let (p, rho, a) = (gpu.download(&vof.p_rgh().f)?, gpu.download(&vof.rho().f)?, gpu.download(&vof.alpha().f)?);
    let off: Vec<f64> = (0..hm.n_cells)
        .filter(|&c| a[c] < 1e-6 || a[c] > 1.0 - 1e-6)
        .map(|c| {
            let (y, r) = (w64(hm.c[c].y), w64(rho[c]));
            w64(p[c]) - r * G * y - r * G * (level - y)
        })
        .collect();
    let (lo, hi) = off.iter().fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
    Ok((hi - lo) / (998.2 * G * level))
}

/// T4: any fraction in the surface's row, down to a wall-to-wall film.
#[test]
fn a_level_surface_stays_at_rest_at_any_fraction() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (n, size) = ([12, 16, 1], [0.24, 0.32, 0.02]);
    let hm = tank(n, size, FLAT)?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    for a in [0.02, 0.1, 0.3, 0.45, 0.5, 0.55, 0.7, 0.85, 0.98] {
        for (key, name) in BOTH {
            let alpha = below(&hm, n, size, 1, |_, _| 0.02 * (8.0 + a));
            let mut vof = closed_tank_with(&gpu, &hm, &m, DOWN, "noSlip", alpha, |c| {
                c.interface_gravity = key;
                // At 1e-13 PCG runs past the floor of this singular system
                // (1000 iterations, 1e-10 left) and moves the answer by 1e-3.
                if !SINGLE {
                    (c.p_solver.tolerance, c.p_solver.rel_tol) = (1e-12, 0.0);
                }
            })?;
            let h = hold(&gpu, &mut vof, &hm, None)?;
            row("T4", name, &format!("fraction {a}, max |U| after 1 s, m/s"), h.all, 1e-8);
            assert!(SINGLE || key == Mixture || h.all < 1e-8, "T4 fraction {a}: max |U| = {:e} m/s", h.all);
            let off = off_hydrostatic(&gpu, &vof, &hm, 0.02 * (8.0 + a))?;
            row("T4", name, &format!("fraction {a}, p off the hydrostatic, of the head"), off, 1e-9);
            assert!(SINGLE || key == Mixture || off < 1e-9, "T4 fraction {a}: p is off by {off:e}");
        }
    }
    Ok(())
}

/// G1: 20.14's S1 at the slope 0.2 it is held to, and at three others.
#[test]
fn an_oblique_plane_is_held() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (n, size) = ([50, 40, 1], [1.0, 0.8, 0.02]);
    let hm = tank(n, size, FLAT)?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    for slope in [0.2, 0.03, 0.5, 1.0] {
        let alpha = below(&hm, n, size, 1, |_, x| 0.4 - slope * (x - 0.5));
        let pose = Pose { ddq: [slope * G, 0.0, 0.0, 0.0, 0.0, 0.0], ..Pose::default() };
        let s = FrameState::new(&pose, DVec3::new(0.0, -G, 0.0), DVec3::ZERO);
        for (key, name) in BOTH {
            let with = |c: &mut ofgpu::vof::VofControls| c.interface_gravity = key;
            let mut vof = closed_tank_with(&gpu, &hm, &m, DOWN, "noSlip", alpha.clone(), with)?;
            let h = hold(&gpu, &mut vof, &hm, Some(s))?;
            println!(
                "[20.15] G1 slope {slope} {name}: max |U| {:.4e} m/s, in the water {:.4e}, centroid {:.3e}, water out \
                 of place {:.3e}",
                h.all, h.wet, h.moved, h.left
            );
            if slope == 0.2 {
                row("G1", name, "max |U| after 1 s, m/s", h.all, 2e-2 * G.sqrt());
                row("G1", name, "centroid shift over L", h.moved, 1e-3);
            }
        }
    }
    Ok(())
}

/// G2: 20.14's S2.
#[test]
fn a_paraboloid_is_held() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (n, l, w) = ([20usize; 3], 0.4, 3.8);
    let size = [l; 3];
    let hm = tank(n, size, ["wall"; 6])?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let mut pose = Pose::default();
    pose.dq[5] = w;
    let turning = FrameState::new(&pose, DVec3::new(0.0, 0.0, -G), DVec3::new(0.5 * l, 0.5 * l, 0.0));
    let surface = |x: f64, y: f64| 0.17 + w * w * ((x - 0.5 * l).powi(2) + (y - 0.5 * l).powi(2)) / (2.0 * G);
    for (key, name) in BOTH {
        let alpha = below(&hm, n, size, 2, surface);
        let down = Vec3::new(0.0, 0.0, -G as Scalar);
        let mut vof = closed_tank_with(&gpu, &hm, &m, down, "noSlip", alpha, |c| c.interface_gravity = key)?;
        let h = hold(&gpu, &mut vof, &hm, Some(turning))?;
        println!("[20.15] G2 {name}: in the water {:.4e} m/s, water out of place {:.3e}", h.wet, h.left);
        row("G2", name, "max |U| after 1 s, m/s", h.all, 2e-2 * (G * l).sqrt());
        row("G2", name, "centroid shift over L", h.moved / l, 1e-3);
    }
    Ok(())
}

/// `sharp`'s error is not above `mixture`'s by more than a percentage point.
fn no_worse(gate: &str, what: &str, v: [f64; 2]) {
    println!("[20.15] {gate} {what}: {:.4e} with the key, {:.4e} without", v[0], v[1]);
    if !(v[0] <= v[1] + 1e-2) {
        println!("[20.15] MISSED: {gate} {what}: worse with the key by {:.2} points", 100.0 * (v[0] - v[1]));
    }
}

/// G3: 20.14's S3 on its two meshes.
#[test]
fn a_forced_sway_is_followed() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (l, h, a, steps) = (1.0, 0.5, 2e-3, 800);
    let w = 0.8 * mode(1, l, h).1;
    let period = 2.0 * PI / w;
    let motion = sway(a, period)?;
    let want: Vec<f64> = (0..=steps).map(|i| swayed(5.0 * period * i as f64 / steps as f64, a, w, l, h)).collect();
    let peak = want.iter().fold(0.0f64, |p, v| p.max(v.abs()));
    for nx in [50, 100] {
        let mut e = [0.0f64; 2];
        for (k, (key, name)) in BOTH.into_iter().enumerate() {
            let got = slosh(&gpu, nx, |_| h, &motion, 5.0 * period, steps, key, |_, _| Ok(()))?;
            let rms = (got.iter().zip(&want).map(|(p, q)| (p - q).powi(2)).sum::<f64>() / got.len() as f64).sqrt();
            e[k] = rms / peak;
            row("G3 S3", name, &format!("dx {} cm, RMS over the peak", 100.0 / nx as f64), e[k], 5e-2);
        }
        no_worse("G3 S3", &format!("dx {} cm, RMS over the peak", 100.0 / nx as f64), e);
    }
    Ok(())
}

/// The gas's and the water's kinetic energy and the potential energy above
/// the level surface, J/m, the last from the heights of the water's columns.
fn wave_energy(gpu: &Gpu, vof: &Vof<'_>, hm: &HostMesh, nx: usize) -> Result<[f64; 3]> {
    let (u, a) = (gpu.download(&vof.u().f)?, gpu.download(&vof.alpha().f)?);
    let n = nx as f64;
    let mut e = [0.0f64; 3];
    for c in 0..hm.n_cells {
        let k = 0.5 * n * w64(hm.v[c]) * w64(u[c].mag()).powi(2);
        e[0] += k * 1.2 * (1.0 - w64(a[c]));
        e[1] += k * 998.2 * w64(a[c]);
    }
    let height: Vec<f64> = (0..nx).map(|i| (i..hm.n_cells).step_by(nx).map(|c| w64(a[c])).sum::<f64>() / n).collect();
    let level = height.iter().sum::<f64>() / n;
    e[2] = 0.5 * (998.2 - 1.2) * G / n * height.iter().map(|h| (h - level).powi(2)).sum::<f64>();
    Ok(e)
}

/// G3 and G4: 20.14's S4, its period, and what its mechanical energy
/// and its centroid's swing are five periods on.
#[test]
fn a_free_oscillation_keeps_its_period_and_energy() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (l, h, nx, steps) = (1.0, 0.5, 50, 800);
    let want = 2.0 * PI / mode(1, l, h).1;
    let time = 5.5 * want;
    let dt = time / steps as f64;
    let still = sway(0.0, 1.0)?;
    let mut e = [0.0f64; 2];
    for (k, (key, name)) in BOTH.into_iter().enumerate() {
        let mut energy = Vec::with_capacity(steps + 1);
        let level = |x: f64| h + 5e-3 * (PI * x / l).cos();
        let got = slosh(&gpu, nx, level, &still, time, steps, key, |v, hm| {
            energy.push(wave_energy(&gpu, v, hm, nx)?);
            Ok(())
        })?;
        let rest = 5e-3 * mode(1, l, h).2 * 0.5 / h;
        let x: Vec<f64> = got.iter().map(|v| v + rest).collect();
        let at: Vec<f64> = (0..steps)
            .filter(|&i| x[i] * x[i + 1] < 0.0)
            .map(|i| dt * (i as f64 + x[i] / (x[i] - x[i + 1])))
            .collect();
        println!("[20.15] G3 S4 {name}: {} zero crossings, from {:?} s", at.len(), at.first());
        assert!(at.len() >= 3, "no oscillation");
        let n = (at.len() - 1).min(10);
        let measured = 2.0 * (at[n] - at[0]) / n as f64;
        e[k] = (measured / want - 1.0).abs();
        row("G3 S4", name, "relative error of the period", e[k], 2e-2);

        let on = steps * 10 / 11;
        let swing = |r: std::ops::RangeInclusive<usize>| x[r].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let total = |i: usize| energy[i].iter().sum::<f64>();
        println!(
            "[20.15] G4 {name}: mechanical energy {:.4e} J/m at the start and {:.4e} five periods on, changed by \
             {:+.1} %; the centroid's swing {:.3e} m in the first half period and {:.3e} in the last",
            total(0),
            total(on),
            100.0 * (total(on) / total(0) - 1.0),
            swing(0..=steps / 11),
            swing(on..=steps)
        );
        let one = steps * 2 / 11;
        let mean = |r: std::ops::Range<usize>, k: usize| {
            energy[r.clone()].iter().map(|e| e[k]).sum::<f64>() / r.len() as f64
        };
        for (k, part) in ["the gas's kinetic", "the water's kinetic", "potential"].iter().enumerate() {
            println!(
                "[20.15] G4 {name} {part} energy, period means, J/m: {:.3e} in the first and {:.3e} in the last",
                mean(0..one, k),
                mean(steps - one..steps, k)
            );
        }
    }
    no_worse("G3 S4", "relative error of the period", e);
    Ok(())
}

/// G5: a column `a` wide and `2 a` high in a closed box of 5 a by 3 a.
#[test]
fn a_dam_break_keeps_its_volume_and_front() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (a, n) = (0.05, [60usize, 36, 1]);
    let dx = 5.0 * a / n[0] as f64;
    let hm = tank(n, [5.0 * a, 3.0 * a, dx], FLAT)?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let (steps, t_end) = (900, 3.0);
    let scale = (2.0 * G / a).sqrt();
    let dt = t_end / scale / steps as f64;
    for (key, name) in BOTH {
        let alpha = hm.c.iter().map(|c| if w64(c.x) < a && w64(c.y) < 2.0 * a { 1.0 } else { 0.0 }).collect();
        let mut vof = closed_tank_with(&gpu, &hm, &m, DOWN, "noSlip", alpha, |c| c.interface_gravity = key)?;
        vof.initialise(&gpu)?;
        let v0 = w64(vof.phase_volume(&gpu)?);
        let (mut lo, mut hi, mut fast) = (0.0f64, 1.0f64, 0.0f64);
        let mut front = Vec::new();
        for i in 1..=steps {
            vof.step(&gpu, dt as Scalar)?;
            let (l, u) = vof.alpha_bounds(&gpu)?;
            (lo, hi) = (lo.min(w64(l)), hi.max(w64(u)));
            if i % (steps / 3) == 0 {
                let al = gpu.download(&vof.alpha().f)?;
                // The last cell of the floor's row that is at least half
                // water, and linearly on to the next.
                let k = (0..n[0]).rev().find(|&k| al[k] >= 0.5).unwrap_or(0);
                let (p, q) = (w64(al[k]), if k + 1 < n[0] { w64(al[k + 1]) } else { 0.0 });
                front.push(((k as f64 + 0.5 + (p - 0.5) / (p - q)) * dx / a * 1e4).round() / 1e4);
                fast = fast.max(speeds(&gpu, &vof, &hm)?.0);
            }
        }
        let v = (w64(vof.phase_volume(&gpu)?) / v0 - 1.0).abs();
        println!(
            "[20.15] G5 {name}: front Z {front:?} at T 1, 2, 3; alpha from {lo:.3e} to 1 + {:.3e}; max |U| {fast:.3}",
            hi - 1.0
        );
        row("G5", name, "volume lost", v, if SINGLE { 1e-5 } else { 1e-12 });
    }
    Ok(())
}
