// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 20.14 (SLO-01) - the tank frame of `ofgpu-vof`, through the public
//! API, in both builds. Water and air in a closed box:
//!
//! * S1 - a tank under a steady acceleration `a` holds the plane tilted by
//!   `atan(a/g)`; S5 - the interface area measured on that plane;
//! * S2 - a tank turning steadily about the vertical holds the paraboloid
//!   `z = z0 + W^2 rho^2/(2 g)`, and does not without the centrifugal term;
//! * S3 - a forced sway against the linear potential solution, on two meshes;
//! * S4 - the period of a free oscillation, `w_1^2 = g k_1 tanh(k_1 h)`.
//!
//! Every closed form is derived in SPEC-LIT 20.14. A row that misses prints
//! `[20.14] MISSED` and the test goes on; what fails a test is a run that
//! stops, a non-finite field, S1 differing from the case with its gravity
//! tilted by hand, and S2 without its rotation holding the paraboloid too. A
//! machine without a card passes vacuously.
//!
//! No GPL-licensed source was consulted.

use std::f64::consts::PI;

use ofgpu::tank_motion::{FrameState, Pose};
use ofgpu::vof_interface_gravity::InterfaceGravity::Mixture;
use ofgpu::{DVec3, Gpu, GpuMesh, Result, Scalar, Vec3};

#[path = "shared/vof_tank_cases.rs"]
mod tank_cases;
use tank_cases::*;

fn row(gate: &str, what: &str, v: f64, tol: f64) -> bool {
    println!("[20.14] {gate} {what}: {v:.4e} (tol {tol:.1e})");
    let met = v <= tol;
    if !met {
        println!("[20.14] MISSED: {gate} {what}: {v:.4e} > {tol:.1e}");
    }
    met
}

/// S1: under a steady acceleration `a` along `+x` the water rests on the plane
/// `y = h - (a/g)(x - L/2)`. S5: the area `tank_measure` gives that plane.
#[test]
fn a_steady_acceleration_holds_the_tilted_plane() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (n, size, a) = ([50, 40, 1], [1.0, 0.8, 0.02], 0.2 * G);
    let hm = tank(n, size, ["wall", "wall", "wall", "wall", "empty", "empty"])?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    // `below`'s axes for up = y: a is z, b is x.
    let alpha = below(&hm, n, size, 1, |_, x| 0.4 - a / G * (x - 0.5));
    let g = DVec3::new(0.0, -G, 0.0);
    let mut vof = closed_tank(&gpu, &hm, &m, Vec3::new(0.0, -G as Scalar, 0.0), "noSlip", alpha.clone())?;
    let s = FrameState::new(&Pose { ddq: [a, 0.0, 0.0, 0.0, 0.0, 0.0], ..Pose::default() }, g, DVec3::ZERO);

    let area = vof.tank_measure(&gpu)?.interface_area;
    let exact = size[2] * (1.0 + (a / G).powi(2)).sqrt();
    let h = hold(&gpu, &mut vof, &hm, Some(s))?;
    row("S1", "max |U| after 1 s, m/s", h.all, 2e-2 * G.sqrt());
    row("S1", "centroid shift over L", h.moved, 1e-3);
    println!("[20.14] S1 max |U| in the water {:.4e} m/s, water out of place {:.3e}", h.wet, h.left);
    // The same plane under a gravity tilted by hand and no motion: what of the
    // speed above is the solver's own on a surface oblique to its mesh.
    let tilted = Vec3::new(-a as Scalar, -G as Scalar, 0.0);
    let c = hold(&gpu, &mut closed_tank(&gpu, &hm, &m, tilted, "noSlip", alpha)?, &hm, None)?;
    println!("[20.14] S1 at rest under the tilted gravity: max |U| {:.4e} m/s, centroid {:.4e}", c.all, c.moved);
    assert!(c.all == h.all && c.moved == h.moved, "the frame is not the gravity it stands for");
    println!("[20.14] S5 interface area {area:.6e} m^2 against {exact:.6e}");
    row("S5", "relative error of the area", (area / exact - 1.0).abs(), 5e-2);
    Ok(())
}

/// S2: a box turning at a steady `W` about its vertical axis holds the
/// paraboloid; without the centrifugal force it does not.
#[test]
fn a_steady_rotation_holds_the_paraboloid() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (n, l, w) = ([20usize; 3], 0.4, 3.8);
    let size = [l; 3];
    let hm = tank(n, size, ["wall"; 6])?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let centre = DVec3::new(0.5 * l, 0.5 * l, 0.0);
    let surface = |x: f64, y: f64| 0.17 + w * w * ((x - centre.x).powi(2) + (y - centre.y).powi(2)) / (2.0 * G);
    let g = DVec3::new(0.0, 0.0, -G);
    let mut pose = Pose::default();
    pose.dq[5] = w;
    let turning = FrameState::new(&pose, g, centre);
    let mut left = [0.0f64; 2];
    for (k, (name, s)) in
        [("S2", turning), ("S2 without the rotation", FrameState { omega: DVec3::ZERO, ..turning })].into_iter().enumerate()
    {
        let alpha = below(&hm, n, size, 2, surface);
        let mut vof = closed_tank(&gpu, &hm, &m, Vec3::new(0.0, 0.0, -G as Scalar), "noSlip", alpha)?;
        let h = hold(&gpu, &mut vof, &hm, Some(s))?;
        row(name, "max |U| after 1 s, m/s", h.all, 2e-2 * (G * l).sqrt());
        row(name, "centroid shift over L", h.moved / l, 1e-3);
        println!("[20.14] {name}: max |U| in the water {:.4e} m/s, water out of place {:.3e}", h.wet, h.left);
        left[k] = h.left;
    }
    assert!(left[1] > 5.0 * left[0], "the paraboloid stood without the force that holds it: {left:?}");
    Ok(())
}

/// S3's closed form: its own equation of motion, and the quasi-static limit
/// `eta = -s'' (x - L/2)/g`.
#[test]
fn the_sway_solution_satisfies_its_equation_and_its_limit() {
    let (l, h, a) = (1.0, 0.5, 2e-3);
    let (_, w1, _) = mode(1, l, h);
    let w = 1e-3 * w1;
    for x in [0.1, 0.35, 0.8] {
        // The forced part alone, s'' = -A w^2 at t = 0.
        let eta: f64 = (1..=20001)
            .step_by(2)
            .map(|n| {
                let (k, wn, c) = mode(n, l, h);
                k * (k * h).tanh() * c * a * w * w / (wn * wn - w * w) * (k * x).cos()
            })
            .sum();
        let want = a * w * w * (x - 0.5 * l) / G;
        assert!((eta / want - 1.0).abs() < 1e-3, "x = {x}: {eta:e} against {want:e}");
    }
    let (k, wn, c) = mode(1, l, h);
    let (w, f) = (0.8 * wn, k * (k * h).tanh() * c);
    let eta = |t: f64| f * a * w * w / (wn * wn - w * w) * ((w * t).cos() - (wn * t).cos());
    for t in [0.4, 1.7, 3.1] {
        let d = 1e-4;
        let acc = (eta(t + d) - 2.0 * eta(t) + eta(t - d)) / (d * d);
        let rhs = f * a * w * w * (w * t).cos();
        assert!((acc + wn * wn * eta(t) - rhs).abs() < 1e-6 * f.abs() * a * w * w * 100.0, "t = {t}");
    }
}

/// S3: a sway of 2 mm at 0.8 of the first natural frequency, over five
/// periods, on two meshes.
#[test]
fn a_forced_sway_follows_the_potential_solution() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (l, h, a) = (1.0, 0.5, 2e-3);
    let w = 0.8 * mode(1, l, h).1;
    let period = 2.0 * PI / w;
    let motion = sway(a, period)?;
    for (nx, steps) in [(50, 800), (100, 800)] {
        let clock = std::time::Instant::now();
        let got = slosh(&gpu, nx, |_| h, &motion, 5.0 * period, steps, Mixture, |_, _| Ok(()))?;
        let want: Vec<f64> = (0..=steps).map(|i| swayed(5.0 * period * i as f64 / steps as f64, a, w, l, h)).collect();
        let peak = want.iter().fold(0.0f64, |p, v| p.max(v.abs()));
        let rms = (got.iter().zip(&want).map(|(p, q)| (p - q).powi(2)).sum::<f64>() / got.len() as f64).sqrt();
        let top = got.iter().fold(0.0f64, |p, v| p.max(v.abs()));
        println!(
            "[20.14] S3 dx {} cm: peak centroid travel {top:.4e} m against {peak:.4e}, {steps} steps in {:.0} s",
            100.0 / nx as f64,
            clock.elapsed().as_secs_f64()
        );
        row("S3", &format!("dx {} cm, RMS over the peak", 100.0 / nx as f64), rms / peak, 5e-2);
    }
    Ok(())
}

/// S4: the first mode let go from 5 mm, its period from the centroid's zero
/// crossings over five periods.
#[test]
fn a_free_oscillation_has_the_linear_period() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (l, h) = (1.0, 0.5);
    let want = 2.0 * PI / mode(1, l, h).1;
    let still = sway(0.0, 1.0)?;
    let (nx, steps) = (50, 800);
    let time = 5.5 * want;
    let got = slosh(&gpu, nx, |x| h + 5e-3 * (PI * x / l).cos(), &still, time, steps, Mixture, |_, _| Ok(()))?;
    // The centroid starts at its extreme, eta c_1/(2 h) from the middle.
    let rest = 5e-3 * mode(1, l, h).2 * 0.5 / h;
    let x: Vec<f64> = got.iter().map(|v| v + rest).collect();
    let dt = time / steps as f64;
    let at: Vec<f64> = (0..steps)
        .filter(|&i| x[i] * x[i + 1] < 0.0)
        .map(|i| dt * (i as f64 + x[i] / (x[i] - x[i + 1])))
        .collect();
    println!("[20.14] S4: {} zero crossings, from {:?} s", at.len(), at.first());
    assert!(at.len() >= 3, "no oscillation");
    let k = (at.len() - 1).min(10);
    let measured = 2.0 * (at[k] - at[0]) / k as f64;
    println!("[20.14] S4: period {measured:.5} s against {want:.5} over {k} half periods");
    row("S4", "relative error of the period", (measured / want - 1.0).abs(), 2e-2);
    Ok(())
}
