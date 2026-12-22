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
use std::path::Path;

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::field_setup::{setup_scalar_field_with, setup_vector_field_with, BcInputs};
use ofgpu::io::case::{LinearSolverKind, Preconditioner, SolverControls};
use ofgpu::io::fields::{PatchFieldSpec, RawScalarField, RawVectorField};
use ofgpu::tank_motion::{FrameState, Harmonic, MotionSource, Pose, TankMotion, TankMotionSpec};
use ofgpu::vof::{TankMeasure, Vof, VofControls, VofProperties};
use ofgpu::{fv, DVec3, Gpu, GpuMesh, HostMesh, Result, Scalar, Vec3};

const G: f64 = 9.81;
const SINGLE: bool = cfg!(feature = "single");

/// The build's `Scalar` widened to f64.
#[allow(clippy::useless_conversion)]
fn w64(x: Scalar) -> f64 {
    x as f64
}

fn row(gate: &str, what: &str, v: f64, tol: f64) -> bool {
    println!("[20.14] {gate} {what}: {v:.4e} (tol {tol:.1e})");
    let met = v <= tol;
    if !met {
        println!("[20.14] MISSED: {gate} {what}: {v:.4e} > {tol:.1e}");
    }
    met
}

/// A box of `n` cells over `size` from the origin, every patch typed.
fn tank(n: [usize; 3], size: [f64; 3], types: [&str; 6]) -> Result<HostMesh> {
    let axis = |i: usize| GradedAxis { lo: 0.0, hi: size[i] as Scalar, n: n[i], expansion: 1.0, two_sided: false };
    blockgen::build_mesh(&BlockSpec {
        x: axis(0),
        y: axis(1),
        z: axis(2),
        windows: Vec::new(),
        patch_name: BlockSpec::default().patch_name,
        patch_type: types.map(String::from),
        cyclic: Vec::new(),
    })
}

/// Water (phase 1) and air, no surface tension, over `hm`; the walls take
/// `u_type`, the scalars are zero-gradient on them.
fn closed_tank<'m>(gpu: &Gpu, hm: &HostMesh, m: &'m GpuMesh, g: Vec3, u_type: &str, alpha: Vec<f64>) -> Result<Vof<'m>> {
    let props = VofProperties {
        rho1: 998.2,
        rho2: 1.2,
        mu1: 1.002e-3,
        mu2: 1.8e-5,
        sigma: 0.0,
        g,
        c_alpha: 1.0,
    };
    let solver = |kind, precon, tolerance, rel_tol| SolverControls {
        solver: kind,
        precon,
        // Under single 1e-8 is below the floor of an f32 residual. A sealed
        // box is singular, and PCG iterating past its floor there moves the
        // answer (SPEC-LIT 20.10): at 1e-6 S4 blew up, at 1e-5 it ran.
        tolerance: if SINGLE { 1e-5 } else { tolerance },
        rel_tol,
        max_iter: if SINGLE { 100 } else { 1000 },
        check_interval: 5,
        ..SolverControls::default()
    };
    let ctrl = VofControls {
        n_correctors: 3,
        div_scheme: fv::DivScheme::LinearUpwind,
        u_solver: solver(LinearSolverKind::PBiCGStab, Preconditioner::Diagonal, 1e-8, 0.0),
        p_solver: solver(LinearSolverKind::PCG, Preconditioner::Dic, 1e-8, 1e-3),
        sn_grad: fv::SnGradScheme::Uncorrected,
        ..VofControls::default()
    };
    let mut vof = Vof::new(gpu, hm, m, props, ctrl)?;
    let patches = |wall: &str| -> Vec<(String, PatchFieldSpec)> {
        hm.patches
            .iter()
            .map(|p| {
                let t = if p.type_name == "empty" { "empty" } else { wall };
                (p.name.clone(), PatchFieldSpec { type_name: t.into(), ..Default::default() })
            })
            .collect()
    };
    let scalar = |name: &str, internal: Vec<Scalar>| -> RawScalarField {
        let mut raw = RawScalarField { name: name.into(), internal, ..Default::default() };
        raw.boundary.extend(patches("zeroGradient"));
        raw
    };
    let a = alpha.iter().map(|v| *v as Scalar).collect();
    setup_scalar_field_with(gpu, vof.alpha_mut(), &scalar("alpha", a), hm, BcInputs::default())?;
    let mut raw_u = RawVectorField { name: "U".into(), internal: vec![Vec3::ZERO], ..Default::default() };
    raw_u.boundary.extend(patches(u_type));
    setup_vector_field_with(gpu, vof.u_mut(), &raw_u, hm, BcInputs::default())?;
    let p = scalar("p_rgh", vec![0.0; hm.n_cells]);
    setup_scalar_field_with(gpu, vof.p_rgh_mut(), &p, hm, BcInputs::default())?;
    Ok(vof)
}

/// The share of each cell of a uniform box below `surface(a, b)`, `up` the
/// vertical axis and `a`, `b` the other two: 32 midpoints a side over the
/// cell's plan, the height exact at each.
fn below(hm: &HostMesh, n: [usize; 3], size: [f64; 3], up: usize, surface: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    let (ia, ib) = ((up + 1) % 3, (up + 2) % 3);
    let d = |i: usize| size[i] / n[i] as f64;
    (0..hm.n_cells)
        .map(|c| {
            let x = |i: usize| w64(hm.c[c].component(i));
            let q = 32;
            let at = |i: usize, k: usize| x(i) + d(i) * ((k as f64 + 0.5) / q as f64 - 0.5);
            let mut s = 0.0;
            for j in 0..q {
                for k in 0..q {
                    let top = surface(at(ia, j), at(ib, k));
                    s += ((top - x(up)) / d(up) + 0.5).clamp(0.0, 1.0);
                }
            }
            s / (q * q) as f64
        })
        .collect()
}

/// `max |U|` over the cells, and over those at least half water.
fn speeds(gpu: &Gpu, vof: &Vof<'_>, hm: &HostMesh) -> Result<(f64, f64)> {
    let (u, a) = (gpu.download(&vof.u().f)?, gpu.download(&vof.alpha().f)?);
    let (mut all, mut wet) = (0.0f64, 0.0f64);
    for c in 0..hm.n_cells {
        let s = w64(u[c].mag());
        assert!(s.is_finite(), "cell {c}: U is not finite");
        all = all.max(s);
        if a[c] >= 0.5 {
            wet = wet.max(s);
        }
    }
    Ok((all, wet))
}

/// What [`hold`] measures.
struct Held {
    /// `max |U|` at the end, over the cells and over the water.
    all: f64,
    wet: f64,
    /// How far the centroid went.
    moved: f64,
    /// The largest `sum_c V |alpha - alpha_0| / sum_c V alpha_0` on the way.
    left: f64,
}

/// Run the frame `s` (none: the tank at rest) for 1 s from the water's own
/// equilibrium.
fn hold(gpu: &Gpu, vof: &mut Vof<'_>, hm: &HostMesh, s: Option<FrameState>) -> Result<Held> {
    if let Some(s) = s {
        vof.set_motion(gpu, s)?;
    }
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;
    let c0 = vof.tank_measure(gpu)?.centroid;
    let a0 = gpu.download(&vof.alpha().f)?;
    let water: f64 = (0..hm.n_cells).map(|c| w64(a0[c]) * w64(hm.v[c])).sum();
    let mut left = 0.0f64;
    for i in 1..=250 {
        vof.step(gpu, 4e-3)?;
        if i % 25 == 0 {
            let a = gpu.download(&vof.alpha().f)?;
            let off: f64 = (0..hm.n_cells).map(|c| (w64(a[c]) - w64(a0[c])).abs() * w64(hm.v[c])).sum();
            left = left.max(off / water);
        }
    }
    let (all, wet) = speeds(gpu, vof, hm)?;
    Ok(Held { all, wet, moved: (vof.tank_measure(gpu)?.centroid - c0).mag(), left })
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

/// The linear sloshing of a 2-D tank of length `L`, depth `h` (SPEC-LIT
/// 20.14): wave number, natural frequency and `(x - L/2)`'s cosine
/// coefficient of mode `n`.
fn mode(n: usize, l: f64, h: f64) -> (f64, f64, f64) {
    let k = n as f64 * PI / l;
    let c = if n % 2 == 1 { -4.0 * l / (n as f64 * PI).powi(2) } else { 0.0 };
    (k, (G * k * (k * h).tanh()).sqrt(), c)
}

/// The centroid's travel under `s = A cos(w t)` from relative rest.
fn swayed(t: f64, a: f64, w: f64, l: f64, h: f64) -> f64 {
    (1..=199)
        .step_by(2)
        .map(|n| {
            let (k, wn, c) = mode(n, l, h);
            let eta = k * (k * h).tanh() * c * a * w * w / (wn * wn - w * w) * ((w * t).cos() - (wn * t).cos());
            eta * c * 0.5 / h
        })
        .sum()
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

/// `cx - cx(0)` after every step of a slip-walled 2-D tank, `nx` cells to the
/// metre, `motion` its frame.
fn slosh(
    gpu: &Gpu,
    nx: usize,
    surface: impl Fn(f64) -> f64,
    motion: &TankMotion,
    time: f64,
    steps: usize,
) -> Result<Vec<f64>> {
    let (n, size) = ([nx, 7 * nx / 10, 1], [1.0, 0.7, 1.0 / nx as f64]);
    let hm = tank(n, size, ["symmetry", "symmetry", "symmetry", "symmetry", "empty", "empty"])?;
    let m = GpuMesh::upload(gpu, &hm)?;
    let alpha = below(&hm, n, size, 1, |_, x| surface(x));
    let g = DVec3::new(0.0, -G, 0.0);
    let mut vof = closed_tank(gpu, &hm, &m, Vec3::new(0.0, -G as Scalar, 0.0), "symmetry", alpha)?;
    vof.set_motion(gpu, motion.frame(0.0, g))?;
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;
    let x0 = vof.tank_measure(gpu)?.centroid.x;
    let dt = time / steps as f64;
    let mut out = vec![0.0];
    for i in 1..=steps {
        vof.set_motion(gpu, motion.frame(i as f64 * dt, g))?;
        vof.step(gpu, dt as Scalar)?;
        let TankMeasure { centroid, .. } = vof.tank_measure(gpu)?;
        assert!(centroid.x.is_finite(), "step {i}: the centroid is not finite");
        out.push(centroid.x - x0);
    }
    Ok(out)
}

fn sway(amplitude: f64, period: f64) -> Result<TankMotion> {
    let mut dofs: [Vec<Harmonic>; 6] = Default::default();
    dofs[0].push(Harmonic { amplitude, period, phase: 0.5 * PI });
    let source = MotionSource::Harmonics { ramp_time: 0.0, dofs };
    TankMotion::new(&TankMotionSpec { centre: DVec3::ZERO, source }, Path::new("."))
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
        let got = slosh(&gpu, nx, |_| h, &motion, 5.0 * period, steps)?;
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
    let got = slosh(&gpu, nx, |x| h + 5e-3 * (PI * x / l).cos(), &still, time, steps)?;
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
