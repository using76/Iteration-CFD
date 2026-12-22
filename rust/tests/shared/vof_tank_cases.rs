// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Water and air in a closed box, for the gates of SPEC-LIT 20.14
//! (`tests/vof_motion.rs`) and 20.15 (`tests/vof_interface_gravity.rs`): the
//! mesh, the solver's settings in both builds, the water below a surface, a
//! run from rest and the linear sloshing of a 2-D tank.
//!
//! No GPL-licensed source was consulted.
#![allow(dead_code)]

use std::f64::consts::PI;
use std::path::Path;

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::field_setup::{setup_scalar_field_with, setup_vector_field_with, BcInputs};
use ofgpu::io::case::{LinearSolverKind, Preconditioner, SolverControls};
use ofgpu::io::fields::{PatchFieldSpec, RawScalarField, RawVectorField};
use ofgpu::tank_motion::{FrameState, Harmonic, MotionSource, TankMotion, TankMotionSpec};
use ofgpu::vof::{TankMeasure, Vof, VofControls, VofProperties};
use ofgpu::vof_interface_gravity::InterfaceGravity;
use ofgpu::{fv, DVec3, Gpu, GpuMesh, HostMesh, Result, Scalar, Vec3};

pub const G: f64 = 9.81;
pub const SINGLE: bool = cfg!(feature = "single");

/// The build's `Scalar` widened to f64.
#[allow(clippy::useless_conversion)]
pub fn w64(x: Scalar) -> f64 {
    x as f64
}

/// A box of `n` cells over `size` from the origin, every patch typed.
pub fn tank(n: [usize; 3], size: [f64; 3], types: [&str; 6]) -> Result<HostMesh> {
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
pub fn closed_tank<'m>(gpu: &Gpu, hm: &HostMesh, m: &'m GpuMesh, g: Vec3, u_type: &str, alpha: Vec<f64>) -> Result<Vof<'m>> {
    closed_tank_with(gpu, hm, m, g, u_type, alpha, |_| {})
}

/// [`closed_tank`] with its controls edited by `with`.
pub fn closed_tank_with<'m>(
    gpu: &Gpu,
    hm: &HostMesh,
    m: &'m GpuMesh,
    g: Vec3,
    u_type: &str,
    alpha: Vec<f64>,
    with: impl FnOnce(&mut VofControls),
) -> Result<Vof<'m>> {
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
    let mut ctrl = VofControls {
        n_correctors: 3,
        div_scheme: fv::DivScheme::LinearUpwind,
        u_solver: solver(LinearSolverKind::PBiCGStab, Preconditioner::Diagonal, 1e-8, 0.0),
        p_solver: solver(LinearSolverKind::PCG, Preconditioner::Dic, 1e-8, 1e-3),
        sn_grad: fv::SnGradScheme::Uncorrected,
        ..VofControls::default()
    };
    with(&mut ctrl);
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
pub fn below(hm: &HostMesh, n: [usize; 3], size: [f64; 3], up: usize, surface: impl Fn(f64, f64) -> f64) -> Vec<f64> {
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
pub fn speeds(gpu: &Gpu, vof: &Vof<'_>, hm: &HostMesh) -> Result<(f64, f64)> {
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
pub struct Held {
    /// `max |U|` at the end, over the cells and over the water.
    pub all: f64,
    pub wet: f64,
    /// How far the centroid went.
    pub moved: f64,
    /// The largest `sum_c V |alpha - alpha_0| / sum_c V alpha_0` on the way.
    pub left: f64,
}

/// Run the frame `s` (none: the tank at rest) for 1 s from the water's own
/// equilibrium.
pub fn hold(gpu: &Gpu, vof: &mut Vof<'_>, hm: &HostMesh, s: Option<FrameState>) -> Result<Held> {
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

/// The linear sloshing of a 2-D tank of length `L`, depth `h` (SPEC-LIT
/// 20.14): wave number, natural frequency and `(x - L/2)`'s cosine
/// coefficient of mode `n`.
pub fn mode(n: usize, l: f64, h: f64) -> (f64, f64, f64) {
    let k = n as f64 * PI / l;
    let c = if n % 2 == 1 { -4.0 * l / (n as f64 * PI).powi(2) } else { 0.0 };
    (k, (G * k * (k * h).tanh()).sqrt(), c)
}

/// The centroid's travel under `s = A cos(w t)` from relative rest.
pub fn swayed(t: f64, a: f64, w: f64, l: f64, h: f64) -> f64 {
    (1..=199)
        .step_by(2)
        .map(|n| {
            let (k, wn, c) = mode(n, l, h);
            let eta = k * (k * h).tanh() * c * a * w * w / (wn * wn - w * w) * ((w * t).cos() - (wn * t).cos());
            eta * c * 0.5 / h
        })
        .sum()
}

/// `cx - cx(0)` after every step of a slip-walled 2-D tank, `nx` cells to the
/// metre, `motion` its frame; `each` sees the start and every step.
pub fn slosh(
    gpu: &Gpu,
    nx: usize,
    surface: impl Fn(f64) -> f64,
    motion: &TankMotion,
    time: f64,
    steps: usize,
    gravity: InterfaceGravity,
    mut each: impl FnMut(&Vof<'_>, &HostMesh) -> Result<()>,
) -> Result<Vec<f64>> {
    let (n, size) = ([nx, 7 * nx / 10, 1], [1.0, 0.7, 1.0 / nx as f64]);
    let hm = tank(n, size, ["symmetry", "symmetry", "symmetry", "symmetry", "empty", "empty"])?;
    let m = GpuMesh::upload(gpu, &hm)?;
    let alpha = below(&hm, n, size, 1, |_, x| surface(x));
    let g = DVec3::new(0.0, -G, 0.0);
    let down = Vec3::new(0.0, -G as Scalar, 0.0);
    let mut vof = closed_tank_with(gpu, &hm, &m, down, "symmetry", alpha, |c| c.interface_gravity = gravity)?;
    vof.set_motion(gpu, motion.frame(0.0, g))?;
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;
    let x0 = vof.tank_measure(gpu)?.centroid.x;
    each(&vof, &hm)?;
    let dt = time / steps as f64;
    let mut out = vec![0.0];
    for i in 1..=steps {
        vof.set_motion(gpu, motion.frame(i as f64 * dt, g))?;
        vof.step(gpu, dt as Scalar)?;
        let TankMeasure { centroid, .. } = vof.tank_measure(gpu)?;
        assert!(centroid.x.is_finite(), "step {i}: the centroid is not finite");
        out.push(centroid.x - x0);
        each(&vof, &hm)?;
    }
    Ok(out)
}

pub fn sway(amplitude: f64, period: f64) -> Result<TankMotion> {
    let mut dofs: [Vec<Harmonic>; 6] = Default::default();
    dofs[0].push(Harmonic { amplitude, period, phase: 0.5 * PI });
    let source = MotionSource::Harmonics { ramp_time: 0.0, dofs };
    TankMotion::new(&TankMotionSpec { centre: DVec3::ZERO, source }, Path::new("."))
}
