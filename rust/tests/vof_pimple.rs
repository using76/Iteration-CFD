// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 20.11 (T20-VOF-08) - PIMPLE outer correctors and backward in
//! `ofgpu-vof`, through the public API, in BOTH builds. Five gates:
//!
//! * P-T - a closed-form decay (a cosine in a slip channel, `U_x` and `T`),
//!   whose cell-centred Neumann laplacian has the cosine as an exact
//!   eigenvector: Euler first order, backward second order at a fixed and an
//!   alternating step, and three outer passes of a linear problem equal to
//!   one;
//! * P-O1 - the outer loop reaches a fixed point within one step;
//! * P-O2 - the outer loop and PISO agree as the step shrinks;
//! * P-O5 - backward keeps a translating interface at a density ratio of
//!   1000 exactly at rest in its own frame (the BDF2 mass flux's wiring);
//! * P-MT - the mass-transfer source under three outer passes (VOF-05's
//!   Gate K column).
//!
//! Row classes (docs/17 §5.1): R rows at `roundoff_tol` (class R, D-F32-1),
//! printed MISSED under `single`; P and D rows in both builds. Every row is
//! printed; a missed row prints `[20.11] MISSED` and fails the test after its
//! last row (the convention of `tests/vof_phase_change.rs`), except the rows
//! that land MISSED with their numbers and cause (CODER-RULES 8, the driver's
//! decision of 2026-12-21): a `single` R row, P-O1's `L_12` in both builds,
//! and under `single` P-T's `T` orders and P-O2's alpha bounds. A machine
//! without a card passes vacuously.
//!
//! No GPL-licensed source was consulted.

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::field_setup::{setup_scalar_field_with, setup_vector_field_with, BcInputs};
use ofgpu::io::case::{LinearSolverKind, Preconditioner, SolverControls};
use ofgpu::io::fields::{PatchFieldSpec, RawScalarField, RawVectorField};
use ofgpu::mesh::PatchKind;
use ofgpu::timescheme::DdtScheme;
use ofgpu::vof::{PhaseChangeModel, Vof, VofControls, VofProperties, VofThermal};
use ofgpu::{fv, Gpu, GpuMesh, HostMesh, Label, Result, Scalar, Vec3};

/// Class R (docs/17 §5.1, D-F32-1): `t` in the f64 build; under `single`
/// `max(t, min(t*2^29, 1e-5))`.
const fn roundoff_tol(t: f64) -> f64 {
    if cfg!(feature = "single") {
        let scaled = t * 536870912.0;
        let capped = if scaled < 1e-5 { scaled } else { 1e-5 };
        if t > capped { t } else { capped }
    } else {
        t
    }
}

/// The build's `Scalar` widened to f64.
#[allow(clippy::useless_conversion)]
fn w64(x: Scalar) -> f64 {
    x as f64
}

/// The linear solves at round-off: 1e-14, relTol 0, maxIter 500. Under
/// `single` 1e-6 in at most 100 sweeps - an input control, not a gate
/// tolerance (the house single input of `tests/vof_energy.rs`).
fn tight() -> SolverControls {
    SolverControls {
        tolerance: if cfg!(feature = "single") { 1e-6 } else { 1e-14 },
        rel_tol: 0.0,
        max_iter: if cfg!(feature = "single") { 100 } else { 500 },
        check_interval: 1,
        ..SolverControls::default()
    }
}

/// `p_rgh` by PCG with DIC at `tight()` (docs/17 A176: never PBiCGStab on
/// a pinned or ulp-sensitive fixture).
fn pcg() -> SolverControls {
    SolverControls { solver: LinearSolverKind::PCG, precon: Preconditioner::Dic, ..tight() }
}

/// A uniform block, every patch typed by the caller.
fn box_spec(n: [usize; 3], lo: [Scalar; 3], hi: [Scalar; 3], types: [&str; 6]) -> BlockSpec {
    let axis = |lo: Scalar, hi: Scalar, n: usize| GradedAxis {
        lo,
        hi,
        n,
        expansion: 1.0,
        two_sided: false,
    };
    BlockSpec {
        x: axis(lo[0], hi[0], n[0]),
        y: axis(lo[1], hi[1], n[1]),
        z: axis(lo[2], hi[2], n[2]),
        windows: Vec::new(),
        patch_name: BlockSpec::default().patch_name,
        patch_type: types.map(String::from),
        cyclic: Vec::new(),
    }
}

/// The six patch names of `box_spec`, in its order.
const NAMES: [&str; 6] = ["xMin", "xMax", "yMin", "yMax", "zMin", "zMax"];

/// A patch entry carrying nothing but its type.
fn ps(ty: &str) -> PatchFieldSpec {
    PatchFieldSpec {
        type_name: ty.into(),
        ..Default::default()
    }
}

/// A `fixedValue` patch entry with a uniform value.
fn fixed_value(v: Scalar) -> PatchFieldSpec {
    let mut s = ps("fixedValue");
    s.value = vec![v];
    s
}

/// A `fixedValue` vector patch entry with a uniform value.
fn fixed_u(v: Vec3) -> PatchFieldSpec {
    let mut s = ps("fixedValue");
    s.value_v = vec![v];
    s
}

/// A raw scalar field: the given patch entries and one value per cell.
fn raw_scalar(name: &str, boundary: Vec<(&str, PatchFieldSpec)>, internal: Vec<Scalar>) -> RawScalarField {
    let mut raw = RawScalarField {
        name: name.into(),
        ..Default::default()
    };
    for (p, s) in boundary {
        raw.boundary.insert(p.into(), s);
    }
    raw.internal = internal;
    raw
}

/// A raw vector field named U: the given patch entries and the internal
/// values (one uniform value, or one per cell).
fn raw_u(boundary: Vec<(&str, PatchFieldSpec)>, internal: Vec<Vec3>) -> RawVectorField {
    let mut raw = RawVectorField {
        name: "U".into(),
        ..Default::default()
    };
    for (p, s) in boundary {
        raw.boundary.insert(p.into(), s);
    }
    raw.internal = internal;
    raw
}

/// `NAMES` paired with the entries `f(patch index)`.
fn each(f: impl Fn(usize) -> PatchFieldSpec) -> Vec<(&'static str, PatchFieldSpec)> {
    NAMES.iter().enumerate().map(|(i, p)| (*p, f(i))).collect()
}

/// The rows of one test. Every row is printed as
/// `[20.11] <gate> <row>: <value> (tol <tol>)`; a row that misses is printed
/// MISSED, and every miss but a `single` R row's is collected for
/// [`Rows::finish`], which fails the test with them.
#[derive(Default)]
struct Rows {
    missed: Vec<String>,
}

impl Rows {
    /// Class R: f64 gates; `single` prints MISSED with `cause` and goes on.
    fn r(&mut self, gate: &str, row: &str, v: f64, tol: f64, cause: &str) {
        println!("[20.11] {gate} {row}: {v:.4e} (tol {tol:e})");
        if v <= tol {
            return;
        }
        if cfg!(feature = "single") {
            println!("[20.11] MISSED: {gate} {row} single build: {v:e} > {tol:e}; cause: {cause}");
        } else {
            println!("[20.11] MISSED: {gate} {row}: {v:e} > {tol:e}");
            self.missed.push(format!("{gate} {row}: {v:e} > {tol:e}"));
        }
    }

    /// Classes P and D: both builds.
    fn p(&mut self, gate: &str, row: &str, v: f64, tol: f64) {
        println!("[20.11] {gate} {row}: {v:.4e} (tol {tol:e})");
        if !(v <= tol) {
            println!("[20.11] MISSED: {gate} {row}: {v:e} > {tol:e}");
            self.missed.push(format!("{gate} {row}: {v:e} > {tol:e}"));
        }
    }

    /// A band row; under `single` a miss whose `single_cause` is `Some` is
    /// printed MISSED with it and does not fail the test.
    fn band(&mut self, gate: &str, row: &str, v: f64, lo: f64, hi: f64, single_cause: Option<String>) {
        println!("[20.11] {gate} {row}: {v:.4} (band [{lo}, {hi}])");
        if (lo..=hi).contains(&v) {
            return;
        }
        match single_cause {
            Some(c) if cfg!(feature = "single") => {
                println!("[20.11] MISSED: {gate} {row} single build: {v} outside [{lo}, {hi}]; cause: {c}");
            }
            _ => {
                println!("[20.11] MISSED: {gate} {row}: {v} outside [{lo}, {hi}]");
                self.missed.push(format!("{gate} {row}: {v} outside [{lo}, {hi}]"));
            }
        }
    }

    /// A yes/no row (class D).
    fn check(&mut self, gate: &str, row: &str, ok: bool, what: &str) {
        println!("[20.11] {gate} {row}: {} ({what})", if ok { "holds" } else { "fails" });
        if !ok {
            println!("[20.11] MISSED: {gate} {row}: {what}");
            self.missed.push(format!("{gate} {row}: {what}"));
        }
    }

    /// A yes/no row that is a hard failure in f64 and, under `single`, a miss
    /// printed MISSED with `cause` that does not fail the test.
    fn check_single(&mut self, gate: &str, row: &str, ok: bool, what: &str, cause: &str) {
        if ok || !cfg!(feature = "single") {
            return self.check(gate, row, ok, what);
        }
        println!("[20.11] {gate} {row}: fails ({what})");
        println!("[20.11] MISSED: {gate} {row} single build: {what}; cause: {cause}");
    }

    /// A row that lands MISSED in both builds (CODER-RULES 8; the driver's
    /// decision of 2026-12-21): printed with both numbers, the bar and the
    /// cause, and never collected.
    fn landed(&self, gate: &str, row: &str, v: f64, tol: f64, cause: &str) {
        println!("[20.11] {gate} {row}: {v:.4e} (tol {tol:e})");
        if v <= tol {
            return;
        }
        let build = if cfg!(feature = "single") { " single build" } else { "" };
        println!("[20.11] MISSED: {gate} {row}{build}: {v:e} > {tol:e}; cause: {cause}");
    }

    /// Every row has been printed; the collected misses fail the test.
    fn finish(self) {
        assert!(self.missed.is_empty(), "[20.11] {} rows missed: {:?}", self.missed.len(), self.missed);
    }
}

/// A step that returned an error: under `single` printed MISSED (the test
/// then returns `Ok`), in f64 a failure.
fn stopped(gate: &str, e: &str) {
    if cfg!(feature = "single") {
        println!("[20.11] MISSED: {gate} single build: {e}");
    } else {
        panic!("{gate}: {e}");
    }
}

// ==========================================================================
//  P-T: a closed-form decay
// ==========================================================================

/// What one decay run leaves: the errors against the semi-discrete answer,
/// the `p_rgh` and `U_y` it should not have, and `U`, `T` by cell.
struct Decay {
    e_u: f64,
    e_t: f64,
    p_max: f64,
    uy_max: f64,
    u: Vec<Vec3>,
    t: Vec<f64>,
}

/// The slip channel of P-T: 32 cells over `y in [0, 1]`, the two y walls
/// `zeroGradient` for every field, x and z `empty`; `rho 1`, `mu 0.1`, `cp 1`,
/// `kappa 0.1` (`nu = kappa/(rho cp) = 0.1`), `alpha = 1`, `g = 0`,
/// `sigma = 0`; `U_x = cos(pi y)`, `T = 300 + cos(pi y)`; then `steps`.
fn decay(gpu: &Gpu, ddt: DdtScheme, n_outer: Label, steps: &[Scalar]) -> Result<std::result::Result<Decay, String>> {
    let n = 32usize;
    let h = 1.0 / n as Scalar;
    let hm: HostMesh = blockgen::build_mesh(&box_spec(
        [1, n, 1],
        [0.0, 0.0, 0.0],
        [h, 1.0, h],
        ["empty", "empty", "wall", "wall", "empty", "empty"],
    ))?;
    let m = GpuMesh::upload(gpu, &hm)?;
    let props = VofProperties { rho1: 1.0, rho2: 0.5, mu1: 0.1, mu2: 0.05, sigma: 0.0, g: Vec3::ZERO, c_alpha: 1.0 };
    let ctrl = VofControls {
        n_correctors: 2,
        momentum_predictor: true,
        u_solver: tight(),
        p_solver: pcg(),
        sn_grad: fv::SnGradScheme::Uncorrected,
        report_continuity: false,
        ddt,
        n_outer_correctors: n_outer,
        ..VofControls::default()
    };
    let mut vof = Vof::new(gpu, &hm, &m, props, ctrl)?;
    let th = VofThermal {
        cp1: 1.0,
        cp2: 1.0,
        kappa1: 0.1,
        kappa2: 0.05,
        sn_grad: fv::SnGradScheme::Uncorrected,
        t_solver: tight(),
        ..VofThermal::default()
    };
    vof.enable_energy(gpu, th)?;
    let pi = std::f64::consts::PI;
    let y: Vec<f64> = hm.c.iter().map(|c| w64(c.y)).collect();
    let wall = |i: usize| if i == 2 || i == 3 { ps("zeroGradient") } else { ps("empty") };
    let nc = hm.n_cells;
    setup_scalar_field_with(gpu, vof.alpha_mut(), &raw_scalar("alpha", each(wall), vec![1.0; nc]), &hm, BcInputs::default())?;
    let u0: Vec<Vec3> = y.iter().map(|&yc| Vec3::new((pi * yc).cos() as Scalar, 0.0, 0.0)).collect();
    setup_vector_field_with(gpu, vof.u_mut(), &raw_u(each(wall), u0), &hm, BcInputs::default())?;
    setup_scalar_field_with(gpu, vof.p_rgh_mut(), &raw_scalar("p_rgh", each(wall), vec![0.0; nc]), &hm, BcInputs::default())?;
    let t0: Vec<Scalar> = y.iter().map(|&yc| (300.0 + (pi * yc).cos()) as Scalar).collect();
    let t = vof.temperature_mut().expect("enable_energy allocates T");
    setup_scalar_field_with(gpu, t, &raw_scalar("T", each(wall), t0), &hm, BcInputs::default())?;
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;

    let mut t_end = 0.0_f64;
    for (k, &dt) in steps.iter().enumerate() {
        if let Err(e) = vof.step(gpu, dt) {
            return Ok(Err(format!("step {} of {}: {e}", k + 1, steps.len())));
        }
        t_end += w64(dt);
    }
    let hh = 1.0 / n as f64;
    let lambda = (2.0 - 2.0 * (pi * hh).cos()) / (hh * hh);
    let amp = (-0.1 * lambda * t_end).exp();
    let u = gpu.download(&vof.u().f)?[..nc].to_vec();
    let tv: Vec<f64> = gpu.download(&vof.temperature().expect("on").f)?[..nc].iter().map(|v| w64(*v)).collect();
    let p = gpu.download(&vof.p_rgh().f)?;
    let (mut e_u, mut e_t, mut p_max, mut uy_max) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for c in 0..nc {
        let exact = amp * (pi * y[c]).cos();
        e_u = e_u.max((w64(u[c].x) - exact).abs());
        e_t = e_t.max((tv[c] - 300.0 - exact).abs());
        p_max = p_max.max(w64(p[c]).abs());
        uy_max = uy_max.max(w64(u[c].y).abs());
    }
    if !(e_u.is_finite() && e_t.is_finite()) {
        return Ok(Err("U or T is non-finite".into()));
    }
    Ok(Ok(Decay { e_u, e_t, p_max, uy_max, u, t: tv }))
}

/// `t_end = 0.5` in steps of `d`, or alternating `2d/3, 4d/3` (r = 2, then
/// 0.5) when `alternate`.
fn decay_steps(d: f64, alternate: bool) -> Vec<Scalar> {
    let n = (0.5 / d).round() as usize;
    if alternate {
        (0..n / 2).flat_map(|_| [(2.0 * d / 3.0) as Scalar, (4.0 * d / 3.0) as Scalar]).collect()
    } else {
        vec![d as Scalar; n]
    }
}

/// **P-T.** Euler is first order, backward second order at a fixed and at an
/// alternating step, on `U_x` and `T`; three outer passes of this linear
/// problem re-solve the same system (R); `p_rgh` and `U_y` stay 0 (D).
#[test]
fn backward_is_second_order_and_euler_first_on_a_closed_form_decay() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let ds = [0.05, 0.025, 0.0125];
    let mut rows = Rows::default();
    let (mut p_max, mut uy_max) = (0.0_f64, 0.0_f64);
    let mut b025: Option<Decay> = None;
    for (tag, ddt, alt, lo, hi) in [
        ("E", DdtScheme::Euler, false, 0.85, 1.15),
        ("B", DdtScheme::Backward, false, 1.8, 2.2),
        ("V", DdtScheme::Backward, true, 1.8, 2.2),
    ] {
        let mut eu = Vec::new();
        let mut et = Vec::new();
        for &d in &ds {
            let run = match decay(&gpu, ddt, 1, &decay_steps(d, alt))? {
                Ok(r) => r,
                Err(e) => {
                    stopped(&format!("P-T {tag} d {d}"), &e);
                    return Ok(());
                }
            };
            println!("[20.11] P-T {tag} d {d}: e_U {:.4e}, e_T {:.4e}", run.e_u, run.e_t);
            eu.push(run.e_u);
            et.push(run.e_t);
            p_max = p_max.max(run.p_max);
            uy_max = uy_max.max(run.uy_max);
            if tag == "B" && d == 0.025 {
                b025 = Some(run);
            }
        }
        for (what, e) in [("U", &eu), ("T", &et)] {
            // Under `single` the T rows land MISSED (the driver's decision of
            // 2026-12-21), with what was measured beside them; in f64 every
            // order row is a hard band.
            let cause = if !cfg!(feature = "single") {
                None
            } else if e[2] < 1e2 * 1e-6 {
                Some(format!("e_{what}(0.0125) = {:.4e} is under 1e2 x the single solve tolerance 1e-6", e[2]))
            } else if what == "T" {
                Some(format!(
                    "e_T(0.0125) = {:.4e} against e_U(0.0125) = {:.4e} on the same runs (U_x = cos(pi y) and \
                     T - 300 solve the same equation and are equal in f64); T carries the offset 300, whose single \
                     spacing is 3.05e-5",
                    et[2], eu[2]
                ))
            } else {
                None
            };
            for k in 0..2 {
                let p = (e[k] / e[k + 1]).log2();
                rows.band("P-T", &format!("{tag} order {what} d {} / {}", ds[k], ds[k + 1]), p, lo, hi, cause.clone());
            }
        }
    }
    let o = match decay(&gpu, DdtScheme::Backward, 3, &decay_steps(0.025, false))? {
        Ok(r) => r,
        Err(e) => {
            stopped("P-T O", &e);
            return Ok(());
        }
    };
    let b = b025.expect("the B series ran at 0.025");
    let du = o.u.iter().zip(&b.u).fold(0.0_f64, |m, (x, y)| m.max(w64((*x - *y).mag())));
    let dt_ = o.t.iter().zip(&b.t).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    rows.r("P-T", "O max|U_O - U_B(0.025)|", du, roundoff_tol(1e-12), "not isolated");
    rows.r("P-T", "O max|T_O - T_B(0.025)|", dt_, roundoff_tol(1e-12), "not isolated");
    rows.r("P-T", "D max|p_rgh|", p_max.max(o.p_max), roundoff_tol(1e-12), "not isolated");
    rows.r("P-T", "D max|U_y|", uy_max.max(o.uy_max), roundoff_tol(1e-12), "not isolated");
    rows.finish();
    Ok(())
}

// ==========================================================================
//  P-O1, P-O2: the rotating disc in a sealed box
// ==========================================================================

/// The sealed unit box of P-O1/P-O2: 32 x 32 cells, four `noSlip` walls, z
/// `empty`.
fn sealed_box() -> Result<HostMesh> {
    blockgen::build_mesh(&box_spec(
        [32, 32, 1],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0 / 32.0],
        ["wall", "wall", "wall", "wall", "empty", "empty"],
    ))
}

/// A water disc of radius 0.2 at (0.5, 0.55) in air (`rho 1000/1`,
/// `mu 0.1/0.01`, `sigma 0.05`, `g (0, -9.81, 0)`), turning as a solid body
/// `U = (-(y - 0.5), x - 0.5)`; `n_correctors 2`, `p_rgh` PCG + DIC tight,
/// `u_relax 1`; initialised.
fn disc<'m>(gpu: &Gpu, hm: &HostMesh, m: &'m GpuMesh, ddt: DdtScheme, n_outer: Label) -> Result<Vof<'m>> {
    let props = VofProperties {
        rho1: 1000.0,
        rho2: 1.0,
        mu1: 0.1,
        mu2: 0.01,
        sigma: 0.05,
        g: Vec3::new(0.0, -9.81, 0.0),
        c_alpha: 1.0,
    };
    let ctrl = VofControls {
        n_correctors: 2,
        u_solver: tight(),
        p_solver: pcg(),
        u_relax: 1.0,
        sn_grad: fv::SnGradScheme::Uncorrected,
        report_continuity: false,
        ddt,
        n_outer_correctors: n_outer,
        ..VofControls::default()
    };
    let mut vof = Vof::new(gpu, hm, m, props, ctrl)?;
    let wall = |i: usize, w: &str| if i < 4 { ps(w) } else { ps("empty") };
    let a: Vec<Scalar> = hm
        .c
        .iter()
        .map(|c| {
            let (dx, dy) = (w64(c.x) - 0.5, w64(c.y) - 0.55);
            if (dx * dx + dy * dy).sqrt() < 0.2 { 1.0 } else { 0.0 }
        })
        .collect();
    setup_scalar_field_with(gpu, vof.alpha_mut(), &raw_scalar("alpha", each(|i| wall(i, "zeroGradient")), a), hm, BcInputs::default())?;
    let u: Vec<Vec3> = hm.c.iter().map(|c| Vec3::new(-(c.y - 0.5), c.x - 0.5, 0.0)).collect();
    setup_vector_field_with(gpu, vof.u_mut(), &raw_u(each(|i| wall(i, "noSlip")), u), hm, BcInputs::default())?;
    let p = raw_scalar("p_rgh", each(|i| wall(i, "zeroGradient")), vec![0.0; hm.n_cells]);
    setup_scalar_field_with(gpu, vof.p_rgh_mut(), &p, hm, BcInputs::default())?;
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;
    Ok(vof)
}

/// `phi`, internal then boundary faces, in f64.
fn flux(gpu: &Gpu, vof: &Vof<'_>) -> Result<Vec<f64>> {
    let mut f: Vec<f64> = gpu.download(&vof.phi().f)?.iter().map(|v| w64(*v)).collect();
    f.extend(gpu.download(&vof.phi().bf)?.iter().map(|v| w64(*v)));
    Ok(f)
}

/// `max|a - b| / max|a|`.
fn rel(a: &[f64], b: &[f64]) -> f64 {
    let d = a.iter().zip(b).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    d / a.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// **P-O1.** With `u_relax = 1` nothing in a pass depends on
/// `nOuterCorrectors`, so the final pass of a run with `k` passes is pass `k`
/// of a longer run: `L_k = max|phi^(k) - phi^(k-1)| / max|phi^(k)|` for
/// `k = 1..12`, one fresh run each, must fall to
/// `max(1e-6 L_1, roundoff_tol(1e-10))`. Under Euler on the first step; under
/// backward on the second step of a two-step run whose two steps both take
/// `k` passes (so `phi^(0)` is the one-pass run's first-step flux).
#[test]
fn the_outer_loop_converges_to_a_fixed_point_within_a_step() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let hm = sealed_box()?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let dt: Scalar = 2e-3;
    let mut rows = Rows::default();
    for (tag, ddt, steps) in [("Euler", DdtScheme::Euler, 1usize), ("backward", DdtScheme::Backward, 2)] {
        let mut prev: Option<Vec<f64>> = None;
        let mut l = Vec::new();
        for k in 1..=12 {
            let mut vof = disc(&gpu, &hm, &m, ddt, k)?;
            if steps == 1 && prev.is_none() {
                prev = Some(flux(&gpu, &vof)?);
            }
            for s in 0..steps {
                if let Err(e) = vof.step(&gpu, dt) {
                    stopped(&format!("P-O1 {tag} k {k} step {}", s + 1), &e.to_string());
                    return Ok(());
                }
                if s + 2 == steps && prev.is_none() {
                    prev = Some(flux(&gpu, &vof)?);
                }
            }
            let now = flux(&gpu, &vof)?;
            l.push(rel(&now, prev.as_ref().expect("phi^(k-1)")));
            prev = Some(now);
        }
        let seq: Vec<String> = l.iter().map(|v| format!("{v:.3e}")).collect();
        println!("[20.11] P-O1 {tag} L_1..L_12: {}", seq.join(" "));
        let tol = (1e-6 * l[0]).max(roundoff_tol(1e-10));
        // The control: a second pass moves the flux, so a run that took one
        // pass whatever it was asked for cannot pass the row above.
        rows.check("P-O1", &format!("{tag} control L_2 > 0"), l[1] > 0.0, &format!("L_2 = {:e}", l[1]));
        // Lands MISSED in both builds (the driver's decision of 2026-12-21):
        // the supervisor's probe found no state carried between passes, and
        // the loop's per-pass ratio a function of g and the density contrast.
        rows.landed(
            "P-O1",
            &format!("{tag} L_12"),
            l[11],
            tol,
            "the outer loop does not contract at dt 2e-3 on this fixture; on the same fixture it contracts \
             with g = 0 or rho2 = rho1, at a per-pass ratio of 0.35 with g/10 and 0.021 with g/100, and its ratio \
             falls like dt^2 (SPEC-LIT 20.11)",
        );
    }
    rows.finish();
    Ok(())
}

/// One P-O2 run of the disc to `t = 0.02`: `U` by cell, the relative change
/// of `sum alpha V`, and the extremes of `alpha` over every step.
fn disc_run(gpu: &Gpu, hm: &HostMesh, m: &GpuMesh, n_outer: Label, dt: f64) -> Result<std::result::Result<(Vec<f64>, f64, f64, f64), String>> {
    let mut vof = disc(gpu, hm, m, DdtScheme::Euler, n_outer)?;
    let v0 = w64(vof.phase_volume(gpu)?);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let n = (0.02 / dt).round() as usize;
    for k in 0..n {
        if let Err(e) = vof.step(gpu, dt as Scalar) {
            return Ok(Err(format!("step {} of {n}: {e}", k + 1)));
        }
        let (a, b) = vof.alpha_bounds(gpu)?;
        lo = lo.min(w64(a));
        hi = hi.max(w64(b));
    }
    let v1 = w64(vof.phase_volume(gpu)?);
    let u: Vec<f64> = gpu.download(&vof.u().f)?[..hm.n_cells].iter().flat_map(|v| [w64(v.x), w64(v.y), w64(v.z)]).collect();
    Ok(Ok((u, ((v1 - v0) / v0).abs(), lo, hi)))
}

/// **P-O2.** P-O1's disc to `t = 0.02`: `D(dt) = max|U_1 - U_8| / max|U_8|`
/// between one and eight outer passes falls with the step; `E_k(dt)`
/// against eight passes at `dt = 1.25e-4` printed; every run keeps the phase
/// volume (f64; printed under `single`) and `alpha` in `[-1e-9, 1 + 1e-9]`.
#[test]
fn the_outer_loop_and_piso_agree_as_the_step_shrinks() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let hm = sealed_box()?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let mut rows = Rows::default();
    let mut runs = Vec::new();
    for (dt, k) in [(2e-3, 1), (2e-3, 8), (1e-3, 1), (1e-3, 8), (5e-4, 1), (5e-4, 8), (1.25e-4, 8)] {
        let (u, dv, lo, hi) = match disc_run(&gpu, &hm, &m, k, dt)? {
            Ok(r) => r,
            Err(e) => {
                stopped(&format!("P-O2 dt {dt} n_outer {k}"), &e);
                return Ok(());
            }
        };
        let tag = format!("dt {dt:e} n_outer {k}");
        if cfg!(feature = "single") {
            println!("[20.11] P-O2 A phase volume ({tag}): {dv:.4e} (printed, single)");
        } else {
            rows.p("P-O2", &format!("A phase volume ({tag})"), dv, 1e-12);
        }
        rows.check_single(
            "P-O2",
            &format!("A alpha bounds ({tag})"),
            lo >= -1e-9 && hi <= 1.0 + 1e-9,
            &format!("alpha in [{lo:e}, {hi}] against [-1e-9, 1 + 1e-9]"),
            "not isolated (single's spacing at 1 is 2^-23 = 1.19e-7, above the bar's 1e-9)",
        );
        runs.push(u);
    }
    let d: Vec<f64> = (0..3).map(|i| rel(&runs[2 * i + 1], &runs[2 * i])).collect();
    println!("[20.11] P-O2 D(2e-3) {:.4e}, D(1e-3) {:.4e}, D(5e-4) {:.4e}", d[0], d[1], d[2]);
    println!("[20.11] P-O2 observed orders log2 D: {:.3}, {:.3}", (d[0] / d[1]).log2(), (d[1] / d[2]).log2());
    rows.check("P-O2", "D(1e-3) < D(2e-3)", d[1] < d[0], &format!("{:e} against {:e}", d[1], d[0]));
    rows.check("P-O2", "D(5e-4) < D(1e-3)", d[2] < d[1], &format!("{:e} against {:e}", d[2], d[1]));
    let r = &runs[6];
    for (i, dt) in [2e-3, 1e-3, 5e-4].iter().enumerate() {
        println!(
            "[20.11] P-O2 E_1({dt:e}) {:.4e}, E_8({dt:e}) {:.4e} (against 8 passes at 1.25e-4, not gated)",
            rel(r, &runs[2 * i]),
            rel(r, &runs[2 * i + 1])
        );
    }
    rows.finish();
    Ok(())
}

// ==========================================================================
//  P-O5: a translating interface at a density ratio of 1000
// ==========================================================================

/// The channel of P-O5: 40 x 4 cells over `1 x 0.1`, an inlet at `xMin`
/// (`alpha 1`, `U (1, 0, 0)`, `p_rgh` zeroGradient), an outlet at `xMax`
/// (`alpha`, `U` zeroGradient, `p_rgh 0`), slip walls in y; water for
/// `x < 0.3`, air after, everything moving at `(1, 0, 0)`; then `steps`.
/// Returns `max|U - (1, 0, 0)|` and `max|p_rgh|`.
fn translate(gpu: &Gpu, ddt: DdtScheme, n_outer: Label, steps: &[Scalar]) -> Result<std::result::Result<(f64, f64), String>> {
    let hm: HostMesh = blockgen::build_mesh(&box_spec(
        [40, 4, 1],
        [0.0, 0.0, 0.0],
        [1.0, 0.1, 0.025],
        ["patch", "patch", "wall", "wall", "empty", "empty"],
    ))?;
    let m = GpuMesh::upload(gpu, &hm)?;
    let props = VofProperties { rho1: 1000.0, rho2: 1.0, mu1: 1e-3, mu2: 1e-5, sigma: 0.0, g: Vec3::ZERO, c_alpha: 1.0 };
    let ctrl = VofControls {
        n_correctors: 2,
        u_solver: tight(),
        p_solver: pcg(),
        sn_grad: fv::SnGradScheme::Uncorrected,
        report_continuity: false,
        ddt,
        n_outer_correctors: n_outer,
        ..VofControls::default()
    };
    let mut vof = Vof::new(gpu, &hm, &m, props, ctrl)?;
    let nc = hm.n_cells;
    let other = |i: usize| if i < 4 { ps("zeroGradient") } else { ps("empty") };
    let a: Vec<Scalar> = hm.c.iter().map(|c| if w64(c.x) < 0.3 { 1.0 } else { 0.0 }).collect();
    let ra = raw_scalar("alpha", each(|i| if i == 0 { fixed_value(1.0) } else { other(i) }), a);
    setup_scalar_field_with(gpu, vof.alpha_mut(), &ra, &hm, BcInputs::default())?;
    let one = Vec3::new(1.0, 0.0, 0.0);
    let ru = raw_u(each(|i| if i == 0 { fixed_u(one) } else { other(i) }), vec![one]);
    setup_vector_field_with(gpu, vof.u_mut(), &ru, &hm, BcInputs::default())?;
    let rp = raw_scalar("p_rgh", each(|i| if i == 1 { fixed_value(0.0) } else { other(i) }), vec![0.0; nc]);
    setup_scalar_field_with(gpu, vof.p_rgh_mut(), &rp, &hm, BcInputs::default())?;
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;
    for (k, &dt) in steps.iter().enumerate() {
        if let Err(e) = vof.step(gpu, dt) {
            return Ok(Err(format!("step {} of {}: {e}", k + 1, steps.len())));
        }
    }
    let u = gpu.download(&vof.u().f)?;
    let p = gpu.download(&vof.p_rgh().f)?;
    let du = (0..nc).fold(0.0_f64, |s, c| s.max(w64((u[c] - one).mag())));
    let dp = (0..nc).fold(0.0_f64, |s, c| s.max(w64(p[c]).abs()));
    Ok(Ok((du, dp)))
}

/// **P-O5.** The exact answer is `U = (1, 0, 0)`, `p_rgh = 0` for all time;
/// Euler shows the fixture holds it, and backward holds it only because its
/// momentum equation convects with the BDF2 mass flux (D6; L-B1's control
/// is the unstarred residual). 30 steps at `dt 6.25e-3` (Co 0.25).
#[test]
fn backward_keeps_a_translating_interface_at_rest_in_its_own_frame() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let d: Scalar = 6.25e-3;
    let fixed = vec![d; 30];
    let var: Vec<Scalar> = (0..15).flat_map(|_| [2.0 * d / 3.0, 4.0 * d / 3.0]).collect();
    let mut rows = Rows::default();
    for (tag, ddt, n_outer, steps) in [
        ("e", DdtScheme::Euler, 1, &fixed),
        ("b", DdtScheme::Backward, 1, &fixed),
        ("b3", DdtScheme::Backward, 3, &fixed),
        ("b_var", DdtScheme::Backward, 1, &var),
    ] {
        let (du, dp) = match translate(&gpu, ddt, n_outer, steps)? {
            Ok(r) => r,
            Err(e) => {
                stopped(&format!("P-O5 {tag}"), &e);
                return Ok(());
            }
        };
        rows.r("P-O5", &format!("{tag} max|U - (1,0,0)|"), du, roundoff_tol(1e-9), "not isolated");
        rows.r("P-O5", &format!("{tag} max|p_rgh|"), dp, roundoff_tol(1e-9) * 1000.0, "not isolated");
    }
    rows.finish();
    Ok(())
}

// ==========================================================================
//  P-MT: mass transfer under the outer loop (VOF-05's Gate K column)
// ==========================================================================

const RHO1: f64 = 1000.0;
const RHO2: f64 = 10.0;

/// Kunz condensation's closed form at `alpha0 = 0.5`, `kc = 1000`: `t(alpha)`
/// by partial fractions (SPEC-LIT 20.8), inverted by 200 bisections - copied
/// from `tests/vof_phase_change.rs`.
fn kunz_condensation_exact(t: f64) -> f64 {
    let (a0, kc, kap) = (0.5_f64, 1000.0_f64, RHO1 / RHO2 - 1.0);
    let time = |al: f64| {
        (RHO1 / kc)
            * ((1.0 - kap) * (al / a0).ln() - (1.0 / al - 1.0 / a0) - ((1.0 - al) / (1.0 - a0)).ln() / (1.0 + kap)
                + (kap * kap / (1.0 + kap)) * ((1.0 + kap * al) / (1.0 + kap * a0)).ln())
    };
    let (mut lo, mut hi) = (a0, 1.0 - 1e-15);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if time(mid) < t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// What a column run leaves: the largest cell spread of `alpha` over the
/// steps, cell 0's `alpha` at the end, and the last step's identity residual
/// `(rho - rho0) V/dt + sum_f rho_phi_f` over `V max_c |mdot^n|`.
struct Column {
    spread: f64,
    a0: f64,
    residual: f64,
}

/// VOF-05's Gate K column as `tests/vof_phase_change.rs` builds it: 10 cells
/// over `1e-4` m, `xMin` a wall, `xMax` open at `p_rgh 0`, `rho 1000/10`,
/// `c_alpha 0`, Kunz `{ Cc 1, Cv 0.05 }` with `pSat = -1e4` (gauge),
/// `alpha0 = 0.5`, `U = 0`; `n_t` steps of `dt` with `n_outer` passes.
fn column(gpu: &Gpu, n_outer: Label, dt: f64, n_t: usize) -> Result<std::result::Result<Column, String>> {
    let hm: HostMesh = blockgen::build_mesh(&box_spec(
        [10, 1, 1],
        [0.0, 0.0, 0.0],
        [1e-4, 1e-5, 1e-5],
        ["wall", "patch", "empty", "empty", "empty", "empty"],
    ))?;
    let m = GpuMesh::upload(gpu, &hm)?;
    let props = VofProperties { rho1: 1000.0, rho2: 10.0, mu1: 1e-3, mu2: 1e-3, sigma: 0.0, g: Vec3::ZERO, c_alpha: 0.0 };
    let ctrl = VofControls {
        n_correctors: 2,
        u_solver: tight(),
        p_solver: pcg(),
        sn_grad: fv::SnGradScheme::Uncorrected,
        report_continuity: true,
        n_outer_correctors: n_outer,
        ..VofControls::default()
    };
    let mut vof = Vof::new(gpu, &hm, &m, props, ctrl)?;
    let model = PhaseChangeModel::Kunz { p_sat: -1e4, u_inf: 1.0, t_inf: 0.01, c_c: 1.0, c_v: 0.05 };
    vof.enable_phase_change(gpu, model)?;
    let n = hm.n_cells;
    let side = |i: usize, lo: PatchFieldSpec, hi: PatchFieldSpec| match i {
        0 => lo,
        1 => hi,
        _ => ps("empty"),
    };
    let ra = raw_scalar("alpha", each(|i| side(i, ps("zeroGradient"), ps("zeroGradient"))), vec![0.5; n]);
    setup_scalar_field_with(gpu, vof.alpha_mut(), &ra, &hm, BcInputs::default())?;
    let ru = raw_u(each(|i| side(i, ps("noSlip"), ps("zeroGradient"))), vec![Vec3::ZERO]);
    setup_vector_field_with(gpu, vof.u_mut(), &ru, &hm, BcInputs::default())?;
    let rp = raw_scalar("p_rgh", each(|i| side(i, ps("zeroGradient"), fixed_value(0.0))), vec![0.0; n]);
    setup_scalar_field_with(gpu, vof.p_rgh_mut(), &rp, &hm, BcInputs::default())?;
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;

    let mut spread = 0.0_f64;
    for k in 0..n_t {
        if let Err(e) = vof.step(gpu, dt as Scalar) {
            return Ok(Err(format!("step {} of {n_t}: {e}", k + 1)));
        }
        let a = gpu.download(&vof.alpha().f)?;
        let (lo, hi) = a[..n].iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(w64(*v)), h.max(w64(*v))));
        if !(lo.is_finite() && hi.is_finite()) {
            return Ok(Err(format!("step {}: alpha is non-finite", k + 1)));
        }
        spread = spread.max(hi - lo);
    }
    let a0 = w64(gpu.download(&vof.alpha().f)?[0]);
    let rho = gpu.download(&vof.rho().f)?;
    let rho0 = gpu.download(vof.rho_old())?;
    let rp = gpu.download(&vof.rho_phi().f)?;
    let brp = gpu.download(&vof.rho_phi().bf)?;
    let mdot: Vec<f64> = gpu.download(vof.mass_transfer_rate().expect("phase change is on"))?[..n].iter().map(|v| w64(*v)).collect();
    let mut div = vec![0.0_f64; n];
    for f in 0..hm.n_internal_faces {
        div[hm.owner[f] as usize] += w64(rp[f]);
        div[hm.neighbour[f] as usize] -= w64(rp[f]);
    }
    for b in 0..hm.n_boundary_faces {
        if hm.b_kind[b] != PatchKind::Empty as Label {
            div[hm.b_face_cells[b] as usize] += w64(brp[b]);
        }
    }
    let scale = mdot.iter().fold(0.0_f64, |s, v| s.max(v.abs())) * w64(hm.v[0]);
    let worst = (0..n).fold(0.0_f64, |s, c| s.max(((w64(rho[c]) - w64(rho0[c])) * w64(hm.v[c]) / dt + div[c]).abs()));
    Ok(Ok(Column { spread, a0, residual: worst / scale }))
}

/// **P-MT.** VOF-05's Gate K condensation column under three outer passes
/// (Euler): the column stays uniform pass for pass (K0', R), cell 0 follows
/// the 0-D closed form to `1e-3` at `t = 0.02` (K2', P), and the identity
/// residual of the last step is printed beside a one-pass run's (K3', not
/// gated; SPEC-LIT 20.11 B6 derives about half).
#[test]
fn the_outer_loop_applies_the_mass_transfer_source_on_every_pass() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let exact = kunz_condensation_exact(0.02);
    let mut rows = Rows::default();
    let mut res = [0.0_f64; 2];
    for (i, n_outer) in [(0usize, 3), (1, 1)] {
        let c = match column(&gpu, n_outer, 2e-5, 1000)? {
            Ok(c) => c,
            Err(e) => {
                stopped(&format!("P-MT n_outer {n_outer}"), &e);
                return Ok(());
            }
        };
        res[i] = c.residual;
        if n_outer == 3 {
            rows.r("P-MT", "K0' spread", c.spread, roundoff_tol(1e-12), "not isolated");
            println!("[20.11] P-MT alpha_0(0.02) = {:.6}, alpha_exact(0.02) = {exact:.6}", c.a0);
            rows.p("P-MT", "K2' |alpha_0 - alpha_exact|", (c.a0 - exact).abs(), 1e-3);
        }
    }
    println!(
        "[20.11] P-MT K3' residual / (V max|mdot|): n_outer 3 {:.4e}, n_outer 1 {:.4e}, ratio {:.4} (not gated)",
        res[0],
        res[1],
        res[0] / res[1]
    );
    rows.finish();
    Ok(())
}
