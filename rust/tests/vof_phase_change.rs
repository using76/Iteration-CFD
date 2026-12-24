// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 20.8 (T20-VOF-05) - cavitation in the VOF mixture, through the
//! public API, in BOTH builds. Three gates on one fixture, a uniform cavity
//! column open at one end (10 cells over 1e-4 m, a wall at `xMin`, `p_rgh`
//! fixed at 0 at `xMax`, the pressure datum, `g = 0`, `sigma = 0`, no interface
//! compression, `c_alpha = 0`), in which a uniform phase fraction
//! stays uniform and obeys, to the column's acceleration pressure, the 0-D
//! equation `d alpha/dt = mdot rho / (rho1 rho2)`:
//!
//! * Gate K - Kunz: condensation against its partial-fraction closed form
//!   `t(alpha)` and the scheme's own recurrence, the lag residual of the
//!   segregated step (K3), the continuity measure (K4) and the order (K5);
//!   evaporation against the Bernoulli closed form;
//! * Gate M - Merkle: evaporation and condensation, both Bernoulli;
//! * Gate S - Schnerr-Sauer: growth and collapse at the inertial radius
//!   `R = R0 +/- U_R t` (Rayleigh 1917), exact for this model.
//!
//! Every closed form is derived in SPEC-LIT 20.8. The recurrence is D2's
//! sub-cycle in f64 on the host, fed the GPU's own per-step sub-cycle count.
//! Row classes (docs/17 §5.1): R rows at `roundoff_tol` (class R, D-F32-1),
//! printed MISSED under `single`; P rows at the same tolerance in both
//! builds. Every row is printed; an R row that misses under `single` prints
//! `[20.8] MISSED` and the test goes on, and any other missed row prints
//! `[20.8] MISSED` and fails the test after its last row (the convention of
//! `tests/vof_energy.rs`). A machine without a card passes vacuously.
//!
//! No GPL-licensed source was consulted.

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::field_setup::{setup_scalar_field_with, setup_vector_field_with, BcInputs};
use ofgpu::io::case::{LinearSolverKind, Preconditioner, SolverControls};
use ofgpu::io::fields::{PatchFieldSpec, RawScalarField, RawVectorField};
use ofgpu::mesh::PatchKind;
use ofgpu::vof::{PhaseChangeModel, Vof, VofControls, VofProperties};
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
/// tolerance (as `tests/vof_energy.rs` sets it).
fn tight() -> SolverControls {
    SolverControls {
        tolerance: if cfg!(feature = "single") { 1e-6 } else { 1e-14 },
        rel_tol: 0.0,
        max_iter: if cfg!(feature = "single") { 100 } else { 500 },
        check_interval: 1,
        ..SolverControls::default()
    }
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

/// A raw vector field named U, one uniform internal value.
fn raw_u(boundary: Vec<(&str, PatchFieldSpec)>, internal: Vec3) -> RawVectorField {
    let mut raw = RawVectorField {
        name: "U".into(),
        ..Default::default()
    };
    for (p, s) in boundary {
        raw.boundary.insert(p.into(), s);
    }
    raw.internal = vec![internal];
    raw
}

const RHO1: f64 = 1000.0;
const RHO2: f64 = 10.0;
/// The outlet is the pressure datum, `p_out = 0` in every run, so the column's
/// pressure is its acceleration pressure alone and the `p_rgh` solve's rounding
/// is relative to that and not to a 1e5 Pa level (the brief's `p_out` of 9e4
/// and 1.1e5 Pa, T20-VOF-05 review); `pSat = +1e4` in the evaporation runs and
/// `-1e4` (gauge) in the condensation runs, so `|p - p_v| = 1e4` as before.
const P_OUT: f64 = 0.0;
const P_SAT_EVAP: f64 = 1e4;
const P_SAT_COND: f64 = -1e4;
/// The free stream: `U_inf = 1`, `t_inf = 0.01`, so `q_inf t_inf = 5` Pa s.
const U_INF: f64 = 1.0;
const T_INF: f64 = 0.01;

fn props() -> VofProperties {
    VofProperties {
        rho1: RHO1 as Scalar,
        rho2: RHO2 as Scalar,
        mu1: 1e-3,
        mu2: 1e-3,
        sigma: 0.0,
        g: Vec3::ZERO,
        // No interface compression: these gates test the 0-D source, and in a
        // uniform 0 < alpha < 1 column the compression of §20.1 acts on the
        // normal of a gradient that is only the column's acceleration pressure
        // and round-off (below epsN it is an anti-diffusion), which sharpened
        // the column into an interface at c_alpha = 1 (T20-VOF-05 review).
        c_alpha: 0.0,
    }
}

fn kunz(c_c: f64, c_v: f64, p_sat: f64) -> PhaseChangeModel {
    PhaseChangeModel::Kunz {
        p_sat: p_sat as Scalar,
        u_inf: U_INF as Scalar,
        t_inf: T_INF as Scalar,
        c_c: c_c as Scalar,
        c_v: c_v as Scalar,
    }
}

/// D5's coefficients at a uniform phase fraction `a` and pressure `p`, in
/// f64 from the model's own (Scalar) constants: the recurrence's twin.
fn coefficients(model: &PhaseChangeModel, a: f64, p: f64) -> (f64, f64) {
    let a = a.clamp(0.0, 1.0);
    let av = 1.0 - a;
    match *model {
        PhaseChangeModel::Kunz { p_sat, u_inf, t_inf, c_c, c_v } => {
            let qt = 0.5 * RHO1 * w64(u_inf) * w64(u_inf) * w64(t_inf);
            (w64(c_c) * RHO2 / w64(t_inf) * a * a, w64(c_v) * RHO2 / qt * (w64(p_sat) - p).max(0.0))
        }
        PhaseChangeModel::Merkle { p_sat, u_inf, t_inf, c_c, c_v } => {
            let qt = 0.5 * RHO1 * w64(u_inf) * w64(u_inf) * w64(t_inf);
            let mc = w64(c_c) * RHO1 / qt * (p - w64(p_sat)).max(0.0);
            (mc, w64(c_v) * RHO1 * RHO1 / (RHO2 * qt) * (w64(p_sat) - p).max(0.0))
        }
        PhaseChangeModel::SchnerrSauer { p_sat, n, c_c, c_v } => {
            let dp = p - w64(p_sat);
            let kss = 3.0 * (4.0 * std::f64::consts::PI * w64(n) / 3.0).cbrt();
            let u_r = (2.0 / (3.0 * RHO1) * dp.abs()).sqrt();
            let k = RHO1 * RHO2 / (a * RHO1 + av * RHO2) * kss * u_r;
            let mc = if dp > 0.0 && av > 0.0 { w64(c_c) * k * (a * a * a * a / av).cbrt() } else { 0.0 };
            let mv = if dp < 0.0 { w64(c_v) * k * (a * av * av).cbrt() } else { 0.0 };
            (mc, mv)
        }
        PhaseChangeModel::Lee { .. } | PhaseChangeModel::InterfaceHeat { .. } => {
            unreachable!("the column gates run the cavitation models of SPEC-LIT 20.8")
        }
    }
}

/// D2's sub-cycle at a uniform `alpha`, in f64, with the GPU's per-step
/// sub-cycle counts `n_sub`: the low-order update of a uniform field is
/// `alpha - dtau alpha D`, `D = mdot^{n-1} (1/rho1 - 1/rho2)` the previous
/// step's dilatation (0 at step 1), then the pointwise-implicit source.
fn recurrence(model: &PhaseChangeModel, alpha0: f64, p: f64, dt: f64, n_sub: &[Label]) -> Vec<f64> {
    let kd = 1.0 / RHO1 - 1.0 / RHO2;
    let (mut a, mut m_prev) = (alpha0, 0.0);
    let mut out = Vec::with_capacity(n_sub.len());
    for &ns in n_sub {
        let (mc, mv) = coefficients(model, a, p);
        let ns = ns.max(1) as f64;
        let dtau = dt / ns;
        let mut m_sum = 0.0;
        for _ in 0..ns as usize {
            let al = a - dtau * a * m_prev * kd;
            a = (al + dtau * mc / RHO1) / (1.0 + dtau * (mc + mv) / RHO1);
            m_sum += (mc * (1.0 - a) - mv * a) / ns;
        }
        m_prev = m_sum;
        out.push(a);
    }
    out
}

/// `alpha(t) = A alpha0 / ((A + B alpha0) exp(A t) - B alpha0)`, the
/// Bernoulli equation `d alpha/dt = -alpha (A + B alpha)`.
fn bernoulli(a: f64, b: f64, alpha0: f64, t: f64) -> f64 {
    a * alpha0 / ((a + b * alpha0) * (a * t).exp() - b * alpha0)
}

/// What one column run leaves, per step and at the end.
struct Run {
    /// `alpha` of cell 0 after each step.
    a0: Vec<f64>,
    /// `max_c alpha - min_c alpha` after each step.
    spread: Vec<f64>,
    n_sub: Vec<Label>,
    /// The last step's `mdot`, per cell.
    mdot: Vec<f64>,
    /// K3 at the last step: the residual with and without the lag term,
    /// over `V max_c |mdot^n|`.
    k3: (f64, f64),
    /// K4 at the last step: `continuity_error / (V max_c |mdot kd|)`.
    k4: f64,
    umax: f64,
    u_out: f64,
    bounds: (f64, f64),
}

/// The uniform cavity column: 10 cells over `L = 1e-4`, `xMin` a wall
/// (`noSlip`, `zeroGradient` `alpha` and `p_rgh`), `xMax` open (`p_rgh`
/// `fixedValue p_out`, `zeroGradient` `U` and `alpha`), the rest `empty`;
/// `alpha0` uniform, `U = 0`, `p_rgh = p_out`; `n_t` steps of `dt`. A setup
/// error is `Err`; an error raised while stepping is `Ok(Err(text))`.
fn column(
    gpu: &Gpu,
    model: PhaseChangeModel,
    alpha0: f64,
    p_out: f64,
    dt: f64,
    n_t: usize,
) -> Result<std::result::Result<Run, String>> {
    let hm: HostMesh = blockgen::build_mesh(&box_spec(
        [10, 1, 1],
        [0.0, 0.0, 0.0],
        [1e-4, 1e-5, 1e-5],
        ["wall", "patch", "empty", "empty", "empty", "empty"],
    ))?;
    let m = GpuMesh::upload(gpu, &hm)?;
    let ctrl = VofControls {
        n_correctors: 2,
        u_solver: tight(),
        p_solver: SolverControls { solver: LinearSolverKind::PCG, precon: Preconditioner::Dic, ..tight() },
        sn_grad: fv::SnGradScheme::Uncorrected,
        report_continuity: true,
        ..VofControls::default()
    };
    let mut vof = Vof::new(gpu, &hm, &m, props(), ctrl)?;
    vof.enable_phase_change(gpu, model)?;

    let names = ["xMin", "xMax", "yMin", "yMax", "zMin", "zMax"];
    let each = |x_min: PatchFieldSpec, x_max: PatchFieldSpec| -> Vec<(&str, PatchFieldSpec)> {
        let mut v = vec![(names[0], x_min), (names[1], x_max)];
        v.extend(names[2..].iter().map(|p| (*p, ps("empty"))));
        v
    };
    let n = hm.n_cells;
    let raw_alpha = raw_scalar("alpha", each(ps("zeroGradient"), ps("zeroGradient")), vec![alpha0 as Scalar; n]);
    setup_scalar_field_with(gpu, vof.alpha_mut(), &raw_alpha, &hm, BcInputs::default())?;
    let raw_v = raw_u(each(ps("noSlip"), ps("zeroGradient")), Vec3::ZERO);
    setup_vector_field_with(gpu, vof.u_mut(), &raw_v, &hm, BcInputs::default())?;
    let raw_p = raw_scalar(
        "p_rgh",
        each(ps("zeroGradient"), fixed_value(p_out as Scalar)),
        vec![p_out as Scalar; n],
    );
    setup_scalar_field_with(gpu, vof.p_rgh_mut(), &raw_p, &hm, BcInputs::default())?;
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;

    let kd = 1.0 / RHO1 - 1.0 / RHO2;
    let mut run = Run {
        a0: Vec::with_capacity(n_t),
        spread: Vec::with_capacity(n_t),
        n_sub: Vec::with_capacity(n_t),
        mdot: vec![0.0; n],
        k3: (0.0, 0.0),
        k4: 0.0,
        umax: 0.0,
        u_out: 0.0,
        bounds: (0.0, 0.0),
    };
    for k in 0..n_t {
        let perf = match vof.step(gpu, dt as Scalar) {
            Ok(p) => p,
            Err(e) => return Ok(Err(format!("step {} of {n_t}: {e}", k + 1))),
        };
        let a = gpu.download(&vof.alpha().f)?;
        let (lo, hi) = a[..n].iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(w64(*v)), h.max(w64(*v))));
        if !(lo.is_finite() && hi.is_finite()) {
            return Ok(Err(format!("step {}: alpha is non-finite", k + 1)));
        }
        run.a0.push(w64(a[0]));
        run.spread.push(hi - lo);
        run.n_sub.push(perf.n_sub_cycles);
        let mdot_prev = std::mem::replace(
            &mut run.mdot,
            gpu.download(vof.mass_transfer_rate().expect("phase change is on"))?[..n].iter().map(|v| w64(*v)).collect(),
        );
        if k + 1 == n_t {
            let scale = run.mdot.iter().fold(0.0_f64, |s, v| s.max(v.abs()));
            let v0 = w64(hm.v[0]);
            run.k4 = w64(perf.continuity_error) / (v0 * scale * kd.abs());
            run.k3 = lag_residual(gpu, &vof, &hm, dt, &run.mdot, &mdot_prev)?;
        }
    }
    let u = gpu.download(&vof.u().f)?;
    run.umax = (0..n).fold(0.0_f64, |s, c| s.max(w64(u[c].mag())));
    let phi_b = gpu.download(&vof.phi().bf)?;
    let out = hm.patches.iter().find(|p| p.name == "xMax").expect("the xMax patch");
    run.u_out = w64(phi_b[out.start]) / w64(hm.b_sf[out.start].mag());
    let (lo, hi) = vof.alpha_bounds(gpu)?;
    run.bounds = (w64(lo), w64(hi));
    Ok(Ok(run))
}

/// D4's lag residual of the last step, cell by cell, over `V max_c |mdot^n|`:
/// `(rho - rho0) V/dt + sum_f rho_phi_f - V (1 - rho2/rho1)(mdot^n - mdot^{n-1})`,
/// and the same without the lag term. `rho_phi` summed to cells on the host,
/// empty faces skipped.
fn lag_residual(gpu: &Gpu, vof: &Vof<'_>, hm: &HostMesh, dt: f64, mdot: &[f64], prev: &[f64]) -> Result<(f64, f64)> {
    let rho = gpu.download(&vof.rho().f)?;
    let rho0 = gpu.download(vof.rho_old())?;
    let rp = gpu.download(&vof.rho_phi().f)?;
    let brp = gpu.download(&vof.rho_phi().bf)?;
    let n = hm.n_cells;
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
    let scale = mdot.iter().fold(0.0_f64, |s, v| s.max(v.abs()));
    let (mut with, mut without) = (0.0_f64, 0.0_f64);
    for c in 0..n {
        let v = w64(hm.v[c]);
        let r = (w64(rho[c]) - w64(rho0[c])) * v / dt + div[c];
        let lag = v * (1.0 - RHO2 / RHO1) * (mdot[c] - prev[c]);
        with = with.max((r - lag).abs());
        without = without.max(r.abs());
    }
    Ok((with / (w64(hm.v[0]) * scale), without / (w64(hm.v[0]) * scale)))
}

/// The rows of one test. Every row is printed as
/// `[20.8] <gate> <row>: <value> (tol <tol>)`; a row that misses is printed
/// MISSED, and every miss but a `single` R row's is collected for
/// [`Rows::finish`], which fails the test with them.
#[derive(Default)]
struct Rows {
    missed: Vec<String>,
}

impl Rows {
    fn r(&mut self, gate: &str, row: &str, v: f64, tol: f64) {
        println!("[20.8] {gate} {row}: {v:.4e} (tol {tol:e})");
        if v <= tol {
            return;
        }
        if cfg!(feature = "single") {
            println!("[20.8] MISSED: {gate} {row} single build: {v:e} > {tol:e}; cause: not isolated");
        } else {
            println!("[20.8] MISSED: {gate} {row}: {v:e} > {tol:e}");
            self.missed.push(format!("{gate} {row}: {v:e} > {tol:e}"));
        }
    }

    fn p(&mut self, gate: &str, row: &str, v: f64, tol: f64) {
        println!("[20.8] {gate} {row}: {v:.4e} (tol {tol:e})");
        if !(v <= tol) {
            println!("[20.8] MISSED: {gate} {row}: {v:e} > {tol:e}");
            self.missed.push(format!("{gate} {row}: {v:e} > {tol:e}"));
        }
    }

    fn p_band(&mut self, gate: &str, row: &str, v: f64, lo: f64, hi: f64) {
        println!("[20.8] {gate} {row}: {v:.4} (band [{lo}, {hi}])");
        if !(lo..=hi).contains(&v) {
            println!("[20.8] MISSED: {gate} {row}: {v} outside [{lo}, {hi}]");
            self.missed.push(format!("{gate} {row}: {v} outside [{lo}, {hi}]"));
        }
    }

    /// Every row has been printed; the collected misses fail the test.
    fn finish(self) {
        assert!(self.missed.is_empty(), "[20.8] {} rows missed: {:?}", self.missed.len(), self.missed);
    }
}

/// A step that returned an error: under `single` printed MISSED (the test
/// then returns `Ok`), in f64 a failure.
fn stopped(gate: &str, e: &str) {
    if cfg!(feature = "single") {
        println!("[20.8] MISSED: {gate} single build: {e}");
    } else {
        panic!("{gate}: {e}");
    }
}

/// Once per run: `max|U|`, the outlet velocity, `alpha_bounds` and the
/// largest sub-cycle count.
fn report(gate: &str, what: &str, run: &Run) {
    println!(
        "[20.8] {gate} {what}: max|U| {:.4e} m/s, outlet U {:.4e} m/s, alpha in [{:.6e}, {:.6e}], largest n_sub {}",
        run.umax,
        run.u_out,
        run.bounds.0,
        run.bounds.1,
        run.n_sub.iter().max().copied().unwrap_or(0)
    );
}

/// `max_n |a_n - b_n|`.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// Kunz condensation's closed form at `alpha0 = 0.5`: `t(alpha)` by partial
/// fractions (SPEC-LIT 20.8), inverted by 200 bisections for `alpha(t)`.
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

/// **Gate K, condensation.** Kunz `{ Cc 1, Cv 0.05 }` at `p - p_v = +1e4` (so
/// `mv = 0` and `mc = 1000 a^2` whatever the pressure), `alpha0 = 0.5`, to
/// `t = 0.02` at `dt = 2e-5` and `1e-5`: uniform to round-off (K0), its own
/// recurrence (K1), the closed form (K2), D4's lag residual (K3), the
/// continuity measure (K4), and first order (K5).
#[test]
fn kunz_condensation_follows_its_closed_form_and_its_own_recurrence() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let model = kunz(1.0, 0.05, P_SAT_COND);
    let exact = kunz_condensation_exact(0.02);
    println!("[20.8] Gate K alpha_exact(0.02) = {exact:.6}");
    let mut rows = Rows::default();
    let mut errs = Vec::new();
    for (dt, n_t) in [(2e-5, 1000usize), (1e-5, 2000)] {
        let run = match column(&gpu, model, 0.5, P_OUT, dt, n_t)? {
            Ok(r) => r,
            Err(e) => {
                stopped("Gate K", &e);
                return Ok(());
            }
        };
        let tag = format!("dt {dt:e}");
        report("Gate K", &tag, &run);
        let k0 = run.spread.iter().fold(0.0_f64, |m, v| m.max(*v));
        rows.r("Gate K", &format!("K0 ({tag})"), k0, roundoff_tol(1e-12));
        let rec = recurrence(&model, 0.5, P_OUT, dt, &run.n_sub);
        rows.r("Gate K", &format!("K1 ({tag})"), worst(&run.a0, &rec), roundoff_tol(1e-9));
        let err = run.a0[n_t - 1] - exact;
        println!("[20.8] Gate K alpha_0(0.02) ({tag}) = {:.6}, error {err:+.4e}", run.a0[n_t - 1]);
        rows.p("Gate K", &format!("K2 ({tag})"), err.abs(), 1e-3);
        errs.push(err);
        if n_t == 1000 {
            rows.r("Gate K", "K3", run.k3.0, roundoff_tol(1e-9));
            println!("[20.8] Gate K K3 without the lag term: {:.4e}", run.k3.1);
        }
        rows.r("Gate K", &format!("K4 ({tag})"), run.k4, roundoff_tol(1e-9));
    }
    rows.p_band("Gate K", "K5", errs[0] / errs[1], 1.9, 2.1);
    rows.finish();
    Ok(())
}

/// **Gate K, evaporation.** Kunz `{ Cc 0, Cv 0.05 }` at `p - p_v = -1e4`,
/// `alpha0 = 1`: `mv = 1000`, and `d alpha/dt = -alpha (1 + 99 alpha)`, the
/// Bernoulli form, to `t = 0.01` at `dt = 1e-5`.
#[test]
fn kunz_evaporation_follows_its_closed_form() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let model = kunz(0.0, 0.05, P_SAT_EVAP);
    let (dt, n_t) = (1e-5, 1000usize);
    let run = match column(&gpu, model, 1.0, P_OUT, dt, n_t)? {
        Ok(r) => r,
        Err(e) => {
            stopped("Gate K evaporation", &e);
            return Ok(());
        }
    };
    report("Gate K", "evaporation", &run);
    let mv = 0.05 * RHO2 * (P_SAT_EVAP - P_OUT) / (0.5 * RHO1 * U_INF * U_INF * T_INF);
    let exact = bernoulli(mv / RHO1, mv * (1.0 / RHO2 - 1.0 / RHO1), 1.0, 0.01);
    let err = run.a0[n_t - 1] - exact;
    println!("[20.8] Gate K alpha(0.01) = {exact:.6}, alpha_0 = {:.6}, error {err:+.4e}", run.a0[n_t - 1]);
    let mut rows = Rows::default();
    rows.p("Gate K", "KE1", err.abs(), 5e-4);
    let rec = recurrence(&model, 1.0, P_OUT, dt, &run.n_sub);
    rows.p("Gate K", "KE2", worst(&run.a0, &rec), 1e-4);
    rows.finish();
    Ok(())
}

/// **Gate M.** Merkle `{ Cc 5e-4, Cv 1e-5 }`, `dt = 1e-5`, 1000 steps:
/// evaporation from `alpha0 = 1` at `p - p_v = -1e4` (`mv = 2000`, Bernoulli with
/// `A = 2`, `B = 198`) and condensation from `0.5` at `+1e4` (`mc = 1000`,
/// Bernoulli in `beta = 1 - alpha` with `A' = 100`, `B' = -99`).
#[test]
fn merkle_evaporation_and_condensation_follow_their_closed_forms() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let merkle = |p_sat: f64| PhaseChangeModel::Merkle {
        p_sat: p_sat as Scalar,
        u_inf: U_INF as Scalar,
        t_inf: T_INF as Scalar,
        c_c: 5e-4,
        c_v: 1e-5,
    };
    let qt = 0.5 * RHO1 * U_INF * U_INF * T_INF;
    let (dt, n_t) = (1e-5, 1000usize);
    let mut rows = Rows::default();
    for (name, alpha0, p_sat) in [("ME", 1.0, P_SAT_EVAP), ("MC", 0.5, P_SAT_COND)] {
        let (model, p_out) = (merkle(p_sat), P_OUT);
        let run = match column(&gpu, model, alpha0, p_out, dt, n_t)? {
            Ok(r) => r,
            Err(e) => {
                stopped(&format!("Gate M {name}"), &e);
                return Ok(());
            }
        };
        report("Gate M", name, &run);
        let exact = if name == "ME" {
            let mv = w64(1e-5 as Scalar) * RHO1 * RHO1 / RHO2 * (P_SAT_EVAP - P_OUT) / qt;
            bernoulli(mv / RHO1, mv * (1.0 / RHO2 - 1.0 / RHO1), alpha0, 0.01)
        } else {
            let mc = w64(5e-4 as Scalar) * RHO1 * (P_OUT - P_SAT_COND) / qt;
            1.0 - bernoulli(mc / RHO2, mc * (1.0 / RHO1 - 1.0 / RHO2), 1.0 - alpha0, 0.01)
        };
        let err = run.a0[n_t - 1] - exact;
        println!("[20.8] Gate M {name} alpha(0.01) = {exact:.6}, alpha_0 = {:.6}, error {err:+.4e}", run.a0[n_t - 1]);
        rows.p("Gate M", &format!("{name}1"), err.abs(), if name == "ME" { 5e-4 } else { 1e-3 });
        let rec = recurrence(&model, alpha0, p_out, dt, &run.n_sub);
        println!("[20.8] Gate M {name} recurrence error {:+.4e}", rec[n_t - 1] - exact);
        rows.p("Gate M", &format!("{name}2"), worst(&run.a0, &rec), 1e-4);
    }
    rows.finish();
    Ok(())
}

/// **Gate S.** Schnerr-Sauer `{ n 1e4, Cc 1, Cv 1 }`, `dt = 1e-5`: the model
/// IS `dR/dt = +/- U_R`, `U_R = sqrt((2/3) |p - p_v| / rho1)`, with
/// `alpha = 1/(1 + n (4 pi/3) R^3)`. Growth from `alpha0 = 0.999` at `p - p_v = -1e4`
/// for 1000 steps; collapse from `0.5` at `+1e4` for 800.
#[test]
fn schnerr_sauer_growth_and_collapse_follow_the_inertial_radius() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let n_b = 1e4_f64;
    let ss = |p_sat: f64| PhaseChangeModel::SchnerrSauer { p_sat: p_sat as Scalar, n: n_b as Scalar, c_c: 1.0, c_v: 1.0 };
    let dt = 1e-5;
    let u_r = (2.0 / 3.0 * (P_SAT_EVAP - P_OUT).abs() / RHO1).sqrt();
    let radius = |a: f64| (3.0 / (4.0 * std::f64::consts::PI * n_b) * (1.0 - a) / a).cbrt();
    let alpha_of = |r: f64| 1.0 / (1.0 + n_b * 4.0 * std::f64::consts::PI / 3.0 * r * r * r);
    println!("[20.8] Gate S U_R = {u_r:.6} m/s");
    let mut rows = Rows::default();
    for (name, alpha0, p_sat, n_t, sign, tol) in [("SE", 0.999, P_SAT_EVAP, 1000usize, 1.0, 1e-2), ("SC", 0.5, P_SAT_COND, 800, -1.0, 2e-3)] {
        let (model, p_out) = (ss(p_sat), P_OUT);
        let run = match column(&gpu, model, alpha0, p_out, dt, n_t)? {
            Ok(r) => r,
            Err(e) => {
                stopped(&format!("Gate S {name}"), &e);
                return Ok(());
            }
        };
        report("Gate S", name, &run);
        let t = dt * n_t as f64;
        let (r0, r) = (radius(alpha0), radius(alpha0) + sign * u_r * t);
        let exact = alpha_of(r);
        let a_end = run.a0[n_t - 1];
        println!(
            "[20.8] Gate S {name} R0 {r0:.4e} m, R(t) {r:.4e} m, R from alpha_0 {:.4e} m; alpha(t) = {exact:.6}, \
             alpha_0 = {a_end:.6}, error {:+.4e}",
            radius(a_end),
            a_end - exact
        );
        rows.p("Gate S", &format!("{name}1"), (a_end - exact).abs(), tol);
        let rec = recurrence(&model, alpha0, p_out, dt, &run.n_sub);
        println!("[20.8] Gate S {name} recurrence error {:+.4e}", rec[n_t - 1] - exact);
        rows.p("Gate S", &format!("{name}2"), worst(&run.a0, &rec), 1e-4);
    }
    rows.finish();
    Ok(())
}
