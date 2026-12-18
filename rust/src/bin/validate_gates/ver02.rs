// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! Gate VER-02 (docs/19 4.3): the unsteady scalar convection-diffusion MMS,
//! the observed temporal order per ddt scheme on the exact trigonometric
//! field `vv::mms` carries - `VER02_2D`, the Roy form under the factor
//! `1 + 0.5 sin(2 pi t)`. The harness level of docs/19 7-1: this file drives
//! `ofgpu::scalar_transport` directly, and - for the fourth series -
//! `RasCore` with its time levels and step counter advanced BY THE HARNESS,
//! so the library's BDF2 is measured without touching a solver, driver,
//! kernel or numerics file. One mesh, the unit square at N = 32 cells per
//! side; REDUCED: three step counts 20/40/80, dt = 0.025/0.0125/0.00625, to
//! T = 0.5. The gate rows are the temporal self-convergence orders
//! log2(D(dt)/D(dt/2)) of the L2 differences, each within
//! [p_f - 0.3, p_f + 0.5] of its scheme's formal order p_f; a miss is
//! reported through the registry and the run goes on.
//!
//! Written from:
//!   P. J. Roache, *J. Fluids Eng.* 124 (2002) 4-10, DOI `10.1115/1.1436090`
//!     - manufactured solutions as code verification
//!   K. Salari, P. Knupp, Sandia report SAND2000-1444 (2000), DOI
//!     `10.2172/759450` - the procedure: verify the code against phi itself
//!   C. J. Roy, C. C. Nelson, T. M. Smith, C. C. Ober, *Int. J. Numer.
//!     Meth. Fluids* 44 (2004) 599-620, DOI `10.1002/fld.660` - the
//!     trigonometric form of phi and the scheme orders
//!   docs/19 4.3 (the case), 7-1 (the harness level), 8 (the result format)
//!
//! No GPL-licensed source was consulted.

use std::path::Path;
use std::time::Instant;

use ofgpu::blockgen::{build_mesh, BlockSpec, GradedAxis};
use ofgpu::error::IoContext;
use ofgpu::field::{BcKind, GpuScalarField, GpuSurfaceScalarField, GpuVectorField};
use ofgpu::field_ops::{self, FieldKernels};
use ofgpu::fv::{self, DivScheme, GradScheme, SnGradScheme};
use ofgpu::io::case::{
    LinearSolverKind, Preconditioner, SolverControls, TurbulenceControls, WallFunctionCoeffs,
};
use ofgpu::io::schemes::DivEntry;
use ofgpu::reference as cpu;
use ofgpu::scalar_transport::{ScalarTransport, ScalarTransportCoeffs};
use ofgpu::timescheme::{DdtScheme, TimeState};
use ofgpu::turbulence::{FlowState, RasCore};
use ofgpu::vv::mms::{GAMMA0, VER02_2D};
use ofgpu::vv::Level;
use ofgpu::{vv, DevBuf, Error, Gpu, GpuMesh, HostMesh, Result, Scalar, Vec3};

use super::ver01::{
    band_distance, cell_box, solve_tol, Chart, Document, Engine, EngineEntry, Engines, Metric,
    Series,
};
use crate::{Checks, GateReport, How, Uncertainty, Verdict};

/// The gate's name: `validate.rs` opens the scope with this constant and
/// [`check_ver02`] reports under it, so the two cannot drift apart.
pub(crate) const GATE: &str =
    "docs/19 4.3 Gate VER-02 unsteady scalar convection-diffusion MMS: the observed temporal \
     order per ddt scheme";

/// What the gate's rows are held against: the formal temporal order p_f of
/// each ddt scheme, the observed L2 self-convergence order within
/// [p_f - 0.3, p_f + 0.5] of it.
const AGAINST: &str = "the formal temporal orders p_f of the ddt schemes - Euler 1, backward 2, \
     Crank-Nicolson 2 - the observed L2 order within [p_f - 0.3, p_f + 0.5] on \
     dt = 0.025/0.0125/0.00625";

/// The cells per side of the one mesh.
const N: usize = 32;

/// The final time of every run.
const T_END: f64 = 0.5;

/// The three step counts, coarse to fine - REDUCED: dt = 0.025, 0.0125,
/// 0.00625.
const STEPS: [usize; 3] = [20, 40, 80];

/// The uncertainty line when the docs/19 94 study cannot run: the three
/// levels here are time steps on one mesh, not meshes.
const ONE_MESH: &str = "one mesh N = 32; the three levels are time steps dt, dt/2, dt/4";

/// Which harness a series drives.
#[derive(Clone, Copy, PartialEq)]
enum Via {
    /// `ofgpu::scalar_transport::ScalarTransport`, one `correct_with_source`
    /// per step.
    ScalarTransportPath,
    /// `RasCore` with its time levels and step counter advanced by the
    /// harness (docs/19 7-1) - the library's BDF2.
    RasCorePath,
}

/// The four series, in the gate's order: (label, path, scheme, p_f).
const SERIES: [(&str, Via, DdtScheme, f64); 4] = [
    ("Euler", Via::ScalarTransportPath, DdtScheme::Euler, 1.0),
    ("backward", Via::ScalarTransportPath, DdtScheme::Backward, 2.0),
    ("CrankNicolson 0.5", Via::ScalarTransportPath, DdtScheme::CrankNicolson(0.5), 2.0),
    ("backward, levels advanced by the harness", Via::RasCorePath, DdtScheme::Backward, 2.0),
];

/// One series as the runs measured it: the temporal self-convergence
/// differences and order, the errors against the exact cell average, the
/// volume means and their order, coarse to fine in `x`.
struct SeriesRun {
    label: &'static str,
    /// The scheme's formal temporal order, the metrics' expect column.
    p_f: f64,
    /// dt, coarse to fine: 0.025, 0.0125, 0.00625.
    x: [f64; 3],
    /// D[0] = L2(phi(dt) - phi(dt/2)), D[1] = L2(phi(dt/2) - phi(dt/4)).
    d: [f64; 2],
    /// log2(D[0]/D[1]); `None` when the series is unconverged or a
    /// difference is not finite and positive - an order from such a level
    /// is not an order.
    p: Option<f64>,
    /// The L2 error against the exact cell average, per level.
    e: [f64; 3],
    /// `vv::observed_order` on the mean levels, finest first.
    p_mean: Option<f64>,
    /// The most outer calls any step made.
    calls: usize,
    /// The worst residual over the steps ...
    final_res: f64,
    /// ... and the dt it happened on.
    final_res_dt: f64,
    converged: bool,
}

/// One run's outcome: the final cell field in f64, whether every step
/// closed, the worst residual over the steps, and the outer-call maximum.
struct RunOut {
    phi: Vec<f64>,
    converged: bool,
    final_res: f64,
    calls: usize,
}

/// The one mesh and the shared fields every run reads: built once in
/// [`check_ver02`], borrowed by every run.
struct Rig<'a> {
    hm: &'a HostMesh,
    gm: &'a GpuMesh,
    /// The per-cell boxes `(lo, hi)` the cell averages read.
    boxes: &'a [([f64; 3], [f64; 3])],
    /// The exact cell average at t = 0, the initial field.
    phi0: &'a [Scalar],
    /// The boundary face centres.
    b_centres: &'a [[f64; 3]],
    flow: &'a FlowState<'a>,
    nut_zero: &'a GpuScalarField,
    /// The per-cell source buffer, rewritten every step.
    su_buf: &'a mut DevBuf<Scalar>,
    fk: &'a FieldKernels,
}

/// The forcing time of the step that lands on `t_n`: the new level for Euler
/// and backward, the midpoint for CrankNicolson - the tree's theta method
/// (`timescheme::apply_theta`, SPEC-LIT 13.1 DESIGN) keeps the whole source
/// b at the new level, so the midpoint forcing is what makes theta 0.5
/// second order in the forcing.
fn forcing_time(scheme: DdtScheme, t_n: f64, dt: f64) -> f64 {
    match scheme {
        DdtScheme::CrankNicolson(_) => t_n - 0.5 * dt,
        _ => t_n,
    }
}

/// The gate's order: log2(D[0]/D[1]), `None` when the series is unconverged
/// or a difference is not finite and strictly positive.
fn observed_temporal_order(converged: bool, d: &[f64; 2]) -> Option<f64> {
    if converged && d[0].is_finite() && d[1].is_finite() && d[0] > 0.0 && d[1] > 0.0 {
        Some((d[0] / d[1]).log2())
    } else {
        None
    }
}

/// The volume-weighted L2 of a difference, as ver01's runs compute it:
/// sqrt(sum e^2 V / sum V).
fn l2(a: &[f64], b: &[f64], v: &[f64]) -> f64 {
    let mut ssq = 0.0f64;
    let mut vs = 0.0f64;
    for ((&x, &y), &w) in a.iter().zip(b).zip(v) {
        let e = x - y;
        ssq += e * e * w;
        vs += w;
    }
    (ssq / vs).sqrt()
}

/// The volume mean of a field.
fn mean_of(phi: &[f64], v: &[f64]) -> f64 {
    let mut s = 0.0f64;
    let mut vs = 0.0f64;
    for (&x, &w) in phi.iter().zip(v) {
        s += x * w;
        vs += w;
    }
    s / vs
}

/// An order for a note: three decimals, or n/a.
fn opt(p: Option<f64>) -> String {
    p.map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"))
}

/// The linear solver of the case: PBiCGStab, Diagonal precon, driven to
/// `solve_tol` with no relative stop.
fn pbicgstab() -> SolverControls {
    SolverControls {
        solver: LinearSolverKind::PBiCGStab,
        precon: Preconditioner::Diagonal,
        tolerance: solve_tol() as Scalar,
        rel_tol: 0.0,
        max_iter: 5000,
        ..SolverControls::default()
    }
}

/// The exact Dirichlet boundary values at `t_face`, uploaded and evaluated
/// so `bf` holds them before the step's assembly.
fn set_bc(gpu: &Gpu, f: &mut GpuScalarField, rig: &Rig<'_>, t_face: f64) -> Result<Vec<Scalar>> {
    let b: Vec<Scalar> = rig
        .b_centres
        .iter()
        .map(|&p| (VER02_2D.phi)(p, t_face) as Scalar)
        .collect();
    crate::upload_bc(gpu, f, &cpu::CpuScalarBc::dirichlet(&b), rig.hm, BcKind::Mixed)?;
    field_ops::correct_boundary_conditions(gpu, rig.fk, f, rig.gm)?;
    Ok(b)
}

/// The exact Dirichlet value must BE on the device before the first step,
/// or everything after measures the wrong problem.
fn check_bc(hm: &HostMesh, bf: &[Scalar], b: &[Scalar]) -> Result<()> {
    let tol_bc = if cfg!(feature = "single") { 1.0e-6 } else { 1.0e-12 };
    for i in 0..hm.n_boundary_faces {
        if cpu::is_empty_face(hm, i) {
            continue;
        }
        if (f64::from(bf[i]) - f64::from(b[i])).abs() > tol_bc {
            let p = hm.b_patch[i];
            return Err(Error::Config(format!(
                "VER-02: boundary face {i} of patch {} reads {} against the exact {}",
                hm.patches[p as usize].name,
                f64::from(bf[i]),
                f64::from(b[i]),
            )));
        }
    }
    Ok(())
}

/// The exact source at `t_face` as a per-cell cell average, into the rig's
/// shared device buffer.
fn set_source(gpu: &Gpu, rig: &mut Rig<'_>, t_face: f64) -> Result<()> {
    let u = VER02_2D.u0;
    let su: Vec<Scalar> = rig
        .boxes
        .iter()
        .map(|&(lo, hi)| VER02_2D.source_cell_average(lo, hi, t_face, u, GAMMA0) as Scalar)
        .collect();
    gpu.write(rig.su_buf, &su)?;
    Ok(())
}

/// One ScalarTransport-path run: `n_steps` steps of `dt`, the exact
/// Dirichlet face values re-uploaded at every step's forcing time, the exact
/// source as a per-cell cell average, ONE `correct_with_source` per step (a
/// second call would advance time again). Each call opens its own time step
/// (T20-TS-01, SPEC-LIT 13.3): backward rotates f00 <- f0 <- f and advances
/// the Ddt step counter from the second step on, so the first step takes the
/// Euler row and the rest are BDF2; every other scheme refreshes f0 only.
/// CrankNicolson's ddt is added after the boundary fold with the theta
/// weighting applied to the spatial operator (SPEC-LIT 13.1).
fn run_scalar(
    gpu: &Gpu,
    rig: &mut Rig<'_>,
    dt: f64,
    scheme: DdtScheme,
    n_steps: usize,
) -> Result<RunOut> {
    let mut ctrl = TurbulenceControls::default();
    ctrl.k_relax = 1.0;
    ctrl.ddt = scheme;
    ctrl.steady = false;
    ctrl.delta_t = dt as Scalar;
    ctrl.sn_grad = SnGradScheme::Uncorrected;
    ctrl.n_non_orth_correctors = 0;
    ctrl.grad_scheme = GradScheme::GAUSS;
    ctrl.k_solver = pbicgstab();
    let mut heat = ScalarTransport::new(
        gpu,
        rig.hm,
        rig.gm,
        "phi",
        ScalarTransportCoeffs { pr: 1.0, prt: 1.0 },
        ctrl,
    )?;
    heat.set_convection(DivEntry { scheme: DivScheme::Central, bounded: false });

    // The initial field: the exact cell average at t = 0, the exact
    // Dirichlet values at t = 0, then `initialise` seeds f0.
    gpu.write(&mut heat.field_mut().f, rig.phi0)?;
    set_bc(gpu, heat.field_mut(), rig, 0.0)?;
    heat.initialise(gpu)?;

    let mut res = 0.0f64;
    let mut converged = true;
    for k in 0..n_steps {
        let t_n = (k as f64 + 1.0) * dt;
        let t_f = forcing_time(scheme, t_n, dt);
        let b = set_bc(gpu, heat.field_mut(), rig, t_f)?;
        if k == 0 {
            check_bc(rig.hm, &gpu.download(&heat.field().bf)?, &b)?;
        }
        set_source(gpu, rig, t_f)?;
        let perf = heat.correct_with_source(gpu, rig.flow, rig.nut_zero, Some(&*rig.su_buf))?;
        res = res.max(f64::from(perf.final_residual));
        converged &= perf.converged;
    }
    let phi = gpu.download(&heat.field().f)?;
    Ok(RunOut {
        phi: phi.iter().map(|&v| f64::from(v)).collect(),
        converged,
        final_res: res,
        // One outer call per step: the single correct_with_source.
        calls: 1,
    })
}

/// One RasCore-path run (docs/19 7-1 harness level): the library's own BDF2,
/// with `psi`'s time levels rotated and `core.ddt.state`'s step counter
/// advanced BY THE HARNESS once per step, and the outer loop - the same
/// implicit solve, the levels NOT rotated again - run until the incoming
/// residual sits under the floor. The BC and the source are set at the new
/// time `t_n`, backward's forcing time.
fn run_ras_core(gpu: &Gpu, rig: &mut Rig<'_>, dt: f64, n_steps: usize) -> Result<RunOut> {
    let mut ctrl = TurbulenceControls::default();
    ctrl.k_relax = 1.0;
    ctrl.ddt = DdtScheme::Backward;
    ctrl.steady = false;
    ctrl.delta_t = dt as Scalar;
    ctrl.sn_grad = SnGradScheme::Uncorrected;
    ctrl.n_non_orth_correctors = 0;
    ctrl.grad_scheme = GradScheme::GAUSS;
    ctrl.k_solver = pbicgstab();
    let no_wall = ofgpu::field_setup::WallFaces::none(rig.hm.n_boundary_faces);
    let no_rough = ofgpu::field_setup::NutRoughness::none(rig.hm.n_boundary_faces);
    let mut core = RasCore::new(
        gpu,
        rig.hm,
        rig.gm,
        ctrl,
        WallFunctionCoeffs::default(),
        &no_wall,
        &no_rough,
    )?;

    let mut psi = GpuScalarField::zeros(gpu, rig.gm, "psi")?;
    gpu.write(&mut psi.f, rig.phi0)?;
    set_bc(gpu, &mut psi, rig, 0.0)?;
    field_ops::correct_boundary_conditions(gpu, &core.fld, &mut psi, rig.gm)?;
    // f0 = f00 = f: two rotations seed both old levels with the initial
    // field, so the first BDF2 step differences against real levels.
    field_ops::advance_time_levels(gpu, &core.fld, &mut psi)?;
    field_ops::advance_time_levels(gpu, &core.fld, &mut psi)?;

    let sc = core.ctrl.k_solver;
    let conv = DivEntry { scheme: DivScheme::Central, bounded: false };
    let target = if cfg!(feature = "single") { 1.0e-5 } else { 1.0e-11 };
    let mut calls = 0usize;
    let mut res = 0.0f64;
    let mut converged = true;
    for k in 0..n_steps {
        // Rotate psi^{n-2} <- psi^{n-1} <- psi, ONCE, then open the step.
        field_ops::advance_time_levels(gpu, &core.fld, &mut psi)?;
        core.ddt.state = TimeState {
            dt: dt as Scalar,
            dt_old: dt as Scalar,
            step: k as u64,
            time: (k as f64 * dt) as Scalar,
        };
        let t_n = (k as f64 + 1.0) * dt;
        let b = set_bc(gpu, &mut psi, rig, t_n)?;
        if k == 0 {
            check_bc(rig.hm, &gpu.download(&psi.bf)?, &b)?;
        }
        set_source(gpu, rig, t_n)?;

        // The outer loop: re-assemble and re-solve WITHOUT rotating the
        // levels until the incoming residual is under the floor. A cap hit
        // is a note, not an error.
        let mut step_calls = 0usize;
        let mut closing;
        loop {
            core.assemble_transport(gpu, rig.flow, &psi, conv, 1.0)?;
            fv::fvm_su(gpu, &core.fv, &mut core.a, rig.gm, &*rig.su_buf, 1.0)?;
            let perf = core.solve_equation(gpu, &mut psi, 1.0, &sc, false)?;
            field_ops::correct_boundary_conditions(gpu, &core.fld, &mut psi, rig.gm)?;
            step_calls += 1;
            closing = f64::from(perf.initial_residual);
            if closing <= target || step_calls >= 50 {
                break;
            }
        }
        converged &= closing <= target;
        calls = calls.max(step_calls);
        res = res.max(closing);
    }
    let phi = gpu.download(&psi.f)?;
    Ok(RunOut {
        phi: phi.iter().map(|&v| f64::from(v)).collect(),
        converged,
        final_res: res,
        calls,
    })
}

/// The gate: four series x three step counts, the temporal self-convergence
/// order rows, the result document, and one registry verdict if anything
/// missed. A miss or an unconverged run never returns Err.
#[allow(clippy::too_many_lines)]
pub(crate) fn check_ver02(c: &mut Checks, gpu: &Gpu) -> Result<()> {
    let t0 = Instant::now();

    // The one mesh: the unit square at N cells per side, z one cell thick -
    // ver01's block, N = 32.
    let h = 1.0 / N as f64;
    let hm = build_mesh(&BlockSpec {
        x: GradedAxis { lo: 0.0, hi: 1.0, n: N, expansion: 1.0, two_sided: false },
        y: GradedAxis { lo: 0.0, hi: 1.0, n: N, expansion: 1.0, two_sided: false },
        z: GradedAxis { lo: 0.0, hi: h as Scalar, n: 1, expansion: 1.0, two_sided: false },
        patch_name: ["left", "right", "bottom", "top", "front", "back"].map(String::from),
        patch_type: ["patch", "patch", "patch", "patch", "empty", "empty"].map(String::from),
        windows: Vec::new(),
        cyclic: Vec::new(),
    })?;
    let gm = GpuMesh::upload(gpu, &hm)?;
    let g = hm.geom64();

    // The geometry every run reads, f64, computed once: the cell boxes, the
    // volumes, the exact cell averages at t = 0 and T_END, the boundary
    // face centres.
    let boxes: Vec<([f64; 3], [f64; 3])> = (0..hm.n_cells).map(|i| cell_box(&g, i, h)).collect();
    let volumes: Vec<f64> = (0..hm.n_cells).map(|i| g.v[i]).collect();
    let phi0: Vec<Scalar> = boxes
        .iter()
        .map(|&(lo, hi)| VER02_2D.phi_cell_average(lo, hi, 0.0) as Scalar)
        .collect();
    let exact: Vec<f64> = boxes
        .iter()
        .map(|&(lo, hi)| VER02_2D.phi_cell_average(lo, hi, T_END))
        .collect();
    let b_centres: Vec<[f64; 3]> = (0..hm.n_boundary_faces)
        .map(|i| [g.b_cf[i].x, g.b_cf[i].y, g.b_cf[i].z])
        .collect();

    // The flow: U in every cell, the face flux U . Sf from the f64
    // geometry, nut zero, nu = Gamma - identical for every run.
    let u = VER02_2D.u0;
    let mut vel = GpuVectorField::zeros(gpu, &gm, "U")?;
    let uv = Vec3::new(u[0] as Scalar, u[1] as Scalar, u[2] as Scalar);
    gpu.write(&mut vel.f, &vec![uv; hm.n_cells])?;
    gpu.write(&mut vel.bf, &vec![uv; hm.n_boundary_faces])?;
    let mut flux = GpuSurfaceScalarField::zeros(gpu, &gm, "phi")?;
    let face_flux = |s: &ofgpu::DVec3| (u[0] * s.x + u[1] * s.y + u[2] * s.z) as Scalar;
    let flux_f: Vec<Scalar> = (0..hm.n_internal_faces).map(|i| face_flux(&g.sf[i])).collect();
    let flux_b: Vec<Scalar> = (0..hm.n_boundary_faces).map(|i| face_flux(&g.b_sf[i])).collect();
    gpu.write(&mut flux.f, &flux_f)?;
    gpu.write(&mut flux.bf, &flux_b)?;
    let nut_zero = GpuScalarField::zeros(gpu, &gm, "nut")?;
    let su_init = vec![0.0 as Scalar; hm.n_cells];
    let mut su_buf: DevBuf<Scalar> = gpu.upload(&su_init)?;
    let fk = FieldKernels::new(gpu)?;
    let flow = FlowState::new(&vel, &flux, GAMMA0 as Scalar);
    let mut rig = Rig {
        hm: &hm,
        gm: &gm,
        boxes: &boxes,
        phi0: &phi0,
        b_centres: &b_centres,
        flow: &flow,
        nut_zero: &nut_zero,
        su_buf: &mut su_buf,
        fk: &fk,
    };

    // The gate: four series x three step counts, the self-convergence
    // orders, the result document, one registry verdict if anything missed.
    let dts = [T_END / STEPS[0] as f64, T_END / STEPS[1] as f64, T_END / STEPS[2] as f64];
    let mut runs: Vec<SeriesRun> = Vec::new();
    let mut missed: Vec<String> = Vec::new();
    let mut first_missed_means: Option<[Level; 3]> = None;
    let mut floor = 0.0f64;
    let mut max_db = [0.0f64; 3];
    let mut st_bdf2_phi: Option<Vec<Vec<f64>>> = None;

    for (si, series) in SERIES.iter().enumerate() {
        let (label, via, scheme, p_f) = *series;
        let mut phis: Vec<Vec<f64>> = Vec::new();
        let mut calls = 0usize;
        let mut res = 0.0f64;
        let mut res_dt = dts[0];
        let mut converged = true;
        for (li, &n_steps) in STEPS.iter().enumerate() {
            let dt = dts[li];
            let out = match via {
                Via::ScalarTransportPath => run_scalar(gpu, &mut rig, dt, scheme, n_steps)?,
                Via::RasCorePath => run_ras_core(gpu, &mut rig, dt, n_steps)?,
            };
            calls = calls.max(out.calls);
            if out.final_res > res {
                res = out.final_res;
                res_dt = dt;
            }
            converged &= out.converged;
            if !out.converged {
                c.note(&format!(
                    "UNCONVERGED: {label}, dt {dt:.5}, residual {:.3e}",
                    out.final_res
                ));
            }
            phis.push(out.phi);
        }

        // The measures, all in f64 on the host. The gate quantity is the
        // temporal self-convergence order: the spatial error is the same in
        // all three runs of a series - one mesh, one convection scheme - and
        // cancels in the differences, so the limit is the semi-discrete
        // solution.
        let d = [l2(&phis[0], &phis[1], &volumes), l2(&phis[1], &phis[2], &volumes)];
        let p = observed_temporal_order(converged, &d);
        let e = [
            l2(&phis[0], &exact, &volumes),
            l2(&phis[1], &exact, &volumes),
            l2(&phis[2], &exact, &volumes),
        ];
        let mean =
            [mean_of(&phis[0], &volumes), mean_of(&phis[1], &volumes), mean_of(&phis[2], &volumes)];
        // Finest first, as vv takes them: dt/4, dt/2, dt.
        let means_lv = [
            Level { h: dts[2] as Scalar, value: mean[2] as Scalar },
            Level { h: dts[1] as Scalar, value: mean[1] as Scalar },
            Level { h: dts[0] as Scalar, value: mean[0] as Scalar },
        ];
        let p_mean = vv::observed_order(&means_lv).ok().and_then(|t| t.p).map(f64::from);
        c.note(&format!(
            "{label}: D {:.3e} {:.3e} | p {} | E {:.3e} {:.3e} {:.3e} | p_mean {} | \
             worst residual {res:.3e} | max outer calls {calls}",
            d[0],
            d[1],
            opt(p),
            e[0],
            e[1],
            e[2],
            opt(p_mean),
        ));

        // The gate row: the self-convergence order inside its formal band,
        // and only that - never widened.
        let what = format!(
            "VER-02: observed temporal order, {label}, within [{:.1}, {:.1}]",
            p_f - 0.3,
            p_f + 0.5
        );
        let err = band_distance(p, p_f);
        c.check_p(&what, err as Scalar, 0.0);
        if err > 0.0 {
            // The measured value goes in a note WITHOUT the verdict word -
            // §69.2 lets that word through the registry only, and the
            // registry prints it below, in the report's detail.
            c.note(&format!("out of band: {what}: measured {}", opt(p)));
            missed.push(format!("MISSED: {what}: measured {}", opt(p)));
            if first_missed_means.is_none() {
                first_missed_means = Some(means_lv);
            }
        }

        // The spatial floor: Richardson with p_f 2 on the harness-advanced
        // BDF2 run - its phi(dt/4) plus one third of its difference to
        // phi(dt/2), against the exact cell average. Recorded, not gated.
        if via == Via::RasCorePath {
            let shifted: Vec<f64> = phis[2]
                .iter()
                .zip(&phis[1])
                .map(|(&f2, &f1)| f2 + (f2 - f1) / 3.0)
                .collect();
            floor = l2(&shifted, &exact, &volumes);
        }
        // The diagnostic: backward through ScalarTransport (series 2, whose
        // `correct` opens the steps itself) against backward through RasCore
        // with the levels and the counter advanced by the harness (series
        // 4) - the same BDF2 on the same equation by two routes, so the two
        // fields should differ by the linear solver's tolerance only.
        if si == 1 {
            st_bdf2_phi = Some(phis.clone());
        }
        if si == 3 {
            if let Some(st) = &st_bdf2_phi {
                for (l, mx) in max_db.iter_mut().enumerate() {
                    *mx = phis[l]
                        .iter()
                        .zip(&st[l])
                        .map(|(&x, &y)| (x - y).abs())
                        .fold(0.0f64, f64::max);
                }
            }
        }
        runs.push(SeriesRun {
            label,
            p_f,
            x: dts,
            d,
            p,
            e,
            p_mean,
            calls,
            final_res: res,
            final_res_dt: res_dt,
            converged,
        });
    }
    write_document(c, &runs, floor, &max_db)?;
    c.note(&format!("section wall time {:.1} s", t0.elapsed().as_secs_f64()));

    if !missed.is_empty() {
        let means = first_missed_means.expect("a miss recorded its mean levels");
        let uncertainty = match vv::grid_study(&means) {
            Ok(s) => Uncertainty::Study(s),
            Err(_) => Uncertainty::SingleMesh(ONE_MESH),
        };
        c.report(GateReport {
            verdict: Verdict::Misses,
            how: How::Live,
            gate: GATE,
            against: AGAINST,
            headline: format!(
                "{} of the 4 observed temporal orders leave the bands of docs/19 4.3",
                missed.len()
            ),
            detail: missed,
            uncertainty: Some(uncertainty),
        });
    }
    Ok(())
}

/// The document, built whole: `engine`'s runs as the fresh half, the other
/// engine's parts kept from `existing` when it parses (its engines entry,
/// its series, its metrics column matched by label, its prefixed notes).
/// The same inputs give byte-identical output.
fn build_document(
    engine: Engine,
    runs: &[SeriesRun],
    floor: f64,
    max_db: &[f64; 3],
    existing: Option<&str>,
) -> Result<String> {
    let other = engine.other();
    let prev: Option<Document> = existing.and_then(|t| serde_json::from_str(t).ok());

    let ran_entry = EngineEntry {
        label: engine.label().to_string(),
        comparable: true,
        reason: "ran: REDUCED, one mesh N = 32, 3 time steps dt = 0.025/0.0125/0.00625 to \
                 T = 0.5"
            .to_string(),
    };
    let idle_entry = |e: Engine| EngineEntry {
        label: e.label().to_string(),
        comparable: false,
        reason: "not run: run the VER-02 section of ofgpu-validate built with this engine"
            .to_string(),
    };
    let other_entry = prev
        .as_ref()
        .map(|d| match other {
            Engine::F64 => d.engines.f64_.clone(),
            Engine::Single => d.engines.single.clone(),
        })
        .unwrap_or_else(|| idle_entry(other));
    let engines = match engine {
        Engine::F64 => Engines { f64_: ran_entry, single: other_entry },
        Engine::Single => Engines { f64_: other_entry, single: ran_entry },
    };

    // Chart 1: the temporal self-convergence differences, per series, with
    // the two slope references - through Euler's first point and through the
    // harness BDF2's.
    let title1 =
        "temporal self-convergence: L2 of phi(dt) - phi(dt/2) at T = 0.5, N = 32".to_string();
    let mine1: Vec<Series> = runs
        .iter()
        .map(|r| Series {
            label: format!("{} ({})", r.label, engine.key()),
            engine: engine.key().to_string(),
            style: engine.style().to_string(),
            x: vec![r.x[0], r.x[1]],
            y: vec![r.d[0], r.d[1]],
        })
        .collect();
    let theirs1: Vec<Series> = prev
        .as_ref()
        .and_then(|d| d.charts.iter().find(|ch| ch.title == title1))
        .map(|ch| ch.series.iter().filter(|s| s.engine == other.key()).cloned().collect())
        .unwrap_or_default();
    let mut series1 = merge_series(other, mine1, theirs1);
    for (ref_label, slope, si) in [("slope 1", 1.0, 0usize), ("slope 2", 2.0, 3usize)] {
        push_ref(&mut series1, ref_label, slope, SERIES[si].0)?;
    }
    let mut charts: Vec<Chart> = Vec::new();
    charts.push(Chart {
        title: title1,
        x_label: "dt".to_string(),
        y_label: "L2 of phi(dt) - phi(dt/2)".to_string(),
        x_log: true,
        y_log: true,
        caption: "log-log L2 of the consecutive-level differences against dt for the four \
                  series on N = 32, with slope 1 through Euler's first point and slope 2 \
                  through the harness-advanced BDF2's"
            .to_string(),
        series: series1,
    });

    // Chart 2: the errors against the exact cell average, with the spatial
    // floor this engine measured as the dashed reference.
    let title2 = "L2 error against the exact cell average at T = 0.5, N = 32".to_string();
    let mine2: Vec<Series> = runs
        .iter()
        .map(|r| Series {
            label: format!("{} ({})", r.label, engine.key()),
            engine: engine.key().to_string(),
            style: engine.style().to_string(),
            x: r.x.to_vec(),
            y: r.e.to_vec(),
        })
        .collect();
    let theirs2: Vec<Series> = prev
        .as_ref()
        .and_then(|d| d.charts.iter().find(|ch| ch.title == title2))
        .map(|ch| ch.series.iter().filter(|s| s.engine == other.key()).cloned().collect())
        .unwrap_or_default();
    let mut series2 = merge_series(other, mine2, theirs2);
    series2.push(Series {
        label: "spatial floor".to_string(),
        engine: "ref".to_string(),
        style: "dash".to_string(),
        x: runs[0].x.to_vec(),
        y: vec![floor; 3],
    });
    charts.push(Chart {
        title: title2,
        x_label: "dt".to_string(),
        y_label: "L2 error of phi".to_string(),
        x_log: true,
        y_log: true,
        caption: "log-log L2 error against the exact cell average against dt for the four \
                  series on N = 32, with the Richardson spatial floor of the harness-advanced \
                  BDF2 run as the dashed line"
            .to_string(),
        series: series2,
    });
    build_document_rest(engine, other, runs, prev, engines, charts, floor, max_db)
}

/// The two engines' series in one list, f64 first when both are present.
fn merge_series(other: Engine, mine: Vec<Series>, theirs: Vec<Series>) -> Vec<Series> {
    let mut series = Vec::with_capacity(mine.len() + theirs.len());
    if other == Engine::F64 {
        series.extend(theirs);
        series.extend(mine);
    } else {
        series.extend(mine);
        series.extend(theirs);
    }
    series
}

/// The slope reference through the named series' first point: same x,
/// `y = y0 (x/x0)^slope`, dash, engine "ref". The series is taken from the
/// merged list, the f64 engine's first, else the single one.
fn push_ref(series: &mut Vec<Series>, ref_label: &str, slope: f64, base: &str) -> Result<()> {
    let want = |l: &str| format!("{base} ({l})");
    let src = series
        .iter()
        .find(|s| s.label == want("f64"))
        .or_else(|| series.iter().find(|s| s.label == want("single")));
    let Some(s) = src else {
        return Err(Error::Config(format!(
            "VER-02: no {base} series for the {ref_label} reference"
        )));
    };
    let (x0, y0) = (s.x[0], s.y[0]);
    series.push(Series {
        label: ref_label.to_string(),
        engine: "ref".to_string(),
        style: "dash".to_string(),
        x: s.x.clone(),
        y: s.x.iter().map(|&x| y0 * (x / x0).powf(slope)).collect(),
    });
    Ok(())
}

/// `build_document`'s second half: the metrics, the notes and the bytes.
#[allow(clippy::too_many_lines)]
fn build_document_rest(
    engine: Engine,
    other: Engine,
    runs: &[SeriesRun],
    prev: Option<Document>,
    engines: Engines,
    charts: Vec<Chart>,
    floor: f64,
    max_db: &[f64; 3],
) -> Result<String> {
    // Two rows per series, in the series' order: the gated L2 order of the
    // differences and the recorded order of the volume mean.
    let mut metrics: Vec<Metric> = Vec::new();
    for r in runs {
        for (label, p) in [
            (format!("observed temporal order L2 of differences, {}", r.label), r.p),
            (
                format!(
                    "observed temporal order of the volume mean (vv::observed_order), {}",
                    r.label
                ),
                r.p_mean,
            ),
        ] {
            let kept = prev.as_ref().and_then(|d| {
                d.metrics
                    .iter()
                    .find(|m| m.label == label)
                    .and_then(|m| match other {
                        Engine::F64 => m.f64_,
                        Engine::Single => m.single,
                    })
            });
            let m = match engine {
                Engine::F64 => Metric { label, f64_: p, single: kept, expect: r.p_f },
                Engine::Single => Metric { label, f64_: kept, single: p, expect: r.p_f },
            };
            metrics.push(m);
        }
    }

    let mut notes = vec![
        "REDUCED: one uniform mesh, the unit square at N = 32 cells per side, 2-D (VER02_2D); \
         the three levels are time steps dt = 0.025/0.0125/0.00625 (20/40/80 steps, coarse to \
         fine) to T = 0.5"
            .to_string(),
        "the gate quantity is the temporal self-convergence order p = log2(D(dt)/D(dt/2)) of the \
         volume-weighted L2 of the consecutive-level differences: the spatial error is the same \
         in all three runs of a series - one mesh, one convection scheme - and cancels in the \
         differences, so the limit is the semi-discrete solution. The L2 error against the \
         exact cell average is recorded with the spatial floor (chart 2's dashed line), not \
         gated"
            .to_string(),
        "the forcing time of a step landing on t_n is t_n for Euler and backward, and \
         t_n - dt/2 for CrankNicolson: the tree's theta method (timescheme::apply_theta, \
         SPEC-LIT 13.1 DESIGN) keeps the whole source b at the new level, so the midpoint \
         forcing is what makes theta 0.5 second order in the forcing"
            .to_string(),
        "convection is Central, unbounded, at cell Pe 0.73 (|U| h / Gamma with h = 1/32, Gamma = \
         0.05): the matrix is an M-matrix, so relax at alpha 1 changes nothing, and Central \
         carries no deferred correction, so one linear solve closes a step; the RasCore series \
         measures the same equation through its own outer loop"
            .to_string(),
        "start-up: the tree's DdtScheme::coeffs gives backward Euler coefficients at step 0; \
         ScalarTransport opens one time step per correct (T20-TS-01, SPEC-LIT 13.3), rotating \
         f00 <- f0 <- f and advancing the Ddt step counter from the second call on, so \
         backward through it is BDF2 after one Euler-row step; series 4 advances the levels \
         and the counter itself and is the same BDF2 by the harness's own route"
            .to_string(),
        "CrankNicolson: RasCore leaves a CrankNicolson equation's ddt out of the assembly and \
         applies apply_theta after relax, the wall constraint and the boundary fold, then the \
         Euler-row ddt (T20-TS-01, SPEC-LIT 13.1), so the theta weighting acts on the spatial \
         operator of ScalarTransport and of every RAS model"
            .to_string(),
        "the gate rows are the L2 self-convergence orders only, each within [p_f - 0.3, \
         p_f + 0.5] of its scheme's formal temporal order p_f (Euler 1, backward 2, \
         Crank-Nicolson 2); the volume-mean orders p_mean are recorded, not gated"
            .to_string(),
        "harness level: the gate drives ofgpu::scalar_transport and RasCore directly with the \
         exact MMS source as a per-cell su through correct_with_source and \
         assemble_transport + fvm_su + solve_equation; no solver, driver, kernel or numerics \
         file is changed"
            .to_string(),
    ];
    let prefix_other = format!("{}: ", other.key());
    if let Some(d) = &prev {
        for n in &d.notes {
            if n.starts_with(&prefix_other) {
                notes.push(n.clone());
            }
        }
    }
    notes.push(format!("{}: {}", engine.key(), engine_note(runs, floor, max_db)));

    let doc = Document {
        section: "VER-02".to_string(),
        engines,
        field: None,
        charts,
        metrics,
        notes,
    };
    let mut text = serde_json::to_string_pretty(&doc).map_err(|e| {
        Error::Config(format!("VER-02: the result document does not serialise: {e}"))
    })?;
    text.push('\n');
    Ok(text)
}

/// One engine's note: the worst residual with its series and dt, the most
/// outer calls, the spatial floor, the max difference per level between
/// backward through ScalarTransport and backward with harness-advanced
/// levels, and every UNCONVERGED series.
fn engine_note(runs: &[SeriesRun], floor: f64, max_db: &[f64; 3]) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(w) = runs.iter().max_by(|a, b| a.final_res.total_cmp(&b.final_res)) {
        parts.push(format!(
            "worst residual {:.3e} ({}, dt {:.5})",
            w.final_res, w.label, w.final_res_dt
        ));
    }
    if let Some(mx) = runs.iter().map(|r| r.calls).max() {
        parts.push(format!("max outer calls {mx}"));
    }
    parts.push(format!("spatial floor {:.3e}", floor));
    parts.push(format!(
        "backward vs backward with harness-advanced levels, max |phi difference| per level \
         {:.3e} {:.3e} {:.3e}",
        max_db[0], max_db[1], max_db[2]
    ));
    for r in runs.iter().filter(|r| !r.converged) {
        parts.push(format!(
            "UNCONVERGED: {}, dt {:.5}, residual {:.3e}",
            r.label, r.final_res_dt, r.final_res
        ));
    }
    parts.join("; ")
}

/// The result file, merged over whatever an earlier engine wrote.
fn write_document(c: &mut Checks, runs: &[SeriesRun], floor: f64, max_db: &[f64; 3]) -> Result<()> {
    let results_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/vv/results");
    std::fs::create_dir_all(&results_dir).path(&results_dir)?;
    let path = results_dir.join("VER-02.json");
    let existing = std::fs::read_to_string(&path).ok();
    if let Some(text) = &existing {
        if serde_json::from_str::<Document>(text).is_err() {
            c.note("the existing docs/vv/results/VER-02.json does not parse; starting fresh");
        }
    }
    let text = build_document(Engine::this(), runs, floor, max_db, existing.as_deref())?;
    std::fs::write(&path, &text).path(&path)?;
    c.note("wrote docs/vv/results/VER-02.json");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four synthetic runs, deterministic in (base, seed): one per series,
    /// three levels with exact power-law errors, so a host test can build
    /// whole documents without a GPU.
    fn synthetic_runs(base: f64, seed: f64) -> Vec<SeriesRun> {
        let dts = [T_END / 20.0, T_END / 40.0, T_END / 80.0];
        SERIES
            .iter()
            .enumerate()
            .map(|(si, (label, _, _, p_f))| {
                let b = base * (1.0 + seed * si as f64);
                SeriesRun {
                    label,
                    p_f: *p_f,
                    x: dts,
                    d: [b, b / 2.0],
                    p: Some(p_f - 0.02),
                    e: [b * 4.0, b * 2.0, b],
                    p_mean: Some(*p_f + 0.01),
                    calls: 1 + si,
                    final_res: 1.0e-13 * (si + 1) as f64,
                    final_res_dt: dts[2],
                    converged: true,
                }
            })
            .collect()
    }

    /// The gate's order on synthetic power-law fields `phi_l = a + c dt^p`
    /// per cell: p = 1 and p = 2 come out to 1e-12 on a weighted mesh, a
    /// zero difference carries no order, and neither does an unconverged
    /// series or a non-finite one.
    #[test]
    fn ver02_temporal_order_of_differences() {
        let dts = [T_END / 20.0, T_END / 40.0, T_END / 80.0];
        let v = [0.5f64, 1.0, 2.0, 1.0, 0.25, 3.0, 1.0];
        for (p_f, want) in [(1.0, 1.0), (2.0, 2.0)] {
            // c large against a, so the fields' ulp noise sits far below the
            // 1e-12 the order is held to.
            let phi: [Vec<f64>; 3] =
                std::array::from_fn(|l| vec![1.5 + 1.0e6 * dts[l].powf(p_f); 7]);
            let d = [l2(&phi[0], &phi[1], &v), l2(&phi[1], &phi[2], &v)];
            let p = observed_temporal_order(true, &d).expect("an order");
            assert!((p - want).abs() <= 1e-12, "p_f {p_f} fields gave {p}");
        }
        assert!(observed_temporal_order(true, &[0.0, 1.0]).is_none());
        assert!(observed_temporal_order(false, &[1.0e-3, 5.0e-4]).is_none());
        assert!(observed_temporal_order(true, &[f64::NAN, 1.0]).is_none());
        assert!(observed_temporal_order(true, &[f64::INFINITY, 1.0]).is_none());
    }

    /// Two builds of the same synthetic run set are byte-identical, and the
    /// document carries exactly the keys of docs/19 8: two charts - the
    /// first with the four series plus the two slope references, the second
    /// with the four plus the floor - and 8 metric rows.
    #[test]
    fn ver02_document_is_deterministic() {
        let runs = synthetic_runs(1.0e-5, 17.0);
        let floor = 3.0e-7;
        let de = [1.0e-16, 0.0, 0.0];
        let a = build_document(Engine::F64, &runs, floor, &de, None).expect("the document builds");
        let b = build_document(Engine::F64, &runs, floor, &de, None).expect("the document builds");
        assert_eq!(a, b, "the same inputs gave different bytes");
        let d: serde_json::Value = serde_json::from_str(&a).expect("parses");
        let keys: Vec<&str> =
            d.as_object().expect("object").keys().map(|s| s.as_str()).collect();
        let want = ["section", "engines", "field", "charts", "metrics", "notes"];
        assert_eq!(keys.len(), want.len());
        for k in want {
            assert!(keys.contains(&k), "the top-level key {k} is missing");
        }
        // The parsed Value sorts keys, so the declared ORDER is checked on
        // the bytes: the six keys appear top-level in docs/19 8's order.
        let mut at = 0usize;
        for k in want {
            let needle = format!("\"{k}\":");
            let p = a.find(&needle).unwrap_or_else(|| panic!("no key {k} in the bytes"));
            assert!(p >= at, "the key {k} is out of docs/19 8's order");
            at = p;
        }
        assert_eq!(d["section"], "VER-02");
        let charts = d["charts"].as_array().expect("charts");
        assert_eq!(charts.len(), 2);
        assert_eq!(charts[0]["series"].as_array().expect("series").len(), 6);
        assert_eq!(charts[1]["series"].as_array().expect("series").len(), 5);
        assert_eq!(d["metrics"].as_array().expect("metrics").len(), 8);
        assert_eq!(charts[0]["series"][0]["label"], "Euler (f64)");
        assert_eq!(charts[0]["series"][4]["label"], "slope 1");
        assert_eq!(charts[0]["series"][5]["label"], "slope 2");
        assert_eq!(charts[0]["series"][5]["engine"], "ref");
        assert_eq!(charts[0]["series"][5]["style"], "dash");
        assert_eq!(charts[1]["series"][4]["label"], "spatial floor");
        assert_eq!(charts[1]["series"][4]["engine"], "ref");
    }

    /// The merge: a single build over an existing f64 document keeps the
    /// f64 values, series and prefixed notes and fills the single column;
    /// rebuilding f64 from the merged document keeps the single column in
    /// turn.
    #[test]
    fn ver02_merge_keeps_the_other_engine() {
        let f64_runs = synthetic_runs(1.0e-5, 17.0);
        let f64_doc =
            build_document(Engine::F64, &f64_runs, 3.0e-7, &[0.0; 3], None).expect("f64 doc");
        let single_runs = synthetic_runs(5.0e-4, 23.0);
        let merged = build_document(
            Engine::Single,
            &single_runs,
            7.0e-6,
            &[1.0e-15; 3],
            Some(&f64_doc),
        )
        .expect("merged");
        let d: serde_json::Value = serde_json::from_str(&merged).expect("parses");
        let s0 = &d["charts"][0]["series"][0];
        assert_eq!(s0["label"], "Euler (f64)");
        assert_eq!(s0["engine"], "f64");
        assert_eq!(s0["style"], "line");
        assert_eq!(s0["y"][0], f64_runs[0].d[0], "the f64 series value moved");
        let series0 = d["charts"][0]["series"].as_array().expect("series");
        assert!(series0.iter().any(|s| s["engine"] == "single"), "no single series");
        assert_eq!(d["engines"]["f64"]["comparable"], true);
        assert_eq!(d["engines"]["single"]["comparable"], true);
        let notes = d["notes"].as_array().expect("notes");
        assert!(
            notes.iter().any(|n| n.as_str().unwrap_or("").starts_with("f64: ")),
            "the f64 notes were dropped"
        );
        assert!(
            notes.iter().any(|n| n.as_str().unwrap_or("").starts_with("single: ")),
            "no single notes"
        );
        let m0 = &d["metrics"][0];
        assert_eq!(m0["label"], "observed temporal order L2 of differences, Euler");
        assert_eq!(m0["f64"], f64_runs[0].p.expect("p"), "the f64 metric moved");
        assert_eq!(m0["single"], single_runs[0].p.expect("p"), "the single metric is empty");

        // Rebuilding f64 over the merged document keeps the single column.
        let f64_runs2 = synthetic_runs(2.0e-5, 17.0);
        let rebuilt =
            build_document(Engine::F64, &f64_runs2, 3.0e-7, &[0.0; 3], Some(&merged))
                .expect("rebuilt");
        let r: serde_json::Value = serde_json::from_str(&rebuilt).expect("parses");
        assert_eq!(r["metrics"][0]["single"], single_runs[0].p.expect("p"));
        assert_eq!(r["engines"]["single"]["comparable"], true);
        let rnotes = r["notes"].as_array().expect("notes");
        assert!(
            rnotes.iter().any(|n| n.as_str().unwrap_or("").starts_with("single: ")),
            "the single notes were dropped on rebuild"
        );
        assert!(
            r["charts"][0]["series"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["engine"] == "single")
        );
    }
}
