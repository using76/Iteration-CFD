// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! `ofgpu-plume` - k-epsilon and a transported temperature, together.
//!
//! ```text
//! ofgpu-plume <caseDir> [options]
//!
//!   -iters N          outer iterations (default: from controlDict endTime)
//!   -fixedIters N     run every linear solver for exactly N sweeps and never
//!                     read a residual, so the time loop performs ZERO host
//!                     transfers of any kind
//!   -check N          test the convergence measure every N iterations
//!   -write NAME       time directory to write into (default: from controlDict)
//!   -noWrite          do not write fields; useful when timing
//!   -graph            capture ONE unit of work as a CUDA graph and replay it;
//!                     requires -fixedIters
//!   -noPotential      do not solve for the flux; fall back to the old
//!                     interpolate(U) & Sf, which does NOT conserve mass
//!   -inletPatch NAME  patch the flow enters through (default: inlet)
//!   -outletPatch NAME patch it leaves through (default: outlet)
//!
//!   transient mode - additions. Without -endTime none of them is read and the
//!   driver behaves exactly as it always has:
//!
//!   -endTime T        physical end time in seconds. Switches ddt from
//!                     steadyState to Euler implicit, so the run is a real
//!                     transient rather than a relaxed march to steady state
//!   -deltaT dt        time step in seconds (default: controlDict deltaT)
//!   -writeInterval W  write every W seconds of PHYSICAL time
//!                     (default: one write, at the end time)
//!   -outerIters N     outer iterations per time step (default 2)
//! ```
//!
//! Like `ofgpu-k-epsilon` this holds the velocity field frozen. What it adds is
//! a passive scalar riding that flow:
//!
//! ```text
//! d(T)/dt + div(phi, T) - laplacian(nu/Pr + nut/Prt, T) = 0
//! ```
//!
//! `nut` is whatever k-epsilon produced this iteration, so the temperature sees
//! the turbulent mixing the model predicts - which is the entire point of
//! running the two together rather than transporting `T` on a laminar
//! diffusivity.
//!
//! # Where the flux comes from
//!
//! `T` rides `phi`, so `phi` had better conserve mass: if more enters a cell
//! than leaves it, the transport equation has a source nobody wrote down. A
//! `phi` on disk was written by a solver that satisfied discrete continuity
//! and always wins. Failing that, this driver SOLVES for one - potential flow,
//! `ofgpu::potential_flow` - rather than interpolating the cell-centred `U` in
//! `0/U` onto the faces. The old interpolation is still reachable with
//! `-noPotential`, and the `max |sum_f phi|` line printed at start-up is the
//! difference between the two: 1e-18 against 1e-2 on the plume case.
//!
//! # What the case decides, and what the command line does
//!
//! The temperature equation is discretised by the entries that NAME `T` -
//! `divSchemes/div(phi,T)`, `gradSchemes/grad(T)`,
//! `laplacianSchemes/laplacian(alphaEff,T)` (falling back to
//! `snGradSchemes`), `relaxationFactors/equations/T` and `solvers/T` - all
//! through `common::CaseNumerics`, and all printed at start-up beside
//! `print_effective_settings`'s turbulence block. Until this was fixed the
//! first three were `div(phi,k)`'s and `gradSchemes/default`: SPEC-LIT
//! S13.4.1's fifth instance, see `read_t_controls`.
//!
//! `SIMPLE`/`PIMPLE`/`PISO` `residualControl` is honoured, on the INITIAL
//! residuals of `k`, `epsilon` and `T`; in transient mode it stops the OUTER
//! correctors of a step rather than the run. It is refused in combination
//! with `-fixedIters` or `-graph`, where no residual is read back at all and
//! the test would therefore be met by a field of zeros.
//!
//! One outer iteration is `KEpsilon::correct` followed by
//! `ScalarTransport::correct`, and neither touches the host. `-graph` exploits
//! that: it records the work once and replays the recording, so the driver
//! submits one graph launch per unit instead of some ninety kernel launches.
//! See `src/bin/graph_bench.rs`, which measures what that is worth.
//!
//! # Steady and transient are the same loop with a different `ddt`
//!
//! Nothing in the models branches on the regime. `TurbulenceControls::steady`
//! makes `r_delta_t()` return zero, `fvm_ddt_euler` then writes nothing at all,
//! and the run is `simpleFoam`'s: under-relaxation is the only thing limiting
//! how far a "step" moves. Clearing `steady` and setting `delta_t` is therefore
//! the whole of transient mode - see `io/case.rs`, which sets the same two
//! fields from `ddtSchemes` and `controlDict` when the case asks for it. This
//! driver only lets the command line say so as well.
//!
//! The unit of work is then a *time step* rather than an iteration, and one
//! time step is `outerIters` passes of (k-epsilon, then T).
//!
//! ## What an outer iteration does to the old-time level
//!
//! One time step is `outerIters` passes of (k-epsilon, then T). The first
//! pass opens the step (`StepPass::Opens`): the old levels of `k`, `epsilon`
//! and `T` rotate and their ddt counters open. The later passes
//! (`StepPass::Continues`) re-solve the same step against the same old
//! levels, with the latest `k`, `epsilon`, `nu_t` and `T` in their
//! coefficients - PIMPLE's outer correctors on the frozen flow, one time
//! level per step (SPEC-LIT 13.3, §14). Every pass relaxes with the case's
//! factors, the last one too. Before T20-PLM-01 every pass opened its own
//! step, so `n` passes were `n` steps of `dt` (measured: `-outerIters 2` for
//! 4 steps was byte-identical to `-outerIters 1` for 8, SPEC-LIT 13.3).
//! `ofgpu-buoyant`'s `-outerIters` still makes whole steps (docs/17 C97).
//!
//! Provenance: ORIGINAL driver code over LITERATURE numerics. The buoyancy
//! treatment and the transport equations it drives are cited in the library
//! modules and SPEC-LIT.md; this file is argument parsing, case loading, the
//! iteration order and the reporting loop, which are this project's own
//! (`PROVENANCE.md`, `src/bin/*`). No GPL-licensed source was consulted.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ofgpu::error::IoContext;
use ofgpu::field::{GpuSurfaceScalarField, GpuVectorField};
use ofgpu::field_ops::{correct_boundary_conditions_vector, FieldKernels};
use ofgpu::field_setup::{
    compute_phi_from_u, harvest_scalar_field, harvest_surface_scalar_field, max_div_phi,
    setup_scalar_field, setup_vector_field,
    update_inlet_outlet, wall_coeffs_from_case, NutRoughness, WallFaces,
};
use ofgpu::io::case::{
    find_start_time, format_time_name, model_coeff, read_case_controls, CaseControls,
    ResidualControl, SolverControls, TurbulenceControls,
};
use ofgpu::io::dict::FoamDict;
use ofgpu::io::fields::{read_scalar_field, read_vector_field, RawScalarField};
use ofgpu::io::schemes::DivEntry;
use ofgpu::io::polymesh::{build_host_mesh, read_poly_mesh};
use ofgpu::field::GpuScalarField;
use ofgpu::models::registry::{
    k_epsilon_coeffs, realizable_ke_coeffs, refuse_buoyant_k_epsilon_without_gravity,
    refuse_realizable_ke_buoyancy, rng_ke_coeffs, select_turbulence_model, RasModel,
};
use ofgpu::models::{
    KEpsilon, KEpsilonCoeffs, RealizableKe, RealizableKeCoeffs, RngKe, RngKeCoeffs,
};
use ofgpu::momentum::BuoyancyForm;
use ofgpu::solver::SolverPerformance;
use ofgpu::turbulence::{BuoyancyProduction, C3Mode, StepPass};
use ofgpu::potential_flow::{
    mean_inflow_speed, solve_potential_flow, PotentialFlowResult, PotentialFlowSpec,
};
use ofgpu::scalar_transport::{weighted_stats, ScalarTransport, ScalarTransportCoeffs};
use ofgpu::turbulence::FlowState;
use ofgpu::progress::At;
use ofgpu::{Error, Gpu, GpuMesh, Graph, HostMesh, Label, Result, Scalar};

#[path = "common/mod.rs"]
mod common;

use common::progress::Progress;
use common::{atoi, device_banner, g, next_arg, sci, CaseNumerics};

/// Units of work run the ordinary way before a graph is captured.
///
/// The very first call of each kernel pays for module loading and the first
/// solve pays for the preconditioner setup; capturing either would bake a
/// one-off into a recording that is replayed thousands of times.
const GRAPH_WARMUP: i64 = 5;

/// Outer iterations per time step when the command line does not say.
const DEFAULT_OUTER_ITERS: Label = 2;

/// Everything the command line can change.
struct Options {
    case_dir: PathBuf,
    n_iters: Label,
    fixed_iters: Label,
    check_every: Label,
    do_write: bool,
    write_time: String,
    graph: bool,

    /// Physical end time. Non-positive means the flag was absent, and that is
    /// what selects the steady path.
    end_time: f64,
    /// Non-positive means "not given"; controlDict's `deltaT` then stands.
    delta_t: f64,
    /// Non-positive means "not given"; one write at the end time then stands.
    write_interval: f64,
    outer_iters: Label,

    /// Fall back to `interpolate(U) & Sf` instead of solving for the flux.
    /// Only useful for reproducing the non-conservative behaviour on purpose.
    no_potential: bool,
    inlet_patch: String,
    outlet_patch: String,
}

fn usage() {
    eprintln!(
        "usage: ofgpu-plume <caseDir> [-iters N] [-fixedIters N] [-check N] \
         [-write NAME] [-noWrite] [-graph]\n       \
         [-endTime T] [-deltaT dt] [-writeInterval W] [-outerIters N]
                [-noPotential] [-inletPatch NAME] [-outletPatch NAME] [-permissive]"
    );
}

/// A physical time from the command line.
///
/// Deliberately stricter than [`atoi`], which every other flag uses: `-deltaT
/// 0.001` read by an integer parser is zero, and a zero timestep does not fail
/// - it makes `1/dt` infinite and fills every matrix with NaNs several hundred
/// launches away from the mistake.
fn parse_time(flag: &str, s: &str) -> Result<f64> {
    match s.trim().parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(Error::Config(format!(
            "{flag} needs a finite number of seconds, got \"{s}\""
        ))),
    }
}

fn parse(args: &[String]) -> Result<Options> {
    if args.len() < 2 {
        usage();
        return Err(Error::Config("no case directory given".to_string()));
    }

    let mut o = Options {
        case_dir: PathBuf::from(&args[1]),
        n_iters: -1,
        fixed_iters: -1,
        check_every: 25,
        do_write: true,
        write_time: String::new(),
        graph: false,
        end_time: -1.0,
        delta_t: -1.0,
        write_interval: -1.0,
        outer_iters: DEFAULT_OUTER_ITERS,
        no_potential: false,
        inlet_patch: "inlet".to_string(),
        outlet_patch: "outlet".to_string(),
    };

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "-iters" => o.n_iters = atoi(&next_arg(args, &mut i)?) as Label,
            "-fixedIters" => o.fixed_iters = atoi(&next_arg(args, &mut i)?) as Label,
            "-check" => o.check_every = atoi(&next_arg(args, &mut i)?) as Label,
            "-write" => o.write_time = next_arg(args, &mut i)?,
            "-noWrite" => o.do_write = false,
            // SPEC-LIT 13.4's escape hatch. Set before any dictionary is
            // opened, so every rejection this run makes sees the same policy.
            "-permissive" => ofgpu::io::contract::set_permissive(true),
            "-graph" => o.graph = true,
            "-endTime" => o.end_time = parse_time("-endTime", &next_arg(args, &mut i)?)?,
            "-deltaT" => o.delta_t = parse_time("-deltaT", &next_arg(args, &mut i)?)?,
            "-writeInterval" => {
                o.write_interval = parse_time("-writeInterval", &next_arg(args, &mut i)?)?;
            }
            "-outerIters" => o.outer_iters = atoi(&next_arg(args, &mut i)?) as Label,
            "-noPotential" => o.no_potential = true,
            "-inletPatch" => o.inlet_patch = next_arg(args, &mut i)?,
            "-outletPatch" => o.outlet_patch = next_arg(args, &mut i)?,
            other => {
                usage();
                return Err(Error::Config(format!("unknown option {other}")));
            }
        }
        i += 1;
    }

    // Caught here rather than left to the driver: a capture containing a
    // read-back fails somewhere inside cudarc with a message about stream
    // capture state, which tells the user nothing about what they typed. Still
    // required in transient mode - the capture is bigger there, not different.
    if o.graph && o.fixed_iters <= 0 {
        usage();
        return Err(Error::Config(
            "-graph needs -fixedIters N: a CUDA graph cannot capture the adaptive \
             solver's convergence read-back, and -fixedIters is what removes it"
                .to_string(),
        ));
    }

    if o.outer_iters < 1 {
        usage();
        return Err(Error::Config(format!(
            "-outerIters must be at least 1, got {}",
            o.outer_iters
        )));
    }

    // A non-positive end time is the sentinel for "steady", so a user who
    // typed one meaning something else is told rather than silently handed a
    // steady run.
    let given = |flag: &str| args.iter().any(|a| a == flag);

    if o.end_time <= 0.0 && given("-endTime") {
        usage();
        return Err(Error::Config(format!(
            "-endTime must be positive, got {}",
            o.end_time
        )));
    }
    if o.delta_t <= 0.0 && given("-deltaT") {
        usage();
        return Err(Error::Config(format!(
            "-deltaT must be positive, got {}",
            o.delta_t
        )));
    }
    if o.write_interval <= 0.0 && given("-writeInterval") {
        usage();
        return Err(Error::Config(format!(
            "-writeInterval must be positive, got {}",
            o.write_interval
        )));
    }

    if o.end_time <= 0.0 && (given("-deltaT") || given("-writeInterval")) {
        eprintln!(
            "[ofgpu-plume] -deltaT and -writeInterval do nothing without -endTime; \
             this run is steady"
        );
    }

    Ok(o)
}

/// Where `phi` came from. Printed, because the three differ by orders of
/// magnitude in how well they conserve mass and a reader has to be able to
/// tell which one produced the numbers below.
enum FluxSource {
    /// Read from the time directory. Written by a solver that satisfied
    /// discrete continuity, so it always wins.
    File,
    /// Solved for: `laplacian(Phi) = 0`, flux read straight off the operator.
    Potential(PotentialFlowResult),
    /// `interpolate(U) & Sf`. Conservative only by accident.
    Interpolated,
}

/// Establish `phi`, and with it the `U` that goes with it.
///
/// The order of preference is the order of trustworthiness:
///
/// 1. a `phi` in the time directory - it came out of a solver that satisfied
///    discrete continuity, and nothing here can improve on that;
/// 2. potential flow, which SOLVES for a conservative flux and reconstructs
///    the cell velocity from it;
/// 3. `interpolate(U) & Sf`, which is what `-noPotential` selects and what
///    this driver used to do unconditionally. Nothing constrains the `U` in a
///    `0/` directory to satisfy discrete continuity, so nothing constrains its
///    interpolant to either; on the plume case it leaves `max |sum_f phi|` at
///    1.4e-2 m^3/s, mass enters at the inlet and never leaves, and `T`
///    equilibrates to the inlet value because there is no mean transport to
///    carry heat out. `bounded` hides that rather than fixing it.
///
/// Case 2 overwrites `u`'s internal field. That is the point - the velocity
/// has to be the one the flux implies, or `grad(U)` and the flux describe
/// different flows.
#[allow(clippy::too_many_arguments)]
fn establish_flux(
    gpu: &Gpu,
    phi: &mut GpuSurfaceScalarField,
    u: &mut GpuVectorField,
    hm: &HostMesh,
    mesh: &GpuMesh,
    t_dir: &Path,
    o: &Options,
    ctrl: &SolverControls,
) -> Result<FluxSource> {
    let path = t_dir.join("phi");

    if path.exists() {
        load_phi(gpu, phi, hm, &path)?;
        return Ok(FluxSource::File);
    }

    // A `None` here means the case cannot be solved for and the reason has
    // already been printed; fall through rather than abort, so a case this
    // driver was never meant for still runs.
    if !o.no_potential {
        if let Some(r) = potential_flux(gpu, phi, u, hm, mesh, o, ctrl)? {
            return Ok(FluxSource::Potential(r));
        }
    }

    compute_phi_from_u(gpu, phi, u, hm)?;
    println!("phi reconstructed as interpolate(U) & Sf - NOT conservative");
    Ok(FluxSource::Interpolated)
}

/// Solve for the flux, or explain why this case cannot be solved for and
/// return `None`.
///
/// The inflow speed comes from the case's own evaluated `0/U` on the inlet
/// patch rather than from a constant here, so the inlet has one description
/// and not two that can drift apart.
fn potential_flux(
    gpu: &Gpu,
    phi: &mut GpuSurfaceScalarField,
    u: &mut GpuVectorField,
    hm: &HostMesh,
    mesh: &GpuMesh,
    o: &Options,
    ctrl: &SolverControls,
) -> Result<Option<PotentialFlowResult>> {
    for name in [&o.inlet_patch, &o.outlet_patch] {
        if !hm.patches.iter().any(|p| &p.name == name) {
            println!("no patch named \"{name}\", so the flux cannot be solved for");
            println!("  pass -inletPatch/-outletPatch to name the openings, or -noPotential");
            return Ok(None);
        }
    }

    let u_in = mean_inflow_speed(&gpu.download(&u.bf)?, hm, &o.inlet_patch)?;

    if !u_in.is_finite() || u_in <= 0.0 {
        println!(
            "the {} patch carries no inflow (mean normal velocity {}), so there is nothing for potential flow to distribute",
            o.inlet_patch,
            g(f64::from(u_in))
        );
        return Ok(None);
    }

    let spec = PotentialFlowSpec {
        inlet_patch: o.inlet_patch.clone(),
        inlet_normal_velocity: u_in,
        outlet_patch: o.outlet_patch.clone(),
    };

    Ok(Some(solve_potential_flow(gpu, hm, mesh, phi, u, &spec, ctrl)?))
}

/// `fvSolution`'s `solvers/Phi`, for the one-off potential-flow solve.
///
/// Its own entry rather than a borrowed one: the Laplace matrix is symmetric
/// and much stiffer than any of the transport equations, so the turbulence
/// solver's `relTol 0.01` would stop it long before the flux was conservative,
/// which is the only thing this solve is for. The defaults are therefore a
/// tight absolute tolerance and a generous iteration budget, both paid once.
fn read_phi_controls(case_dir: &Path) -> Result<SolverControls> {
    let mut sc = SolverControls {
        tolerance: 1e-12,
        rel_tol: 0.0,
        max_iter: 5000,
        ..Default::default()
    };

    let p = case_dir.join("system").join("fvSolution");
    if !p.exists() {
        return Ok(sc);
    }
    let d = FoamDict::read(&p)?;

    ofgpu::io::case::read_solver_controls(&mut sc, &d, "Phi")?;

    Ok(sc)
}

/// The start-up log line for whichever flux the run ended up with.
///
/// The inlet and outlet fluxes are the ones that matter: both are signed
/// OUTWARD, so a conservative flux makes them cancel, and their sum is the
/// mass the domain is losing or inventing per second.
fn report_flux(source: &FluxSource) {
    match source {
        FluxSource::File => {}
        FluxSource::Interpolated => {}
        FluxSource::Potential(r) => {
            println!(
                "phi solved as potential flow: laplacian(Phi) = 0 in {} iterations, residual {}",
                r.iterations,
                sci(f64::from(r.final_residual), 3)
            );
            println!(
                "  inlet flux {} m3/s   outlet flux {} m3/s   imbalance {} m3/s",
                sci(f64::from(r.inlet_flux), 6),
                sci(f64::from(r.outlet_flux), 6),
                sci(f64::from(r.imbalance()), 3)
            );
        }
    }
}

/// Read a `phi` written by an earlier run.
fn load_phi(
    gpu: &Gpu,
    phi: &mut GpuSurfaceScalarField,
    hm: &HostMesh,
    path: &Path,
) -> Result<()> {
    let raw = read_scalar_field(path, hm.n_internal_faces)?;
    gpu.write(&mut phi.f, &raw.internal)?;

    let mut bphi = vec![0.0 as Scalar; hm.n_boundary_faces];
    for p in &hm.patches {
        let Some(spec) = raw.spec(&p.name)? else {
            continue;
        };
        for i in 0..p.size {
            let v = &spec.value;
            bphi[p.start + i] = if v.is_empty() {
                0.0
            } else if v.len() == 1 {
                v[0]
            } else {
                v.get(i).copied().unwrap_or(0.0)
            };
        }
    }
    gpu.write(&mut phi.bf, &bphi)?;

    println!("phi read from {}", path.display());
    Ok(())
}

/// The two Prandtl numbers, from the case if it names them.
///
/// `Pr` is a fluid property and lives beside `nu` in `physicalProperties`;
/// `Prt` is a model constant, so it is looked up the way every other model
/// constant is - in the RAS dictionary - and only then falls back to the
/// `physicalProperties` spelling that the buoyant tutorials use.
fn read_prandtl(case_dir: &Path, cc: &CaseControls) -> Result<ScalarTransportCoeffs> {
    let d = ScalarTransportCoeffs::default();
    let mut c = ScalarTransportCoeffs {
        pr: d.pr,
        prt: model_coeff(cc, "Prt", d.prt),
    };

    for nm in ["physicalProperties", "transportProperties"] {
        let p = case_dir.join("constant").join(nm);
        if p.exists() {
            let f = FoamDict::read(&p)?;
            c.pr = f.scalar("Pr", c.pr);
            c.prt = f.scalar("Prt", c.prt);
            break;
        }
    }

    Ok(c)
}

/// Everything the case says about the TEMPERATURE equation, by the entries
/// that name `T` and no other.
///
/// [`ScalarTransport`] reads its linear solver out of `k_solver`, its
/// relaxation out of `k_relax` and its gradient and `snGrad` out of the same
/// [`TurbulenceControls`] the turbulence models use, because that struct has
/// no slot for a passive scalar. Overwriting exactly those fields on a *copy*
/// is how a case gives `T` its own settings without disturbing the model's.
///
/// **This function is the FIFTH instance of SPEC-LIT §13.4.1's defect, fixed.**
/// It used to read `solvers/T` and `relaxationFactors/equations/T` and stop,
/// so `t.div_scheme`/`t.bounded_convection` were still `div(phi,k)`'s and
/// `t.grad_scheme` was still `gradSchemes/default`. The temperature equation
/// was therefore discretised by the TURBULENCE equation's entry - rule (a) of
/// §13.4.1, the same line `read_simple_controls` in `src/bin/buoyant.rs`
/// records as instance 3 - and `div(phi,T)` was inert: two runs of this driver
/// differing only in it wrote a bit-identical `T`, while turning `div(phi,k)`
/// moved `T`'s mass-weighted mean by a quarter.
///
/// The convection entry comes back separately rather than through
/// `t.div_scheme`, because [`ScalarTransport::set_convection`] is the seam the
/// library provides for exactly this and `RasCore` never looks at
/// `ctrl.div_scheme` for a scalar it was given a `DivEntry` for.
fn read_t_controls(
    num: &CaseNumerics<'_>,
    base: &TurbulenceControls,
) -> Result<(TurbulenceControls, DivEntry)> {
    let t_div = num.div("div(phi,T)")?;

    let mut t = *base;
    t.k_solver = num.solver("T", base.k_solver)?;
    t.k_relax = num.relax("T", base.k_relax)?;
    // The ENERGY equation's gradient and laplacian, by their own keys. The
    // gradient is read by any `div(phi,T)` scheme that carries a deferred
    // correction or a limiter (SPEC-LIT §11.1, §11.2); the `snGrad` is §2.4's
    // non-orthogonal correction on `laplacian(alphaEff,T)`.
    t.grad_scheme = num.grad("grad(T)")?;
    t.sn_grad = num.sn_grad("laplacian(alphaEff,T)")?;
    // Kept in step deliberately: `div_scheme`/`bounded_convection` on this
    // copy are what `ScalarTransport::new` seeds `conv` from before
    // `set_convection` is called, and leaving them on the k equation's entry
    // would make the struct disagree with the equation it is used for.
    t.div_scheme = t_div.scheme;
    t.bounded_convection = t_div.bounded;

    Ok((t, t_div))
}

/// Every linear solver switched into the transfer-free mode.
fn make_fixed(sc: &mut SolverControls, sweeps: Label) {
    sc.fixed_iters = true;
    sc.max_iter = sweeps;
    sc.report_residuals = false;
}

// ==========================================================================
//  Writing a time directory
// ==========================================================================

/// SPEC-LIT 13.4.4 (T20-PLM-02): what `system/controlDict` says about how
/// ofgpu-plume writes a time directory. `precision` is `writePrecision`
/// (default 6) for k, epsilon, T and nut; phi keeps
/// `io::fields::PHI_PRECISION`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WriteControls {
    precision: usize,
}

impl Default for WriteControls {
    /// 6: OpenFOAM's default `writePrecision`, and what
    /// `io::fields::write_scalar_field` writes.
    fn default() -> Self {
        WriteControls { precision: 6 }
    }
}

/// Read `<case>/system/controlDict`'s `writeFormat`, `writeCompression` and
/// `writePrecision`, in that order. A case with no controlDict gets the
/// defaults.
///
/// There is no binary or compressed writer, so `writeFormat` other than
/// `ascii` and a compressing `writeCompression` are refused by name
/// (`-permissive`: ASCII, uncompressed). A value that does not parse goes
/// through `contract::unreadable` (`-permissive`: the default). `FoamDict`
/// keeps a number token as the number it parsed, printed back, so
/// `writePrecision 1e1;` reads as 10 and `6.0` as 6, and a refusal quotes
/// that text (`6.50` as "6.5"), not the spelling in the file.
fn read_write_controls(case_dir: &Path) -> Result<WriteControls> {
    use ofgpu::io::contract::{unreadable, unsupported};
    let mut wc = WriteControls::default();
    let p = case_dir.join("system").join("controlDict");
    if !p.exists() {
        return Ok(wc);
    }
    let d = FoamDict::read(&p)?;

    if let Some(raw) = d.get("writeFormat").map(str::trim) {
        if raw != "ascii" {
            let what = "ascii (the one format ofgpu-plume writes)";
            unsupported("controlDict/writeFormat", raw, &["ascii"], what, ())?;
        }
    }

    if let Some(raw) = d.get("writeCompression").map(str::trim) {
        let one = if raw.split_whitespace().count() == 1 { Some(raw) } else { None };
        let compress = match one {
            Some("compressed") => Some(true),
            Some("uncompressed") => Some(false),
            Some(t) => ofgpu::io::dict::parse_switch(t),
            None => None,
        };
        match compress {
            Some(false) => {}
            Some(true) => {
                let what = "an uncompressed file (the only kind ofgpu-plume writes)";
                unsupported("controlDict/writeCompression", raw, &["off"], what, ())?;
            }
            None => {
                let what = "a Switch (on/off, yes/no, true/false) or compressed/uncompressed";
                unreadable("controlDict/writeCompression", raw, what, ())?;
            }
        }
    }

    if let Some(raw) = d.get("writePrecision").map(str::trim) {
        let digits = !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit());
        match raw.parse::<usize>() {
            Ok(n) if digits && n >= 1 => wc.precision = n,
            _ => {
                let what = "a whole number of at least 1";
                wc.precision = unreadable("controlDict/writePrecision", raw, what, wc.precision)?;
            }
        }
    }

    Ok(wc)
}

/// Where results go, and the three input fields whose boundary *type* strings
/// every written directory has to carry.
///
/// Bundled because a transient run writes many directories and every one of
/// them must be seeded from the same originals: `harvest_scalar_field` only
/// invents a type where none is set, so a directory written without the seeds
/// comes out `calculated` everywhere and cannot start another run.
struct FieldWriter<'a> {
    case_dir: &'a Path,
    raw_k: &'a RawScalarField,
    raw_e: &'a RawScalarField,
    raw_t: &'a RawScalarField,
    /// `controlDict`'s `writePrecision` for k, epsilon, T and nut
    /// ([`read_write_controls`]); phi keeps its round-trip precision.
    precision: usize,
}

impl FieldWriter<'_> {
    fn write(
        &self,
        gpu: &Gpu,
        name: &str,
        model: &PlumeTurbulence<'_>,
        heat: &ScalarTransport<'_>,
        phi: &GpuSurfaceScalarField,
        hm: &HostMesh,
    ) -> Result<PathBuf> {
        let out_dir = self.case_dir.join(name);
        std::fs::create_dir_all(&out_dir).path(&out_dir)?;

        let mut out_k = seed_types(self.raw_k);
        let mut out_e = seed_types(self.raw_e);
        let mut out_t = seed_types(self.raw_t);
        let mut out_nut = RawScalarField::default();
        let mut out_phi = RawScalarField::default();

        harvest_scalar_field(gpu, &mut out_k, model.k(), hm)?;
        harvest_scalar_field(gpu, &mut out_e, model.epsilon(), hm)?;
        harvest_scalar_field(gpu, &mut out_t, heat.field(), hm)?;
        harvest_scalar_field(gpu, &mut out_nut, model.nut(), hm)?;
        harvest_surface_scalar_field(gpu, &mut out_phi, phi, hm)?;

        out_k.dimensions = "[0 2 -2 0 0 0 0]".to_string();
        out_e.dimensions = "[0 2 -3 0 0 0 0]".to_string();
        out_nut.dimensions = "[0 2 -1 0 0 0 0]".to_string();
        // Kelvin. Keep whatever the input said if it said anything, so a case
        // transporting a dimensionless tracer under the name T is not
        // relabelled behind the user's back.
        out_t.dimensions = if self.raw_t.dimensions.is_empty() {
            "[0 0 0 1 0 0 0]".to_string()
        } else {
            self.raw_t.dimensions.clone()
        };

        // SPEC-LIT 13.4.4 (T20-PLM-02): `writePrecision`'s digits; the
        // `true` is what `write_scalar_field` passes, so 6 is its bytes.
        let write = |file: &str, f: &RawScalarField| {
            let p = out_dir.join(file);
            ofgpu::io::fields::write_scalar_field_prec(&p, f, name, self.precision, true)
        };
        write("k", &out_k)?;
        write("epsilon", &out_e)?;
        write("T", &out_t)?;
        write("nut", &out_nut)?;
        // The flux this run was driven by, so a restart reproduces it exactly
        // instead of re-deriving one - SPEC-LIT §5.1.
        ofgpu::io::fields::write_surface_scalar_field(&out_dir.join("phi"), &out_phi, name)?;

        Ok(out_dir)
    }
}

/// A destination field carrying only the source's boundary *type* strings.
fn seed_types(src: &RawScalarField) -> RawScalarField {
    // Through `types_only`, so a `boundaryField { ".*" {...} }` pattern comes
    // across with the types and `harvest_scalar_field` expands it into one
    // explicit entry per patch on the way out.
    src.types_only()
}

// ==========================================================================
//  The closure the case selects (SPEC-LIT §30.2, T20-TRB-01)
// ==========================================================================

/// The k-epsilon variants `ofgpu-plume` builds: the same two fields, the same
/// `0/` files and the same three outputs, so the loops and the writer take
/// this instead of `KEpsilon`. Private to this driver; `ofgpu-k-epsilon`
/// keeps its own.
enum PlumeTurbulence<'m> {
    Standard(KEpsilon<'m>),
    Rng(RngKe<'m>),
    Realizable(RealizableKe<'m>),
}

impl PlumeTurbulence<'_> {
    fn k(&self) -> &GpuScalarField {
        match self {
            Self::Standard(m) => m.k(),
            Self::Rng(m) => m.k(),
            Self::Realizable(m) => m.k(),
        }
    }
    fn k_mut(&mut self) -> &mut GpuScalarField {
        match self {
            Self::Standard(m) => m.k_mut(),
            Self::Rng(m) => m.k_mut(),
            Self::Realizable(m) => m.k_mut(),
        }
    }
    fn epsilon(&self) -> &GpuScalarField {
        match self {
            Self::Standard(m) => m.epsilon(),
            Self::Rng(m) => m.epsilon(),
            Self::Realizable(m) => m.epsilon(),
        }
    }
    fn epsilon_mut(&mut self) -> &mut GpuScalarField {
        match self {
            Self::Standard(m) => m.epsilon_mut(),
            Self::Rng(m) => m.epsilon_mut(),
            Self::Realizable(m) => m.epsilon_mut(),
        }
    }
    fn nut(&self) -> &GpuScalarField {
        match self {
            Self::Standard(m) => m.nut(),
            Self::Rng(m) => m.nut(),
            Self::Realizable(m) => m.nut(),
        }
    }
    fn nut_mut(&mut self) -> &mut GpuScalarField {
        match self {
            Self::Standard(m) => m.nut_mut(),
            Self::Rng(m) => m.nut_mut(),
            Self::Realizable(m) => m.nut_mut(),
        }
    }
    /// SPEC-LIT §17 (and §41.5 for RNG). realizableKE has no G_b (§40.5);
    /// `run` refuses a buoyant one before it is built, so the arm below is
    /// unreachable and answers with an error, never a panic.
    fn set_buoyancy(&mut self, b: BuoyancyProduction) -> Result<()> {
        match self {
            Self::Standard(m) => m.set_buoyancy(b),
            Self::Rng(m) => m.set_buoyancy(b),
            Self::Realizable(_) => Err(Error::Config(
                "realizableKE carries no buoyancy production (SPEC-LIT §40.5); a case with \
                 gravity runs kEpsilon or RNGkEpsilon"
                    .to_string(),
            )),
        }
    }
    fn buoyancy(&self) -> Option<BuoyancyProduction> {
        match self {
            Self::Standard(m) => m.buoyancy(),
            Self::Rng(m) => m.buoyancy(),
            Self::Realizable(_) => None,
        }
    }
    fn initialise(&mut self, gpu: &Gpu, flow: &FlowState) -> Result<()> {
        match self {
            Self::Standard(m) => m.initialise(gpu, flow),
            Self::Rng(m) => m.initialise(gpu, flow),
            Self::Realizable(m) => m.initialise(gpu, flow),
        }
    }
    /// `(epsilon, k)`, the order all three solve and return them in.
    /// realizableKE has no G_b, so it ignores `t`. `pass` is the outer pass's
    /// place in its time step (SPEC-LIT 13.3, T20-PLM-01).
    fn correct_pass(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        t: Option<&GpuScalarField>,
        pass: StepPass,
    ) -> Result<(SolverPerformance, SolverPerformance)> {
        match self {
            Self::Standard(m) => m.correct_pass(gpu, flow, t, pass),
            Self::Rng(m) => m.correct_pass(gpu, flow, t, pass),
            Self::Realizable(m) => m.correct_pass(gpu, flow, pass),
        }
    }
    fn convergence_measure(&mut self, gpu: &Gpu) -> Result<Scalar> {
        match self {
            Self::Standard(m) => m.convergence_measure(gpu),
            Self::Rng(m) => m.convergence_measure(gpu),
            Self::Realizable(m) => m.convergence_measure(gpu),
        }
    }
    /// The model's name (kEpsilon, RNGkEpsilon, realizableKE) - for the
    /// capture banners (docs/17 A149). A `buoyantKEpsilon` case (SPEC-LIT
    /// 165.1) is `Standard` here and prints kEpsilon.
    fn case_name(&self) -> &'static str {
        match self {
            Self::Standard(_) => RasModel::KEpsilon.name(),
            Self::Rng(_) => RasModel::RNGkEpsilon.name(),
            Self::Realizable(_) => RasModel::RealizableKE.name(),
        }
    }
}

/// The selected variant's coefficients. Only the selected one is read: each
/// reader refuses the entries its own model does not consult (§40.6, §41.4).
enum PlumeCoeffs {
    Standard(KEpsilonCoeffs),
    Rng(RngKeCoeffs),
    Realizable(RealizableKeCoeffs),
}

/// Select through the registry and refuse by name what this driver cannot
/// run: a model it does not build (R1, with the driver that does), and
/// `simulationType laminar` / `turbulence off` (R2: no frozen-closure path).
fn select_plume_closure(cc: &CaseControls) -> Result<PlumeCoeffs> {
    let selection = select_turbulence_model(cc)?;
    let ke = matches!(
        selection.model,
        RasModel::KEpsilon | RasModel::BuoyantKEpsilon | RasModel::RNGkEpsilon | RasModel::RealizableKE
    );
    if selection.model == RasModel::Laminar || (ke && !selection.active) {
        let what = if selection.model == RasModel::Laminar {
            "simulationType laminar"
        } else {
            "RAS { turbulence off; }"
        };
        return Err(Error::Config(format!(
            "this case runs {what} - ofgpu-plume corrects its k-epsilon closure every \
             iteration (per-launch, -graph and transient alike) and has no frozen-closure \
             path, so it cannot honour it; run it with ofgpu-buoyant or ofgpu-lowmach, or \
             turn the closure on"
        )));
    }
    match selection.model {
        // SPEC-LIT §165.1: one model under two names, the second refused in a
        // case without gravity (R1).
        RasModel::KEpsilon | RasModel::BuoyantKEpsilon => {
            if selection.model == RasModel::BuoyantKEpsilon {
                refuse_buoyant_k_epsilon_without_gravity(cc)?;
            }
            Ok(PlumeCoeffs::Standard(k_epsilon_coeffs(cc)))
        }
        RasModel::RNGkEpsilon => Ok(PlumeCoeffs::Rng(rng_ke_coeffs(cc)?)),
        RasModel::RealizableKE => {
            // SPEC-LIT §40.5: no G_b, and this driver always wires G_b
            // when the case has gravity.
            refuse_realizable_ke_buoyancy(cc)?;
            Ok(PlumeCoeffs::Realizable(realizable_ke_coeffs(cc)?))
        }
        other => Err(Error::Config(format!(
            "this case asks for the {} model; run it with {} \
             (ofgpu-plume builds kEpsilon, buoyantKEpsilon, realizableKE and RNGkEpsilon)",
            other.name(),
            common::driver_for(other),
        ))),
    }
}

impl PlumeCoeffs {
    /// The coefficient line. kEpsilon's is the line this driver has always
    /// printed; the two variants' follow `ofgpu-k-epsilon`'s.
    fn print(&self, nu: Scalar) {
        match self {
            Self::Standard(c) => println!(
                "nu = {} | Cmu {} C1 {} C2 {} sigmak {} sigmaEps {}",
                g(f64::from(nu)),
                g(f64::from(c.cmu)),
                g(f64::from(c.c1)),
                g(f64::from(c.c2)),
                g(f64::from(c.sigmak)),
                g(f64::from(c.sigma_eps))
            ),
            Self::Rng(c) => println!(
                "nu = {} | RNGkEpsilon (SPEC-LIT §41): Cmu {} C1 {} C2 {} alphak {} \
alphaEps {} eta0 {} beta {}",
                g(f64::from(nu)),
                g(f64::from(c.cmu)),
                g(f64::from(c.c1)),
                g(f64::from(c.c2)),
                g(f64::from(c.alpha_k)),
                g(f64::from(c.alpha_eps)),
                g(f64::from(c.eta0)),
                g(f64::from(c.beta))
            ),
            Self::Realizable(c) => println!(
                "nu = {} | realizableKE (SPEC-LIT §40): A0 {} C2 {} sigmak {} sigmaEps {}",
                g(f64::from(nu)),
                g(f64::from(c.a0)),
                g(f64::from(c.c2)),
                g(f64::from(c.sigmak)),
                g(f64::from(c.sigma_eps))
            ),
        }
    }

    /// The model, built with the arguments `KEpsilon::new` has always had
    /// here; the variants take the same seven others.
    fn build<'m>(
        self,
        gpu: &Gpu,
        hm: &HostMesh,
        mesh: &'m GpuMesh,
        cc: &CaseControls,
        wf: &WallFaces,
        rough: &NutRoughness,
    ) -> Result<PlumeTurbulence<'m>> {
        let wall = wall_coeffs_from_case(&cc.wall);
        Ok(match self {
            Self::Standard(c) => PlumeTurbulence::Standard(KEpsilon::new(
                gpu, hm, mesh, c, cc.turb, wall, wf, rough,
            )?),
            Self::Rng(c) => {
                PlumeTurbulence::Rng(RngKe::new(gpu, hm, mesh, c, cc.turb, wall, wf, rough)?)
            }
            Self::Realizable(c) => PlumeTurbulence::Realizable(RealizableKe::new(
                gpu, hm, mesh, c, cc.turb, wall, wf, rough,
            )?),
        })
    }
}

// ==========================================================================
//  The transient schedule
// ==========================================================================

/// The resolved transient plan. Every field is validated before it is built,
/// so the loop never has to ask whether a number makes sense.
struct Transient {
    dt: f64,
    n_steps: i64,
    /// Non-positive means "at the end time only".
    write_interval: f64,
    outer_iters: Label,
    do_write: bool,
    graph: bool,
    /// Directory the final write lands in. `-write NAME` wins here, so the
    /// old single-directory habit still works in transient mode; the interval
    /// writes are always named by their own time.
    final_name: String,
    /// `SIMPLE`/`PIMPLE`/`PISO` `residualControl`. In transient mode it stops
    /// the OUTER correctors of a step (§14), never the run.
    residual_control: ResidualControl,
}

/// What the summary block needs out of the loop.
struct TransientReport {
    steps: i64,
    writes: usize,
    /// Wall clock of the stepping alone. The stats read-back and the field
    /// writes are timed separately and subtracted, because "how fast does it
    /// step" and "how long did the run take" are different questions and both
    /// were asked.
    loop_wall: f64,
    io_wall: f64,
}

/// Is `t` a multiple of the write interval, to within half a step?
///
/// Half a step rather than an exact comparison because `t` is `step*dt` in
/// binary floating point and will not land exactly on `W`. Half a step is also
/// the widest window that cannot match two consecutive steps, which is what
/// stops one write time producing two directories.
fn is_write_time(t: f64, w: f64, dt: f64) -> bool {
    if w <= 0.0 {
        return false;
    }
    let n = (t / w).round();
    n >= 1.0 && (t - n * w).abs() <= 0.5 * dt
}

// ==========================================================================
//  The unit of work
// ==========================================================================

/// One outer iteration: turbulence first, then the scalar it diffuses.
///
/// `nut` must be this iteration's, which is why the order is fixed and why
/// this is one function rather than two calls at each site - the capture path
/// and the ordinary path have to record exactly the same sequence.
///
/// `pass` is `StepPass::Opens` for a steady iteration and for a time step's
/// first outer pass, `StepPass::Continues` for its later ones (SPEC-LIT 13.3,
/// T20-PLM-01).
fn one_iteration(
    gpu: &Gpu,
    model: &mut PlumeTurbulence<'_>,
    heat: &mut ScalarTransport<'_>,
    flow: &FlowState,
    pass: StepPass,
) -> Result<Residuals> {
    // SPEC-LIT 17: the temperature reaches the turbulence model, so the
    // buoyancy production is in the k and epsilon equations.
    let (eps, k) = model.correct_pass(gpu, flow, Some(heat.field()), pass)?;
    let t = heat.correct_pass(gpu, flow, model.nut(), pass)?;

    Ok(Residuals {
        eps_res: eps.initial_residual,
        eps_iters: eps.n_iterations,
        k_res: k.initial_residual,
        k_iters: k.n_iterations,
        t_res: t.initial_residual,
        t_iters: t.n_iterations,
    })
}

/// One time step: `outer` passes of [`one_iteration`].
///
/// The residuals returned are the LAST pass's. That is the pass a reader
/// wants: it is the only one whose systems were assembled from coefficients
/// the step had already settled on.
fn one_step(
    gpu: &Gpu,
    model: &mut PlumeTurbulence<'_>,
    heat: &mut ScalarTransport<'_>,
    flow: &FlowState,
    outer: Label,
    rc: &ResidualControl,
) -> Result<Residuals> {
    let mut r = Residuals::default();
    for i in 0..outer.max(1) {
        // SPEC-LIT 13.3 (T20-PLM-01): one time level per step - the first
        // pass opens it, every later pass re-solves it.
        let pass = if i == 0 { StepPass::Opens } else { StepPass::Continues };
        r = one_iteration(gpu, model, heat, flow, pass)?;
        // SPEC-LIT §13.4 and §14: in a transient run `residualControl` stops
        // the OUTER correctors of ONE time level, which is what PIMPLE's own
        // entry means; the step still advances one `dt` and the run itself
        // still ends on `-endTime`. Empty - every case in this tree - leaves
        // the loop exactly as it was.
        if !rc.is_empty() && rc.all_satisfied(&r.by_field()) {
            break;
        }
    }
    Ok(r)
}

/// What the log line for one unit of work prints. Zeroes throughout in
/// `-fixedIters` mode, where nothing is read back.
#[derive(Default, Clone, Copy)]
struct Residuals {
    eps_res: Scalar,
    eps_iters: usize,
    k_res: Scalar,
    k_iters: usize,
    t_res: Scalar,
    t_iters: usize,
}

impl Residuals {
    /// The three INITIAL residuals, keyed by the field each belongs to -
    /// exactly the shape `ResidualControl::all_satisfied` tests. `T` is in
    /// the list because `ofgpu-plume` solves for it: a case writing
    /// `residualControl { T 1e-6; }` names an equation this driver has.
    fn by_field(&self) -> [(&'static str, Scalar); 3] {
        [("k", self.k_res), ("epsilon", self.eps_res), ("T", self.t_res)]
    }
}

fn print_residuals(it: Label, r: &Residuals, change: Scalar) {
    println!(
        "{it:>7}  epsilon res {} ({})  k res {} ({})  T res {} ({})  max dk/k {}",
        sci(f64::from(r.eps_res), 3),
        r.eps_iters,
        sci(f64::from(r.k_res), 3),
        r.k_iters,
        sci(f64::from(r.t_res), 3),
        r.t_iters,
        sci(f64::from(change), 3)
    );
}

// ==========================================================================
//  Steady loops
// ==========================================================================

/// The ordinary loop: every kernel submitted by the driver, residuals read
/// back at the check interval. Returns the number of iterations performed.
fn run_per_launch(
    gpu: &Gpu,
    model: &mut PlumeTurbulence<'_>,
    heat: &mut ScalarTransport<'_>,
    flow: &FlowState,
    ctrl: &TurbulenceControls,
    rc: &ResidualControl,
    n_iters: Label,
) -> Result<Label> {
    let every = ctrl.convergence_check_every.max(1);
    let mut done: Label = 0;
    let mut progress = Progress::start();

    for it in 1..=n_iters {
        let r = one_iteration(gpu, model, heat, flow, StepPass::Opens)?;
        done = it;
        progress.at(At::iterations(it as u64, n_iters as u64));

        if it % every == 0 || it == 1 {
            let change = model.convergence_measure(gpu)?;
            print_residuals(it, &r, change);

            // SPEC-LIT §13.4 / the case's own `residualControl`, on the
            // INITIAL residuals - the residual of the system as it stood
            // before this iteration's solve, which is what measures the OUTER
            // iteration. `ofgpu-k-epsilon` and `ofgpu-k-omega` test exactly
            // these two entries; this driver adds `T`, because it solves for
            // one. Where the case gives no `residualControl` the run falls
            // back to the max-relative-change measure it always used, and
            // says which of the two stopped it.
            if !rc.is_empty() {
                if it > 1 && rc.all_satisfied(&r.by_field()) {
                    println!("converged: every residualControl entry met");
                    break;
                }
            } else if it > 1 && change < ctrl.convergence_tol {
                println!("converged: max relative change below {}", g(f64::from(ctrl.convergence_tol)));
                break;
            }
        }
    }
    progress.end();

    Ok(done)
}

/// Capture one outer iteration and replay it.
///
/// The capture executes nothing, so the recording has to be replayed once per
/// iteration exactly as the per-launch loop calls `one_iteration` once per
/// iteration; the two histories are then identical and so are the answers.
/// Only the warm-up iterations before the capture do real work outside the
/// graph, and they are counted.
///
/// The convergence measure still runs between replays - it is a handful of
/// launches and one eight-byte read-back at the check interval, and putting it
/// inside the graph is impossible for exactly that reason.
fn run_graph(
    gpu: &Gpu,
    model: &mut PlumeTurbulence<'_>,
    heat: &mut ScalarTransport<'_>,
    flow: &FlowState,
    ctrl: &TurbulenceControls,
    n_iters: Label,
) -> Result<Label> {
    let every = ctrl.convergence_check_every.max(1);
    let warmup = (GRAPH_WARMUP as Label).min(n_iters);
    let mut done: Label = 0;

    for it in 1..=warmup {
        one_iteration(gpu, model, heat, flow, StepPass::Opens)?;
        done = it;
    }
    gpu.sync()?;

    let t_cap = Instant::now();
    let graph = gpu.capture(|_| {
        one_iteration(gpu, model, heat, flow, StepPass::Opens)?;
        Ok(())
    })?;

    let Some(mut graph) = graph else {
        return Err(Error::Config(
            "capture produced an empty graph - one outer iteration launched no work".to_string(),
        ));
    };
    graph.upload()?;
    gpu.sync()?;

    println!(
        "  captured one outer iteration ({} + T) in {} s; replaying it. \
         Residuals are not read back in this mode.",
        model.case_name(),
        g(t_cap.elapsed().as_secs_f64())
    );

    let mut progress = Progress::start();
    for it in (warmup + 1)..=n_iters {
        graph.launch()?;
        done = it;
        progress.at(At::iterations(it as u64, n_iters as u64));

        if it % every == 0 {
            let change = model.convergence_measure(gpu)?;
            println!("{it:>7}  max dk/k {}", sci(f64::from(change), 3));

            if change < ctrl.convergence_tol {
                println!("converged");
                break;
            }
        }
    }
    progress.end();

    Ok(done)
}

// ==========================================================================
//  Transient loop
// ==========================================================================

/// March to the end time, reporting and writing at every write time.
///
/// `-graph` captures ONE WHOLE TIME STEP - all `outer_iters` passes - and
/// replays that per step. Capturing a single pass and replaying it
/// `outer_iters` times would record the same sequence, but it would submit
/// `outer_iters` graph launches per step and so recover proportionally less of
/// the launch overhead the graph exists to remove.
///
/// There is no convergence test: a transient run stops at its end time, not
/// when the fields stop moving, and a `dk/k` read-back per step would put a
/// host transfer back into the loop that `-fixedIters` exists to empty.
fn run_transient(
    gpu: &Gpu,
    model: &mut PlumeTurbulence<'_>,
    heat: &mut ScalarTransport<'_>,
    flow: &FlowState,
    hm: &HostMesh,
    tr: &Transient,
    writer: &FieldWriter<'_>,
) -> Result<TransientReport> {
    // Without -graph nothing is ever captured, so "warm-up" is the whole run.
    let warmup = if tr.graph {
        GRAPH_WARMUP.min(tr.n_steps)
    } else {
        tr.n_steps
    };

    let mut graph: Option<Graph> = None;
    let mut writes = 0usize;
    let mut io_wall = 0.0f64;

    gpu.sync()?;
    let t_loop = Instant::now();
    let mut progress = Progress::start();

    for step in 1..=tr.n_steps {
        // A capture executes nothing, so the step it happens on is advanced by
        // the replay immediately below - exactly as in the steady path.
        if tr.graph && graph.is_none() && step > warmup {
            gpu.sync()?;
            let t_cap = Instant::now();

            // Reborrowed rather than passed straight in: the closure is
            // `FnOnce` and takes its captures by value, and a `&mut` moved out
            // of a variable inside a loop cannot be used on the next pass.
            let captured = {
                let m = &mut *model;
                let h = &mut *heat;
                gpu.capture(move |_| {
                    one_step(gpu, m, h, flow, tr.outer_iters, &ResidualControl::default())?;
                    Ok(())
                })?
            };

            let Some(mut gr) = captured else {
                return Err(Error::Config(
                    "capture produced an empty graph - one time step launched no work".to_string(),
                ));
            };
            gr.upload()?;
            gpu.sync()?;

            println!(
                "  captured one time step ({} x [{} + T]) in {} s; replaying it. \
                 Residuals are not read back in this mode.",
                tr.outer_iters,
                model.case_name(),
                g(t_cap.elapsed().as_secs_f64())
            );

            graph = Some(gr);
        }

        let r = match &graph {
            Some(gr) => {
                gr.launch()?;
                Residuals::default()
            }
            None => one_step(gpu, model, heat, flow, tr.outer_iters, &tr.residual_control)?,
        };

        let t = step as f64 * tr.dt;
        let last = step == tr.n_steps;
        progress.at(At::steps(step as u64, Some(tr.n_steps as u64), t, tr.n_steps as f64 * tr.dt));

        // The end time always reports, so a run whose end time is not a whole
        // number of write intervals still leaves its final state on disk.
        if !(last || is_write_time(t, tr.write_interval, tr.dt)) {
            continue;
        }

        // Everything from here is host work, so the loop clock stops for it.
        gpu.sync()?;
        let t_io = Instant::now();

        let stats = weighted_stats(&gpu.download(&heat.field().f)?, &hm.v)?;

        println!(
            "t = {:.2} s   step {step}   k {}  eps {}  T {}   T[min,max] {} {}   wall {:.1} s",
            t,
            sci(f64::from(r.k_res), 2),
            sci(f64::from(r.eps_res), 2),
            sci(f64::from(r.t_res), 2),
            g(f64::from(stats.min)),
            g(f64::from(stats.max)),
            t_loop.elapsed().as_secs_f64()
        );

        if tr.do_write {
            let name = if last {
                tr.final_name.clone()
            } else {
                format_time_name(t as Scalar)
            };
            let dir = writer.write(gpu, &name, model, heat, flow.phi, hm)?;
            writes += 1;
            println!("    written to {}", dir.display());
        }

        io_wall += t_io.elapsed().as_secs_f64();
    }
    progress.end();

    gpu.sync()?;
    let elapsed = t_loop.elapsed().as_secs_f64();

    Ok(TransientReport {
        steps: tr.n_steps,
        writes,
        loop_wall: (elapsed - io_wall).max(0.0),
        io_wall,
    })
}

/// The numbers the run was asked for, in a block nothing else prints into.
fn print_transient_summary(rep: &TransientReport, tr: &Transient, total_wall: f64) {
    let sim = rep.steps as f64 * tr.dt;
    let steps = rep.steps.max(1) as f64;

    let rule = "=".repeat(74);
    let thin = "-".repeat(74);

    println!("\n{rule}");
    println!("  TRANSIENT TIMING");
    println!("{thin}");
    println!("  time steps                             {}", rep.steps);
    println!("  writes                                 {}", rep.writes);
    println!(
        "  simulated time                         {} s   (dt = {} s, {} outer iters/step)",
        g(sim),
        g(tr.dt),
        tr.outer_iters
    );
    println!("{thin}");
    println!(
        "  wall clock, TIME LOOP ALONE            {:.3} s   (no setup, no IO)",
        rep.loop_wall
    );
    println!(
        "  wall clock, INCLUDING setup + writes   {:.3} s   (of which IO {:.3} s)",
        total_wall, rep.io_wall
    );
    println!(
        "  wall seconds per simulated second      {:.4}     (time loop alone)",
        rep.loop_wall / sim
    );
    println!(
        "  wall seconds per simulated second      {:.4}     (whole run)",
        total_wall / sim
    );
    println!(
        "  ms per time step                       {:.4}",
        rep.loop_wall / steps * 1e3
    );
    println!("{rule}");
}

// ==========================================================================
//  Driver
// ==========================================================================

fn run(o: &Options) -> Result<()> {
    // Started before anything else, because one of the numbers asked for is
    // the wall clock of the whole run - device init and mesh read included.
    let t_total = Instant::now();

    // ---- device -----------------------------------------------------------
    let gpu = Gpu::new(0)?;
    println!("{}", device_banner(&gpu, "plume")?);

    // ---- mesh -------------------------------------------------------------
    let t0 = Instant::now();

    let raw_mesh = read_poly_mesh(&o.case_dir)?;
    let hm = build_host_mesh(&raw_mesh)?;
    // SPEC-LIT §34.1 (D17-U12 A2): an empty patch on a resolved direction.
    common::refuse_multilayer_empty(&hm)?;
    hm.print_report();

    let mesh = GpuMesh::upload(&gpu, &hm)?;
    gpu.sync()?;

    println!("mesh uploaded in {} s", g(t0.elapsed().as_secs_f64()));

    // ---- controls ---------------------------------------------------------
    let mut cc = read_case_controls(&o.case_dir)?;
    // SPEC-LIT 13.4.4 (T20-PLM-02): a refused write key stops the run here,
    // before anything is written.
    let wc = read_write_controls(&o.case_dir)?;

    if o.n_iters > 0 {
        cc.turb.n_outer_iterations = o.n_iters;
    }
    cc.turb.convergence_check_every = o.check_every;

    // The whole of transient mode, and it has to happen HERE: `KEpsilon::new`
    // and `ScalarTransport::new` both take `TurbulenceControls` by value, so a
    // later change to `cc.turb` would be invisible to them.
    let transient = o.end_time > 0.0;
    if transient {
        cc.turb.steady = false;
        if o.delta_t > 0.0 {
            cc.turb.delta_t = o.delta_t as Scalar;
        }
        if !(cc.turb.delta_t > 0.0 && cc.turb.delta_t.is_finite()) {
            return Err(Error::Config(format!(
                "-endTime needs a positive time step: no -deltaT was given and \
                 controlDict's deltaT is {}",
                g(f64::from(cc.turb.delta_t))
            )));
        }
        if o.n_iters > 0 {
            eprintln!(
                "[ofgpu-plume] -iters is ignored in transient mode: the step count comes \
                 from -endTime / -deltaT, and -outerIters sets the passes per step"
            );
        }
    }

    // SPEC-LIT §13.4.1: ONE reader, answering per equation and by that
    // equation's own key. `ofgpu-plume` takes an OpenFOAM case directory
    // only, so the JSONC half is `None`; the point of going through
    // `CaseNumerics` anyway is that the day it takes both, this call site
    // does not change.
    let num = CaseNumerics::read(&o.case_dir, &cc, None)?;
    let (mut t_ctrl, t_div) = read_t_controls(&num, &cc.turb)?;

    if o.fixed_iters > 0 {
        // The genuinely transfer-free mode, so the residual read-back goes
        // too: with both off nothing at all crosses the bus between upload and
        // write, which is also the precondition for -graph.
        for sc in [
            &mut cc.turb.k_solver,
            &mut cc.turb.epsilon_solver,
            &mut t_ctrl.k_solver,
        ] {
            make_fixed(sc, o.fixed_iters);
        }
    }

    // SPEC-LIT §13.4: `residualControl` IS honoured by this driver (see
    // `run_per_launch` and `one_step`), and it is tested on the INITIAL
    // residual of each linear solve. `-fixedIters` turns `report_residuals`
    // off and `-graph` never reads one back at all, so under either flag
    // every residual `all_satisfied` would see is a hard zero - the test
    // would pass on iteration two of every run. A setting that is read,
    // stored and cannot be tested is precisely the inert setting §13.4.1 is
    // about, so the COMBINATION is refused by name rather than silently
    // producing a converged-looking run.
    if !cc.residual_control.is_empty() && (o.fixed_iters > 0 || o.graph) {
        let flag = if o.fixed_iters > 0 { "-fixedIters" } else { "-graph" };
        let list: Vec<String> =
            cc.residual_control.iter().map(|(f, t)| format!("{f} {t:e}")).collect();
        ofgpu::io::contract::unsupported_note(
            "residualControl",
            &list.join(", "),
            &[],
            &format!(
                "{flag} leaves every initial residual at zero (SolverControls::report_residuals is off), so a residual test would be met on the second iteration of any run. Drop {flag}, or drop residualControl and stop on -iters"
            ),
            "no residual-based stopping - the run ends on -iters/-endTime",
            (),
        )?;
    }

    // SPEC-LIT §13.4.2: the settings this run will use, per equation, before
    // any of them is used. `ofgpu-k-epsilon`, `ofgpu-k-omega` and
    // `ofgpu-buoyant` have printed this block for as long as it has existed;
    // `ofgpu-plume` - the driver with the extra equation - did not.
    ofgpu::io::case::print_effective_settings(&cc);
    common::refuse_rheology_without_momentum(&cc, "ofgpu-plume")?;

    // SPEC-LIT §30.2 (T20-TRB-01): the case names the model. Until this
    // selection existed `ofgpu-plume` built standard k-epsilon whatever
    // `constant/momentumTransport` said. Every refusal comes before a field
    // or `physicalProperties` is read.
    let coeffs = select_plume_closure(&cc)?;

    let t_coeffs = read_prandtl(&o.case_dir, &cc)?;

    coeffs.print(cc.nu);
    println!(
        "T: Pr {} Prt {} -> alphaEff = nu/Pr + nut/Prt, laminar part {}",
        g(f64::from(t_coeffs.pr)),
        g(f64::from(t_coeffs.prt)),
        g(f64::from(cc.nu / t_coeffs.pr))
    );

    // SPEC-LIT §13.4.2: say what the ENERGY equation will actually be
    // discretised with, per entry and by that entry's own key. Printed
    // separately from `print_effective_settings`'s turbulence block precisely
    // because the two used to be the same numbers - see `read_t_controls`.
    println!(
        "{}",
        common::equation_settings_line(
            "T",
            "laplacian(alphaEff,T)",
            t_div,
            t_ctrl.grad_scheme,
            t_ctrl.sn_grad,
            t_ctrl.n_non_orth_correctors,
            t_ctrl.k_relax,
            &t_ctrl.k_solver,
        )
    );

    // ---- fields -----------------------------------------------------------
    let t = find_start_time(&o.case_dir)?;
    let t_dir = o.case_dir.join(&t);

    let t_path = t_dir.join("T");
    if !t_path.exists() {
        return Err(Error::Config(format!(
            "{} has no T field; ofgpu-plume transports one, so the start time \
             must provide it",
            t_dir.display()
        )));
    }

    let raw_u = read_vector_field(&t_dir.join("U"), hm.n_cells)?;
    let raw_k = read_scalar_field(&t_dir.join("k"), hm.n_cells)?;
    let raw_e = read_scalar_field(&t_dir.join("epsilon"), hm.n_cells)?;
    let raw_t = read_scalar_field(&t_path, hm.n_cells)?;

    let fk = FieldKernels::new(&gpu)?;

    let mut u = GpuVectorField::zeros(&gpu, &mesh, "U")?;
    setup_vector_field(&gpu, &mut u, &raw_u, &hm)?;
    correct_boundary_conditions_vector(&gpu, &fk, &mut u, &mesh)?;

    let mut phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi")?;
    let phi_ctrl = read_phi_controls(&o.case_dir)?;
    let source = establish_flux(
        &gpu, &mut phi, &mut u, &hm, &mesh, &t_dir, o, &phi_ctrl,
    )?;
    report_flux(&source);

    println!(
        "max |sum_f phi| per cell = {}   (0 means the flux is discretely conservative)",
        g(f64::from(max_div_phi(&gpu, &phi, &hm)?))
    );

    // SPEC-LIT 15.5: nut's own patch types decide nu_t's wall treatment.
    let mut raw_nut_for_walls = {
        let p = t_dir.join("nut");
        if p.exists() {
            Some(read_scalar_field(&p, hm.n_cells)?)
        } else {
            None
        }
    };
    let mut raw_k = raw_k;
    let mut raw_e = raw_e;
    // SPEC-LIT 29.1: the per-field wall types must form one consistent row.
    ofgpu::field_setup::validate_wall_rows(
        &hm.patches,
        raw_nut_for_walls.as_mut(),
        Some(&mut raw_k),
        Some(&mut raw_e),
        None,
    )?;
    let wf_faces = WallFaces::from_case(&raw_e, raw_nut_for_walls.as_ref(), &hm)?;
    let roughness = NutRoughness::from_case(raw_nut_for_walls.as_ref(), &hm)?;

    let flow = FlowState::new(&u, &phi, cc.nu);

    let mut model = coeffs.build(&gpu, &hm, &mesh, &cc, &wf_faces, &roughness)?;

    setup_scalar_field(&gpu, model.k_mut(), &raw_k, &hm)?;
    setup_scalar_field(&gpu, model.epsilon_mut(), &raw_e, &hm)?;

    let nut_path = t_dir.join("nut");
    if nut_path.exists() {
        let raw_nut = read_scalar_field(&nut_path, hm.n_cells)?;
        setup_scalar_field(&gpu, model.nut_mut(), &raw_nut, &hm)?;
    }


    // SPEC-LIT 17: the buoyancy production. A k-epsilon run on a 1173 K plume
    // in 293 K air with no G_b is missing a leading-order term - buoyancy is
    // where most of that flow's turbulence comes from, and the stratification
    // above the inlet is where the rest of it is destroyed.
    //
    //     G_b = (nu_t/Pr_t) g . grad(T) / T
    //
    // Pr_t is the SAME turbulent Prandtl number the temperature equation
    // diffuses with, read from the case once: two different values of one
    // constant in one run is exactly the kind of quiet inconsistency
    // SPEC-LIT 15.6 is about.
    if cc.buoyancy.is_active() {
        model.set_buoyancy(BuoyancyProduction {
            g: cc.buoyancy.g,
            prt: t_coeffs.prt,
            // The Henkes form, which SPEC-LIT 17 marks *DESIGN* and defaults
            // to. `RAS { C3Buoyancy <number>; }` overrides it with a constant,
            // 0 being the other convention section 17 names.
            //
            // NOT spelled `C3`: the standard k-epsilon model of SPEC-LIT 6.1
            // already has a constant of that name - the coefficient of the
            // DILATATION term (2/3 C_1 - C_3) div(u) - and two different
            // constants answering to one key is precisely the silent
            // substitution SPEC-LIT 15.6 and 13.4 are about.
            c3: match ofgpu::io::case::model_coeff(&cc, "C3Buoyancy", Scalar::NAN) {
                v if v.is_nan() => C3Mode::Henkes,
                v => C3Mode::Constant(v),
            },
            // SPEC-LIT 121.6: the case's own form, so a boussinesq case is
            // not silently given §17's density-ratio production.
            form: cc.buoyancy.form,
            ..BuoyancyProduction::default()
        })?;
        println!(
            "turbulence buoyancy: {}, Prt {}, {}",
            match cc.buoyancy.form {
                BuoyancyForm::DensityRatio => "G_b = (nut/Prt) g.grad(T)/T".to_string(),
                BuoyancyForm::Boussinesq { beta } => format!(
                    "G_b = beta (nut/Prt) g.grad(T), beta = {} 1/K",
                    g(f64::from(beta))
                ),
            },
            g(f64::from(t_coeffs.prt)),
            model
                .buoyancy()
                .map(|b| b.c3.describe())
                .unwrap_or_default()
        );
        println!(
            "  stable stratification gives G_b < 0 (destroys k); above a heat \
             source G_b > 0 (makes it)"
        );
    } else {
        println!("turbulence buoyancy: no gravity in the case, so G_b is identically zero");
    }

    let mut heat = ScalarTransport::new(&gpu, &hm, &mesh, "T", t_coeffs, t_ctrl)?;
    // SPEC-LIT §11.7 and §13.4.1(a): the ENERGY equation's own `divSchemes`
    // entry. Without this line `ScalarTransport::new`'s seed stands, which is
    // `div(phi,k)` - one equation's entry driving another.
    heat.set_convection(t_div);
    setup_scalar_field(&gpu, heat.field_mut(), &raw_t, &hm)?;

    update_inlet_outlet(&gpu, model.k_mut(), &phi, &hm)?;
    update_inlet_outlet(&gpu, model.epsilon_mut(), &phi, &hm)?;
    update_inlet_outlet(&gpu, heat.field_mut(), &phi, &hm)?;

    model.initialise(&gpu, &flow)?;
    heat.initialise(&gpu)?;

    let writer = FieldWriter {
        case_dir: &o.case_dir,
        raw_k: &raw_k,
        raw_e: &raw_e,
        raw_t: &raw_t,
        precision: wc.precision,
    };

    // ---- transient: device only between writes ----------------------------
    if transient {
        let dt = f64::from(cc.turb.delta_t);
        let n_steps = ((o.end_time / dt).round() as i64).max(1);
        let sim_end = n_steps as f64 * dt;

        // A write interval shorter than a step fires on every step; say so
        // rather than quietly producing one directory per timestep.
        if o.write_interval > 0.0 && o.write_interval < dt {
            eprintln!(
                "[ofgpu-plume] -writeInterval {} is shorter than -deltaT {}; \
                 every step will be a write time",
                g(o.write_interval),
                g(dt)
            );
        }

        let tr = Transient {
            dt,
            n_steps,
            write_interval: o.write_interval,
            outer_iters: o.outer_iters,
            do_write: o.do_write,
            graph: o.graph,
            final_name: if o.write_time.is_empty() {
                format_time_name(sim_end as Scalar)
            } else {
                o.write_time.clone()
            },
            residual_control: cc.residual_control.clone(),
        };

        println!(
            "\ntransient: endTime {} s, deltaT {} s -> {} steps x {} outer iteration(s), \
             writing {}",
            g(sim_end),
            g(dt),
            n_steps,
            tr.outer_iters,
            if tr.write_interval > 0.0 {
                format!("every {} s", g(tr.write_interval))
            } else {
                "at the end time only".to_string()
            }
        );
        println!(
            "  ddt Euler implicit, 1/dt = {} | relax k {} epsilon {} T {}{}",
            g(f64::from(cc.turb.r_delta_t())),
            g(f64::from(cc.turb.k_relax)),
            g(f64::from(cc.turb.eps_relax)),
            g(f64::from(t_ctrl.k_relax)),
            if cc.turb.k_solver.fixed_iters {
                " | fixed-iteration solvers: zero host transfers"
            } else {
                ""
            }
        );
        if (sim_end - o.end_time).abs() > 1e-9 * dt.max(1.0) {
            println!(
                "  endTime rounded to a whole number of steps: {} s asked for, {} s run",
                g(o.end_time),
                g(sim_end)
            );
        }
        println!();

        let rep = run_transient(&gpu, &mut model, &mut heat, &flow, &hm, &tr, &writer)?;

        // Volume weighting is mass weighting at constant density, so this is
        // the mean a reader can compare against the inlet value: with a
        // conservative flux and no source it must not have drifted.
        let stats = weighted_stats(&gpu.download(&heat.field().f)?, &hm.v)?;
        println!(
            "\nT: min {}  max {}  mass-weighted mean {}",
            g(f64::from(stats.min)),
            g(f64::from(stats.max)),
            g(f64::from(stats.mean))
        );

        print_transient_summary(&rep, &tr, t_total.elapsed().as_secs_f64());

        return Ok(());
    }

    // ---- steady: device only from here to the write -----------------------
    let n_iters = cc.turb.n_outer_iterations;

    println!(
        "\niterating {n_iters} times, relax k {} epsilon {} T {}{}",
        g(f64::from(cc.turb.k_relax)),
        g(f64::from(cc.turb.eps_relax)),
        g(f64::from(t_ctrl.k_relax)),
        if cc.turb.k_solver.fixed_iters {
            " | fixed-iteration solvers: zero host transfers"
        } else {
            ""
        }
    );

    gpu.sync()?;
    let t_loop = Instant::now();

    let done = if o.graph {
        run_graph(&gpu, &mut model, &mut heat, &flow, &cc.turb, n_iters)?
    } else {
        run_per_launch(&gpu, &mut model, &mut heat, &flow, &cc.turb, &cc.residual_control, n_iters)?
    };

    gpu.sync()?;
    let wall = t_loop.elapsed().as_secs_f64();

    // `done` is at least 1 whenever the loop ran; guard anyway, because
    // `-iters 0` is a legal thing for a user to type.
    let n = done.max(1) as f64;

    println!(
        "\n{done} iterations in {} s  ->  {} ms/iteration  ->  {} Mcell-iterations/s",
        sci(wall, 3),
        sci((wall / n) * 1e3, 3),
        sci((hm.n_cells as f64 * n / wall) / 1e6, 3)
    );

    // ---- what the plume did -----------------------------------------------
    let stats = weighted_stats(&gpu.download(&heat.field().f)?, &hm.v)?;
    println!(
        "\nT: min {}  max {}  mass-weighted mean {}",
        g(f64::from(stats.min)),
        g(f64::from(stats.max)),
        g(f64::from(stats.mean))
    );

    // ---- write ------------------------------------------------------------
    if o.do_write {
        let wt = if o.write_time.is_empty() {
            cc.write_time.clone()
        } else {
            o.write_time.clone()
        };
        let out_dir = writer.write(&gpu, &wt, &model, &heat, &phi, &hm)?;
        println!("written to {}", out_dir.display());
    }

    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();

    let o = match parse(&args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("\nerror: {e}");
            return ExitCode::from(1);
        }
    };

    match run(&o) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("\nerror: {e}");
            ExitCode::from(1)
        }
    }
}

// ==========================================================================
//  Tests
// ==========================================================================

/// Named `plume_tests` rather than `tests` because `common/mod.rs` is included
/// by `#[path]` and already contributes a `tests` module to this crate.
#[cfg(test)]
mod plume_tests {
    use super::*;

    fn argv(v: &[&str]) -> Vec<String> {
        std::iter::once("ofgpu-plume".to_string())
            .chain(v.iter().map(|s| (*s).to_string()))
            .collect()
    }

    /// The write test is the one piece of transient scheduling that runs on
    /// the host, and getting it wrong either drops every write or writes every
    /// step - neither of which a GPU test would catch any earlier.
    #[test]
    fn write_times_land_on_multiples_of_the_interval() {
        let dt = 0.02;
        let w = 0.5;

        // 25 steps of 0.02 is exactly 0.5 - but only in exact arithmetic.
        let t = 25.0 * dt;
        assert!(is_write_time(t, w, dt), "t = {t} should be a write time");

        assert!(!is_write_time(24.0 * dt, w, dt));
        assert!(!is_write_time(26.0 * dt, w, dt));
        assert!(is_write_time(50.0 * dt, w, dt));

        // t = 0 is the start time, never a write.
        assert!(!is_write_time(0.0, w, dt));

        // No interval means no interval write.
        assert!(!is_write_time(t, 0.0, dt));
        assert!(!is_write_time(t, -1.0, dt));
    }

    #[test]
    fn a_whole_march_writes_once_per_interval() {
        let dt = 0.001;
        let w = 0.25;
        let n_steps = 1000;

        let hits: Vec<i64> = (1..=n_steps)
            .filter(|s| is_write_time(*s as f64 * dt, w, dt))
            .collect();

        // Four writes, no duplicates, no misses. A window wider than half a
        // step would match two adjacent steps and write the same time twice.
        assert_eq!(hits, vec![250, 500, 750, 1000], "write steps were {hits:?}");
    }

    #[test]
    fn a_time_flag_is_a_number_or_an_error() {
        assert!(parse_time("-deltaT", "0.001").is_ok());
        assert!(parse_time("-endTime", " 2 ").is_ok());
        assert!(parse_time("-endTime", "1e-3").is_ok());

        // atoi would read these as 0, and a zero timestep is an infinite
        // 1/dt several hundred launches away from the mistake.
        assert!(parse_time("-deltaT", "").is_err());
        assert!(parse_time("-deltaT", "abc").is_err());
        assert!(parse_time("-deltaT", "nan").is_err());
        assert!(parse_time("-deltaT", "inf").is_err());
    }

    #[test]
    fn transient_flags_are_rejected_before_they_reach_the_gpu() {
        assert!(parse(&argv(&["case", "-endTime", "2", "-deltaT", "0.01"])).is_ok());
        assert!(parse(&argv(&["case", "-endTime", "0"])).is_err());
        assert!(parse(&argv(&["case", "-endTime", "-1"])).is_err());
        assert!(parse(&argv(&["case", "-deltaT", "0"])).is_err());
        assert!(parse(&argv(&["case", "-writeInterval", "0"])).is_err());
        assert!(parse(&argv(&["case", "-outerIters", "0"])).is_err());

        // -graph without -fixedIters was rejected before transient mode
        // existed and has to stay rejected inside it.
        assert!(parse(&argv(&["case", "-endTime", "2", "-graph"])).is_err());
        assert!(parse(&argv(&["case", "-endTime", "2", "-graph", "-fixedIters", "8"])).is_ok());
    }

    #[test]
    fn defaults_leave_the_steady_path_untouched() {
        let o = parse(&argv(&["case"])).expect("a bare case directory is a valid command line");

        assert!(o.end_time <= 0.0, "no -endTime must mean steady");
        assert_eq!(o.outer_iters, DEFAULT_OUTER_ITERS);
        assert_eq!(o.check_every, 25);
        assert_eq!(o.n_iters, -1);
        assert_eq!(o.fixed_iters, -1);
        assert!(o.do_write);
        assert!(!o.graph);
        assert!(o.write_time.is_empty());
    }
    // ----------------------------------------------------------------------
    //  SPEC-LIT 13.4.1's standing requirement, for this driver
    // ----------------------------------------------------------------------
    //
    // This driver is INSTANCE 5. `read_t_controls` read `solvers/T` and
    // `relaxationFactors/equations/T` and stopped, so the temperature
    // equation was assembled with `div(phi,k)`'s scheme and `bounded` flag
    // and with `gradSchemes/default` - one equation's entry read for another,
    // rule (a) of 13.4.1 and the exact mistake `read_simple_controls` in
    // `src/bin/buoyant.rs` records as instance 3.
    //
    // Measured on a generated 8x8x8 plume before the fix, 12 iterations:
    //
    //   div(phi,T) bounded Gauss upwind -> Gauss linear   T mean 409.334 both
    //   div(phi,k) bounded Gauss upwind -> Gauss linear   T mean 409.334 -> 511.336
    //
    // The entry naming `T` moved nothing; the entry naming `k` moved `T` by
    // a quarter. After the fix the first pair differs (409.334 -> 400.936)
    // and the second moves `T` only through `nu_t` feeding `alpha_eff`,
    // which is the physical coupling rather than a leaked discretisation.

    use common::knobs::{apply, assert_none_inert, scratch_dir, written_state, Knob, NO_PRE};
    use ofgpu::blockgen::{write_case, CaseKind};

    /// Build a fresh 8x8x8 plume case, apply `k` if `side` is set, run
    /// `ofgpu-plume`'s own `run`, and return everything it wrote.
    ///
    /// The DRIVER's `parse` + `run`, not a re-derivation of them: a test that
    /// reconstructs the control structs itself is exactly the test that
    /// passed through all five instances of this defect.
    fn run_knob(k: &Knob, side: bool, tag: &str) -> Vec<(String, String)> {
        let dir = scratch_dir(tag);
        let case = dir.join("case");
        write_case(&case, CaseKind::Plume, 8, 8, 8).expect("generate the plume case");
        apply(&case, k, side);

        let args = argv(&[
            case.to_string_lossy().as_ref(),
            "-iters",
            "12",
            "-check",
            "100",
        ]);
        let o = parse(&args).expect("the knob command line must parse");
        run(&o).expect("the knob case must run");

        // `controlDict`'s endTime is 1 and `-iters` does not move the write
        // name, so the run writes `<case>/1`.
        let out = written_state(&case.join("1"));
        assert!(!out.is_empty(), "the run wrote nothing to compare");
        out
    }

    /// **The standing test SPEC-LIT 13.4.1 requires of every setting this
    /// driver claims to honour.**
    ///
    /// `laplacianSchemes`/`snGradSchemes` is deliberately absent and the
    /// reason is arithmetic, not convenience: 2.4's correction is
    /// `k = Sf - |Sf|^2/(Sf.d) d`, identically the zero vector on an
    /// orthogonal mesh, and every mesh `blockgen` builds is a rectangular
    /// Cartesian box. `sn_grad_for_t_comes_from_the_laplacian_entry` asserts
    /// it on the controls instead, which is 13.4.1's one admissible
    /// exception.
    #[test]
    fn every_wired_setting_changes_what_the_run_writes() {
        if Gpu::new(0).is_err() {
            return;
        }

        let cases: Vec<Knob> = vec![
            Knob {
                label: "divSchemes/div(phi,T)",
                file: "system/fvSchemes",
                from: "div(phi,T)       bounded Gauss upwind;",
                to: "div(phi,T)       Gauss linear;",
                pre: NO_PRE,
            },
            Knob {
                label: "divSchemes/div(phi,k)",
                file: "system/fvSchemes",
                from: "div(phi,k)       bounded Gauss upwind;",
                to: "div(phi,k)       Gauss linear;",
                pre: NO_PRE,
            },
            Knob {
                label: "divSchemes/div(phi,epsilon)",
                file: "system/fvSchemes",
                from: "div(phi,epsilon) bounded Gauss upwind;",
                to: "div(phi,epsilon) Gauss linear;",
                pre: NO_PRE,
            },
            // `grad(T)` bites only through a scheme that READS a gradient, so
            // the knob turns two entries at once - which is legitimate: what
            // is being demonstrated is that `gradSchemes/grad(T)` is not
            // inert, and a limiter on a scheme with no gradient could not
            // demonstrate anything at all. The companion assertion that it
            // reaches `T` and not `k` is
            // `grad_t_reaches_the_energy_equation_and_not_the_k_equation`.
            Knob {
                label: "gradSchemes/grad(T)",
                file: "system/fvSchemes",
                from: "    default         Gauss linear;\n}\n\ndivSchemes\n{\n    default         none;\n    div(phi,U)       Gauss linearUpwind grad(U);\n    div(phi,T)       bounded Gauss upwind;",
                to: "    default         Gauss linear;\n    grad(T)         cellLimited Gauss linear 1;\n}\n\ndivSchemes\n{\n    default         none;\n    div(phi,U)       Gauss linearUpwind grad(U);\n    div(phi,T)       Gauss linearUpwind grad(T);",
                pre: NO_PRE,
            },
            Knob {
                label: "relaxationFactors/equations/T",
                file: "system/fvSolution",
                from: "        T               0.7;",
                to: "        T               0.3;",
                pre: NO_PRE,
            },
            Knob {
                label: "relaxationFactors/equations/k",
                file: "system/fvSolution",
                from: "        k               0.7;",
                to: "        k               0.3;",
                pre: NO_PRE,
            },
            Knob {
                label: "solvers/T/tolerance",
                file: "system/fvSolution",
                from: "    T\n    {\n        solver          PBiCGStab;\n        preconditioner  diagonal;\n        tolerance       1e-08;\n        relTol          0.01;",
                to: "    T\n    {\n        solver          PBiCGStab;\n        preconditioner  diagonal;\n        tolerance       1e-02;\n        relTol          0.5;",
                pre: NO_PRE,
            },
            Knob {
                label: "SIMPLE/nNonOrthogonalCorrectors",
                file: "system/fvSolution",
                from: "    nNonOrthogonalCorrectors 0;",
                to: "    nNonOrthogonalCorrectors 2;",
                pre: NO_PRE,
            },
            Knob {
                label: "constant/physicalProperties Prt",
                file: "constant/physicalProperties",
                from: "Prt             0.85;",
                to: "Prt             0.45;",
                pre: NO_PRE,
            },
            Knob {
                label: "constant/physicalProperties Pr",
                file: "constant/physicalProperties",
                from: "Pr              0.71;",
                to: "Pr              0.21;",
                pre: NO_PRE,
            },
            Knob {
                label: "constant/physicalProperties nu",
                file: "constant/physicalProperties",
                from: "nu              [0 2 -1 0 0 0 0] 1.5e-05;",
                to: "nu              [0 2 -1 0 0 0 0] 1.5e-04;",
                pre: NO_PRE,
            },
            // SPEC-LIT 13.4.4 (T20-PLM-02): the written digits.
            Knob {
                label: "controlDict/writePrecision",
                file: "system/controlDict",
                from: "writePrecision  6;",
                to: "writePrecision  12;",
                pre: NO_PRE,
            },
        ];

        let mut inert: Vec<&str> = Vec::new();
        for k in &cases {
            let a = run_knob(k, false, "a");
            let b = run_knob(k, true, "b");
            if a == b {
                inert.push(k.label);
            }
        }
        assert_none_inert(&inert);
    }

    /// Rule (a) of 13.4.1, on the controls rather than on two runs: the
    /// ENERGY equation's entries must come from the keys that name `T`, and
    /// moving one must not move the turbulence equations'.
    ///
    /// The same `read_t_controls` `run` calls, never a re-derivation.
    #[test]
    fn grad_t_reaches_the_energy_equation_and_not_the_k_equation() {
        let dir = scratch_dir("gradT");
        let case = dir.join("case");
        write_case(&case, CaseKind::Plume, 4, 4, 4).expect("generate");
        apply(
            &case,
            &Knob {
                label: "gradSchemes/grad(T)",
                file: "system/fvSchemes",
                from: "gradSchemes\n{\n    default         Gauss linear;\n}",
                to: "gradSchemes\n{\n    default         Gauss linear;\n    grad(T)         leastSquares;\n}",
                pre: NO_PRE,
            },
            true,
        );

        let cc = read_case_controls(&case).expect("controls");
        let num = CaseNumerics::read(&case, &cc, None).expect("numerics");
        let (t_ctrl, _t_div) = read_t_controls(&num, &cc.turb).expect("T controls");

        assert_eq!(
            t_ctrl.grad_scheme.describe(),
            "leastSquares",
            "gradSchemes/grad(T) must reach the ENERGY equation's gradient"
        );
        assert_eq!(
            cc.turb.grad_scheme.describe(),
            "Gauss linear",
            "grad(T) must NOT move the k/epsilon equations' gradient"
        );
    }

    /// The other half of rule (a): `div(phi,T)` reaches `T` and `div(phi,k)`
    /// does not, which is the line this driver got wrong.
    #[test]
    fn div_phi_t_reaches_the_energy_equation_by_its_own_name() {
        let dir = scratch_dir("divT");
        let case = dir.join("case");
        write_case(&case, CaseKind::Plume, 4, 4, 4).expect("generate");
        apply(
            &case,
            &Knob {
                label: "divSchemes/div(phi,T)",
                file: "system/fvSchemes",
                from: "div(phi,T)       bounded Gauss upwind;",
                to: "div(phi,T)       Gauss linear;",
                pre: NO_PRE,
            },
            true,
        );

        let cc = read_case_controls(&case).expect("controls");
        let num = CaseNumerics::read(&case, &cc, None).expect("numerics");
        let (_t_ctrl, t_div) = read_t_controls(&num, &cc.turb).expect("T controls");

        assert_eq!(t_div.scheme, ofgpu::fv::DivScheme::Central);
        assert!(!t_div.bounded, "the T entry lost its bounded prefix, so T must be unbounded");
        assert_eq!(
            cc.turb.k_conv(),
            DivEntry { scheme: ofgpu::fv::DivScheme::Upwind, bounded: true },
            "moving div(phi,T) must not move the k equation's entry"
        );
    }

    /// 13.4.1's one admissible exception, stated: `snGrad` is identically
    /// zero on every mesh `blockgen` builds, so the two-runs pair is an
    /// arithmetic impossibility and the assertion is on the controls the
    /// solver is CONSTRUCTED from - reached through the same function `run`
    /// calls.
    #[test]
    fn sn_grad_for_t_comes_from_the_laplacian_entry() {
        let dir = scratch_dir("snT");
        let case = dir.join("case");
        write_case(&case, CaseKind::Plume, 4, 4, 4).expect("generate");
        // `laplacianSchemes` names one and must WIN over `snGradSchemes` -
        // `resolve_sn_grad`'s own rule, which this driver used to bypass by
        // inheriting `cc.turb.sn_grad`.
        apply(
            &case,
            &Knob {
                label: "laplacianSchemes/default",
                file: "system/fvSchemes",
                from: "    default         Gauss linear corrected;",
                to: "    default         Gauss linear uncorrected;",
                pre: NO_PRE,
            },
            true,
        );

        let cc = read_case_controls(&case).expect("controls");
        let num = CaseNumerics::read(&case, &cc, None).expect("numerics");
        let (t_ctrl, _) = read_t_controls(&num, &cc.turb).expect("T controls");
        assert_eq!(t_ctrl.sn_grad, ofgpu::fv::SnGradScheme::Uncorrected);
    }

    /// SPEC-LIT 13.4: `residualControl` IS honoured by this driver, and the
    /// combination with `-fixedIters`/`-graph` - where no residual is ever
    /// read back - is refused by name rather than silently converging on a
    /// field of zeros.
    #[test]
    fn residual_control_with_fixed_iters_is_a_named_error() {
        // A strict-mode refusal: serialised against the -permissive tests.
        let _g = ofgpu::io::contract::permissive_test_guard();
        let dir = scratch_dir("rc");
        let case = dir.join("case");
        write_case(&case, CaseKind::Plume, 4, 4, 4).expect("generate");
        apply(
            &case,
            &Knob {
                label: "SIMPLE/residualControl",
                file: "system/fvSolution",
                from: "    nNonOrthogonalCorrectors 0;",
                to: "    nNonOrthogonalCorrectors 0;\n    residualControl { k 1e-6; epsilon 1e-6; T 1e-6; }",
                pre: NO_PRE,
            },
            true,
        );

        let cc = read_case_controls(&case).expect("controls");
        assert!(
            !cc.residual_control.is_empty(),
            "the knob must actually put a residualControl in the case"
        );

        let args = argv(&[case.to_string_lossy().as_ref(), "-fixedIters", "3"]);
        let o = parse(&args).expect("parse");
        let e = run(&o).expect_err("residualControl with -fixedIters must be refused");
        let msg = format!("{e}");
        assert!(msg.contains("residualControl"), "the error must name the setting: {msg}");
        assert!(msg.contains("-fixedIters"), "the error must name the conflict: {msg}");
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT §30.2 (T20-TRB-01): the case names the model
    // ------------------------------------------------------------------

    /// Replace `from` (asserted present) by `to` in `case/file`.
    fn edit_case(case: &Path, file: &str, from: &str, to: &str) {
        let p = case.join(file);
        let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert!(text.contains(from), "{file} no longer contains {from:?}");
        std::fs::write(&p, text.replacen(from, to, 1)).unwrap_or_else(|e| panic!("{file}: {e}"));
    }

    /// A fresh `n`^3 plume case with `momentumTransport`'s model line replaced
    /// by `line`, and `constant/g` set to zero when `gravity` is false. Zero,
    /// not removed: a case with no `constant/g` gets Earth gravity
    /// (`BuoyancyCoeffs::default`).
    fn model_case(tag: &str, n: usize, line: &str, gravity: bool) -> PathBuf {
        let case = scratch_dir(tag).join("case");
        write_case(&case, CaseKind::Plume, n, n, n).expect("generate the plume case");
        edit_case(&case, "constant/momentumTransport", "    model           kEpsilon;", line);
        if !gravity {
            edit_case(&case, "constant/g", "(0 0 -9.81)", "(0 0 0)");
        }
        case
    }

    /// `ofgpu-plume`'s own `parse` + `run` on `case` with `extra` flags.
    fn run_case(case: &Path, extra: &[&str]) -> Result<()> {
        let mut v = vec![case.to_string_lossy().to_string()];
        v.extend(extra.iter().map(|s| (*s).to_string()));
        let args = argv(&v.iter().map(String::as_str).collect::<Vec<_>>());
        run(&parse(&args).expect("the command line must parse"))
    }

    /// The `k` file the run wrote at `<case>/1`.
    fn written_k(case: &Path) -> String {
        std::fs::read_to_string(case.join("1").join("k")).expect("the run wrote no k")
    }

    /// Every model this driver does not build, and `laminar` / `turbulence
    /// off` (no frozen-closure path), is refused by name before any field is
    /// read, naming the driver that runs it.
    #[test]
    fn a_model_ofgpu_plume_does_not_build_is_refused_by_name() {
        if Gpu::new(0).is_err() {
            return;
        }
        let rows: [(&str, &str, &[&str]); 5] = [
            (
                "    model           kOmegaSST;",
                "sst",
                &["kOmegaSST", "ofgpu-buoyant or ofgpu-lowmach", "ofgpu-plume builds"],
            ),
            ("    model           kOmega;", "kom", &["kOmega", "ofgpu-k-omega"]),
            ("    model           SpalartAllmaras;", "sa", &["SpalartAllmaras", "ofgpu-sa"]),
            ("    model           kEpsilon;", "off", &["turbulence off", "ofgpu-buoyant"]),
            ("    model           kEpsilon;", "lam", &["simulationType laminar", "ofgpu-buoyant"]),
        ];
        for (line, tag, want) in rows {
            let case = model_case(tag, 4, line, true);
            let mt = "constant/momentumTransport";
            if tag == "off" {
                edit_case(&case, mt, "    turbulence      on;", "    turbulence      off;");
            }
            if tag == "lam" {
                edit_case(&case, mt, "simulationType  RAS;", "simulationType laminar;");
            }
            let e = match run_case(&case, &["-iters", "2"]) {
                Ok(()) => panic!("{tag}: the case ran; it must be refused by name"),
                Err(e) => e.to_string(),
            };
            for w in want {
                assert!(e.contains(w), "{tag}: the refusal does not name {w:?}: {e}");
            }
        }
    }

    /// `RAS { model RNGkEpsilon; }` builds RNG (with gravity: §41.5 carries
    /// G_b), so the written state is not standard k-epsilon's.
    #[test]
    fn rng_k_epsilon_is_built_when_the_case_names_it() {
        if Gpu::new(0).is_err() {
            return;
        }
        let flags = ["-iters", "12", "-check", "100"];
        let ke = model_case("rng_ke", 8, "    model           kEpsilon;", true);
        run_case(&ke, &flags).expect("kEpsilon runs");
        let rng = model_case("rng", 8, "    model           RNGkEpsilon;", true);
        run_case(&rng, &flags).expect("RNGkEpsilon runs");
        assert!(written_k(&ke) != written_k(&rng), "RNGkEpsilon wrote kEpsilon's k: the name was ignored");
    }

    /// realizableKE has no G_b (§40.5): refused with gravity, built without.
    #[test]
    fn realizable_ke_runs_without_gravity_and_is_refused_with_it() {
        if Gpu::new(0).is_err() {
            return;
        }
        // A strict-mode refusal: serialised against the -permissive tests.
        let _g = ofgpu::io::contract::permissive_test_guard();
        let flags = ["-iters", "12", "-check", "100"];
        let line = "    model           realizableKE;";
        let e = match run_case(&model_case("rke_g", 8, line, true), &flags) {
            Ok(()) => panic!("a buoyant realizableKE ran; §40.5 refuses it"),
            Err(e) => e.to_string(),
        };
        assert!(e.contains("realizableKE") && e.contains("gravity"), "{e}");

        let rke = model_case("rke", 8, line, false);
        run_case(&rke, &flags).expect("realizableKE without gravity runs");
        let ke = model_case("rke_ke", 8, "    model           kEpsilon;", false);
        run_case(&ke, &flags).expect("kEpsilon without gravity runs");
        assert!(written_k(&ke) != written_k(&rke), "realizableKE wrote kEpsilon's k");
    }

    /// T-B1 and T-B4 (T20-TRB-06a, SPEC-LIT 165.1): `buoyantKEpsilon` writes
    /// kEpsilon's files with gravity, is refused without it (R1), and
    /// `turbulence off` keeps this driver's own refusal.
    #[test]
    fn buoyant_k_epsilon_is_k_epsilon_with_gravity_and_refused_without_it() {
        if Gpu::new(0).is_err() {
            return;
        }
        // A strict-mode refusal: serialised against the -permissive tests.
        let _g = ofgpu::io::contract::permissive_test_guard();
        let flags = ["-iters", "12", "-check", "100"];
        let line = "    model           buoyantKEpsilon;";
        let ke = model_case("bke_ke", 8, "    model           kEpsilon;", true);
        run_case(&ke, &flags).expect("kEpsilon runs");
        let bke = model_case("bke", 8, line, true);
        run_case(&bke, &flags).expect("buoyantKEpsilon runs with gravity");
        assert!(written_state(&ke.join("1")) == written_state(&bke.join("1")), "not kEpsilon's files");

        let refused = |case: &Path| match run_case(case, &flags) {
            Ok(()) => panic!("the case ran; it must be refused by name"),
            Err(e) => e.to_string(),
        };
        let e = refused(&model_case("bke_g0", 8, line, false));
        for w in ["buoyantKEpsilon", "without gravity", "Write kEpsilon", "165.1"] {
            assert!(e.contains(w), "R1 does not say {w:?}: {e}");
        }
        let off = model_case("bke_off", 8, line, true);
        edit_case(&off, "constant/momentumTransport", "    turbulence      on;", "    turbulence      off;");
        let e = refused(&off);
        assert!(e.contains("turbulence off") && e.contains("ofgpu-buoyant or ofgpu-lowmach"), "R2: {e}");
    }

    /// `-graph` captures the variants' correction the way it captures
    /// kEpsilon's: each runs and writes finite fields.
    #[test]
    fn a_k_epsilon_variant_runs_under_graph_or_is_refused_by_name() {
        if Gpu::new(0).is_err() {
            return;
        }
        let flags = ["-iters", "12", "-fixedIters", "3", "-graph"];
        for (tag, line, gravity) in [
            ("g_rng", "    model           RNGkEpsilon;", true),
            ("g_rke", "    model           realizableKE;", false),
        ] {
            let case = model_case(tag, 8, line, gravity);
            run_case(&case, &flags).unwrap_or_else(|e| panic!("{tag} under -graph: {e}"));
            let k = written_k(&case);
            assert!(!k.contains("nan") && !k.contains("inf"), "{tag}: non-finite k under -graph");
        }
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT 13.3 (T20-PLM-01): outer passes of one time step
    // ------------------------------------------------------------------

    /// The generated plume's seven patches, in `0/k`'s order.
    const PLUME_PATCHES: [&str; 7] =
        ["ceiling", "floor", "inlet", "outlet", "wallXMin", "wallYMax", "wallYMin"];

    /// `case/file`'s boundaryField replaced by `entry` on every patch, after
    /// asserting the file names exactly [`PLUME_PATCHES`].
    fn set_every_patch(case: &Path, file: &str, entry: &str) {
        let p = case.join(file);
        let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{file}: {e}"));
        let i = text.find("boundaryField").unwrap_or_else(|| panic!("{file}: no boundaryField"));
        for name in PLUME_PATCHES {
            assert!(text[i..].contains(&format!("\n    {name}\n    {{\n")), "{file}: no {name}");
        }
        assert_eq!(text[i..].matches("\n    {\n").count(), 7, "{file}: not seven patches");
        let mut out = format!("{}boundaryField\n{{\n", &text[..i]);
        for name in PLUME_PATCHES {
            out.push_str(&format!("    {name}\n    {{\n{entry}    }}\n"));
        }
        out.push_str("}\n\n\n// ************************************************************************* //\n");
        std::fs::write(&p, out).unwrap_or_else(|e| panic!("{file}: {e}"));
    }

    /// In `system/fvSolution`'s solver block of `field`, `from` (asserted
    /// present) becomes `to`.
    fn edit_solver(case: &Path, field: &str, from: &str, to: &str) {
        let p = case.join("system/fvSolution");
        let text = std::fs::read_to_string(&p).expect("fvSolution");
        let head = format!("\n    {field}\n    {{");
        let s = text.find(&head).unwrap_or_else(|| panic!("fvSolution: no {field} block"));
        let e = s + text[s..].find("\n    }").expect("the block closes");
        assert!(text[s..e].contains(from), "fvSolution {field}: no {from:?}");
        let block = text[s..e].replacen(from, to, 1);
        std::fs::write(&p, format!("{}{block}{}", &text[..s], &text[e..])).expect("fvSolution");
    }

    /// The decay fixture (T4's D): the 16x8x8 plume at rest, no gravity,
    /// every `k`/`epsilon` patch zeroGradient, `nut` calculated 0, the
    /// k, epsilon and T relaxation 1 and their solves to 1e-15 with relTol 0
    /// - so a pass is k-epsilon's per-cell decay, Euler implicit, on `phi = 0`.
    fn decay_case(tag: &str) -> PathBuf {
        let case = scratch_dir(tag).join("case");
        write_case(&case, CaseKind::Plume, 16, 8, 8).expect("generate the plume case");
        let (u0, u1) = ("value           uniform (0 0 2);", "value           uniform (0 0 0);");
        edit_case(&case, "0/U", u0, u1);
        let zg = "        type            zeroGradient;\n";
        set_every_patch(&case, "0/k", zg);
        set_every_patch(&case, "0/epsilon", zg);
        let calc = "        type            calculated;\n        value           uniform 0;\n";
        set_every_patch(&case, "0/nut", calc);
        edit_case(&case, "constant/g", "(0 0 -9.81)", "(0 0 0)");
        for (f, pad) in [("T", "               "), ("k", "               "), ("epsilon", "         ")] {
            let fs = "system/fvSolution";
            edit_case(&case, fs, &format!("\n        {f}{pad}0.7;"), &format!("\n        {f}{pad}1;"));
            edit_solver(&case, f, "tolerance       1e-08;", "tolerance       1e-15;");
            edit_solver(&case, f, "relTol          0.01;", "relTol          0;");
        }
        case
    }

    /// The uniform decay under Euler with `passes` outer passes per step,
    /// every pass reading the STEP's level and its sink from the latest
    /// iterate: eps with `a = c2 eps_cur/k_cur`, then k with
    /// `a = eps_new/k_cur` (`models::k_epsilon`'s `outer_reference`).
    fn outer_reference(steps: usize, passes: usize, k0: f64, e0: f64, dt: f64) -> (f64, f64) {
        let c2 = 1.92;
        let (mut k, mut eps) = (k0, e0);
        for _ in 0..steps {
            let (mut kc, mut ec) = (k, eps);
            for _ in 0..passes {
                let e = eps / (1.0 + c2 * ec / kc * dt);
                let kn = k / (1.0 + e / kc * dt);
                (kc, ec) = (kn, e);
            }
            (k, eps) = (kc, ec);
        }
        (k, eps)
    }

    /// The internal field of `case/<time>/<name>` (16x8x8).
    fn internal(case: &Path, time: &str, name: &str) -> Vec<f64> {
        let raw = read_scalar_field(&case.join(time).join(name), 1024)
            .unwrap_or_else(|e| panic!("{time}/{name}: {e}"));
        raw.internal.iter().map(|&v| f64::from(v)).collect()
    }

    /// Every file under `case/<time>`, the FoamFile `location` line dropped.
    fn written_at(case: &Path, time: &str) -> Vec<(String, String)> {
        written_state(&case.join(time))
            .into_iter()
            .map(|(p, s)| {
                let s: Vec<&str> = s.lines().filter(|l| !l.trim_start().starts_with("location")).collect();
                (p, s.join("\n"))
            })
            .collect()
    }

    /// **T20-PLM-01 (T4).** `-outerIters N` makes N outer passes of ONE time
    /// step: pass 1 opens `k`, `epsilon` and `T`, passes 2..N re-solve the
    /// step against the same old levels (SPEC-LIT 13.3, §14). Before, every
    /// pass opened its own step, so `-outerIters 2` for 4 steps was byte for
    /// byte `-outerIters 1` for 8.
    #[test]
    fn outer_passes_re_solve_one_time_step() {
        if Gpu::new(0).is_err() || cfg!(feature = "single") {
            return;
        }
        // (a) the decay fixture against the host reference.
        let (d2, d1, d1x2) = (decay_case("d2"), decay_case("d1"), decay_case("d1x2"));
        let uniform = |name: &str| -> f64 {
            let s = std::fs::read_to_string(d2.join("0").join(name)).expect("an initial field");
            let v = s.split("internalField   uniform ").nth(1).expect("a uniform internal field");
            v[..v.find(';').expect(";")].trim().parse().expect("a number")
        };
        let (k0, e0) = (uniform("k"), uniform("epsilon"));
        println!("T4 (a) the generated case's k0 {k0}, epsilon0 {e0}");
        // The pinned reference is for these two values: a generator that
        // moves them fails here by name rather than skipping the pin.
        assert_eq!(
            (k0, e0),
            (0.015, 0.00330453),
            "T4 (a): the generated plume's k0/epsilon0 moved; re-take the pinned reference"
        );
        let (kr, er) = outer_reference(4, 2, k0, e0, 0.05);
        assert!((kr - 0.014372054212173246).abs() < 1e-12, "reference k {kr}");
        assert!((er - 0.0030453097507829683).abs() < 1e-12, "reference eps {er}");
        let run_ok = |c: &Path, f: &[&str]| run_case(c, f).unwrap_or_else(|e| panic!("{e}"));
        run_ok(&d2, &["-endTime", "0.2", "-deltaT", "0.05", "-outerIters", "2"]);
        run_ok(&d1, &["-endTime", "0.2", "-deltaT", "0.05", "-outerIters", "1"]);
        run_ok(&d1x2, &["-endTime", "0.4", "-deltaT", "0.05", "-outerIters", "1"]);
        for (name, want) in [("k", kr), ("epsilon", er)] {
            let got = internal(&d2, "0.2", name);
            let worst = got.iter().map(|v| (v - want).abs() / want).fold(0.0, f64::max);
            println!("T4 (a) {name}: cell 0 {} against {want}, worst relative {worst:.3e}", got[0]);
            assert!(worst < 1e-5, "{name}: worst relative {worst:.3e} against the reference {want}");
        }
        let max_diff = |a: &[f64], b: &[f64]| {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
        };
        let t2 = internal(&d2, "0.2", "T");
        let near = max_diff(&t2, &internal(&d1, "0.2", "T"));
        let far = max_diff(&t2, &internal(&d1x2, "0.4", "T"));
        println!("T4 (a) max|T_D2 - T_D1| {near:.6e} K, max|T_D2 - T_D1x2| {far:.6e} K");
        assert!(near < 0.1 * far, "T: {near} against a tenth of {far}");

        // (b) two passes are not two steps, on the unedited 8^3 plume.
        let mk = |tag: &str| {
            let c = scratch_dir(tag).join("case");
            write_case(&c, CaseKind::Plume, 8, 8, 8).expect("generate the plume case");
            c
        };
        let (o2, o1) = (mk("o2"), mk("o1x2"));
        run_ok(&o2, &["-endTime", "0.2", "-deltaT", "0.05", "-outerIters", "2"]);
        run_ok(&o1, &["-endTime", "0.4", "-deltaT", "0.05", "-outerIters", "1"]);
        let (a, b) = (written_at(&o2, "0.2"), written_at(&o1, "0.4"));
        assert_eq!(a.len(), b.len(), "(b) the two runs wrote different file sets");
        for ((p, x), (q, y)) in a.iter().zip(&b) {
            assert_eq!(p, q, "(b) the two runs wrote different file names");
            println!("T4 (b) {p}: {}", if x == y { "identical" } else { "differs" });
        }
        let k_of = |w: &[(String, String)]| {
            w.iter().find(|(p, _)| p == "k").map(|(_, s)| s.clone()).expect("(b) a written k")
        };
        assert!(
            k_of(&a) != k_of(&b),
            "(b) -outerIters 2 x 4 steps wrote -outerIters 1 x 8 steps' k"
        );

        // (c) -graph replays what per-launch runs (8 steps > GRAPH_WARMUP).
        let (gl, gg) = (mk("g_launch"), mk("g_graph"));
        let f = ["-endTime", "0.4", "-deltaT", "0.05", "-fixedIters", "3", "-outerIters", "2"];
        run_ok(&gl, &f);
        run_ok(&gg, &[&f[..], &["-graph"][..]].concat());
        let (sl, sg) = (written_state(&gl), written_state(&gg));
        assert!(sl.iter().any(|(p, _)| p == "0.4/k"), "(c) the per-launch run wrote no 0.4/k");
        assert!(sl == sg, "(c) -graph wrote other files");
    }

    // ------------------------------------------------------------------
    //  SPEC-LIT 13.4.4 (T20-PLM-02): how controlDict says to write
    // ------------------------------------------------------------------

    /// A scratch case holding only `system/controlDict`, whose body is
    /// `lines` (`None`: no controlDict at all).
    fn control_case(tag: &str, lines: Option<&str>) -> PathBuf {
        let case = scratch_dir(tag).join("case");
        std::fs::create_dir_all(case.join("system")).expect("system/");
        if let Some(body) = lines {
            let head = "FoamFile\n{\n    version     2.0;\n    format      ascii;\n    \
                        class       dictionary;\n    object      controlDict;\n}\n\n";
            let text = format!("{head}application     ofgpu-plume;\nendTime         1;\n{body}\n");
            std::fs::write(case.join("system/controlDict"), text).expect("controlDict");
        }
        case
    }

    /// The reader on a controlDict carrying `line`.
    fn read_wc(tag: &str, line: &str) -> Result<WriteControls> {
        read_write_controls(&control_case(tag, Some(line)))
    }

    /// The error text of a refused `line`, checking its variant.
    fn refusal(line: &str, refused: bool) -> String {
        match read_wc("wc_err", line) {
            Ok(w) => panic!("{line:?} was accepted as {w:?}; it must be refused"),
            Err(Error::Refused(s)) if refused => s,
            Err(Error::Config(s)) if !refused => s,
            Err(e) => panic!("{line:?}: the wrong error variant: {e:?}"),
        }
    }

    /// **T20-PLM-02 (W1).** `writePrecision` is honoured; `writeFormat` and
    /// `writeCompression` other than ASCII, uncompressed are refused by name;
    /// a malformed value is refused as unreadable; `-permissive` keeps 6,
    /// ASCII, uncompressed (SPEC-LIT 13.4.4).
    #[test]
    fn the_control_dict_write_keys_are_read_or_refused_by_name() {
        use ofgpu::io::contract::{permissive_test_guard, set_permissive};
        let _g = permissive_test_guard();
        set_permissive(false);
        let six = WriteControls { precision: 6 };
        let p = |n| WriteControls { precision: n };

        // Defaults.
        assert_eq!(read_write_controls(&control_case("wc_none", None)).expect("none"), six);
        assert_eq!(read_wc("wc_bare", "deltaT 1;").expect("no write keys"), six);

        // Honoured.
        for (line, n) in [("writePrecision  6;", 6), ("writePrecision 12;", 12), ("writePrecision 17;", 17)] {
            assert_eq!(read_wc("wc_p", line).expect(line), p(n), "{line}");
        }
        assert_eq!(read_wc("wc_fa", "writeFormat     ascii;").expect("ascii"), six);
        for v in ["off", "no", "false", "uncompressed"] {
            let line = format!("writeCompression {v};");
            assert_eq!(read_wc("wc_c", &line).expect(&line), six, "{line}");
        }

        // FoamDict stores a number token as the number it parsed, printed
        // back, so `1e1` is read as 10 - what the vof.rs `alpha_count`
        // precedent accepts too.
        assert_eq!(read_wc("wc_e", "writePrecision  1e1;").expect("1e1"), p(10));

        // R-W3: a malformed writePrecision (empty and two tokens included).
        for v in ["banana", "0", "-3", "6.5", "", "6 7"] {
            refusal(&format!("writePrecision  {v};"), false);
        }
        assert_eq!(
            refusal("writePrecision  banana;", false),
            "controlDict/writePrecision: \"banana\" is not a whole number of at least 1\n  \
             (run with -permissive to continue with the default)"
        );

        // R-W1: a format other than ascii.
        refusal("writeFormat     text;", true);
        assert_eq!(
            refusal("writeFormat     binary;", true),
            "controlDict/writeFormat: \"binary\" is not supported by ofgpu; available: ascii\n  \
             (run with -permissive to substitute ascii (the one format ofgpu-plume writes) and continue)"
        );

        // R-W2: compressed output.
        refusal("writeCompression compressed;", true);
        assert_eq!(
            refusal("writeCompression on;", true),
            "controlDict/writeCompression: \"on\" is not supported by ofgpu; available: off\n  \
             (run with -permissive to substitute an uncompressed file (the only kind ofgpu-plume \
             writes) and continue)"
        );

        // R-W4: a writeCompression that is no Switch.
        assert_eq!(
            refusal("writeCompression maybe;", false),
            "controlDict/writeCompression: \"maybe\" is not a Switch (on/off, yes/no, true/false) \
             or compressed/uncompressed\n  (run with -permissive to continue with the default)"
        );

        // -permissive: today's run (ASCII, uncompressed, 6 digits). The
        // warn-once set is test-only inside the library, so the printed
        // line is not asserted here; the run carries on with the default.
        set_permissive(true);
        let wf = read_wc("wc_pf", "writeFormat     binary;");
        let wc = read_wc("wc_pc", "writeCompression on;");
        let wp = read_wc("wc_pp", "writePrecision  banana;");
        let wpf = read_wc("wc_pfp", "writeFormat     binary;\nwritePrecision  12;");
        set_permissive(false);
        assert_eq!(wf.expect("-permissive binary"), six);
        assert_eq!(wc.expect("-permissive on"), six);
        assert_eq!(wp.expect("-permissive banana"), six);
        assert_eq!(wpf.expect("-permissive binary, 12"), p(12));
    }

    /// Significant digits of one written number (`-1.25e-05` has 3).
    fn sig_digits(s: &str) -> usize {
        let m = s.trim().split(['e', 'E']).next().unwrap_or("");
        let d: String = m.chars().filter(char::is_ascii_digit).collect();
        d.trim_start_matches('0').len()
    }

    /// **T20-PLM-02 (W2).** The written `k`, `epsilon`, `T` and `nut` carry
    /// `writePrecision`'s digits (a), none is 6 (b), and the refused keys
    /// stop the run before it writes, `-permissive` writing today's bytes (c).
    #[test]
    fn the_written_fields_carry_the_stated_write_precision() {
        if Gpu::new(0).is_err() || cfg!(feature = "single") {
            return;
        }
        use ofgpu::io::contract::{permissive_test_guard, set_permissive};
        let _g = permissive_test_guard();
        set_permissive(false);
        let cd = "system/controlDict";

        // (a) writePrecision 17 on the decay fixture against the host reference.
        let d = decay_case("w2_17");
        edit_case(&d, cd, "writePrecision  6;", "writePrecision  17;");
        let (kr, er) = outer_reference(4, 1, 0.015, 0.00330453, 0.05);
        assert!((kr - 0.014378895767619925).abs() < 1e-12, "reference k {kr}");
        assert!((er - 0.0030429421311403411).abs() < 1e-12, "reference eps {er}");
        run_case(&d, &["-endTime", "0.2", "-deltaT", "0.05", "-outerIters", "1"])
            .unwrap_or_else(|e| panic!("(a) {e}"));
        for (name, want) in [("k", kr), ("epsilon", er)] {
            let got = internal(&d, "0.2", name);
            let worst = got.iter().map(|v| (v - want).abs() / want).fold(0.0, f64::max);
            println!("W2 (a) {name}: cell 0 {} against {want}, worst relative {worst:.3e}", got[0]);
            assert!(worst < 1e-9, "(a) {name}: worst relative {worst:.3e} against {want}");
        }
        let t = std::fs::read_to_string(d.join("0.2/T")).expect("(a) 0.2/T");
        assert!(
            t.contains("value           uniform 1173.1500000000001;"),
            "(a) 0.2/T's inlet is not written at 17 digits"
        );
        let body = t.split("internalField").nth(1).expect("(a) an internalField");
        let list = &body[body.find('(').expect("(a) a list")..body.find(')').expect("(a) a list end")];
        let most = list.lines().map(sig_digits).max().unwrap_or(0);
        println!("W2 (a) 0.2/T: the most significant digits in one internal value {most}");
        assert!(most >= 10, "(a) 0.2/T's internal values carry at most {most} digits");

        // (b) no writePrecision is 6, on the 8^3 plume, steady -iters 3.
        let mk = |tag: &str| {
            let c = scratch_dir(tag).join("case");
            write_case(&c, CaseKind::Plume, 8, 8, 8).expect("generate the plume case");
            c
        };
        let steady = ["-iters", "3"];
        let (c6, cn) = (mk("w2_6"), mk("w2_none"));
        edit_case(&cn, cd, "writePrecision  6;\n", "");
        run_case(&c6, &steady).unwrap_or_else(|e| panic!("(b) 6: {e}"));
        run_case(&cn, &steady).unwrap_or_else(|e| panic!("(b) none: {e}"));
        let w6 = written_state(&c6.join("1"));
        assert!(w6.iter().any(|(p, _)| p == "k"), "(b) the 6 run wrote no 1/k");
        assert!(written_state(&cn.join("1")) == w6, "(b) no writePrecision wrote other bytes than 6");

        // (c) the refusals end to end, then -permissive's today's bytes.
        let rows = [
            (
                "w2_wf",
                "writeFormat     ascii;",
                "writeFormat     binary;",
                "controlDict/writeFormat: \"binary\" is not supported by ofgpu; available: ascii\n  \
                 (run with -permissive to substitute ascii (the one format ofgpu-plume writes) and continue)",
            ),
            (
                "w2_wc",
                "writeCompression off;",
                "writeCompression on;",
                "controlDict/writeCompression: \"on\" is not supported by ofgpu; available: off\n  \
                 (run with -permissive to substitute an uncompressed file (the only kind ofgpu-plume \
                 writes) and continue)",
            ),
            (
                "w2_wp",
                "writePrecision  6;",
                "writePrecision  banana;",
                "controlDict/writePrecision: \"banana\" is not a whole number of at least 1\n  \
                 (run with -permissive to continue with the default)",
            ),
        ];
        for (tag, from, to, text) in rows {
            let c = mk(tag);
            edit_case(&c, cd, from, to);
            match run_case(&c, &steady) {
                Ok(()) => panic!("(c) {to} ran; it must be refused"),
                Err(e) => assert_eq!(e.to_string(), text, "(c) {to}"),
            }
            assert!(!c.join("1").exists(), "(c) {to}: the refused run wrote 1/");

            set_permissive(true);
            let r = run_case(&c, &steady);
            set_permissive(false);
            r.unwrap_or_else(|e| panic!("(c) -permissive {to}: {e}"));
            assert!(written_state(&c.join("1")) == w6, "(c) -permissive {to} wrote other bytes than 6");
        }
    }
}
