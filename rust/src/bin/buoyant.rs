// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! `ofgpu-buoyant` - the plume, driven by its own buoyancy.
//!
//! ```text
//! ofgpu-buoyant <caseDir> [options]
//!
//!   -iters N          outer iterations (default: from controlDict endTime)
//!   -fixedIters N     run every linear solver for exactly N sweeps and never
//!                     read a residual, so the time loop performs ZERO host
//!                     transfers of any kind
//!   -check N          test the convergence measure every N iterations
//!   -write NAME       time directory to write into (default: from controlDict)
//!   -noWrite          do not write fields; useful when timing
//!   -graph            capture ONE unit of work as a CUDA graph and replay it;
//!                     requires -fixedIters, -backend pbicgstab, and captured
//!                     solvers that run no symmetry check (no PCG, no DIC
//!                     preconditioner: use DILU)
//!   -noPotential      do not solve for the starting flux; start from
//!                     interpolate(U) & Sf instead
//!   -inletPatch NAME  patch the flow enters through (default: inlet)
//!   -outletPatch NAME patch it leaves through (default: outlet)
//!
//!   -nCorrectors N    PIMPLE outer correctors per unit of work (default 2)
//!   -backend NAME     auto | pbicgstab | fft | amgx | gamg (default auto,
//!                     which runs the selector and prints its table)
//!   -probe            print the mass-weighted mean T of the upper and the
//!                     lower third of the domain at every write - the
//!                     stratification a working buoyancy MUST produce
//!
//!   transient mode - additions. Without -endTime none of them is read and the
//!   driver runs SIMPLE to steady state instead:
//!
//!   -endTime T        physical end time in seconds
//!   -deltaT dt        time step in seconds (default: controlDict deltaT)
//!   -writeInterval W  write every W seconds of PHYSICAL time
//!   -outerIters N     passes of [SIMPLE x nCorrectors, k-epsilon, T] per step
//!                     (default 1 - see below)
//! ```
//!
//! # What this is, next to `ofgpu-plume`
//!
//! `ofgpu-plume` holds the velocity field FROZEN. It transports a temperature
//! on a flux somebody else computed, and however hot that temperature gets it
//! can never push the flow. The result is a picture of a plume with none of a
//! plume's physics in it: no updraught, no entrainment, no ceiling jet, and no
//! stratification - the hot gas goes wherever the frozen flux was already
//! going.
//!
//! This driver solves for the velocity. One unit of work is
//!
//! ```text
//! nCorrectors x SIMPLE      momentum predictor -> pressure -> flux correction
//! k-epsilon    correct      on the velocity SIMPLE just produced
//! T            correct      on the flux SIMPLE just made conservative
//! ```
//!
//! and the coupling that makes it a plume closes through the buoyancy: `T`
//! feeds `b = g*(TRef/T - 1)` in the momentum equation, the momentum equation
//! feeds `phi`, and `phi` carries `T`. See `BUOYANT.md` section 2 for why the
//! body force is the ideal-gas ratio and not a Boussinesq expansion - over
//! this case's 293 K to 1173 K, `dT/T` is 3.0 and Boussinesq is wrong by a
//! factor of three.
//!
//! Everything else - the flags, the write intervals, the timing block - is
//! `ofgpu-plume`'s, deliberately, so the two runs are directly comparable.
//!
//! # `-nCorrectors` and `-outerIters` are different knobs
//!
//! `-nCorrectors` is PIMPLE's OUTER corrector count (SPEC-LIT 14): how many
//! times the momentum-pressure system is re-linearised inside one time step,
//! with relaxation switched off on the last one so the step ends on the
//! unrelaxed equations. The pressure correctors *inside* each of those - PISO's
//! `nCorrectors`, where `H` is re-evaluated between solves - come from
//! `fvSolution`.
//!
//! It does **not** advance the velocity by `N` sub-steps. It used to:
//! `Simple::correct` refreshed `U^{n-1}` on entry, so `-nCorrectors 2` ran two
//! Euler sub-steps of `U` per step while `T` and `k`/`epsilon` ran one, and the
//! fields drifted apart in time with nothing in the output saying so. The
//! old-time level is now stored once per TIME STEP, by
//! `Simple::begin_time_step`, and `Simple::correct_outer` refreshes it only in
//! a steady run - where `1/dt` is zero and it is never read.
//!
//! `-outerIters` repeats the WHOLE unit - turbulence and temperature included.
//! It defaults to 1 here where `ofgpu-plume` defaults to 2, and the reason is
//! `store_old_time`: `KEpsilon::correct` and `ScalarTransport::correct` each
//! refresh their own old-time level on entry, so a second pass differences
//! against the first pass rather than against the start of the step and
//! advances `k`, `epsilon` and `T` by a second `dt`. With `-outerIters 1` a
//! step is exactly one Euler implicit step of every transported field, which
//! is what a transient plume needs.
//!
//! # Why the backend is chosen by measurement
//!
//! The pressure equation is the only one here where the linear solver matters
//! at all; `BUOYANT.md` section 5 says why, and
//! [`ofgpu::pressure::choose_pressure_backend`] is what acts on it. `-backend
//! auto` assembles the real pressure matrix, probes it for structural facts,
//! runs every applicable backend on it, checks each answer against a tight
//! PBiCGStab reference, and keeps the fastest that agreed. The whole table is
//! printed. `-backend NAME` skips the measurement and takes the named one -
//! and still refuses it if the probe says it cannot represent this system,
//! because applicability is a hard constraint and not a preference.
//!
//! `-backend gamg`, and `auto` when it picks GAMG, keeps the solver the case's
//! `solvers/p` names and replaces only its preconditioner with the GAMG cycle;
//! the line under the backend line says so (SPEC-LIT 141.8.2).
//!
//! GAMG and AMGX re-use their set-up from one solve to the next and print
//! what it cost at the end of the run. AMGX keeps its hierarchy structure
//! and re-sets up only the coarse operators (SPEC-LIT 141.21); the
//! environment variable `OFGPU_AMGX_REUSE=0` makes it rebuild the whole
//! hierarchy every solve instead, which is what that saving is measured
//! against.
//!
//! # A pressure with no fixedValue anywhere
//!
//! A case whose `p` has no Dirichlet patch is pinned at cell 0, and its
//! pressure equation then owns none of the boundary flux. When the velocity
//! conditions prescribe a net inflow or outflow (an inlet and no outlet,
//! R-B2) or leave a patch's flux to the momentum predictor (`U`
//! `zeroGradient` or `inletOutlet` there, R-B1), the difference is removed as
//! a uniform source in every cell and the run used to finish silently. Both
//! are refused by name at setup, before the coupled system is solved or
//! anything is written, from `ofgpu::simple::pinned_boundary`'s verdict
//! (SPEC-LIT §5.5); `-permissive` keeps today's run.
//!
//! Provenance: ORIGINAL driver code over LITERATURE numerics. The equations it
//! assembles live in the library modules it calls, each cited there and in
//! SPEC-LIT.md; this file is argument parsing, case loading, the coupled
//! outer-iteration order and the reporting loop, all of which are this
//! project's own (`PROVENANCE.md`, *GPU plumbing and tooling - original*,
//! `src/bin/*`). No GPL-licensed source was consulted.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ofgpu::field::{BcKind, GpuSurfaceScalarField, GpuVectorField};
use ofgpu::field_ops::{correct_boundary_conditions_vector, FieldKernels};
use ofgpu::field_setup::{
    compute_phi_from_u, harvest_scalar_field, harvest_surface_scalar_field,
    harvest_vector_field, les_nut_wall_faces, max_div_phi, setup_scalar_field,
    setup_scalar_field_with, setup_vector_field_with, update_inlet_outlet, BcInputs,
    NutRoughness, PrghInputs, WallFaces,
};
use ofgpu::io::case::{
    find_start_time, format_time_name, model_coeff, read_case_controls, CaseControls,
    LinearSolverKind, Preconditioner, PressureReference, SolverControls, TurbulenceControls,
};
use ofgpu::io::dict::FoamDict;
use ofgpu::io::fields::{
    read_scalar_field, read_vector_field, RawScalarField, RawVectorField,
};
use ofgpu::io::polymesh::{build_host_mesh, read_poly_mesh};
use ofgpu::io::case_rad::DriverEnclosure;
use ofgpu::models::{build_coupled, select_turbulence_model, CoupledTurbulence, RasModel, ThermalCtx};
use ofgpu::momentum::{BuoyancyCoeffs, BuoyancyForm, MomentumControls};
use ofgpu::monitor::{HalfColumn, Monitor, PressureForm, Program, Traction, View};
use ofgpu::potential_flow::{
    mean_inflow_speed, solve_potential_flow, PotentialFlowResult, PotentialFlowSpec,
};
use ofgpu::pressure::{
    choose_pressure_backend, AmgxBackend, FftBackend, GamgBackend, PbicgstabBackend,
    PressureBackend, SystemProbe,
};
use ofgpu::scalar_transport::{weighted_stats, ScalarTransport, ScalarTransportCoeffs};
use ofgpu::simple::{nan_propagating_max, PinnedBoundary, Simple, SimpleControls};
use ofgpu::progress::At;
use ofgpu::{Error, Gpu, GpuMesh, Graph, HostMesh, Label, Result, Scalar, Vec3};

#[path = "common/mod.rs"]
mod common;

use common::progress::Progress;
use common::{
    atoi, build_writers, device_banner, find_restart_field, from_restart_scalars,
    from_restart_vectors, g, mean, next_arg, parse_output_formats, restart_scalar, restart_shell,
    restart_surface, restart_vector, sci, CaseNumerics, OutputFormat,
};
use ofgpu::restart::{self, RestartData};

/// Units of work run the ordinary way before a graph is captured.
///
/// The first call of each kernel pays for module loading and the first solve
/// pays for the preconditioner setup; capturing either would bake a one-off
/// into a recording that is replayed thousands of times.
const GRAPH_WARMUP: i64 = 5;

/// SIMPLE iterations per unit of work when the command line does not say.
const DEFAULT_N_CORRECTORS: Label = 2;

/// Passes of the whole unit per time step when the command line does not say.
/// One, so a step is one Euler implicit step - see the module header.
const DEFAULT_OUTER_ITERS: Label = 1;

// ==========================================================================
//  Command line
// ==========================================================================

/// Which pressure backend the user asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackendPick {
    /// Probe, measure, and print the table. The default, because the crossover
    /// between a direct and an iterative Poisson solve depends on the mesh and
    /// the card and any hardcoded answer would be wrong somewhere.
    Auto,
    Pbicgstab,
    Fft,
    Amgx,
    /// The native GAMG backend (SPEC-LIT 141.8).
    Gamg,
}

impl BackendPick {
    fn from_name(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "pbicgstab" | "pbicg" => Ok(Self::Pbicgstab),
            "fft" | "cufft" => Ok(Self::Fft),
            "amgx" => Ok(Self::Amgx),
            "gamg" => Ok(Self::Gamg),
            other => Err(Error::Config(format!(
                "-backend takes auto|pbicgstab|fft|amgx|gamg, got \"{other}\""
            ))),
        }
    }
}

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
    n_correctors: Label,

    backend: BackendPick,
    probe_layers: bool,

    /// Start from `interpolate(U) & Sf` rather than solving for a conservative
    /// flux. The first pressure correction fixes either one; this only changes
    /// how much work it has to do.
    no_potential: bool,
    inlet_patch: String,
    outlet_patch: String,
    /// `-output foam|vtu|nvdb|vdb|usda`, comma list.
    output: Vec<OutputFormat>,
    /// `-restartWrite N` - write a `.mcr` checkpoint every N STEPS.
    restart_write: Option<u64>,
    /// `-restartFrom FILE` - load state from a checkpoint, skipping the
    /// potential-flow / interpolated-flux starting-phi fallback.
    restart_from: Option<PathBuf>,
    /// `-monitor FILE` - SPEC-LIT §166.1's three blocks.
    monitor: Option<PathBuf>,
}

fn usage() {
    eprintln!(
        "usage: ofgpu-buoyant <caseDir> [-iters N] [-fixedIters N] [-check N] \
         [-write NAME] [-noWrite] [-graph]\n       \
         [-endTime T] [-deltaT dt] [-writeInterval W] [-outerIters N] \
         [-nCorrectors N]\n       \
         [-backend auto|pbicgstab|fft|amgx|gamg] [-probe]\n       \
         [-noPotential] [-inletPatch NAME] [-outletPatch NAME]\n       \
         [-output LIST] [-restartWrite N] [-restartFrom FILE]
                [-monitor FILE] [-permissive]"
    );
}

/// A physical time from the command line.
///
/// Deliberately stricter than [`atoi`], which every other flag uses: `-deltaT
/// 0.001` read by an integer parser is zero, and a zero timestep does not fail.
/// It makes `1/dt` infinite and fills every matrix with NaNs several hundred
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
        n_correctors: DEFAULT_N_CORRECTORS,
        backend: BackendPick::Auto,
        probe_layers: false,
        no_potential: false,
        inlet_patch: "inlet".to_string(),
        outlet_patch: "outlet".to_string(),
        output: vec![OutputFormat::Foam],
        restart_write: None,
        restart_from: None,
        monitor: None,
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
            "-nCorrectors" => o.n_correctors = atoi(&next_arg(args, &mut i)?) as Label,
            "-backend" => o.backend = BackendPick::from_name(&next_arg(args, &mut i)?)?,
            "-probe" => o.probe_layers = true,
            "-noPotential" => o.no_potential = true,
            "-inletPatch" => o.inlet_patch = next_arg(args, &mut i)?,
            "-outletPatch" => o.outlet_patch = next_arg(args, &mut i)?,
            "-output" => o.output = parse_output_formats(&next_arg(args, &mut i)?)?,
            "-restartWrite" => {
                let n = atoi(&next_arg(args, &mut i)?);
                if n <= 0 {
                    return Err(Error::Config("-restartWrite needs a positive step count".into()));
                }
                o.restart_write = Some(n as u64);
            }
            "-restartFrom" => o.restart_from = Some(PathBuf::from(next_arg(args, &mut i)?)),
            "-monitor" => o.monitor = Some(PathBuf::from(next_arg(args, &mut i)?)),
            other => {
                usage();
                return Err(Error::Config(format!("unknown option {other}")));
            }
        }
        i += 1;
    }

    // Caught here rather than left to the driver: a capture containing a
    // read-back fails somewhere inside cudarc with a message about stream
    // capture state, which tells the user nothing about what they typed.
    if o.graph && o.fixed_iters <= 0 {
        usage();
        return Err(Error::Config(
            "-graph needs -fixedIters N: a CUDA graph cannot capture the adaptive \
             solver's convergence read-back, and -fixedIters is what removes it"
                .to_string(),
        ));
    }

    // The cuFFT backend reads the assembled matrix back to the HOST on every
    // solve in order to re-derive the operator it is inverting - see
    // `pressure/fft.rs` - and AMGX may do the same. Neither is capturable, and
    // `auto` cannot promise which one it will pick.
    if o.graph && o.backend != BackendPick::Pbicgstab {
        usage();
        return Err(Error::Config(
            "-graph needs -backend pbicgstab: the other backends read the matrix \
             back to the host inside solve(), which a stream capture forbids"
                .to_string(),
        ));
    }

    for (flag, v) in [("-outerIters", o.outer_iters), ("-nCorrectors", o.n_correctors)] {
        if v < 1 {
            usage();
            return Err(Error::Config(format!("{flag} must be at least 1, got {v}")));
        }
    }

    // A non-positive end time is the sentinel for "steady", so a user who
    // typed one meaning something else is told rather than silently handed a
    // steady run.
    let given = |flag: &str| args.iter().any(|a| a == flag);

    for (flag, v) in [
        ("-endTime", o.end_time),
        ("-deltaT", o.delta_t),
        ("-writeInterval", o.write_interval),
    ] {
        if v <= 0.0 && given(flag) {
            usage();
            return Err(Error::Config(format!("{flag} must be positive, got {v}")));
        }
    }

    if o.end_time <= 0.0 && (given("-deltaT") || given("-writeInterval")) {
        eprintln!(
            "[ofgpu-buoyant] -deltaT and -writeInterval do nothing without -endTime; \
             this run is steady"
        );
    }

    Ok(o)
}

// ==========================================================================
//  Case controls the SIMPLE loop needs and `read_case_controls` does not read
// ==========================================================================

/// `fvSolution`'s `solvers/U`, `solvers/p`, `relaxationFactors` and
/// `SIMPLE/nNonOrthogonalCorrectors`, folded into the momentum and pressure
/// controls.
///
/// [`read_case_controls`] stops at the turbulence equations, because until now
/// nothing in this crate solved for `U` or `p`. Rather than widen that
/// function - every other driver would then carry settings it never uses -
/// the two extra sub-dictionaries are read here, the same way `ofgpu-plume`
/// reads `solvers/T`.
///
/// The defaults are `BUOYANT.md` section 3's: `U` 0.7, `p` 0.3.
fn read_simple_controls(case_dir: &Path, cc: &CaseControls) -> Result<SimpleControls> {
    // `div(phi,U)`, by its own name. This line used to read `cc.turb.div_scheme`
    // - the TURBULENCE equation's entry - so a case saying
    // `div(phi,U) Gauss linearUpwind; div(phi,k) bounded Gauss upwind;`
    // discretised its momentum equation first-order and said nothing.
    let u_conv = cc.schemes.div("div(phi,U)")?;

    let mut sc = SimpleControls {
        momentum: MomentumControls {
            nu: cc.nu,
            div_scheme: u_conv.scheme,
            bounded_convection: u_conv.bounded,
            grad_scheme: cc.schemes.grad("grad(U)")?,
            sn_grad: ofgpu::io::case::resolve_sn_grad(&cc.schemes, "default")?,
            n_non_orth_correctors: cc.turb.n_non_orth_correctors,
            // The scheme, not just the boolean: SPEC-LIT 13.4.
            ddt: cc.turb.ddt,
            lts: cc.lts,
            steady: cc.turb.steady,
            delta_t: cc.turb.delta_t,
            // SPEC-LIT 38.7: `constant/physicalProperties`' `viscosityModel`,
            // already resolved - and, if unrecognised, already refused - by
            // `read_case_controls`. Newtonian unless the case names a
            // closure, and Newtonian launches no rheology kernel at all.
            // Left out of this struct, `viscosityModel` would be a setting
            // the reader parses and the solver drops: instance 3 again.
            rheology: cc.rheology,
            ..MomentumControls::default()
        },
        n_non_orth_correctors: cc.turb.n_non_orth_correctors,
        // SPEC-LIT 14. `read_case_controls` has already read whichever of
        // SIMPLE/PISO/PIMPLE the case wrote; every one of these entries used
        // to be parsed and dropped.
        n_correctors: cc.algorithm.n_correctors,
        n_outer_correctors: cc.algorithm.n_outer_correctors,
        momentum_predictor: cc.algorithm.momentum_predictor,
        ..SimpleControls::default()
    };

    // SPEC-LIT 5.3. `consistent yes;` selects SIMPLEC, whose `rAtU` keeps the
    // neighbour corrections plain SIMPLE drops. The code has had SIMPLEC in it
    // all along and nothing ever set this flag, so a case asking for it got
    // SIMPLE with whatever alpha_p it had written for SIMPLEC - which for the
    // usual `alpha_p 1` is a divergent run.
    sc.momentum.simplec = cc.algorithm.consistent;

    let p = case_dir.join("system").join("fvSolution");
    if !p.exists() {
        return Ok(sc);
    }
    let d = FoamDict::read(&p)?;

    read_solver(&mut sc.momentum.u_solver, &d, "U")?;
    read_solver(&mut sc.p_solver, &d, "p")?;

    sc.momentum.u_relax = d.scalar("relaxationFactors/equations/U", sc.momentum.u_relax);
    // p is relaxed as a FIELD, not as an equation (Patankar 1980 6.7) - the relaxation is
    // applied to the solution, not folded into the matrix - so that is where
    // the entry lives. The equations spelling is accepted too, because cases
    // in the wild carry it.
    sc.p_relax = d.scalar(
        "relaxationFactors/fields/p",
        d.scalar("relaxationFactors/equations/p", sc.p_relax),
    );

    // A corrector COUNT for both the pressure and the momentum equation. It
    // used to be a count for the pressure equation AND the on/off switch for
    // the momentum equation's non-orthogonal correction, so writing 0 - normal
    // on an orthogonal mesh - disabled the correction rather than asking for
    // one pass of it. Whether it is applied is `snGradSchemes`.
    //
    // Read through `AlgorithmControls` so `PIMPLE { nNonOrthogonalCorrectors
    // 2; }` counts as much as the `SIMPLE` spelling of it.
    let algo = ofgpu::io::case::AlgorithmControls::read(&d);
    sc.n_non_orth_correctors = algo.n_non_orth_correctors;
    sc.momentum.n_non_orth_correctors = algo.n_non_orth_correctors;
    sc.n_correctors = algo.n_correctors;
    sc.n_outer_correctors = algo.n_outer_correctors;
    sc.momentum_predictor = algo.momentum_predictor;
    sc.momentum.simplec = algo.consistent;

    // Not validated here: `SimpleControls::validate` is private and
    // `Simple::new` runs it before anything is allocated, so a relaxation
    // factor outside (0, 1] is still refused - just a few lines later, with a
    // message that names the same entry.
    Ok(sc)
}

/// One `solvers/<var>` sub-dictionary into a [`SolverControls`].
///
/// Delegates to the crate's own reader rather than repeating it: this file
/// used to carry a copy that read `preconditioner` and ignored `solver`, which
/// is exactly the silent discard SPEC-LIT 13.4 is about.
fn read_solver(sc: &mut SolverControls, d: &FoamDict, var: &str) -> Result<()> {
    ofgpu::io::case::read_solver_controls(sc, d, var)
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
/// SPEC-LIT §13.4.1(a). `div(phi,T)` has been read by its own name since
/// instance 3 was fixed - `read_simple_controls`'s comment is the record of
/// it - but `grad(T)` was not: the deferred correction of a `div(phi,T)
/// Gauss linearUpwind grad(T)` entry, and the limiter of a TVD one, both read
/// `ctrl.grad_scheme`, which was still `gradSchemes/default`. A case writing
/// `gradSchemes { default Gauss linear; grad(T) cellLimited Gauss linear 1; }`
/// got the unlimited gradient in its energy equation and was not told.
fn read_t_controls(
    num: &CaseNumerics<'_>,
    base: &TurbulenceControls,
) -> Result<TurbulenceControls> {
    let t_div = num.div("div(phi,T)")?;

    let mut t = *base;
    t.k_solver = num.solver("T", base.k_solver)?;
    t.k_relax = num.relax("T", base.k_relax)?;
    t.grad_scheme = num.grad("grad(T)")?;
    t.sn_grad = num.sn_grad("laplacian(alphaEff,T)")?;
    // The struct must not disagree with the equation it is used for: these
    // two are what `ScalarTransport::new` seeds `conv` from, before `run`
    // calls `set_convection` with the same entry.
    t.div_scheme = t_div.scheme;
    t.bounded_convection = t_div.bounded;

    Ok(t)
}

/// `fvSolution`'s `solvers/Phi`, for the one-off potential-flow seed.
///
/// Its own entry rather than a borrowed one: the Laplace matrix is symmetric
/// and much stiffer than any transport equation, so the turbulence solver's
/// `relTol 0.01` would stop it long before the flux was conservative, which is
/// the only thing this solve is for.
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
    read_solver(&mut sc, &FoamDict::read(&p)?, "Phi")?;
    Ok(sc)
}

/// Every linear solver switched into the transfer-free mode.
fn make_fixed(sc: &mut SolverControls, sweeps: Label) {
    sc.fixed_iters = true;
    sc.max_iter = sweeps;
    sc.report_residuals = false;
}

/// R-G1 (T20-BUO-01a, SPEC-LIT 113.2): `-graph` refused, before any field is
/// set up or any step runs, when a solve the captured unit runs would read
/// back to the host - which, inside the capture, fails with §81.3's generic
/// `Gpu::download` text after the warm-up has already written.
///
/// `entries` are the captured solves by their `solvers/` entry, in the order
/// the unit runs them. Each is checked solver first, then preconditioner,
/// and the first hit is refused: `PCG` and `DIC` run the per-solve symmetry
/// check (SPEC-LIT 8.2, 21), and on `p` - the one entry a hierarchy is
/// served on (`PbicgstabBackend`, SPEC-LIT 141.7) - `GAMG` re-reads the
/// matrix on the host every solve. GAMG on another entry is refused per
/// launch by `solve_gamg`, so it is not this check's business.
fn refuse_graph_symmetry(entries: &[(&str, &SolverControls)]) -> Result<()> {
    for &(e, sc) in entries {
        let gamg = e == "p";
        let why = if sc.solver == LinearSolverKind::PCG {
            format!("-graph: solvers/{e}/solver PCG checks that the matrix is symmetric before every solve with a device-to-host copy (SPEC-LIT 8.2), and a CUDA graph cannot record it (SPEC-LIT 81.3, 113.2). Alternative: solvers/{e}/solver PBiCGStab, or run without -graph.")
        } else if gamg && sc.solver == LinearSolverKind::Gamg {
            format!("-graph: solvers/{e}/solver GAMG builds its hierarchy from a host copy of the pressure matrix on every solve (SPEC-LIT 141.7), and a CUDA graph cannot record it (SPEC-LIT 81.3, 113.2). Alternative: solvers/{e}/solver PBiCGStab with preconditioner DILU, or run without -graph.")
        } else if sc.precon == Preconditioner::Dic {
            format!("-graph: solvers/{e}/preconditioner DIC checks that the matrix is symmetric before every solve with a device-to-host copy (SPEC-LIT 21), and a CUDA graph cannot record it (SPEC-LIT 81.3, 113.2). Alternative: solvers/{e}/preconditioner DILU, the asymmetric form of the same factorisation, which runs no check, or run without -graph.")
        } else if sc.precon == Preconditioner::CartesianMg {
            format!("-graph: solvers/{e}/preconditioner cartesianMG checks that the matrix is symmetric before every solve with a device-to-host copy (SPEC-LIT 141.13), and a CUDA graph cannot record it (SPEC-LIT 81.3, 113.2). Alternative: solvers/{e}/preconditioner DILU, or run without -graph.")
        } else if gamg && sc.precon == Preconditioner::Gamg {
            format!("-graph: solvers/{e}/preconditioner GAMG builds its hierarchy from a host copy of the pressure matrix on every solve (SPEC-LIT 141.7), and a CUDA graph cannot record it (SPEC-LIT 81.3, 113.2). Alternative: solvers/{e}/preconditioner DILU, or run without -graph.")
        } else {
            continue;
        };
        return Err(Error::Config(why));
    }
    Ok(())
}

/// SPEC-LIT §5.5 (T20-BUO-02, R-B1/R-B2): `None` when the pressure is not pinned. Ok for Balanced and Adaptive;
/// Open -> R-B1, Unbalanced -> R-B2, Drawn -> R-B3, through `unsupported_note` (`-permissive` keeps today's run).
fn refuse_unposed_pinned_boundary(b: Option<&PinnedBoundary>) -> Result<()> {
    let Some(b) = b else {
        return Ok(());
    };
    let Some(value) = b.value() else {
        return Ok(());
    };
    let note = match b {
        PinnedBoundary::Open { patch, .. } => format!(
            "no patch of this mesh fixes the pressure, so the pressure equation fixes only its gradients and \
             removes the mean of its source: the flux through {patch} is whatever the momentum predictor makes \
             it, nothing balances it against the rest of the boundary, and the difference appears or vanishes \
             as a uniform source in every cell (SPEC-LIT §5.5); give {patch} a fixedValue pressure (an outlet), \
             or a velocity condition that fixes or closes its flux (fixedValue, flowRateInletVelocity, a wall, \
             slip)"
        ),
        PinnedBoundary::Drawn { .. } => ofgpu::simple::PINNED_DRAWN_NOTE.to_string(),
        _ => "no patch of this mesh fixes the pressure, so the volume the velocity conditions put in cannot \
              leave (or the volume they take out cannot be replaced): continuity has no solution, and the \
              pressure equation removes the imbalance every iteration as a uniform sink (or source) in every \
              cell (SPEC-LIT §5.5); give the pressure a fixedValue patch, or balance the prescribed inflow and \
              outflow"
            .to_string(),
    };
    ofgpu::io::contract::unsupported_note(
        "patches (no pressure boundary)",
        &value,
        &["a fixedValue pressure patch (an outlet)"],
        &note,
        "the run as before (the boundary imbalance removed as a uniform source every iteration)",
        (),
    )
}

/// The names one `residualControl` key stands for: itself, or each
/// alternative of OpenFOAM's quoted `"(a|b|c)"` - the rule
/// `ResidualControl::all_satisfied` matches by (`io::case`'s
/// `alternation_matches`).
fn residual_key_names(key: &str) -> Vec<&str> {
    let p = key.trim_matches('"');
    match p.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        Some(inner) => inner.split('|').collect(),
        None => vec![p],
    }
}

/// R-RC1/R-RC2 (T20-BUO-01b DB3, SPEC-LIT 13.4, 14): every `residualControl`
/// key must name a field this run TESTS - `tested`, the names the steady
/// run-level test reports, or in a transient run the PIMPLE correctors' `U`,
/// `Ux`, `Uy`, `Uz` and `p`. A key with a name the run solves (`solved`) but
/// does not test is R-RC2; else a key with no tested name is R-RC1; an
/// alternative naming a field the run does not solve at all is inert, as
/// OpenFOAM's regular expression would be.
///
/// `Ok(true)` when every key is tested under its own name. `Ok(false)` when a
/// key was refused and `-permissive` keeps it: the caller then runs today's
/// matching ([`Residuals::legacy_by_field`], the control unchanged in both the
/// run and `Simple`), so the old run is kept bitwise (DRIVER NOTE).
fn checked_residual_control(
    rc: &ofgpu::io::case::ResidualControl,
    transient: bool,
    tested: &[&str],
    solved: &[&str],
) -> Result<bool> {
    let fallback = if transient {
        "the matching every run before took (the PIMPLE outer correctors test the entry against U, Ux, Uy, Uz and p, and nothing else tests it)"
    } else {
        "the matching every run before took (the run level tests the entry against U, p, k, epsilon or omega, and T, where k and epsilon carry SpalartAllmaras's nu~ residual or a laminar run's zeros, and the PIMPLE outer correctors against U, Ux, Uy, Uz and p)"
    };
    let mut honoured = true;
    for (key, tol) in rc.iter() {
        let names = residual_key_names(key);
        let untested = names.iter().find(|n| solved.contains(n) && !tested.contains(n));
        let note = match untested {
            Some(n) if transient => format!("in a transient run ofgpu-buoyant tests residualControl inside the PIMPLE outer correctors, which report U, Ux, Uy, Uz and p, so \"{n}\" would never be tested (SPEC-LIT 14)"),
            Some(n) => format!("a steady ofgpu-buoyant run solves \"{n}\" but reports no residual for it, so it would never be tested; it tests {} (SPEC-LIT 13.4, 14)", tested.join(", ")),
            None if !names.iter().any(|n| tested.contains(n)) => format!("\"{key}\" names no field this ofgpu-buoyant run tests; it tests {} (SPEC-LIT 13.4, 14)", tested.join(", ")),
            None => continue,
        };
        ofgpu::io::contract::unsupported_note("residualControl", &format!("{key} {tol:e}"), &[], &note, fallback, ())?;
        honoured = false;
    }
    Ok(honoured)
}

/// The names a run TESTS (T20-BUO-01b DB1): a transient run the PIMPLE
/// correctors' `U`, `Ux`, `Uy`, `Uz` and `p`; a steady one every name
/// [`Residuals::by_field`] reports.
fn tested_residual_names(transient: bool, m: ModelResiduals) -> Vec<&'static str> {
    if transient {
        return vec!["U", "Ux", "Uy", "Uz", "p"];
    }
    Residuals::default().by_field(m).into_iter().map(|(n, _)| n).collect()
}

/// The names a run SOLVES (T20-BUO-01b DB3): `U` and its components, `p`,
/// `T`, and every field the model transports (SPEC-LIT 58.1).
fn solved_residual_names(sel: &ofgpu::models::TurbulenceSelection) -> Vec<&'static str> {
    let mut v = vec!["U", "Ux", "Uy", "Uz", "p", "T"];
    v.extend_from_slice(sel.transported_fields());
    v
}

// ==========================================================================
//  The starting flux
// ==========================================================================

/// Where the STARTING `phi` came from.
///
/// Unlike `ofgpu-plume`, where the flux is the whole physics and is frozen for
/// the run, here it is only an initial condition: the first pressure
/// correction replaces it with one built off the pressure operator, and from
/// then on `phi` is conservative to the pressure solver's tolerance whatever
/// it started as. It is still worth starting from something sensible, because
/// the very first momentum convection term is assembled on it.
enum FluxSource {
    File,
    Potential(PotentialFlowResult),
    Interpolated,
}

/// Establish the starting `phi`, and with it the `U` that goes with it.
///
/// In order of preference:
///
/// 1. a `phi` in the time directory - it came out of a solver that satisfied
///    discrete continuity, and nothing here improves on that;
/// 2. `interpolate(U) & Sf`, whenever the `U` on disk is already moving. That
///    is a RESTART, and the developed field describes the flow far better than
///    any potential flow does; it is not conservative, and it does not have to
///    be, because the first pressure correction projects it onto the flux the
///    pressure operator implies;
/// 3. potential flow, for a cold start from rest. `interpolate(0) & Sf` is
///    zero everywhere, which would leave the first momentum equation with no
///    convection at all and the inlet injecting mass into a domain with no
///    path out of it.
///
/// Case 3 overwrites `u`'s internal field, and that is the point: the velocity
/// has to be the one the flux implies. Case 2 must NOT, which is why the two
/// are distinguished at all - handing a restarted run a potential-flow
/// velocity would throw away the solution it was restarted from.
///
/// Takes free-standing fields rather than the ones inside [`Simple`] because
/// [`solve_potential_flow`] needs `phi` and `U` mutably at the same time and
/// `Simple` cannot hand out two mutable borrows of itself. They are copied in
/// afterwards; it is setup, and it happens once.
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
    u_at_rest: bool,
) -> Result<FluxSource> {
    let path = t_dir.join("phi");

    if path.exists() {
        load_phi(gpu, phi, hm, &path)?;
        return Ok(FluxSource::File);
    }

    if u_at_rest && !o.no_potential {
        if let Some(r) = potential_flux(gpu, phi, u, hm, mesh, o, ctrl)? {
            return Ok(FluxSource::Potential(r));
        }
    }

    compute_phi_from_u(gpu, phi, u, hm)?;
    println!(
        "phi started from interpolate(U) & Sf{} - not conservative, and the first \
         pressure correction is what fixes that",
        if u_at_rest { "" } else { ", because the U on disk is already moving" }
    );
    Ok(FluxSource::Interpolated)
}

/// Solve for the flux, or explain why this case cannot be solved for and
/// return `None`.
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
            println!("no patch named \"{name}\", so the starting flux cannot be solved for");
            println!("  pass -inletPatch/-outletPatch to name the openings, or -noPotential");
            return Ok(None);
        }
    }

    let u_in = mean_inflow_speed(&gpu.download(&u.bf)?, hm, &o.inlet_patch)?;

    if !u_in.is_finite() || u_in <= 0.0 {
        println!(
            "the {} patch carries no inflow (mean normal velocity {}), so there is \
             nothing for potential flow to distribute",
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

/// The start-up log line for whichever flux the run started from.
fn report_flux(source: &FluxSource) {
    if let FluxSource::Potential(r) = source {
        println!(
            "phi seeded from potential flow: laplacian(Phi) = 0 in {} iterations, residual {}",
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

// ==========================================================================
//  The stratification probe
// ==========================================================================

/// What `-probe` measures: the mean temperature of the top and the bottom
/// third of the domain.
#[derive(Debug, Clone, Copy)]
struct Layers {
    upper: Scalar,
    lower: Scalar,
    /// Height of the two cut planes, in metres along the up direction.
    lower_top: Scalar,
    upper_bottom: Scalar,
}

impl Layers {
    /// The number the case is judged on. Positive means the hot gas went up.
    fn contrast(&self) -> Scalar {
        self.upper - self.lower
    }
}

/// Mass-weighted mean `T` in the upper and lower thirds of the domain.
///
/// "Up" is `-g` normalised rather than `+z`, so the probe still means
/// something on a case whose gravity is not axis-aligned; on the plume case it
/// is exactly `+z`.
///
/// The weight is `V*rho/rho_ref = V*TRef/T`, the SAME density ratio the
/// buoyancy term uses, so this really is a mass-weighted mean rather than a
/// volume-weighted one wearing the name. It matters here: hot cells hold less
/// mass, so volume weighting would overstate the upper third by several kelvin
/// on a developed plume and flatter the very result being tested.
///
/// Cell centres decide which third a cell is in, so a cell straddling a cut
/// plane belongs to one third only and the two never double-count. `T` is
/// clamped at 1 K in the weight for the same reason `BuoyancyCoeffs` clamps
/// it: a corrupted zero must not make one cell weigh infinity.
fn stratification(t: &[Scalar], hm: &HostMesh, up: Vec3, t_ref: Scalar) -> Result<Layers> {
    if t.len() != hm.n_cells || hm.c.len() != hm.n_cells || hm.v.len() != hm.n_cells {
        return Err(Error::Config(format!(
            "stratification: {} temperatures, {} centres and {} volumes for {} cells",
            t.len(),
            hm.c.len(),
            hm.v.len(),
            hm.n_cells
        )));
    }
    if hm.n_cells == 0 {
        return Err(Error::Config("stratification: empty mesh".to_string()));
    }

    let h: Vec<Scalar> = hm.c.iter().map(|c| c.dot(up)).collect();
    let mut lo = h[0];
    let mut hi = h[0];
    for v in &h {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }

    let third = (hi - lo) / 3.0;
    let lower_top = lo + third;
    let upper_bottom = hi - third;

    // (weighted sum, weight) for the lower and the upper third.
    let mut acc = [(0.0 as Scalar, 0.0 as Scalar); 2];

    for c in 0..hm.n_cells {
        // Two independent tests rather than an if/else chain. With a real
        // extent `lower_top < upper_bottom` and a cell can satisfy at most one
        // of them, so nothing is double-counted; with NO extent along `up` -
        // a 2-D case whose one cell layer is perpendicular to gravity - both
        // are satisfied by every cell, both thirds are the whole domain, and
        // the contrast comes out exactly zero. That is the honest answer for a
        // mesh in which stratification cannot be measured, and it is much
        // better than an error that would abort an otherwise valid run.
        let w = hm.v[c] * t_ref / t[c].max(1.0);

        if h[c] <= lower_top {
            acc[0].0 += w * t[c];
            acc[0].1 += w;
        }
        if h[c] >= upper_bottom {
            acc[1].0 += w * t[c];
            acc[1].1 += w;
        }
    }

    let mean = |(sum, w): (Scalar, Scalar)| if w > 0.0 { sum / w } else { Scalar::NAN };

    Ok(Layers {
        lower: mean(acc[0]),
        upper: mean(acc[1]),
        lower_top,
        upper_bottom,
    })
}

/// The probe line, at a write.
///
/// A negative contrast DURING the run is marked but not shouted about: the
/// plume needs roughly `H/w` seconds to reach the ceiling - about a second and
/// a half on this case - and until it does the upper third is honestly still
/// ambient. Shouting at every early write would train a reader to ignore the
/// one place it matters, which is [`print_verdict`].
fn print_layers(l: &Layers, up: Vec3) {
    println!(
        "    T upper third {} K   lower third {} K   contrast {} K   \
         (cut at {} and {} m along ({}, {}, {})){}",
        g(f64::from(l.upper)),
        g(f64::from(l.lower)),
        g(f64::from(l.contrast())),
        g(f64::from(l.lower_top)),
        g(f64::from(l.upper_bottom)),
        g(f64::from(up.x)),
        g(f64::from(up.y)),
        g(f64::from(up.z)),
        if l.contrast() > 0.0 { "" } else { "   <- upper third NOT hotter yet" }
    );
}

/// The closing statement on whether this run was a plume at all.
///
/// Loud on purpose when the answer is no. A buoyant run that produces a
/// beautiful field with no stratification in it is the exact failure this
/// driver exists to catch, and a reader skimming a log will not notice a quiet
/// number.
///
/// As lines (no trailing newline). Positive contrast: one line that states
/// only what `-probe` measured (T20-BUO-02 ADDENDUM 1); otherwise the loud
/// block, unchanged.
fn verdict_lines(l: &Layers) -> Vec<String> {
    if l.contrast() > 0.0 {
        return vec![format!(
            "  the upper third is {} K hotter than the lower third ({} K against {} K).",
            g(f64::from(l.contrast())),
            g(f64::from(l.upper)),
            g(f64::from(l.lower))
        )];
    }

    let rule = "!".repeat(74);
    vec![
        rule.clone(),
        format!(
            "!!  BUOYANCY IS NOT WORKING. The upper third is {} K, the lower third {} K:",
            g(f64::from(l.upper)),
            g(f64::from(l.lower))
        ),
        "!!  the hot gas has not risen, so nothing in this run is a plume.".to_string(),
        "!!  Check the sign of constant/g, TRef in physicalProperties, that the T".to_string(),
        "!!  field really is hotter at the inlet than the ambient - and that the".to_string(),
        "!!  run was long enough for the plume to cross the room in the first place.".to_string(),
        rule,
    ]
}

fn print_verdict(l: &Layers) {
    for line in verdict_lines(l) {
        println!("{line}");
    }
}

// ==========================================================================
//  Writing a time directory
// ==========================================================================

/// Where results go, and the input fields whose boundary *type* strings every
/// written directory has to carry.
///
/// Bundled because a transient run writes many directories and every one of
/// them must be seeded from the same originals: `harvest_scalar_field` only
/// invents a type where none is set, so a directory written without the seeds
/// comes out `calculated` everywhere and cannot start another run.
struct FieldWriter<'a> {
    case_dir: &'a Path,
    raw_u: &'a RawVectorField,
    raw_p: &'a RawScalarField,
    /// Boundary-type seeds for the turbulence model's OWN fields, keyed by
    /// name - "k" and whichever of "epsilon"/"omega" the selected model
    /// carries (SPEC-LIT §30.2: the field set differs by model, so this
    /// cannot be two named slots any more). Empty for a laminar run, which
    /// has none.
    raw_turb: &'a [(&'static str, RawScalarField)],
    raw_t: &'a RawScalarField,
    output: &'a [OutputFormat],
    /// `WriteCtx.cart` of every write: `cartesian::detect` as a
    /// `CartesianInfo`, `None` off a uniform Cartesian box.
    cart: Option<ofgpu::io::CartesianInfo>,
    /// What the volume writers sample onto off a uniform box (SPEC-LIT
    /// 117.12), laid once before the loop; `None` when no `vdb`/`nvdb` is
    /// written.
    volume: Option<&'a ofgpu::io::VolumeTarget>,
}

/// The dimensions SPEC-LIT's own field list gives each turbulence quantity -
/// the one place this driver has to know that `epsilon` and `omega` are not
/// interchangeable even in their units, let alone their equation.
fn turb_field_dimensions(name: &str) -> &'static str {
    match name {
        "k" => "[0 2 -2 0 0 0 0]",
        "epsilon" => "[0 2 -3 0 0 0 0]",
        "omega" => "[0 0 -1 0 0 0 0]",
        // SPEC-LIT §89.1/§91.1: the intermittency and the transported
        // Re_theta_t are dimensionless (T20-TRB-02a).
        "gamma" | "ReThetat" => "[0 0 0 0 0 0 0]",
        // "nut", "nuTilda" and anything else this batch's models do not name.
        _ => "[0 2 -1 0 0 0 0]",
    }
}

impl FieldWriter<'_> {
    /// The boundary-type seed for `name` - `self.raw_turb`'s own entry when
    /// it has one (`k`, `epsilon`/`omega`), and an invented default for
    /// `nut` exactly as before: `nut` has no case-file counterpart with types
    /// to inherit, only `0/nut` if the case wrote one, and that file's types
    /// were already folded into the wall-function selection at set-up, not
    /// carried here.
    fn seed_for(&self, name: &str) -> RawScalarField {
        self.raw_turb
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, r)| seed_types(r))
            .unwrap_or_default()
    }

    #[allow(clippy::too_many_arguments)]
    fn write(
        &self,
        gpu: &Gpu,
        name: &str,
        step: usize,
        time: Scalar,
        s: &Simple<'_>,
        turb: &dyn CoupledTurbulence,
        heat: &ScalarTransport<'_>,
        hm: &HostMesh,
        monitor: Option<&Monitor>,
    ) -> Result<PathBuf> {
        let out_dir = self.case_dir.join(name);

        let mut out_u = seed_vector_types(self.raw_u);
        let mut out_p = seed_types(self.raw_p);
        let mut out_t = seed_types(self.raw_t);
        // `phi` has no input file to inherit boundary types from - it is the
        // pressure equation's output, not the case's input - so the harvest
        // invents them.
        let mut out_phi = RawScalarField::default();

        harvest_vector_field(gpu, &mut out_u, s.u(), hm)?;
        harvest_scalar_field(gpu, &mut out_p, s.p(), hm)?;
        harvest_scalar_field(gpu, &mut out_t, heat.field(), hm)?;
        harvest_surface_scalar_field(gpu, &mut out_phi, s.phi(), hm)?;

        // The turbulence model's own fields - `k`/`epsilon` for k-epsilon,
        // `k`/`omega` for k-omega and SST, `nut` alone for laminar - named
        // and dimensioned generically through SPEC-LIT §30.2's
        // `CoupledTurbulence::output_fields` rather than by a `model.k()`/
        // `model.epsilon()` this driver used to have to know by name.
        let mut out_turb: Vec<(&'static str, RawScalarField)> = Vec::new();
        for (fname, field) in turb.output_fields() {
            let mut out = self.seed_for(fname);
            harvest_scalar_field(gpu, &mut out, field, hm)?;
            out.dimensions = turb_field_dimensions(fname).to_string();
            out_turb.push((fname, out));
        }

        out_u.dimensions = "[0 1 -1 0 0 0 0]".to_string();
        // Kinematic pressure: p/rho, which is what an incompressible momentum
        // equation carries and what `simple.rs` solves for.
        out_p.dimensions = "[0 2 -2 0 0 0 0]".to_string();
        out_t.dimensions = if self.raw_t.dimensions.is_empty() {
            "[0 0 0 1 0 0 0]".to_string()
        } else {
            self.raw_t.dimensions.clone()
        };

        // One seam call per requested format, replacing what used to be six
        // scattered `fields::write_*` sites - see `ofgpu::io::writer`.
        let mut foam_fields: Vec<ofgpu::io::FoamField> = vec![
            ofgpu::io::FoamField::vector("U", &out_u),
            ofgpu::io::FoamField::scalar("p", &out_p),
        ];
        for (fname, out) in &out_turb {
            foam_fields.push(ofgpu::io::FoamField::scalar(fname, out));
        }
        foam_fields.push(ofgpu::io::FoamField::scalar("T", &out_t));
        // The conservative flux, so a restart from this directory begins
        // on the flux the pressure equation produced rather than on
        // `interpolate(U)·Sf` - SPEC-LIT §5.1 and the restart check of §22.
        foam_fields.push(ofgpu::io::FoamField::surface("phi", &out_phi));

        let mut vis_fields: Vec<ofgpu::io::OutputField> = vec![
            ofgpu::io::OutputField::vector("U", &out_u.internal),
            ofgpu::io::OutputField::scalar("p", &out_p.internal),
        ];
        for (fname, out) in &out_turb {
            vis_fields.push(ofgpu::io::OutputField::scalar(fname, &out.internal));
        }
        vis_fields.push(ofgpu::io::OutputField::scalar("T", &out_t.internal));
        // SPEC-LIT §166.6: the averages, beside the fields.
        let averages = ofgpu::monitor::averages_of(monitor, gpu, hm)?;
        averages.push(&mut foam_fields, &mut vis_fields);
        let ctx = ofgpu::io::WriteCtx {
            time,
            step,
            name,
            mesh: hm,
            cart: self.cart.as_ref(),
            vox: self.volume.and_then(|v| v.vox()),
            fields: &vis_fields,
            foam: &foam_fields,
        };
        let mut writers = build_writers(self.case_dir, "buoyant", self.output, ofgpu::io::nvdb::Precision::F32)?;
        for w in &mut writers {
            w.write_step(&ctx)?;
        }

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

fn seed_vector_types(src: &RawVectorField) -> RawVectorField {
    src.types_only()
}

/// Everything one restart interval needs: `U`, `p`, `k`, `epsilon`, `T` and
/// `phi`, internal AND boundary values, plus `p0` (the mean pressure level -
/// see `common::mean`'s doc for why nothing here reads it back).
#[allow(clippy::too_many_arguments)]
fn write_restart_checkpoint(
    gpu: &Gpu,
    case_dir: &Path,
    mesh_hash: u64,
    t: f64,
    s: &Simple<'_>,
    turb: &dyn CoupledTurbulence,
    heat: &ScalarTransport<'_>,
    hm: &HostMesh,
    monitor: Option<&mut Monitor>,
) -> Result<()> {
    let u_i = gpu.download(&s.u().f)?;
    let u_b = gpu.download(&s.u().bf)?;
    let p_i = gpu.download(&s.p().f)?;
    let p_b = gpu.download(&s.p().bf)?;
    let t_i = gpu.download(&heat.field().f)?;
    let t_b = gpu.download(&heat.field().bf)?;
    let phi_i = gpu.download(&s.phi().f)?;
    let phi_b = gpu.download(&s.phi().bf)?;

    let p0 = mean(&p_i);
    let mut data = restart_shell(mesh_hash, t, p0, hm);
    data.fields.push(restart_vector("U", &u_i, &u_b));
    data.fields.push(restart_scalar("p", &p_i, &p_b));
    // Every field the running model owns - "k" and "epsilon" for k-epsilon,
    // "k" and "omega" for k-omega/SST, "nut" alone for laminar - named
    // through SPEC-LIT §30.2's `output_fields` rather than by two hardcoded
    // names this driver used to assume.
    for (name, field) in turb.output_fields() {
        let fi = gpu.download(&field.f)?;
        let fb = gpu.download(&field.bf)?;
        data.fields.push(restart_scalar(name, &fi, &fb));
    }
    data.fields.push(restart_scalar("T", &t_i, &t_b));
    data.fields.push(restart_surface("phi", &phi_i, &phi_b));
    if let Some(m) = monitor {
        data.fields.extend(m.restart_fields(gpu, hm)?);
    }

    let path = case_dir.join("restart.mcr");
    restart::write_restart(&path, &data)?;
    println!(
        "    restart checkpoint written to {} (t = {}, p0 = {})",
        path.display(),
        g(t),
        sci(f64::from(p0), 3)
    );
    Ok(())
}

// ==========================================================================
//  The unit of work
// ==========================================================================

/// What the log line for one unit of work prints. Zeroes throughout in
/// `-fixedIters` mode, where nothing is read back.
///
/// `eps`/`eps_iters` carry whichever dissipation equation the running model
/// actually has - `epsilon` for k-epsilon, `omega` for k-omega and SST - and
/// `diss_name` says which, so `by_field` and the printed report label them
/// correctly instead of assuming k-epsilon (SPEC-LIT §30.2).
#[derive(Clone, Copy)]
struct Residuals {
    u: [Scalar; 3],
    u_iters: [usize; 3],
    p: Scalar,
    p_iters: usize,
    k: Scalar,
    k_iters: usize,
    eps: Scalar,
    eps_iters: usize,
    /// "epsilon" or "omega" - defaults to "epsilon" so a k-epsilon case's
    /// `residualControl` matching is unchanged from before this field
    /// existed.
    diss_name: &'static str,
    t: Scalar,
    t_iters: usize,
    /// `max_c |sum_f phi_f|` after the last flux correction.
    continuity: Scalar,
}

impl Default for Residuals {
    fn default() -> Self {
        Self {
            u: [0.0; 3],
            u_iters: [0; 3],
            p: 0.0,
            p_iters: 0,
            k: 0.0,
            k_iters: 0,
            eps: 0.0,
            eps_iters: 0,
            diss_name: "epsilon",
            t: 0.0,
            t_iters: 0,
            continuity: 0.0,
        }
    }
}

impl Residuals {
    /// The largest of the seven, for the steady convergence test a case with
    /// no `residualControl` falls back to.
    ///
    /// Folded with [`nan_propagating_max`], not `max`: `max` returns the
    /// non-NaN argument, so one diverged component would vanish from the
    /// comparison and the fallback test would then pass it. A NaN survives
    /// the fold here, and the `<` below refuses it.
    fn worst(&self) -> Scalar {
        self.u
            .iter()
            .copied()
            .chain([self.p, self.k, self.eps, self.t])
            .fold(0.0 as Scalar, nan_propagating_max)
    }

    /// The same numbers, labelled with the field names a `residualControl`
    /// dictionary uses - exactly the names a steady run tests (T20-BUO-01b
    /// DB1/DB2, SPEC-LIT 13.4): `U`, `Ux`, `Uy`, `Uz`, `p`, `T`, then the
    /// model's own, and nothing for a field the model does not solve.
    ///
    /// `U` carries the largest of its three components: the entry names the
    /// vector, so the vector is converged when all of it is. The NaN-safe
    /// fold for the same reason `worst` gives - a NaN component has to reach
    /// the control test, which fails it, not vanish on the way there.
    fn by_field(&self, m: ModelResiduals) -> Vec<(&'static str, Scalar)> {
        let mut v = vec![
            ("U", self.u.iter().copied().fold(0.0 as Scalar, nan_propagating_max)),
            ("Ux", self.u[0]),
            ("Uy", self.u[1]),
            ("Uz", self.u[2]),
            ("p", self.p),
            ("T", self.t),
        ];
        match m {
            ModelResiduals::TwoEquation { dissipation } => v.extend([("k", self.k), (dissipation, self.eps)]),
            // SA's one record fills both slots (it returns it twice); kEqn's
            // `k` is the second of the pair `correct` returns, so `r.k`.
            ModelResiduals::OneEquation { name } => v.push((name, self.k)),
            ModelResiduals::None => {}
        }
        v
    }

    /// The matching every run before T20-BUO-01b took: `k` and `diss_name`
    /// whatever the model, so SpalartAllmaras's `nu~` answered to both and a
    /// laminar run's zeros to both. Kept for `-permissive` alone, where a
    /// refused `residualControl` key keeps today's run bitwise.
    fn legacy_by_field(&self) -> [(&'static str, Scalar); 5] {
        [
            ("U", self.u.iter().copied().fold(0.0 as Scalar, nan_propagating_max)),
            ("p", self.p),
            ("k", self.k),
            (self.diss_name, self.eps),
            ("T", self.t),
        ]
    }
}

/// What a run's steady residual test reports, per model (T20-BUO-01b
/// DB1/DB2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelResiduals {
    /// `("k", r.k)`, `(dissipation, r.eps)`.
    TwoEquation { dissipation: &'static str },
    /// `(name, r.k)`: SpalartAllmaras `nuTilda`, LES kEqn `k`.
    OneEquation { name: &'static str },
    /// Laminar and the algebraic LES models: nothing.
    None,
}

impl ModelResiduals {
    /// Exhaustive on purpose: a new model must say what it reports.
    fn of(sel: &ofgpu::models::TurbulenceSelection) -> Self {
        use ofgpu::models::LesModel;
        match sel.model {
            RasModel::Laminar => Self::None,
            RasModel::KEpsilon
            | RasModel::BuoyantKEpsilon
            | RasModel::LaunderSharmaKE
            | RasModel::RealizableKE
            | RasModel::RNGkEpsilon => Self::TwoEquation { dissipation: "epsilon" },
            RasModel::KOmega
            | RasModel::KOmega2006
            | RasModel::KOmegaSST
            | RasModel::KOmegaSstLM
            | RasModel::KOmegaSstGamma
            | RasModel::KOmegaSstSas
            | RasModel::HybridSst => Self::TwoEquation { dissipation: "omega" },
            RasModel::SpalartAllmaras | RasModel::HybridSa => Self::OneEquation { name: "nuTilda" },
            RasModel::Les => match sel.les.map(|l| l.model) {
                Some(LesModel::KEqn) => Self::OneEquation { name: "k" },
                Some(LesModel::Smagorinsky | LesModel::Wale | LesModel::Deardorff | LesModel::Vreman | LesModel::Sigma)
                | None => Self::None,
            },
        }
    }
}

/// Which names the steady run-level test matches `residualControl` against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResidualMatching {
    /// [`Residuals::by_field`]: every key was checked and is tested.
    Named(ModelResiduals),
    /// [`Residuals::legacy_by_field`]: a key was refused and `-permissive`
    /// kept today's run (or `-fixedIters`, where no residual is read).
    Legacy,
}

/// One pass: `n_correctors` SIMPLE iterations, then turbulence, then the
/// scalar both of them diffuse.
///
/// The order is fixed and this is one function rather than three call sites
/// because the capture path and the ordinary path must record exactly the same
/// sequence. It is also the physical order: `k-epsilon` needs the velocity
/// SIMPLE just produced, and `T` needs the flux SIMPLE just made conservative
/// and the `nut` k-epsilon just produced from it.
#[allow(clippy::too_many_arguments)]
fn one_pass(
    gpu: &Gpu,
    s: &mut Simple<'_>,
    turb: &mut dyn CoupledTurbulence,
    heat: &mut ScalarTransport<'_>,
    backend: &mut dyn PressureBackend,
    n_correctors: Label,
    thermal: Option<(Vec3, Scalar, BuoyancyForm)>,
    diss_name: &'static str,
    // SPEC-LIT 137.9: the enclosure, exchanged once per pass - after the
    // turbulence model has refreshed `nut` and before `heat.correct`
    // assembles the equation from the triple the exchange just stamped.
    encl: Option<&mut BuoyantEnclosure<'_>>,
) -> Result<Residuals> {
    let mut r = Residuals::default();
    r.diss_name = diss_name;
    let _ = n_correctors;

    // ONE call, which runs `nOuterCorrectors` outer correctors internally,
    // each of them `nCorrectors` PISO correctors, each of those
    // `nNonOrthogonalCorrectors + 1` pressure solves - SPEC-LIT 14.
    //
    // It used to be a host-side loop calling `Simple::correct` N times, and
    // because `correct` refreshed `U^{n-1}` on entry that loop advanced the
    // VELOCITY by N Euler sub-steps of dt per time step while `T`, `k` and
    // `epsilon` advanced by one. The fields came apart in time and nothing in
    // the output said so. `Simple::correct_outer` now stores the old level in
    // a steady run only; the transient one gets it from `begin_time_step`.
    {
        let perf = s.solve_step(gpu, backend, turb.nut(), heat.field())?;

        // The residuals reported are the FIRST outer corrector's: they measure
        // the error the step started with, which is what a convergence history
        // means. The iteration counts are the last one's, because those are
        // what the run actually spent.
        for c in 0..3 {
            r.u[c] = perf.first.u[c].initial_residual;
            r.u_iters[c] = perf.last.u[c].n_iterations;
        }
        r.p = perf.first.p.initial_residual;
        r.p_iters = perf.last.p.n_iterations;
        r.continuity = perf.last.continuity_error;
    }

    let flow = s.flow_state();
    // The temperature reaches the turbulence model, which is what makes the
    // buoyancy production of SPEC-LIT 17 possible at all. `heat.field()` has
    // had its boundary conditions evaluated by the previous `heat.correct`,
    // which grad(T) reads directly.
    let ctx = thermal.map(|(g, prt, form)| ThermalCtx {
        t: heat.field(),
        g,
        prt,
        form,
    });
    let (eps, k) = turb.correct(gpu, &flow, ctx.as_ref())?;
    // SPEC-LIT 137.9, §98.8's step 4c: the exchange runs on the boundary
    // temperatures the PREVIOUS `heat.correct` evaluated and the `nut` this
    // model just refreshed, and its stamp is what the solve below reads.
    if let Some(e) = encl {
        e.exchange(gpu, heat, turb.nut())?;
    }
    let t = heat.correct(gpu, &flow, turb.nut())?;

    r.k = k.initial_residual;
    r.k_iters = k.n_iterations;
    r.eps = eps.initial_residual;
    r.eps_iters = eps.n_iterations;
    r.t = t.initial_residual;
    r.t_iters = t.n_iterations;

    Ok(r)
}

/// One unit of work: `outer` passes of [`one_pass`].
///
/// The residuals returned are the LAST pass's - the only pass whose systems
/// were assembled from coefficients the step had already settled on.
#[allow(clippy::too_many_arguments)]
fn one_step(
    gpu: &Gpu,
    s: &mut Simple<'_>,
    turb: &mut dyn CoupledTurbulence,
    heat: &mut ScalarTransport<'_>,
    backend: &mut dyn PressureBackend,
    outer: Label,
    n_correctors: Label,
    dt: Scalar,
    thermal: Option<(Vec3, Scalar, BuoyancyForm)>,
    diss_name: &'static str,
    open_step: bool,
    mut encl: Option<&mut BuoyantEnclosure<'_>>,
) -> Result<Residuals> {
    // ONE rotation of the time levels per TIME STEP, before the correctors -
    // not one per corrector, which would collapse U^{n-2} onto U^{n-1} and
    // make `ddtSchemes backward` quietly first order (SPEC-LIT 13.3).
    // SPEC-LIT 105.16: a transient run's FIRST unit of work opens no time
    // step, so `backward` takes its Euler row there; a steady run opens every
    // unit as before.
    if open_step {
        s.begin_time_step(gpu, dt)?;
    }

    let mut r = Residuals::default();
    for _ in 0..outer.max(1) {
        r = one_pass(gpu, s, turb, heat, backend, n_correctors, thermal, diss_name, encl.as_deref_mut())?;
    }
    Ok(r)
}

/// The residual block, three lines, the same in both loops.
fn print_report(head: &str, r: &Residuals, t_stats: (Scalar, Scalar)) {
    println!("{head}");
    println!(
        "    res  Ux {} ({})  Uy {} ({})  Uz {} ({})  p {} ({})",
        sci(f64::from(r.u[0]), 3),
        r.u_iters[0],
        sci(f64::from(r.u[1]), 3),
        r.u_iters[1],
        sci(f64::from(r.u[2]), 3),
        r.u_iters[2],
        sci(f64::from(r.p), 3),
        r.p_iters
    );
    println!(
        "         k {} ({})  {} {} ({})  T {} ({})   T[min,max] {} {} K   \
         max |sum_f phi| {} m3/s",
        sci(f64::from(r.k), 3),
        r.k_iters,
        r.diss_name,
        sci(f64::from(r.eps), 3),
        r.eps_iters,
        sci(f64::from(r.t), 3),
        r.t_iters,
        g(f64::from(t_stats.0)),
        g(f64::from(t_stats.1)),
        sci(f64::from(r.continuity), 3)
    );
}

// ==========================================================================
//  The schedule
// ==========================================================================

/// The resolved plan. Every field is validated before it is built, so neither
/// loop ever has to ask whether a number makes sense.
struct Schedule {
    transient: bool,
    dt: f64,
    n_steps: i64,
    /// Non-positive means "at the end only".
    write_interval: f64,
    outer_iters: Label,
    n_correctors: Label,
    check_every: Label,
    convergence_tol: Scalar,
    /// `SIMPLE/residualControl`. Empty when the case gave none, in which case
    /// `convergence_tol` is what stops the run.
    residual_control: ofgpu::io::case::ResidualControl,
    /// The names `residual_control` is matched against at the run level
    /// (T20-BUO-01b).
    residual_matching: ResidualMatching,
    /// Whether a residual was read back at all.
    ///
    /// `-fixedIters` leaves every residual at zero, and zero is below any
    /// tolerance: without this the steady loop would declare victory on its
    /// first check having measured nothing. A fixed-iteration run therefore
    /// runs its full iteration count, which is the only honest thing it can
    /// do.
    residuals_read: bool,
    do_write: bool,
    graph: bool,
    probe_layers: bool,
    /// Directory the final write lands in.
    final_name: String,
    /// `-restartWrite N` - write a `.mcr` checkpoint every N steps.
    restart_write: Option<u64>,
    mesh_hash: u64,
    /// The simulated time the run starts counting from - `0` for a cold
    /// start, the checkpoint's own time for `-restartFrom`. `t` at step `n`
    /// is `t0 + n*dt`, never `n*dt` alone: an `-endTime` after a restart
    /// names the ABSOLUTE time to reach, not an additional duration, and a
    /// `t` that forgot `t0` would silently redo the steps the checkpoint
    /// already covers.
    t0: f64,
}

/// What the summary block needs out of the loop.
struct RunReport {
    steps: i64,
    writes: usize,
    /// Wall clock of the stepping alone. The stats read-back and the field
    /// writes are timed separately and subtracted, because "how fast does it
    /// step" and "how long did the run take" are different questions and both
    /// were asked.
    loop_wall: f64,
    io_wall: f64,
    converged: bool,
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

/// Everything the loop borrows and does not own.
struct Fields<'a, 'm> {
    s: &'a mut Simple<'m>,
    turb: &'a mut dyn CoupledTurbulence,
    heat: &'a mut ScalarTransport<'m>,
    backend: &'a mut dyn PressureBackend,
    /// `(g, Prt, form)` when the case has gravity - SPEC-LIT §17's buoyancy
    /// production, §121.6's Boussinesq form carried on `form`, rebuilt into
    /// a [`ThermalCtx`] once per pass because the temperature field it
    /// borrows changes every pass and a `ThermalCtx` cannot outlive the
    /// borrow that made it.
    thermal: Option<(Vec3, Scalar, BuoyancyForm)>,
    /// "epsilon" or "omega" - which dissipation equation this run's model
    /// actually carries, for [`Residuals::by_field`] and the printed report.
    diss_name: &'static str,
    /// SPEC-LIT 137.9: the enclosure, exchanged once per pass. `None` on
    /// every case that names no enclosure.
    encl: Option<&'a mut BuoyantEnclosure<'m>>,
    /// SPEC-LIT §166, with its mesh and the buoyancy its `p + g . x` takes.
    monitor: Option<(&'a mut Monitor, &'a GpuMesh, BuoyancyCoeffs)>,
}

/// The state the monitor reads after a step (SPEC-LIT §166.3's table): the
/// solver's `p` is `p/rho_ref - g . x`, and nothing here knows a density.
fn monitor_view<'a>(
    s: &'a Simple<'_>,
    turb: &'a dyn CoupledTurbulence,
    heat: &'a ScalarTransport<'_>,
    b: &BuoyancyCoeffs,
    hm: &HostMesh,
) -> View<'a> {
    let mut scalars = vec![("p", s.p()), ("T", heat.field())];
    scalars.extend(turb.output_fields());
    View {
        u: s.u(),
        scalars,
        traction: Traction {
            p: Some(&s.p().bf),
            full: PressureForm::with_column(ofgpu::types::to_dvec3(b.g), hm, 1.0),
            solved: PressureForm::plain(),
            column: HalfColumn::of_buoyancy(b, heat.field(), s.p()),
            rho: None,
            mu: Some(s.momentum().boundary_laminar_viscosity()),
            mu0: 0.0,
            kinematic: true,
            nut: Some(&turb.nut().bf),
        },
    }
}

/// The one loop. `Schedule::transient` decides whether a unit of work is a
/// time step or a SIMPLE outer iteration, and nothing else differs: the models
/// do not branch on the regime either - `steady` makes `r_delta_t()` zero and
/// `fvm_ddt_euler` then writes nothing at all.
#[allow(clippy::too_many_arguments)]
fn run_loop(
    gpu: &Gpu,
    f: Fields<'_, '_>,
    hm: &HostMesh,
    sched: &Schedule,
    writer: &FieldWriter<'_>,
    up: Vec3,
    t_ref: Scalar,
) -> Result<RunReport> {
    let Fields { s, turb, heat, backend, thermal, diss_name, mut encl, mut monitor } = f;

    // Without -graph nothing is ever captured, so "warm-up" is the whole run.
    let warmup = if sched.graph {
        GRAPH_WARMUP.min(sched.n_steps)
    } else {
        sched.n_steps
    };

    let mut graph: Option<Graph> = None;
    let mut writes = 0usize;
    let mut io_wall = 0.0f64;
    let mut converged = false;
    let mut done = 0i64;

    gpu.sync()?;
    let t_loop = Instant::now();
    let mut progress = Progress::start();

    for step in 1..=sched.n_steps {
        done = step;
        let open_step = !sched.transient || step > 1;

        // A capture executes nothing, so the step it happens on is advanced by
        // the replay immediately below.
        if sched.graph && graph.is_none() && step > warmup {
            gpu.sync()?;
            let t_cap = Instant::now();

            // Reborrowed rather than passed straight in: the closure is
            // `FnOnce` and takes its captures by value, and a `&mut` moved out
            // of a variable inside a loop cannot be used on the next pass.
            let captured = {
                let sm = &mut *s;
                let mm = &mut *turb;
                let hm2 = &mut *heat;
                let bk = &mut *backend;
                gpu.capture(move |_| {
                    one_step(
                        gpu,
                        sm,
                        mm,
                        hm2,
                        bk,
                        sched.outer_iters,
                        sched.n_correctors,
                        sched.dt as Scalar,
                        thermal,
                        diss_name,
                        open_step,
                        // SPEC-LIT 98.10: the exchange's read-backs are what
                        // no graph can capture, so a case with one is
                        // refused before the loop and this is never Some.
                        None,
                    )?;
                    Ok(())
                })?
            };

            let Some(mut gr) = captured else {
                return Err(Error::Config(
                    "capture produced an empty graph - one unit of work launched \
                     nothing"
                        .to_string(),
                ));
            };
            gr.upload()?;
            gpu.sync()?;

            println!(
                "  captured one unit ({} x [{} x SIMPLE + k-epsilon + T]) in {} s; \
                 replaying it. Residuals are not read back in this mode.",
                sched.outer_iters,
                sched.n_correctors,
                g(t_cap.elapsed().as_secs_f64())
            );

            graph = Some(gr);
        }

        let r = match &graph {
            Some(gr) => {
                gr.launch()?;
                Residuals::default()
            }
            None => one_step(
                gpu,
                s,
                turb,
                heat,
                backend,
                sched.outer_iters,
                sched.n_correctors,
                sched.dt as Scalar,
                thermal,
                diss_name,
                open_step,
                encl.as_deref_mut(),
            )?,
        };

        let t = sched.t0 + step as f64 * sched.dt;
        let last = step == sched.n_steps;
        let (k, n) = (step as u64, sched.n_steps as u64);
        progress.at(if sched.transient { At::steps(k, Some(n), t, sched.t0 + n as f64 * sched.dt) } else { At::iterations(k, n) });
        if let Some((m, mesh, b)) = monitor.as_mut() {
            m.step(gpu, mesh, t, sched.dt, &monitor_view(s, turb, heat, b, hm))?;
        }

        // A steady run also stops when it stops moving, and it has to test for
        // that on the check interval rather than only at a write.
        let checking = !sched.transient && step % sched.check_every.max(1) as i64 == 0;
        // The case's own SIMPLE/residualControl decides, per field, on the
        // INITIAL residual - the residual of the system as it stood before
        // this iteration's linear solve, which is what measures the outer
        // iteration rather than the linear one. A case that gives none falls
        // back to the single hard-coded tolerance this driver always used.
        let residual_test = if sched.residual_control.is_empty() {
            r.worst() < sched.convergence_tol
        } else {
            match sched.residual_matching {
                ResidualMatching::Named(m) => sched.residual_control.all_satisfied(&r.by_field(m)),
                ResidualMatching::Legacy => sched.residual_control.all_satisfied(&r.legacy_by_field()),
            }
        };
        if checking && sched.residuals_read && step > 1 && residual_test {
            converged = true;
        }

        let reporting = if sched.transient {
            last || is_write_time(t, sched.write_interval, sched.dt)
        } else {
            last || checking || converged || step == 1
        };
        if !reporting {
            continue;
        }

        // Everything from here is host work, so the loop clock stops for it.
        gpu.sync()?;
        let t_io = Instant::now();

        let temps = gpu.download(&heat.field().f)?;
        let stats = weighted_stats(&temps, &hm.v)?;

        let head = if sched.transient {
            format!(
                "t = {:.3} s   step {step}   wall {:.1} s",
                t,
                t_loop.elapsed().as_secs_f64()
            )
        } else {
            format!(
                "iteration {step}   wall {:.1} s",
                t_loop.elapsed().as_secs_f64()
            )
        };
        print_report(&head, &r, (stats.min, stats.max));

        if sched.probe_layers {
            print_layers(&stratification(&temps, hm, up, t_ref)?, up);
        }

        // `inletOutlet` switches on the sign of the flux, and unlike the
        // frozen-flow drivers this one changes the flux every iteration. It is
        // a host round trip, so it is refreshed here - where the clock is
        // already stopped - rather than in the loop, which would put a
        // transfer back into the path `-fixedIters` exists to empty.
        // `nut` deliberately excluded: this refresh is `k` and the
        // dissipation field only, exactly as it always was - `nut` is the
        // model's OUTPUT and gets its boundary values from
        // `correct_nut`/the wall functions, never from `inletOutlet`.
        for (name, field) in turb.output_fields_mut() {
            if name != "nut" {
                update_inlet_outlet(gpu, field, s.phi(), hm)?;
            }
        }
        update_inlet_outlet(gpu, heat.field_mut(), s.phi(), hm)?;

        let write_now = sched.do_write && (sched.transient || last || converged);
        if write_now {
            let name = if last || converged {
                sched.final_name.clone()
            } else {
                format_time_name(t as Scalar)
            };
            let dir = writer.write(gpu, &name, step as usize, t as Scalar, s, &*turb, heat, hm, monitor.as_ref().map(|(m, ..)| &**m))?;
            writes += 1;
            println!("    written to {}", dir.display());
        }

        if let Some(interval) = sched.restart_write {
            if (step as u64) % interval == 0 {
                write_restart_checkpoint(
                    gpu,
                    writer.case_dir,
                    sched.mesh_hash,
                    t,
                    s,
                    &*turb,
                    heat,
                    hm,
                    monitor.as_mut().map(|(m, ..)| &mut **m),
                )?;
            }
        }

        io_wall += t_io.elapsed().as_secs_f64();

        if converged {
            if sched.residual_control.is_empty() {
                println!(
                    "converged: every residual below {}",
                    g(f64::from(sched.convergence_tol))
                );
            } else {
                println!("converged: every residualControl entry met");
            }
            break;
        }
    }
    progress.end();

    if let Some((m, ..)) = monitor.as_mut() {
        m.flush()?;
    }
    gpu.sync()?;
    let elapsed = t_loop.elapsed().as_secs_f64();

    Ok(RunReport {
        steps: done,
        writes,
        loop_wall: (elapsed - io_wall).max(0.0),
        io_wall,
        converged,
    })
}

/// The numbers the run was asked for, in a block nothing else prints into.
fn print_summary(rep: &RunReport, sched: &Schedule, total_wall: f64) {
    let steps = rep.steps.max(1) as f64;

    let rule = "=".repeat(74);
    let thin = "-".repeat(74);

    println!("\n{rule}");
    println!(
        "  {} TIMING",
        if sched.transient { "TRANSIENT" } else { "STEADY" }
    );
    println!("{thin}");
    println!("  units of work                          {}", rep.steps);
    println!("  writes                                 {}", rep.writes);
    if sched.transient {
        println!(
            "  simulated time                         {} s   (dt = {} s, {} x [{} x SIMPLE \
             + k-epsilon + T] per step)",
            g(rep.steps as f64 * sched.dt),
            g(sched.dt),
            sched.outer_iters,
            sched.n_correctors
        );
    } else {
        println!(
            "  work per unit                          {} x [{} x SIMPLE + k-epsilon + T]",
            sched.outer_iters, sched.n_correctors
        );
    }
    println!("{thin}");
    println!(
        "  wall clock, TIME LOOP ALONE            {:.3} s   (no setup, no IO)",
        rep.loop_wall
    );
    println!(
        "  wall clock, INCLUDING setup + writes   {:.3} s   (of which IO {:.3} s)",
        total_wall, rep.io_wall
    );
    if sched.transient {
        let sim = rep.steps as f64 * sched.dt;
        println!(
            "  wall seconds per simulated second      {:.4}     (time loop alone)",
            rep.loop_wall / sim
        );
        println!(
            "  wall seconds per simulated second      {:.4}     (whole run)",
            total_wall / sim
        );
    }
    println!(
        "  ms per unit of work                    {:.4}",
        rep.loop_wall / steps * 1e3
    );
    println!("{rule}");
}

// ==========================================================================
//  Backend selection
// ==========================================================================

/// One backend by name, or the whole measured selection.
///
/// The probe is taken off the REAL assembled system - `Simple::correct` has
/// already run once by the time this is called - because every structural fact
/// a backend depends on is a fact about that matrix. Probing an all-zero
/// matrix would say the coefficient is constant and the operator symmetric,
/// which is true and useless.
fn pick_backend(
    gpu: &Gpu,
    hm: &HostMesh,
    mesh: &GpuMesh,
    s: &Simple<'_>,
    pick: BackendPick,
    p_ctrl: SolverControls,
) -> Result<Box<dyn PressureBackend>> {
    let (rauf_mag_sf, b_rauf_mag_sf) = s.pressure_laplacian_coeffs();
    let probe = SystemProbe::probe(gpu, hm, s.p(), s.pressure_matrix(), rauf_mag_sf, b_rauf_mag_sf)?;

    println!(
        "pressure system: {} cells | cartesian {} | separable BCs {} | symmetric {} | \
         constant coefficient {}",
        probe.n_cells,
        match probe.uniform_cartesian {
            Some((nx, ny, nz, dx, dy, dz)) => format!(
                "{nx}x{ny}x{nz}, h = ({}, {}, {})",
                g(f64::from(dx)),
                g(f64::from(dy)),
                g(f64::from(dz))
            ),
            None => format!("no ({})", probe.non_cartesian_reason),
        },
        if probe.separable_bcs {
            "yes".to_string()
        } else {
            format!("no ({})", probe.non_separable_reason)
        },
        probe.symmetric,
        probe.constant_coefficient
    );

    if pick == BackendPick::Auto {
        let candidates: Vec<Box<dyn PressureBackend>> = vec![
            Box::new(PbicgstabBackend::new(p_ctrl)),
            Box::new(GamgBackend::new(p_ctrl)),
            Box::new(FftBackend::new()),
            Box::new(AmgxBackend::new()),
        ];
        let (chosen, choice) =
            choose_pressure_backend(gpu, hm, mesh, s.pressure_matrix(), &probe, candidates)?;
        print!("{}", choice.report());
        if let Some(n) = chosen.controls_note() {
            println!("  {n}");
        }
        return Ok(chosen);
    }

    let mut b: Box<dyn PressureBackend> = match pick {
        BackendPick::Pbicgstab | BackendPick::Auto => Box::new(PbicgstabBackend::new(p_ctrl)),
        BackendPick::Fft => Box::new(FftBackend::new()),
        BackendPick::Amgx => Box::new(AmgxBackend::new()),
        BackendPick::Gamg => Box::new(GamgBackend::new(p_ctrl)),
    };

    // Applicability is a hard constraint even when the user asked by name. A
    // backend that cannot represent this system does not produce a slightly
    // worse answer, it produces a wrong one.
    if !b.applicable(&probe) {
        return Err(Error::Config(format!(
            "-backend {} cannot solve this system: {}",
            b.name(),
            b.why_not(&probe)
        )));
    }

    b.setup(gpu, hm, mesh, &probe)?;
    println!("pressure backend: {}   (named on the command line, not measured)", b.name());
    if let Some(n) = b.controls_note() {
        println!("  {n}");
    }
    Ok(b)
}

// ==========================================================================
//  Driver
// ==========================================================================

/// The run, with its enclosure report: CHR-24 (SPEC-LIT 137.9) returns the
/// last exchange's report so a test can hold it against §50's closed forms.
fn run_report(o: &Options) -> Result<Option<ofgpu::cht::flow::EnclosureReport>> {
    // Started before anything else, because one of the numbers asked for is
    // the wall clock of the whole run - device init and mesh read included.
    let t_total = Instant::now();

    // ---- device -----------------------------------------------------------
    let gpu = Gpu::new(0)?;
    println!("{}", device_banner(&gpu, "buoyant")?);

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

    let mesh_hash = restart::mesh_hash(&hm);
    let restart_data: Option<RestartData> = match &o.restart_from {
        Some(p) => Some(restart::read_restart(p, mesh_hash)?),
        None => None,
    };
    if let Some(rd) = &restart_data {
        println!(
            "restart: loaded {} (t = {}, mesh hash 0x{:016x} matches)",
            o.restart_from.as_ref().unwrap().display(),
            g(rd.time),
            mesh_hash
        );
    }

    // ---- volume output (SPEC-LIT 117.6 / 117.12, VIO-05b) -----------------
    //
    // `-output vdb`/`nvdb` sample onto the cells of a uniform Cartesian box,
    // or else onto the lattice of 117.3 on its defaults, laid once, here,
    // before a kernel runs; a lattice that cannot be laid is refused here
    // rather than at the first write, and `-permissive` drops only the
    // volume formats.
    let (output, cart, volume) = common::command_line_volume(&raw_mesh, &hm, &o.output, o.do_write)?;

    // ---- controls ---------------------------------------------------------
    let mut cc = read_case_controls(&o.case_dir)?;

    if o.n_iters > 0 {
        cc.turb.n_outer_iterations = o.n_iters;
    }
    cc.turb.convergence_check_every = o.check_every;

    // The whole of transient mode, and it has to happen HERE: every model
    // takes its controls BY VALUE, so a later change to `cc.turb` would be
    // invisible to them.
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
                "[ofgpu-buoyant] -iters is ignored in transient mode: the step count \
                 comes from -endTime / -deltaT"
            );
        }
    }

    // SPEC-LIT §13.4.1: one reader, per equation, by that equation's own key.
    // `ofgpu-buoyant` takes an OpenFOAM case directory only, so the JSONC half
    // is `None`. Scoped, because `CaseNumerics` borrows the controls and the
    // `-fixedIters` block below writes to them.
    let mut simple_ctrl = read_simple_controls(&o.case_dir, &cc)?;
    let (mut t_ctrl, t_div) = {
        let num = CaseNumerics::read(&o.case_dir, &cc, None)?;
        (read_t_controls(&num, &cc.turb)?, num.div("div(phi,T)")?)
    };

    // `-nCorrectors N` is the OUTER corrector count: N re-linearisations of
    // the momentum-pressure system per unit of work, which is PIMPLE's outer
    // loop (SPEC-LIT 14). It overrides `nOuterCorrectors` from fvSolution
    // because it is the more explicit request of the two - and the override is
    // printed below rather than applied in silence.
    simple_ctrl.n_outer_correctors = o.n_correctors.max(1) as usize;
    // residualControl stops the outer loop early on the INITIAL residuals.

    if o.fixed_iters > 0 {
        // The genuinely transfer-free mode, so the residual read-backs go too:
        // with all of them off nothing at all crosses the bus between upload
        // and write, which is also the precondition for -graph.
        for sc in [
            &mut cc.turb.k_solver,
            &mut cc.turb.epsilon_solver,
            &mut t_ctrl.k_solver,
            &mut simple_ctrl.momentum.u_solver,
            &mut simple_ctrl.p_solver,
        ] {
            make_fixed(sc, o.fixed_iters);
        }
        simple_ctrl.report_continuity = false;
    }

    // R-FX (T20-BUO-01b ADDENDUM 1, SPEC-LIT 13.4; `ofgpu-plume`'s refusal
    // word for word): `-fixedIters` reads no residual back, so a stated
    // `residualControl` could never be tested - it used to be kept out of the
    // solve and the stop while the Numerics block still printed it. Checked
    // before the name checks below, which run only when residuals are read.
    // `-permissive` keeps today's run: the control is not cleared.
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

    // SPEC-LIT §30.2: the case's OWN `constant/momentumTransport` picks the
    // model - `RAS { model kOmegaSST; }` used to build standard k-epsilon
    // regardless, silently, which is the exact substitution §13.4 forbids.
    // `build_coupled`, below, is what actually constructs it; this is only
    // the read that decides which fields to look for.
    let selection = select_turbulence_model(&cc)?;
    // "epsilon" for k-epsilon, "omega" for k-omega/SST, `None` for a genuine
    // `simulationType laminar;` - which has neither.
    let diss_name: Option<&'static str> = selection.model.dissipation_field();

    // R-G1 (T20-BUO-01a, SPEC-LIT 113.2): before any field is set up or any
    // step runs, the solves the captured unit runs - p, U, k and the
    // dissipation entry when the model transports them (SA's nuTilda takes
    // the dissipation slot, SPEC-LIT 58.1), T - must read nothing back.
    // `Phi` runs before the loop and is not captured.
    if o.graph {
        let transported = selection.transported_fields();
        let mut entries: Vec<(&str, &SolverControls)> =
            vec![("p", &simple_ctrl.p_solver), ("U", &simple_ctrl.momentum.u_solver)];
        if transported.contains(&"k") {
            entries.push(("k", &cc.turb.k_solver));
        }
        if let Some(d) = diss_name.or_else(|| transported.iter().copied().find(|n| *n == "nuTilda")) {
            entries.push((d, &cc.turb.epsilon_solver));
        }
        entries.push(("T", &t_ctrl.k_solver));
        refuse_graph_symmetry(&entries)?;
    }

    // R-RC1/R-RC2 (T20-BUO-01b DB3/DB4, SPEC-LIT 13.4, 14): every
    // `residualControl` key must name a field this run tests, before any
    // field is set up. Only when residuals are read (R-FX above answers for
    // `-fixedIters`, where the matching is unobservable). A key refused and
    // kept by `-permissive` keeps today's matching, so the old run is kept
    // bitwise; the control reaches `Simple` and the schedule unchanged.
    let residual_matching = {
        let named = ModelResiduals::of(&selection);
        let honoured = o.fixed_iters <= 0
            && checked_residual_control(
                &cc.residual_control,
                transient,
                &tested_residual_names(transient, named),
                &solved_residual_names(&selection),
            )?;
        if honoured {
            ResidualMatching::Named(named)
        } else {
            ResidualMatching::Legacy
        }
    };

    let t_coeffs = read_prandtl(&o.case_dir, &cc)?;
    let buoy: BuoyancyCoeffs = cc.buoyancy;

    println!("nu = {} | turbulence model requested: {}", g(f64::from(cc.nu)), selection.model.name());
    // SPEC-LIT S38.3: `m`, `muMin` and `muMax` are required to be printed,
    // and the rest is printed with them.
    println!("viscosityModel = {}", cc.rheology.describe());
    println!(
        "T: Pr {} Prt {} -> alphaEff = nu/Pr + nut/Prt, laminar part {}",
        g(f64::from(t_coeffs.pr)),
        g(f64::from(t_coeffs.prt)),
        g(f64::from(cc.nu / t_coeffs.pr))
    );

    // The line that decides whether the plume rises or sinks, printed with the
    // one number that settles it rather than left for a picture to reveal.
    // SPEC-LIT 121.7: the line names the form the case ASKED for - the
    // density ratio as always before, the linearised form when it says so.
    let hot = buoy.at(1173.15);
    match buoy.form {
        BuoyancyForm::DensityRatio => println!(
            "buoyancy: g = ({}, {}, {}) m/s2, TRef = {} K -> b = g*(TRef/T - 1), NOT Boussinesq",
            g(f64::from(buoy.g.x)),
            g(f64::from(buoy.g.y)),
            g(f64::from(buoy.g.z)),
            g(f64::from(buoy.t_ref))
        ),
        BuoyancyForm::Boussinesq { beta } => println!(
            "buoyancy: g = ({}, {}, {}) m/s2, TRef = {} K -> b = -beta (T - TRef) g, beta = {} 1/K",
            g(f64::from(buoy.g.x)),
            g(f64::from(buoy.g.y)),
            g(f64::from(buoy.g.z)),
            g(f64::from(buoy.t_ref)),
            g(f64::from(beta))
        ),
    }
    println!(
        "  at 1173.15 K: b = ({}, {}, {}) m/s2   |   at TRef: b = 0 exactly",
        g(f64::from(hot.x)),
        g(f64::from(hot.y)),
        g(f64::from(hot.z))
    );

    // `-g` normalised. Zero gravity leaves the probe with no axis to measure
    // along, and +z is the only defensible guess.
    let up = if buoy.g.mag() > 0.0 {
        let n = buoy.g.normalised();
        Vec3::new(-n.x, -n.y, -n.z)
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };

    // What the loop will DO, not which dictionary it was read from - a
    // `PIMPLE` dictionary with `nOuterCorrectors 1` runs PISO (SPEC-LIT 14).
    // The EFFECTIVE settings, after `-nCorrectors` has had its say: a line
    // that named the dictionary's `nOuterCorrectors` while the run used
    // another number would describe the file rather than the run.
    {
        let mut effective = cc.algorithm;
        effective.n_outer_correctors = simple_ctrl.n_outer_correctors;
        effective.n_correctors = simple_ctrl.n_correctors;
        effective.n_non_orth_correctors = simple_ctrl.n_non_orth_correctors;
        effective.momentum_predictor = simple_ctrl.momentum_predictor;
        effective.consistent = simple_ctrl.momentum.simplec;
        println!("algorithm: {}", effective.describe(cc.turb.steady));
    }
    if simple_ctrl.n_outer_correctors != cc.algorithm.n_outer_correctors {
        println!(
            "  -nCorrectors {} overrides nOuterCorrectors {} from fvSolution",
            simple_ctrl.n_outer_correctors, cc.algorithm.n_outer_correctors
        );
    }
    println!(
        "  relax U {} p {}{}",
        g(f64::from(simple_ctrl.momentum.u_relax)),
        g(f64::from(simple_ctrl.p_relax)),
        if cc.turb.steady {
            ""
        } else {
            ", both switched off on the final outer corrector"
        }
    );

    // ---- fields -----------------------------------------------------------
    let t = find_start_time(&o.case_dir)?;
    let t_dir = o.case_dir.join(&t);

    // SPEC-LIT §58.1 (T20-TRB-02a D1): every field the model transports -
    // for the k-epsilon and k-omega families exactly `k` and the
    // dissipation field, in the order this list always had.
    let mut required = vec!["U", "p", "T"];
    // SPEC-LIT §162.5: the selection's list - `k` under LES kEqn.
    required.extend_from_slice(selection.transported_fields());
    for name in &required {
        if !t_dir.join(name).exists() {
            return Err(Error::Config(format!(
                "{} has no {name} field; ofgpu-buoyant solves for U, p and T on top \
                 of {}, so the start time must provide {}",
                t_dir.display(),
                selection.model.name(),
                required.join(", ")
            )));
        }
    }

    let raw_u = read_vector_field(&t_dir.join("U"), hm.n_cells)?;
    let raw_p = read_scalar_field(&t_dir.join("p"), hm.n_cells)?;
    let mut raw_k = if selection.transported_fields().contains(&"k") {
        read_scalar_field(&t_dir.join("k"), hm.n_cells)?
    } else {
        RawScalarField::default()
    };
    let mut raw_diss = match diss_name {
        Some(name) => read_scalar_field(&t_dir.join(name), hm.n_cells)?,
        None => RawScalarField::default(),
    };
    // SPEC-LIT §58.1 (T20-TRB-02a D1): `nuTilda`, `gamma`, `ReThetat` - the
    // transported fields beyond `k` and the dissipation field.
    let raw_extra: Vec<(&'static str, RawScalarField)> = selection
        .transported_fields()
        .iter()
        .copied()
        .filter(|n| *n != "k" && Some(*n) != diss_name)
        .map(|n| Ok((n, read_scalar_field(&t_dir.join(n), hm.n_cells)?)))
        .collect::<Result<_>>()?;
    let raw_t = read_scalar_field(&t_dir.join("T"), hm.n_cells)?;

    // SPEC-LIT 29.1: the per-field wall types must form one consistent row,
    // on this route exactly as on the JSONC route. Only the DISSIPATION
    // field the selected model actually carries is checked - `epsilon`'s
    // slot for k-epsilon, `omega`'s for k-omega/SST - because the other one
    // has no `0/` file to have an opinion in.
    if diss_name.is_some() {
        let nut_path = t_dir.join("nut");
        let mut raw_nut_row = if nut_path.exists() {
            Some(read_scalar_field(&nut_path, hm.n_cells)?)
        } else {
            None
        };
        let (eps_slot, omega_slot) = match diss_name {
            Some("omega") => (None, Some(&mut raw_diss)),
            _ => (Some(&mut raw_diss), None),
        };
        ofgpu::field_setup::validate_wall_rows(
            &hm.patches,
            raw_nut_row.as_mut(),
            Some(&mut raw_k),
            eps_slot,
            omega_slot,
        )?;
    }

    let fk = FieldKernels::new(&gpu)?;

    // ---- the starting flux ------------------------------------------------
    //
    // Solved for in free-standing fields and copied in, because
    // `solve_potential_flow` wants `phi` and `U` mutably at once and `Simple`
    // owns both. Two host round trips, at setup, once.
    let mut seed_u = GpuVectorField::zeros(&gpu, &mesh, "U")?;
    // SPEC-LIT 120.5: U carries the pressure-inlet opt-in - the promise that
    // the loop runs update_pressure_inlet_velocity every outer iteration and
    // builds its flux with momFluxIsPrescribed. Identical for every other
    // condition.
    setup_vector_field_with(
        &gpu,
        &mut seed_u,
        &raw_u,
        &hm,
        BcInputs {
            pressure_inlet: true,
            // SPEC-LIT 120.6: the same opt-in the loop's own setup below
            // carries, so the seed accepts the Outlets II names too.
            patch_means: true,
            // SPEC-LIT 120.10: the loop's own setup carries the mapped
            // opt-in too, so the seed accepts the mapped names; the seed
            // holds the plane's first sample, an initial guess only.
            mapped: true,
            // SPEC-LIT 120.10, 120.12: as the loop's own setup below; the
            // seed holds the condition's own first draw.
            turbulent_inlet: transient,
            ..BcInputs::default()
        },
    )?;
    common::refuse_inflow_restart("ofgpu-buoyant", restart_data.is_some(), &seed_u)?;
    correct_boundary_conditions_vector(&gpu, &fk, &mut seed_u, &mesh)?;

    let mut seed_phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi")?;
    let phi_ctrl = read_phi_controls(&o.case_dir)?;

    // Read off the FILE, not off the device: a cold start is a `0/U` whose
    // interior is all zeros, and that is a property of what was written rather
    // than of anything the boundary evaluation has since put on the faces.
    let u_at_rest = raw_u.internal.iter().all(|v| v.mag_sqr() == 0.0);

    if let Some(rd) = &restart_data {
        // The conservative flux this restart was written with - SPEC-LIT
        // 5.1. Skips `establish_flux` entirely, which would otherwise fall
        // back to potential flow or `interpolate(U) & Sf` - exactly the
        // non-conservative starting points a restart exists to avoid.
        let phi = find_restart_field(rd, "phi")?;
        gpu.write(&mut seed_phi.f, &from_restart_scalars(&phi.internal))?;
        gpu.write(&mut seed_phi.bf, &from_restart_scalars(&phi.boundary))?;
        println!("phi loaded from the restart checkpoint - not re-derived from U");
    } else {
        let source = establish_flux(
            &gpu,
            &mut seed_phi,
            &mut seed_u,
            &hm,
            &mesh,
            &t_dir,
            o,
            &phi_ctrl,
            u_at_rest,
        )?;
        report_flux(&source);
    }

    println!(
        "starting max |sum_f phi| per cell = {}   (0 means the flux is discretely \
         conservative)",
        g(f64::from(max_div_phi(&gpu, &seed_phi, &hm)?))
    );

    // ---- the coupled system ------------------------------------------------
    let mut s = Simple::new(&gpu, &hm, &mesh, simple_ctrl, buoy)?;

    // residualControl stops the PIMPLE outer loop early on the INITIAL
    // residuals - but only when there ARE initial residuals. In `-fixedIters`
    // mode the linear solvers report nothing, every residual reads back as
    // zero, and a control tested against zero would declare the very first
    // outer corrector converged and stop. Off is the honest state there: the
    // run does exactly the work it was told to.
    if o.fixed_iters <= 0 {
        s.set_residual_control(cc.residual_control.clone());
    }

    // SPEC-LIT 120.5: the pressure-inlet opt-in, as for the seed above.
    setup_vector_field_with(
        &gpu,
        s.u_mut(),
        &raw_u,
        &hm,
        BcInputs {
            pressure_inlet: true,
            // SPEC-LIT 120.6: this loop runs update_patch_means_* every
            // outer iteration (Simple::correct_outer), so U may carry the
            // Outlets II conditions.
            patch_means: true,
            // SPEC-LIT 120.10: Simple::correct_outer refreshes the mapped
            // inlets on U and p every outer iteration too.
            mapped: true,
            // SPEC-LIT 120.10, 120.12: the fluctuation is drawn once per time
            // step, so a transient run alone may carry one.
            turbulent_inlet: transient,
            ..BcInputs::default()
        },
    )?;
    // SPEC-LIT 120.6: p carries the opt-in too - its kind-48 patches read
    // the momentum predictor's grad p in the same refresh.
    //
    // SPEC-LIT 120.7: the buoyant pressure family, in the KINEMATIC form -
    // this solver's p is `p_rgh` with the reference density, divided by it,
    // so `rho_f = 1` whatever the face temperature. `u_b` is the seed
    // velocity's boundary faces, corrected above; (120.7c)'s inflow test
    // reads it where the case gives no phi.
    let ub = gpu.download(&seed_u.bf)?;
    setup_scalar_field_with(
        &gpu,
        s.p_mut(),
        &raw_p,
        &hm,
        BcInputs {
            patch_means: true,
            // SPEC-LIT 120.10: Simple::correct_outer refreshes the mapped
            // inlets on U and p every outer iteration too.
            mapped: true,
            // SPEC-LIT 120.2: Simple::correct_outer adds a cyclic jump to the
            // assembly and refreshes a flux law every corrector; nu is the
            // momentum's own, for the Darcy term of (120.2h).
            jumps: true,
            nu: Some(cc.nu),
            prgh: Some(PrghInputs {
                g: buoy.g,
                rho_b: None,
                u_b: Some(&ub),
                ph_rgh_b: None,
            }),
            ..BcInputs::default()
        },
    )?;

    {
        // `seed_u` still holds the file's velocity unless potential flow
        // replaced it, so this copy is a no-op on a restart and the initial
        // guess on a cold start.
        let u_int = gpu.download(&seed_u.f)?;
        gpu.write(&mut s.u_mut().f, &u_int)?;
        let phi_f = gpu.download(&seed_phi.f)?;
        let phi_bf = gpu.download(&seed_phi.bf)?;
        gpu.write(&mut s.phi_mut().f, &phi_f)?;
        gpu.write(&mut s.phi_mut().bf, &phi_bf)?;
    }

    if let Some(rd) = &restart_data {
        // Overwrite the INTERNAL cell values with the restart's exact
        // numbers - `raw_u`/`raw_p` only gave the boundary condition TYPES
        // and the (irrelevant, since overwritten) start-time values.
        let u = find_restart_field(rd, "U")?;
        gpu.write(&mut s.u_mut().f, &from_restart_vectors(&u.internal))?;
        let p = find_restart_field(rd, "p")?;
        gpu.write(&mut s.p_mut().f, &from_restart_scalars(&p.internal))?;
    }

    s.initialise(&gpu)?;

    if let Some(rd) = &restart_data {
        // `initialise` re-derives every boundary cell generically
        // (`correct_boundary_conditions[_vector]`), which assumes a cold
        // start and does not first re-run the inlet/outlet direction switch
        // - see `ofgpu-vof`'s identical fix and `Vof::alpha_phi_mut`'s doc
        // for the failure this closes. The checkpoint's own boundary values
        // do not have that problem, so they overwrite whatever `initialise`
        // just computed.
        let u = find_restart_field(rd, "U")?;
        gpu.write(&mut s.u_mut().bf, &from_restart_vectors(&u.boundary))?;
        let p = find_restart_field(rd, "p")?;
        gpu.write(&mut s.p_mut().bf, &from_restart_scalars(&p.boundary))?;
    }

    // SPEC-LIT §8.5 (D17-U01a, R-U2)
    PressureReference::read(&cc.fv_solution)?.refuse_unhonoured(s.pressure_is_pinned(), s.reference_cell(), "p")?;
    if s.pressure_is_pinned() {
        println!(
            "the pressure has no fixedValue anywhere, so cell 0 is pinned to zero: \
             only its GRADIENTS mean anything in what follows"
        );
    }
    // SPEC-LIT §5.5 (T20-BUO-02, R-B1/R-B2): a pinned pressure owns none of
    // the boundary flux, so the velocity conditions must close it - checked
    // after `initialise` and the restart overwrite and before the turbulence
    // build, the coupled solve and any write (only the starting flux is solved).
    let pinned_b = if s.pressure_is_pinned() {
        Some(ofgpu::simple::pinned_boundary(&gpu, &hm, s.u())?)
    } else {
        None
    };
    refuse_unposed_pinned_boundary(pinned_b.as_ref())?;

    // SPEC-LIT 15.5: nut's own patch types decide nu_t's wall treatment.
    let raw_nut_for_walls = {
        let p = t_dir.join("nut");
        if p.exists() {
            Some(read_scalar_field(&p, hm.n_cells)?)
        } else {
            None
        }
    };
    // SPEC-LIT §56.7 (T20-TRB-02a D6): SpalartAllmaras has no `k`, so a
    // k-based nut wall function would keep the first cell's nu_t on the wall;
    // the same holds for its SA-background hybrid, HybridSa (D17-U01b,
    // docs/17 B66, C117).
    if matches!(selection.model, RasModel::SpalartAllmaras | RasModel::HybridSa) {
        ofgpu::field_setup::refuse_sa_nut_wall_functions(
            raw_nut_for_walls.as_ref(),
            &t_dir.join("nut").display().to_string(),
        )?;
    }
    // SPEC-LIT §162.5 (T20-TRB-04b, R-K2): kEqn's subgrid k takes no RAS k
    // wall function.
    if selection.model == RasModel::Les
        && selection.les.as_ref().is_some_and(|l| l.model == ofgpu::models::les::LesModel::KEqn)
    {
        ofgpu::field_setup::refuse_keqn_k_wall_types(&raw_k, &t_dir.join("k").display().to_string())?;
    }
    // SPEC-LIT §30.1: an LES case has no dissipation field for `WallFaces` to
    // read `constrained_cells` from, but it still has a `nut` file that may
    // name `wernerWengleWallFunction` on a wall patch - reading THAT is what
    // lets `ww.update_nut` (inside `CoupledLes`) find any wall faces at all.
    // Leaving this at `WallFaces::none` (as a genuine `simulationType
    // laminar;` case correctly does) would silently run every LES wall as a
    // resolved one regardless of what the case's own `nut` file asked for -
    // exactly the substitution SPEC-LIT §13.4 forbids, just one field over.
    let wf_faces = match diss_name {
        Some(_) => WallFaces::from_case(&raw_diss, raw_nut_for_walls.as_ref(), &hm)?,
        None if selection.model == RasModel::Les => WallFaces {
            constrained_cells: vec![false; hm.n_boundary_faces],
            nut: match raw_nut_for_walls.as_ref() {
                Some(raw) => les_nut_wall_faces(raw, &hm)?,
                None => vec![false; hm.n_boundary_faces],
            },
        },
        None => WallFaces::none(hm.n_boundary_faces),
    };
    let roughness = NutRoughness::from_case(raw_nut_for_walls.as_ref(), &hm)?;

    // SPEC-LIT §30.2: the model this case actually asked for -
    // `select_turbulence_model` above decided WHICH; this builds it, wall
    // distance and all for `kOmegaSST`. Every RAS arm stays in `dyn
    // CoupledTurbulence` from here on, so the loop below cannot tell which
    // one it is driving - which is the point.
    let mut turb: Box<dyn CoupledTurbulence> =
        build_coupled(&gpu, &hm, &mesh, &cc, &selection, &wf_faces, &roughness)?;
    println!("turbulence model: {}", turb.name());

    for (fname, field) in turb.output_fields_mut() {
        // SPEC-LIT §58.1 (T20-TRB-02a D1): the extra fields by name.
        let raw = match fname {
            "k" => Some(&raw_k),
            n if Some(n) == diss_name => Some(&raw_diss),
            n => raw_extra.iter().find(|(e, _)| *e == n).map(|(_, r)| r),
        };
        if let Some(raw) = raw {
            setup_scalar_field(&gpu, field, raw, &hm)?;
        }
    }

    let nut_path = t_dir.join("nut");
    if nut_path.exists() {
        let raw_nut = read_scalar_field(&nut_path, hm.n_cells)?;
        for (fname, field) in turb.output_fields_mut() {
            if fname == "nut" {
                setup_scalar_field(&gpu, field, &raw_nut, &hm)?;
            }
        }
    }

    // SPEC-LIT 17: the buoyancy production. A run on a 1173 K plume in 293 K
    // air with no G_b is missing a leading-order term - buoyancy is where
    // most of that flow's turbulence comes from, and the stratification
    // above the inlet is where the rest of it is destroyed. `build_coupled`
    // has already wired it into whichever model this is (k-epsilon takes it
    // as it always has; k-omega/SST through `(gamma/nu_t) G_b` in omega -
    // SPEC-LIT §17, §30.2); this is only the banner and the per-iteration
    // `ThermalCtx` the loop below feeds it.
    //
    //     G_b = (nu_t/Pr_t) g . grad(T) / T
    //
    // or, when the case opted into SPEC-LIT 121.6's Boussinesq form (the
    // `form` that travels with `g` and `Pr_t` below),
    //
    //     G_b = beta (nu_t/Pr_t) g . grad(T)
    //
    // Pr_t is the SAME turbulent Prandtl number the temperature equation
    // diffuses with, read from the case once: two different values of one
    // constant in one run is exactly the kind of quiet inconsistency
    // SPEC-LIT 15.6 is about.
    let thermal_cfg: Option<(Vec3, Scalar, BuoyancyForm)> = if buoy.is_active() {
        match buoy.form {
            BuoyancyForm::Boussinesq { beta } => println!(
                "turbulence buoyancy: G_b = beta (nut/Prt) g.grad(T), beta {}, \
                 Prt {}, {}",
                g(f64::from(beta)),
                g(f64::from(t_coeffs.prt)),
                ofgpu::models::buoyancy_settings(&cc)
                    .map(|b| b.c3.describe())
                    .unwrap_or_default()
            ),
            BuoyancyForm::DensityRatio => println!(
                "turbulence buoyancy: G_b = (nut/Prt) g.grad(T)/T, Prt {}, {}",
                g(f64::from(t_coeffs.prt)),
                ofgpu::models::buoyancy_settings(&cc)
                    .map(|b| b.c3.describe())
                    .unwrap_or_default()
            ),
        }
        println!(
            "  stable stratification gives G_b < 0 (destroys k); above a heat \
             source G_b > 0 (makes it)"
        );
        Some((buoy.g, t_coeffs.prt, buoy.form))
    } else {
        println!("turbulence buoyancy: no gravity in the case, so G_b is identically zero");
        None
    };

    let mut heat = ScalarTransport::new(&gpu, &hm, &mesh, "T", t_coeffs, t_ctrl)?;
    // `div(phi,T)`, by its own name - see `read_simple_controls`. Through
    // `CaseNumerics` rather than `cc.schemes` directly, so this driver asks
    // the same reader every other one does (SPEC-LIT §13.4.1).
    heat.set_convection(t_div);
    setup_scalar_field(&gpu, heat.field_mut(), &raw_t, &hm)?;
    // SPEC-LIT 137.9: the enclosure this case asks for, if it does - the
    // exchange `refuse_enclosure` used to refuse by name, run on (137.7)'s
    // conductivity once per outer iteration.
    let mut encl: Option<BuoyantEnclosure<'_>> =
        match read_enclosure(
            &o.case_dir,
            &gpu.download(&heat.field().bc_kind)?,
            o.graph,
            o.restart_from.is_some(),
        )? {
            Some((cfg, rho_cp)) => {
                let sel = ofgpu::s2s::RadiantFaces::from_field(&gpu, heat.field(), cfg.emissivity)?;
                let e = DriverEnclosure::new(&gpu, &mesh, &hm, &raw_mesh, sel, cfg)?;
                println!("{}", e.describe());
                Some(BuoyantEnclosure {
                    e,
                    rho_cp,
                    alpha_lam: t_coeffs.alpha_laminar(cc.nu),
                    r_prt: t_coeffs.r_prt(),
                    k_host: vec![0.0 as Scalar; hm.n_boundary_faces],
                })
            }
            None => None,
        };

    for (fname, field) in turb.output_fields_mut() {
        if fname != "nut" {
            update_inlet_outlet(&gpu, field, s.phi(), &hm)?;
        }
    }
    update_inlet_outlet(&gpu, heat.field_mut(), s.phi(), &hm)?;

    {
        let flow = s.flow_state();
        turb.initialise(&gpu, &flow)?;
    }
    heat.initialise(&gpu)?;

    if let Some(rd) = &restart_data {
        // Same reasoning as `U`/`p` above: the internal values are the
        // restart's exact numbers, and the boundary is restored AFTER
        // `initialise` so a flow-direction-dependent condition is not left
        // evaluating the wrong branch. `nut` is OPTIONAL on the way in - an
        // older checkpoint, or one from a laminar run, may not carry it, and
        // nothing downstream needs it restored rather than recomputed by
        // `correct_nut` on the first outer iteration - but `k` and whichever
        // dissipation field this model has are required exactly as they
        // always were.
        for (fname, field) in turb.output_fields_mut() {
            if fname == "nut" {
                if let Some(rf) = rd.fields.iter().find(|f| f.name == "nut") {
                    gpu.write(&mut field.f, &from_restart_scalars(&rf.internal))?;
                    gpu.write(&mut field.bf, &from_restart_scalars(&rf.boundary))?;
                }
                continue;
            }
            let rf = find_restart_field(rd, fname)?;
            gpu.write(&mut field.f, &from_restart_scalars(&rf.internal))?;
            gpu.write(&mut field.bf, &from_restart_scalars(&rf.boundary))?;
        }
        let t_field = find_restart_field(rd, "T")?;
        gpu.write(&mut heat.field_mut().f, &from_restart_scalars(&t_field.internal))?;
        gpu.write(&mut heat.field_mut().bf, &from_restart_scalars(&t_field.boundary))?;
    }

    // SPEC-LIT 121.7's validity guard, on the field the run starts from -
    // after the initial values, the boundary conditions and any restart,
    // before the first iteration. A hot plume's `beta*max|T - TRef|` is about
    // 3, which is why this driver runs the density ratio by default and
    // refuses a boussinesq case that strays past the limit.
    if buoy.is_boussinesq() {
        let temps = gpu.download(&heat.field().f)?;
        let btemps = gpu.download(&heat.field().bf)?;
        buoy.check_boussinesq_validity(
            "constant/physicalProperties: beta",
            temps.iter().copied().chain(btemps.iter().copied()),
        )?;
    }

    // ---- volumetric sources (SPEC-LIT 18) ---------------------------------
    //
    // A heat source is a HEAT RELEASE, not only a hot inlet. Until
    // `constant/fvSources` existed there was no way to put a watt into any
    // equation in this solver, so the only way to model one was to blow hot
    // gas in through a patch - and that prescribes a mass flux a volumetric
    // source does not have.
    //
    // Each source names the equation it acts on. A `type` this solver cannot
    // apply, or a zone that selects no cells, is an ERROR here rather than a
    // line quietly skipped (SPEC-LIT 13.4).
    {
        let specs = ofgpu::sources::read_sources(&o.case_dir)?;
        if specs.is_empty() {
            println!("sources: none (no constant/fvSources)");
        }
        for spec in &specs {
            let src = spec.build(&gpu, &hm)?;
            println!("source on {}: {}", spec.field, src.describe());
            match spec.field.as_str() {
                "T" => heat.sources_mut().push(src),
                "U" => s.momentum_mut().sources_mut().push(src),
                other => {
                    return Err(ofgpu::Error::Config(format!(
                        "source \"{}\": field \"{other}\" - this driver solves \
                         for U, p and T, so a source on anything else has no \
                         equation to act on (SPEC-LIT 18)",
                        spec.name
                    )))
                }
            }
        }
    }

    // ---- the pressure backend ----------------------------------------------
    //
    // One SIMPLE iteration first, and it is not thrown away: the selector has
    // to measure on the real assembled matrix, and the matrix only exists once
    // something has assembled it. The state it leaves behind is a legitimate
    // starting state - it is simply the run's first iteration, performed with
    // the fallback backend before the fast one had been chosen.
    println!("\nassembling the pressure system (one SIMPLE iteration with the fallback)");
    {
        let mut boot = PbicgstabBackend::new(simple_ctrl.p_solver);
        boot.setup(&gpu, &hm, &mesh, &SystemProbe::default())?;
        s.correct(&gpu, &mut boot, turb.nut(), heat.field())?;
    }

    let mut backend = pick_backend(&gpu, &hm, &mesh, &s, o.backend, simple_ctrl.p_solver)?;

    // The boundary-type seeds `FieldWriter` inherits from, keyed by the
    // field names this run's model actually has - see `FieldWriter::raw_turb`.
    let mut raw_turb: Vec<(&'static str, RawScalarField)> = match diss_name {
        Some(name) => vec![("k", raw_k), (name, raw_diss)],
        // SPEC-LIT §162.5: LES kEqn's `k` keeps the case's own patch types.
        None if selection.transported_fields().contains(&"k") => vec![("k", raw_k)],
        None => Vec::new(),
    };
    // SPEC-LIT §58.1 (T20-TRB-02a D1): the extra fields keep their patch types.
    raw_turb.extend(raw_extra);
    let writer = FieldWriter {
        case_dir: &o.case_dir,
        raw_u: &raw_u,
        raw_p: &raw_p,
        raw_turb: &raw_turb,
        raw_t: &raw_t,
        output: &output,
        cart,
        volume: volume.as_ref(),
    };

    // ---- what will actually run --------------------------------------------
    ofgpu::io::case::print_effective_settings(&cc);
    // SPEC-LIT §13.4.2 for the equation `print_effective_settings` cannot
    // report: it prints `gradSchemes/default`, and the energy equation may
    // have been given `gradSchemes/grad(T)`.
    println!(
        "    {}",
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

    // ---- the schedule -------------------------------------------------------
    let dt = f64::from(cc.turb.delta_t);
    // `-endTime` names the ABSOLUTE time to reach, so a restart's own `t0`
    // comes off the step count it asks for - see `Schedule::t0`'s doc.
    let t0 = restart_data.as_ref().map_or(0.0, |d| d.time);
    let n_steps = if transient {
        (((o.end_time - t0) / dt).round() as i64).max(1)
    } else {
        cc.turb.n_outer_iterations.max(1) as i64
    };

    if transient && o.write_interval > 0.0 && o.write_interval < dt {
        eprintln!(
            "[ofgpu-buoyant] -writeInterval {} is shorter than -deltaT {}; every step \
             will be a write time",
            g(o.write_interval),
            g(dt)
        );
    }

    let sim_end = t0 + n_steps as f64 * dt;
    let sched = Schedule {
        transient,
        dt,
        n_steps,
        write_interval: o.write_interval,
        outer_iters: o.outer_iters,
        n_correctors: o.n_correctors,
        check_every: o.check_every,
        convergence_tol: cc.turb.convergence_tol,
        residual_control: cc.residual_control.clone(),
        residual_matching,
        residuals_read: o.fixed_iters <= 0,
        do_write: o.do_write,
        graph: o.graph,
        probe_layers: o.probe_layers,
        final_name: if !o.write_time.is_empty() {
            o.write_time.clone()
        } else if transient {
            format_time_name(sim_end as Scalar)
        } else {
            cc.write_time.clone()
        },
        restart_write: o.restart_write,
        mesh_hash,
        t0,
    };

    if transient {
        println!(
            "\ntransient: endTime {} s, deltaT {} s -> {} steps x {} pass(es) of \
             [{} x SIMPLE + k-epsilon + T], writing {}",
            g(sim_end),
            g(dt),
            n_steps,
            sched.outer_iters,
            sched.n_correctors,
            if sched.write_interval > 0.0 {
                format!("every {} s", g(sched.write_interval))
            } else {
                "at the end time only".to_string()
            }
        );
        println!(
            "  ddt Euler implicit, 1/dt = {} | relax U {} p {} k {} epsilon {} T {}{}",
            g(f64::from(cc.turb.r_delta_t())),
            g(f64::from(simple_ctrl.momentum.u_relax)),
            g(f64::from(simple_ctrl.p_relax)),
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
    } else {
        println!(
            "\nsteady: {} {} outer iterations of {} x [{} x SIMPLE + k-epsilon + T]{}",
            if sched.residuals_read { "up to" } else { "exactly" },
            n_steps,
            sched.outer_iters,
            sched.n_correctors,
            if sched.residuals_read {
                format!(
                    ", stopping when every residual is below {}",
                    g(f64::from(sched.convergence_tol))
                )
            } else {
                " | fixed-iteration solvers: no residual is read, so none can stop the run"
                    .to_string()
            }
        );
    }
    println!();

    // SPEC-LIT 90.5/91.5: the 2015-gamma banner's initial `gamma` range,
    // printed here because the `turbulence model:` line above ran before any
    // field was uploaded - this is the state the first outer iteration's
    // `correct` reads, restart restore included.
    common::report_gamma_range(&gpu, selection.model, &turb.output_fields())?;

    // SPEC-LIT 105.16: a transient run's first unit of work opens no time
    // step, so its counter stays 0 and `backward` takes its Euler row - but
    // the bootstrap iteration above has already moved `U` and `p` past the
    // levels `initialise` stored. The rotation the first step's
    // `begin_time_step` used to make is made here instead, so that step
    // differences against the post-bootstrap state exactly as before.
    if transient {
        ofgpu::field_ops::advance_time_levels_vector(&gpu, &fk, s.u_mut())?;
        ofgpu::field_ops::advance_time_levels(&gpu, &fk, s.p_mut())?;
        // SPEC-LIT 120.10, 120.12: the first step draws its inflow too.
        s.open_step_boundaries(&gpu, dt as Scalar)?;
    }

    let spec = ofgpu::monitor::spec_from(None, o.monitor.as_deref())?;
    let program = Program {
        name: "ofgpu-buoyant",
        steady: !transient,
        moving_mesh: false,
        frame: "the case's axes, fixed",
        per_density: true,
        full: "p + g.x, p the solver's own and x from the case's origin, with the column from the cell to a zero-gradient face, per density",
        solved: "p, the solver's own: the pressure over the reference density less g.x",
        cell_only: Vec::new(),
        out: o.do_write.then(|| o.case_dir.clone()),
    };
    let mut monitor = Monitor::new(
        &gpu,
        &hm,
        spec.as_ref(),
        &program,
        &monitor_view(&s, &*turb, &heat, &buoy, &hm),
        restart_data.as_ref(),
    )?;

    let rep = run_loop(
        &gpu,
        Fields {
            s: &mut s,
            turb: &mut *turb,
            heat: &mut heat,
            backend: &mut *backend,
            thermal: thermal_cfg,
            diss_name: diss_name.unwrap_or("epsilon"),
            encl: encl.as_mut(),
            monitor: monitor.as_mut().map(|m| (m, &mesh, buoy)),
        },
        &hm,
        &sched,
        &writer,
        up,
        buoy.t_ref,
    )?;
    if let Some(line) = backend.run_summary() {
        println!("{line}");
    }

    // ---- what the plume did -------------------------------------------------
    let temps = gpu.download(&heat.field().f)?;
    let stats = weighted_stats(&temps, &hm.v)?;
    println!(
        "\nT: min {}  max {}  volume-weighted mean {}",
        g(f64::from(stats.min)),
        g(f64::from(stats.max)),
        g(f64::from(stats.mean))
    );

    // SPEC-LIT 121.7: the same number on the FINAL field, printed - never
    // refused, the answer already exists by then.
    if buoy.is_boussinesq() {
        let btemps = gpu.download(&heat.field().bf)?;
        let d = buoy
            .boussinesq_departure(temps.iter().copied().chain(btemps.iter().copied()))
            .unwrap_or(f64::NAN);
        println!(
            "boussinesq validity: final beta*max|T - TRef| = {} (limit 0.1)",
            g(d)
        );
        if !(d <= ofgpu::momentum::BOUSSINESQ_VALIDITY_LIMIT) {
            eprintln!(
                "[ofgpu] WARNING boussinesq validity: the final field is past the \
                 0.1 limit - the linearisation's own error is no longer small \
                 (SPEC-LIT 121.7)"
            );
        }
    }

    // The physics check, printed whether or not `-probe` was asked for: a run
    // that produced no stratification has produced no plume, and that is worth
    // one read-back at the very end even when nobody asked for the history.
    let l = stratification(&temps, &hm, up, buoy.t_ref)?;
    print_layers(&l, up);
    print_verdict(&l);

    print_summary(&rep, &sched, t_total.elapsed().as_secs_f64());

    if !sched.transient && !rep.converged && sched.residuals_read {
        println!(
            "\nnot converged in {} iterations; the residuals above are where it stopped",
            rep.steps
        );
    }

    // SPEC-LIT 137.9: the enclosure's own report of the last exchange, with
    // one line beside it - the updates the loop took, §50.4's two powers and
    // the residual the sweeps left.
    let enclosure = encl.as_ref().map(|e| e.e.report());
    if let Some(r) = &enclosure {
        println!(
            "s2s enclosure (S50.4): net {} W | gross {} W | residual {} | {} sweeps | {} updates",
            sci(f64::from(r.net_power), 6),
            sci(f64::from(r.gross_power), 6),
            sci(f64::from(r.radiosity_residual), 3),
            r.sweeps,
            r.updates
        );
    }
    Ok(enclosure)
}

/// The command-line entry: the run, its enclosure report printed and dropped.
fn run(o: &Options) -> Result<()> {
    run_report(o).map(|_| ())
}

/// SPEC-LIT 137.9: the enclosure this driver runs, read the way the case
/// states it - `constant/radiationProperties` with `radiationModel
/// viewFactor` (§51.1) and/or a `T` with `s2sWall` patches (§98.7). What was
/// `refuse_enclosure` is now the implementation it pointed at. Returns the
/// configuration and (137.7)'s `rhoRef*CpRef`, the constant the kinematic
/// temperature equation's wall conductivity is built from; `Ok(None)` is
/// every case that names no enclosure, which runs exactly as before.
fn read_enclosure(
    case_dir: &Path,
    t_kinds: &[Label],
    graph: bool,
    restart: bool,
) -> Result<Option<(ofgpu::s2s::S2sConfig, Scalar)>> {
    use ofgpu::radiation::RadiationModel;
    let p = case_dir.join("constant").join("radiationProperties");
    let wall = t_kinds.iter().any(|&k| k == BcKind::S2sWall as Label);
    if !p.exists() {
        if !wall {
            return Ok(None);
        }
        // SPEC-LIT 98.7 row 15: the condition nothing would ever compute.
        return Err(Error::Config(format!(
            "{}: T carries an s2sWall patch, and the case states no radiation - \
             a radiating wall with no enclosure is the key that is missing. \
             Write constant/radiationProperties with `radiationModel viewFactor` \
             (SPEC-LIT 137.9)",
            case_dir.display()
        )));
    }
    let d = FoamDict::read(&p)?;
    let name = d.get_or("radiationModel", "").trim();
    if name == "none" && !wall {
        return Ok(None);
    }
    match RadiationModel::from_name(name) {
        Ok(RadiationModel::ViewFactor) => {}
        Ok(m) => {
            return Err(Error::Config(format!(
                "constant/radiationProperties/radiationModel {}: a participating \
                 medium is run by ofgpu-lowmach, not ofgpu-buoyant (SPEC-LIT 137.8)",
                m.name()
            )));
        }
        Err(e) => return Err(e),
    }
    let cfg = ofgpu::s2s::config_from_case(case_dir)?;
    if !wall {
        // The dictionary names an enclosure and no face radiates in it.
        return Err(Error::Config(format!(
            "constant/radiationProperties: radiationModel viewFactor, and no \
             face of `T` carries an s2sWall patch - nothing radiates, and an \
             enclosure nothing radiates in is a setting the solver would \
             ignore (SPEC-LIT 98.7 row 14, 137.9)",
        )));
    }
    // SPEC-LIT 98.10: the exchange reads the face temperatures back every
    // iteration, which is exactly the read `-graph` exists to empty.
    if graph {
        return Err(Error::Config(
            "-graph with an enclosure is refused - the s2s exchange reads its \
             face temperatures and irradiation back every iteration, and a \
             captured graph cannot (SPEC-LIT 98.10, 137.9)"
                .to_string(),
        ));
    }
    // The relaxed irradiation is not in the checkpoint; a resumed run would
    // relax from a zero `H`.
    if restart && cfg.relaxation < 1.0 {
        return Err(Error::Config(format!(
            "-restartFrom with radiationRelaxation {} is refused - the relaxed \
             irradiation is not in the checkpoint (SPEC-LIT 50.7, 137.9)",
            f64::from(cfg.relaxation)
        )));
    }
    // (137.7): the kinematic `T` of `ScalarTransport` hands
    // `k_eff,b = rhoRef CpRef (nu/Pr + nut_b/Prt)`, and the two constants
    // live beside `nu` in the first property dictionary the case has -
    // `read_prandtl`'s lookup.
    let mut rho_ref: Option<Scalar> = None;
    let mut cp_ref: Option<Scalar> = None;
    for nm in ["physicalProperties", "transportProperties"] {
        let pp = case_dir.join("constant").join(nm);
        if pp.exists() {
            let f = FoamDict::read(&pp)?;
            if f.has("rhoRef") {
                rho_ref = Some(f.scalar("rhoRef", 0.0));
            }
            if f.has("CpRef") {
                cp_ref = Some(f.scalar("CpRef", 0.0));
            }
            break;
        }
    }
    let rho_ref = match rho_ref {
        Some(v) if v.is_finite() && v > 0.0 => v,
        _ => {
            return Err(Error::Config(format!(
                "{}: the enclosure needs a positive finite `rhoRef` in \
                 constant/physicalProperties - (137.7)'s wall conductivity is \
                 `rhoRef*CpRef*alphaEff` (SPEC-LIT 137.9)",
                case_dir.display()
            )));
        }
    };
    let cp_ref = match cp_ref {
        Some(v) if v.is_finite() && v > 0.0 => v,
        _ => {
            return Err(Error::Config(format!(
                "{}: the enclosure needs a positive finite `CpRef` in \
                 constant/physicalProperties - (137.7)'s wall conductivity is \
                 `rhoRef*CpRef*alphaEff` (SPEC-LIT 137.9)",
                case_dir.display()
            )));
        }
    };
    Ok(Some((cfg, rho_ref * cp_ref)))
}

/// CHR-24 (SPEC-LIT 137.9, (137.7)): the enclosure over this driver's
/// kinematic temperature equation. `ScalarTransport` has no
/// `Energy::k_eff_wall`, so the conductivity the stamp (S50.12) reads is
/// built here from the same `alphaEff` the equation assembles with:
/// `rhoRef*CpRef*(nu/Pr + nut_b/Prt)`, with `nut_b` the boundary `nut`
/// `ScalarTransport::correct` copies.
struct BuoyantEnclosure<'m> {
    e: DriverEnclosure<'m>,
    rho_cp: Scalar,
    alpha_lam: Scalar,
    r_prt: Scalar,
    k_host: Vec<Scalar>,
}

impl<'m> BuoyantEnclosure<'m> {
    /// One exchange: the boundary conductivity of (137.7), then the update -
    /// gather, solve, relax, net flux, broadcast, stamp (S50.12).
    fn exchange(
        &mut self,
        gpu: &Gpu,
        heat: &mut ScalarTransport<'_>,
        nut: &ofgpu::field::GpuScalarField,
    ) -> Result<()> {
        let nut_b = gpu.download(&nut.bf)?;
        for (k, &n) in self.k_host.iter_mut().zip(nut_b.iter()) {
            *k = self.rho_cp * (self.alpha_lam + n * self.r_prt);
        }
        gpu.write(self.e.k_wall_mut(), &self.k_host)?;
        self.e.exchange(gpu, heat.field_mut())
    }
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

/// Named `buoyant_tests` rather than `tests` because `common/mod.rs` is
/// included by `#[path]` and already contributes a `tests` module to this
/// crate.
#[cfg(test)]
mod buoyant_tests {
    use super::*;
    use ofgpu::mesh::PatchInfo;

    fn argv(v: &[&str]) -> Vec<String> {
        std::iter::once("ofgpu-buoyant".to_string())
            .chain(v.iter().map(|s| (*s).to_string()))
            .collect()
    }

    #[test]
    fn defaults_leave_the_steady_path_untouched() {
        let o = parse(&argv(&["case"])).expect("a bare case directory is a valid command line");

        assert!(o.end_time <= 0.0, "no -endTime must mean steady");
        assert_eq!(o.n_correctors, DEFAULT_N_CORRECTORS);
        assert_eq!(o.outer_iters, DEFAULT_OUTER_ITERS);
        assert_eq!(o.backend, BackendPick::Auto);
        assert!(!o.probe_layers);
        assert!(o.do_write);
        assert!(!o.graph);
    }

    #[test]
    fn the_backend_flag_takes_five_names_and_nothing_else() {
        assert_eq!(BackendPick::from_name("auto").expect("auto"), BackendPick::Auto);
        assert_eq!(
            BackendPick::from_name("PBiCGStab").expect("case insensitive"),
            BackendPick::Pbicgstab
        );
        assert_eq!(BackendPick::from_name("fft").expect("fft"), BackendPick::Fft);
        assert_eq!(BackendPick::from_name("amgx").expect("amgx"), BackendPick::Amgx);
        assert_eq!(BackendPick::from_name("GAMG").expect("gamg"), BackendPick::Gamg);
        assert!(BackendPick::from_name("gamgx").is_err());
        assert!(BackendPick::from_name("").is_err());
    }

    #[test]
    fn flags_are_rejected_before_they_reach_the_gpu() {
        assert!(parse(&argv(&["case", "-endTime", "2", "-deltaT", "0.01"])).is_ok());
        assert!(parse(&argv(&["case", "-endTime", "0"])).is_err());
        assert!(parse(&argv(&["case", "-deltaT", "0"])).is_err());
        assert!(parse(&argv(&["case", "-writeInterval", "0"])).is_err());
        assert!(parse(&argv(&["case", "-outerIters", "0"])).is_err());
        assert!(parse(&argv(&["case", "-nCorrectors", "0"])).is_err());
        assert!(parse(&argv(&["case", "-backend", "nope"])).is_err());

        // A graph cannot capture a read-back, and every backend but PBiCGStab
        // performs one inside solve().
        assert!(parse(&argv(&["case", "-graph"])).is_err());
        assert!(parse(&argv(&["case", "-graph", "-fixedIters", "8"])).is_err());
        assert!(parse(&argv(&[
            "case",
            "-graph",
            "-fixedIters",
            "8",
            "-backend",
            "pbicgstab"
        ]))
        .is_ok());
    }

    #[test]
    fn a_time_flag_is_a_number_or_an_error() {
        assert!(parse_time("-deltaT", "0.001").is_ok());
        assert!(parse_time("-endTime", "1e-3").is_ok());
        assert!(parse_time("-deltaT", "").is_err());
        assert!(parse_time("-deltaT", "abc").is_err());
        assert!(parse_time("-deltaT", "nan").is_err());
        assert!(parse_time("-deltaT", "inf").is_err());
    }

    #[test]
    fn write_times_land_on_multiples_of_the_interval() {
        let dt = 0.02;
        let w = 0.5;

        assert!(is_write_time(25.0 * dt, w, dt));
        assert!(!is_write_time(24.0 * dt, w, dt));
        assert!(!is_write_time(26.0 * dt, w, dt));
        assert!(!is_write_time(0.0, w, dt), "t = 0 is the start, never a write");
        assert!(!is_write_time(25.0 * dt, 0.0, dt));
    }

    /// A column of cells, hot at the top, so the probe has a mesh with a known
    /// answer. Only the four fields `stratification` reads are filled in.
    fn column(n: usize) -> HostMesh {
        let mut m = HostMesh { n_cells: n, ..Default::default() };
        m.v = vec![1.0; n];
        m.c = (0..n)
            .map(|k| Vec3::new(0.5, 0.5, k as Scalar + 0.5))
            .collect();
        m.patches = vec![PatchInfo {
            name: "sides".into(),
            type_name: "wall".into(),
            kind: ofgpu::PatchKind::Wall,
            start: 0,
            size: 0,
            nbr_patch: None,
        }];
        m
    }

    /// The measurement the whole driver exists to make: hot on top reads
    /// positive, hot on the bottom reads negative, and uniform reads zero.
    #[test]
    // f32 (F32-17): the uniform upper-third mean misses exactly 400.0
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn the_probe_reports_which_third_is_hotter() {
        let up = Vec3::new(0.0, 0.0, 1.0);
        let t_ref: Scalar = 293.15;
        let hm = column(9);

        // Thirds by cell centre: z in [0.5, 1.5] is lower, [7.5, 8.5] upper.
        let mut hot_top = vec![293.15 as Scalar; 9];
        hot_top[8] = 600.0;
        let l = stratification(&hot_top, &hm, up, t_ref).expect("probe");
        assert!(l.contrast() > 0.0, "hot at the top must read positive: {l:?}");

        let mut hot_bottom = vec![293.15 as Scalar; 9];
        hot_bottom[0] = 600.0;
        let l = stratification(&hot_bottom, &hm, up, t_ref).expect("probe");
        assert!(l.contrast() < 0.0, "hot at the bottom must read negative: {l:?}");

        let uniform = vec![400.0 as Scalar; 9];
        let l = stratification(&uniform, &hm, up, t_ref).expect("probe");
        assert_eq!(l.contrast(), 0.0, "a uniform field is not stratified");
        assert_eq!(l.upper, 400.0);
    }

    /// The weighting is by MASS, not by volume, and at 3.5x the reference
    /// temperature the difference is not academic: a cell at 1000 K carries
    /// less than a third of the mass of one at 293 K.
    #[test]
    fn the_probe_weights_by_mass_and_not_by_volume() {
        let up = Vec3::new(0.0, 0.0, 1.0);
        let t_ref: Scalar = 293.15;
        let hm = column(6);

        // Upper third is cells 4 and 5: one at 1000 K, one at TRef.
        let mut t = vec![t_ref; 6];
        t[5] = 1000.0;

        let l = stratification(&t, &hm, up, t_ref).expect("probe");

        // Volume weighting would give the plain average.
        let by_volume = 0.5 * (t_ref + 1000.0);
        let w_hot = t_ref / 1000.0;
        let by_mass = (t_ref + w_hot * 1000.0) / (1.0 + w_hot);

        assert!(
            (l.upper - by_mass).abs() < 1e-9,
            "expected the mass-weighted {by_mass}, got {}",
            l.upper
        );
        assert!(
            (l.upper - by_volume).abs() > 100.0,
            "mass and volume weighting must differ here, or the test proves nothing"
        );
    }

    /// Gravity decides which way is up, not the z axis. A case lying on its
    /// side must still be probed along its own vertical.
    #[test]
    fn the_probe_follows_gravity_rather_than_the_z_axis() {
        let t_ref: Scalar = 293.15;
        let mut hm = column(9);
        // Lay the column along +x instead.
        hm.c = (0..9)
            .map(|i| Vec3::new(i as Scalar + 0.5, 0.5, 0.5))
            .collect();

        let mut t = vec![t_ref; 9];
        t[8] = 600.0;

        let along_x = stratification(&t, &hm, Vec3::new(1.0, 0.0, 0.0), t_ref).expect("probe");
        assert!(along_x.contrast() > 0.0);

        // Probed along z the whole column is one layer, so both thirds contain
        // every cell and the contrast vanishes - the honest answer for a mesh
        // with no extent along the probe direction, rather than a NaN or an
        // abort.
        let along_z = stratification(&t, &hm, Vec3::new(0.0, 0.0, 1.0), t_ref).expect("probe");
        assert_eq!(along_z.contrast(), 0.0);
        assert_eq!(along_z.upper, along_z.lower);
    }

    #[test]
    fn a_mismatched_field_is_refused_rather_than_indexed() {
        let hm = column(4);
        assert!(stratification(&[300.0, 300.0], &hm, Vec3::new(0.0, 0.0, 1.0), 293.15).is_err());
        assert!(stratification(&[], &column(0), Vec3::new(0.0, 0.0, 1.0), 293.15).is_err());
    }
    // ----------------------------------------------------------------------
    //  SPEC-LIT 13.4.1's standing requirement, for this driver
    // ----------------------------------------------------------------------
    //
    // This driver is INSTANCE 3 - `read_simple_controls`'s own comment
    // records the `div(phi,U)` line that used to read the TURBULENCE
    // equation's entry. The pair test below is what would have caught it,
    // and is now what stops the next one: `gradSchemes/grad(T)` was still
    // unread here after instance 3 was fixed, because a parsing test cannot
    // tell a setting that is read from a setting that is read and dropped.

    use common::knobs::{apply, assert_none_inert, scratch_dir, written_state, Knob, NO_PRE};
    use ofgpu::blockgen::{write_case, CaseKind};

    /// Build a fresh 8x8x8 plume case, apply `k` if `side` is set, run
    /// `ofgpu-buoyant`'s own `parse` + `run`, and return everything it wrote.
    fn run_knob(k: &Knob, side: bool, tag: &str) -> Vec<(String, String)> {
        let dir = scratch_dir(tag);
        let case = dir.join("case");
        write_case(&case, CaseKind::Plume, 8, 8, 8).expect("generate the plume case");
        apply(&case, k, side);

        let args = argv(&[
            case.to_string_lossy().as_ref(),
            "-iters",
            "6",
            "-check",
            "100",
            // The measured backend selector prints a table and can pick a
            // different backend on the two sides of a pair for reasons that
            // have nothing to do with the knob; pinning it is what makes the
            // comparison a comparison of the SETTING.
            "-backend",
            "pbicgstab",
        ]);
        let o = parse(&args).expect("the knob command line must parse");
        run(&o).expect("the knob case must run");

        let out = written_state(&case.join("1"));
        assert!(!out.is_empty(), "the run wrote nothing to compare");
        out
    }

    /// **The standing test SPEC-LIT 13.4.1 requires of every setting this
    /// driver claims to honour.**
    ///
    /// `laplacianSchemes`/`snGradSchemes` is absent for the arithmetic reason
    /// 13.4.1 states as its one admissible exception; it is asserted on the
    /// controls in `sn_grad_for_t_comes_from_the_laplacian_entry`.
    #[test]
    fn every_wired_setting_changes_what_the_run_writes() {
        if Gpu::new(0).is_err() {
            return;
        }
        // T20-BUO-01b: serialised against the -permissive windows of
        // a_control_naming_a_field_the_run_does_not_test_is_refused_by_name.
        let _g = ofgpu::io::contract::permissive_test_guard();

        let cases: Vec<Knob> = vec![
            Knob {
                label: "divSchemes/div(phi,U)",
                file: "system/fvSchemes",
                from: "div(phi,U)       Gauss linearUpwind grad(U);",
                to: "div(phi,U)       Gauss upwind;",
                pre: NO_PRE,
            },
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
            // `grad(U)` is READ by `div(phi,U) Gauss linearUpwind grad(U)`,
            // which the generated case already writes, so this knob turns one
            // entry and one only.
            Knob {
                label: "gradSchemes/grad(U)",
                file: "system/fvSchemes",
                from: "gradSchemes\n{\n    default         Gauss linear;\n}",
                to: "gradSchemes\n{\n    default         Gauss linear;\n    grad(U)         cellLimited Gauss linear 1;\n}",
                pre: NO_PRE,
            },
            // `grad(T)` needs a `div(phi,T)` entry that reads a gradient, so
            // the knob turns both - see the companion controls-level
            // assertion `grad_t_reaches_the_energy_equation_and_not_the_k_equation`.
            Knob {
                label: "gradSchemes/grad(T)",
                file: "system/fvSchemes",
                from: "gradSchemes\n{\n    default         Gauss linear;\n}\n\ndivSchemes\n{\n    default         none;\n    div(phi,U)       Gauss linearUpwind grad(U);\n    div(phi,T)       bounded Gauss upwind;",
                to: "gradSchemes\n{\n    default         Gauss linear;\n    grad(T)         cellLimited Gauss linear 1;\n}\n\ndivSchemes\n{\n    default         none;\n    div(phi,U)       Gauss linearUpwind grad(U);\n    div(phi,T)       Gauss linearUpwind grad(T);",
                pre: NO_PRE,
            },
            Knob {
                label: "relaxationFactors/fields/p",
                file: "system/fvSolution",
                from: "        p               0.3;",
                to: "        p               0.7;",
                pre: NO_PRE,
            },
            Knob {
                label: "relaxationFactors/equations/U",
                file: "system/fvSolution",
                from: "        U               0.7;",
                to: "        U               0.3;",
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
                label: "SIMPLE/nNonOrthogonalCorrectors",
                file: "system/fvSolution",
                from: "    nNonOrthogonalCorrectors 0;",
                to: "    nNonOrthogonalCorrectors 2;",
                pre: NO_PRE,
            },
            Knob {
                label: "SIMPLE/consistent (SIMPLEC)",
                file: "system/fvSolution",
                from: "    nNonOrthogonalCorrectors 0;",
                to: "    nNonOrthogonalCorrectors 0;\n    consistent      yes;",
                pre: NO_PRE,
            },
            Knob {
                label: "solvers/U/tolerance",
                file: "system/fvSolution",
                from: "    U\n    {\n        solver          PBiCGStab;\n        preconditioner  diagonal;\n        tolerance       1e-08;\n        relTol          0.1;",
                to: "    U\n    {\n        solver          PBiCGStab;\n        preconditioner  diagonal;\n        tolerance       1e-02;\n        relTol          0.5;",
                pre: NO_PRE,
            },
            Knob {
                label: "solvers/T/tolerance",
                file: "system/fvSolution",
                from: "    T\n    {\n        solver          PBiCGStab;\n        preconditioner  diagonal;\n        tolerance       1e-08;\n        relTol          0.01;",
                to: "    T\n    {\n        solver          PBiCGStab;\n        preconditioner  diagonal;\n        tolerance       1e-02;\n        relTol          0.5;",
                pre: NO_PRE,
            },
            // SPEC-LIT 13.4.4: the pressure equation's own solver and
            // preconditioner reach `crate::pressure::PbicgstabBackend`
            // through `simple_ctrl.p_solver`, and `relTol 0.01` leaves the
            // two Krylov methods (and the two preconditioners) at different
            // iterates, so the written fields differ. PCG is legal on `p`:
            // the pressure matrix is symmetric, which is why the generated
            // block can ask for DIC at all (SPEC-LIT 8.2, 21).
            Knob {
                label: "solvers/p/solver",
                file: "system/fvSolution",
                from: "    p\n    {\n        solver          PBiCGStab;",
                to: "    p\n    {\n        solver          PCG;",
                pre: NO_PRE,
            },
            Knob {
                label: "solvers/p/preconditioner",
                file: "system/fvSolution",
                from: "    p\n    {\n        solver          PBiCGStab;\n        preconditioner  DIC;",
                to: "    p\n    {\n        solver          PBiCGStab;\n        preconditioner  diagonal;",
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
                label: "constant/physicalProperties TRef",
                file: "constant/physicalProperties",
                from: "TRef            293.15;",
                to: "TRef            353.15;",
                pre: NO_PRE,
            },
            Knob {
                label: "constant/g",
                file: "constant/g",
                from: "(0 0 -9.81)",
                to: "(0 0 -1.62)",
                pre: NO_PRE,
            },
            // SPEC-LIT 38.7. `viscosityModel` has been written into every
            // case `blockgen` generates since that generator existed, and was
            // read by NOTHING until 38 - the sixth instance of the defect
            // this test exists to catch, and the reason it is now two knobs:
            // the model selector itself, and one coefficient OF the selected
            // model, because a reader can wire the selector and still drop
            // the numbers.
            Knob {
                label: "constant/physicalProperties viscosityModel",
                file: "constant/physicalProperties",
                from: "viscosityModel  constant;",
                to: "viscosityModel  powerLaw;\n\nrheology\n{\n    rho             1;\n    K               1.5e-05;\n    n               0.8;\n}",
                pre: NO_PRE,
            },
            // The SAME model on both sides, differing in one coefficient. The
            // block goes in through `pre`, so the pair differs in `n` alone.
            Knob {
                label: "constant/physicalProperties rheology/n",
                file: "constant/physicalProperties",
                from: "    n               0.8;",
                to: "    n               0.5;",
                pre: (
                    "constant/physicalProperties",
                    "viscosityModel  constant;",
                    "viscosityModel  powerLaw;\n\nrheology\n{\n    rho             1;\n    K               1.5e-05;\n    n               0.8;\n}",
                ),
            },
            // SPEC-LIT §41. `RNGkEpsilon` reaches the COUPLED drivers
            // through `registry::build_coupled`, which is a different route
            // from `ofgpu-k-epsilon`'s own dispatch and has to be turned
            // separately. (`realizableKE` is NOT here: §40.5 has no buoyancy
            // production, and a plume case has gravity, so it is refused by
            // name - `a_buoyant_realizable_case_is_refused_by_name` below is
            // that half.)
            Knob {
                label: "RAS/model RNGkEpsilon (SPEC-LIT 41, via build_coupled)",
                file: "constant/momentumTransport",
                from: "    model           kEpsilon;",
                to: "    model           RNGkEpsilon;",
                pre: NO_PRE,
            },
            Knob {
                label: "RAS/alphak (RNGkEpsilon, SPEC-LIT 41.2)",
                file: "constant/momentumTransport",
                from: "    turbulence      on;",
                to: "    turbulence      on;\n    alphak          1.1;",
                pre: (
                    "constant/momentumTransport",
                    "    model           kEpsilon;",
                    "    model           RNGkEpsilon;",
                ),
            },
            Knob {
                label: "constant/physicalProperties nu",
                file: "constant/physicalProperties",
                from: "nu              [0 2 -1 0 0 0 0] 1.5e-05;",
                to: "nu              [0 2 -1 0 0 0 0] 1.5e-04;",
                pre: NO_PRE,
            },
            // SPEC-LIT 121.7. `beta = 1e-4` against the plume's 1173 - 293 K
            // span is `delta_B = 0.088`, JUST inside the 0.1 limit - so the
            // knob changes what the run writes and the guard lets it run.
            Knob {
                label: "constant/physicalProperties buoyancy boussinesq",
                file: "constant/physicalProperties",
                from: "TRef            293.15;",
                to: "TRef            293.15;\nbuoyancy        boussinesq;\nbeta            1e-4;",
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

    /// SPEC-LIT §40.5, the other half of the `RNGkEpsilon` knob above:
    /// `realizableKE` is refused here BY NAME, because a plume case has
    /// gravity and §40 has no buoyancy production.
    ///
    /// Shih et al. specify none. The extension every code uses,
    /// `C_1 (eps/k) C_3 G_b`, presupposes an `epsilon` production
    /// proportional to `G`, and §40's is `C_1 S eps`. Running the model with
    /// `G_b` silently at zero in a 1173 K plume would be a leading-order
    /// omission dressed as a converged answer - so it is an error naming the
    /// models that DO have the term.
    #[test]
    fn a_buoyant_realizable_case_is_refused_by_name() {
        // T20-BUO-01b: serialised against the -permissive windows of
        // a_control_naming_a_field_the_run_does_not_test_is_refused_by_name.
        let _g = ofgpu::io::contract::permissive_test_guard();
        let dir = scratch_dir("realizableBuoyant");
        let case = dir.join("case");
        write_case(&case, CaseKind::Plume, 4, 4, 4).expect("generate the plume case");
        apply(
            &case,
            &Knob {
                label: "RAS/model realizableKE",
                file: "constant/momentumTransport",
                from: "    model           kEpsilon;",
                to: "    model           realizableKE;",
                pre: NO_PRE,
            },
            true,
        );

        let cc = read_case_controls(&case).expect("controls");
        assert!(cc.buoyancy.is_active(), "a plume case must carry gravity");

        let e = ofgpu::models::refuse_realizable_ke_buoyancy(&cc)
            .expect_err("a buoyant realizableKE run must be refused, not run with G_b = 0");
        let m = format!("{e}");
        assert!(m.contains("realizableKE"), "the error must name the setting: {m}");
        assert!(m.contains("RNGkEpsilon"), "and an alternative that HAS the term: {m}");
        assert!(m.contains("40.5"), "and the section that says why: {m}");

        // The same case under RNGkEpsilon is not refused - which is what makes
        // the refusal about §40 and not about buoyancy in general.
        assert!(ofgpu::models::rng_ke_coeffs(&cc).is_ok());
    }

    /// SPEC-LIT 121.7's validity guard on THIS driver: the plume case at
    /// `beta = 1/T_ref` (`delta_B = 880 K / 293.15 K`, about 3)
    /// is refused BEFORE its first iteration, naming the beta key and the
    /// limit.
    #[test]
    fn a_boussinesq_case_past_the_validity_limit_is_refused() {
        if Gpu::new(0).is_err() {
            return;
        }
        // T20-BUO-01b: serialised against the -permissive windows of
        // a_control_naming_a_field_the_run_does_not_test_is_refused_by_name.
        let _g = ofgpu::io::contract::permissive_test_guard();
        let dir = scratch_dir("bousRefused");
        let case = dir.join("case");
        write_case(&case, CaseKind::Plume, 4, 4, 4).expect("generate the plume case");
        apply(
            &case,
            &Knob {
                label: "constant/physicalProperties buoyancy boussinesq past the limit",
                file: "constant/physicalProperties",
                from: "TRef            293.15;",
                to: "TRef            293.15;\nbuoyancy        boussinesq;\nbeta            3.4112e-3;",
                pre: NO_PRE,
            },
            true,
        );

        let args = argv(&[case.to_string_lossy().as_ref(), "-iters", "2", "-check", "100"]);
        let o = parse(&args).expect("the command line must parse");
        let e = run(&o)
            .expect_err("beta*max|T - TRef| is about 3, past the 0.1 limit");
        let m = format!("{e}");
        assert!(m.contains("beta"), "the refusal names the beta key: {m}");
        assert!(m.contains("0.1"), "the refusal names the limit: {m}");
    }

    /// Rule (a) of 13.4.1 on the controls: `gradSchemes/grad(T)` reaches the
    /// ENERGY equation and moves neither the momentum equation's gradient
    /// nor the turbulence equations'. This is the entry that was still
    /// unread here after instance 3 was fixed.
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
        let t_ctrl = read_t_controls(&num, &cc.turb).expect("T controls");
        let simple = read_simple_controls(&case, &cc).expect("SIMPLE controls");

        assert_eq!(t_ctrl.grad_scheme.describe(), "leastSquares");
        assert_eq!(
            simple.momentum.grad_scheme.describe(),
            "Gauss linear",
            "grad(T) must not move the MOMENTUM equation's gradient"
        );
        assert_eq!(
            cc.turb.grad_scheme.describe(),
            "Gauss linear",
            "grad(T) must not move the k/epsilon equations' gradient"
        );
    }

    /// 13.4.1's one admissible exception: `snGrad` vanishes identically on
    /// every mesh `blockgen` builds, so it is asserted on the controls the
    /// solver is CONSTRUCTED from, through the same function `run` calls.
    #[test]
    fn sn_grad_for_t_comes_from_the_laplacian_entry() {
        let dir = scratch_dir("snT");
        let case = dir.join("case");
        write_case(&case, CaseKind::Plume, 4, 4, 4).expect("generate");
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
        let t_ctrl = read_t_controls(&num, &cc.turb).expect("T controls");
        assert_eq!(t_ctrl.sn_grad, ofgpu::fv::SnGradScheme::Uncorrected);
    }

    /// SPEC-LIT 137.9: `read_enclosure` reads an enclosure or refuses one by
    /// name - every rule of the function, in its own order.
    #[test]
    fn an_enclosure_is_read_or_refused_by_name() {
        // T20-BUO-01b: serialised against the -permissive windows of
        // a_control_naming_a_field_the_run_does_not_test_is_refused_by_name.
        let _g = ofgpu::io::contract::permissive_test_guard();
        let dir = scratch_dir("enclosureRead");
        std::fs::create_dir_all(dir.join("constant")).expect("mkdir");
        let rad = dir.join("constant").join("radiationProperties");
        let props = dir.join("constant").join("physicalProperties");
        let zg = [BcKind::ZeroGradient as Label];
        let s2s = [BcKind::S2sWall as Label];
        let no_graph_no_restart = |dir: &Path| read_enclosure(dir, &zg, false, false);
        let want = |e: ofgpu::Error, words: &[&str]| {
            let m = format!("{e}");
            for w in words {
                assert!(m.contains(w), "{w:?} not in: {m}");
            }
        };

        // No dictionary and no radiating face: no enclosure, exactly as
        // before CHR-24.
        assert!(no_graph_no_restart(&dir).expect("nothing stated").is_none());
        // An s2sWall patch with no dictionary is the key that is missing.
        want(
            read_enclosure(&dir, &s2s, false, false).expect_err("row 15"),
            &["s2sWall", "radiationProperties", "137.9"],
        );

        // `radiationModel none` and no radiating face: no enclosure.
        std::fs::write(&rad, "radiationModel none;\n").expect("write");
        assert!(no_graph_no_restart(&dir).expect("none").is_none());

        // A participating medium runs in ofgpu-lowmach, not here.
        std::fs::write(&rad, "radiationModel P1;\nabsorptionCoefficient 1;\n").expect("write");
        want(
            no_graph_no_restart(&dir).expect_err("P1"),
            &["P1", "ofgpu-lowmach", "137.8"],
        );
        std::fs::write(&rad, "radiationModel fvDOM;\nabsorptionCoefficient 1;\nquadrature S4;\n").expect("write");
        want(
            no_graph_no_restart(&dir).expect_err("fvDOM"),
            &["fvDOM", "ofgpu-lowmach", "137.8"],
        );

        // The enclosure's dictionary with no radiating face: nothing radiates.
        std::fs::write(&rad, "radiationModel viewFactor;\nemissivity 0.6;\n").expect("write");
        want(
            no_graph_no_restart(&dir).expect_err("row 14"),
            &["s2sWall", "nothing radiates", "row 14"],
        );

        // With a face radiating, -graph is refused: the exchange reads back
        // every iteration (SPEC-LIT 98.10).
        want(read_enclosure(&dir, &s2s, true, false).expect_err("graph"), &["-graph", "98.10"]);

        // A restart with a relaxed irradiation: the checkpoint has none.
        std::fs::write(&rad, "radiationModel viewFactor;\nemissivity 0.6;\nradiationRelaxation 0.5;\n").expect("write");
        want(
            read_enclosure(&dir, &s2s, false, true).expect_err("restart"),
            &["-restartFrom", "radiationRelaxation"],
        );

        // (137.7)'s two constants, each refused by name, then read.
        std::fs::write(&rad, "radiationModel viewFactor;\nemissivity 0.6;\n").expect("write");
        want(read_enclosure(&dir, &s2s, false, false).expect_err("no rhoRef"), &["rhoRef", "137.9"]);
        std::fs::write(&props, "rhoRef 1.2;\n").expect("write");
        want(read_enclosure(&dir, &s2s, false, false).expect_err("no CpRef"), &["CpRef", "137.9"]);
        std::fs::write(&props, "rhoRef -1;\nCpRef 1005;\n").expect("write");
        want(read_enclosure(&dir, &s2s, false, false).expect_err("rhoRef < 0"), &["rhoRef", "137.9"]);
        std::fs::write(&props, "rhoRef 1.2;\nCpRef 0;\n").expect("write");
        want(read_enclosure(&dir, &s2s, false, false).expect_err("CpRef = 0"), &["CpRef", "137.9"]);

        // The happy read: the configuration and rhoRef*CpRef.
        std::fs::write(&props, "rhoRef 1.2;\nCpRef 1005;\n").expect("write");
        let (cfg, rho_cp) =
            read_enclosure(&dir, &s2s, false, false).expect("reads").expect("some");
        assert_eq!(cfg.emissivity, 0.6);
        assert_eq!(rho_cp, 1.2 * 1005.0, "rhoRef*CpRef, computed the same way");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **CHR-24 (SPEC-LIT 137.9).** The plume case's ceiling is the one
    /// `s2sWall` patch, the enclosure closed by `ambientTemperature 400` -
    /// §49.6's black surface. Nothing else radiates, the ceiling is coplanar,
    /// so every face sees the closure alone and each face's net flux
    /// `eps (sigma T0^4 - H)` is §50.11's parallel-plate closed form against
    /// 400 K - and, at `e2 = 1`, the concentric one at any area ratio. The
    /// enclosure's own power balance closes to the tolerance.
    #[test]
    // f32 (VAL-81): face 320 flux -127.7194 against the closed form -127.7177 in f32
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn buoyant_s2s_parallel_plates() {
        if Gpu::new(0).is_err() {
            return;
        }
        let dir = scratch_dir("s2sPlates");
        let case = dir.join("case");
        write_case(&case, CaseKind::Plume, 8, 8, 8).expect("generate the plume case");
        // The ceiling is the one radiating patch.
        let t_path = case.join("0/T");
        let text = std::fs::read_to_string(&t_path).expect("0/T");
        let (head, tail) = text.split_once("ceiling").expect("the ceiling patch is named");
        std::fs::write(&t_path, format!("{head}ceiling{}", tail.replacen("zeroGradient", "s2sWall", 1)))
            .expect("rewrite 0/T");
        // (137.7)'s two constants, and §51.1's dictionary.
        let mut props = std::fs::read_to_string(case.join("constant/physicalProperties")).expect("physicalProperties");
        props.push_str("\nrhoRef 1.2;\nCpRef 1005;\n");
        std::fs::write(case.join("constant/physicalProperties"), props).expect("append rhoRef/CpRef");
        std::fs::write(
            case.join("constant").join("radiationProperties"),
            "FoamFile { version 2.0; format ascii; class dictionary; object radiationProperties; }\n\
             radiationModel viewFactor;\nemissivity 0.6;\nambientTemperature 400;\n",
        )
        .expect("write radiationProperties");

        let args = argv(&[
            case.to_string_lossy().as_ref(),
            "-iters",
            "3",
            "-check",
            "100",
            "-backend",
            "pbicgstab",
        ]);
        let o = parse(&args).expect("the command line parses");
        let rep = run_report(&o).expect("the run ends").expect("the enclosure ran");

        assert_eq!(rep.faces.len(), 64, "the 8 x 8 ceiling");
        assert!(rep.updates >= 3, "one exchange per outer iteration, {}", rep.updates);
        assert!(rep.faces.iter().all(|f| f.t0 > 0.0), "every face temperature is positive");

        let tol = if std::mem::size_of::<Scalar>() == 4 { 1e-5 } else { 1e-10 };
        let raw = read_poly_mesh(&case).expect("polyMesh");
        let hm = build_host_mesh(&raw).expect("host mesh");
        let ceil = hm.patches.iter().find(|p| p.name == "ceiling").expect("the ceiling patch");
        let a_ceiling: f64 = (ceil.start..ceil.start + ceil.size).map(|bf| f64::from(hm.b_mag_sf[bf])).sum();
        // The fluid box's whole boundary: the ceiling against every face of
        // it, as §98.9(b)(3)'s interface against its box.
        let a_boundary: f64 = hm.b_mag_sf.iter().map(|&a| f64::from(a)).sum();
        let mut worst = 0.0f64;
        for f in &rep.faces {
            let q = f64::from(f.emissivity)
                * (f64::from(ofgpu::radiation::SIGMA_SB) * f64::from(f.t0).powi(4) - f64::from(f.irradiation));
            let closed = ofgpu::s2s::parallel_plate_flux(f.t0, 400.0, f.emissivity, 1.0);
            let concentric = ofgpu::s2s::concentric_flux(
                f.t0,
                400.0,
                f.emissivity,
                1.0,
                (a_ceiling / a_boundary) as Scalar,
            );
            assert!(
                (f64::from(q) - f64::from(closed)).abs() <= tol * f64::from(closed).abs(),
                "face {}: {q} vs parallel-plate {closed}",
                f.bf
            );
            assert!(
                (f64::from(q) - f64::from(concentric)).abs() <= tol * f64::from(concentric).abs(),
                "face {}: {q} vs concentric {concentric}",
                f.bf
            );
            worst = worst.max((f64::from(q) - f64::from(closed)).abs() / f64::from(closed).abs());
        }
        println!("buoyant_s2s_parallel_plates: worst relative flux error {worst:.3e}");
        assert!(
            f64::from(rep.net_power).abs() <= tol * f64::from(rep.gross_power),
            "the enclosure's power balance: net {} vs gross {}",
            rep.net_power,
            rep.gross_power
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **SPEC-LIT 120.7's driver gate.** The outlet is where a buoyant case
    /// names a pressure, and the knob turns the case's own `fixedValue` of a
    /// static `p uniform 0` into `prghPressure` of the same static `p`:
    /// (120.7b) writes `p - rho_f (g . x_f)` there, which is NOT 0 unless the
    /// patch sits on the `g . x = 0` plane - so the two runs' `p` levels
    /// differ, and both must run to the end without a refusal, in the
    /// kinematic form this driver passes (`rho_b = None`). The refusals by
    /// name are `tests/bc_buoyant_pressure.rs`'s.
    #[test]
    fn prgh_pressure_on_the_outlet_changes_what_the_run_writes() {
        if Gpu::new(0).is_err() {
            return;
        }
        let k = Knob {
            label: "0/p outlet prghPressure",
            file: "0/p",
            from: "    outlet\n    {\n        type            fixedValue;\n        value           uniform 0;\n    }",
            to: "    outlet\n    {\n        type            prghPressure;\n        p               uniform 0;\n    }",
            pre: NO_PRE,
        };
        assert_ne!(
            run_knob(&k, false, "prghoa"),
            run_knob(&k, true, "prghob"),
            "prghPressure on the outlet wrote the same run as a plain \
             fixedValue of the same static pressure"
        );
    }

    // ------------------------------------------------------------------
    //  T20-TRB-02a: SpalartAllmaras without gravity (SPEC-LIT 58.1, 56.7)
    // ------------------------------------------------------------------

    /// The generated 4 x 4 x 4 plume (whose `0/nuTilda` is `cases/plumeB`'s
    /// set on the generated patch names: internal 4.5e-05, every wall
    /// `fixedValue 0`, the inlet `fixedValue 4.5e-05`, the outlet
    /// `zeroGradient`) with `constant/g` at (0 0 0) and `RAS/model`
    /// SpalartAllmaras; `lowre_nut` rewrites every `nutkWallFunction` in
    /// `0/nut` to `nutLowReWallFunction`.
    fn trb02_sa_plume(tag: &str, lowre_nut: bool) -> PathBuf {
        let case = scratch_dir(tag).join("case");
        write_case(&case, CaseKind::Plume, 4, 4, 4).expect("generate the plume case");
        apply(
            &case,
            &Knob {
                label: "constant/g zero",
                file: "constant/g",
                from: "(0 0 -9.81)",
                to: "(0 0 0)",
                pre: NO_PRE,
            },
            true,
        );
        apply(
            &case,
            &Knob {
                label: "RAS/model",
                file: "constant/momentumTransport",
                from: "    model           kEpsilon;",
                to: "    model           SpalartAllmaras;",
                pre: NO_PRE,
            },
            true,
        );
        let nt = std::fs::read_to_string(case.join("0").join("nuTilda")).expect("0/nuTilda");
        assert!(nt.contains("internalField   uniform 4.5e-05;"), "{nt}");
        if lowre_nut {
            let p = case.join("0").join("nut");
            let text = std::fs::read_to_string(&p).expect("0/nut");
            assert!(text.contains("nutkWallFunction"), "the generated nut names no nutkWallFunction");
            std::fs::write(&p, text.replace("nutkWallFunction", "nutLowReWallFunction")).expect("write 0/nut");
        }
        case
    }

    fn trb02_run(case: &Path) -> Result<()> {
        let args = argv(&[case.to_string_lossy().as_ref(), "-iters", "2", "-check", "100"]);
        let o = parse(&args).expect("the command line must parse");
        run(&o).map(|_| ())
    }

    /// T-D1 (T20-TRB-02a D1): a gravity-free SA case runs on its own
    /// `0/nuTilda`, not on zeros.
    #[test]
    fn an_sa_case_without_gravity_runs_on_its_nu_tilda_file() {
        if Gpu::new(0).is_err() {
            return;
        }
        let case = trb02_sa_plume("trb02_d1", true);
        trb02_run(&case).expect("the gravity-free SA plume runs");
        let last = std::fs::read_dir(&case)
            .expect("case dir")
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                n.parse::<f64>().ok().filter(|t| *t > 0.0).map(|t| (t, e.path()))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .expect("a written time directory")
            .1;
        let nt = read_scalar_field(&last.join("nuTilda"), 64).expect("the written nuTilda").internal;
        let min = nt.iter().fold(Scalar::INFINITY, |a, &b| a.min(b));
        println!("T-D1: written nuTilda min {min:e}");
        assert!(min > 0.0 as Scalar, "nuTilda min {min:e}");
    }

    /// T-D2 (T20-TRB-02a D6, R4): the generated standard row's
    /// `nutkWallFunction` is refused under SpalartAllmaras by name.
    #[test]
    fn an_sa_case_with_a_k_based_nut_wall_function_is_refused() {
        if Gpu::new(0).is_err() {
            return;
        }
        // T20-BUO-01b: serialised against the -permissive windows of
        // a_control_naming_a_field_the_run_does_not_test_is_refused_by_name.
        let _g = ofgpu::io::contract::permissive_test_guard();
        let case = trb02_sa_plume("trb02_d2", false);
        let e = trb02_run(&case).expect_err("nutkWallFunction under SA must be refused").to_string();
        assert!(e.contains("nutkWallFunction") && e.contains("SpalartAllmaras"), "{e}");
    }

    /// T-D3 (T20-TRB-02a D2): an SA case without `0/nuTilda` is refused by
    /// the existing "has no <field> field" text.
    #[test]
    fn an_sa_case_without_a_nu_tilda_file_is_refused_by_name() {
        if Gpu::new(0).is_err() {
            return;
        }
        // T20-BUO-01b: serialised against the -permissive windows of
        // a_control_naming_a_field_the_run_does_not_test_is_refused_by_name.
        let _g = ofgpu::io::contract::permissive_test_guard();
        let case = trb02_sa_plume("trb02_d3", true);
        std::fs::remove_file(case.join("0").join("nuTilda")).expect("remove 0/nuTilda");
        let e = trb02_run(&case).expect_err("an SA case without 0/nuTilda must be refused").to_string();
        assert!(e.contains("has no nuTilda field"), "{e}");
    }

    /// T-B10 (T20-TRB-04b, SPEC-LIT 162.5): the generated 4 x 4 x 4 plume,
    /// gravity on, as an LES kEqn case (`simulationType LES; LES { model
    /// kEqn; }`, Euler under PIMPLE, deltaT 0.01) reads its `0/k`, runs 2 steps and writes
    /// a finite `k` that is positive somewhere.
    #[test]
    fn an_les_keqn_case_directory_reads_and_writes_k() {
        if Gpu::new(0).is_err() {
            return;
        }
        let case = scratch_dir("trb04b_b10").join("case");
        write_case(&case, CaseKind::Plume, 4, 4, 4).expect("generate the plume case");
        for (file, from, to) in [
            ("system/fvSchemes", "default         steadyState;", "default         Euler;"),
            ("system/controlDict", "deltaT          1;", "deltaT          0.01;"),
            (
                "system/fvSolution",
                "SIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n}",
                "PIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n    nOuterCorrectors 1;\n    nCorrectors 2;\n}",
            ),
        ] {
            apply(&case, &Knob { label: file, file, from, to, pre: NO_PRE }, true);
        }
        let mt = case.join("constant").join("momentumTransport");
        let text = std::fs::read_to_string(&mt).expect("momentumTransport");
        let head = text.split("simulationType").next().expect("a header");
        std::fs::write(
            &mt,
            format!("{head}simulationType  LES;\n\nLES\n{{\n    model           kEqn;\n    delta           cubeRootVol;\n}}\n"),
        )
        .expect("write momentumTransport");
        assert!(case.join("0").join("k").exists(), "the generated plume has no 0/k");

        trb02_run(&case).expect("the LES kEqn plume runs");
        let last = std::fs::read_dir(&case)
            .expect("case dir")
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                n.parse::<f64>().ok().filter(|t| *t > 0.0).map(|t| (t, e.path()))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .expect("a written time directory")
            .1;
        let k = read_scalar_field(&last.join("k"), 64).expect("the written k").internal;
        let max = k.iter().fold(Scalar::NEG_INFINITY, |a, &b| a.max(b));
        println!("T-B10: written k max {max:e} at {}", last.display());
        assert!(k.iter().all(|v| v.is_finite()), "k {k:?}");
        assert!(max > 0.0 as Scalar, "k max {max:e}");
    }

    /// T-A4 (D17-U01a, SPEC-LIT 8.5): the generated closed cavity pins p at cell 0, so a stated
    /// `pRefCell 3; pRefValue 1e5;` that would move that level is refused by name (R-U2); a reference that states
    /// the solver's own level (`pRefCell 0; pRefValue 0;`) runs.
    #[test]
    fn a_pressure_reference_in_a_pinned_run_is_refused_by_name() {
        if Gpu::new(0).is_err() {
            return;
        }
        // T20-BUO-01b: serialised against the -permissive windows of
        // a_control_naming_a_field_the_run_does_not_test_is_refused_by_name.
        let _g = ofgpu::io::contract::permissive_test_guard();
        let from = "SIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n}";
        let mut cases = Vec::new();
        for (tag, to) in [
            ("u01a_a4_ref", "SIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n    pRefCell 3;\n    pRefValue 1e5;\n}"),
            ("u01a_a4_own", "SIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n    pRefCell 0;\n    pRefValue 0;\n}"),
        ] {
            let case = scratch_dir(tag).join("case");
            write_case(&case, CaseKind::Cavity, 8, 8, 1).expect("generate the cavity case");
            apply(&case, &Knob { label: "SIMPLE pRef", file: "system/fvSolution", from, to, pre: NO_PRE }, true);
            cases.push(case);
        }
        let e = trb02_run(&cases[0]).expect_err("pRefCell 3 in a pinned run must be refused");
        assert!(matches!(e, Error::Refused(_)), "{e:?}");
        let e = e.to_string();
        assert!(e.contains("SIMPLE/pRefCell") && e.contains("\"3\"") && e.contains("cell 0"), "{e}");
        trb02_run(&cases[1]).expect("pRefCell 0; pRefValue 0; states the solver's own level and runs");
    }

    /// T-B4 (D17-U01b, SPEC-LIT 56.7): the SA plume as a SpalartAllmarasDDES hybrid (Euler under PIMPLE,
    /// `div(phi,U)` Gauss linear) gets A154's refusal for its generated `nutkWallFunction` walls; the same case with
    /// `nutLowReWallFunction` runs.
    #[test]
    fn a_buoyant_hybrid_sa_with_a_k_based_nut_wall_is_refused() {
        if Gpu::new(0).is_err() {
            return;
        }
        // T20-BUO-01b: serialised against the -permissive windows of
        // a_control_naming_a_field_the_run_does_not_test_is_refused_by_name.
        let _g = ofgpu::io::contract::permissive_test_guard();
        let mut cases = Vec::new();
        for (tag, lowre) in [("u01b_b4_nutk", false), ("u01b_b4_lowre", true)] {
            let case = trb02_sa_plume(tag, lowre);
            for (file, from, to) in [
                ("system/fvSchemes", "default         steadyState;", "default         Euler;"),
                ("system/fvSchemes", "div(phi,U)       Gauss linearUpwind grad(U);", "div(phi,U)       Gauss linear;"),
                ("system/controlDict", "deltaT          1;", "deltaT          0.01;"),
                (
                    "system/fvSolution",
                    "SIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n}",
                    "PIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n    nOuterCorrectors 1;\n    nCorrectors 2;\n}",
                ),
            ] {
                apply(&case, &Knob { label: file, file, from, to, pre: NO_PRE }, true);
            }
            let mt = case.join("constant").join("momentumTransport");
            let text = std::fs::read_to_string(&mt).expect("momentumTransport");
            let head = text.split("simulationType").next().expect("a header");
            std::fs::write(&mt, format!("{head}simulationType  LES;\n\nLES\n{{\n    model           SpalartAllmarasDDES;\n}}\n"))
                .expect("write momentumTransport");
            cases.push(case);
        }
        let e = trb02_run(&cases[0]).expect_err("nutkWallFunction under SpalartAllmarasDDES must be refused").to_string();
        assert!(
            e.contains("nutkWallFunction") && e.contains("SpalartAllmaras") && e.contains("nutLowReWallFunction"),
            "{e}"
        );
        trb02_run(&cases[1]).expect("the hybrid with nutLowReWallFunction walls runs");
    }

    // ------------------------------------------------------------------
    //  T20-BUO-01a: -graph and the solves a graph cannot hold
    // ------------------------------------------------------------------

    /// The generated plume's `p` block head, as `write_case` writes it.
    const BUO01_P_BLOCK: &str =
        "    p\n    {\n        solver          PBiCGStab;\n        preconditioner  DIC;\n";

    /// The generated 8 x 8 x 8 plume with its `p` block head replaced by
    /// `p_to` (when given) and `RAS/model` set to `model` (when given).
    fn buo01_plume(tag: &str, p_to: Option<&str>, model: Option<&str>) -> PathBuf {
        let case = scratch_dir(tag).join("case");
        write_case(&case, CaseKind::Plume, 8, 8, 8).expect("generate the plume case");
        if let Some(to) = p_to {
            let fs = case.join("system").join("fvSolution");
            let text = std::fs::read_to_string(&fs).expect("fvSolution");
            assert_eq!(text.matches(BUO01_P_BLOCK).count(), 1, "the generated p block moved");
            std::fs::write(&fs, text.replace(BUO01_P_BLOCK, to)).expect("write fvSolution");
        }
        if let Some(m) = model {
            let mt = case.join("constant").join("momentumTransport");
            let text = std::fs::read_to_string(&mt).expect("momentumTransport");
            let from = "    model           kEpsilon;";
            assert_eq!(text.matches(from).count(), 1, "the generated model line moved");
            std::fs::write(&mt, text.replace(from, &format!("    model           {m};"))).expect("write");
        }
        case
    }

    fn buo01_run(case: &Path, extra: &[&str]) -> Result<()> {
        let mut v = vec![case.to_string_lossy().to_string()];
        v.extend(extra.iter().map(|s| (*s).to_string()));
        let refs: Vec<&str> = v.iter().map(String::as_str).collect();
        let o = parse(&argv(&refs))?;
        run(&o).map(|_| ())
    }

    /// Every numeric time directory the run left, sorted by name.
    fn buo01_times(case: &Path) -> Vec<String> {
        let mut t: Vec<String> = std::fs::read_dir(case)
            .expect("case dir")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.parse::<f64>().is_ok())
            .collect();
        t.sort();
        t
    }

    fn buo01_rg1_solver(e: &str) -> String {
        format!("-graph: solvers/{e}/solver PCG checks that the matrix is symmetric before every solve with a device-to-host copy (SPEC-LIT 8.2), and a CUDA graph cannot record it (SPEC-LIT 81.3, 113.2). Alternative: solvers/{e}/solver PBiCGStab, or run without -graph.")
    }

    fn buo01_rg1_precon(e: &str) -> String {
        format!("-graph: solvers/{e}/preconditioner DIC checks that the matrix is symmetric before every solve with a device-to-host copy (SPEC-LIT 21), and a CUDA graph cannot record it (SPEC-LIT 81.3, 113.2). Alternative: solvers/{e}/preconditioner DILU, the asymmetric form of the same factorisation, which runs no check, or run without -graph.")
    }

    const BUO01_RG1_GAMG_SOLVER: &str = "-graph: solvers/p/solver GAMG builds its hierarchy from a host copy of the pressure matrix on every solve (SPEC-LIT 141.7), and a CUDA graph cannot record it (SPEC-LIT 81.3, 113.2). Alternative: solvers/p/solver PBiCGStab with preconditioner DILU, or run without -graph.";
    const BUO01_RG1_GAMG_PRECON: &str = "-graph: solvers/p/preconditioner GAMG builds its hierarchy from a host copy of the pressure matrix on every solve (SPEC-LIT 141.7), and a CUDA graph cannot record it (SPEC-LIT 81.3, 113.2). Alternative: solvers/p/preconditioner DILU, or run without -graph.";

    /// T-A1 (T20-BUO-01a, a guard): with `p` on DILU every captured solve
    /// runs no symmetry check, and `-graph` replays the per-launch run byte
    /// for byte - transient at two and one outer passes, steady, and once
    /// under kOmegaSST.
    #[test]
    fn the_graph_replay_is_the_per_launch_run() {
        if Gpu::new(0).is_err() {
            return;
        }
        let dilu = "    p\n    {\n        solver          PBiCGStab;\n        preconditioner  DILU;\n";
        let t = ["-endTime", "0.4", "-deltaT", "0.05"];
        let modes: [(&str, Option<&str>, Vec<&str>, &str); 4] = [
            ("t2", None, [&t[..], &["-outerIters", "2"][..]].concat(), "0.4"),
            ("t1", None, [&t[..], &["-outerIters", "1"][..]].concat(), "0.4"),
            ("s", None, vec!["-iters", "8"], "1"),
            ("sst_t2", Some("kOmegaSST"), [&t[..], &["-outerIters", "2"][..]].concat(), "0.4"),
        ];
        for (tag, model, flags, last) in modes {
            let mut written = Vec::new();
            for graph in [false, true] {
                let case = buo01_plume(&format!("buo01_ta1_{tag}_{graph}"), Some(dilu), model);
                let mut args = flags.clone();
                args.extend(["-fixedIters", "3", "-backend", "pbicgstab"]);
                if graph {
                    args.push("-graph");
                }
                buo01_run(&case, &args).unwrap_or_else(|e| panic!("{tag} graph {graph}: {e}"));
                let w = written_state(&case.join(last));
                assert!(w.iter().any(|(n, _)| n == "phi"), "{tag}: no phi in {last}/");
                written.push(w);
            }
            assert!(written[0] == written[1], "{tag}: the graph replay differs from the per-launch run");
            println!("T-A1 {tag}: {} files of {last}/ byte-identical", written[0].len());
        }
    }

    /// T-A2 (T20-BUO-01a, R-G1; ADDENDUM 2's GAMG rows - the brief's
    /// `graph_refuses_a_symmetry_checked_solve_by_name`, renamed): `-graph`
    /// with a captured solve that reads back is refused by its entry's name
    /// before any step, so no time directory but `0` is written.
    #[test]
    fn graph_refuses_a_solve_a_graph_cannot_hold_by_name() {
        if Gpu::new(0).is_err() {
            return;
        }
        let flags = [
            "-endTime", "0.4", "-deltaT", "0.05", "-writeInterval", "0.05", "-fixedIters", "3", "-graph",
            "-backend", "pbicgstab",
        ];
        let head = |s: &str, p: &str| format!("    p\n    {{\n        solver          {s};\n{p}");
        let pre = |p: &str| format!("        preconditioner  {p};\n");
        let rows: [(&str, Option<String>, String); 6] = [
            ("a", None, buo01_rg1_precon("p")),
            ("b", Some(head("PCG", &pre("diagonal"))), buo01_rg1_solver("p")),
            ("d", Some(head("GAMG", "")), BUO01_RG1_GAMG_SOLVER.to_string()),
            ("e", Some(head("PBiCGStab", &pre("GAMG"))), BUO01_RG1_GAMG_PRECON.to_string()),
            ("f", Some(head("PCG", &pre("GAMG"))), buo01_rg1_solver("p")),
            ("g", None, "-graph needs -backend pbicgstab".to_string()),
        ];
        for (row, p_to, want) in rows {
            let case = buo01_plume(&format!("buo01_ta2_{row}"), p_to.as_deref(), None);
            let mut args = flags.to_vec();
            if row == "g" {
                *args.last_mut().expect("flags") = "gamg";
            }
            let err = buo01_run(&case, &args).expect_err(&format!("row {row} must be refused"));
            match (row, err) {
                ("g", Error::Config(m)) => assert!(m.starts_with(&want), "row g: {m}"),
                (_, Error::Config(m)) => assert_eq!(m, want, "row {row}"),
                (_, other) => panic!("row {row}: expected Error::Config, got {other}"),
            }
            assert_eq!(buo01_times(&case), vec!["0".to_string()], "row {row} wrote a time directory");
        }

        // (c) host rows on the helper.
        let sc = |solver: LinearSolverKind, precon: Preconditioner| SolverControls {
            solver,
            precon,
            ..SolverControls::default()
        };
        let (pb, pcg, gamg) = (LinearSolverKind::PBiCGStab, LinearSolverKind::PCG, LinearSolverKind::Gamg);
        let (diag, dic, gp) = (Preconditioner::Diagonal, Preconditioner::Dic, Preconditioner::Gamg);
        let d = sc(pb, diag);
        let msg = |e: Result<()>| match e {
            Err(Error::Config(m)) => m,
            other => panic!("expected Error::Config, got {other:?}"),
        };
        let t_dic = sc(pb, dic);
        assert_eq!(
            msg(refuse_graph_symmetry(&[("p", &d), ("U", &d), ("k", &d), ("epsilon", &d), ("T", &t_dic)])),
            buo01_rg1_precon("T")
        );
        refuse_graph_symmetry(&[("p", &d), ("U", &d), ("k", &d), ("omega", &d), ("T", &d)]).expect("all diagonal");
        let both = sc(pcg, dic);
        assert_eq!(msg(refuse_graph_symmetry(&[("p", &d), ("nuTilda", &both)])), buo01_rg1_solver("nuTilda"));
        let (pg_s, pg_p, pcg_g) = (sc(gamg, diag), sc(pb, gp), sc(pcg, gp));
        assert_eq!(msg(refuse_graph_symmetry(&[("p", &pg_s)])), BUO01_RG1_GAMG_SOLVER);
        assert_eq!(msg(refuse_graph_symmetry(&[("p", &pg_p)])), BUO01_RG1_GAMG_PRECON);
        assert_eq!(msg(refuse_graph_symmetry(&[("p", &pcg_g)])), buo01_rg1_solver("p"));
        refuse_graph_symmetry(&[("p", &d), ("U", &pg_s), ("T", &pg_p)]).expect("GAMG off p is not R-G1's");
        // SPEC-LIT 20.18 (SPD-03).
        let e = msg(refuse_graph_symmetry(&[("p", &sc(pb, Preconditioner::CartesianMg))]));
        assert!(["-graph", "solvers/p/preconditioner cartesianMG", "DILU"].iter().all(|w| e.contains(w)), "{e}");
    }

    // ------------------------------------------------------------------
    //  T20-BUO-01b: residualControl names, and R-FX
    // ------------------------------------------------------------------

    /// Replace `from` (asserted present once) by `to` in `case/file`.
    fn buo01b_edit(case: &Path, file: &str, from: &str, to: &str) {
        let p = case.join(file);
        let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(text.matches(from).count(), 1, "{file}: {from:?}");
        std::fs::write(&p, text.replace(from, to)).unwrap_or_else(|e| panic!("{file}: {e}"));
    }

    /// The probe's fixtures (`buo01/make_cases*.py`) on the generated 8^3
    /// plume: `kind` "ke" as generated (kEpsilon, gravity on), "sa"
    /// `make_cases.py`'s `sa_case` (g 0, every `0/nut` patch `calculated`
    /// 0, SpalartAllmaras), "lam" `simulationType laminar;`; with
    /// `SIMPLE/residualControl { <rc> }` when given.
    fn buo01b_case(tag: &str, kind: &str, rc: Option<&str>) -> PathBuf {
        let case = buo01_plume(tag, None, (kind == "sa").then_some("SpalartAllmaras"));
        if kind == "sa" {
            buo01b_edit(&case, "constant/g", "(0 0 -9.81)", "(0 0 0)");
            let p = case.join("0").join("nut");
            let s = std::fs::read_to_string(&p).expect("0/nut");
            let i = s.find("boundaryField").expect("0/nut boundaryField");
            let body: String = ["ceiling", "floor", "inlet", "outlet", "wallXMin", "wallYMax", "wallYMin"]
                .iter()
                .map(|n| format!("    {n}\n    {{\n        type            calculated;\n        value           uniform 0;\n    }}\n"))
                .collect();
            std::fs::write(&p, format!("{}boundaryField\n{{\n{body}}}\n", &s[..i])).expect("write 0/nut");
        }
        if kind == "lam" {
            buo01b_edit(&case, "constant/momentumTransport", "simulationType  RAS;", "simulationType  laminar;");
        }
        if let Some(body) = rc {
            buo01b_edit(
                &case,
                "system/fvSolution",
                "SIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n}",
                &format!("SIMPLE\n{{\n    nNonOrthogonalCorrectors 0;\n    residualControl\n    {{\n        {body}\n    }}\n}}"),
            );
        }
        case
    }

    /// `unsupported_note`'s assembled strict text (the caller holds
    /// `permissive_test_guard` with the flag off).
    fn buo01b_assembled(value: &str, note: &str, fallback: &str) -> String {
        match ofgpu::io::contract::unsupported_note("residualControl", value, &[], note, fallback, ()) {
            Err(Error::Refused(m)) => m,
            other => panic!("expected the strict refusal, got {other:?}"),
        }
    }

    const BUO01B_FALLBACK_STEADY: &str = "the matching every run before took (the run level tests the entry against U, p, k, epsilon or omega, and T, where k and epsilon carry SpalartAllmaras's nu~ residual or a laminar run's zeros, and the PIMPLE outer correctors against U, Ux, Uy, Uz and p)";
    const BUO01B_FALLBACK_TRANSIENT: &str = "the matching every run before took (the PIMPLE outer correctors test the entry against U, Ux, Uy, Uz and p, and nothing else tests it)";

    /// R-RC1: `value` as `{key} {tol:e}`, `tested` comma-separated.
    fn buo01b_rrc1(value: &str, key: &str, tested: &str, transient: bool) -> String {
        let fb = if transient { BUO01B_FALLBACK_TRANSIENT } else { BUO01B_FALLBACK_STEADY };
        buo01b_assembled(
            value,
            &format!("\"{key}\" names no field this ofgpu-buoyant run tests; it tests {tested} (SPEC-LIT 13.4, 14)"),
            fb,
        )
    }

    /// R-RC2 in a transient run.
    fn buo01b_rrc2(value: &str, name: &str) -> String {
        buo01b_assembled(
            value,
            &format!("in a transient run ofgpu-buoyant tests residualControl inside the PIMPLE outer correctors, which report U, Ux, Uy, Uz and p, so \"{name}\" would never be tested (SPEC-LIT 14)"),
            BUO01B_FALLBACK_TRANSIENT,
        )
    }

    /// R-FX (ADDENDUM 1, `ofgpu-plume`'s text).
    fn buo01b_rfx(value: &str) -> String {
        buo01b_assembled(
            value,
            "-fixedIters leaves every initial residual at zero (SolverControls::report_residuals is off), so a residual test would be met on the second iteration of any run. Drop -fixedIters, or drop residualControl and stop on -iters",
            "no residual-based stopping - the run ends on -iters/-endTime",
        )
    }

    const BUO01B_STEADY: [&str; 6] = ["-iters", "300", "-check", "1", "-backend", "pbicgstab"];
    const BUO01B_TRANSIENT: [&str; 6] = ["-endTime", "0.1", "-deltaT", "0.05", "-backend", "pbicgstab"];

    /// A `-permissive` run, the flag off after (`contract::reset_warnings`
    /// and `warned` are the library's `cfg(test)` helpers, out of a bin
    /// test's reach).
    fn buo01b_permissive(case: &Path, flags: &[&str]) -> Result<()> {
        let mut args = flags.to_vec();
        args.push("-permissive");
        let r = buo01_run(case, &args);
        ofgpu::io::contract::set_permissive(false);
        r
    }

    /// The final directory's files, asserted non-empty.
    fn buo01b_written(case: &Path, dir: &str) -> Vec<(String, String)> {
        let w = written_state(&case.join(dir));
        assert!(w.iter().any(|(n, _)| n == "U"), "{}: no U in {dir}/", case.display());
        w
    }

    /// T-B1 (T20-BUO-01b DB2): SA's single residual is tested as `nuTilda`,
    /// so `nuTilda 0.1` stops the steady run at unit 20 - its written fields
    /// are the same case's run `-iters 20 -check 1` without a control.
    #[test]
    fn a_spalart_allmaras_case_is_stopped_by_its_nu_tilda_control() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        let rc = buo01b_case("buo01b_tb1_rc", "sa", Some("nuTilda 0.1;"));
        buo01_run(&rc, &BUO01B_STEADY).expect("the SA run with nuTilda 0.1");
        let twenty = buo01b_case("buo01b_tb1_20", "sa", None);
        buo01_run(&twenty, &["-iters", "20", "-check", "1", "-backend", "pbicgstab"]).expect("SA -iters 20");
        assert!(
            buo01b_written(&rc, "1") == buo01b_written(&twenty, "1"),
            "T-B1: the nuTilda 0.1 run did not stop at unit 20"
        );
    }

    /// T-B2 (T20-BUO-01b DB3, ADDENDUM 1 AD3; DRIVER NOTE for -permissive):
    /// a key naming a field the run does not test is refused by name (R-RC1,
    /// R-RC2) before any step; under `-fixedIters` any control is R-FX
    /// first; `-permissive` keeps today's run.
    #[test]
    fn a_control_naming_a_field_the_run_does_not_test_is_refused_by_name() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(false);
        let (ke_s, sa_s, lam_s) = (
            "U, Ux, Uy, Uz, p, T, k, epsilon",
            "U, Ux, Uy, Uz, p, T, nuTilda",
            "U, Ux, Uy, Uz, p, T",
        );
        let fx_s = ["-iters", "8", "-check", "1", "-fixedIters", "3", "-backend", "pbicgstab"];
        let fx_t = ["-endTime", "0.1", "-deltaT", "0.05", "-fixedIters", "3", "-backend", "pbicgstab"];
        let rows: [(&str, &str, &str, &[&str], String); 8] = [
            ("a", "sa", "k 0.1;", &BUO01B_STEADY, buo01b_rrc1("k 1e-1", "k", sa_s, false)),
            ("b", "ke", "nuTilda 0.1;", &BUO01B_STEADY, buo01b_rrc1("nuTilda 1e-1", "nuTilda", ke_s, false)),
            ("c", "lam", "k 0.1;", &BUO01B_STEADY, buo01b_rrc1("k 1e-1", "k", lam_s, false)),
            ("d", "ke", "T 1e3;", &BUO01B_TRANSIENT, buo01b_rrc2("T 1e3", "T")),
            ("e", "ke", "k 1e3;", &BUO01B_TRANSIENT, buo01b_rrc2("k 1e3", "k")),
            ("f", "ke", "p 0.5;", &fx_s, buo01b_rfx("p 5e-1")),
            ("g", "ke", "p 1e3;", &fx_t, buo01b_rfx("p 1e3")),
            ("i", "ke", "nuTilda 0.1;", &fx_s, buo01b_rfx("nuTilda 1e-1")),
        ];
        for (row, kind, rc, flags, want) in rows {
            let case = buo01b_case(&format!("buo01b_tb2_{row}"), kind, Some(rc));
            match buo01_run(&case, flags) {
                Err(Error::Refused(m)) => assert_eq!(m, want, "row {row}"),
                other => panic!("row {row}: expected Error::Refused, got {other:?}"),
            }
            assert_eq!(buo01_times(&case), vec!["0".to_string()], "row {row} wrote a time directory");
        }

        // -permissive keeps today's run: (h) R-FX's steady row, the transient
        // T row, SA's k (met by nu~ at unit 20) and laminar k (met by a zero at
        // unit 2), each written byte-identical to its control twin.
        let perm: [(&str, &str, &str, &[&str], &[&str], &str); 4] = [
            ("h", "ke", "p 0.5;", &fx_s, &fx_s, "1"),
            ("dT", "ke", "T 1e3;", &BUO01B_TRANSIENT, &BUO01B_TRANSIENT, "0.1"),
            ("aSA", "sa", "k 0.1;", &BUO01B_STEADY, &["-iters", "20", "-check", "1", "-backend", "pbicgstab"], "1"),
            ("cLAM", "lam", "k 0.1;", &BUO01B_STEADY, &["-iters", "2", "-check", "1", "-backend", "pbicgstab"], "1"),
        ];
        for (row, kind, rc, flags, twin_flags, dir) in perm {
            let case = buo01b_case(&format!("buo01b_tb2_p{row}"), kind, Some(rc));
            buo01b_permissive(&case, flags).unwrap_or_else(|e| panic!("row {row} -permissive: {e}"));
            let twin = buo01b_case(&format!("buo01b_tb2_t{row}"), kind, None);
            buo01_run(&twin, twin_flags).unwrap_or_else(|e| panic!("row {row} twin: {e}"));
            assert!(
                buo01b_written(&case, dir) == buo01b_written(&twin, dir),
                "row {row}: -permissive did not keep today's run"
            );
        }
    }

    /// T-B3 (T20-BUO-01b, a guard): an honoured control moves nothing -
    /// kEpsilon steady `epsilon 0.1` stops at unit 5 (the `-iters 5 -check 1`
    /// run's fields), and transient `p 1e3` stops the PIMPLE correctors early
    /// (its fields differ from the no-control run's).
    #[test]
    fn an_honoured_control_moves_nothing() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        let rc = buo01b_case("buo01b_tb3_eps", "ke", Some("epsilon 0.1;"));
        buo01_run(&rc, &BUO01B_STEADY).expect("kEpsilon with epsilon 0.1");
        let five = buo01b_case("buo01b_tb3_5", "ke", None);
        buo01_run(&five, &["-iters", "5", "-check", "1", "-backend", "pbicgstab"]).expect("-iters 5");
        assert!(buo01b_written(&rc, "1") == buo01b_written(&five, "1"), "epsilon 0.1 did not stop at unit 5");

        let p = buo01b_case("buo01b_tb3_p", "ke", Some("p 1e3;"));
        buo01_run(&p, &BUO01B_TRANSIENT).expect("transient p 1e3");
        let none = buo01b_case("buo01b_tb3_none", "ke", None);
        buo01_run(&none, &BUO01B_TRANSIENT).expect("transient, no control");
        assert!(buo01b_written(&p, "0.1") != buo01b_written(&none, "0.1"), "p 1e3 was not honoured");
    }

    /// T-B4 (T20-BUO-01b DB1-DB3, host only): the names a run tests are the
    /// names it reports, and `checked_residual_control` refuses exactly the
    /// keys outside them.
    #[test]
    fn the_names_a_run_tests_are_the_names_it_reports() {
        use ofgpu::models::TurbulenceSelection;
        let _g = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(false);
        let sel = |m: RasModel| TurbulenceSelection { model: m, ..TurbulenceSelection::laminar() };
        let fixed = ["U", "Ux", "Uy", "Uz", "p", "T"];

        // by_field per model: the fixed six, then exactly the model's own.
        for m in [
            RasModel::Laminar,
            RasModel::KEpsilon,
            RasModel::BuoyantKEpsilon,
            RasModel::LaunderSharmaKE,
            RasModel::RealizableKE,
            RasModel::RNGkEpsilon,
            RasModel::KOmega,
            RasModel::KOmega2006,
            RasModel::KOmegaSST,
            RasModel::KOmegaSstLM,
            RasModel::KOmegaSstGamma,
            RasModel::KOmegaSstSas,
            RasModel::SpalartAllmaras,
            RasModel::HybridSa,
            RasModel::HybridSst,
            RasModel::Les,
        ] {
            let s = sel(m);
            let names: Vec<&str> = Residuals::default().by_field(ModelResiduals::of(&s)).iter().map(|(n, _)| *n).collect();
            assert_eq!(names[..6], fixed, "{m:?}");
            for n in &names[6..] {
                assert!(s.transported_fields().contains(n), "{m:?} reports {n}, which it does not solve");
            }
            assert_eq!(names[6..].first().copied(), s.transported_fields().first().copied(), "{m:?}");
        }
        let sa = Residuals { k: 0.25, eps: 0.25, ..Residuals::default() }.by_field(ModelResiduals::of(&sel(RasModel::SpalartAllmaras)));
        assert!(sa.iter().all(|(n, _)| *n != "k" && *n != "epsilon"), "SA reports k or epsilon: {sa:?}");
        assert_eq!(sa.last(), Some(&("nuTilda", 0.25 as Scalar)));
        let keqn = Residuals { k: 0.5, ..Residuals::default() }.by_field(ModelResiduals::OneEquation { name: "k" });
        assert_eq!(keqn.last(), Some(&("k", 0.5 as Scalar)));

        // checked_residual_control over mode x model x key.
        let check = |transient: bool, m: RasModel, body: &str| {
            let d = FoamDict::parse(&format!("SIMPLE\n{{\n    residualControl\n    {{\n        {body}\n    }}\n}}\n"), "fvSolution")
                .expect("parse");
            let rc = ofgpu::io::case::ResidualControl::read(&d);
            assert!(!rc.is_empty(), "{body}");
            let s = sel(m);
            checked_residual_control(&rc, transient, &tested_residual_names(transient, ModelResiduals::of(&s)), &solved_residual_names(&s))
        };
        let refused = |r: Result<bool>| match r {
            Err(Error::Refused(m)) => m,
            other => panic!("expected R-RC1/R-RC2, got {other:?}"),
        };
        let (ke_s, sa_s, lam_s, tr) = (
            "U, Ux, Uy, Uz, p, T, k, epsilon",
            "U, Ux, Uy, Uz, p, T, nuTilda",
            "U, Ux, Uy, Uz, p, T",
            "U, Ux, Uy, Uz, p",
        );
        use RasModel::{KEpsilon as Ke, KOmegaSST as Sst, KOmegaSstLM as Lm, Laminar as Lam, SpalartAllmaras as Sa};
        for (t, m, body) in [
            (false, Sa, "\"(U|k|epsilon)\" 0.1;"),
            (false, Sa, "nuTilda 0.1;"),
            (false, Ke, "Ux 0.1;"),
            (false, Sst, "omega 0.1;"),
            (false, Ke, "\"(U|nuTilda)\" 1;"),
            (true, Ke, "p 1e3;"),
            (true, Ke, "Uz 1e3;"),
            (false, Lam, "T 0.1;"),
        ] {
            assert!(check(t, m, body).expect(body), "{body} under {m:?}");
        }
        assert_eq!(refused(check(true, Ke, "\"(U|k|epsilon)\" 0.1;")), buo01b_rrc2("(U|k|epsilon) 1e-1", "k"));
        assert_eq!(refused(check(false, Ke, "banana 0.1;")), buo01b_rrc1("banana 1e-1", "banana", ke_s, false));
        assert_eq!(refused(check(false, Sa, "k 0.1;")), buo01b_rrc1("k 1e-1", "k", sa_s, false));
        assert_eq!(refused(check(false, Lam, "k 0.1;")), buo01b_rrc1("k 1e-1", "k", lam_s, false));
        assert_eq!(refused(check(true, Ke, "T 1e3;")), buo01b_rrc2("T 1e3", "T"));
        assert_eq!(refused(check(true, Sst, "omega 1;")), buo01b_rrc2("omega 1e0", "omega"));
        assert_eq!(refused(check(true, Ke, "nuTilda 0.1;")), buo01b_rrc1("nuTilda 1e-1", "nuTilda", tr, true));
        let lm_s = "U, Ux, Uy, Uz, p, T, k, omega";
        assert_eq!(
            refused(check(false, Lm, "ReThetat 0.1;")),
            buo01b_assembled(
                "ReThetat 1e-1",
                &format!("a steady ofgpu-buoyant run solves \"ReThetat\" but reports no residual for it, so it would never be tested; it tests {lm_s} (SPEC-LIT 13.4, 14)"),
                BUO01B_FALLBACK_STEADY,
            )
        );
    }

    // ----------------------------------------------------------------------
    //  T20-BUO-02: a pinned pressure whose boundary cannot balance (SPEC-LIT
    //  §5.5), and the closing verdict (ADDENDUM 1)
    // ----------------------------------------------------------------------

    /// `name`'s block in a `0/` file (`\n    name\n    {` .. `\n    }`), as a
    /// byte range; panics when the generator no longer writes it.
    fn buo02_block(text: &str, name: &str) -> (usize, usize) {
        let key = format!("\n    {name}\n    {{");
        let s = text.find(&key).unwrap_or_else(|| panic!("no {name} block in\n{text}"));
        let e = s + text[s..].find("\n    }").expect("block end") + "\n    }".len();
        (s, e)
    }

    /// Every `0/` file's `outlet` block body becomes `body(file name, file text)`.
    fn buo02_outlet_bodies(case: &Path, body: impl Fn(&str, &str) -> String) {
        for e in std::fs::read_dir(case.join("0")).expect("0/").flatten() {
            let p = e.path();
            let f = e.file_name().to_string_lossy().to_string();
            let t = std::fs::read_to_string(&p).expect("0/ file");
            let (s, end) = buo02_block(&t, "outlet");
            let nb = body(&f, &t);
            let new = format!("{}\n    outlet\n    {{\n{nb}    }}{}", &t[..s], &t[end..]);
            std::fs::write(&p, new).expect("write 0/ file");
        }
    }

    /// The outlet made a wall: `type patch` -> `wall` in polyMesh/boundary,
    /// and every `0/` file's outlet block replaced by its `ceiling` block.
    fn closed_outlet(case: &Path) {
        apply(
            case,
            &Knob {
                label: "outlet -> wall",
                file: "constant/polyMesh/boundary",
                from: "    outlet\n    {\n        type            patch;",
                to: "    outlet\n    {\n        type            wall;",
                pre: NO_PRE,
            },
            true,
        );
        buo02_outlet_bodies(case, |_, t| {
            let (s, e) = buo02_block(t, "ceiling");
            let blk = &t[s..e];
            let inner = &blk[blk.find('{').expect("{") + 1..blk.rfind('}').expect("}")];
            inner.trim_start_matches('\n').trim_end_matches(' ').to_string()
        });
    }

    /// Only `0/p`'s outlet fixedValue 0 -> zeroGradient (U stays inletOutlet).
    fn open_outlet(case: &Path) {
        apply(
            case,
            &Knob {
                label: "p outlet -> zeroGradient",
                file: "0/p",
                from: "    outlet\n    {\n        type            fixedValue;\n        value           uniform 0;\n    }",
                to: "    outlet\n    {\n        type            zeroGradient;\n    }",
                pre: NO_PRE,
            },
            true,
        );
    }

    /// The outlet's `U` body `u_body`, `nut` calculated 0, every other
    /// field zeroGradient: pinned, with the velocity conditions closing it.
    fn buo02_outlet_u(case: &Path, u_body: &str) {
        buo02_outlet_bodies(case, |f, _| match f {
            "U" => u_body.to_string(),
            "nut" => "        type            calculated;\n        value           uniform 0;\n".to_string(),
            _ => "        type            zeroGradient;\n".to_string(),
        });
    }

    /// `0/U`'s outlet -> fixedValue (u 0 0), the others as `buo02_outlet_u`.
    fn balanced_outlet(case: &Path, u: f64) {
        buo02_outlet_u(
            case,
            &format!("        type            fixedValue;\n        value           uniform ({u} 0 0);\n"),
        );
    }

    /// `0/U`'s outlet -> matchedFlowRateOutletVelocity (inletPatch inlet).
    fn matched_outlet(case: &Path) {
        buo02_outlet_u(
            case,
            "        type            matchedFlowRateOutletVelocity;\n        inletPatch      inlet;\n        value           uniform (0 0 0);\n",
        );
    }

    /// `fvSolution`'s `p` and `Phi` PBiCGStab -> PCG.
    fn pcg_on_p(case: &Path) {
        for (label, from, to) in [
            ("p PCG", "\n    p\n    {\n        solver          PBiCGStab;", "\n    p\n    {\n        solver          PCG;"),
            ("Phi PCG", "\n    Phi\n    {\n        solver          PBiCGStab;", "\n    Phi\n    {\n        solver          PCG;"),
        ] {
            apply(case, &Knob { label, file: "system/fvSolution", from, to, pre: NO_PRE }, true);
        }
    }

    /// steadyState -> Euler, and the SIMPLE dictionary -> PIMPLE (a
    /// transient run refuses a SIMPLE dictionary by name).
    fn transient(case: &Path) {
        apply(
            case,
            &Knob {
                label: "Euler",
                file: "system/fvSchemes",
                from: "default         steadyState;",
                to: "default         Euler;",
                pre: NO_PRE,
            },
            true,
        );
        apply(
            case,
            &Knob {
                label: "PIMPLE",
                file: "system/fvSolution",
                from: "SIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n}",
                to: "PIMPLE\n{\n    nOuterCorrectors 2;\n    nCorrectors 2;\n    nNonOrthogonalCorrectors 0;\n}",
                pre: NO_PRE,
            },
            true,
        );
    }

    /// A refusal's text, or a panic naming what came back instead.
    fn buo02_refused(r: Result<()>, what: &str) -> String {
        match r {
            Err(Error::Refused(m)) => m,
            other => panic!("{what}: expected Error::Refused, got {other:?}"),
        }
    }

    fn buo02_has_all(text: &str, want: &[&str], what: &str) {
        for w in want {
            assert!(text.contains(w), "{what}: {w:?} missing from\n{text}");
        }
    }

    const BUO02_UNBALANCED: &[&str] = &[
        "patches (no pressure boundary)",
        "net inflow",
        "inlet",
        "a fixedValue pressure patch (an outlet)",
        "uniform sink",
        "SPEC-LIT §5.5",
    ];
    const BUO02_OPEN: &[&str] = &["outlet", "inletOutlet", "momentum predictor", "SPEC-LIT §5.5"];

    /// T-P1 (T20-BUO-02 D1-D5): None, Balanced and Adaptive run; Unbalanced
    /// is R-B2 and Open is R-B1, both by name.
    #[test]
    fn refuse_unposed_pinned_boundary_follows_d1_to_d5() {
        let _g = ofgpu::io::contract::permissive_test_guard();
        assert!(!ofgpu::io::contract::permissive(), "the flag must be off here (D9)");
        let p = |s: &str| s.to_string();
        assert!(refuse_unposed_pinned_boundary(None).is_ok());
        let bal = PinnedBoundary::Balanced { net: 1e-12, gross: 22.8, scale: 22.8 };
        assert!(refuse_unposed_pinned_boundary(Some(&bal)).is_ok());
        let ada = PinnedBoundary::Adaptive { patch: p("outlet"), kind: "matchedFlowRateOutletVelocity" };
        assert!(refuse_unposed_pinned_boundary(Some(&ada)).is_ok());

        let unb = PinnedBoundary::Unbalanced { net: -11.4192, gross: 11.4192, scale: 11.4192, patch: p("inlet") };
        let t = buo02_refused(refuse_unposed_pinned_boundary(Some(&unb)), "Unbalanced");
        buo02_has_all(&t, BUO02_UNBALANCED, "Unbalanced");

        let open = PinnedBoundary::Open { patch: p("outlet"), kind: "inletOutlet" };
        let t = buo02_refused(refuse_unposed_pinned_boundary(Some(&open)), "Open");
        buo02_has_all(&t, BUO02_OPEN, "Open");

        let drawn = PinnedBoundary::Drawn { patch: p("inlet"), kind: "turbulentInlet" };
        let t = buo02_refused(refuse_unposed_pinned_boundary(Some(&drawn)), "Drawn");
        buo02_has_all(&t, super::common::inflow_cases::CLOSED_ROOM, "Drawn");

        let out = PinnedBoundary::Unbalanced { net: 3.0, gross: 9.0, scale: 9.0, patch: p("exhaust") };
        let t = buo02_refused(refuse_unposed_pinned_boundary(Some(&out)), "net outflow");
        buo02_has_all(&t, &["net outflow", "exhaust"], "net outflow");
    }

    const BUO02_STEADY: &[&str] = &["-iters", "2", "-check", "100", "-backend", "pbicgstab"];
    const BUO02_TRANSIENT: &[&str] = &["-endTime", "0.02", "-deltaT", "0.01", "-backend", "pbicgstab"];

    /// A fresh 4³ plume (`write_case(Plume, 4, 4, 4)`) with `edit` applied.
    fn buo02_case(tag: &str, edit: impl Fn(&Path)) -> PathBuf {
        let case = scratch_dir(tag).join("case");
        write_case(&case, CaseKind::Plume, 4, 4, 4).expect("generate the 4^3 plume");
        edit(&case);
        case
    }

    /// `parse` + `run` on `case` with `flags`.
    fn buo02_run(case: &Path, flags: &[&str]) -> Result<()> {
        let c = case.to_string_lossy().to_string();
        let mut a: Vec<&str> = vec![c.as_str()];
        a.extend_from_slice(flags);
        run(&parse(&argv(&a)).expect("the command line must parse"))
    }

    /// The case directory's entries, sorted.
    fn buo02_entries(case: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(case)
            .expect("case dir")
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        v.sort();
        v
    }

    /// Steady and transient copies of `edit`'s case are each refused with
    /// `want`, and neither writes anything.
    fn buo02_refused_both_ways(tag: &str, edit: impl Fn(&Path), want: &[&str]) {
        for (mode, flags) in [("steady", BUO02_STEADY), ("transient", BUO02_TRANSIENT)] {
            let case = buo02_case(&format!("{tag}_{mode}"), |c| {
                edit(c);
                if mode == "transient" {
                    transient(c);
                }
            });
            let t = buo02_refused(buo02_run(&case, flags), &format!("{tag} {mode}"));
            buo02_has_all(&t, want, &format!("{tag} {mode}"));
            assert_eq!(buo02_entries(&case), ["0", "constant", "system"], "{tag} {mode}: a refused run wrote");
        }
    }

    /// T-P2 (T20-BUO-02 R-B2): the outlet made a wall, so the inlet's
    /// 11.4192 m3/s has nowhere to go; refused steady and transient, before
    /// any solve and with nothing written.
    #[test]
    fn a_pinned_plume_with_a_net_inflow_is_refused_before_any_solve() {
        if Gpu::new(0).is_err() {
            return;
        }
        // Serialised against BUO-01b's -permissive windows (D9: the flag
        // is never set here).
        let _g = ofgpu::io::contract::permissive_test_guard();
        assert!(!ofgpu::io::contract::permissive());
        let edit = |c: &Path| {
            closed_outlet(c);
            pcg_on_p(c);
        };
        buo02_refused_both_ways("buo02_closed", edit, BUO02_UNBALANCED);
    }

    /// T-P3 (T20-BUO-02 R-B1): only `0/p`'s outlet made zeroGradient, so
    /// the outlet's inletOutlet flux is the momentum predictor's.
    #[test]
    fn a_pinned_plume_with_an_open_outlet_is_refused() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        assert!(!ofgpu::io::contract::permissive());
        let edit = |c: &Path| {
            open_outlet(c);
            pcg_on_p(c);
        };
        buo02_refused_both_ways("buo02_pinout", edit, BUO02_OPEN);
    }

    /// T-P4 (T20-BUO-02, the false-positive guard): a balancing fixedValue
    /// outlet (0.61 m/s over 18.72 m2) and a matched one both still run.
    #[test]
    fn a_balanced_or_matched_pinned_plume_still_runs() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        assert!(!ofgpu::io::contract::permissive());
        for (tag, matched) in [("buo02_balanced", false), ("buo02_matched", true)] {
            let case = buo02_case(tag, |c| {
                if matched {
                    matched_outlet(c);
                } else {
                    balanced_outlet(c, 0.61);
                }
                pcg_on_p(c);
            });
            buo02_run(&case, BUO02_STEADY).unwrap_or_else(|e| panic!("{tag}: {e}"));
            assert!(!written_state(&case.join("1")).is_empty(), "{tag}: 1/ not written");
        }
    }

    /// T20-BUO-02 ADDENDUM 1 (B4): a positive contrast is stated as measured
    /// - the contrast and the two levels - and nothing about the ceiling or
    /// ambient; the loud block for a contrast <= 0 is unchanged.
    #[test]
    fn the_verdict_states_only_what_was_measured() {
        let layers = |upper: Scalar, lower: Scalar| Layers { upper, lower, lower_top: 1.0625, upper_bottom: 1.9375 };
        // (a) b3, (b) b1 and b5.
        for (upper, lower) in [(1172.7185809, 1172.7), (1172.15, 1172.12), (499.856, 331.082)] {
            let l = layers(upper, lower);
            let got = verdict_lines(&l);
            let want = format!(
                "  the upper third is {} K hotter than the lower third ({} K against {} K).",
                g(f64::from(l.contrast())),
                g(f64::from(l.upper)),
                g(f64::from(l.lower))
            );
            assert_eq!(got, vec![want], "{upper} / {lower}");
            let joined = got.join("\n");
            assert!(!joined.contains("near ambient") && !joined.contains("spread under the ceiling"), "{joined}");
        }
        // (c) b6 and b18 (contrast exactly 0): the 7 lines, as before.
        for (upper, lower) in [(293.153, 296.866), (1173.15, 1173.15)] {
            let l = layers(upper, lower);
            let got = verdict_lines(&l);
            let rule = "!".repeat(74);
            let want = vec![
                rule.clone(),
                format!(
                    "!!  BUOYANCY IS NOT WORKING. The upper third is {} K, the lower third {} K:",
                    g(f64::from(l.upper)),
                    g(f64::from(l.lower))
                ),
                "!!  the hot gas has not risen, so nothing in this run is a plume.".to_string(),
                "!!  Check the sign of constant/g, TRef in physicalProperties, that the T".to_string(),
                "!!  field really is hotter at the inlet than the ambient - and that the".to_string(),
                "!!  run was long enough for the plume to cross the room in the first place.".to_string(),
                rule,
            ];
            assert_eq!(got, want, "{upper} / {lower}");
        }
    }
}

/// The inflow fluctuations (SPEC-LIT 120.10, 120.12) and the cyclic jumps
/// (120.2) as this driver runs them.
#[cfg(test)]
mod solv01_tests {
    use super::common::inflow_cases::*;
    use super::*;

    /// `parse` + `run` on `case` with `flags`.
    fn run_on(case: &Path, flags: &[&str]) -> Result<()> {
        let case = case.to_string_lossy();
        let args: Vec<String> = ["ofgpu-buoyant", &case, "-backend", "pbicgstab"]
            .iter()
            .chain(flags)
            .map(|s| s.to_string())
            .collect();
        run(&parse(&args).expect("the command line must parse")).map(|_| ())
    }

    /// The refusal of a strict run: another test's `-permissive` would let it go on.
    fn refusal(case: &Path, flags: &[&str]) -> String {
        let _g = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(false);
        run_on(case, flags).expect_err("the run must be refused").to_string()
    }

    const THREE_STEPS: &[&str] = &["-endTime", "0.03", "-deltaT", "0.01", "-restartWrite", "3"];
    const STEADY: &[&str] = &["-iters", "2"];

    /// The step solved at `t_k` runs on draw `k`, the first step included,
    /// and a restart, which holds no draw state, is refused by name.
    #[test]
    fn solv01_a_transient_turbulent_inlet_draws_once_per_step_from_the_first() {
        if Gpu::new(0).is_err() {
            return;
        }
        let case = inflow_case("solv01ti", TURBULENT_INLET);
        let mut flags = THREE_STEPS.to_vec();
        flags.extend(["-writeInterval", "0.01"]);
        run_on(&case, &flags).expect("the case must run");
        assert_inlet_is_draw(&case, 3);
        assert_written_draw(&case, "0.01", 1);
        assert_written_draw(&case, "0.02", 2);

        let mcr = case.join("restart.mcr").to_string_lossy().to_string();
        let e = refusal(&case, &["-restartFrom", &mcr, "-endTime", "0.05", "-deltaT", "0.01"]);
        assert_eq!(
            e,
            "ofgpu-buoyant: U carries turbulentInlet, turbulentDigitalFilterInlet or turbulentDFSEMInlet, \
             and a restart cannot continue its fluctuation - the draw state is not in the \
             checkpoint, so the continued run would draw another sequence (SPEC-LIT 120.10, \
             120.12); run the case from its start"
        );
    }

    /// A room with no fixed pressure and a drawn inflow is refused by name
    /// (SPEC-LIT 5.5).
    #[test]
    fn solv01_a_closed_room_with_a_drawn_inflow_is_refused() {
        if Gpu::new(0).is_err() {
            return;
        }
        for (name, body) in [
            ("turbulentInlet", TURBULENT_INLET),
            ("turbulentDigitalFilterInlet", DIGITAL_FILTER),
            ("turbulentDFSEMInlet", DFSEM),
        ] {
            let case = inflow_case("solv01closed", body);
            close_outlet(&case, WALL);
            assert_closed_room(&refusal(&case, THREE_STEPS), name);
        }
    }

    /// With no fixed pressure either, a matched outlet takes the drawn inflow
    /// up as the last outer iteration left it (SPEC-LIT 5.5): the draw before
    /// with one iteration a step, the step's own with two.
    #[test]
    fn solv01_a_matched_outlet_takes_a_drawn_inflow_up() {
        if Gpu::new(0).is_err() {
            return;
        }
        for (outers, draw) in [("1", 2), ("2", 3)] {
            let case = inflow_case("solv01matched", TURBULENT_INLET);
            close_outlet(&case, MATCHED);
            let mut flags = THREE_STEPS.to_vec();
            flags.extend(["-nCorrectors", outers]);
            run_on(&case, &flags).expect("a matched outlet takes the inflow up");
            assert_outlet_carries_draw(&case, draw);
        }
    }

    /// A steady run has no time step to draw in, and says so.
    #[test]
    fn solv01_a_steady_inflow_fluctuation_is_refused_naming_the_transient_run() {
        if Gpu::new(0).is_err() {
            return;
        }
        for (name, body, cite) in [
            ("turbulentInlet", TURBULENT_INLET, "120.10"),
            ("turbulentDigitalFilterInlet", DIGITAL_FILTER, "120.12"),
            ("turbulentDFSEMInlet", DFSEM, "120.12"),
        ] {
            let e = refusal(&inflow_case("solv01steady", body), STEADY);
            for w in [name, "BcInputs::turbulent_inlet", "in a transient run only", cite] {
                assert!(e.contains(w), "{name}: no {w:?} in: {e}");
            }
        }
    }

    /// A captured graph draws the next step at every replay: step 8, three
    /// replays in, holds draw 8.
    #[test]
    fn solv01_a_captured_graph_draws_the_next_step() {
        if Gpu::new(0).is_err() {
            return;
        }
        let case = inflow_case("solv01graph", TURBULENT_INLET);
        // A graph cannot hold DIC's symmetry check (SPEC-LIT 81.3).
        let p = case.join("system/fvSolution");
        let text = std::fs::read_to_string(&p).expect("read fvSolution");
        std::fs::write(&p, text.replacen("DIC;", "DILU;", 1)).expect("write fvSolution");
        run_on(
            &case,
            &["-endTime", "0.08", "-deltaT", "0.01", "-restartWrite", "8", "-fixedIters", "8", "-graph"],
        )
        .expect("the case must run");
        assert_inlet_is_draw(&case, 8);
    }

    /// The periodic box under a fixed pressure jump `J = -0.25`. The starting
    /// iteration moves `U` before the first step, so what is judged is the
    /// gain between the first step's end and the third's.
    #[test]
    fn solv01_a_fixed_jump_drives_the_periodic_box_at_its_closed_form() {
        if Gpu::new(0).is_err() {
            return;
        }
        let u = |tag: &str, end: &str, steps: &str| {
            let case = box_case(tag, "(0 0 0)", FIXED_JUMP);
            run_on(&case, &["-endTime", end, "-deltaT", "0.01", "-restartWrite", steps])
                .expect("the case must run");
            assert_box(&case, 0.25, 1e-10)
        };
        let gain = u("solv01jump3", "0.03", "3") - u("solv01jump1", "0.01", "1");
        println!("U_x gains {gain:e} over two steps, closed form 0.005");
        let held = if cfg!(feature = "single") { 1e-5 } else { 1e-8 };
        assert!((gain / 0.005 - 1.0).abs() <= held, "{gain:e}");
        run_on(&duct_case("solv01duct"), STEADY).expect("the steady run");
    }
}
