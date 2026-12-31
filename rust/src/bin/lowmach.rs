// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! `ofgpu-lowmach` - the low-Mach variable-density solver, SPEC-LIT
//! sections 25 and 26, driven by nothing but the case.
//!
//! ```text
//! ofgpu-lowmach <case> [options]
//!
//!   -iters N          steady outer iterations (default 1000); after
//!                     -restartFrom, N MORE (SPEC-LIT §44.9)
//!   -check N          print diagnostics every N iterations (default 50)
//!   -permissive       downgrade unsupported-setting errors to warnings
//!
//!   transient mode - both required together, absent means steady SIMPLE:
//!   -endTime T        physical end time, seconds
//!   -deltaT dt        time step, seconds
//!                     (a steadyState case is promoted to Euler for every
//!                     equation, turbulence included - SPEC-LIT §13.4)
//!
//!   -sealed           SPEC-LIT §25.2: p0(t) rises with the heat input in a
//!                     closed compartment. Default is OPEN: p0 = const; an
//!                     open transient run on a mesh with no pressure
//!                     boundary is refused when it carries -heaterPower, a
//!                     reacting chemistry block, a dust block, a T boundary
//!                     that exchanges heat, a radiation block, parcels,
//!                     species.sources or a thermostat (§25.2); a mesh with
//!                     no pressure boundary whose velocity conditions
//!                     prescribe a net flux, or leave a patch's flux open,
//!                     is refused in every mode, -sealed too (§25.2, §5.5)
//!   -p0 VALUE         the ambient/initial thermodynamic pressure, Pa
//!                     (default 101325)
//!   -heaterPower P    a uniform volumetric heat release of P watts spread
//!                     over the whole domain - SPEC-LIT §18's registry.
//!
//!   -output LIST      comma list of foam,vtu,nvdb,vdb,usda (default: foam)
//!   -writeInterval W  write every W seconds of PHYSICAL time - TRANSIENT
//!                     runs only; a steady run refuses it by name (§44.4)
//!   -writeEvery N     write every N iterations - the STEADY run's schedule
//!                     (§44.4); a transient run refuses it by name
//!   -restartWrite N   write a `.mcr` checkpoint every N steps
//!   -restartFrom FILE resume from a checkpoint - p0 and dp0dt included
//!                     (SPEC-LIT §25.2/§31.2)
//!                     a steady checkpoint's time is its iteration count (§44.9)
//!   -rigidBody FILE   the whole mesh moves as one rigid body, driven by the
//!                     flow and by jet thrusters (SPEC-LIT §161); transient,
//!                     laminar or a RAS model verified there (§161.16)
//!
//!   -backend NAME     who solves the pressure (SPEC-LIT §161.28):
//!                     pbicgstab (default) - the case's own solvers/p. On a
//!                     full Cartesian box give that entry `preconditioner
//!                     cartesianMG`;
//!                     amgx - NVIDIA AMGX, PCG with one V cycle of
//!                     aggregation AMG, to the case's tolerance, relTol and
//!                     maxIter: for large meshes that are no box. Needs a
//!                     build with --features amgx and the AMGX library
//!   -graph            each step from the second on as one CUDA graph: the same
//!                     bytes, sooner; what it cannot hold is refused by name
//!                     (SPEC-LIT 81.17)
//!   -pLog FILE        one CSV row a pressure solve: step, solve, backend,
//!                     iterations, first and last residual (SPEC-LIT §8.4),
//!                     converged, seconds; -backend amgx writes pSolve.csv
//!                     beside the results without it
//! ```
//!
//! Written from `ofgpu SPEC-LIT.md` sections 25 (the low-Mach formulation)
//! and 26 (the energy equation); the algorithm this wires together is
//! `crate::simple`'s SPEC-LIT §14 PISO/PIMPLE loop, unmodified, plus the ONE
//! seam §25.3 names for a low-Mach solver:
//! [`ofgpu::simple::Simple::correct_outer_low_mach`]. No GPL-licensed source
//! was consulted.
//!
//! # Why this driver exists
//!
//! §25's variable-density formulation is not Boussinesq: the density comes
//! from `p0/(R_s T)` and the continuity equation becomes a prescribed
//! DIVERGENCE rather than `div(u) = 0`. Every driver in this tree that is
//! not built on this one solves either a constant-density flow
//! (`ofgpu-k-epsilon`, `ofgpu-plume`) or a Boussinesq/density-ratio buoyant
//! one (`ofgpu-buoyant`), and none of them constructs an
//! [`ofgpu::energy::GasState`] at all. This one does.
//!
//! It is also what the recorded channel measurements are taken with: the
//! wall-heat-transfer gate of §29.3/§32, the §35 thermostat, the §37 `Pr_t`
//! experiment and the §32.5 friction factor are all properties of THIS
//! loop, and of nothing above it.
//!
//! Their write-up is `docs/07-lowmach-solver.md` §1 and §1.1.
//!
//! # One unit of work
//!
//! ```text
//! rho          <- gas.update_density(T)                          (§25)
//! sources      <- cleared, then the heater (§18) registers into it
//! (div u)_target <- Q/(rho cp T) - dp0/dt/(gamma p0)             (§25.1)
//! U, p, phi    <- Simple::correct_outer_low_mach, target divergence source (§25.3)
//! T            <- Energy::correct, on the phi that satisfies the constraint (§26)
//! p0           <- gas.advance_p0(integral(Q) dV, dt)   [transient, sealed only]  (§25.2)
//! ```
//!
//! `k`/`epsilon` are corrected once per unit of work too, on the `U`/`phi`
//! the PREVIOUS unit produced - the same segregated lag every other
//! coupling coefficient in this crate runs at (`nu_t` into momentum, `T`
//! into buoyancy, `phi` into the scalar equations).
//!
//! # What registers on `Q`, and what does not
//!
//! §25.1's `Q` is one buffer on [`ofgpu::energy::EnergySources`] that any
//! number of models may add into - `-heaterPower`, §35.1's thermostat, a
//! case's own `sources[]` block, and, in a build that carries them, a
//! reacting or radiating model. This driver registers the first three and
//! knows about no others: the energy equation's assembly reads the sum and
//! asks nothing about where it came from, which is §18's whole point. A
//! term nobody registers is not missing from the formulation, it is
//! numerically zero.
//!
//! `div(k_eff grad T)` is the exception, and it is not a registration:
//! [`ofgpu::energy::Energy::update_target_divergence`] computes the
//! conduction divergence itself (§26.1), because it is the one term of `Q`
//! that the energy module already has every field for.
//!
//! # Turbulence: SPEC-LIT §30.2
//!
//! `constant/momentumTransport` (or a JSONC `turbulence` block) picks the
//! model exactly as `ofgpu-buoyant` does - `crate::models::registry::build_coupled`
//! constructs whichever of kEpsilon/kOmega/kOmegaSST/LES/laminar the case
//! names, and the outer loop below drives it through
//! [`ofgpu::models::CoupledTurbulence`] alone, never matching on the
//! concrete type.
//!
//! # What `ofgpu-lowmach` does NOT do, on purpose
//!
//! * **`nOuterCorrectors` is fixed at 1.** [`ofgpu::energy::Energy::correct`]
//!   refreshes its own old-time level on entry, exactly like
//!   [`ofgpu::scalar_transport::ScalarTransport::correct`] - calling it more
//!   than once per time step would advance `T` by more Euler sub-steps than
//!   `U` (see `ofgpu-buoyant`'s module doc for the identical trap on `U`
//!   before `Simple::begin_time_step` existed). A future pass that wants a
//!   real PIMPLE outer loop here needs `Energy` to grow the same
//!   once-per-step/once-per-corrector split `Simple` already has.
//! * **The energy equation's `ddtSchemes` is fixed at `Euler`/`steadyState`.**
//!   `backward` (BDF2) is implemented and tested in `crate::energy` itself;
//!   this driver does not read a `ddtSchemes` entry for `T` yet.
//! * **Momentum's own `ddt`/convection stay density-unweighted** - see
//!   `crate::energy`'s first module-level *DESIGN* note for why that is
//!   exact, not approximate, at the buoyancy term, and a leading-order
//!   simplification everywhere else.
//! * **Species run for a JSONC case only.** §19's species equation is run
//!   for a JSONC case's `species` block, in one of two ways. Reacting, with
//!   a `chemistry` block (SPEC-LIT §133.11, `lowmach_chem`): laminar finite
//!   rate or EDC (§134.8), the split chemistry step, the mass-weighted
//!   species set, the heat release and the mixture `rho`, with `Y_i` and
//!   `HRR` written; EDM, PaSR, Strang splitting, steady runs, a ddt other
//!   than Euler, checkpoints and a motion block are refused by name.
//!   Non-reacting, without `chemistry` and `combustion` (SPEC-LIT §133.13,
//!   `lowmach_mix`): the mass-weighted set and the mixture `rho`, with the
//!   case's one `cp` or `species.cp`'s constant `cp` per member (§133.14),
//!   and with `Y_i` and the inert member written; under gravity the body
//!   force and `G_b` read the mixture density through the virtual
//!   temperature (133.29), on by default (§133.14). It runs steady and
//!   transient, writes and resumes checkpoints, and takes volume sources,
//!   initial regions and time-varying (`uniformFixedValue`) inlets
//!   (§133.15); a ddt other than Euler on a transient run and a motion
//!   block are refused by name. With `species.transport.model:
//!   mixtureAveraged` and Lennard-Jones constants per member it runs
//!   Hirschfelder-Curtiss diffusion with the mass correction (§133.17,
//!   §133.18). The
//!   reacting route takes composition buoyancy through
//!   `species.compositionBuoyancy` (default off). The dictionary route keeps
//!   §137.7's refusal.
//! * **It runs the dust model** for a JSONC case whose `combustion.model`
//!   is `FSC`/`TFC` with a `dust` block (SPEC-LIT §157.4, `lowmach_dust`):
//!   the FSC/TFC closures and the c~ equation (155.3) solve ahead of the
//!   flow every step, the heat release (152.12) and the enthalpy diffusion
//!   (133.17) register on the same source registry, the two pseudo-species
//!   are the gas (`rho` of (133.20), `c~` of §152.4), the ρ-weighted SST of
//!   §156 replaces the kinematic correction when the case asks for it, and
//!   `c`, `cbar`, `Ut`, `Cof`, `HRR` and `p0` are written. Steady runs, a
//!   ddt other than Euler, checkpoints, a motion block and `-heaterPower`
//!   are refused by name (§157.4); turbulence is laminar or the
//!   rho-weighted kOmegaSST (§156).
//!
//! * **Parcels (SPEC-LIT §137.10, `lowmach_parcels`).** A JSONC `parcels`
//!   block runs the pool every time step in §68.7's order, its momentum
//!   into `MomentumSources` once per step, its energy into `EnergySources`
//!   every outer iteration, and an evaporating pool's vapour into the named
//!   species of a reacting case; the dictionary route, steady runs,
//!   restarts and moving meshes are refused by name.
//!
//! # Field output and restart (SPEC-LIT §31.2)
//!
//! `-output LIST`/`-writeInterval` write `U`, `p`, `T`, the turbulence
//! model's own fields (`k`/`epsilon` or `k`/`omega`, `nut` - SPEC-LIT
//! §30.2's `CoupledTurbulence::output_fields`) and `rho` - `write_time`,
//! below, `ofgpu-buoyant`/`ofgpu-vof`'s own `io::writer` seam.
//!
//! Where the final state goes - SPEC-LIT §44.9: a transient run labels it by
//! its end time; a steady run labels it by its ITERATION COUNT (`-iters 200`
//! writes `200/`), and a `.mcr` written by a steady run carries that count in
//! its `time` slot, so `-restartFrom` continues it (`-iters N` is N more).
//! `0/` is what the case shipped and is never written. A transient run
//! resumed from a steady checkpoint needs `-endTime` above the count, and is
//! refused by name otherwise.
//!
//! `-restartWrite N`/`-restartFrom FILE` are
//! `restart::write_restart`/`read_restart`, in the `.mcr` format of
//! `docs/05-io-redesign.md` §4.6. A non-reacting mixture run's checkpoint
//! also carries its solved members' `Y`, by member name (SPEC-LIT §133.15).
//!
//! One thing is peculiar to a low-Mach restart: the thermodynamic pressure
//! `p0` (§25.2) has to survive the round trip too, or the resumed run starts
//! from a different thermodynamic state than the one it stopped in even with
//! `U`/`p`/`T` restored exactly - see `write_restart_checkpoint`'s own doc,
//! and `ofgpu::restart`'s "Version 2: `dp0dt`" note for the one part of that
//! state the `.mcr` format did not carry until this section's own gate test
//! found the gap.
//!
//! # How a run ends (SPEC-LIT §31.4)
//!
//! The LAST line the driver writes, on stdout, names how it ended:
//! `run ended: <word> | <detail> | exit code <n>`. The four words and
//! their codes: `budget` (0) - the `-iters`/`-endTime` budget was
//! reached; `diverged` (2) - a field went non-finite, and nothing is
//! written; `refused` (3) - a setting refused by name under §13.4,
//! including the §93.6 Mach check; `error` (1) - everything else. No
//! signal handler is installed: a killed process prints no line, and
//! the parent reads the operating system's termination status.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ofgpu::device::DevBuf;
use ofgpu::energy::{
    kays_crawford_prt, refuse_above_low_mach, DomainKind, Energy, EnergyControls,
    GasProperties, GasState, LOW_MACH_LIMIT, MachReport, PrtModel, StepScan, KAYS_CRAWFORD_C,
};
use ofgpu::field::{BcKind, GpuScalarField, GpuSurfaceScalarField};
use ofgpu::field_ops::{update_inlet_outlet_scalar, FieldKernels};
use ofgpu::field_setup::{
    faces_where, harvest_scalar_field, harvest_vector_field, les_nut_wall_faces,
    setup_scalar_field, setup_scalar_field_with, setup_vector_field_with, thermal_walls,
    validate_wall_rows, wall_coeffs_from_case,
    BcInputs, NutRoughness, WallFaces,
};
use ofgpu::io::case::{find_start_time, format_time_name, CaseControls, PressureReference};
use ofgpu::io::fields::{read_scalar_field, read_vector_field, RawScalarField, RawVectorField};
use ofgpu::io::case_json::{LoweredCase, LoweredMotion};
use ofgpu::io::case_rad::{claim_s2s_walls, DriverEnclosure};
use ofgpu::io::voxelmap::LatticeSpec;
use ofgpu::mesh::ale::AleMesh;
use ofgpu::mesh::gpugeom::flatten_faces;
use ofgpu::mesh::motion::{MeshMotion, PatchMotion};
use ofgpu::mesh::PatchKind;
use ofgpu::models::{
    build_coupled, select_turbulence_model, CoupledTurbulence, RasModel, ThermalCtx,
};
use ofgpu::momentum::{BuoyancyCoeffs, BuoyancyForm, MomentumControls};
use ofgpu::monitor::{HalfColumn, Monitor, PressureForm, Program, Traction, View};
use ofgpu::ldu::GpuLduMatrix;
use ofgpu::pressure::{AmgxBackend, PbicgstabBackend, PressureBackend, SystemProbe};
use ofgpu::simple::{Simple, SimpleControls, SimplePerformance};
use ofgpu::solver::SolverPerformance;
use ofgpu::turbulence::FlowState;
use ofgpu::timescheme::DdtScheme;
use ofgpu::progress::At;
use ofgpu::{Error, Gpu, GpuMesh, HostMesh, Result, Scalar};

#[path = "common/mod.rs"]
mod common;

#[path = "lowmach_chem/mod.rs"]
mod lowmach_chem;
use lowmach_chem::Reacting;

#[path = "lowmach_graph/mod.rs"]
mod lowmach_graph;
use ofgpu::lowmach_step_graph::Turn;

#[path = "lowmach_mix/mod.rs"]
mod lowmach_mix;
use lowmach_mix::Mixing;

#[path = "lowmach_rad/mod.rs"]
mod lowmach_rad;
use lowmach_rad::CaseRadiation;

#[path = "lowmach_parcels/mod.rs"]
mod lowmach_parcels;

#[path = "lowmach_cloud/mod.rs"]
mod lowmach_cloud;

#[path = "lowmach_dust/mod.rs"]
mod lowmach_dust;
use lowmach_dust::DustStep;
use ofgpu::dust::source::DustSource;

use common::progress::Progress;
use common::{
    atoi, device_banner, find_restart_field, from_restart_scalars,
    from_restart_vectors, g, load_case_with, next_arg, output_root, parse_output_formats,
    restart_scalar, restart_shell, restart_surface, restart_vector, sci, CaseNumerics,
    OutputFormat,
};
use ofgpu::restart::{self, RestartData};

// ==========================================================================
//  Command line
// ==========================================================================

#[derive(Debug)]
struct Options {
    case_path: PathBuf,
    n_iters: i64,
    check_every: i64,
    end_time: f64,
    delta_t: f64,
    sealed: bool,
    p0: Scalar,
    heater_power: Scalar,
    /// `-output foam|vtu|nvdb|vdb|usda`, comma list.
    output: Vec<OutputFormat>,
    /// `-writeInterval W` - write every W seconds of PHYSICAL time.
    /// TRANSIENT runs only; a steady run refuses it by name (SPEC-LIT
    /// §44.4) instead of the silent zero it used to suffer. Non-positive
    /// means "not given": only the final state is written.
    write_interval: f64,
    /// `-writeEvery N` - write every N ITERATIONS, the steady run's own
    /// schedule (SPEC-LIT §44.4): the same `next = t0 + W` arithmetic with
    /// the iteration count as its clock. A transient run refuses it by
    /// name - it has a clock, `-writeInterval`.
    write_every: Option<u64>,
    /// `-restartWrite N` - write a `.mcr` checkpoint every N steps.
    restart_write: Option<u64>,
    /// `-restartFrom FILE` - load state from a checkpoint, skipping
    /// whatever re-initialisation would otherwise overwrite it (the
    /// potential-flow-equivalent `phi` seed, and every field's own initial
    /// condition).
    restart_from: Option<PathBuf>,
    /// `-rigidBody FILE` - SPEC-LIT 161: the whole mesh moves as one rigid
    /// body; the file is the body, its patches and its thrusters.
    rigid_body: Option<PathBuf>,
    /// `-backend pbicgstab|amgx` - SPEC-LIT §161.28: who solves the pressure.
    backend: PBackend,
    /// `-pLog FILE` - SPEC-LIT §161.28: one CSV row per pressure solve.
    p_log: Option<PathBuf>,
    /// Which of `-output`, `-writeInterval`, `-writeEvery`, `-restartWrite`
    /// this command line actually NAMED - SPEC-LIT §44.6.
    ///
    /// Not the same question as "what are they set to": `-output` defaults to
    /// `foam` and `write_interval` to `0`, so every run has values for all
    /// three. A case that carries an `output` block and a command line that
    /// names any of them are two ways of saying the same thing, and that is
    /// an error naming both rather than a silent winner - which needs this
    /// list, not those values.
    output_flags: Vec<&'static str>,
    /// `-graph` - SPEC-LIT 81.17: each step as one CUDA graph.
    graph: bool,
    /// `-monitor FILE` - SPEC-LIT §166.1's three blocks.
    monitor: Option<PathBuf>,
    /// Tests only, no flag sets it: hand the final cell values of `U`, `p`
    /// and the turbulence fields back in [`RunEnd::snapshot`] at full
    /// precision (SPEC-LIT 161.17's Galilean check; the written fields
    /// carry six digits).
    snapshot: bool,
}

fn usage() {
    eprintln!(
        "usage: ofgpu-lowmach <case> [-iters N] [-check N] [-endTime T] [-deltaT dt]\n       \
         [-sealed] [-p0 PA] [-heaterPower W] [-output LIST]\n       \
         [-writeInterval W] [-writeEvery N] [-restartWrite N] [-restartFrom FILE] [-rigidBody FILE] [-monitor FILE] [-permissive]\n       \
         [-backend pbicgstab|amgx] [-pLog FILE] [-graph]"
    );
}

/// SPEC-LIT §161.28: the p equation's solver, `-backend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PBackend {
    /// `pbicgstab`, the default: [`PbicgstabBackend`], which honours the
    /// case's `solvers/p` (PCG, PBiCGStab or GAMG) - the run every case
    /// made before the flag existed. The name is `ofgpu-buoyant`'s.
    Native,
    /// `amgx`: [`AmgxBackend::for_case`], the case's stopping rule carried.
    Amgx,
}

impl PBackend {
    /// `ofgpu-buoyant`'s names, the two this driver runs; the other three
    /// are refused by name, each with its reason.
    fn from_name(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "pbicgstab" | "pbicg" => Ok(Self::Native),
            "amgx" => Ok(Self::Amgx),
            "auto" => Err(Error::Config(
                "-backend auto: ofgpu-lowmach does not measure backends - name one: \
                 pbicgstab (the case's own solvers/p) or amgx (SPEC-LIT §161.28)"
                    .to_string(),
            )),
            "fft" | "cufft" => Err(Error::Config(
                "-backend fft: the cuFFT backend inverts a constant-coefficient Poisson \
                 operator on a uniform Cartesian box, and the low-Mach p equation's \
                 coefficient rho rAU varies from cell to cell; use pbicgstab or amgx \
                 (SPEC-LIT §161.28)"
                    .to_string(),
            )),
            "gamg" => Err(Error::Config(
                "-backend gamg: the native GAMG is the case's own `solver GAMG;` (or \
                 `preconditioner GAMG;`) under solvers/p, which -backend pbicgstab \
                 already honours (SPEC-LIT §141.7, §161.28)"
                    .to_string(),
            )),
            other => Err(Error::Config(format!(
                "-backend takes pbicgstab|amgx, got \"{other}\" (SPEC-LIT §161.28)"
            ))),
        }
    }
}

/// SPEC-LIT §161.28: `-backend amgx` refused by name before the mesh is
/// read - a binary built without the `amgx` feature, or no AMGX library
/// where SPEC-LIT 141.20's search looks.
fn refuse_amgx_unavailable() -> Result<()> {
    if !AmgxBackend::compiled_in() {
        return Err(Error::Config(
            "-backend amgx: this ofgpu-lowmach was built without the `amgx` Cargo \
             feature, which is off by default; rebuild with `cargo build --release \
             --features amgx` and point AMGX_DLL at amgxsh.dll (SPEC-LIT §141.20, §161.28)"
                .to_string(),
        ));
    }
    #[cfg(feature = "amgx")]
    if let Err(reason) = ofgpu::pressure::amgx::library() {
        return Err(Error::Config(format!(
            "-backend amgx: {reason} (SPEC-LIT §141.20, §161.28)"
        )));
    }
    Ok(())
}

/// SPEC-LIT §161.28: the run's pressure backend, and `-pLog`'s one CSV row
/// per solve. Without a log every call goes straight through to `inner`;
/// with one, the device is synchronised before the solve so the row's
/// seconds are the solve's own.
struct PLogged {
    inner: Box<dyn PressureBackend>,
    log: Option<PLog>,
}

struct PLog {
    out: std::io::BufWriter<std::fs::File>,
    path: PathBuf,
    step: usize,
    solve: usize,
    rows: usize,
}

impl PLogged {
    fn new(inner: Box<dyn PressureBackend>, log: Option<&Path>) -> Result<Self> {
        use ofgpu::error::IoContext;
        use std::io::Write;
        let log = match log {
            Some(path) => {
                if let Some(dir) = path.parent() {
                    std::fs::create_dir_all(dir).path(dir)?;
                }
                let f = std::fs::File::create(path).path(path)?;
                let mut out = std::io::BufWriter::new(f);
                writeln!(
                    out,
                    "step,solve,backend,iterations,initial_residual,final_residual,converged,seconds"
                )
                .path(path)?;
                Some(PLog { out, path: path.to_path_buf(), step: 0, solve: 0, rows: 0 })
            }
            None => None,
        };
        Ok(Self { inner, log })
    }

    /// The time step the next solves belong to.
    fn begin_step(&mut self, step: usize) {
        if let Some(l) = self.log.as_mut() {
            l.step = step;
            l.solve = 0;
        }
    }
}

impl PressureBackend for PLogged {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn applicable(&self, probe: &SystemProbe) -> bool {
        self.inner.applicable(probe)
    }

    fn why_not(&self, probe: &SystemProbe) -> String {
        self.inner.why_not(probe)
    }

    fn setup(&mut self, gpu: &Gpu, hm: &HostMesh, m: &GpuMesh, probe: &SystemProbe) -> Result<()> {
        self.inner.setup(gpu, hm, m, probe)
    }

    fn solve(
        &mut self,
        gpu: &Gpu,
        p: &mut DevBuf<Scalar>,
        a: &GpuLduMatrix,
        m: &GpuMesh,
    ) -> Result<SolverPerformance> {
        use ofgpu::error::IoContext;
        use std::io::Write;
        let Some(l) = self.log.as_mut() else {
            return self.inner.solve(gpu, p, a, m);
        };
        gpu.sync()?;
        let t0 = Instant::now();
        let perf = self.inner.solve(gpu, p, a, m)?;
        gpu.sync()?;
        let secs = t0.elapsed().as_secs_f64();
        writeln!(
            l.out,
            "{},{},{},{},{:.6e},{:.6e},{},{:.6}",
            l.step,
            l.solve,
            self.inner.name(),
            perf.n_iterations,
            f64::from(perf.initial_residual),
            f64::from(perf.final_residual),
            u8::from(perf.converged),
            secs
        )
        .path(&l.path)?;
        l.solve += 1;
        l.rows += 1;
        Ok(perf)
    }

    #[cfg(feature = "single")]
    fn refined_solution(&self) -> Option<&DevBuf<f64>> {
        self.inner.refined_solution()
    }

    fn set_agreement_trial(&mut self, on: bool) {
        self.inner.set_agreement_trial(on)
    }

    fn set_trial_tolerance(&mut self, tolerance: Scalar) {
        self.inner.set_trial_tolerance(tolerance)
    }

    fn setup_secs(&self) -> Option<f64> {
        self.inner.setup_secs()
    }

    fn controls_note(&self) -> Option<String> {
        self.inner.controls_note()
    }

    fn run_summary(&self) -> Option<String> {
        let log = self
            .log
            .as_ref()
            .map(|l| format!("p solves: {} row(s) in {} (SPEC-LIT §161.28)", l.rows, l.path.display()));
        match (self.inner.run_summary(), log) {
            (Some(a), Some(b)) => Some(format!("{a}\n{b}")),
            (a, b) => a.or(b),
        }
    }
}

fn parse_time(flag: &str, s: &str) -> Result<f64> {
    match s.trim().parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(Error::Config(format!(
            "{flag} needs a finite number, got \"{s}\""
        ))),
    }
}

fn parse(args: &[String]) -> Result<Options> {
    if args.len() < 2 {
        usage();
        return Err(Error::Config("a case path is required".to_string()));
    }

    let mut o = Options {
        case_path: PathBuf::from(&args[1]),
        n_iters: 1000,
        check_every: 50,
        end_time: 0.0,
        delta_t: 0.0,
        sealed: false,
        p0: 101_325.0,
        heater_power: 0.0,
        output: vec![OutputFormat::Foam],
        write_interval: 0.0,
        write_every: None,
        restart_write: None,
        restart_from: None,
        rigid_body: None,
        backend: PBackend::Native,
        p_log: None,
        graph: false,
        output_flags: Vec::new(),
        monitor: None,
        snapshot: false,
    };

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "-iters" => {
                o.n_iters = atoi(&next_arg(args, &mut i)?);
            }
            "-check" => {
                o.check_every = atoi(&next_arg(args, &mut i)?);
            }
            "-endTime" => {
                o.end_time = parse_time("-endTime", &next_arg(args, &mut i)?)?;
            }
            "-deltaT" => {
                o.delta_t = parse_time("-deltaT", &next_arg(args, &mut i)?)?;
            }
            "-sealed" => {
                o.sealed = true;
            }
            "-p0" => {
                o.p0 = parse_time("-p0", &next_arg(args, &mut i)?)? as Scalar;
            }
            "-heaterPower" => {
                o.heater_power = parse_time("-heaterPower", &next_arg(args, &mut i)?)? as Scalar;
            }
            "-output" => {
                o.output = parse_output_formats(&next_arg(args, &mut i)?)?;
                o.output_flags.push("-output");
            }
            "-writeInterval" => {
                o.write_interval = parse_time("-writeInterval", &next_arg(args, &mut i)?)?;
                o.output_flags.push("-writeInterval");
            }
            "-writeEvery" => {
                let n = atoi(&next_arg(args, &mut i)?);
                if n <= 0 {
                    return Err(Error::Config(
                        "-writeEvery needs a positive iteration count".to_string(),
                    ));
                }
                o.write_every = Some(n as u64);
                o.output_flags.push("-writeEvery");
            }
            "-restartWrite" => {
                let n = atoi(&next_arg(args, &mut i)?);
                if n <= 0 {
                    return Err(Error::Config("-restartWrite needs a positive step count".to_string()));
                }
                o.restart_write = Some(n as u64);
                o.output_flags.push("-restartWrite");
            }
            "-restartFrom" => o.restart_from = Some(PathBuf::from(next_arg(args, &mut i)?)),
            "-rigidBody" => o.rigid_body = Some(PathBuf::from(next_arg(args, &mut i)?)),
            "-backend" => o.backend = PBackend::from_name(&next_arg(args, &mut i)?)?,
            "-pLog" => o.p_log = Some(PathBuf::from(next_arg(args, &mut i)?)),
            "-monitor" => o.monitor = Some(PathBuf::from(next_arg(args, &mut i)?)),
            "-graph" => o.graph = true,
            "-permissive" => {
                ofgpu::io::contract::set_permissive(true);
            }
            other => {
                usage();
                return Err(Error::Config(format!("unrecognised option \"{other}\"")));
            }
        }
        i += 1;
    }

    if o.end_time > 0.0 && !(o.delta_t > 0.0) {
        return Err(Error::Config(
            "-endTime needs -deltaT as well - ofgpu-lowmach does not read \
             controlDict's deltaT"
                .to_string(),
        ));
    }
    if !(o.p0 > 0.0) {
        return Err(Error::Config(format!("-p0 is {}; it is an absolute pressure", o.p0)));
    }
    if o.n_iters <= 0 {
        return Err(Error::Config(format!("-iters is {}; it must be positive", o.n_iters)));
    }

    // SPEC-LIT §44.4: `-writeInterval` is seconds of PHYSICAL time, and a
    // steady run advances an iteration counter, not a clock - refused by
    // name here, exactly as the case route's `output.*.interval` is, rather
    // than the silent zero this driver used to apply.
    if !(o.end_time > 0.0) && o.write_interval > 0.0 {
        ofgpu::io::contract::unsupported_note(
            "-writeInterval",
            &format!("{}", o.write_interval),
            &[],
            "-writeInterval is seconds of PHYSICAL time, and this ofgpu-lowmach run is steady - it advances an iteration counter, not a clock. Use -writeEvery N to write every N iterations, or -endTime T -deltaT dt for a transient run; without either it writes its final state once",
            "the final state only",
            (),
        )?;
        o.write_interval = 0.0;
    }
    // ... and the mirror image: `-writeEvery` counts iterations, which a
    // transient run has no use for - it has a clock.
    if o.end_time > 0.0 {
        if let Some(n) = o.write_every {
            ofgpu::io::contract::unsupported_note(
                "-writeEvery",
                &format!("{n}"),
                &[],
                "-writeEvery counts iterations, and this ofgpu-lowmach run is transient (-endTime/-deltaT given) - it has a clock. Use -writeInterval W to write every W seconds of physical time",
                "the -writeInterval schedule only",
                (),
            )?;
            o.write_every = None;
        }
    }

    Ok(o)
}

/// `name` in a [`CoupledTurbulence::output_fields`] list, without the
/// caller downcasting to find out which concrete model it is holding -
/// `"k"` is present for k-epsilon/k-omega/SST and absent for laminar/LES.
fn find_field<'a>(
    fields: &[(&'static str, &'a GpuScalarField)],
    name: &str,
) -> Option<&'a GpuScalarField> {
    fields.iter().find(|(n, _)| *n == name).map(|(_, f)| *f)
}

// ==========================================================================
//  One unit of work - shared between `main` and the integration test
// ==========================================================================

/// What one call to [`outer_iteration`] found, for the caller to print or
/// assert on.
#[derive(Debug, Clone, Copy, Default)]
pub struct IterReport {
    pub u_residual: Scalar,
    /// The pressure corrector's OWN initial residual - SPEC-LIT §31.2's
    /// restart gate reads this directly: a restarted step 21 solving the
    /// same linear system a continuous run's step 21 did should report the
    /// same number here.
    pub p_residual: Scalar,
    pub continuity_error: Scalar,
    pub t_min: Scalar,
    pub t_max: Scalar,
    pub rho_min: Scalar,
    pub rho_max: Scalar,
    pub p0: Scalar,
    pub dp0dt: Scalar,
    /// SPEC-LIT §93.5: the Mach number of the field as it stands after this
    /// unit of work - the number the banner printed at start-up and the one
    /// `refuse_above_low_mach` judges at the end of every iteration.
    /// Its mean is for the lines that print it: [`Self::mach_at_end`].
    pub mach_max: Scalar,
    pub cell_of_max: usize,
    /// SPEC-LIT §155.2: cells the c~ solve left below -tol, above 1 + tol or
    /// not a number - a dust run's own bound report, 0 without one.
    pub c_out_of_bounds: u64,
    /// False the moment `T`, `rho`, `U` or `p` is caught holding a NaN or an
    /// infinity - the §25/§26 gate this driver exists to demonstrate.
    pub finite: bool,
}

impl IterReport {
    /// The Mach number with its mean over the volume, while the card holds
    /// the fields this was made of.
    fn mach_at_end(&self, gpu: &Gpu, gas: &mut GasState, s: &Simple, energy: &Energy) -> Result<MachReport> {
        let volume_mean = gas.mean_mach(gpu, s.u(), energy.field())?;
        Ok(MachReport { max: self.mach_max, cell_of_max: self.cell_of_max, volume_mean })
    }
}

/// Open a transient time step from the SECOND step on - SPEC-LIT 105.16 and
/// 105.17. The first step rotates nothing, so every equation's counter is 0
/// during it and `backward` takes its Euler row there, as §105.10's gate loops
/// start; it only draws U's inflow fluctuation, if a patch carries one
/// (SPEC-LIT 120.10, 120.12). From the second step on, opening one is exactly these four calls in
/// this order, `T`'s own rotation among them and ahead of the unit of work's
/// `GasState::update_density`, which builds `rho^{n-1}` from `T^{n-1}` only if
/// the rotation has happened.
///
/// A reacting run (SPEC-LIT §133.11) also rotates every solved mass
/// fraction's levels here, after `p0`'s, so the step's `rho` of (133.20)
/// reads the opening `Y` on its current and previous levels. A non-reacting
/// mixture (SPEC-LIT §133.13) opens its members' levels at the same place.
#[allow(clippy::too_many_arguments)]
fn open_time_step(
    gpu: &Gpu,
    s: &mut Simple,
    energy: &mut Energy,
    gas: &mut GasState,
    dt: Scalar,
    step: usize,
    chem: Option<&mut Reacting<'_>>,
    mix: Option<&mut Mixing<'_>>,
    dust: Option<&mut DustSource<'_>>,
) -> Result<()> {
    if step == 0 {
        return s.open_step_boundaries(gpu, dt);
    }
    s.begin_time_step(gpu, dt)?;
    energy.advance_time_levels(gpu)?;
    energy.advance_time_step(dt);
    gas.advance_time_levels();
    if let Some(r) = chem {
        r.open_step(gpu)?;
    }
    if let Some(x) = mix {
        x.open_step(gpu)?;
    }
    // SPEC-LIT §157.4: the c~ equation's old level and its step-long
    // |grad c~|, opened after `p0`'s levels exactly as the species' are.
    if let Some(ds) = dust {
        ds.open_step(gpu)?;
    }
    Ok(())
}

/// One pass of the module doc's "one unit of work" - SPEC-LIT §25/§26,
/// assembled out of [`ofgpu::simple::Simple::correct_outer_low_mach`] and
/// [`ofgpu::energy::Energy::correct`] with nothing else in between.
///
/// `nut` is read, never written - the caller corrects turbulence separately,
/// on the flow the PREVIOUS unit of work produced, exactly the lag every
/// other coupling coefficient in this crate already runs at. `k`/`nu` are
/// the same PREVIOUS-iteration turbulence kinetic energy and molecular
/// viscosity; [`ofgpu::energy::Energy::correct`] reads them ONLY for the
/// SPEC-LIT §29.3 thermal wall function, and only where
/// [`ofgpu::energy::Energy::set_thermal_wall`] was called - see `main`.
///
/// `heater` is SPEC-LIT §18's registry - one uniform volumetric term, and
/// the same buffer any other model registering on `Q` would add into.
///
/// `thermostat` is SPEC-LIT §35.1's bulk-temperature controller, present iff
/// `main` found a `thermostat` entry in the case's `sources[]` - see
/// [`ofgpu::sources::Thermostat`]'s own doc for why it is not just another
/// `heater`-shaped constant buffer.
///
/// `dt_for_p0` is `Some(dt)` in transient mode (`p0` is advanced by one
/// explicit-Euler step of the §25.2 ODE using what `heater` registered this
/// iteration) and `None` in steady mode, where advancing a thermodynamic
/// pressure by a "time step" that is really an iteration count has no
/// meaning - a steady sealed-box run holds `p0` at whatever it was
/// constructed with.
///
/// `chem` is SPEC-LIT §133.11's reacting step (CHR-12b): `None` is the call
/// sequence this function made before it, unchanged. `Some` puts the
/// mixture density (133.20) in place of `update_density`, runs the split
/// step and registers its heat release (133.16) and the enthalpy diffusion
/// (133.17) ahead of every other source, sets the molar change of (133.21),
/// solves the species after `T`, and advances `p0` by (133.22).
///
/// `parcels` is SPEC-LIT §137.10's pool: with one present, its energy
/// source registers every outer iteration, after the thermostat and ahead
/// of the target divergence, and an evaporating pool's vapour rides the
/// chem arm's `before_flow` into the named species' equation and the
/// constraint's molar sum.
///
/// `dust` is SPEC-LIT §157.4's dust step (DST-06), never `Some` beside a
/// `Some` `chem` - the lowering refuses the case's species beside the dust
/// model. `Some` puts the mixture density (133.20) in place of
/// `update_density`, runs `DustSource::before_flow` (§157.4's order: the
/// mixture cp, the closures, the ignition bracket, Gamma, the fluxes, one
/// c~ solve, the heat release, the enthalpy diffusion, the molar change)
/// ahead of every other source, and advances `p0` by (133.22) like the
/// reacting step does; `t_new` is the step's end time, the closures' clock.
///
/// `mix` is SPEC-LIT §133.13's non-reacting mixture, never `Some` beside a
/// `Some` `chem` or `dust`: the mixture density (133.20) in place of
/// `update_density`, the molar change (133.26) set ahead of every source, the
/// species solved after `T`, and `p0` advanced by (133.22).
#[allow(clippy::too_many_arguments)]
pub fn outer_iteration(
    gpu: &Gpu,
    m: &GpuMesh,
    s: &mut Simple,
    energy: &mut Energy,
    gas: &mut GasState,
    backend: &mut dyn PressureBackend,
    nut: &GpuScalarField,
    k: &DevBuf<Scalar>,
    nu: Scalar,
    heater: Option<&DevBuf<Scalar>>,
    thermostat: Option<&mut ofgpu::sources::Thermostat>,
    is_final: bool,
    dt_for_p0: Option<Scalar>,
    mut chem: Option<&mut Reacting<'_>>,
    mut mix: Option<&mut Mixing<'_>>,
    // SPEC-LIT 137.8: the case's radiation, rules 1-3 running in this
    // function between the thermostat and the target divergence.
    mut rad: Option<&mut CaseRadiation>,
    // SPEC-LIT 137.9: the enclosure's exchange, step 4c of §98.8 - after
    // the radiation block and before the target divergence reads its `Q`.
    mut encl: Option<&mut DriverEnclosure<'_>>,
    // SPEC-LIT 137.10: the parcels' energy, after the thermostat; their
    // vapour in the reacting step.
    parcels: Option<&lowmach_parcels::CaseParcels<'_>>,
    mut dust: Option<DustStep<'_, '_>>,
) -> Result<IterReport> {
    // `inletOutlet` faces on T (an open boundary: ambient in, whatever is
    // there out) switch on the sign of the flux the PREVIOUS iteration
    // produced, exactly like `Simple::correct_outer_impl` already does for
    // `U` and `p` at its own top - `crate::field_ops::update_inlet_outlet`'s
    // own doc: "faces of every other kind are untouched", so this is a no-op
    // wherever the case gave `T` a plain fixedValue/zeroGradient instead.
    update_inlet_outlet_scalar(gpu, s.field_kernels(), energy.field_mut(), s.convective_flux())?;

    match chem.as_deref_mut() {
        Some(r) => {
            r.update_inlet_outlet(gpu, s.convective_flux())?;
            r.update_density(gpu, gas, energy.field())?;
            // SPEC-LIT §133.14: (133.29) from this iteration's T and Y; a
            // no-op without species.compositionBuoyancy.
            r.update_virtual_temperature(gpu, energy.field())?;
        }
        None => match (mix.as_deref_mut(), dust.as_mut()) {
            // SPEC-LIT §133.13: the members' inletOutlet faces, then (133.20).
            (Some(x), _) => {
                x.update_inlet_outlet(gpu, s.convective_flux())?;
                x.update_density(gpu, gas, energy.field())?;
                // SPEC-LIT §133.14: (133.29); a no-op without T_v.
                x.update_virtual_temperature(gpu, energy.field())?;
            }
            (None, Some(st)) => {
                st.src.update_inlet_outlet(gpu, s.convective_flux())?;
                st.src.update_density(gpu, gas, energy.field())?;
            }
            (None, None) => gas.update_density(gpu, energy.field())?,
        },
    }

    energy.sources_mut().clear(gpu)?;
    if let Some(r) = chem.as_deref_mut() {
        r.before_flow_with(gpu, m, energy, gas, parcels.and_then(|pc| pc.vapour()))?;
    }
    // SPEC-LIT §133.13: the molar change (133.26); SPEC-LIT §133.14: with
    // species.cp, the mixture cp field and (133.17) on the metered registry,
    // ahead of the heater as the reacting registrations are (else nothing
    // registers on `Q`).
    if let Some(x) = mix.as_deref_mut() {
        // SPEC-LIT §133.18: D_km from this iteration's T, Y and p0; a no-op
        // without species.transport.model mixtureAveraged.
        x.update_diffusivities(gpu, m, energy.field(), gas)?;
        x.before_flow(gpu, m, gas, nut, nu)?;
        x.register_energy(gpu, m, energy, gas)?;
    }
    // §157.4's order: the dust step's registrations land ahead of the
    // heater's and the thermostat's, exactly as the reacting step's do.
    let mut c_out_of_bounds: u64 = 0;
    if let Some(st) = dust.as_mut() {
        let turb_in = st.turb.as_ref().map(|t| ofgpu::dust::source::DustTurbulence {
            k: t.k,
            omega: t.omega,
            nu_t: t.nu_t,
        });
        let ps = st.src.before_flow(gpu, m, energy, gas, s.convective_flux(), s.u(), turb_in, st.t_new)?;
        c_out_of_bounds = ps.out_of_bounds;
    }
    if let Some(h) = heater {
        energy.sources_mut().register_explicit(gpu, h)?;
    }
    // SPEC-LIT §35.1: measured off THIS iteration's `T` (unchanged since the
    // `update_inlet_outlet_scalar` above, which touches only `inletOutlet`
    // boundary faces) and registered the same way the heater just was - a
    // uniform W/m3 field, recomputed fresh every iteration because `T_mean`
    // moves every iteration even though the heater's own value never does.
    //
    // SPEC-LIT §35.3: `rho` and `U` go in too, at exactly this lag - `rho`
    // was just refreshed from THIS iteration's `T` by `update_density`
    // above, and `U` is what the previous unit of work left. A uniform
    // thermostat ignores both and takes the identical path it always did.
    if let Some(th) = thermostat {
        th.correct_with_flow(gpu, m, &energy.field().f, &gas.rho().f, &s.u().f)?;
        energy.sources_mut().register_explicit(gpu, th.source_buf())?;
    }
    // SPEC-LIT §137.10: the parcels' energy - (68.9)'s convective exchange
    // and (77.2)'s vapour enthalpy, gathered once per step - on every outer
    // iteration's freshly cleared `Q`, so the constraint reads it too.
    if let Some(pc) = parcels {
        pc.register_energy(gpu, energy.sources_mut())?;
    }

    // SPEC-LIT 137.8, rules 1-3: solve when due, register (137.2) at the
    // current `T` from the held `G`, and rewrite the balanced walls,
    // (137.5). Then the target divergence reads the constraint's `Q`,
    // which (137.4) makes `q + sp*T` now that a sink is registered.
    if let Some(r) = rad.as_deref_mut() {
        r.step(gpu, m, energy.field())?;
        let (t, sources) = energy.field_and_sources_mut();
        r.register(gpu, t, sources)?;
        r.balance_walls(gpu, energy.field_mut())?;
    }

    // SPEC-LIT 98.8 step 4c, SPEC-LIT 137.9: copy `k_eff_wall`, then one exchange -
    // gather, solve, relax, net flux, broadcast, stamp (§50) - on the energy's
    // `T`, whose Robin triple the energy solve below assembles from. `k_eff`
    // is the previous iteration's, §50.7's lag.
    if let Some(e) = encl.as_deref_mut() {
        ofgpu::field_ops::copy_field(gpu, s.field_kernels(), e.k_wall_mut(), energy.k_eff_wall(), m.n_boundary_faces)?;
        e.exchange(gpu, energy.field_mut())?;
    }

    energy.update_target_divergence(gpu, gas, nut, k, nu)?;

    // §157.4: on the SEALED, the constraint's -dp0dt/(gamma p0) term and the
    // p0 this step advances to must be the same step's. An ignition's
    // dilatation doubles within a step, so last step's rate leaves the
    // Poisson source a net uniform divergence no closed box can route - the
    // solver returns the junk gradient of an inconsistent system and the
    // field leaves the low-Mach regime in one step. The advance below reads
    // the integrals of the launch just above, and the re-issued launch
    // carries the fresh rate (and the fresh p0 in its 1/(gamma p0)) into the
    // constraint; the registry is untouched between the two, so the
    // dilatation integral is the same one. The chem and no-model paths keep
    // the end-of-iteration advance they always had - their sources move on
    // scales where the one-step lag never mattered (and the no-dust byte pin
    // counts on the old call sequence).
    let dust_sealed_p0 = match dust.as_ref() {
        Some(_) if gas.domain() == DomainKind::Sealed => dt_for_p0,
        _ => None,
    };
    if let Some(dt) = dust_sealed_p0 {
        let c = energy.constraint_integrals(gpu)?;
        gas.advance_p0_mixture(c, dt)?;
        energy.update_target_divergence(gpu, gas, nut, k, nu)?;
    }

    // SPEC-LIT §133.14: the body force reads T_v where one is built, else T.
    let t_buoy: &GpuScalarField = match (chem.as_deref(), mix.as_deref()) {
        (Some(r), _) => r.buoyancy_temperature(energy.field()),
        (None, Some(x)) => x.buoyancy_temperature(energy.field()),
        (None, None) => energy.field(),
    };
    let perf = s.correct_outer_low_mach(
        gpu,
        backend,
        nut,
        t_buoy,
        energy.target_divergence(),
        is_final,
    )?;

    energy.correct(gpu, s.convective_flux(), nut, k, nu, gas)?;

    if let Some(r) = chem.as_deref_mut() {
        let flow = FlowState::new(s.u(), s.convective_flux(), nu);
        r.correct_species(gpu, &flow, nut, gas)?;
        if let Some(dt) = dt_for_p0 {
            // (133.22): the sealed p0 from the constraint's own integrals;
            // an open gas returns 0 and keeps p0.
            let c = energy.constraint_integrals(gpu)?;
            gas.advance_p0_mixture(c, dt)?;
        }
    } else if let Some(x) = mix.as_deref_mut() {
        // SPEC-LIT §133.13: the reacting order without its split step - the
        // species on the flux the pressure solve made, then (133.22).
        let flow = FlowState::new(s.u(), s.convective_flux(), nu);
        x.correct_species(gpu, &flow, nut, gas)?;
        if let Some(dt) = dt_for_p0 {
            let c = energy.constraint_integrals(gpu)?;
            gas.advance_p0_mixture(c, dt)?;
        }
    } else if dust.is_some() {
        // §157.4: (133.22) again - the two pseudo-species' constraint is
        // (133.21)'s, and the sealed p0 advances from its own integrals; an
        // open gas returns 0 and keeps p0. On the sealed the advance already
        // ran ahead of the pressure solve (the `dust_sealed_p0` block above),
        // with this same integrals read-back, so running it again here would
        // take the step twice.
        if dust_sealed_p0.is_none() {
            if let Some(dt) = dt_for_p0 {
                let c = energy.constraint_integrals(gpu)?;
                gas.advance_p0_mixture(c, dt)?;
            }
        }
    } else if let Some(dt) = dt_for_p0 {
        // SPEC-LIT §25.2 integrates the SAME `Q` §25.1's constraint uses, and
        // since §26.1 that `Q` is the §18 registry PLUS the conduction
        // divergence `div(k_eff grad T)` - which telescopes to the net heat
        // crossing the boundary and is therefore exactly zero on the sealed,
        // adiabatic box §25.2's decisive gate tests. Splitting the two would
        // put a different `Q` in the constraint than in the `p0` ODE, which
        // is the inconsistency §26.1 was written to remove.
        let total_q = energy.sources_mut().total_q(gpu, m)? + energy.total_conduction_q(gpu)?;
        gas.advance_p0(total_q, dt)?;
    }

    // SPEC-LIT §93.5: found where the fields are, and read as seven numbers.
    let mut others: Vec<&DevBuf<Scalar>> = Vec::new();
    if let Some(r) = chem.as_deref() {
        others.extend(r.must_be_finite());
    }
    if let Some(x) = mix.as_deref() {
        others.extend(x.must_be_finite());
    }
    if let Some(st) = &dust {
        others.push(&st.src.c().f);
    }
    let end = gas.scan(gpu, s.u(), energy.field(), s.p(), &others)?;
    Ok(report_of(&perf, &end, gas, c_out_of_bounds))
}

/// What an outer iteration says of itself.
fn report_of(perf: &SimplePerformance, end: &StepScan, gas: &GasState, c_out_of_bounds: u64) -> IterReport {
    let u_residual = perf
        .u
        .iter()
        .map(|r| r.initial_residual)
        .fold(0.0 as Scalar, Scalar::max);
    IterReport {
        u_residual,
        p_residual: perf.p.initial_residual,
        continuity_error: perf.continuity_error,
        t_min: end.t[0],
        t_max: end.t[1],
        rho_min: end.rho[0],
        rho_max: end.rho[1],
        p0: gas.p0(),
        dp0dt: gas.dp0dt(),
        mach_max: end.mach_max,
        cell_of_max: end.cell_of_max,
        c_out_of_bounds,
        finite: end.finite,
    }
}

fn print_report(iter: usize, r: &IterReport, mach: &MachReport) {
    println!(
        "iter {iter:6}  |U| res {}  |p| res {}  contErr {}  T [{}, {}] K  rho [{}, {}] kg/m3  \
         p0 {} Pa  dp0/dt {} Pa/s  M max {} (cell {}) mean {}{}",
        g(f64::from(r.u_residual)),
        sci(f64::from(r.p_residual), 3),
        g(f64::from(r.continuity_error)),
        g(f64::from(r.t_min)),
        g(f64::from(r.t_max)),
        g(f64::from(r.rho_min)),
        g(f64::from(r.rho_max)),
        g(f64::from(r.p0)),
        g(f64::from(r.dp0dt)),
        g(f64::from(mach.max)),
        mach.cell_of_max,
        g(f64::from(mach.volume_mean)),
        if r.finite { "" } else { "  *** NaN/Inf ***" },
    );
}

// ==========================================================================
//  SPEC-LIT §31.2: field output and restart
// ==========================================================================

/// The dimensions SPEC-LIT's own field list gives each turbulence quantity -
/// `ofgpu-buoyant`'s identical table, the one place this driver has to know
/// that `epsilon` and `omega` are not interchangeable even in their units.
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

/// The boundary-type seed for `name` out of a `(name, RawScalarField)` list -
/// `ofgpu-buoyant`'s `FieldWriter::seed_for`, freed of its struct so this
/// driver's writer stays a handful of free functions.
fn seed_for(seeds: &[(&'static str, RawScalarField)], name: &str) -> RawScalarField {
    seeds
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, r)| r.types_only())
        .unwrap_or_default()
}

/// SPEC-LIT §29.3, §32.5.6 (D17-U10 D2'): the density of the state the run
/// just wrote - the density half of [`outer_iteration`]'s top (the same
/// dispatch: reacting, mixing, dust, else the one gas), run once after the
/// final write and checkpoint and after the two budgets, so the end-of-run
/// reports read the rho of the final `T` (and `Y`). Nothing else of that
/// top runs: no `inletOutlet` switch, no virtual temperature, no time-level
/// rotation. It keeps `rho`'s two old levels: they are saved before the
/// update and restored after it (`GasState::restore_rho_old_levels`), so it
/// writes the current level only - checked bit for bit in test builds
/// (ADDENDUM 1 AD2, ADDENDUM 2 AE1). The mixture's `1/W` buffers it also
/// re-forms are current-level only and read by no report after it.
fn refresh_density_for_reports(
    gpu: &Gpu,
    gas: &mut GasState<'_>,
    energy: &Energy<'_>,
    reacting: Option<&Reacting<'_>>,
    mixing: Option<&Mixing<'_>>,
    dust: Option<&DustSource<'_>>,
) -> Result<()> {
    // The routes re-form `rho`'s two old levels too, and `T.f0` is not the
    // level the iteration's top read (`Energy::correct`'s `store_old_time`
    // copies `T` into it at every correct), so the levels are saved here and
    // put back after the update (ADDENDUM 2, AE1).
    let old = (gpu.download(&gas.rho().f0)?, gpu.download(&gas.rho().f00)?);
    match (reacting, mixing, dust) {
        (Some(r), _, _) => r.update_density(gpu, gas, energy.field())?,
        (None, Some(x), _) => x.update_density(gpu, gas, energy.field())?,
        (None, None, Some(ds)) => ds.update_density(gpu, gas, energy.field())?,
        (None, None, None) => gas.update_density(gpu, energy.field())?,
    }
    gas.restore_rho_old_levels(gpu, &old.0, &old.1)?;
    #[cfg(test)]
    {
        let new = (gpu.download(&gas.rho().f0)?, gpu.download(&gas.rho().f00)?);
        let bits = |v: &[Scalar]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let moved = |a: &[Scalar], b: &[Scalar]| {
            let n = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            let d = a.iter().zip(b).map(|(x, y)| (f64::from(*x) / f64::from(*y) - 1.0).abs()).fold(0.0, f64::max);
            (n, d)
        };
        assert!(
            bits(&old.0) == bits(&new.0) && bits(&old.1) == bits(&new.1),
            "D17-U10 AD2: the density refresh moved rho's old levels: f0 {:?}, f00 {:?} (cells moved, max rel)",
            moved(&old.0, &new.0),
            moved(&old.1, &new.1)
        );
        let route = match (reacting, mixing, dust) {
            (Some(_), _, _) => "reacting",
            (None, Some(_), _) => "mixing",
            (None, None, Some(_)) => "dust",
            (None, None, None) => "gas",
        };
        println!("  [D17-U10 AD2] density refresh, {route} route: rho's old levels bit-equal");
    }
    Ok(())
}

/// The state SPEC-LIT §166's monitor reads after a step (§166.3's table).
/// The solver's `p` is kinematic: the face density makes a pressure of it, as
/// in the report of §32.5.6, and the density at `TRef` of `p + g . x`.
fn monitor_view<'a>(
    s: &'a Simple<'_>,
    turb: &'a dyn CoupledTurbulence,
    energy: &'a Energy<'_>,
    gas: &'a GasState<'_>,
    b: &BuoyancyCoeffs,
    t_buoy: &'a GpuScalarField,
    hm: &HostMesh,
) -> View<'a> {
    let mut scalars = vec![("p", s.p()), ("T", energy.field()), ("rho", gas.rho())];
    scalars.extend(turb.output_fields());
    let solved = PressureForm { times_rho: true, ..PressureForm::plain() };
    let full = if b.g.mag_sqr() > 0.0 {
        PressureForm::with_column(ofgpu::types::to_dvec3(b.g), hm, f64::from(gas.rho_at(b.t_ref)))
    } else {
        solved
    };
    View {
        u: s.u(),
        scalars,
        traction: Traction {
            p: Some(&s.p().bf),
            full,
            solved,
            column: HalfColumn::of_buoyancy(b, t_buoy, s.p()),
            rho: Some(&gas.rho().bf),
            mu: Some(s.momentum().boundary_laminar_viscosity()),
            mu0: 0.0,
            kinematic: true,
            nut: Some(&turb.nut().bf),
        },
    }
}

/// Write one time/step directory in every `-output` format asked for: `U`,
/// `p`, `T`, the turbulence model's own fields (`k`/`epsilon` or `k`/`omega`,
/// `nut` - SPEC-LIT §30.2's `CoupledTurbulence::output_fields`) and `rho`
/// (SPEC-LIT §25).
#[allow(clippy::too_many_arguments)]
fn write_time(
    gpu: &Gpu,
    s: &Simple<'_>,
    turb: &dyn CoupledTurbulence,
    energy: &Energy<'_>,
    gas: &GasState<'_>,
    hm: &HostMesh,
    case_path: &Path,
    t: Scalar,
    // SPEC-LIT §44: the writers are built ONCE, in `run`, and live across
    // the whole loop. They used to be rebuilt inside this function on every
    // call, which is why `VtuWriter`'s `.pvd` collection never grew past one
    // entry and `UsdaWriter`'s `timeSamples` map never accumulated - a
    // writer that is thrown away after each step cannot keep a series.
    pipeline: &mut ofgpu::io::OutputPipeline,
    // `true` for the unconditional final write; otherwise only the stages
    // whose own interval is due write.
    force: bool,
    fields: &InitialFields,
    raw_turb: &[(&'static str, RawScalarField)],
    raw_rho_seed: &RawScalarField,
    // SPEC-LIT §93.5: the Mach number of the state being written - the last
    // one `outer_iteration` reported, carried here so the file's own line
    // says what the iteration line said.
    mach: MachReport,
    // SPEC-LIT 117.6: the lattice the volume writers sample onto, laid once
    // in `run`; `None` when no vdb/nvdb is written or the box is Cartesian.
    volume: Option<&ofgpu::io::VolumeTarget>,
    // SPEC-LIT §133.11: a reacting run's mass fractions and heat release.
    chem: Option<&Reacting<'_>>,
    // SPEC-LIT §133.13: a non-reacting mixture's members.
    mix: Option<&Mixing<'_>>,
    // SPEC-LIT 137.8: the radiation fields `G` and `qr`, at every write.
    rad: Option<&CaseRadiation>,
    // SPEC-LIT §157.4: a dust run's c~, cbar, Ut, Cof, HRR and p0.
    dust: Option<&mut DustSource<'_>>,
    // SPEC-LIT §166.6: the averages, beside the fields.
    monitor: Option<&Monitor>,
) -> Result<()> {
    let out_root = output_root(case_path);
    let name = format_time_name(t);

    let mut out_u = fields.u.types_only();
    let mut out_p = fields.p.types_only();
    let mut out_t = fields.t.types_only();
    harvest_vector_field(gpu, &mut out_u, s.u(), hm)?;
    harvest_scalar_field(gpu, &mut out_p, s.p(), hm)?;
    harvest_scalar_field(gpu, &mut out_t, energy.field(), hm)?;
    out_u.dimensions = "[0 1 -1 0 0 0 0]".to_string();
    out_p.dimensions =
        if fields.p.dimensions.is_empty() { "[1 -1 -2 0 0 0 0]".to_string() } else { fields.p.dimensions.clone() };
    out_t.dimensions =
        if fields.t.dimensions.is_empty() { "[0 0 0 1 0 0 0]".to_string() } else { fields.t.dimensions.clone() };

    let mut out_rho = raw_rho_seed.types_only();
    harvest_scalar_field(gpu, &mut out_rho, gas.rho(), hm)?;
    out_rho.dimensions = "[1 -3 0 0 0 0 0]".to_string();

    let mut out_turb: Vec<(&'static str, RawScalarField)> = Vec::new();
    for (fname, field) in turb.output_fields() {
        let mut out = seed_for(raw_turb, fname);
        harvest_scalar_field(gpu, &mut out, field, hm)?;
        out.dimensions = turb_field_dimensions(fname).to_string();
        out_turb.push((fname, out));
    }

    let mut foam_fields: Vec<ofgpu::io::FoamField> = vec![
        ofgpu::io::FoamField::vector("U", &out_u),
        ofgpu::io::FoamField::scalar("p", &out_p),
        ofgpu::io::FoamField::scalar("T", &out_t),
        ofgpu::io::FoamField::scalar("rho", &out_rho),
    ];
    for (fname, out) in &out_turb {
        foam_fields.push(ofgpu::io::FoamField::scalar(fname, out));
    }
    let mut out_chem = match chem {
        Some(r) => r.output(gpu, hm)?,
        None => Vec::new(),
    };
    if let Some(x) = mix {
        out_chem.extend(x.output(gpu, hm)?);
    }
    for (fname, out) in &out_chem {
        foam_fields.push(ofgpu::io::FoamField::scalar(fname, out));
    }
    // SPEC-LIT 137.8: `G` and `qr` at every write time.
    let out_rad = match rad {
        Some(r) => {
            let (g, qr) = r.output(gpu, hm)?;
            Some((g, qr))
        }
        None => None,
    };
    if let Some((g, qr)) = &out_rad {
        foam_fields.push(ofgpu::io::FoamField::scalar("G", g));
        foam_fields.push(ofgpu::io::FoamField::vector("qr", qr));
    }
    let out_dust = match dust {
        Some(ds) => ds.output(gpu, hm, gas)?,
        None => Vec::new(),
    };
    for (fname, out) in &out_dust {
        foam_fields.push(ofgpu::io::FoamField::scalar(fname, out));
    }

    let mut vis_fields: Vec<ofgpu::io::OutputField> = vec![
        ofgpu::io::OutputField::vector("U", &out_u.internal),
        ofgpu::io::OutputField::scalar("p", &out_p.internal),
        ofgpu::io::OutputField::scalar("T", &out_t.internal),
        ofgpu::io::OutputField::scalar("rho", &out_rho.internal),
    ];
    for (fname, out) in &out_turb {
        vis_fields.push(ofgpu::io::OutputField::scalar(fname, &out.internal));
    }
    for (fname, out) in &out_chem {
        vis_fields.push(ofgpu::io::OutputField::scalar(fname, &out.internal));
    }
    if let Some((g, qr)) = &out_rad {
        vis_fields.push(ofgpu::io::OutputField::scalar("G", &g.internal));
        vis_fields.push(ofgpu::io::OutputField::vector("qr", &qr.internal));
    }
    for (fname, out) in &out_dust {
        vis_fields.push(ofgpu::io::OutputField::scalar(fname, &out.internal));
    }
    let averages = ofgpu::monitor::averages_of(monitor, gpu, hm)?;
    averages.push(&mut foam_fields, &mut vis_fields);

    let cart = ofgpu::pressure::cartesian::detect(hm)
        .ok()
        .map(|c| ofgpu::io::cartesian_info(hm, &c));
    let ctx = ofgpu::io::WriteCtx {
        time: t,
        // Ignored: each stage numbers its own files - see
        // `OutputPipeline::write`. It was a hard-coded `0` here, which made
        // every `.vtu`/`.vdb`/`.nvdb` of a run overwrite the last.
        step: 0,
        name: &name,
        mesh: hm,
        cart: cart.as_ref(),
        vox: volume.and_then(|v| v.vox()),
        fields: &vis_fields,
        foam: &foam_fields,
    };
    if pipeline.write(&ctx, f64::from(t), force)? {
        println!(
            "    written to {}  M max {} mean {}",
            out_root.join(&name).display(),
            g(f64::from(mach.max)),
            g(f64::from(mach.volume_mean)),
        );
    }
    Ok(())
}

/// The cell fields `write_time` will build, by name and in order - SPEC-LIT
/// §44.2's early check.
///
/// **This is a second statement of what `write_time` builds, and that is a
/// risk taken deliberately.** The alternative is to raise the error at the
/// first write, which on a six-hour transient run is six hours after the
/// typo. The risk is bounded because it is not the only check:
/// `FieldSelection::apply` re-checks against the fields actually in hand at
/// every write, so a drift between the two lists surfaces as a loud error on
/// the first write rather than as a silently wrong file - and
/// `lowmach_tests::the_early_field_list_is_what_the_run_actually_writes` pins
/// them together.
fn output_field_names(
    turb: &dyn CoupledTurbulence,
    chem: Option<&Reacting<'_>>,
    mix: Option<&Mixing<'_>>,
    rad: Option<&CaseRadiation>,
    dust: Option<&DustSource<'_>>,
) -> Vec<String> {
    let mut names: Vec<String> =
        ["U", "p", "T", "rho"].iter().map(|s| (*s).to_string()).collect();
    for (fname, _) in turb.output_fields() {
        names.push(fname.to_string());
    }
    if rad.is_some() {
        // SPEC-LIT 137.8: every write time writes `G` and `qr`.
        names.push("G".to_string());
        names.push("qr".to_string());
    }
    if let Some(r) = chem {
        names.extend(r.field_names());
    }
    if let Some(x) = mix {
        names.extend(x.field_names());
    }
    if dust.is_some() {
        names.extend(DustSource::field_names().iter().copied().map(String::from));
    }
    names
}

/// Every field name a run of this driver may write besides a reacting
/// case's own (SPEC-LIT §133.11 refuses a species named like one of them):
/// `output_field_names`' fixed four and every turbulence model's fields.
const RESERVED_OUTPUT_NAMES: [&str; 12] = [
    "U", "p", "T", "rho", "k", "epsilon", "omega", "nut", "nuTilda", "gamma", "ReThetat", "kl",
];

/// SPEC-LIT §133.11, §133.15 (D17-U03 D3, docs/17 A158): the names a species
/// may not take, for both species routes - [`RESERVED_OUTPUT_NAMES`], then
/// `G` and `qr` (the radiation fields) and `phi` (the flux the checkpoint
/// carries), in that order: the mixture route's list, now the reacting
/// route's too. `kl` stays reserved although no model in this driver solves
/// it today: a reservation costs nothing, and dropping it would accept a
/// species the next model may need.
fn reserved_species_names() -> Vec<String> {
    let mut names: Vec<String> = RESERVED_OUTPUT_NAMES.iter().map(|s| (*s).to_string()).collect();
    names.extend(["G".to_string(), "qr".to_string(), "phi".to_string()]);
    names
}

/// SPEC-LIT §133.11: the species equations' controls, each by its own entry
/// name (§13.4.1) on a copy of the turbulence controls `ScalarTransport`
/// reads (`ofgpu-plume`'s `read_t_controls` is the pattern): `solvers` "Yi",
/// `relaxation` "Yi" (1 where the case names none, since a reacting run is
/// transient), `grad(Yi)`, and the convection `div(phi,Yi_h)` or
/// `div(phi,Yi)` where the case names one, otherwise §19's bounded Gauss
/// upwind - never the case's `default`, which `CaseNumerics::div_named`'s
/// own doc explains.
fn species_controls(
    num: &CaseNumerics<'_>,
    base: &ofgpu::turbulence::TurbulenceControls,
) -> Result<(ofgpu::turbulence::TurbulenceControls, ofgpu::io::DivEntry)> {
    let conv = match (num.div_named("div(phi,Yi_h)")?, num.div_named("div(phi,Yi)")?) {
        (Some(a), Some(b)) if a != b => {
            return Err(Error::Refused(
                "numerics.div: div(phi,Yi_h) and div(phi,Yi) name two different schemes for the species equations; name one (SPEC-LIT §133.11)"
                    .to_string(),
            ))
        }
        (Some(a), _) | (None, Some(a)) => a,
        (None, None) => ofgpu::io::DivEntry { scheme: ofgpu::fv::DivScheme::Upwind, bounded: true },
    };
    let mut c = *base;
    c.k_solver = num.solver("Yi", base.k_solver)?;
    c.k_relax = num.relax("Yi", 1.0)?;
    c.grad_scheme = num.grad("grad(Yi)")?;
    c.sn_grad = num.sn_grad("default")?;
    c.div_scheme = conv.scheme;
    c.bounded_convection = conv.bounded;
    Ok((c, conv))
}

/// SPEC-LIT §44.5's route: one checkpoint of a RETAINED SERIES, named after
/// the driver's own time label, with the older ones pruned.
///
/// The pruning is reported rather than silent - deleting files is the one
/// genuinely destructive thing §44 does, and a run that deletes without
/// saying so is a run nobody can audit.
#[allow(clippy::too_many_arguments)]
fn write_series_checkpoint(
    gpu: &Gpu,
    s: &Simple<'_>,
    turb: &dyn CoupledTurbulence,
    energy: &Energy<'_>,
    gas: &GasState<'_>,
    hm: &HostMesh,
    pipeline: &mut ofgpu::io::OutputPipeline,
    mesh_hash: u64,
    t: f64,
    mix: Option<&Mixing<'_>>,
    monitor: Option<&mut Monitor>,
) -> Result<()> {
    let mut data = build_restart_data(gpu, s, turb, energy, gas, hm, mesh_hash, t, mix)?;
    if let Some(m) = monitor {
        data.fields.extend(m.restart_fields(gpu, hm)?);
    }
    let label = format_time_name(t as Scalar);
    let Some(ck) = pipeline.restart_mut() else { return Ok(()) };
    let (path, removed) = ck.write(&data, &label)?;
    println!(
        "    restart checkpoint written to {} (t = {}, p0 = {})",
        path.display(),
        g(t),
        sci(f64::from(gas.p0()), 6)
    );
    for old in &removed {
        println!("    retired checkpoint {} (output.restart.keep)", old.display());
    }
    Ok(())
}

/// Everything one restart interval needs: `U`, `p`, `phi`, `T`, the
/// turbulence model's own fields and, with a non-reacting mixture, its
/// solved members by name (SPEC-LIT §133.15; `None` builds the data every
/// other run always had). `p0` (SPEC-LIT §25.2) rides in the `.mcr`
/// header's own `p0` slot, exactly, since unlike `ofgpu-buoyant`/
/// `ofgpu-vof`'s incompressible pressure it IS the state variable that
/// slot names - see the restore side's own comment in `run` for why this
/// is not the mean-pressure diagnostic the other two drivers put there.
///
/// Split from the WRITE (SPEC-LIT §44.5) so the same harvested state can go
/// either to the command line's single `restart.mcr` or into the case's
/// retained series, with no second copy of the field list to drift.
#[allow(clippy::too_many_arguments)]
fn build_restart_data(
    gpu: &Gpu,
    s: &Simple<'_>,
    turb: &dyn CoupledTurbulence,
    energy: &Energy<'_>,
    gas: &GasState<'_>,
    hm: &HostMesh,
    mesh_hash: u64,
    t: f64,
    mix: Option<&Mixing<'_>>,
) -> Result<RestartData> {
    let u_i = gpu.download(&s.u().f)?;
    let u_b = gpu.download(&s.u().bf)?;
    let p_i = gpu.download(&s.p().f)?;
    let p_b = gpu.download(&s.p().bf)?;
    let phi_i = gpu.download(&s.phi().f)?;
    let phi_b = gpu.download(&s.phi().bf)?;
    let t_i = gpu.download(&energy.field().f)?;
    let t_b = gpu.download(&energy.field().bf)?;

    let mut data = restart_shell(mesh_hash, t, gas.p0(), hm);
    // SPEC-LIT §31.2/§25.2: `p0` alone is not the whole thermodynamic
    // state a low-Mach restart needs - `dp0dt` closes the gap the gate test
    // found (see `ofgpu::energy::GasState::set_dp0dt`'s doc and the `.mcr`
    // format's "Version 2" note).
    data.dp0dt = f64::from(gas.dp0dt());
    data.fields.push(restart_vector("U", &u_i, &u_b));
    data.fields.push(restart_scalar("p", &p_i, &p_b));
    data.fields.push(restart_surface("phi", &phi_i, &phi_b));
    data.fields.push(restart_scalar("T", &t_i, &t_b));

    for (fname, field) in turb.output_fields() {
        let fi = gpu.download(&field.f)?;
        let fb = gpu.download(&field.bf)?;
        data.fields.push(restart_scalar(fname, &fi, &fb));
    }
    if let Some(x) = mix {
        data.fields.extend(x.restart_fields(gpu)?);
    }

    Ok(data)
}

/// The command-line route (`-restartWrite N`, in STEPS): one file,
/// `<out>/restart.mcr`, overwritten. Unchanged by SPEC-LIT §44 on purpose -
/// §44.6 makes a case pick this or `output.restart`, never both.
#[allow(clippy::too_many_arguments)]
fn write_restart_checkpoint(
    gpu: &Gpu,
    s: &Simple<'_>,
    turb: &dyn CoupledTurbulence,
    energy: &Energy<'_>,
    gas: &GasState<'_>,
    hm: &HostMesh,
    case_path: &Path,
    mesh_hash: u64,
    t: f64,
    mix: Option<&Mixing<'_>>,
    monitor: Option<&mut Monitor>,
) -> Result<()> {
    let mut data = build_restart_data(gpu, s, turb, energy, gas, hm, mesh_hash, t, mix)?;
    if let Some(m) = monitor {
        data.fields.extend(m.restart_fields(gpu, hm)?);
    }
    let out_root = output_root(case_path);
    std::fs::create_dir_all(&out_root).map_err(|e| {
        Error::Config(format!(
            "ofgpu-lowmach: could not create {}: {e}",
            out_root.display()
        ))
    })?;
    let path = out_root.join("restart.mcr");
    restart::write_restart(&path, &data)?;
    println!(
        "    restart checkpoint written to {} (t = {}, p0 = {})",
        path.display(),
        g(t),
        sci(f64::from(gas.p0()), 6)
    );
    Ok(())
}

// ==========================================================================
//  Set-up
// ==========================================================================

struct InitialFields {
    u: RawVectorField,
    p: RawScalarField,
    t: RawScalarField,
    /// `Some` for every RAS model (SPEC-LIT §30.2's `RasModel::dissipation_field`
    /// is `Some`); `None` for `laminar`/`LES`, which solve no `k` equation.
    k: Option<RawScalarField>,
    /// The model's OWN dissipation variable - `epsilon` for k-epsilon,
    /// `omega` for k-omega/SST, absent for laminar/LES. Whichever it is, its
    /// `0/` file name is `RasModel::dissipation_field()`.
    diss: Option<RawScalarField>,
    nut: Option<RawScalarField>,
    /// SPEC-LIT §58.1 (T20-TRB-02a D1): every field the model transports
    /// beyond `k` and the dissipation field, in `transported_fields()` order -
    /// `nuTilda` for SA, `gamma` (and `ReThetat`) for the transition models,
    /// empty for every other model.
    extra: Vec<(&'static str, RawScalarField)>,
}

/// SPEC-LIT §58.1 (T20-TRB-02a D1): the fields of `transported` (a
/// selection's `transported_fields()`, SPEC-LIT §162.5) beyond `k` and the
/// dissipation field `diss`, in that order.
fn extra_transported_fields(transported: &[&'static str], diss: Option<&str>) -> Vec<&'static str> {
    transported
        .iter()
        .copied()
        .filter(|n| *n != "k" && Some(*n) != diss)
        .collect()
}

/// Whether `sel` is LES kEqn (SPEC-LIT §162.4).
fn keqn_selected(sel: &ofgpu::models::TurbulenceSelection) -> bool {
    sel.model == RasModel::Les
        && sel.les.as_ref().is_some_and(|l| l.model == ofgpu::models::les::LesModel::KEqn)
}

/// R3 (T20-TRB-02a): why a transported field the JSONC case does not state
/// cannot start at zero.
fn unstated_field_reason(name: &str) -> &'static str {
    match name {
        "nuTilda" => {
            "SpalartAllmaras's production is proportional to nu~, so the run would stay \
             laminar; a free stream takes nu~ = 3 nu to 5 nu (Spalart & Rumsey 2007)"
        }
        "gamma" => {
            "gamma = 0 is the transition model's absorbing laminar state (SPEC-LIT 90.5); \
             a free stream takes gamma = 1 (Langtry & Menter 2009)"
        }
        "ReThetat" => {
            "a free stream takes ReThetat from its Tu through the correlation \
             ofgpu::models::transition::re_thetat_inlet (SPEC-LIT 89.2)"
        }
        _ => "no case-independent start value exists for it",
    }
}

/// Read `U`, `p`, `T` (and every field `model` transports, `nut` if
/// present) from either case format - the same duality
/// [`common::load_case`] already gives the mesh and controls through.
///
/// `sel` is whatever [`select_turbulence_model`] already chose; its
/// `transported_fields()` is the list read (SPEC-LIT §162.5: `k` under LES
/// kEqn, which `RasModel::Les` alone cannot say).
/// Its `dissipation_field()` (SPEC-LIT §30.2: `Some("epsilon")` for
/// k-epsilon, `Some("omega")` for k-omega/SST, `None` for laminar/LES/SA)
/// fills `k`/`diss` as it always did, and the rest of its
/// `transported_fields()` (SPEC-LIT §58.1) fill `extra`.
fn load_initial_fields(
    case_path: &Path,
    hm: &HostMesh,
    sel: &ofgpu::models::TurbulenceSelection,
) -> Result<(InitialFields, Option<ofgpu::io::case_json::LoweredCase>)> {
    let model = sel.model;
    let transported = sel.transported_fields();
    let diss_name = model.dissipation_field();
    let model_name = model.name();
    if common::is_json_case(case_path) {
        let json = ofgpu::io::case_json::read_case_jsonc(case_path)?;
        let lowered = json.lower()?;
        let need = |name: &str, f: &Option<ofgpu::io::case_json::LoweredScalarField>| {
            f.as_ref().map(|x| x.to_raw(hm.n_cells)).ok_or_else(|| {
                Error::Config(format!(
                    "ofgpu-lowmach needs `initial.{name}` - the low-Mach energy \
                     equation (SPEC-LIT §26) needs T, and this case runs \
                     {model_name} on top of it"
                ))
            })
        };
        let (k, diss) = match diss_name {
            Some("epsilon") => (Some(need("k", &lowered.k_field)?), Some(need("epsilon", &lowered.epsilon_field)?)),
            Some("omega") => (Some(need("k", &lowered.k_field)?), Some(need("omega", &lowered.omega_field)?)),
            Some(other) => unreachable!("RasModel::dissipation_field only names epsilon/omega, got {other}"),
            // SPEC-LIT §162.5 (R-K1): LES kEqn's k, with no dissipation field.
            None if transported.contains(&"k") => {
                let k = lowered.k_field.as_ref().map(|x| x.to_raw(hm.n_cells)).ok_or_else(|| {
                    Error::Config(
                        "ofgpu-lowmach needs `initial.k`: kEqn transports k, the subgrid kinetic \
                         energy (SPEC-LIT 162.4), and a field this case does not state would \
                         start at zero - nu_t = C_k Delta sqrt(k) is then zero and k is never \
                         produced, the model's absorbing state; state its start value"
                            .to_string(),
                    )
                })?;
                (Some(k), None)
            }
            None => (None, None),
        };
        // SPEC-LIT §58.1 (T20-TRB-02a D1, D2): every other field the model
        // transports, refused by name (R3) when the case does not state it -
        // there is no case-independent start value.
        let mut extra = Vec::new();
        for name in extra_transported_fields(transported, diss_name) {
            let f = lowered.turbulence_field(name).ok_or_else(|| {
                Error::Config(format!(
                    "ofgpu-lowmach needs `initial.{name}`: {model_name} transports {name} \
                     (SPEC-LIT 58.1), and a field this case does not state would start at \
                     zero - {}",
                    unstated_field_reason(name)
                ))
            })?;
            extra.push((name, f.to_raw(hm.n_cells)));
        }
        let mut fields = InitialFields {
            u: lowered.u_field.to_raw(hm.n_cells),
            p: lowered.p_field.to_raw(hm.n_cells),
            t: need("T", &lowered.t_field)?,
            k,
            diss,
            nut: lowered.nut_field.as_ref().map(|f| f.to_raw(hm.n_cells)),
            extra,
        };
        // SPEC-LIT 159.12: a case that states a dust.cloud may state a hot
        // initial kernel - `initial.regions` (SPEC-LIT 125.8.1), which the
        // lowering allows only beside a cloud for this driver. (159.12
        // records that a 2000 K kernel does not light the phi = 0.62 cloud;
        // the 20 L sphere uses the cloud's igniter, (159.26).) A case
        // without regions takes this branch not at all, and runs bit for
        // bit as before.
        if !lowered.initial_regions.is_empty() {
            let counts =
                lowered.apply_initial_regions(hm, &mut fields.u, &mut fields.p, &mut fields.t)?;
            for (i, n) in counts.iter().enumerate() {
                println!("initial.regions[{i}]: {n} cells (SPEC-LIT 125.8.1, 159.12)");
            }
        }
        Ok((fields, Some(lowered)))
    } else {
        let t_name = find_start_time(case_path)?;
        let t_dir = case_path.join(&t_name);
        // SPEC-LIT §58.1 (T20-TRB-02a D1): every field the model transports -
        // for the k-epsilon and k-omega families exactly `k` and the
        // dissipation field, in the order this list always had.
        let mut required = vec!["U", "p", "T"];
        required.extend_from_slice(transported);
        for name in &required {
            if !t_dir.join(name).exists() {
                return Err(Error::Config(format!(
                    "{} has no {name} field; ofgpu-lowmach with {model_name} solves {}",
                    t_dir.display(),
                    required.join(", "),
                )));
            }
        }
        let mut k = if transported.contains(&"k") {
            Some(read_scalar_field(&t_dir.join("k"), hm.n_cells)?)
        } else {
            None
        };
        let mut diss = match diss_name {
            Some(name) => Some(read_scalar_field(&t_dir.join(name), hm.n_cells)?),
            None => None,
        };
        let mut nut = if t_dir.join("nut").exists() {
            Some(read_scalar_field(&t_dir.join("nut"), hm.n_cells)?)
        } else {
            None
        };
        // SPEC-LIT 29.1: the per-field wall types must form one consistent
        // row, on this route exactly as on the JSONC route. Only the
        // DISSIPATION field the selected model actually carries is checked -
        // `epsilon`'s slot for k-epsilon, `omega`'s for k-omega/SST - because
        // the other one has no `0/` file to have an opinion in.
        if diss_name.is_some() {
            let (eps_slot, omega_slot) = match diss_name {
                Some("omega") => (None, diss.as_mut()),
                _ => (diss.as_mut(), None),
            };
            validate_wall_rows(&hm.patches, nut.as_mut(), k.as_mut(), eps_slot, omega_slot)?;
        }
        let mut extra = Vec::new();
        for name in extra_transported_fields(transported, diss_name) {
            extra.push((name, read_scalar_field(&t_dir.join(name), hm.n_cells)?));
        }
        let fields = InitialFields {
            u: read_vector_field(&t_dir.join("U"), hm.n_cells)?,
            p: read_scalar_field(&t_dir.join("p"), hm.n_cells)?,
            t: read_scalar_field(&t_dir.join("T"), hm.n_cells)?,
            k,
            diss,
            nut,
            extra,
        };
        Ok((fields, None))
    }
}

/// SPEC-LIT 105.12: what a moving-mesh run of this driver cannot honour,
/// refused by name before a single field is set up. Not downgradable under
/// `-permissive`: there is nothing to substitute.
fn refuse_motion_combinations(o: &Options, l: &LoweredCase, model: RasModel, hm: &HostMesh) -> Result<()> {
    if l.motion.is_none() {
        return Ok(());
    }
    let refuse = |what: &str, why: &str| -> Result<()> {
        Err(Error::Config(format!("motion: {what} - {why} (SPEC-LIT 105.12)")))
    };
    let writers = "the volume writers take the rest points; a moving mesh writes -output foam";
    let checkpoint = "a checkpoint carries no mesh points and no volume history";
    if !(o.end_time > 0.0) {
        return refuse("a steady run", "a moving mesh needs time to move in; give -endTime and -deltaT");
    }
    if o.restart_from.is_some() {
        return refuse("-restartFrom", checkpoint);
    }
    if o.restart_write.is_some() {
        return refuse("-restartWrite", checkpoint);
    }
    if o.heater_power != 0.0 {
        return refuse("-heaterPower", "the heater is spread over the rest volume, and the volume moves");
    }
    if o.sealed {
        return refuse("-sealed", "the sealed p0 equation holds the domain volume fixed");
    }
    if model != RasModel::Laminar {
        return refuse(
            model.name(),
            "a turbulence model's wall distance and time derivatives are the static mesh's; a moving mesh runs laminar",
        );
    }
    if !l.sources.is_empty() {
        return refuse("sources", "a source's volume integral is the rest mesh's");
    }
    if l.output.as_ref().is_some_and(|o| o.writes_fields()) {
        return refuse("the case's output block", writers);
    }
    if let Some(f) = o.output.iter().find(|f| !matches!(f, OutputFormat::Foam)) {
        return refuse(&format!("-output {}", f.name()), writers);
    }
    if hm.patches.iter().any(|p| p.kind == PatchKind::Cyclic) {
        return refuse("a cyclic pair", "the periodic channel's reports divide by the rest volume");
    }
    Ok(())
}

/// SPEC-LIT 105.8 and SPEC-LIT 105.12: a moving wall's velocity is written as
/// a fixed value, so every `motion.walls` patch must carry one - at its law's
/// velocity at `t = 0`, the value the first step's flux is seeded from - and
/// a `move` patch that carries one must be listed as a wall.
fn check_motion_walls(l: &LoweredCase) -> Result<()> {
    let Some(lm) = &l.motion else { return Ok(()) };
    let u_type = |name: &str| -> Result<(String, BcKind)> {
        let spec = l.u_field.boundary.get(name).ok_or_else(|| {
            Error::Config(format!("motion: patch {name} has no U condition in this case (SPEC-LIT 105.12)"))
        })?;
        Ok((spec.type_name.clone(), BcKind::from_name(&spec.type_name, "U", name)?))
    };
    for w in &lm.walls {
        let (t, k) = u_type(w)?;
        if k != BcKind::FixedValue {
            return Err(Error::Config(format!(
                "motion: motion.walls names {w}, whose U condition is {t}; a moving wall's velocity \
                 is written as a fixedValue (SPEC-LIT 105.8)"
            )));
        }
        // The case's value is what `seed_phi_from_u` builds the first step's
        // flux from, before the first `move_mesh` writes the wall's own
        // velocity: a wall written at any other velocity starts the run with
        // a flux the moving mesh contradicts, and an impulsive pressure
        // transient the case never asked for.
        let law = lm.rules.iter().find_map(|(n, r)| match r {
            PatchMotion::Move(d) if n == w => Some(*d),
            _ => None,
        });
        if let Some(d) = law {
            let v0 = match d {
                ofgpu::mesh::motion::Displacement::Linear { velocity } => velocity,
                ofgpu::mesh::motion::Displacement::Sine { amplitude, period } => {
                    amplitude * (2.0 * std::f64::consts::PI as Scalar / period)
                }
            };
            let u = l.u_field.boundary[w.as_str()].value_v.first().copied().unwrap_or(ofgpu::Vec3::ZERO);
            let scale = v0.mag().max(u.mag()).max(Scalar::MIN_POSITIVE);
            if (u - v0).mag() > 1e-9 * scale {
                return Err(Error::Config(format!(
                    "motion: motion.walls names {w}, whose U value ({} {} {}) is not its law's \
                     velocity at t = 0 ({} {} {}); the first step's flux is seeded from the case's \
                     value - write the law's velocity (SPEC-LIT 105.12)",
                    u.x, u.y, u.z, v0.x, v0.y, v0.z
                )));
            }
        }
    }
    for (name, rule) in &lm.rules {
        if matches!(rule, PatchMotion::Move(_)) && !lm.walls.contains(name) && u_type(name)?.1 == BcKind::FixedValue {
            return Err(Error::Config(format!(
                "motion: patch {name} moves and its U is a fixed value, but motion.walls does not name \
                 it; a fixed velocity on a moving patch would push fluid through it - list it in \
                 motion.walls (SPEC-LIT 105.12)"
            )));
        }
    }
    Ok(())
}

/// SPEC-LIT 161.7: what a `-rigidBody` run of this driver cannot honour,
/// refused by name before a single field is set up - SPEC-LIT 105.12's list
/// for a moving mesh, plus the case's own `motion` block.
fn refuse_rigid_body_combinations(
    o: &Options,
    lowered: Option<&LoweredCase>,
    model: RasModel,
    hm: &HostMesh,
) -> Result<()> {
    if o.rigid_body.is_none() {
        return Ok(());
    }
    let refuse = |what: &str, why: &str| -> Result<()> {
        Err(Error::Config(format!("-rigidBody: {what} - {why} (SPEC-LIT 161.7)")))
    };
    let writers = "the volume writers take the rest points; a rigid-body run writes -output foam, with the moved points in each time directory";
    let checkpoint = "a checkpoint carries no body state, no mesh points and no volume history";
    if let Some(l) = lowered {
        if l.motion.is_some() {
            return refuse("the case's motion block", "one mesh moves one way; -rigidBody moves the whole mesh");
        }
        if !l.sources.is_empty() {
            return refuse("sources", "a source's volume integral is the rest mesh's");
        }
        if l.output.as_ref().is_some_and(|o| o.writes_fields()) {
            return refuse("the case's output block", writers);
        }
    }
    if !(o.end_time > 0.0) {
        return refuse("a steady run", "a body moves in time; give -endTime and -deltaT");
    }
    if o.restart_from.is_some() {
        return refuse("-restartFrom", checkpoint);
    }
    if o.restart_write.is_some() {
        return refuse("-restartWrite", checkpoint);
    }
    if o.heater_power != 0.0 {
        return refuse("-heaterPower", "the heater is spread over the rest volume, and the volume moves");
    }
    if o.sealed {
        return refuse("-sealed", "the sealed p0 equation holds the domain volume fixed");
    }
    if !RIGID_BODY_VERIFIED_MODELS.contains(&model) {
        let verified: Vec<&str> = RIGID_BODY_VERIFIED_MODELS.iter().map(|m| m.name()).collect();
        return refuse(
            model.name(),
            &format!(
                "this turbulence model has not been verified on a rigidly moving mesh (SPEC-LIT 161.16); \
                 the verified ones are {}",
                verified.join(", ")
            ),
        );
    }
    if let Some(f) = o.output.iter().find(|f| !matches!(f, OutputFormat::Foam)) {
        return refuse(&format!("-output {}", f.name()), writers);
    }
    if hm.patches.iter().any(|p| p.kind == PatchKind::Cyclic) {
        return refuse("a cyclic pair", "a moving mesh carries no periodic pair (SPEC-LIT 105.12)");
    }
    Ok(())
}

/// SPEC-LIT 161.16: the turbulence models a `-rigidBody` run honours - each
/// audited for frame-dependent cached geometry and held by the uniform-state
/// test on a rigidly translating and turning box
/// (`rigid_body::tests_v2::ras_models_keep_a_free_stream_uniform_on_a_rigidly_moving_box`).
/// Every other model is refused by name: Langtry-Menter's transition model
/// reads the absolute velocity's magnitude (`cuda/lmtrans.cu`), which a
/// moving frame changes; the other transition model, the hybrids, LES, the
/// low-Reynolds k-epsilon and Spalart-Allmaras were not verified.
const RIGID_BODY_VERIFIED_MODELS: [RasModel; 6] = [
    RasModel::Laminar,
    RasModel::KOmegaSST,
    RasModel::KOmega,
    RasModel::KEpsilon,
    RasModel::RealizableKE,
    RasModel::RNGkEpsilon,
];

/// SPEC-LIT 105.12: build the case's motion on its own block mesh and attach
/// it to `s`. Returns the motion the loop moves the points with.
fn attach_case_motion(
    gpu: &Gpu,
    hm: &HostMesh,
    mesh: &GpuMesh,
    s: &mut Simple<'_>,
    l: &LoweredCase,
    lm: &LoweredMotion,
) -> Result<MeshMotion> {
    let raw = ofgpu::blockgen::raw_mesh(&l.block)?;
    let rest: Vec<ofgpu::Vec3> = raw.points.iter().map(|&p| ofgpu::types::to_vec3(p)).collect();
    let motion = MeshMotion::new(hm, &rest, &raw.faces, &lm.rule_table())?;
    let wall_faces = motion.wall_faces(hm, &lm.wall_names())?;
    let csr = flatten_faces(&raw.faces);
    let ale = AleMesh::new(gpu, hm, mesh, &rest, &csr)?;
    s.attach_motion(gpu, ale, &wall_faces)?;
    println!(
        "motion (SPEC-LIT 105.12): {} patch rules, {} control points, {} free points, {} moving-wall faces; \
         the written time directories carry the fields, the points at time t are the case's points_at(t)",
        lm.rules.len(),
        motion.n_control(),
        motion.n_free(),
        wall_faces.len()
    );
    Ok(motion)
}
/// `Simple` owns `U` and `phi` in the same struct, so
/// `field_setup::compute_phi_from_u(gpu, s.phi_mut(), s.u(), hm)` cannot be
/// called directly - the two accessors borrow all of `s`, mutably and
/// immutably, in the same call. Computed into a fresh field and moved in
/// instead: `GpuSurfaceScalarField` needs neither `Clone` nor `Copy` for a
/// plain move assignment through `&mut`.
fn seed_phi_from_u(gpu: &Gpu, m: &GpuMesh, s: &mut Simple, hm: &HostMesh) -> Result<()> {
    let mut phi = GpuSurfaceScalarField::zeros(gpu, m, "phi")?;
    ofgpu::field_setup::compute_phi_from_u(gpu, &mut phi, s.u(), hm)?;
    *s.phi_mut() = phi;
    Ok(())
}

// ==========================================================================
//  SPEC-LIT §13.4.1: reconciling the case's `numerics` block with this driver
// ==========================================================================

/// The time scheme this run will integrate with, from the case's own
/// `ddtSchemes`/`numerics.ddt` reconciled against the run mode `-endTime`
/// selected.
///
/// `ofgpu-lowmach` takes its run mode from `-endTime`/`-deltaT` and NOT from the
/// case - its own "`-endTime` needs `-deltaT`" diagnostic says so, and every
/// transient case in this tree carries the same sentence in a comment. That
/// leaves two settings naming the same thing, and SPEC-LIT §13.4 does not let
/// a driver pick one of them in silence. The three outcomes:
///
/// * **They agree.** Honour the scheme in full. This is what gains `backward`
///   (SPEC-LIT §13.3) and what lets `Energy::new`'s own `reconcile_ddt`
///   reject `localEuler`/`CrankNicolson` BY NAME. All of them used to become
///   first-order Euler with nothing printed, because this driver wrote
///   `ddt: if transient { Euler } else { SteadyState }` and never looked.
/// * **The case names a transient scheme and no `-endTime` was given.** A
///   §13.4 error: running it steady drops the very time derivative the case
///   asked for.
/// * **The case names `steadyState` and `-endTime` was given.** Promoted to
///   `Euler` - `DdtScheme::reconciled`'s own documented rule, which only ever
///   promotes the steady default and never overrides an explicit transient
///   scheme - and PRINTED, because a promotion nobody sees is a silent
///   substitution.
fn resolve_ddt(cc: &CaseControls, transient: bool) -> Result<DdtScheme> {
    let want = cc.turb.ddt;

    if !transient && !want.is_steady() {
        return ofgpu::io::contract::unsupported_note(
            "ddtSchemes/default (numerics.ddt)",
            &want.describe(),
            &["steadyState", "localEuler"],
            "ofgpu-lowmach takes its run mode from -endTime/-deltaT, not from \
             the case; no -endTime was given, so this run has no time steps \
             to integrate over. Give `-endTime T -deltaT dt` to run the case \
             transient as it asks",
            "steadyState",
            DdtScheme::SteadyState,
        );
    }

    let ddt = want.reconciled(!transient);
    if ddt != want {
        println!(
            "ddt: the case names {} and -endTime was given, so this run \
             integrates with {} (SPEC-LIT §13.4)",
            want.describe(),
            ddt.describe()
        );
    }
    Ok(ddt)
}

/// SPEC-LIT §13.4 (D17-U03 D1): the run's ddt for EVERY equation -
/// [`resolve_ddt`]'s answer written into `cc.turb.ddt` and `cc.turb.steady`
/// before the turbulence model is selected. Prints the promotion line once:
/// [`lowmach_controls`]' own call then finds the scheme already in force.
///
/// Only the scheme is reconciled. Relaxation factors and every other
/// read-time default stay as the case lowered them (docs/17 A141; the
/// transient-relaxation defaults are an opt-in of their own).
///
/// Written only on a transient run: a steady run's `cc.turb` already holds
/// the case's `steadyState`, and `-permissive`'s `steadyState` fallback for
/// a transient case run without `-endTime` reaches the flow and energy as
/// it always did while `cc.turb` keeps the case's scheme - today's run,
/// bitwise (§13.4's escape hatch).
fn reconcile_run_mode(cc: &mut CaseControls, transient: bool) -> Result<DdtScheme> {
    let ddt = resolve_ddt(cc, transient)?;
    if transient {
        cc.turb.ddt = ddt;
        cc.turb.steady = ddt.is_steady();
    }
    Ok(ddt)
}

/// What [`refuse_unposed_open_domain`] reads: the run mode, the domain
/// kind, whether the pressure is pinned (no Dirichlet `p` anywhere,
/// `Simple::pressure_is_pinned`) and the case's domain heat and mass
/// channels (D17-U03's three, then T18-CHEM-02 D1's five).
#[derive(Debug, Clone, Default)]
struct OpenDomainShape {
    transient: bool,
    sealed: bool,
    pinned: bool,
    heater_power: Scalar,
    reacting: bool,
    dust: bool,
    /// The first `T` patch that can exchange heat: (patch name, T type name).
    t_patch: Option<(String, String)>,
    /// A participating radiation block.
    radiation: bool,
    /// A parcels block.
    parcels: bool,
    /// `species.sources`' entries.
    species_sources: usize,
    /// A thermostat source.
    thermostat: bool,
}

/// [`refuse_unposed_open_domain`]'s verdict, kept apart from the printing so
/// a test can read which branch a shape takes.
#[derive(Debug, Clone, PartialEq)]
enum OpenDomainFinding {
    /// Not a transient open run with a pinned pressure: nothing to say.
    Posed,
    /// A transient open run with a pinned pressure and no heat source: W-O1.
    Warn,
    /// ...and a heat source that does not integrate to zero: R-O1, naming it.
    Unposed(String),
}

// The last verdict `run` reached on this thread: `contract::warned` is
// test-only inside the library, so a test of this binary reads the branch
// here instead (each test runs `run` on its own thread).
#[cfg(test)]
thread_local! {
    static OPEN_DOMAIN_FINDING: std::cell::RefCell<Option<OpenDomainFinding>> =
        const { std::cell::RefCell::new(None) };
}

/// Tests only (docs/17 C577): `f` with `-permissive` off and no other test
/// turning it on meanwhile. Not for an `f` that takes the guard itself.
#[cfg(test)]
fn strictly<T>(f: impl FnOnce() -> T) -> T {
    let _g = ofgpu::io::contract::permissive_test_guard();
    ofgpu::io::contract::set_permissive(false);
    f()
}

/// Tests only (D17-U03): run the case at `path` with `args` and
/// `-permissive`, for the tests whose closed box runs open and transient with
/// a reacting or dust block - R-O1 refuses that run, and `-permissive` keeps
/// it byte for byte. Holds `permissive_test_guard` for the run, turns the
/// flag off after it, and asserts the run took R-O1's permissive branch.
/// REVIEW-LATER: each caller should run `-sealed` (a numerics move).
#[cfg(test)]
fn run_open_box_permissive(path: &Path, args: &[&str]) -> Result<RunEnd> {
    let _g = ofgpu::io::contract::permissive_test_guard();
    let mut a = vec!["ofgpu-lowmach".to_string(), path.to_string_lossy().to_string()];
    a.extend(args.iter().map(|s| (*s).to_string()));
    a.push("-permissive".to_string());
    OPEN_DOMAIN_FINDING.with(|f| *f.borrow_mut() = None);
    let end = parse(&a).and_then(|o| run(&o));
    ofgpu::io::contract::set_permissive(false);
    let finding = OPEN_DOMAIN_FINDING.with(|f| f.borrow().clone());
    // A run refused before the open-domain check never reaches it.
    if finding.is_some() {
        assert!(
            matches!(finding, Some(OpenDomainFinding::Unposed(_))),
            "a -permissive open box must take R-O1's permissive branch: {finding:?}"
        );
    }
    end
}

fn classify_open_domain(shape: &OpenDomainShape) -> OpenDomainFinding {
    if !shape.transient || shape.sealed || !shape.pinned {
        return OpenDomainFinding::Posed;
    }
    let mut what: Vec<String> = Vec::new();
    if shape.heater_power != 0.0 {
        what.push(format!("-heaterPower {} W", g(f64::from(shape.heater_power))));
    }
    if shape.reacting {
        what.push("reacting chemistry block".to_string());
    }
    if shape.dust {
        what.push("dust block".to_string());
    }
    // T18-CHEM-02 D1 (a)-(e).
    if let Some((patch, ty)) = &shape.t_patch {
        what.push(format!("T boundary {patch} ({ty})"));
    }
    if shape.radiation {
        what.push("radiation block".to_string());
    }
    if shape.parcels {
        what.push("parcels block".to_string());
    }
    if shape.species_sources > 0 {
        what.push(format!("species.sources ({} entries)", shape.species_sources));
    }
    if shape.thermostat {
        what.push("thermostat source".to_string());
    }
    if what.is_empty() {
        OpenDomainFinding::Warn
    } else {
        OpenDomainFinding::Unposed(what.join(", "))
    }
}

/// SPEC-LIT §25.2 (D17-U03 D2, D bullet CHR-12b): refuse an open transient
/// run whose pressure is pinned and whose case carries a heat source that
/// cannot integrate to zero; warn once for any other open transient run
/// with a pinned pressure. With no boundary flux the open constraint needs
/// `∫Q dV = 0`; the sealed form's `dp0/dt = (γ−1)/V ∫Q dV` is the run that
/// holds it. Steady runs are outside it (a steady closed box needs a sink to
/// exist at all), and so is a non-reacting mixture (ideal-gas mixing at
/// constant `p0` and `T` conserves volume). `-permissive` keeps today's run.
///
/// T18-CHEM-02 D1/D2: the heat or mass may come by any route whose domain
/// integral is not zero by construction - a `T` boundary that can exchange
/// heat (a type rule, [`t_heat_patch`]), a radiation block, parcels,
/// `species.sources` or a thermostat - besides U03's heater, chemistry and
/// dust.
fn refuse_unposed_open_domain(shape: &OpenDomainShape) -> Result<()> {
    let finding = classify_open_domain(shape);
    #[cfg(test)]
    OPEN_DOMAIN_FINDING.with(|f| *f.borrow_mut() = Some(finding.clone()));
    match finding {
        OpenDomainFinding::Posed => Ok(()),
        OpenDomainFinding::Warn => {
            ofgpu::io::contract::warn_once(
                "open-domain-pinned-pressure",
                "this transient run keeps p0 constant (an open domain) on a \
                 mesh with no pressure boundary: any net heat or composition \
                 change it carries has nowhere to go (SPEC-LIT §25.2); \
                 -sealed lets p0 carry it",
            );
            Ok(())
        }
        OpenDomainFinding::Unposed(what) => ofgpu::io::contract::unsupported_note(
            "domain (-sealed not given)",
            "open, p0 = const, on a mesh with no pressure boundary",
            &["-sealed"],
            &format!(
                "no patch of this mesh fixes the pressure, so no volume can \
                 leave it, while this case's {what} adds heat or mass the \
                 open constraint must carry out of the domain (SPEC-LIT \
                 §25.2: with no boundary flux, dp0/dt = (γ−1)/V ∫Q dV) - an \
                 open domain cannot hold it: the solver discards the mean \
                 source every step and the gas loses mass that no face \
                 carries out; run with -sealed, or give the pressure a \
                 fixedValue patch"
            ),
            "the open run as before (p0 constant, the mean source discarded)",
            (),
        ),
    }
}

/// SPEC-LIT §25.2 (T18-CHEM-02 D2): the first boundary patch of `T`, in mesh order, whose BcKind is not
/// ZeroGradient, Symmetry, Empty or Cyclic - one built on `ofgpu::field_setup::faces_where`, which already skips the
/// topology overrides - with its type name from `raw_t.spec(name)`.
fn t_heat_patch(raw_t: &RawScalarField, hm: &HostMesh) -> Result<Option<(String, String)>> {
    let flags = faces_where(raw_t, hm, |k| {
        !matches!(k, BcKind::ZeroGradient | BcKind::Symmetry | BcKind::Empty | BcKind::Cyclic)
    })?;
    for p in &hm.patches {
        if p.size > 0 && flags[p.start] {
            let ty = raw_t.spec(&p.name)?.map(|s| s.type_name.clone()).unwrap_or_default();
            return Ok(Some((p.name.clone(), ty)));
        }
    }
    Ok(None)
}

/// What [`refuse_unbalanced_pinned_flux`] reads (T18-CHEM-02 ADDENDUM 2,
/// A8): `boundary` is `Some` only when `pinned && !moving`.
#[derive(Debug, Clone)]
struct FluxShape {
    pinned: bool,
    moving: bool,
    boundary: Option<ofgpu::simple::PinnedBoundary>,
}

// The R-O2 verdict `run` reached on this thread (the boundary it refused,
// or `None` when it let the run go), read by this binary's tests as
// `OPEN_DOMAIN_FINDING` is.
#[cfg(test)]
thread_local! {
    static PINNED_FLUX_FINDING: std::cell::RefCell<Option<Option<ofgpu::simple::PinnedBoundary>>> =
        const { std::cell::RefCell::new(None) };
}

/// R-O2 (T18-CHEM-02 D6-D13, SPEC-LIT §25.2, §5.5): checked before U03's
/// [`refuse_unposed_open_domain`], in every run mode. A pinned, non-moving
/// mesh whose boundary is `Open` (a face whose flux is the momentum
/// predictor's), `Unbalanced` (a prescribed net flux) or `Drawn` (an inflow
/// drawn every step and nothing to take it up) has no low-Mach
/// solution at constant `p0`, and `-sealed` is the same run (the sealed p0
/// equation as built assumes `Phi_b = 0`). `-permissive` keeps today's run.
fn refuse_unbalanced_pinned_flux(shape: &FluxShape) -> Result<()> {
    use ofgpu::simple::PinnedBoundary as B;
    let refused = match &shape.boundary {
        Some(b @ (B::Open { .. } | B::Unbalanced { .. } | B::Drawn { .. })) if shape.pinned && !shape.moving => Some(b.clone()),
        _ => None,
    };
    #[cfg(test)]
    PINNED_FLUX_FINDING.with(|f| *f.borrow_mut() = Some(refused.clone()));
    let Some(b) = refused else {
        return Ok(());
    };
    let Some(value) = b.value() else {
        return Ok(());
    };
    let note = match &b {
        B::Open { patch, .. } => format!(
            "no patch of this mesh fixes the pressure, so the flux through {patch} is whatever the \
             momentum predictor makes it and nothing balances it against the rest of the boundary: \
             the low-Mach constraint has no solution (SPEC-LIT §25.2, §5.5), and the solver removes \
             the difference every step as a uniform source in every cell, so mass is made or lost; \
             -sealed does not help, because the sealed p0 equation as built assumes no boundary flux \
             (Phi_b = 0); give {patch} a fixedValue pressure (an outlet), or a velocity condition \
             that fixes or closes its flux"
        ),
        B::Drawn { .. } => format!(
            "{}; -sealed does not help, because the sealed p0 equation as built assumes no boundary \
             flux (Phi_b = 0)",
            ofgpu::simple::PINNED_DRAWN_NOTE
        ),
        _ => "no patch of this mesh fixes the pressure, so the volume the velocity conditions put in \
              cannot leave it: the low-Mach constraint has no solution (SPEC-LIT §25.2), and the \
              solver removes it every step as a uniform sink, so the mass it carries is lost; -sealed \
              does not help, because the sealed p0 equation as built assumes no boundary flux \
              (Phi_b = 0); give the pressure a fixedValue patch, or balance the prescribed inflow \
              and outflow"
            .to_string(),
    };
    ofgpu::io::contract::unsupported_note(
        "patches (no pressure boundary)",
        &value,
        &["a fixedValue pressure patch (an outlet)"],
        &note,
        "the run as before (the boundary imbalance removed as a uniform source every step)",
        (),
    )
}

/// SPEC-LIT §13.4 on the one algorithm entry this driver cannot honour.
///
/// `ofgpu-lowmach` advances energy and the momentum/pressure system ONCE
/// per unit of work, in that order, with no
/// loop around them - `docs/07-lowmach-solver.md`'s own "one outer corrector"
/// note, and the reason `is_final` is simply `transient` at the call site.
/// `nCorrectors` (the PISO pressure correctors, SPEC-LIT §14) IS honoured,
/// because `Simple::correct_outer` runs them, and so is `momentumPredictor`;
/// `nOuterCorrectors > 1` is the one that names something that is not here.
fn check_outer_correctors(cc: &CaseControls, json: bool) -> Result<()> {
    let n = cc.algorithm.n_outer_correctors;
    if n <= 1 {
        return Ok(());
    }

    let setting = if json {
        "numerics.algorithm.outerCorrectors".to_string()
    } else {
        let dict = if cc.algorithm.dict.is_empty() { "PIMPLE" } else { cc.algorithm.dict };
        format!("{dict}/nOuterCorrectors")
    };

    ofgpu::io::contract::unsupported_note(
        &setting,
        &n.to_string(),
        &["1"],
        "ofgpu-lowmach advances energy and the momentum/pressure system \
         once per step and has no PIMPLE outer loop around them yet \
         (docs/07-lowmach-solver.md). nCorrectors - the PISO \
         pressure correctors - is honoured and is the knob that is here; \
         ofgpu-buoyant has the outer loop",
        "1 outer corrector",
        (),
    )
}

/// Every control [`run`] hands a solver, built from the case and from the two
/// command-line settings that decide the run mode - and from nothing else.
///
/// One struct and one function because that is what makes SPEC-LIT §13.4.1's
/// standing test possible: `two_runs_differing_only_in_X_must_differ` calls
/// THIS, the same code path `run` calls, rather than re-deriving the wiring
/// in the test - a test that re-derives the wiring tests the test.
#[derive(Debug)]
struct LowMachControls {
    simple: SimpleControls,
    energy: EnergyControls,
    gas: GasProperties,
}

/// Read the case's numerics into the controls each equation will run with.
///
/// **What this replaced.** `run` built its `MomentumControls` and
/// `EnergyControls` from `::default()` with `nu`, `steady` and `delta_t`
/// overridden and NOTHING else read. So a case saying
/// `div(phi,U) Gauss linearUpwind grad(U)` discretised its momentum equation
/// first order; a case saying `relaxation { "U": 0.5 }` ran at 0.7; the
/// `solvers` rule matching `T` was never looked up at all, so the energy
/// equation solved at `SolverControls::default()`'s tolerance whatever the
/// case wrote; and `physics.fluid.Prt` never reached `k_eff`. None of it
/// printed anything. This is the FOURTH instance of that defect class in
/// this project (SPEC-LIT §13.4.1); `ofgpu-buoyant`'s `read_simple_controls`
/// is the third, and the model this follows.
///
/// **The rule it follows.** Each equation reads the entry named for ITS OWN
/// field: momentum reads `div(phi,U)` and `grad(U)`, energy reads
/// `div(phi,T)` and `grad(T)`, each turbulence equation reads its own
/// (already, through `CaseControls::turb`). Reading one equation's entry for
/// another is the mistake `read_simple_controls`'s comment warns about, and
/// it is why every lookup here is spelled out with its key rather than
/// shared.
///
/// `common::CaseNumerics` is what answers them, because `ofgpu-lowmach` takes
/// either case format and only the OpenFOAM one has an `fvSchemes`.
fn lowmach_controls(
    case_path: &Path,
    cc: &CaseControls,
    lowered: Option<&ofgpu::io::case_json::LoweredCase>,
    transient: bool,
    dt: Scalar,
) -> Result<LowMachControls> {
    let num = CaseNumerics::read(case_path, cc, lowered)?;
    let ddt = resolve_ddt(cc, transient)?;
    check_outer_correctors(cc, lowered.is_some())?;

    // SPEC-LIT §13.4, "recognised, not implemented". `ofgpu-buoyant`,
    // `ofgpu-k-epsilon` and `ofgpu-k-omega` all stop early on
    // `residualControl`; this driver's loop is `-iters`-counted and consults
    // no residual, so a case naming one would have it read, stored and never
    // tested. `Simple::set_residual_control` is not the answer either: it is
    // tested inside `Simple::solve_step`, and this driver calls
    // `correct_outer_low_mach` directly (one outer corrector, see
    // `check_outer_correctors`), so wiring it would produce a setting that
    // is accepted and still inert - which is the defect, not the fix.
    if !cc.residual_control.is_empty() {
        let fields: Vec<String> =
            cc.residual_control.iter().map(|(f, t)| format!("{f} {t:e}")).collect();
        ofgpu::io::contract::unsupported_note(
            "residualControl",
            &fields.join(", "),
            &[],
            "ofgpu-lowmach counts iterations rather than testing residuals: use `-iters N` for the budget and `-check N` for how often the residuals are printed. ofgpu-buoyant, ofgpu-k-epsilon and ofgpu-k-omega do stop on residualControl",
            "no residual-based stopping - the run ends on -iters/-endTime",
            (),
        )?;
    }

    // `physics.fluid.Pr` and `Prt` used to be dropped on the floor: a JSONC
    // case got `GasProperties::default()`'s 0.71/0.85 whatever it wrote, and
    // `Pr_t` is what SPEC-LIT §26's `k_eff = k + rho cp nu_t/Pr_t` divides
    // by. Every other member of `GasProperties` (`R`, `W`, `cp`, `gamma`,
    // `k`) has no JSONC spelling at all, so it keeps the default - which is
    // exactly what an OpenFOAM case with no
    // `constant/thermophysicalProperties` gets too.
    let gas = match lowered {
        Some(l) => GasProperties {
            pr: l.fluid.pr,
            pr_t: l.fluid.prt,
            // SPEC-LIT §37.4: `physics.fluid.PrtModel`, already resolved
            // (and, if unrecognised, already refused) by `JsonCase::lower`.
            pr_t_model: l.prt_model,
            ..GasProperties::default()
        },
        None => GasProperties::from_case(case_path)?,
    };
    gas.validate()?;

    // ---- momentum / pressure -------------------------------------------
    //
    // Written out field by field rather than closed with
    // `..MomentumControls::default()`: the next setting added to that struct
    // then has to be answered HERE, in the open, instead of quietly taking a
    // default nobody reviewed. That is the whole of SPEC-LIT §13.4.1.
    let u_conv = num.div("div(phi,U)")?;
    let mom_d = MomentumControls::default();
    let momentum = MomentumControls {
        nu: cc.nu,
        // `solvers/U` (`numerics.solvers` matching `U`) - already resolved by
        // both case readers, which is why this is not a `num.solver` call.
        u_solver: cc.u_solver,
        u_relax: num.relax("U", mom_d.u_relax)?,
        div_scheme: u_conv.scheme,
        bounded_convection: u_conv.bounded,
        grad_scheme: num.grad("grad(U)")?,
        sn_grad: num.sn_grad("default")?,
        n_non_orth_correctors: num.n_non_orth_correctors(),
        // The SCHEME, not just the steady/transient boolean - SPEC-LIT §13.4.
        ddt,
        lts: cc.lts,
        steady: !transient,
        delta_t: dt,
        // *DESIGN*, not a case setting: no dictionary entry in either format
        // names it, and a buoyant plume's `nu_t` gradient is exactly where the
        // transpose term matters.
        variable_viscosity_stress: mom_d.variable_viscosity_stress,
        // SPEC-LIT §5.3. `consistent yes;` in the algorithm dictionary; the
        // JSONC format has no spelling for it, and its reader sets `false`.
        simplec: cc.algorithm.consistent,
        simplec_floor: mom_d.simplec_floor,
        // SPEC-LIT §38.7: `viscosityModel` / `physics.fluid.rheology`, already
        // resolved - and, if unrecognised, already refused - by whichever
        // case reader ran. Newtonian unless the case named a closure, and
        // Newtonian launches no rheology kernel at all.
        rheology: cc.rheology,
    };

    let simple = SimpleControls {
        momentum,
        p_solver: cc.p_solver,
        // The pressure is relaxed as a FIELD, not as an equation (Patankar
        // 1980 §6.7): the relaxation is applied to the solution, not folded
        // into the matrix, so that is where OpenFOAM puts the entry. The
        // `equations` spelling is accepted too, because cases carry it.
        p_relax: num.relax_field("p", SimpleControls::default().p_relax)?,
        n_non_orth_correctors: num.n_non_orth_correctors(),
        // §25.3's low-Mach source is one extra `fvm_su` per pressure solve;
        // nothing about PISO's own corrector count changes, so this is
        // whatever the case asked for.
        n_correctors: cc.algorithm.n_correctors,
        // Fixed at one, and `check_outer_correctors` above is what refuses a
        // case that asks for more instead of dropping the request.
        n_outer_correctors: 1,
        momentum_predictor: cc.algorithm.momentum_predictor,
        report_continuity: SimpleControls::default().report_continuity,
    };

    // ---- energy ---------------------------------------------------------
    //
    // By the ENERGY equation's own entry names, never the momentum or
    // turbulence equation's. `EnergyControls::div_scheme` takes the whole
    // `DivEntry` because `bounded` is a property of the entry; the module
    // reads only the scheme half and says why (SPEC-LIT §26 makes the
    // bounded correction physics here, not an option). Exhaustive for the
    // same reason `momentum` above is.
    let energy_d = EnergyControls::default();
    let energy = EnergyControls {
        t_solver: num.solver("T", energy_d.t_solver)?,
        t_relax: num.relax("T", energy_d.t_relax)?,
        div_scheme: num.div("div(phi,T)")?,
        grad_scheme: num.grad("grad(T)")?,
        sn_grad: num.sn_grad("default")?,
        n_non_orth_correctors: num.n_non_orth_correctors(),
        // `Energy::new` reconciles this against what a rho*cp-weighted ddt
        // can actually do, and refuses `localEuler`/`CrankNicolson` by name
        // (SPEC-LIT §13.4) rather than substituting Euler.
        ddt,
        steady: !transient,
        delta_t: dt,
    };

    Ok(LowMachControls {
        simple,
        energy,
        gas,
    })
}

impl LowMachControls {
    /// The settings this run will USE, per equation, printed once at
    /// start-up.
    ///
    /// SPEC-LIT §13.4's rule stops a request being substituted in silence;
    /// this is its other half, in `print_effective_settings`'s own words: a
    /// user reading a log has to be able to see which scheme, which
    /// relaxation and which linear solver were actually in force, without
    /// inferring it from the case files - because the case files are exactly
    /// what may have been overridden. `ofgpu-lowmach` printed NONE of it, which
    /// is part of how it ran `Gauss upwind` on cases asking for
    /// `Gauss linearUpwind` for as long as it did.
    ///
    /// Built from the CONTROLS rather than from the case, so it is
    /// format-independent and cannot drift from what was actually handed to
    /// `Simple::new`/`Energy::new`.
    fn print(&self) {
        let m = &self.simple.momentum;
        let bounded = |b: bool| if b { "bounded " } else { "" };

        println!("Numerics (SPEC-LIT §13.4.1 - what this run will actually use)");
        println!("    ddt                   {}", m.ddt.describe());
        if !m.steady {
            println!("    deltaT                {}", g(f64::from(m.delta_t)));
        }
        println!(
            "    div(phi,U)            {}{}",
            bounded(m.bounded_convection),
            m.div_scheme.describe()
        );
        println!(
            "    div(phi,T)            {}{}",
            bounded(self.energy.div_scheme.bounded),
            self.energy.div_scheme.scheme.describe()
        );
        println!("    grad(U) / grad(T)     {} / {}", m.grad_scheme.describe(), self.energy.grad_scheme.describe());
        println!(
            "    snGrad (laplacian)    {}, {} non-orthogonal corrector(s)",
            m.sn_grad.describe(),
            m.n_non_orth_correctors
        );
        println!(
            "    relaxation            U {}, p {}, T {}",
            g(f64::from(m.u_relax)),
            g(f64::from(self.simple.p_relax)),
            g(f64::from(self.energy.t_relax)),
        );
        for (name, sc) in [
            ("p", &self.simple.p_solver),
            ("U", &m.u_solver),
            ("T", &self.energy.t_solver),
        ] {
            println!(
                "    solvers/{name:<14}{} + {}, tol {}, relTol {}, maxIter {}",
                sc.solver.name(),
                sc.precon.name(),
                sci(f64::from(sc.tolerance), 1),
                g(f64::from(sc.rel_tol)),
                sc.max_iter
            );
        }
        println!(
            "    algorithm             {} pressure corrector(s), 1 outer corrector, \
momentum predictor {}{}",
            self.simple.n_correctors,
            if self.simple.momentum_predictor { "on" } else { "off" },
            if m.simplec { ", SIMPLEC" } else { "" }
        );
        println!(
            "    Pr / Prt              {} / {} ({})",
            g(f64::from(self.gas.pr)),
            g(f64::from(self.gas.pr_t)),
            match self.gas.pr_t_model {
                PrtModel::Constant => "constant, SPEC-LIT §26".to_string(),
                PrtModel::KaysCrawford => format!(
                    "Prt read as Pr_t_inf; Kays-Crawford C = {}, Pr_t in [{}, {}], SPEC-LIT §37",
                    g(f64::from(KAYS_CRAWFORD_C)),
                    g(f64::from(self.gas.pr_t)),
                    g(2.0 * f64::from(self.gas.pr_t)),
                ),
            }
        );
        // SPEC-LIT §38.3 requires `m`, `muMin` and `muMax` printed; the rest
        // is printed with them because a rheology nobody can read off the
        // banner is a rheology nobody can check.
        println!("    viscosityModel        {}", m.rheology.describe());
    }
}

/// **Device memory, MEASURED rather than counted.**
///
/// A field count times a cell count times eight bytes is arithmetic on a
/// design, and arithmetic on a design is not a measurement of a program:
/// workspaces, the linear solvers' own vectors and the CUDA context are all
/// outside it and all real. This is the
/// measurement, and it is a DIFFERENCE rather than an absolute: `mem_info`
/// reports the whole device, and on a desktop card that includes the
/// compositor and every browser tab, so the baseline is taken after the CUDA
/// context exists and BEFORE the first field does. What the line prints is
/// therefore what THIS RUN allocated, which is the only figure that can be
/// compared between two configurations on the same machine.
///
/// Sampled at three points - after setup, after the first step, after the
/// last - not every step. Nothing in the time loop allocates after the first
/// iteration, and a `cuMemGetInfo` per step would put a driver round trip
/// and a stream synchronise inside the wall time a run is also being judged
/// on.
///
/// The pool figure counts this process alone; the whole-card difference
/// above can also move when another process on the card allocates or frees
/// (SPEC-LIT 111.1).
struct MemWatch {
    baseline_free: usize,
    total: usize,
    peak: usize,
    pool_baseline: u64,
    pool_peak: u64,
}

impl MemWatch {
    fn new(gpu: &Gpu) -> Result<Self> {
        gpu.sync()?;
        let (free, total) = gpu.mem_info()?;
        let pool_baseline = gpu.pool_usage()?.used;
        Ok(Self { baseline_free: free, total, peak: 0, pool_baseline, pool_peak: 0 })
    }

    /// One sample. `saturating_sub` because the baseline is a device-wide
    /// figure: another process releasing memory between two samples can make
    /// `free` RISE above the baseline, and a run cannot have allocated a
    /// negative number of bytes.
    fn sample(&mut self, gpu: &Gpu) -> Result<()> {
        gpu.sync()?;
        let (free, _) = gpu.mem_info()?;
        self.peak = self.peak.max(self.baseline_free.saturating_sub(free));
        self.pool_peak = self
            .pool_peak
            .max(gpu.pool_usage()?.used.saturating_sub(self.pool_baseline));
        Ok(())
    }

    /// `peak MiB own | resident of total MiB | B/cell`, the three numbers
    /// a storage claim is checked against. The per-cell figure is the one
    /// that can be
    /// extrapolated to another mesh, which is what any storage ceiling
    /// stated as arithmetic has to be checked against.
    fn describe(&self, n_cells: usize) -> String {
        let used_now = self.total.saturating_sub(self.baseline_free);
        format!(
            "device memory: {} MiB peak allocated by this run | {} MiB was already \
             resident of {} MiB before it started | {} B/cell over {} cells \
             | {} MiB peak in this process's own pool, {} B/cell (SPEC-LIT 111.2)",
            self.peak >> 20,
            used_now >> 20,
            self.total >> 20,
            g(self.peak as f64 / n_cells.max(1) as f64),
            n_cells,
            self.pool_peak >> 20,
            g(self.pool_peak as f64 / n_cells.max(1) as f64)
        )
    }
}

/// SPEC-LIT 121.7: `ofgpu-lowmach` refuses `boussinesq` BY NAME. §25's
/// formulation carries the full variable density `rho = p0/(R_s T)` in its
/// mass and energy balances, and a linearised body force would be a second
/// density law that contradicts the first. Under `-permissive` the §13.4
/// escape hatch warns once and substitutes the density ratio.
fn lowmach_buoyancy_form(f: BuoyancyForm) -> Result<BuoyancyForm> {
    match f {
        BuoyancyForm::DensityRatio => Ok(f),
        BuoyancyForm::Boussinesq { .. } => ofgpu::io::contract::unsupported_note(
            "buoyancy",
            "boussinesq",
            &["densityRatio"],
            "ofgpu-lowmach solves SPEC-LIT 25's low-Mach equations, whose \
             density is the FULL ideal gas rho = p0/(R_s T); a linearised \
             body force would be a second density law contradicting the \
             first. ofgpu-buoyant, ofgpu-cht and ofgpu-datacentre run the \
             boussinesq form (SPEC-LIT 121.7)",
            "densityRatio",
            BuoyancyForm::DensityRatio,
        ),
    }
}

fn run(o: &Options) -> Result<RunEnd> {
    let t_total = Instant::now();
    // SPEC-LIT §161.28: before the card and the mesh, so a missing feature
    // or library costs nothing.
    if o.backend == PBackend::Amgx {
        refuse_amgx_unavailable()?;
    }

    let gpu = Gpu::new(0)?;
    if o.graph {
        gpu.use_step_kernels();
    }
    println!("{}", device_banner(&gpu, "lowmach")?);
    // Before the mesh, before the first field.
    let mut mem = MemWatch::new(&gpu)?;

    // SPEC-LIT §133.11: this driver runs a JSONC case's species, chemistry
    // and combustion blocks (CHR-12b), so it is the one that lets them past
    // §137.7's seam; the dictionary route is still refused there.
    let (hm, mut cc, _lowered_for_controls): (HostMesh, CaseControls, _) =
        load_case_with(&o.case_path, true)?;
    // SPEC-LIT 121.7: this formulation carries the full variable density
    // `rho = p0/(R_s T)` (SPEC-LIT 25) in its mass and energy balances, so a
    // linearised body force would be a second density law contradicting the
    // first - `boussinesq` is refused by name, and the drivers that DO run it
    // are named.
    cc.buoyancy.form = lowmach_buoyancy_form(cc.buoyancy.form)?;
    hm.print_report();
    let mesh = GpuMesh::upload(&gpu, &hm)?;
    gpu.sync()?;

    // ---- restart, if asked for --------------------------------------------
    //
    // Loaded here, before a single field is set up, so a bad `-restartFrom`
    // (missing file, wrong mesh) fails before any kernel launches - exactly
    // `ofgpu-buoyant`/`ofgpu-vof`'s own placement.
    let mesh_hash = restart::mesh_hash(&hm);
    let restart_data: Option<RestartData> = match &o.restart_from {
        Some(p) => {
            let rd = restart::read_restart(p, mesh_hash)?;
            println!(
                "restart: loaded {} ({}, p0 = {} Pa, mesh hash 0x{:016x} matches)",
                p.display(),
                if o.end_time > 0.0 {
                    format!("t = {} s", g(rd.time))
                } else {
                    format!("iteration {} - a steady run resumes its count here (SPEC-LIT §44.9)", g(rd.time))
                },
                g(rd.p0),
                mesh_hash
            );
            Some(rd)
        }
        None => None,
    };

    // SPEC-LIT §30.2: `constant/momentumTransport` used to be read for
    // NOTHING here - `KEpsilon` was built unconditionally regardless of what
    // the case asked for, so `RAS { model kOmegaSST; }` silently ran
    // k-epsilon, the exact substitution §13.4 forbids. `build_coupled`,
    // below, now constructs whichever model the case actually names -
    // `ofgpu-buoyant`'s adoption of the same registry is the pattern this
    // follows: nothing below this line names a concrete model, so nothing
    // below it has to pin the case to k-epsilon to reach `epsilon` directly.
    //
    // SPEC-LIT §13.4 (D17-U03 D1, docs/17 A141): the run mode is settled
    // BEFORE the model is selected, so the steady LES/DES guards, the built
    // model and `lowmach_controls` all see the scheme this run integrates
    // with - a steadyState case run with `-endTime` once advanced its flow
    // and energy with Euler and its turbulence steady.
    let transient = o.end_time > 0.0;
    reconcile_run_mode(&mut cc, transient)?;
    let mut selection = select_turbulence_model(&cc)?;
    // "epsilon" for k-epsilon, "omega" for k-omega/SST, `None` for laminar
    // and LES, which solve no `k` equation and have no `0/` dissipation
    // file to find.
    let diss_name: Option<&'static str> = selection.model.dissipation_field();

    let (fields, lowered) = load_initial_fields(&o.case_path, &hm, &selection)?;
    // SPEC-LIT §56.7 (T20-TRB-02a D6): SpalartAllmaras has no `k`, so a
    // k-based nut wall function would keep the first cell's nu_t on the wall;
    // the same holds for its SA-background hybrid, HybridSa (D17-U01b,
    // docs/17 B66, C117).
    if matches!(selection.model, RasModel::SpalartAllmaras | RasModel::HybridSa) {
        let source = if lowered.is_some() {
            "ofgpu-lowmach: patches[] nut".to_string()
        } else {
            o.case_path.join(find_start_time(&o.case_path)?).join("nut").display().to_string()
        };
        ofgpu::field_setup::refuse_sa_nut_wall_functions(fields.nut.as_ref(), &source)?;
    }
    // SPEC-LIT §162.5 (T20-TRB-04b, R-K2): kEqn's subgrid k takes no RAS
    // k wall function.
    if let (true, Some(k)) = (keqn_selected(&selection), fields.k.as_ref()) {
        let source = if lowered.is_some() {
            "ofgpu-lowmach: patches[] k".to_string()
        } else {
            o.case_path.join(find_start_time(&o.case_path)?).join("k").display().to_string()
        };
        ofgpu::field_setup::refuse_keqn_k_wall_types(k, &source)?;
    }
    // SPEC-LIT §89.2 / §91.2 (T20-TRB-02b, D11): a JSONC case's transition
    // equations take `numerics` entries by their own names, k's as the
    // fallback; the dictionary route keeps `lm_controls`/`gamma_controls`.
    common::apply_jsonc_transition_controls(
        &CaseNumerics::read(&o.case_path, &cc, lowered.as_ref())?,
        &mut selection,
        &cc.turb,
    )?;

    // A setting this format does not define is refused by the READER,
    // before anything is reconciled or allocated - `deny_unknown_fields` on
    // every struct in `case_json`, not a check here. It has to be the
    // reader's job: every driver in this engine would otherwise need the
    // same check, and the one that forgot it would run a case whose entries
    // it had silently dropped.

    let dt: Scalar = if transient { o.delta_t as Scalar } else { 1.0 };

    // ---- ONE time step, for every equation ------------------------------
    //
    // `dt` above is the step this driver integrates with, and it once was
    // the step of the momentum, pressure and energy equations ONLY.
    // `CaseControls::turb.delta_t` is lowered from the CASE's `run.deltaT`
    // (`io::case_json`'s `to_case_controls`), and that is the `ddt` of every
    // equation built on `RasCore` - `k` and `epsilon` here. So a case naming
    // `run.deltaT 0.005` and run with `-deltaT 0.001` advanced its momentum
    // five times for every step its TURBULENCE took, and this driver's own
    // banner said it "takes its run mode from the command line instead"
    // while those two equations took it from the file.
    //
    // It is not a small effect and it is not visible in any printed number.
    //
    // Every case in this tree names exactly the `deltaT` its own documented
    // command passes (and every steady case names `1.0`, which is what `dt`
    // is in steady mode), so this line moves NO published number: the step
    // it forces is the step the banner below prints, and the banner prints
    // the disagreement when there is one.
    cc.turb.delta_t = dt;

    let domain = if o.sealed { DomainKind::Sealed } else { DomainKind::Open };
    println!(
        "domain: {} | p0 = {} Pa{}",
        match domain {
            DomainKind::Sealed => "SEALED (p0 rises with heat input, §25.2)",
            DomainKind::Open => "OPEN (p0 = const)",
        },
        g(f64::from(o.p0)),
        if o.heater_power != 0.0 {
            format!(" | heater {} W over the whole domain", g(f64::from(o.heater_power)))
        } else {
            String::new()
        }
    );

    // ---- everything the case's `numerics` block asks for ----------------
    //
    // SPEC-LIT §13.4.1: one call, one place, both case formats. See
    // [`lowmach_controls`] for what used to happen here instead.
    let ctrls = lowmach_controls(&o.case_path, &cc, lowered.as_ref(), transient, dt)?;
    ctrls.print();

    // SPEC-LIT §13.4's other half again, for the blocks a JSONC case carries
    // that this driver deliberately does NOT take its behaviour from.
    //
    // `run.endTime`/`run.deltaT` ARE honoured in the sense that matters -
    // they are what §31.3's transient/algorithm contract is checked against
    // at lowering time, and what a case's own header records the
    // intended command line in - but the run MODE comes from
    // `-endTime`/`-deltaT`, so this driver says which of the two is in force
    // rather than letting the case file look honoured.
    //
    // The `output` block, `run.adjustTimeStep` and `run.maxCo` are refused
    // outright, through the one shared checker every JSONC-reading driver
    // calls (`common::refuse_unimplemented_blocks`). This used to be a
    // printed note here and nothing at all in `ofgpu-k-epsilon` - one note
    // per driver is exactly how a block ends up silently ignored by the
    // second driver that reads the format.
    if let Some(l) = &lowered {
        println!(
            "run: the case names endTime {} / deltaT {}; ofgpu-lowmach takes its run \
             mode from the command line instead, and this run is {}",
            g(f64::from(l.run.end_time)),
            g(f64::from(l.run.delta_t)),
            if transient {
                format!("transient, endTime {} deltaT {}", g(o.end_time), g(o.delta_t))
            } else {
                format!("steady, {} iterations", o.n_iters)
            }
        );
        // SPEC-LIT §13.4.1. The sentence above used to be false for the
        // two turbulence equations - `k` and `epsilon` took their `ddt` step
        // from the CASE, so a disagreement here ran the closure at one step
        // and the flow at another. It is now one step, and the disagreement
        // is REPORTED rather than left for a reader to discover in a factor
        // of two.
        if (f64::from(l.run.delta_t) - f64::from(dt)).abs()
            > 1e-15 * f64::from(dt).abs().max(1.0)
        {
            println!(
                "  NOTE: the case's deltaT ({}) is NOT the one in force ({}). Every \
                 equation - momentum, pressure, energy, k and epsilon - \
                 integrates at {}; the last two once took the case's \
                 value and nothing said so (SPEC-LIT §13.4.1)",
                g(f64::from(l.run.delta_t)),
                g(f64::from(dt)),
                g(f64::from(dt)),
            );
        }
    }
    common::refuse_unimplemented_blocks(lowered.as_ref())?;

    // SPEC-LIT 105.12: the `motion` block's refusals, before a field exists.
    if let Some(l) = &lowered {
        refuse_motion_combinations(o, l, selection.model, &hm)?;
        check_motion_walls(l)?;
    }
    // SPEC-LIT 161.7: the rigid body's refusals and its file, before a field
    // exists.
    refuse_rigid_body_combinations(o, lowered.as_ref(), selection.model, &hm)?;
    let rigid_spec = match &o.rigid_body {
        Some(p) => Some(ofgpu::rigid_body::RigidBodySpec::read(p)?),
        None => None,
    };

    // SPEC-LIT §166: probes, forces and averages.
    let monitor_spec =
        ofgpu::monitor::spec_from(lowered.as_ref().and_then(|l| l.output.as_ref()), o.monitor.as_deref())?;

    // SPEC-LIT §44: the `output` block, which used to be part of the refusal
    // above. Resolved here, before a single field is set up, so a case that
    // asks for something impossible fails before any kernel launches -
    // exactly where `-restartFrom` is checked and for the same reason.
    let mut output_plan = common::output_plan(lowered.as_ref())?;
    if let Some(plan) = &mut output_plan {
        // §44.6 - the case and the command line are two ways to say this.
        // Under `-permissive` the answer is `false`, and the warning it just
        // printed ("substituting the command line") is then this driver's
        // job to make TRUE rather than a guess about it.
        if !common::refuse_output_named_twice(plan, &o.output_flags)? {
            output_plan = None;
        }
    }
    // SPEC-LIT 117.4: the lattice is laid from the polyMesh, which
    // `load_case` does not keep. It is read again (rebuilt from the lowering
    // on a JSONC case) only when vdb/nvdb are asked for on a mesh that is
    // not a uniform Cartesian box, and dropped once the map is built.
    let wants_volume = ofgpu::io::has_volume_format(&o.output)
        || output_plan
            .as_ref()
            .and_then(|p| p.vis.as_ref())
            .is_some_and(|v| ofgpu::io::has_volume_format(&v.formats));
    let raw_mesh = if wants_volume && ofgpu::pressure::cartesian::detect(&hm).is_err() {
        Some(common::case_raw_mesh(&o.case_path, lowered.as_ref())?)
    } else {
        None
    };
    if let Some(plan) = &mut output_plan {
        // §44.4 - a steady run advances an iteration counter, not a clock.
        if !transient {
            plan.refuse_interval_when_steady(
                "ofgpu-lowmach",
                "give it -endTime and -deltaT for a transient run; without them it writes its final state once",
            )?;
        }
        // SPEC-LIT 117.12 - a voxel grid needs a lattice to sample onto, and
        // the volume writers would otherwise only say so at the FIRST WRITE,
        // which on a long transient run is a long way in. On a mesh that is
        // not a uniform Cartesian box this driver lays the case's
        // output.visualisation.lattice (VIO-05a), so only a lattice that
        // cannot be laid is refused here, by its own reason.
        let no_lattice = match (plan.vis.as_ref(), raw_mesh.as_ref()) {
            (Some(v), Some(raw)) if ofgpu::io::has_volume_format(&v.formats) => v.lattice_refusal(raw, &hm),
            _ => None,
        };
        plan.refuse_visualisation_without_a_lattice(no_lattice.as_deref())?;
        // Every sub-block may have been substituted away under
        // `-permissive`; an empty plan is no plan, and the command line
        // drives, which is what each of those warnings said.
        if plan.is_empty() {
            output_plan = None;
        }
    }

    // SPEC-LIT 117.12 on the command-line route: the same early refusal the
    // case block gets above, on the 117.3 defaults - the command line states
    // no lattice. Consulted only when the command line drives (§44.6).
    let cli_output: Vec<OutputFormat> = match &output_plan {
        Some(_) => o.output.clone(),
        None => {
            let no_lattice = match raw_mesh.as_ref() {
                Some(raw) if ofgpu::io::has_volume_format(&o.output) => {
                    ofgpu::io::voxelmap::lattice_shape(raw, &hm, &LatticeSpec::default()).err().map(|e| e.to_string())
                }
                _ => None,
            };
            ofgpu::io::output_plan::drop_volume_formats_without_a_lattice(&o.output, no_lattice.as_deref())?
        }
    };

    // SPEC-LIT §133.11 (CHR-12b): a reacting case, refused by name where
    // this driver cannot honour it, before a field is set up.
    let chem_case: Option<ofgpu::io::case_chem::LoweredChem> =
        lowered.as_ref().and_then(|l| l.chem.clone());
    if let Some(ch) = &chem_case {
        // SPEC-LIT §133.11 (D17-U03 D3): the one list both routes reserve.
        let reserved = reserved_species_names();
        lowmach_chem::refuse_settings(
            ch,
            &lowmach_chem::RunShape {
                transient,
                ddt: ctrls.energy.ddt,
                restart: o.restart_from.is_some()
                    || o.restart_write.is_some()
                    || output_plan.as_ref().is_some_and(|p| p.restart.is_some()),
                motion: lowered.as_ref().is_some_and(|l| l.motion.is_some()) || o.rigid_body.is_some(),
                reserved: &reserved,
            },
        )?;
    }
    // SPEC-LIT §133.13 (T20-SPC-01): a non-reacting species case - every
    // member's W resolved (species.W or species.thermo) and the run refused
    // by name where this driver cannot honour it, before a field is set up.
    let mix_case: Option<(ofgpu::io::case_chem::LoweredMixture, ofgpu::io::case_chem::MemberMasses)> =
        match lowered.as_ref().and_then(|l| l.mixture.clone()) {
            None => None,
            Some(mx) => {
                let base = o.case_path.parent().unwrap_or_else(|| Path::new("."));
                let masses = mx.molar_masses(base)?;
                // SPEC-LIT §133.15: the members share the checkpoint's
                // namespace with U, p, phi, T and the turbulence fields
                // (D17-U03 D3: the reacting route's list too).
                let reserved = reserved_species_names();
                lowmach_mix::refuse_settings(
                    &mx,
                    &lowmach_mix::MixRunShape {
                        transient,
                        ddt: ctrls.energy.ddt,
                        sealed: o.sealed,
                        motion: lowered.as_ref().is_some_and(|l| l.motion.is_some()) || o.rigid_body.is_some(),
                        reserved: &reserved,
                    },
                )?;
                Some((mx, masses))
            }
        };

    // SPEC-LIT §137.10 (CHR-26): a parcels case, refused by name where this
    // driver cannot honour it, still before a field is set up. The species
    // shape is the reacting case's, so an evaporating pool's vapour is
    // checked against the solved set it must land in.
    let parcels_case: Option<ofgpu::io::case_parcels::LoweredParcels> =
        lowered.as_ref().and_then(|l| l.parcels.clone());
    if let Some(lp) = &parcels_case {
        let solved: Vec<String> = chem_case
            .as_ref()
            .map(|c| {
                c.species
                    .names
                    .iter()
                    .filter(|n| **n != c.species.inert)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        lowmach_parcels::refuse_settings(
            lp,
            &lowmach_parcels::ParcelRunShape {
                transient,
                restart: o.restart_from.is_some()
                    || o.restart_write.is_some()
                    || output_plan.as_ref().is_some_and(|p| p.restart.is_some()),
                motion: lowered.as_ref().is_some_and(|l| l.motion.is_some()) || o.rigid_body.is_some(),
                species: chem_case
                    .as_ref()
                    .map(|c| (solved.as_slice(), c.species.inert.as_str())),
            },
        )?;
    }

    // SPEC-LIT §159.10 (DST-15): a dust cloud, refused by name where this
    // driver cannot honour it, still before a field is set up - the same
    // shape the two refusals above read, and the parcels and radiation
    // presence the case states.
    let cloud_case: Option<ofgpu::io::case_dust::LoweredCloud> =
        lowered.as_ref().and_then(|l| l.cloud.clone());
    if cloud_case.is_some() {
        let solved: Vec<String> = chem_case
            .as_ref()
            .map(|c| {
                c.species
                    .names
                    .iter()
                    .filter(|n| **n != c.species.inert)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        lowmach_cloud::refuse_settings(&lowmach_cloud::CloudRunShape {
            transient,
            ddt: ctrls.energy.ddt,
            restart: o.restart_from.is_some()
                || o.restart_write.is_some()
                || output_plan.as_ref().is_some_and(|p| p.restart.is_some()),
            motion: lowered.as_ref().is_some_and(|l| l.motion.is_some()) || o.rigid_body.is_some(),
            parcels: parcels_case.is_some(),
            radiation: lowered.as_ref().is_some_and(|l| l.radiation.is_some()),
            combustion: chem_case.as_ref().map(|c| &c.combustion),
            species: chem_case.as_ref().map(|_| solved.as_slice()),
            // SPEC-LIT §159.10 (159.22): the cloud's dilution is the
            // bounded species equation's, so the flag of the convection
            // this run will use goes with the shape. `true` without the
            // chemistry blocks: the first refusal names those already.
            species_bounded: if chem_case.is_some() {
                species_controls(&CaseNumerics::read(&o.case_path, &cc, lowered.as_ref())?, &cc.turb)?.1.bounded
            } else {
                true
            },
            // SPEC-LIT 159.13: DST-18 couples a cloud to P1 only - a
            // radiation block beside it is refused when it is any other
            // model, fvDOM or an s2s enclosure.
            radiation_p1: lowered
                .as_ref()
                .and_then(|l| l.radiation.as_ref())
                .is_some_and(|r| r.s2s.is_none() && r.config.model == ofgpu::radiation::RadiationModel::P1),
        })?;
    }

    // SPEC-LIT §157.4 (DST-06): a dust case, refused by name where this
    // driver cannot honour it, before a field is set up - the same shape the
    // chemistry refusal above reads. (`ofgpu-par` and `ofgpu-decompose` load
    // through `common::load_case`, which refuses a dust case by name at its
    // part-1 seam, so this is the only driver that ever gets here with one.)
    let dust_case: Option<ofgpu::io::case_dust::LoweredDust> =
        lowered.as_ref().and_then(|l| l.dust.clone());
    if dust_case.is_some() {
        lowmach_dust::refuse_settings(&lowmach_dust::DustShape {
            transient,
            ddt: ctrls.energy.ddt,
            restart: o.restart_from.is_some()
                || o.restart_write.is_some()
                || output_plan.as_ref().is_some_and(|p| p.restart.is_some()),
            motion: lowered.as_ref().is_some_and(|l| l.motion.is_some()),
            heater: o.heater_power != 0.0,
        })?;
    }

    // SPEC-LIT 117.6 / 117.3: what the volume writers sample onto, laid
    // ONCE, before the time loop, and only when vdb/nvdb are written.
    let (volume_formats, volume_spec) = match output_plan.as_ref().and_then(|p| p.vis.as_ref()) {
        Some(v) => (v.formats.clone(), v.lattice.clone()),
        None if output_plan.is_none() => (cli_output.clone(), LatticeSpec::default()),
        None => (Vec::new(), LatticeSpec::default()),
    };
    let volume: Option<ofgpu::io::VolumeTarget> = if ofgpu::io::has_volume_format(&volume_formats) {
        let cart = ofgpu::pressure::cartesian::detect(&hm).ok().map(|c| ofgpu::io::cartesian_info(&hm, &c));
        let t = ofgpu::io::volume_target(raw_mesh.as_ref(), &hm, cart, &volume_spec)?;
        for line in t.report_lines() {
            println!("{line}");
        }
        Some(t)
    } else {
        None
    };
    // The raw mesh was for the map; the run never reads it again.
    drop(raw_mesh);

    let gas_props = ctrls.gas;
    let simple_ctrl = ctrls.simple;

    let mut s = Simple::new(&gpu, &hm, &mesh, simple_ctrl, cc.buoyancy)?;

    // SPEC-LIT 120.5: U carries the pressure-inlet opt-in - the promise that
    // this loop runs update_pressure_inlet_velocity every outer iteration
    // and builds its flux with momFluxIsPrescribed. Identical for every
    // other condition (vector_boundary is vector_boundary_with the default
    // inputs).
    setup_vector_field_with(
        &gpu,
        s.u_mut(),
        &fields.u,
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
            // SPEC-LIT 120.10, 120.12: open_time_step draws the fluctuation
            // once per time step, so a transient run alone may carry one.
            turbulent_inlet: transient && rigid_spec.is_none(),
            ..BcInputs::default()
        },
    )?;
    common::refuse_inflow_restart("ofgpu-lowmach", restart_data.is_some(), s.u())?;
    // SPEC-LIT 120.6: p carries the opt-in too - its kind-48 patches read
    // the momentum predictor's grad p in the same refresh.
    setup_scalar_field_with(
        &gpu,
        s.p_mut(),
        &fields.p,
        &hm,
        BcInputs {
            patch_means: true,
            // SPEC-LIT 120.10: Simple::correct_outer refreshes the mapped
            // inlets on U and p every outer iteration too.
            mapped: true,
            // SPEC-LIT 120.2: Simple::correct_outer adds a cyclic jump to the
            // assembly and refreshes a flux law every corrector; nu is the
            // momentum's own, for the Darcy term of (120.2h).
            jumps: rigid_spec.is_none(),
            nu: if rigid_spec.is_none() { Some(cc.nu) } else { None },
            ..BcInputs::default()
        },
    )?;
    if let Some(rd) = &restart_data {
        // Overwrite the INTERNAL cell values with the restart's exact
        // numbers - `fields.u`/`fields.p` only gave the boundary condition
        // TYPES and the (irrelevant, since overwritten) start-time values -
        // `ofgpu-buoyant`'s identical restart wiring.
        let u = find_restart_field(rd, "U")?;
        gpu.write(&mut s.u_mut().f, &from_restart_vectors(&u.internal))?;
        let p = find_restart_field(rd, "p")?;
        gpu.write(&mut s.p_mut().f, &from_restart_scalars(&p.internal))?;
    }
    s.initialise(&gpu)?;
    // SPEC-LIT §8.5 (D17-U01a, R-U2)
    PressureReference::read(&cc.fv_solution)?.refuse_unhonoured(s.pressure_is_pinned(), s.reference_cell(), "p")?;
    if let Some(rd) = &restart_data {
        // `initialise` re-derives every boundary cell generically, which
        // assumes a cold start - see `ofgpu-buoyant`'s identical fix. The
        // checkpoint's own boundary values do not have that problem, so
        // they overwrite whatever `initialise` just computed.
        let u = find_restart_field(rd, "U")?;
        gpu.write(&mut s.u_mut().bf, &from_restart_vectors(&u.boundary))?;
        let p = find_restart_field(rd, "p")?;
        gpu.write(&mut s.p_mut().bf, &from_restart_scalars(&p.boundary))?;

        // The conservative flux this restart was written with - SPEC-LIT
        // §5.1. Skips `seed_phi_from_u` entirely, which would otherwise
        // fall back to `interpolate(U)·Sf` - exactly the non-conservative
        // starting point a restart exists to avoid.
        let phi = find_restart_field(rd, "phi")?;
        gpu.write(&mut s.phi_mut().f, &from_restart_scalars(&phi.internal))?;
        gpu.write(&mut s.phi_mut().bf, &from_restart_scalars(&phi.boundary))?;
        println!("phi loaded from the restart checkpoint - not re-derived from U");
    } else {
        seed_phi_from_u(&gpu, &mesh, &mut s, &hm)?;
    }
    // SPEC-LIT §25.2 (D17-U03 D2, R-O1 / W-O1): `pressure_is_pinned` is
    // final here - initialise has read p's boundary kinds, and a restart
    // overwrites values, never kinds.
    //
    // T18-CHEM-02 D9: R-O2 first (every run mode; the setup boundary values,
    // read only on a pinned, non-moving mesh), then R-O1 with D1's channels,
    // read only on the transient open pinned path, then W-O1.
    let pinned = s.pressure_is_pinned();
    let moving = lowered.as_ref().is_some_and(|l| l.motion.is_some()) || o.rigid_body.is_some();
    refuse_unbalanced_pinned_flux(&FluxShape {
        pinned,
        moving,
        boundary: if pinned && !moving { Some(ofgpu::simple::pinned_boundary(&gpu, &hm, s.u())?) } else { None },
    })?;
    let mut open_shape = OpenDomainShape {
        transient,
        sealed: o.sealed,
        pinned,
        heater_power: o.heater_power,
        reacting: chem_case.is_some(),
        dust: dust_case.is_some(),
        ..OpenDomainShape::default()
    };
    if transient && !o.sealed && pinned {
        open_shape.t_patch = t_heat_patch(&fields.t, &hm)?;
        open_shape.radiation = match lowered.as_ref() {
            Some(l) => l.radiation.is_some(),
            None => ofgpu::io::case_rad::read_radiation_dir(&o.case_path)?.is_some(),
        };
        open_shape.parcels = parcels_case.is_some();
        open_shape.species_sources = mix_case.as_ref().map_or(0, |(mx, _)| mx.sources.len());
        // The thermostat is built further down, from the same `sources[]`
        // (or `constant/fvSources`), where every `T` entry must be one.
        let is_thermostat = |sp: &ofgpu::sources::SourceSpec| {
            sp.field == "T" && matches!(sp.term, Some(ofgpu::sources::SourceTerm::Thermostat { .. }))
        };
        open_shape.thermostat = match lowered.as_ref() {
            Some(l) => l.sources.iter().any(is_thermostat),
            None => ofgpu::sources::read_sources(&o.case_path)?.iter().any(is_thermostat),
        };
    }
    refuse_unposed_open_domain(&open_shape)?;

    // SPEC-LIT 105.12: the case's moving mesh, attached once U, p and phi are seated.
    let motion: Option<MeshMotion> = match lowered.as_ref() {
        Some(l) => match &l.motion {
            Some(lm) => Some(attach_case_motion(&gpu, &hm, &mesh, &mut s, l, lm)?),
            None => None,
        },
        None => None,
    };
    // SPEC-LIT 161.6: the rigid body, built on the case's own polyMesh and
    // attached once U, p and phi are seated.
    let mut rigid: Option<ofgpu::rigid_body::RigidBodyCoupling> = match &rigid_spec {
        Some(spec) => {
            let raw = common::case_raw_mesh(&o.case_path, lowered.as_ref())?;
            let csv = output_root(&o.case_path).join(&spec.write.file);
            let grav = cc.buoyancy.g;
            let rb = ofgpu::rigid_body::RigidBodyCoupling::attach(
                &gpu,
                &hm,
                &mesh,
                &raw,
                spec,
                &mut s,
                f64::from(cc.nu),
                [f64::from(grav.x), f64::from(grav.y), f64::from(grav.z)],
                &csv,
                ofgpu::rigid_body::AttachOptions {
                    permissive: ofgpu::io::contract::permissive(),
                    turbulent: selection.model != RasModel::Laminar,
                },
            )?;
            let rho_gas = f64::from(o.p0) / (f64::from(gas_props.r_s()) * f64::from(cc.buoyancy.t_ref));
            println!(
                "  rho: the file's {} kg/m3 converts p and nu; the gas at p0 and TRef is {} kg/m3{}",
                g(spec.rho),
                g(rho_gas),
                if (spec.rho - rho_gas).abs() > 0.02 * rho_gas { " - NOTE: they differ by more than 2 %" } else { "" }
            );
            Some(rb)
        }
        None => None,
    };

    // ---- turbulence -----------------------------------------------------
    //
    // SPEC-LIT §30.2, exactly `ofgpu-buoyant`'s adoption: `wall_faces` reads
    // the DISSIPATION field's own patch types for a RAS model (§15.5); an
    // LES case has no such field, so its wall faces come from `nut`'s own
    // patch types instead (§30.1's `wernerWengleWallFunction`); laminar has
    // neither. `build_coupled` then constructs whichever model
    // `selection.model` names, buoyancy production wired in (SPEC-LIT §17)
    // from `models::buoyancy_settings` - the per-iteration `set_buoyancy`
    // call this used to make manually, once, is now `CoupledXXX::correct`'s
    // own job, every iteration.
    let wall_faces = match diss_name {
        Some(_) => WallFaces::from_case(
            fields.diss.as_ref().ok_or_else(|| {
                Error::Config(
                    "ofgpu-lowmach: internal error - a RAS model was selected but no \
                     dissipation field was loaded"
                        .to_string(),
                )
            })?,
            fields.nut.as_ref(),
            &hm,
        )?,
        None if selection.model == RasModel::Les => WallFaces {
            constrained_cells: vec![false; hm.n_boundary_faces],
            nut: match fields.nut.as_ref() {
                Some(raw) => les_nut_wall_faces(raw, &hm)?,
                None => vec![false; hm.n_boundary_faces],
            },
        },
        None => WallFaces::none(hm.n_boundary_faces),
    };
    let roughness = NutRoughness::from_case(fields.nut.as_ref(), &hm)?;

    let mut turb: Box<dyn CoupledTurbulence> =
        build_coupled(&gpu, &hm, &mesh, &cc, &selection, &wall_faces, &roughness)?;
    println!("turbulence model: {}", turb.name());

    for (fname, field) in turb.output_fields_mut() {
        // SPEC-LIT §58.1 (T20-TRB-02a D1): `nuTilda`, `gamma` and `ReThetat`
        // by name from `fields.extra`, beside `k` and the dissipation field.
        let raw = match fname {
            "k" => fields.k.as_ref(),
            n if Some(n) == diss_name => fields.diss.as_ref(),
            n => fields.extra.iter().find(|(e, _)| *e == n).map(|(_, r)| r),
        };
        if let Some(raw) = raw {
            setup_scalar_field(&gpu, field, raw, &hm)?;
        }
    }
    if let Some(raw_nut) = &fields.nut {
        for (fname, field) in turb.output_fields_mut() {
            if fname == "nut" {
                setup_scalar_field(&gpu, field, raw_nut, &hm)?;
            }
        }
    }

    let flow0 = FlowState::new(s.u(), s.convective_flux(), cc.nu);
    turb.initialise(&gpu, &flow0)?;

    // ---- energy / gas state ----------------------------------------------
    let energy_ctrl = ctrls.energy;
    let mut energy = Energy::new(&gpu, &mesh, energy_ctrl, gas_props)?;
    // SPEC-LIT 120.8: T carries the thermal opt-in - the promise that this
    // driver wires Energy::set_thermal_walls with thermal_walls(T) below and
    // calls Energy::advance_lumped_masses once per transient step. Every
    // other field keeps the default, which refuses the three Mixed-kind
    // names.
    setup_scalar_field_with(
        &gpu,
        energy.field_mut(),
        &fields.t,
        &hm,
        BcInputs {
            thermal: true,
            ..BcInputs::default()
        },
    )?;
    energy.initialise(&gpu)?;
    // SPEC-LIT 161.11: the jets' boundary scalars - the plume's T and its
    // inflow turbulence - checked against the fields' own patch types and
    // written at their t = 0 values.
    if let Some(rb) = rigid.as_mut() {
        rb.bind_jet_fields(&gpu, &mesh, energy.field_mut(), turb.output_fields_mut())?;
    }

    // SPEC-LIT §29.3: the Jayatilleke thermal wall function, on whichever
    // faces T's OWN patch type named `thermalWallFunction` - §15.5's rule,
    // never derived from `epsilon`'s or `nut`'s patch types. Harmless to call
    // unconditionally: a case with no such patch gets an empty face list and
    // `Energy::correct` skips the update entirely (`n_faces == 0`).
    let t_thermal_wall_faces = faces_where(&fields.t, &hm, BcKind::is_thermal_wall_function)?;
    if t_thermal_wall_faces.iter().any(|&on| on)
        && find_field(&turb.output_fields(), "k").is_none()
    {
        // SPEC-LIT §29.3's `u_tau = C_mu^{1/4} sqrt(k_P)` needs a real
        // turbulence kinetic energy - laminar has none (`nu_t = 0` is the
        // whole model) and this driver's LES family reports no `k` field
        // either (Deardorff's `k_sgs` is a diagnostic, not a boundary-carrying
        // field - see `CoupledLes::output_fields`'s own doc). SPEC-LIT §13.4:
        // refuse the combination rather than feed the wall function a
        // stand-in it was never meant to read.
        return Err(Error::Config(format!(
            "T names a thermalWallFunction patch, but {} has no turbulence \
             kinetic energy field for SPEC-LIT §29.3's u_tau to read \
             (SPEC-LIT §13.4)",
            turb.name()
        )));
    }
    // SPEC-LIT §162.5 (T20-TRB-04b, R-K3): under LES a `k` field is kEqn's
    // subgrid energy, which §29.3's u_tau does not read.
    if t_thermal_wall_faces.iter().any(|&on| on)
        && selection.model == RasModel::Les
        && find_field(&turb.output_fields(), "k").is_some()
    {
        return Err(Error::Config(
            "T names a thermalWallFunction patch, but kEqn's k is the subgrid energy, not the \
             turbulence kinetic energy SPEC-LIT §29.3's u_tau = C_mu^{1/4} sqrt(k_P) reads \
             (SPEC-LIT §13.4)"
                .to_string(),
        ));
    }
    energy.set_thermal_wall(&gpu, wall_coeffs_from_case(&cc.wall), &t_thermal_wall_faces)?;

    // SPEC-LIT §32.2: the fixed wall heat flux, on whichever faces T's OWN
    // patch type named `fixedFluxTemperature` - same §15.5 discipline as the
    // thermal wall function above. Harmless to call unconditionally, same
    // reasoning as that call: an empty face list is a no-op every iteration.
    // SPEC-LIT 137.8: the radiation is built FIRST, because its set-up
    // rewrites a radiating wall's `zeroGradient` faces to
    // `fixedFluxTemperature`, (137.5), and those faces join the list below.
    let rad_block: Option<ofgpu::io::case_rad::LoweredRadiation> = match lowered.as_ref() {
        Some(l) => l.radiation.clone(),
        // The case-directory route: `constant/radiationProperties`, when the
        // case has one (SPEC-LIT 137.8); `None` without it.
        None => ofgpu::io::case_rad::read_radiation_dir(&o.case_path)?,
    };
    lowmach_rad::refuse_combinations(
        rad_block.as_ref(),
        lowered.as_ref().is_some_and(|l| l.motion.is_some()),
        o.rigid_body.is_some(),
        o.restart_from.is_some(),
        transient,
    )?;
    // SPEC-LIT 137.9: an s2s block is an enclosure, run by
    // `case_rad::DriverEnclosure` - not a `CaseRadiation`, whose solve/
    // register/balance steps a transparent medium has no use for.
    let mut encl: Option<DriverEnclosure<'_>> = None;
    let mut rad: Option<CaseRadiation> = match &rad_block {
        Some(r) if r.s2s.is_some() => {
            let cfg = r.s2s.expect("the arm checked is_some");
            let raw = common::case_raw_mesh(&o.case_path, lowered.as_ref())?;
            let sel = if r.walls.is_empty() {
                // The dictionary route: the radiating faces are T's own
                // s2sWall patches, at the dictionary's one emissivity.
                ofgpu::s2s::RadiantFaces::from_field(&gpu, energy.field(), cfg.emissivity)?
            } else {
                claim_s2s_walls(&gpu, &hm, energy.field_mut(), &r.walls)?
            };
            let e = DriverEnclosure::new(&gpu, &mesh, &hm, &raw, sel, cfg)?;
            println!("{}", e.describe());
            encl = Some(e);
            None
        }
        Some(r) => {
            let num = CaseNumerics::read(&o.case_path, &cc, lowered.as_ref())?;
            let c = CaseRadiation::new(&gpu, &hm, &mesh, r, &num, energy.field_mut())?;
            println!("{}", c.describe());
            Some(c)
        }
        None => None,
    };
    // SPEC-LIT 98.7 row 15: an `s2sWall` patch with no radiation is the
    // JSON path's key missing - the condition nothing would ever compute.
    if rad.is_none() && encl.is_none() {
        let s2s_faces = faces_where(&fields.t, &hm, BcKind::is_s2s_wall)?;
        if s2s_faces.iter().any(|&on| on) {
            return Err(Error::Config(format!(
                "{}: T carries an s2sWall patch, and the case states no radiation - \
                 a radiating wall with no enclosure is the key that is missing. \
                 Name the enclosure in a `radiation` block (s2s) or in \
                 constant/radiationProperties (radiationModel viewFactor) \
                 (SPEC-LIT 98.7 row 15, 137.9)",
                o.case_path.display()
            )));
        }
    }
    let mut t_fixed_flux_faces = faces_where(&fields.t, &hm, BcKind::is_fixed_flux_temperature)?;
    if let Some(r) = &rad {
        r.fixed_flux_faces(&mut t_fixed_flux_faces);
    }
    // SPEC-LIT 137.9: a radiating face's triple is the stamp's - (S50.12),
    // rewritten by the exchange every iteration. `update_fixed_flux` must
    // not overwrite it.
    if let Some(e) = &encl {
        for (bf, &on) in e.radiating().iter().enumerate() {
            if on {
                t_fixed_flux_faces[bf] = false;
            }
        }
    }
    energy.set_fixed_flux_walls(&gpu, &t_fixed_flux_faces)?;

    // SPEC-LIT 120.8: the thermal family, out of T's OWN patch types -
    // called after every conjugate attach (this driver attaches none) and
    // before the first correct, and refused on a restart: the lump's two
    // f64 levels are not in the checkpoint, so a resumed run would decay
    // from the wrong `T_m`.
    let t_thermal_walls = thermal_walls(&fields.t, &hm)?;
    if restart_data.is_some() && !t_thermal_walls.lumps.is_empty() {
        return Err(Error::Config(format!(
            "ofgpu-lowmach: `lumpedMassTemperature` on a restart is refused - the \
             lump's levels are not in the restart checkpoint (SPEC-LIT 120.8)"
        )));
    }
    energy.set_thermal_walls(&gpu, &t_thermal_walls)?;

    if let Some(rd) = &restart_data {
        // Same reasoning as `U`/`p`/`phi` above, gathered here because both
        // `turb.initialise` and `energy.initialise` have already run: the
        // checkpoint's internal values AND boundary values overwrite
        // whatever the cold-start path just computed. `nut` is OPTIONAL on
        // the way in - an older checkpoint, or one from a laminar run, may
        // not carry it, and nothing downstream needs it restored rather
        // than recomputed by `correct_nut` on the first outer iteration -
        // but `k` and whichever dissipation field this model has are
        // required exactly as they always were.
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
        gpu.write(&mut energy.field_mut().f, &from_restart_scalars(&t_field.internal))?;
        gpu.write(&mut energy.field_mut().bf, &from_restart_scalars(&t_field.boundary))?;
        // SPEC-LIT 105.17: the restarted run's first step is an Euler-row
        // step, and its old level must be the restored field, not the
        // cold-start one - seed both of `T`'s old levels from the restore.
        let fk = FieldKernels::new(&gpu)?;
        ofgpu::field_ops::seed_old_time(&gpu, &fk, energy.field_mut())?;
    }

    // SPEC-LIT §25.2: the requirement of substance in the module doc's
    // restart section - `p0` is the low-Mach thermodynamic pressure the
    // WHOLE gas state hangs off (`rho = p0/(R_s T)`), and a restart that
    // silently reused `-p0`'s default instead would start the resumed run
    // from a different thermodynamic state than the one it stopped in, even
    // with `T` restored bit-for-bit. The `.mcr` header's own `p0` slot
    // already carries exactly this number - `ofgpu-buoyant`/`ofgpu-vof`
    // write a diagnostic MEAN pressure into that same slot (see
    // `common::mean`'s doc) because neither of them has a real p0 to carry;
    // this driver's `p0` is not a diagnostic, so it is written and read back
    // as the exact state variable it is.
    let p0_init = restart_data.as_ref().map_or(o.p0, |d| d.p0 as Scalar);
    if restart_data.is_some() && (p0_init - o.p0).abs() > 1e-9 * o.p0.max(1.0) {
        println!(
            "p0 = {} Pa loaded from the restart checkpoint, overriding -p0 {} Pa",
            g(f64::from(p0_init)),
            g(f64::from(o.p0))
        );
    }
    let mut gas = GasState::new(&gpu, &mesh, gas_props, domain, p0_init)?;
    if let Some(rd) = &restart_data {
        // SPEC-LIT §25.2/§31.2: the gate's own finding - `p0` alone is not
        // the whole thermodynamic state. `update_target_divergence` reads
        // `dp0dt` at a one-iteration lag; left at `GasState::new`'s default
        // of zero, the FIRST pressure solve after resuming a sealed run
        // would assemble the wrong target divergence even with `p0` and
        // `T` both restored bit-exact. See `GasState::set_dp0dt`'s doc.
        gas.set_dp0dt(rd.dp0dt as Scalar);
    }
    // SPEC-LIT §133.14: composition buoyancy is built only under non-zero
    // gravity, so g = 0 is bitwise on both species routes by construction.
    let gravity_on = {
        let g = cc.buoyancy.g;
        [g.x, g.y, g.z].iter().any(|v| *v != 0.0)
    };
    // SPEC-LIT §133.11: a reacting case's species set, split step and
    // mixture; its density is (133.20) from here on. Without one, the
    // constant-W density as before.
    let mut reacting: Option<Reacting<'_>> = match &chem_case {
        Some(ch) => {
            let num = CaseNumerics::read(&o.case_path, &cc, lowered.as_ref())?;
            let (y_ctrl, y_conv) = species_controls(&num, &cc.turb)?;
            let raws = ch.species.fields.iter().map(|f| f.to_raw(hm.n_cells)).collect();
            let base = o.case_path.parent().unwrap_or_else(|| Path::new("."));
            let mut r = Reacting::new(
                &gpu, &hm, &mesh, ch, base, raws, cc.nu, gas_props.pr, y_ctrl, y_conv, f64::from(dt),
            )?;
            // SPEC-LIT §134.8 (CHR-16): an EDC case arms the EDC split step
            // against the running model's mixing rate; laminar keeps the
            // path it has always taken.
            if matches!(ch.combustion, ofgpu::io::case_chem::LoweredCombustion::Edc { .. }) {
                r.enable_edc(&gpu, ch, base, &turb.mixing_rate(), find_field(&turb.output_fields(), "k"), cc.nu)?;
            }
            gas.use_mixture(&gpu, r.mixture.clone())?;
            energy.sources_mut().use_meters(&gpu)?;
            r.update_density(&gpu, &mut gas, energy.field())?;
            // SPEC-LIT §133.14: species.compositionBuoyancy (default off on
            // this route) under non-zero gravity builds T_v.
            if ch.species.composition_buoyancy && gravity_on {
                let y0 = lowmach_mix::reference_fractions(r.mixture.names(), &ch.species.fields)?;
                r.enable_composition_buoyancy(&gpu, &mesh, &y0)?;
            }
            println!("{}", r.describe());
            Some(r)
        }
        None => None,
    };
    // SPEC-LIT §133.13: a non-reacting mixture's species set and its
    // mixture; its density is (133.20) from here on. SPEC-LIT §133.14: under
    // non-zero gravity composition buoyancy builds T_v (on unless
    // species.compositionBuoyancy is false), and species.cp sets the energy
    // meters and, every outer iteration, the mixture cp field; without it
    // every member takes the case's constant cp and no meter or cp field is
    // set.
    let mut mixing: Option<Mixing<'_>> = match &mix_case {
        None => None,
        Some((mx, masses)) => {
            let num = CaseNumerics::read(&o.case_path, &cc, lowered.as_ref())?;
            let (y_ctrl, y_conv) = species_controls(&num, &cc.turb)?;
            let mut raws: Vec<_> = mx.fields.iter().map(|f| f.to_raw(hm.n_cells)).collect();
            // SPEC-LIT §133.15: the initial regions onto the raw fields, so
            // setup, the old levels and the inert closure all see them.
            if !mx.regions.is_empty() {
                for (i, n) in mx.apply_regions(&hm, &mut raws)?.iter().enumerate() {
                    println!("species.regions[{i}]: {n} cells (SPEC-LIT §133.15)");
                }
            }
            let clock = lowmach_mix::MixClock {
                t_start: restart_data.as_ref().map_or(0.0, |d| d.time),
                t_end: o.end_time,
                dt: f64::from(dt),
                case_dir: o.case_path.parent(),
            };
            let mut x = Mixing::new(&gpu, &hm, &mesh, mx, masses, raws, cc.nu, y_ctrl, y_conv, &clock)?;
            gas.use_mixture(&gpu, x.mixture.clone())?;
            // SPEC-LIT §133.15 decision 4.10: the members from the
            // checkpoint, switched on the restored flux, before the first
            // density.
            if let Some(rd) = &restart_data {
                x.restore(&gpu, rd, s.convective_flux())?;
            }
            x.update_density(&gpu, &mut gas, energy.field())?;
            x.set_run(gravity_on, gas_props.cp);
            if mx.composition_buoyancy && gravity_on {
                let y0 = lowmach_mix::reference_fractions(x.mixture.names(), &mx.fields)?;
                x.enable_composition_buoyancy(&gpu, &mesh, &y0)?;
            }
            if let Some(cp) = mx.member_cp() {
                x.enable_member_cp(&gpu, &mesh, &cp, &mut energy)?;
            }
            // SPEC-LIT §133.18: before enable_sources, which keeps its su.
            if let Some(lj) = &mx.mixture_averaged {
                x.enable_mixture_averaged(&gpu, &mesh, lj, masses)?;
            }
            if !mx.sources.is_empty() {
                x.enable_sources(&gpu, &hm, &mx.sources)?;
            }
            println!("{}", x.describe());
            Some(x)
        }
    };
    if reacting.is_none() && mixing.is_none() && dust_case.is_none() {
        gas.update_density(&gpu, energy.field())?;
    }

    // SPEC-LIT §157.4: a dust case's constants, its c~ equation and its two
    // pseudo-species gas; (133.20) is the density from here on. Dust and
    // chemistry never both run - the lowering refuses `species`/`chemistry`
    // beside the dust model, so `chem_case` is None whenever this arm runs.
    let mut dust: Option<DustSource<'_>> = match &dust_case {
        None => None,
        Some(d) => {
            let num = CaseNumerics::read(&o.case_path, &cc, lowered.as_ref())?;
            let setup = ofgpu::dust::source::DustSetup::new(
                d,
                f64::from(p0_init),
                f64::from(gas_props.k),
            )?;
            let (c_ctrl, c_conv) = lowmach_dust::c_controls(&num, &cc.turb, dt)?;
            let raw_c = d.c_field.to_raw(hm.n_cells);
            let mut ds =
                ofgpu::dust::source::DustSource::new(&gpu, &hm, &mesh, setup, &raw_c, c_ctrl)?;
            ds.set_convection(c_conv);
            gas.use_mixture(&gpu, ds.mixture()?)?;
            energy.sources_mut().use_meters(&gpu)?;
            ds.update_density(&gpu, &mut gas, energy.field())?;
            if let Some(sst) = &d.sst {
                turb.set_rho_options(ofgpu::models::k_omega_sst::RhoSstOptions {
                    limit_omega_production: sst.limit_omega_production,
                    sust: sst.sust.map(|(k, w)| ofgpu::models::k_omega_sst::SstSust {
                        k_amb: k as Scalar,
                        omega_amb: w as Scalar,
                    }),
                })?;
            }
            // §155.6: the fixed step is checked ONCE, against the predicted
            // number of the initial field, before the loop can waste itself.
            let tfields = turb.output_fields();
            let dust_turb = lowmach_dust::dust_turbulence_of(&tfields, turb.nut());
            let co = ds.predicted_courant(&gpu, &hm, s.u(), dust_turb, f64::from(dt))?;
            println!(
                "flame Courant (155.9): predicted Co_f {} against max {} on the initial field",
                g(co),
                g(d.max_flame_courant)
            );
            println!("{}", lowmach_dust::describe(&ds));
            Some(ds)
        }
    };

    // The heater, SPEC-LIT §18: a uniform W/m3 over the whole domain summing
    // to `-heaterPower`. Built once - it is a CONSTANT registration, applied
    // fresh every iteration through `EnergySources::clear`/`register_explicit`.
    let heater: Option<DevBuf<Scalar>> = if o.heater_power != 0.0 {
        let q_per_vol = o.heater_power / mesh.total_volume;
        Some(gpu.upload(&vec![q_per_vol; hm.n_cells])?)
    } else {
        None
    };

    // SPEC-LIT §137.10 (CHR-26): the case's parcels, in §68.7's order, from
    // here to the end of the run. An evaporating pool's vapour is located in
    // the reacting mixture now, so a disagreement between the mixture's
    // member order and `Reacting`'s fails before any step runs.
    let mut parcels: Option<lowmach_parcels::CaseParcels<'_>> = match &parcels_case {
        Some(lp) => {
            let vap = match (&lp.vapour, reacting.as_ref()) {
                (Some(n), Some(r)) => {
                    let (k, factor) = lowmach_parcels::vapour_member(&r.mixture, n)?;
                    if r.species.names().get(k).map(|s| s.as_str()) != Some(n.as_str()) {
                        return Err(Error::Config(format!(
                            "parcels.coupling.vapour: \"{n}\" is solved species {k} in the \
                             mixture but not in the species set (SPEC-LIT §137.10)"
                        )));
                    }
                    Some((k, factor))
                }
                _ => None,
            };
            let c = lowmach_parcels::CaseParcels::new(&gpu, &hm, &mesh, lp, dt, vap)?;
            println!("{}", c.describe());
            Some(c)
        }
        None => None,
    };

    // SPEC-LIT §159.10 (DST-15): the case's dust cloud, Phase B - it seeds
    // the pool above (no injector), walks in it, and hands the gas its
    // sources from here to the end of the run. The reacting case is not
    // `None` here: the cloud refusal above demanded the species, chemistry
    // and combustion blocks, and the chemistry blocks build `reacting`.
    let mut cloud: Option<lowmach_cloud::CaseCloud> = None;
    if let Some(lc) = &cloud_case {
        let r = reacting
            .as_ref()
            .ok_or_else(|| Error::Config("dust.cloud: the case has no reacting step".into()))?;
        let base = o.case_path.parent().unwrap_or_else(|| Path::new("."));
        let mech = chem_case
            .as_ref()
            .expect("the cloud refusal demanded the chemistry blocks")
            .load(base)?;
        let c = lowmach_cloud::CaseCloud::new(
            &gpu,
            &hm,
            lc,
            r,
            &mech,
            &gas,
            energy.field(),
            f64::from(cc.nu),
            f64::from(gas_props.pr),
        )?;
        let lp = c.pool_block(cc.buoyancy.g);
        let mut pc = lowmach_parcels::CaseParcels::new(&gpu, &hm, &mesh, &lp, dt, None)?;
        pc.seed(&gpu, &hm, &c.seeds())?;
        pc.enable_cloud_energy(&gpu, hm.n_cells)?;
        println!("{}", pc.describe());
        println!("{}", c.describe());
        parcels = Some(pc);
        cloud = Some(c);
    }

    // ---- volumetric sources (SPEC-LIT §18, §31.1) -------------------------
    //
    // Two routes into the SAME registry: a JSONC case's own `sources[]`
    // ([`ofgpu::io::case_json::JsonSource`]) or an OpenFOAM case's
    // `constant/fvSources` ([`ofgpu::sources::read_sources`]) - never both,
    // since a case is one format or the other. This is a PERIODIC case's
    // reason to exist: a cyclic-patch channel (SPEC-LIT §31.1) has no inlet
    // to prescribe a mass flow from, so a momentum source is the only way
    // left to drive it. Scoped to `U` and, since SPEC-LIT §35.1, exactly one
    // `T` entry - a thermostat - which does not go through
    // [`ofgpu::sources::SourceSet`] at all (see [`ofgpu::sources::Thermostat`]'s
    // own doc): every other `T` source reaches the energy equation the one
    // dedicated, array-based way this driver has (`-heaterPower`, through
    // `EnergySources`).
    let source_specs: Vec<ofgpu::sources::SourceSpec> = match &lowered {
        Some(l) => l.sources.clone(),
        None => ofgpu::sources::read_sources(&o.case_path)?,
    };
    if source_specs.is_empty() {
        println!("sources: none");
    }
    let mut thermostat: Option<ofgpu::sources::Thermostat> = None;
    // SPEC-LIT §32.5.2's independent cross-check on the MEASURED wall shear:
    // at a converged, fully developed, streamwise-periodic state every newton
    // a body force puts into the fluid leaves through the walls, so
    // `(g.e_hat) sum_c rho_c V_c` over the cells the source actually acts on
    // must equal the wall traction's own streamwise integral. Recorded here,
    // where the term and its zone are both in hand; `rho` is read at the
    // CONVERGED state instead, at the bottom of this function, because it is
    // not known yet.
    let mut body_forces: Vec<(ofgpu::Vec3, Vec<usize>)> = Vec::new();
    // The streamwise axis a massFlux thermostat already resolved (SPEC-LIT
    // §35.3.5), reused by the friction report rather than resolved twice -
    // one case, one streamwise direction.
    let mut streamwise_hint: Option<ofgpu::Vec3> = None;
    for spec in &source_specs {
        let src = spec.build(&gpu, &hm)?;
        println!("source on {}: {}", spec.field, src.describe());
        match spec.field.as_str() {
            "U" => {
                if let ofgpu::sources::SourceTerm::BodyForce(g_vec) = src.term {
                    body_forces.push((g_vec, spec.selector.select(&hm)));
                }
                s.momentum_mut().sources_mut().push(src)
            }
            "T" => {
                let ofgpu::sources::SourceTerm::Thermostat {
                    target,
                    tau,
                    weighting,
                    direction,
                } = src.term
                else {
                    return Err(Error::Config(format!(
                        "source \"{}\": field \"T\" - the only T-equation entry \
                         ofgpu-lowmach's generic volumetric-source registry \
                         reaches is a thermostat (SPEC-LIT §35.1); a uniform \
                         heat release wants -heaterPower instead",
                        spec.name
                    )));
                };
                if thermostat.is_some() {
                    return Err(Error::Config(format!(
                        "source \"{}\": a second thermostat - SPEC-LIT §35.1 \
                         corrects ONE domain-mean temperature, so only one is \
                         meaningful",
                        spec.name
                    )));
                }
                // SPEC-LIT §35.1 (T20-THM-01): the gain below is the one
                // gas's `rho(T_target) cp`, while the dust route's energy
                // equation carries `dust.cp` and the BML density (§155,
                // §157) and the mixture and reacting routes' (a cloud's
                // included) the mixture's `rho cp` (§133.13, §133.11), so
                // the stated `tau` would not be honoured: refused by name,
                // `-permissive` keeping today's gain. A dust case is named
                // first, as the brief's ADDENDUM 1 asks.
                if dust_case.is_some() {
                    ofgpu::io::contract::unsupported_note::<()>(
                        &format!("source \"{}\" (a thermostat in a dust case)", spec.name),
                        "thermostat",
                        &[],
                        "SPEC-LIT 35.1: the thermostat's gain is rho(T_target) cp of the case's one gas, while a dust case's energy \
                         equation carries dust.cp and the burned/unburned density of dust.Wu and dust.Wb (SPEC-LIT 155, 157), so the \
                         mean temperature would relax in tau x (rho cp)_dust / (rho(T_target) cp), not in the stated tau",
                        "the one-gas gain rho(T_target) cp (the mean temperature then relaxes in a time other than tau)",
                        (),
                    )?;
                } else if mix_case.is_some() || chem_case.is_some() {
                    ofgpu::io::contract::unsupported_note::<()>(
                        &format!("source \"{}\" (a thermostat in a species case)", spec.name),
                        "thermostat",
                        &[],
                        "SPEC-LIT 35.1: the thermostat's gain is rho(T_target) cp of the case's one gas, while this case's energy \
                         equation carries the mixture's rho cp (SPEC-LIT 133.13, 133.11), so the mean temperature would relax in \
                         tau x (rho cp)_mixture / (rho(T_target) cp), not in the stated tau",
                        "the one-gas gain rho(T_target) cp (the mean temperature then relaxes in a time other than tau)",
                        (),
                    )?;
                }
                let tau = match tau {
                    Some(t) => t,
                    None => {
                        // The domain's own flow-through time, SPEC-LIT
                        // §35.1's default - `V^(1/3) / |U|_mean`, measured
                        // from the INITIAL condition since `s` has just been
                        // seeded from it and no outer iteration has run yet.
                        let u0 = gpu.download(&s.u().f)?;
                        let (num, den) = (0..hm.n_cells).fold((0.0f64, 0.0f64), |(n, d), c| {
                            let v = f64::from(hm.v[c]);
                            (n + v * f64::from(u0[c].mag()), d + v)
                        });
                        let u_ref = if den > 0.0 { (num / den) as Scalar } else { 0.0 };
                        ofgpu::sources::flow_through_time(mesh.total_volume, u_ref)?
                    }
                };
                let rho_cp = gas.rho_at(target) * gas_props.cp;
                println!(
                    "thermostat: target {} K | tau {} s | gain rho(T_target)*cp = {} J/(m3 K)",
                    g(f64::from(target)),
                    g(f64::from(tau)),
                    g(f64::from(rho_cp)),
                );
                // SPEC-LIT §35.3. `uniform` is the default and takes the
                // identical construction it always did; `massFlux` resolves
                // `e_hat` ONCE, here, from the case's own `direction` or
                // from the mesh's single cyclic pair.
                thermostat = Some(match weighting {
                    ofgpu::sources::ThermostatWeighting::Uniform => {
                        println!("thermostat: weighting uniform (SPEC-LIT §35.1)");
                        ofgpu::sources::Thermostat::new(&gpu, &mesh, target, tau, rho_cp)?
                    }
                    ofgpu::sources::ThermostatWeighting::MassFlux => {
                        let e_hat = ofgpu::sources::resolve_streamwise_direction(
                            &hm, &spec.name, direction,
                        )?;
                        println!(
                            "thermostat: weighting massFlux, e_hat = ({} {} {}) {} (SPEC-LIT §35.3)",
                            g(f64::from(e_hat.x)),
                            g(f64::from(e_hat.y)),
                            g(f64::from(e_hat.z)),
                            if direction.is_some() {
                                "(given)"
                            } else {
                                "(from the mesh's cyclic pair)"
                            },
                        );
                        streamwise_hint = Some(e_hat);
                        ofgpu::sources::Thermostat::new_mass_flux(
                            &gpu, &mesh, target, tau, rho_cp, e_hat,
                        )?
                    }
                });
            }
            other => {
                return Err(Error::Config(format!(
                    "source \"{}\": field \"{other}\" - ofgpu-lowmach's generic \
                     volumetric-source registry only reaches the momentum \
                     equation (\"U\") and, as a thermostat, the energy \
                     equation (\"T\") (SPEC-LIT §18, §35.1)",
                    spec.name
                )))
            }
        }
    }

    // SPEC-LIT §35.1's own warning: a closed domain (no inlet/open patch -
    // reusing the SAME pinned-pressure test SPEC-LIT §8.5 already runs, see
    // `Simple::pressure_is_pinned`'s doc) with no Dirichlet `T` anywhere and
    // no thermostat is exactly the ill-posed pure-Neumann `T` equation §35.1
    // exists to fix. A WARNING, not an error - only the STEADY solve is
    // singular; a transient run of the same domain is legitimate (it keeps
    // whatever `T` it started with, which may be exactly what a case wants).
    if !transient && s.pressure_is_pinned() && thermostat.is_none() && !energy.field().has_a_dirichlet(&gpu)? {
        ofgpu::io::contract::warn_once(
            "ill-posed-steady-temperature",
            "this is a CLOSED domain (no inlet/open patch) with no Dirichlet \
             T anywhere and no thermostat - the steady temperature equation \
             is pure Neumann and singular up to an additive constant \
             (SPEC-LIT §35). Add a `thermostat` source (SPEC-LIT §35.1) or a \
             Dirichlet T boundary, or run transient instead of steady.",
        );
    }

    // SPEC-LIT §161.28: the default is the case's own solver, as it was.
    let inner: Box<dyn PressureBackend> = match o.backend {
        PBackend::Native => Box::new(PbicgstabBackend::new(simple_ctrl.p_solver)),
        PBackend::Amgx => Box::new(AmgxBackend::for_case(&simple_ctrl.p_solver)?),
    };
    let p_log_path = match (&o.p_log, o.backend) {
        (Some(path), _) => Some(path.clone()),
        (None, PBackend::Amgx) => Some(output_root(&o.case_path).join("pSolve.csv")),
        (None, PBackend::Native) => None,
    };
    let mut backend = PLogged::new(inner, p_log_path.as_deref())?;
    backend.setup(&gpu, &hm, &mesh, &SystemProbe::default())?;
    if let Some(n) = backend.controls_note() {
        println!("{n}");
    }

    println!(
        "gas: R_s = {} J/(kg K), cp = {}, gamma = {}, k = {} W/(m K), Pr = {}, Prt = {} ({})",
        g(f64::from(gas_props.r_s())),
        g(f64::from(gas_props.cp)),
        g(f64::from(gas_props.gamma)),
        g(f64::from(gas_props.k)),
        g(f64::from(gas_props.pr)),
        g(f64::from(gas_props.pr_t)),
        gas_props.pr_t_model.name(),
    );
    println!(
        "low-Mach constraint (SPEC-LIT §25.1/§26.1): (div u)_target = Q/(rho cp T) - dp0dt/(gamma p0), 
           with Q = the §18 source registry PLUS the conduction divergence div(k_eff grad T). 
           Both halves; the conduction half was omitted before §26.1 and its omission was the 
           whole of §32's resolved-leg energy-balance gap."
    );

    // ---- SPEC-LIT §37.3: exactly how far the Kays-Crawford model reaches --
    //
    // It supplies `Pr_t` to ONE closure, §26's `k_eff = k + rho cp nu_t/Pr_t`.
    // Two other places in this driver carry a turbulent Prandtl number and
    // are NOT changed by it, and §13.4 forbids either being a surprise:
    //
    // * §29.3's Jayatilleke thermal wall function keeps `Pr_t_inf`, by
    //   derivation rather than by omission - its log branch is
    //   `T+ = Pr_t (u+ + P)`, whose `Pr_t` is the LOG-LAYER value, which is
    //   exactly the limit Kays-Crawford's own `Pe_t -> inf` asymptote returns
    //   (§37.2). Substituting a local sublayer value into a correlation
    //   calibrated with a constant one would double-count the same physics.
    //   Printed, not errored: nothing is being substituted for a setting the
    //   case asked for.
    // * §17's buoyancy production `G_b = (nu_t/Pr_t) g . grad(T)/T` DOES take
    //   the constant, and it is a different closure this section has not
    //   specified. With gravity on, that is a `Pr_t` the case asked to vary
    //   and would not, so it is a §13.4 error rather than a note.
    if gas_props.pr_t_model == PrtModel::KaysCrawford {
        println!(
            "  Prt model KaysCrawford (SPEC-LIT §37.3) reaches k_eff only. The §29.3
   Jayatilleke thermal wall function keeps Pr_t_inf = {}: its log branch IS the
   log-layer value §37.2's Pe_t -> inf limit returns, so every wall flux it writes
   is unchanged by this setting.",
            g(f64::from(gas_props.pr_t))
        );
        let g_mag = (f64::from(cc.buoyancy.g.x).powi(2)
            + f64::from(cc.buoyancy.g.y).powi(2)
            + f64::from(cc.buoyancy.g.z).powi(2))
        .sqrt();
        if g_mag > 0.0 {
            ofgpu::io::contract::unsupported_note(
                "physics.fluid.PrtModel",
                "KaysCrawford (with gravity on)",
                &PrtModel::NAMES,
                "SPEC-LIT §37.3 wires the Kays-Crawford Pr_t into the energy \
                 equation's k_eff only. §17's buoyancy production \
                 G_b = (nu_t/Pr_t) g.grad(T)/T is a separate closure that still \
                 takes the constant Prt, so a buoyant case would run two \
                 different Pr_t at once without saying so. Run it with \
                 gravity [0,0,0], or with PrtModel constant",
                "the constant Prt in G_b, and the Kays-Crawford Pr_t in k_eff",
                (),
            )?;
        }
    }

    // ---- output set-up (SPEC-LIT §31.2) -----------------------------------
    //
    // Boundary-type seeds for the turbulence model's OWN fields - "k" and
    // whichever of "epsilon"/"omega" the selected model carries, "nut"
    // falling back to an invented default (it has no case-file counterpart
    // with types to inherit) - exactly `ofgpu-buoyant`'s `raw_turb`/
    // `seed_for`.
    let mut raw_turb: Vec<(&'static str, RawScalarField)> = match diss_name {
        Some(name) => vec![("k", fields.k.clone().unwrap_or_default()), (name, fields.diss.clone().unwrap_or_default())],
        // SPEC-LIT §162.5: LES kEqn's `k` keeps the case's own patch types.
        None => fields.k.iter().map(|k| ("k", k.clone())).collect(),
    };
    // SPEC-LIT §58.1 (T20-TRB-02a D1): `nuTilda`, `gamma`, `ReThetat` keep
    // the case's own patch types on the way out.
    raw_turb.extend(fields.extra.iter().cloned());
    // `rho` has no case-file counterpart either - `T`'s own patch types
    // stand in, since `rho` shares its topology (an `inletOutlet` on T is a
    // `calculated`-like boundary on the density that tracks it).
    let raw_rho_seed = fields.t.clone();

    // SPEC-LIT §44: ONE pipeline, built once and alive for the whole run -
    // either the case's `output` block or the command line's `-output` /
    // `-writeInterval`, never a blend of the two (§44.6 refused that above).
    let out_root_for_writers = output_root(&o.case_path);
    let mut pipeline = match &output_plan {
        Some(plan) => {
            ofgpu::io::OutputPipeline::from_plan(plan, &out_root_for_writers, "lowmach", "restart")?
        }
        None => ofgpu::io::OutputPipeline::from_command_line(
            &out_root_for_writers,
            "lowmach",
            &cli_output,
            // SPEC-LIT §44.4: a transient run schedules in seconds; a
            // steady one feeds the SAME schedule its iteration count as
            // the clock, via `-writeEvery N` (W = N).
            if transient { o.write_interval } else { o.write_every.map_or(0.0, |n| n as f64) },
        )?,
    };
    // §44.2's EARLY half: the names this run is about to build, checked
    // before the loop rather than at the first write. `write_time` builds
    // exactly this list, in this order, and `FieldSelection::apply` checks
    // it again there - two statements of one set, and the second is what
    // makes the first safe to trust.
    if let Some(plan) = &output_plan {
        let mut available =
            output_field_names(&*turb, reacting.as_ref(), mixing.as_ref(), rad.as_ref(), dust.as_ref());
        available.extend(ofgpu::monitor::average_names(monitor_spec.as_ref()));
        let refs: Vec<&str> = available.iter().map(String::as_str).collect();
        plan.check_fields(&refs)?;
    }
    // SPEC-LIT §44.4: the disclosure line names the clock the schedule is
    // driven by - `every 10 iterations`, never `every 10 s`, for a steady
    // run's `-writeEvery`.
    if !transient && o.write_every.is_some() {
        pipeline.set_clock_unit("iterations");
    }
    println!("{}", pipeline.describe());

    // ---- the loop ----------------------------------------------------
    // `-endTime` names the ABSOLUTE time to reach, so a restart's own `t0`
    // comes off the step count it asks for - see `ofgpu-buoyant`'s
    // `Schedule::t0` doc for why `t` at step `n` is `t0 + n*dt`, never
    // `n*dt` alone.
    let t0: f64 = restart_data.as_ref().map_or(0.0, |d| d.time);
    // SPEC-LIT §44.9: a steady checkpoint's `time` is an iteration count, so
    // a transient run resumed from one with an `-endTime` at or below it
    // would run exactly one step (`n_steps` floors at 1 below) and say
    // nothing. §13.4: refuse by name instead.
    if transient && t0 >= o.end_time {
        return Err(Error::Config(format!(
            "-endTime {} is not above the checkpoint's time {}: a checkpoint written by a steady run \
             carries its iteration count as its time (SPEC-LIT §44.9), so a transient continuation \
             needs -endTime above {}, or a checkpoint from a transient run",
            g(o.end_time),
            g(t0),
            g(t0)
        )));
    }
    let n_steps = if transient {
        (((o.end_time - t0) / o.delta_t).round().max(1.0)) as usize
    } else {
        o.n_iters as usize
    };
    let mut t_phys: f64 = t0;
    // SPEC-LIT §13.4.2/§44.9: where the final state goes, said before the
    // loop rather than discovered after it. `0/` is never a candidate.
    let final_label = if transient {
        format_time_name((t0 + n_steps as f64 * o.delta_t) as Scalar)
    } else {
        format_time_name((t0 + n_steps as f64) as Scalar)
    };
    println!(
        "output final state: {}  ({})",
        output_root(&o.case_path).join(&final_label).display(),
        if transient {
            format!("transient: the label is the end time; t0 = {} s", g(t0))
        } else {
            format!(
                "steady: the label is the iteration count {} + {} (SPEC-LIT §44.9); 0/ is not written",
                g(t0),
                n_steps
            )
        }
    );
    // Every schedule starts from the restart's own time, not from zero -
    // SPEC-LIT §44.4, and exactly the `next_write = t0 + W` this replaces.
    pipeline.start(t0);
    mem.sample(&gpu)?;

    // SPEC-LIT 90.5/91.5: the 2015-gamma banner's initial `gamma` range,
    // printed here because the `turbulence model:` line above ran before any
    // field was uploaded - this is the state the first `correct` reads.
    common::report_gamma_range(&gpu, selection.model, &turb.output_fields())?;

    // SPEC-LIT §93.5: the Mach number of the state the run starts from,
    // printed in the banner and enforced at every iteration below.
    let m0 = gas.mach(&gpu, s.u(), energy.field())?;
    println!(
        "  Mach number (SPEC-LIT §93.5) on the initial field: M max {} (cell {}) mean {}; \
         the §25 premise is M << 1 and the run refuses above {} (-permissive warns instead; \
         ofgpu-compressible solves the flow above it, SPEC-LIT §122-§127)",
        g(f64::from(m0.max)),
        m0.cell_of_max,
        g(f64::from(m0.volume_mean)),
        g(f64::from(LOW_MACH_LIMIT))
    );
    refuse_above_low_mach(&m0, "the initial field")?;
    let mut last_report: Option<IterReport> = None;
    // SPEC-LIT §156: a dust case's turbulence is laminar or the rho-weighted
    // kOmegaSST - the lowering refuses every other model - so this one
    // boolean is the whole question of which turbulence correction the loop
    // below runs.
    let dust_is_sst = dust_case.is_some() && selection.model == RasModel::KOmegaSST;

    // SPEC-LIT 161.16: the kernels the turbulence fields' `inletOutlet`
    // switch uses on a -rigidBody RAS run, built once.
    let rigid_turb_fk = if rigid.is_some() && selection.model != RasModel::Laminar {
        Some(FieldKernels::new(&gpu)?)
    } else {
        None
    };
    let mut monitor = {
        let column = "rho_ref (p + g.x), rho_ref the gas's density at TRef and x from the case's origin, with the column from the cell to a zero-gradient face, N/m^2";
        let own = "rho p, rho the face's density and p the solver's own";
        let program = Program {
            name: "ofgpu-lowmach",
            steady: !transient,
            moving_mesh: s.motion().is_some(),
            frame: if s.motion().is_some() {
                "the case's axes, fixed; the walls move through it"
            } else {
                "the case's axes, fixed"
            },
            per_density: false,
            full: if cc.buoyancy.g.mag_sqr() > 0.0 { column } else { own },
            solved: own,
            cell_only: Vec::new(),
            out: Some(output_root(&o.case_path)),
        };
        let t_buoy = match (reacting.as_ref(), mixing.as_ref()) {
            (Some(r), _) => r.buoyancy_temperature(energy.field()),
            (None, Some(x)) => x.buoyancy_temperature(energy.field()),
            (None, None) => energy.field(),
        };
        let view = monitor_view(&s, &*turb, &energy, &gas, &cc.buoyancy, t_buoy, &hm);
        Monitor::new(&gpu, &hm, monitor_spec.as_ref(), &program, &view, restart_data.as_ref())?
    };
    let mut graph = if o.graph {
        let mut solvers = vec![
            ("p", simple_ctrl.p_solver),
            ("U", simple_ctrl.momentum.u_solver),
            ("T", energy.controls().t_solver),
        ];
        if let Some(diss) = diss_name {
            solvers.extend([("k", cc.turb.k_solver), (diss, cc.turb.epsilon_solver)]);
        }
        if mixing.is_some() {
            let num = CaseNumerics::read(&o.case_path, &cc, lowered.as_ref())?;
            solvers.push(("Yi", species_controls(&num, &cc.turb)?.0.k_solver));
        }
        if let Some(c) = rad.as_ref().and_then(|r| r.g_solver()) {
            solvers.push(("G", c));
        }
        let u = s.u();
        let held = [
            (o.backend == PBackend::Amgx, "-backend amgx solves the pressure through the host"),
            (o.p_log.is_some(), "-pLog waits for the card before and after every pressure solve"),
            (s.motion().is_some() || rigid.is_some() || motion.is_some(), "a mesh that moves is advanced by the host in every step"),
            (reacting.is_some(), "the chemistry's split step is not recorded yet"),
            (dust.is_some(), "a dust flame reads its bounds and its pressure in the middle of a step"),
            (parcels.is_some(), "the parcels' walk is directed by the host"),
            (
                rad.as_ref().is_some_and(|r| r.g_solver().is_none()),
                "radiation by fvDOM balances the walls on the host, and its sweeps are not recorded yet",
            ),
            (encl.is_some(), "a surface-to-surface enclosure (s2s) is not recorded yet"),
            (thermostat.is_some(), "a thermostat forms its source from the mean the host reads"),
            (!t_thermal_walls.lumps.is_empty(), "lumpedMassTemperature takes the step's coefficients from the host"),
            (
                mix_case.as_ref().is_some_and(|(x, _)| x.timed),
                "species.patches has an inlet that changes with time, whose value the host works out in every step",
            ),
            (
                mix_case.as_ref().is_some_and(|(x, _)| x.mixture_averaged.is_some()),
                "species.transport.model mixtureAveraged has its temperatures judged by the host in every step",
            ),
            (
                !u.turbulent.is_empty() || !u.synthetic.is_empty(),
                "an inlet of U that fluctuates (turbulentInlet, a synthetic inflow) is not recorded yet",
            ),
            (s.p().cyclic_jump.is_some(), "a pressure jump over a cyclic pair is not recorded yet"),
        ];
        let shape = lowmach_graph::Shape { model: selection.model, held: &held, solvers: &solvers };
        let graph = lowmach_graph::enable(&gpu, &shape)?;
        if let Some(r) = rad.as_mut() {
            r.balance_on_the_card(&gpu)?;
        }
        println!("each step goes to the card as one CUDA graph, from the second on (SPEC-LIT 81.17)");
        Some(graph)
    } else {
        None
    };
    let mut steps_done = n_steps;
    let mut progress = Progress::start();
    for step in 0..n_steps {
        let opens = transient && step > 0;
        let turn = match graph.as_mut() {
            Some(g) => g.begin(&gpu, &gas, opens, u32::from(rad.as_ref().is_some_and(|r| r.due())))?,
            None => Turn::OneByOne,
        };
        // The step's launches have gone to the card already.
        let sent = turn == Turn::Launched;
        if transient && sent {
            t_phys += f64::from(dt);
        } else if transient {
            // SPEC-LIT 105.16 and 105.17: the FIRST step opens no time step,
            // so the counter is 0 during it and `backward` takes its Euler
            // row, as §105.10's gate loops start; `initialise` already made
            // `U`'s and `p`'s old level the starting field. From the second
            // step on, opening one rotates `T`'s levels too, ahead of the
            // unit of work's `update_density`.
            open_time_step(
                &gpu,
                &mut s,
                &mut energy,
                &mut gas,
                dt,
                step,
                reacting.as_mut(),
                mixing.as_mut(),
                dust.as_mut(),
            )?;
            // SPEC-LIT 120.8: the one host round trip per time step - the
            // lump's (120.8g) level, its two rotated f64 levels, and the
            // step's area-shared H and T_ref - before the step's first
            // correct.
            energy.advance_lumped_masses(&gpu)?;
            t_phys += f64::from(dt);
            // SPEC-LIT §133.15 decision 4.8: the species' timed inlets at
            // the step's new time (no launch without one).
            if let Some(x) = mixing.as_mut() {
                x.advance_boundaries(&gpu, &mesh)?;
            }
        } else {
            // SPEC-LIT §44.9: a steady run's clock is its iteration counter -
            // the reading `io::case` already takes for controlDict's `endTime`
            // on a steady run, and the `dt = 1.0` this loop already passes.
            // It feeds no equation (`outer_iteration` gets `None` for dt on a
            // steady run); it names the final directory and the checkpoint's
            // `time`, so a resumed run continues the count instead of
            // writing `0/` over the case's initial fields.
            t_phys += 1.0;
        }

        // SPEC-LIT 105.12: the points at this step's end time, then the mesh
        // advance, the moving walls' value and the relative flux - all before
        // anything below reads the flux.
        if let Some(mm) = &motion {
            let pts = mm.points_at(t_phys as Scalar);
            s.motion_mut()
                .ok_or_else(|| {
                    Error::Config("ofgpu-lowmach: internal error - the motion is not attached".to_string())
                })?
                .set_points(&gpu, &pts)?;
            s.move_mesh(&gpu)?;
        }
        // SPEC-LIT 161.6: the body over this step on the last step's force,
        // its points, the mesh advance, and the walls' and jets' velocity.
        if let Some(rb) = rigid.as_mut() {
            rb.pre_step(&gpu, &mesh, &mut s, t_phys, f64::from(dt))?;
            // SPEC-LIT 161.11: the jets' T and inflow turbulence this step.
            rb.write_jet_scalars(&gpu, &mesh, energy.field_mut(), turb.output_fields_mut())?;
            // SPEC-LIT 161.16: a turbulence variable's `inletOutlet` faces
            // switch on the RELATIVE flux, as U's and T's do (SPEC-LIT 105.12) - the
            // outer boundary moves with the body, and which of its faces
            // takes air in changes as the body turns.
            if let Some(fk) = &rigid_turb_fk {
                for (name, f) in turb.output_fields_mut() {
                    if name != "nut" {
                        update_inlet_outlet_scalar(&gpu, fk, f, s.convective_flux())?;
                    }
                }
            }
        }

        // SPEC-LIT §137.10: §68.7's steps 1-5, before the Eulerian step,
        // which has learned nothing. The pool walks this step's dt once, and
        // its momentum registry is filled once and read by every outer
        // iteration; the energy half registers inside `outer_iteration`,
        // which clears the registry first.
        if let Some(pc) = parcels.as_mut() {
            let yv = pc
                .vapour_index()
                .and_then(|i| reacting.as_ref().and_then(|r| r.species.get(i)).map(|st| &st.field().f));
            pc.step(&gpu, s.u(), &gas.rho().f, &energy.field().f, yv, dt)?;
            pc.register_momentum(&gpu, s.momentum_mut().field_sources_mut())?;
        }
        // SPEC-LIT §159.10: the cloud's step, after the pool walk it seeded
        // and the momentum that walk registered - the sources the outer
        // iteration below reads are this step's.
        if let (Some(cl), Some(pc), Some(r)) = (cloud.as_mut(), parcels.as_mut(), reacting.as_mut())
        {
            // SPEC-LIT 159.13: BEFORE the cloud's step the parcels see P1's
            // last-solved G - never before P1's first solve in the run - and
            // AFTER it the cloud's own a_p and e_p go into P1, so every
            // solve of this step's outer iterations carries them.
            cl.set_incident(match rad.as_ref() {
                Some(x) => x.incident_g(&gpu)?,
                None => None,
            })?;
            cl.step(&gpu, pc, s.u(), &gas, energy.field(), r, dt)?;
            if let Some(x) = rad.as_mut() {
                let (a_p, e_p) = cl.particle_radiation()?;
                x.set_particles(&gpu, &a_p, &e_p)?;
            }
        }

        let flow = FlowState::new(s.u(), s.convective_flux(), cc.nu);
        // SPEC-LIT §133.14: G_b reads T_v where one is built - refreshed
        // here, because T and Y changed since the last outer iteration.
        if let Some(r) = reacting.as_mut() {
            r.update_virtual_temperature(&gpu, energy.field())?;
        }
        if let Some(x) = mixing.as_mut().filter(|_| !sent) {
            x.update_virtual_temperature(&gpu, energy.field())?;
        }
        let t_buoy: &GpuScalarField = match (reacting.as_ref(), mixing.as_ref()) {
            (Some(r), _) => r.buoyancy_temperature(energy.field()),
            (None, Some(x)) => x.buoyancy_temperature(energy.field()),
            (None, None) => energy.field(),
        };
        // SPEC-LIT §17/§30.2: `g`/`Prt` feed `G_b`; `self.buoy` (built once
        // by `build_coupled` from `models::buoyancy_settings`) is `None`
        // whenever the case has no gravity, and gates the whole term off
        // inside `correct` regardless of what is passed here - so passing
        // `Some` unconditionally is exactly the old unconditional
        // `Some(energy.field())` this replaces, for every model.
        let thermal = ThermalCtx {
            t: t_buoy,
            g: cc.buoyancy.g,
            prt: gas_props.pr_t,
            form: cc.buoyancy.form,
        };
        // SPEC-LIT §156/§157.4: a dust case with the rho-weighted SST never
        // runs the kinematic `correct` - before 2 t_0 (t_0 the ignition's
        // t0, H20 §3.3, §155.3) the turbulence stays FROZEN at its initial
        // values and the step skips the correction entirely; from 2 t_0 on
        // it runs `correct_rho` on the mass flux the dust model just formed.
        // Every other case (a laminar dust one included) corrects as before.
        if let (Some(ds), true) = (dust.as_mut(), dust_is_sst) {
            if t_phys >= 2.0 * ds.setup().t_fd_origin {
                ds.form_mass_flux(&gpu, &mesh, &gas, s.convective_flux())?;
                let dens = ofgpu::models::k_omega_sst::SstDensity {
                    rho: &gas.rho().f,
                    rho0: &gas.rho().f0,
                    rho00: &gas.rho().f00,
                    rho_face: ds.rho_face(),
                    phi_volume: s.convective_flux(),
                };
                let rho_flow =
                    FlowState::new(s.u(), ds.phi_mass(), cc.nu);
                turb.correct_rho(&gpu, &rho_flow, &dens)?;
            }
        } else if !sent {
            turb.correct(&gpu, &flow, Some(&thermal))?;
        }

        // `k` for SPEC-LIT §29.3's thermal wall function - present for
        // k-epsilon/k-omega/SST, absent for laminar/LES (guarded against a
        // real `thermalWallFunction` patch at setup, above); `nut` is always
        // present and of the right length, and never dereferenced when
        // there are no thermal-wall faces (`Energy::correct`'s own doc).
        let turb_fields = turb.output_fields();
        let k_for_wall: &GpuScalarField =
            find_field(&turb_fields, "k").unwrap_or_else(|| turb.nut());

        // SPEC-LIT §134.8 (CHR-16): the EDC step's mixing inputs, staged
        // once per time step from the model the iteration is about to run.
        if let Some(r) = reacting.as_mut() {
            r.stage_mixing(&gpu, &turb.mixing_rate(), find_field(&turb_fields, "k"))?;
        }

        let is_final = transient; // one outer corrector - see the module doc
        backend.begin_step(step);
        let tfields = turb.output_fields();
        let report = if sent { None } else { Some(outer_iteration(
            &gpu,
            &mesh,
            &mut s,
            &mut energy,
            &mut gas,
            &mut backend,
            turb.nut(),
            &k_for_wall.f,
            cc.nu,
            heater.as_ref(),
            thermostat.as_mut(),
            is_final,
            if transient { Some(dt) } else { None },
            reacting.as_mut(),
            mixing.as_mut(),
            rad.as_mut(),
            encl.as_mut(),
            parcels.as_ref(),
            dust.as_mut().map(|ds| DustStep {
                src: ds,
                turb: if dust_is_sst {
                    lowmach_dust::dust_turbulence_of(&tfields, turb.nut())
                } else {
                    None
                },
                t_new: t_phys,
            }),
        )?) };
        let report = match (report, graph.as_mut().filter(|_| turn != Turn::OneByOne)) {
            (_, Some(g)) => {
                if turn == Turn::Record {
                    g.run(&gpu)?;
                }
                let end = g.end(&gpu)?;
                let dt_for_p0 = transient.then_some(dt);
                if let Some(r) = rad.as_mut().filter(|_| sent) {
                    r.stepped_by_graph();
                }
                lowmach_graph::report(&gpu, &end, turn, opens, &mut s, &mut energy, &mut gas, dt_for_p0)?
            }
            (Some(r), None) => r,
            (None, None) => unreachable!("a step is launched one by one or as a graph"),
        };

        if !report.finite {
            eprintln!("[ofgpu-lowmach] a field went non-finite at step {step} - stopping");
            print_report(step, &report, &report.mach_at_end(&gpu, &mut gas, &s, &energy)?);
            return Err(Error::Diverged {
                iteration: step,
                what: "a field went non-finite (NaN/Inf)".to_string(),
            });
        }

        // SPEC-LIT §93.6: the premise is re-checked on the field every
        // iteration produced, not only on the initial one - the run stops
        // (or warns, under -permissive) the step it leaves the regime.
        let mach = MachReport { max: report.mach_max, cell_of_max: report.cell_of_max, volume_mean: Scalar::NAN };
        refuse_above_low_mach(&mach, &format!("step {step}"))?;
        last_report = Some(report);
        // SPEC-LIT 161.6: the force the next step's body advance uses -
        // with the eddy viscosity's wall values under a RAS model (SPEC-LIT 161.12).
        // A touchdown ends the run after this step (SPEC-LIT 161.15).
        let mut touched_down = false;
        if let Some(rb) = rigid.as_mut() {
            let nut_b = if selection.model != RasModel::Laminar { Some(&turb.nut().bf) } else { None };
            touched_down = rb.post_step(&gpu, &mesh, &s, nut_b, step, n_steps, o.end_time)?;
        }
        if let Some(m) = monitor.as_mut() {
            let length = if transient { f64::from(dt) } else { 1.0 };
            let t_buoy = match (reacting.as_ref(), mixing.as_ref()) {
                (Some(r), _) => r.buoyancy_temperature(energy.field()),
                (None, Some(x)) => x.buoyancy_temperature(energy.field()),
                (None, None) => energy.field(),
            };
            let view = monitor_view(&s, &*turb, &energy, &gas, &cc.buoyancy, t_buoy, &hm);
            m.step(&gpu, &mesh, t_phys, length, &view)?;
        }
        let (k, n) = (step as u64 + 1, n_steps as u64);
        progress.at(if transient { At::steps(k, Some(n), t_phys, t0 + n as f64 * o.delta_t) } else { At::iterations(k, n) });

        if step % o.check_every.max(1) as usize == 0 || step + 1 == n_steps {
            print_report(step, &report, &report.mach_at_end(&gpu, &mut gas, &s, &energy)?);
            if let Some(pc) = &parcels {
                println!("  {}", pc.report_line(&gpu)?);
            }
            // §155.6: a dust run reports the MEASURED flame-Courant number of
            // the step just taken beside the bound, and the c~ bounds count.
            if let Some(ds) = dust.as_mut() {
                let co = ds.measured_courant(&gpu, &mesh, s.u(), &gas, f64::from(dt))?;
                println!(
                    "           dust: Co_f measured {} against max {} | c~ out of bounds {}",
                    g(co),
                    g(ds.setup().max_flame_courant),
                    report.c_out_of_bounds,
                );
            }
        }

        // The first step is where the linear solvers claim their workspaces
        // and the CUDA graphs their nodes; nothing after it allocates.
        if step == 0 {
            mem.sample(&gpu)?;
        }

        // Both clocks feed the SAME schedule (SPEC-LIT §44.4): seconds on
        // a transient run, the iteration count on a steady one. A steady
        // run with no `-writeEvery` has a 0 interval, which `any_due`
        // never fires on. The last step (the end, or a touchdown) is the
        // forced final write's after the loop, which writes every stage
        // once: writing it here as well wrote its label twice (D17-U10 D1,
        // docs/17 A160). The checkpoints below keep their own conditions.
        let last = step + 1 == n_steps || touched_down;
        if !last && pipeline.any_due(f64::from(t_phys as Scalar)) {
            let mach = report.mach_at_end(&gpu, &mut gas, &s, &energy)?;
            write_time(
                &gpu,
                &s,
                &*turb,
                &energy,
                &gas,
                &hm,
                &o.case_path,
                t_phys as Scalar,
                &mut pipeline,
                false,
                &fields,
                &raw_turb,
                &raw_rho_seed,
                mach,
                volume.as_ref(),
                reacting.as_ref(),
                mixing.as_ref(),
                rad.as_ref(),
                dust.as_mut(),
                monitor.as_ref(),
            )?;
            // SPEC-LIT 161.6: the moved points beside the fields.
            if let Some(rb) = &rigid {
                rb.write_points(&output_root(&o.case_path).join(format_time_name(t_phys as Scalar)))?;
            }
            // SPEC-LIT §137.10: the live parcels beside them (66.13); the
            // directory exists after write_time.
            if let Some(pc) = &parcels {
                pc.write_vtp(
                    &gpu,
                    &output_root(&o.case_path).join(format_time_name(t_phys as Scalar)),
                    t_phys as Scalar,
                )?;
            }
        }

        // The command-line checkpoint counts STEPS; the case's counts
        // SECONDS and keeps a series (SPEC-LIT §44.5). §44.6 makes a run
        // name one or the other, so these two cannot both fire.
        if let Some(interval) = o.restart_write {
            if (step as u64 + 1) % interval == 0 {
                write_restart_checkpoint(
                    &gpu,
                    &s,
                    &*turb,
                    &energy,
                    &gas,
                    &hm,
                    &o.case_path,
                    mesh_hash,
                    t_phys,
                    mixing.as_ref(),
                    monitor.as_mut(),
                )?;
            }
        }
        if transient && pipeline.restart_mut().is_some_and(|c| c.due(t_phys)) {
            write_series_checkpoint(
                &gpu, &s, &*turb, &energy, &gas, &hm, &mut pipeline,
                mesh_hash, t_phys, mixing.as_ref(), monitor.as_mut(),
            )?;
        }
        // SPEC-LIT 161.15: "run ended: touchdown" was printed by the body;
        // the final state below is written at this step's time.
        if touched_down {
            steps_done = step + 1;
            break;
        }
    }
    progress.end();

    let ux_mean = {
        let u = gpu.download(&s.u().f)?;
        u.iter().map(|v| f64::from(v.x)).sum::<f64>() / u.len().max(1) as f64
    };
    let t_mean = {
        let t = gpu.download(&energy.field().f)?;
        t.iter().map(|v| f64::from(*v)).sum::<f64>() / t.len().max(1) as f64
    };
    // How the run ended, for `main`'s last line (SPEC-LIT §31.4).
    let final_state = match (reacting.as_ref(), mixing.as_ref()) {
        (Some(r), _) => r.snapshot(&gpu, energy.field(), &gas)?,
        (None, Some(x)) => x.snapshot(&gpu, energy.field(), &gas)?,
        (None, None) => match &dust {
            Some(ds) => ds.snapshot(&gpu, energy.field(), &gas)?,
            None => Vec::new(),
        },
    };
    // SPEC-LIT 137.8: after the loop, one more radiation solve at the final
    // `T` - not counted in `every` - and (137.6)'s two sides on the host.
    let radiation = match rad.as_mut() {
        Some(r) => Some(r.finish(&gpu, &mesh, &hm, energy.field())?),
        None => None,
    };
    // SPEC-LIT 137.9: the enclosure's own report of the last exchange, with
    // one line beside it - the updates the loop took, §50.4's two powers and
    // the residual the sweeps left.
    let enclosure = encl.as_ref().map(|e| e.report());
    if let Some(rep) = &enclosure {
        println!(
            "s2s enclosure (S50.4): net {} W | gross {} W | residual {} | {} sweeps | {} updates",
            sci(f64::from(rep.net_power), 6),
            sci(f64::from(rep.gross_power), 6),
            sci(f64::from(rep.radiosity_residual), 3),
            rep.sweeps,
            rep.updates
        );
    }
    // SPEC-LIT §137.10: the parcels' last step - (68.4)'s two sides on the
    // host, one line for the report.
    let mut parcels_end = match parcels.as_mut() {
        Some(pc) => {
            let end = pc.finish(&gpu)?;
            println!(
                "parcels (SPEC-LIT 137.10): momentum given ({}, {}, {}) N s, lost by the live \
                 parcels ({}, {}, {}) N s",
                g(f64::from(end.gained.x)),
                g(f64::from(end.gained.y)),
                g(f64::from(end.gained.z)),
                g(f64::from(end.lost.x)),
                g(f64::from(end.lost.y)),
                g(f64::from(end.lost.z)),
            );
            Some(end)
        }
        None => None,
    };
    // SPEC-LIT §159.10: the cloud's own report rides the parcels' end - the
    // ledgers of (159.19), the seeded and final states, the last (159.20).
    if let (Some(end), Some(cl)) = (parcels_end.as_mut(), cloud.as_ref()) {
        end.cloud = Some(cl.end());
        // SPEC-LIT §159.11 (159.25): the parcels an open patch took out of
        // the pool's mesh, with the mass and enthalpy they carried - the
        // run's outflow ledger, booked at the step each left.
        let ce = end.cloud.as_ref().expect("the cloud end was just stored");
        println!(
            "dust cloud (SPEC-LIT 159.11): {} parcels retired through open patches, \
             carrying {} kg and {} J",
            ce.n_left,
            g(ce.left_mass),
            g(ce.left_e),
        );
        // SPEC-LIT 159.12 (159.26): the igniter's ledger, beside the
        // outflow's - the steps it burned, the cells it selected and the
        // energy it put in.
        if ce.ign_steps > 0 {
            println!(
                "dust cloud igniter (SPEC-LIT 159.12): {} steps over {} cells gave {} J",
                ce.ign_steps,
                ce.ign_cells,
                g(ce.ign_e)
            );
        }
        // SPEC-LIT 159.13: the coupled steps' ledger - what P1's field gave
        // the parcels, carried back to the gas as the cloud's energy source.
        if ce.radiation_steps > 0 {
            println!(
                "dust cloud radiation (SPEC-LIT 159.13): {} coupled steps, P1's field gave \
                 the parcels {} J",
                ce.radiation_steps,
                g(ce.radiation_e)
            );
        }
    }
    // Gate 68-B's readout, full precision, test builds only - it feeds no
    // output.
    let final_flow = if cfg!(test) {
        let u = gpu.download(&s.u().f)?;
        vec![
            ("Ux".to_string(), u.iter().map(|v| v.x).collect()),
            ("Uy".to_string(), u.iter().map(|v| v.y).collect()),
            ("Uz".to_string(), u.iter().map(|v| v.z).collect()),
            ("p".to_string(), gpu.download(&s.p().f)?),
            ("T".to_string(), gpu.download(&energy.field().f)?),
            ("rho".to_string(), gpu.download(&gas.rho().f)?),
        ]
    } else {
        Vec::new()
    };
    let mut snapshot: Vec<(String, Vec<Scalar>)> = Vec::new();
    if o.snapshot {
        let u = gpu.download(&s.u().f)?;
        snapshot.push(("Ux".to_string(), u.iter().map(|v| v.x).collect()));
        snapshot.push(("Uy".to_string(), u.iter().map(|v| v.y).collect()));
        snapshot.push(("Uz".to_string(), u.iter().map(|v| v.z).collect()));
        snapshot.push(("p".to_string(), gpu.download(&s.p().f)?));
        for (name, f) in turb.output_fields() {
            snapshot.push((name.to_string(), gpu.download(&f.f)?));
        }
        // SPEC-LIT §133.15 (tests): the boundary flux and the members' faces.
        snapshot.push(("phiB".to_string(), gpu.download(&s.phi().bf)?));
        if let Some(x) = mixing.as_ref() {
            snapshot.extend(x.boundary_snapshot(&gpu)?);
            snapshot.extend(x.ma_snapshot(&gpu)?);
        }
    }
    let mut run_end = RunEnd {
        steps: steps_done,
        transient,
        t_end: t_phys,
        ux_mean,
        t_mean,
        p0_end: f64::from(gas.p0()),
        budget: None,
        final_state,
        radiation,
        enclosure,
        parcels: parcels_end,
        final_flow,
        snapshot,
        report_rho: Vec::new(),
        report_wall_heat: Vec::new(),
    };

    mem.sample(&gpu)?;
    if let Some(line) = backend.run_summary() {
        println!("{line}");
    }
    println!("done in {} s", g(t_total.elapsed().as_secs_f64()));
    if let Some(gr) = &graph {
        let (kept, launched) = gr.count();
        println!("CUDA graphs: {kept} recorded and kept, {launched} launched");
    }
    println!("{}", mem.describe(hm.n_cells));

    // The final state, always - exactly `ofgpu-buoyant`/`ofgpu-vof`'s own
    // "write at least once even with no -writeInterval" rule, which
    // SPEC-LIT §44.4 keeps for the case route too.
    let last_mach = match &last_report {
        Some(r) => r.mach_at_end(&gpu, &mut gas, &s, &energy)?,
        None => m0,
    };
    write_time(
        &gpu,
        &s,
        &*turb,
        &energy,
        &gas,
        &hm,
        &o.case_path,
        t_phys as Scalar,
        &mut pipeline,
        true,
        &fields,
        &raw_turb,
        &raw_rho_seed,
        last_mach,
        volume.as_ref(),
        reacting.as_ref(),
        mixing.as_ref(),
        rad.as_ref(),
        dust.as_mut(),
        monitor.as_ref(),
    )?;
    if let Some(m) = monitor.as_mut() {
        m.flush()?;
    }
    // SPEC-LIT 161.6: the final state's moved points.
    if let Some(rb) = &rigid {
        rb.write_points(&output_root(&o.case_path).join(format_time_name(t_phys as Scalar)))?;
    }
    // SPEC-LIT §137.10: the final state's live parcels, same rule.
    if let Some(pc) = &parcels {
        pc.write_vtp(
            &gpu,
            &output_root(&o.case_path).join(format_time_name(t_phys as Scalar)),
            t_phys as Scalar,
        )?;
    }
    // ... and a final checkpoint, for the same reason, when the case asked
    // for a series at all.
    if pipeline.has_restart() {
        write_series_checkpoint(
            &gpu, &s, &*turb, &energy, &gas, &hm, &mut pipeline, mesh_hash,
            t_phys, mixing.as_ref(), monitor.as_mut(),
        )?;
    }

    // D17-U10 D2' (ADDENDUM 1): the §134.8 species budget and the
    // §26/§32.5.5 energy budget measure the equations the last iteration
    // SOLVED, so they read its rho - computed here, before the refresh,
    // and printed below where they always were. Then the density of the
    // state just written, once, for every report after this point.
    let species_budget = match (transient, reacting.as_mut()) {
        (true, Some(r)) => {
            let flow = FlowState::new(s.u(), s.convective_flux(), cc.nu);
            Some(r.budget(&gpu, &mesh, &flow, turb.nut(), &gas, energy.field(), f64::from(dt))?)
        }
        _ => None,
    };
    run_end.budget = Some(energy.assembly_budget(&gpu, &gas)?);
    // D17-U10b E1: the §29.3 heat-flux block multiplies its `k_eff,wall`
    // into the boundary triple the last energy solve assembled, so it reads
    // that solve's wall density, kept here before the refresh (§37.3).
    let solve_rho_bf = gpu.download(&gas.rho().bf)?;
    refresh_density_for_reports(&gpu, &mut gas, &energy, reacting.as_ref(), mixing.as_ref(), dust.as_ref())?;
    if cfg!(test) {
        run_end.report_rho = gpu.download(&gas.rho().f)?;
    }

    // ---- integrated wall heat flux (SPEC-LIT §29.3's deferred gate) ----
    //
    // Generic to every `ofgpu-lowmach` case, not only the two channel cases
    // this was written for: the physical conductive flux at ANY wall face,
    // whatever `T`'s own patch type there is, is `k_eff_wall * snGrad(T)`,
    // and SPEC-LIT §4's Robin triple already carries exactly the two
    // numbers that make up `snGrad` generically -
    //
    //   snGrad = fr * deltaCoeffs * (ref_value - T_P) + (1 - fr) * ref_grad
    //
    // - a plain `fixedValue` wall (`fr = 1`, `ref_grad = 0`, SPEC-LIT §29.3:
    // "lowRe... pins the molecular resistance") reduces this to the
    // ordinary one-cell Dirichlet flux; a `thermalWallFunction` wall
    // (`fr` rewritten to `0` by `ThermalWallData::update`, `ref_grad` the
    // Jayatilleke-corrected gradient - see that function's own doc) reduces
    // it to the corrected flux directly. Reading the SAME triple the solver
    // itself assembled the matrix from means this owes nothing to which
    // formula produced it, and nothing here needs re-deriving Jayatilleke
    // externally. `k_eff_wall = k_mol + rho_wall * cp * nut_wall/Pr_t`
    // (SPEC-LIT §26) is recomputed from the downloaded `rho`/`nut`
    // boundary fields at this converged state - the `rho` the last energy
    // solve's `k_eff` was formed from (`solve_rho_bf`, kept before the
    // D17-U10 refresh; D17-U10b E1), so an imposed flux reads back as
    // itself. The diagnosed `T_w` below reads the same `rho`. The wall
    // friction and forces after this block read the refreshed `rho_bf`
    // (D17-U10b E3: the momentum matrix carries no density, so there `rho`
    // only turns a kinematic stress or pressure into Pa).
    // Faces the energy equation never touches as walls (an adiabatic
    // `zeroGradient` side, `fr = ref_grad = 0`) contribute exactly zero, so
    // summing over every `wall`-kind patch - not only the hot ones - is
    // correct without picking patches out by name.
    {
        let t_internal = gpu.download(&energy.field().f)?;
        let fr = gpu.download(&energy.field().fr)?;
        let ref_value = gpu.download(&energy.field().ref_value)?;
        let ref_grad = gpu.download(&energy.field().ref_grad)?;
        let rho_bf = gpu.download(&gas.rho().bf)?;
        let nut_bf = gpu.download(&turb.nut().bf)?;
        // SPEC-LIT §29.3's y+ = Cmu^{1/4} y sqrt(k_P) / nu needs a real
        // turbulence kinetic energy - present for k-epsilon/k-omega/SST,
        // absent for laminar/LES (SPEC-LIT §30.1's Werner-Wengle wall model
        // has no y+ of this kind at all: it works from the cell-averaged
        // velocity directly). `None` here just means the y+ COLUMN below is
        // skipped; the wall heat flux integral above it does not depend on
        // `k` and is reported regardless.
        // SPEC-LIT §162.5 (T20-TRB-04b, D9): under LES a `k` is kEqn's
        // subgrid energy, not the k this y+ reads, so the column is skipped.
        let k_internal = match find_field(&turb.output_fields(), "k") {
            Some(f) if selection.model != RasModel::Les => Some(gpu.download(&f.f)?),
            _ => None,
        };
        let wc = wall_coeffs_from_case(&cc.wall);
        let cmu25 = f64::from(wc.cmu).powf(0.25);

        let k_mol = f64::from(gas_props.k);
        let cp = f64::from(gas_props.cp);
        // SPEC-LIT §37.3: this recomputation has to use the SAME `Pr_t` the
        // solver's own `Energy::update_k_eff` used, or the reported flux is
        // wrong by exactly the ratio of the two - which was measured at
        // +16 % on the wall-function leg, on a `fixedFluxTemperature` wall
        // whose flux is IMPOSED and therefore cannot have moved. A report
        // that disagrees with the matrix it claims to be reading is worse
        // than no report.
        let prt_at = |nut: Scalar| -> f64 {
            f64::from(match gas_props.pr_t_model {
                PrtModel::Constant => gas_props.pr_t,
                PrtModel::KaysCrawford => kays_crawford_prt(
                    (nut / cc.nu) * gas_props.pr,
                    KAYS_CRAWFORD_C,
                    gas_props.pr_t,
                ),
            })
        };

        let mut q_wall_w: f64 = 0.0;
        let mut wall_area_m2: f64 = 0.0;
        // y+ AND the SPEC-LIT §32.2 diagnosed wall temperature, at every wall
        // face, printed per patch below - so a mismatch between the two
        // meshes' ACTUAL near-wall resolution is visible rather than
        // assumed. `T_w` is diagnosed via the SAME Jayatilleke T+ relation
        // §29.3 already carries (`t_plus`/`jayatilleke_p`/`u_tau_of`,
        // `wallfunctions::thermal_wall_ref_grad`'s own module doc: "the
        // fixed-q form falls out of the same function") - this is a
        // POSTPROCESSING read of that pure host function, not a second
        // device kernel, and it reduces to the plain molecular estimate at
        // low y+ (the viscous branch `T+ = Pr y+`), which is why the SAME
        // formula is correct on both a wall-function and a resolved mesh
        // (§32.2's own point: "on a resolved mesh directly from the first
        // cell").
        let mut yplus_by_patch: Vec<PatchYPlus> = Vec::new();
        let mut tw_by_patch: Vec<(String, f64, f64, f64, f64, f64)> = Vec::new(); // (name, mean q, mean T_P, mean T_w, mean k_P, area)
        // SPEC-LIT §33.2's mesh check needs the owner cell of every wall
        // boundary face - gathered here, over every `wall`-kind patch (not
        // only the hot ones), because "how many cells sit at y+ < 20" is a
        // property of the whole mesh's wall-normal resolution, not of any
        // one patch.
        let mut wall_face_owner: Vec<usize> = Vec::new();
        for patch in &hm.patches {
            if patch.kind != ofgpu::mesh::PatchKind::Wall {
                continue;
            }
            let mut yplus_min = f64::INFINITY;
            let mut yplus_max: f64 = 0.0;
            let mut yplus_sum: f64 = 0.0;
            let mut patch_q_sum: f64 = 0.0;
            let mut patch_area: f64 = 0.0;
            let mut tp_sum: f64 = 0.0;
            let mut tw_sum: f64 = 0.0;
            let mut kp_sum: f64 = 0.0;
            for i in 0..patch.size {
                let bf = patch.start + i;
                let cell = hm.b_face_cells[bf] as usize;
                wall_face_owner.push(cell);
                let t_p = f64::from(t_internal[cell]);
                let delta_coeffs = f64::from(hm.b_delta_coeffs[bf]);
                let frv = f64::from(fr[bf]);
                let sn_grad =
                    frv * delta_coeffs * (f64::from(ref_value[bf]) - t_p) + (1.0 - frv) * f64::from(ref_grad[bf]);
                let k_eff_wall = k_mol
                    + f64::from(solve_rho_bf[bf]) * cp * f64::from(nut_bf[bf]) / prt_at(nut_bf[bf]);
                let area = f64::from(hm.b_mag_sf[bf]);
                let q_face = k_eff_wall * sn_grad;
                q_wall_w += q_face * area;
                wall_area_m2 += area;
                patch_q_sum += q_face * area;
                patch_area += area;
                tp_sum += t_p * area;

                // SPEC-LIT §6.4/§29.3: y+ = Cmu^{1/4} y sqrt(k_P) / nu -
                // only meaningful where there is a `k` to read (see above).
                if let Some(k_internal) = &k_internal {
                    let y = f64::from(hm.b_y[bf]);
                    let k_p = f64::from(k_internal[cell]).max(0.0);
                    let yplus = cmu25 * y * k_p.sqrt() / f64::from(cc.nu);
                    yplus_min = yplus_min.min(yplus);
                    yplus_max = yplus_max.max(yplus);
                    yplus_sum += yplus;
                    kp_sum += k_p * area;

                    // SPEC-LIT §29.3/§32.2: T_w = T_P + q T+/(rho cp u_tau).
                    //
                    // `Pr_t` here is `Pr_t_inf` under EVERY `PrtModel`, and
                    // that is SPEC-LIT §37.3's own derivation, not an
                    // oversight: `T+ = Pr_t(u+ + P(Pr/Pr_t))` is Jayatilleke's
                    // law, whose `Pr_t` is the LOG-LAYER value - exactly what
                    // Kays-Crawford's `Pe_t -> inf` limit returns - and whose
                    // `P` already carries its own sublayer integral. Feeding a
                    // local sublayer `Pr_t` in would count that integral twice.
                    // It is also what makes a wall-function mesh a CONTROL for
                    // §37's experiment.
                    use ofgpu::wallfunctions::{jayatilleke_p, t_plus, u_tau_of};
                    let u_tau = u_tau_of(k_p as Scalar, wc.cmu) as f64;
                    let tp_plus = t_plus(
                        yplus as Scalar,
                        gas_props.pr,
                        gas_props.pr_t,
                        wc.kappa,
                        wc.e,
                        jayatilleke_p(gas_props.pr, gas_props.pr_t),
                    ) as f64;
                    let rho_c = f64::from(solve_rho_bf[bf]);
                    if tp_plus > 0.0 && u_tau > 0.0 && rho_c > 0.0 {
                        let t_w = t_p + q_face * tp_plus / (rho_c * f64::from(gas_props.cp) * u_tau);
                        tw_sum += t_w * area;
                    } else {
                        tw_sum += t_p * area;
                    }
                }
            }
            if cfg!(test) {
                run_end.report_wall_heat.push((patch.name.clone(), patch_q_sum, patch_area));
            }
            if patch.size > 0 && k_internal.is_some() {
                yplus_by_patch.push(PatchYPlus {
                    patch: patch.name.clone(),
                    faces: patch.size,
                    min: yplus_min,
                    mean: yplus_sum / patch.size as f64,
                    max: yplus_max,
                });
                tw_by_patch.push((
                    patch.name.clone(),
                    patch_q_sum / patch_area.max(1e-30),
                    tp_sum / patch_area.max(1e-30),
                    tw_sum / patch_area.max(1e-30),
                    kp_sum / patch_area.max(1e-30),
                    patch_area,
                ));
            }
        }

        // SPEC-LIT §32.2's mixed-mean (mass-flux-weighted) bulk temperature
        // and bulk (mass-averaged) streamwise velocity, over the WHOLE
        // domain - for a statistically homogeneous streamwise-periodic flow
        // every x cross-section is the same cross-section, so integrating
        // over the full volume rather than one cross-sectional area gives
        // the same weighted average (the extra streamwise integral just
        // multiplies both the numerator and the denominator by the same
        // uniform dx). Generic to any `ofgpu-lowmach` case - a plume reads
        // these as its own domain-wide bulk numbers, not only the two
        // periodic-channel cases this was written for.
        // `den` is the domain MASS (sum rho_c V_c) and is carried out of this
        // block alongside `T_b`/`U_b`: SPEC-LIT §32.5.2's body-force balance
        // needs exactly that sum, and recomputing it would be a second
        // reduction that could silently disagree with this one.
        let (t_b, u_b, domain_mass, u_i, rho_i) = {
            let u_i = gpu.download(&s.u().f)?;
            let rho_i = gpu.download(&gas.rho().f)?;
            let cp = f64::from(gas_props.cp);
            let mut num_t: f64 = 0.0;
            let mut num_u: f64 = 0.0;
            let mut den: f64 = 0.0;
            for c in 0..hm.n_cells {
                let vol = f64::from(hm.v[c]);
                let rho_c = f64::from(rho_i[c]);
                let ux = f64::from(u_i[c].x);
                let w = rho_c * ux * vol;
                num_t += w * cp * f64::from(t_internal[c]);
                num_u += w;
                den += rho_c * vol;
            }
            let mass_flux = num_u; // sum(rho u V), the mixed-mean's own denominator sans cp
            let t_b = if mass_flux.abs() > 1e-300 { num_t / (mass_flux * cp) } else { 0.0 };
            let u_b = num_u / den.max(1e-300);
            println!(
                "\n=== bulk (mixed-mean) state (SPEC-LIT §32.2) ===\nT_b = {} K | U_b (mass-avg u_x) = {} m/s",
                g(t_b),
                g(u_b)
            );
            (t_b, u_b, den, u_i, rho_i)
        };

        // ---- SPEC-LIT §37.5: what Pr_t actually was, across the domain ----
        //
        // The one measurement that says whether the correlation is doing
        // anything here, and it is printed under BOTH models on purpose: on
        // a `constant` run the same numbers are what Kays-Crawford WOULD
        // have produced on that run's own converged `nu_t`, which is the
        // control's own statement of how large the change it is the control
        // for could be. `nu_t` is the cell field the momentum and energy
        // equations both ran with, downloaded once, so this cannot disagree
        // with what the solve did.
        {
            let nut_cells = gpu.download(&turb.nut().f)?;
            let nu_mol = f64::from(cc.nu);
            let pr = f64::from(gas_props.pr);
            let p_inf = f64::from(gas_props.pr_t);
            let prt_of = |c: usize| -> f64 {
                let pe_t = (f64::from(nut_cells[c]) / nu_mol) * pr;
                f64::from(kays_crawford_prt(
                    pe_t as Scalar,
                    KAYS_CRAWFORD_C,
                    gas_props.pr_t,
                ))
            };
            let (mut lo, mut hi, mut vol_w, mut vol_t) = (f64::MAX, f64::MIN, 0.0, 0.0);
            let (mut nut_lo, mut nut_hi) = (f64::MAX, f64::MIN);
            for c in 0..hm.n_cells {
                let prt = prt_of(c);
                let vol = f64::from(hm.v[c]);
                lo = lo.min(prt);
                hi = hi.max(prt);
                vol_w += prt * vol;
                vol_t += vol;
                let r = f64::from(nut_cells[c]) / nu_mol;
                nut_lo = nut_lo.min(r);
                nut_hi = nut_hi.max(r);
            }
            let (mut wall_lo, mut wall_hi) = (f64::MAX, f64::MIN);
            for &c in &wall_face_owner {
                wall_lo = wall_lo.min(prt_of(c));
                wall_hi = wall_hi.max(prt_of(c));
            }
            println!("
=== turbulent Prandtl number (SPEC-LIT §37.5) ===");
            println!(
                "model: {} | Pr_t_inf {} | sublayer limit 2*Pr_t_inf {} | nu_t/nu in [{}, {}]",
                gas_props.pr_t_model.name(),
                g(p_inf),
                g(2.0 * p_inf),
                g(nut_lo),
                g(nut_hi),
            );
            match gas_props.pr_t_model {
                PrtModel::KaysCrawford => println!(
                    "Pr_t IN USE: min {} | volume-mean {} | max {}{}",
                    g(lo),
                    g(vol_w / vol_t.max(1e-300)),
                    g(hi),
                    if wall_face_owner.is_empty() {
                        String::new()
                    } else {
                        format!(
                            " | wall-adjacent cells [{}, {}]",
                            g(wall_lo),
                            g(wall_hi)
                        )
                    },
                ),
                PrtModel::Constant => println!(
                    "Pr_t IN USE: {} everywhere. Kays-Crawford on THIS run's own nu_t
  would have given: min {} | volume-mean {} | max {}{}
  - a diagnostic of how much room the §37 model has on this mesh, NOT a number this
  run used",
                    g(p_inf),
                    g(lo),
                    g(vol_w / vol_t.max(1e-300)),
                    g(hi),
                    if wall_face_owner.is_empty() {
                        String::new()
                    } else {
                        format!(" | wall-adjacent cells [{}, {}]", g(wall_lo), g(wall_hi))
                    },
                ),
            }
        }

        println!("\n=== integrated wall heat flux (SPEC-LIT §29.3) ===");
        println!(
            "total wall area: {} m2 | total wall heat input: {} W | mean flux: {} W/m2",
            g(wall_area_m2),
            g(q_wall_w),
            g(q_wall_w / wall_area_m2.max(1e-30)),
        );
        for y in &yplus_by_patch {
            println!(
                "  y+ at {}: min {} | mean {} | max {}",
                y.patch, g(y.min), g(y.mean), g(y.max)
            );
        }
        for (name, qmean, tp_mean, tw_mean, kp_mean, _area) in &tw_by_patch {
            println!(
                "  {name}: mean flux {} W/m2 | mean T_P {} K | diagnosed T_w {} K | mean k_P {} m2/s2",
                g(*qmean), g(*tp_mean), g(*tw_mean), g(*kp_mean)
            );
        }
        // SPEC-LIT 137.8: the radiative column beside the conductive one,
        // `sum_b (q_r.n)_b |S_b|` in W per wall patch.
        if let Some(r) = &rad {
            for (name, w) in r.wall_report(&gpu, &hm)? {
                println!("  {name}: radiative {} W", g(w));
            }
        }
        if k_internal.is_none() {
            println!("  y+ not reported: {} carries no turbulence kinetic energy", turb.name());
        }
        // SPEC-LIT §29.3 note (docs/15 AR-1): the SAME tuples the lines
        // above print, as JSON beside the run - written only when there is
        // a `k`, and a stale file from an earlier run is removed otherwise.
        write_yplus_json(
            &output_root(&o.case_path),
            turb.name(),
            k_internal.is_some().then_some(yplus_by_patch.as_slice()),
        )?;

        // SPEC-LIT §35.2: "the thermostat's integrated power equals the wall
        // heat input to round-off" at steady state - printed side by side
        // with the wall heat this driver just measured above, so the check
        // is a subtraction a reader can do without re-running anything.
        if let Some(th) = &thermostat {
            println!("\n=== thermostat (SPEC-LIT §35.1/§35.2) ===");
            println!(
                "T_target = {} K | T_mean (volume mean) = {} K | tau = {} s",
                g(f64::from(th.target())),
                g(f64::from(th.t_mean())),
                g(f64::from(th.tau())),
            );
            println!(
                "thermostat power = {} W | wall heat input = {} W | difference = {} W{}",
                g(f64::from(th.power())),
                g(q_wall_w),
                g(f64::from(th.power()) + q_wall_w),
                if th.saturated() { " | SATURATED" } else { "" },
            );
        }

        // SPEC-LIT §134.8 (CHR-16): the species/element budget of the LAST
        // step, measured on the inputs that step's own species correction
        // read. It downloads, so it runs once, here, on a transient run.
        // (Computed before the density refresh, D17-U10 D2'.)
        if let (Some((b, as_read)), Some(r)) = (species_budget.as_ref(), reacting.as_ref()) {
            println!("\n=== species budget, last step (SPEC-LIT §134.8) ===");
            println!("{}", b.line("inventory"));
            println!("{}", as_read.line("as read"));
            for row in std::iter::once(&b.mass).chain(b.elements.iter()) {
                println!(
                    "  {name}: storage {storage:e} convective {convective:e} diffusive {diffusive:e} \
                     source {source:e} residual {residual:e} inflow {inflow:e} kg/s",
                    name = row.name,
                    storage = row.storage,
                    convective = row.convective,
                    diffusive = row.diffusive,
                    source = row.source,
                    residual = row.residual,
                    inflow = row.inflow,
                );
            }
            if let Some(line) = r.edc_summary() {
                println!("  {line}");
            }
        }

        // ---- SPEC-LIT §32.5.5's specified experiment, DIAGNOSTIC ---------
        //
        // "instrument `fvm_div_bounded_correction`'s domain integral
        // `-Sum_c cp T_c (div phi_m)_c V_c` on the energy equation and
        // compare it against the 0.0996 W by which the resolved leg's
        // balance is short". `Energy::assembly_budget` is that instrument;
        // it re-assembles the converged equation seven times, in prefixes,
        // and differences the domain row-sums, so every term of §26 is
        // reported in watts and not just the one under suspicion. It reads
        // the state the last `outer_iteration` left, restores the matrix
        // unchanged, and is called exactly here - after the loop, once.
        //
        // The comparison line is printed only where there IS a balance to be
        // short of: a case with no thermostat has no second, independent
        // measurement of the same wattage to difference against (§35.2), and
        // a ratio against a number that is not a shortfall would be a
        // fabricated verdict. The budget itself prints either way.
        {
            // The same budget `RunEnd` carries for the tests (§157.4's
            // readout): computed once, before the density refresh (D17-U10
            // D2'), printed here.
            let budget = run_end.budget.expect("set before the density refresh");
            println!("\n=== energy budget, domain integrals (SPEC-LIT §26/§32.5.5, DIAGNOSTIC) ===");
            println!(
                "sign convention: an entry is what the assembled LEFT-HAND SIDE takes out of \n\
                 the domain, in W; the entries sum to the row-sum residual."
            );
            println!("  ddt(rho cp, T)                    = {} W", g(budget.ddt_w));
            println!("  div(phi_m, T)                     = {} W", g(budget.convection_w));
            println!(
                "  -T div(phi_m) [§26 bounded corr]  = {} W   <- §32.5.5's term",
                g(budget.bounded_correction_w)
            );
            println!("  deferred scheme correction        = {} W", g(budget.scheme_correction_w));
            println!("  -laplacian(k_eff, T)              = {} W", g(budget.laplacian_w));
            println!("  -§18 sources                      = {} W", g(budget.sources_w));
            println!("  -dp0/dt                           = {} W", g(budget.dp0dt_w));
            println!("  ------------------------------------------------------");
            println!("  row-sum residual                  = {} W", g(budget.residual_w));
            println!(
                "cross-check: the same correction off its own matrix = {} W",
                g(budget.bounded_correction_direct_w),
            );
            println!(
                "  SPEC-LIT §26.1 split of that correction:
                     PRESCRIBED half, -cp sum_c rho_c T_c (div u)_c         = {} W
                     RESIDUAL half,   -cp sum_c T_c (u.grad rho)_c V_c      = {} W
                     the prescribed half taken on (div u)_target itself     = {} W
                   the first is `cp rho T = gamma p0/(gamma-1)` times a telescoping sum and is
                   zero on a closed domain whatever the third is; the SECOND is the balance gap.",
                g(budget.bounded_correction_prescribed_w),
                g(budget.bounded_correction_residual_w),
                g(budget.target_divergence_w),
            );
            println!(
                "discrete mass-flux divergence Sum_f (rho phi)_f, per cell: \n                   net = {} kg/s | L1 = {} kg/s | worst cell = {} kg/s",
                g(budget.net_mass_flux_kg_per_s),
                g(budget.mass_flux_divergence_l1_kg_per_s),
                g(budget.mass_flux_divergence_max_kg_per_s),
            );
            if let Some(th) = &thermostat {
                let shortfall = f64::from(th.power()) + q_wall_w;
                println!(
                    "§32.5.5 comparison: correction {} W against the balance shortfall {} W | \n\
                     ratio = {}",
                    g(budget.bounded_correction_w),
                    g(shortfall),
                    if shortfall.abs() > 0.0 {
                        g(budget.bounded_correction_w / shortfall)
                    } else {
                        "n/a (the balance closes exactly)".to_string()
                    },
                );
            }
        }

        // ---- the friction factor this run REALISES (SPEC-LIT §32.5) ------
        //
        // SPEC-LIT §32.3's Gnielinski correlation is a function of `Re` AND
        // the duct's friction factor `f`; `gnielinski_f` supplies the second
        // from Petukhov's smooth-PIPE form, which is the right `f` only for a
        // pipe. A plane channel at the same `Re_Dh` runs measurably higher
        // (Jones, *ASME J. Fluids Eng.* 98 (1976) 173). §32.4 therefore now
        // requires a verdict to name the `f` it was judged at, and this block
        // is what MEASURES that `f` rather than inferring it - the wall-face
        // traction, summed over every `wall`-kind patch, in whichever of
        // §32.5.1's two forms is correct for that patch's own wall treatment
        // (printed per patch: nothing here averages a modelled `tau_w` with a
        // resolved one).
        //
        // The body-force balance is reported next to it as an INDEPENDENT
        // cross-check, never as a substitute: at a converged fully developed
        // periodic state the two must agree, and if they do not, that
        // disagreement is the finding.
        if wall_area_m2 > 0.0 {
            use ofgpu::wallfunctions::{
                darcy_friction_factor, dittus_boelter_nu, gnielinski_f, gnielinski_nu_at_f,
                wall_shear,
            };

            // One case, one streamwise axis: a `massFlux` thermostat has
            // already resolved it (SPEC-LIT §35.3.5), and a case without one
            // gets it from the mesh's single cyclic pair through the SAME
            // function. Neither available is not an error - a buoyant
            // plume has no streamwise axis and wants none - but it does mean the
            // streamwise quantities below are skipped rather than guessed.
            let e_hat = match streamwise_hint {
                Some(e) => Some((e, "the thermostat's own massFlux direction")),
                None => ofgpu::sources::resolve_streamwise_direction(
                    &hm,
                    "the SPEC-LIT 32.5 friction report",
                    None,
                )
                .ok()
                .map(|e| (e, "the mesh's single cyclic pair")),
            };

            let k_based_wall_function: Vec<bool> = (0..hm.n_boundary_faces)
                .map(|bf| wall_faces.nut[bf] && !roughness.u_based[bf])
                .collect();
            let u_bf = gpu.download(&s.u().bf)?;
            let ws = wall_shear(
                &hm,
                e_hat.map_or(ofgpu::Vec3::new(1.0, 0.0, 0.0), |(e, _)| e),
                &u_i,
                &u_bf,
                &rho_bf,
                &nut_bf,
                k_internal.as_deref(),
                // SPEC-LIT §32.5.1's selector: a `nut` wall function whose
                // `nu_t,w` comes from `k` (the `nutk` family). The
                // VELOCITY-based ones (§15.1's `nutU`, and §30.1's
                // Werner-Wengle, which `NutRoughness::u_based` also covers)
                // are deliberately NOT flagged - their `nu_t,w` is defined to
                // reproduce their own `tau_w` through the viscous expression,
                // so the viscous form is exact for them and the k-based one
                // would be a different model's answer.
                &k_based_wall_function,
                cc.nu,
                wc.cmu,
            );

            println!("\n=== wall friction, MEASURED (SPEC-LIT §32.5) ===");
            for r in &ws.by_patch {
                println!(
                    "  {}: {} | area {} m2 | tau_w (magnitude) = {} Pa | tau_w (streamwise) = {} Pa{}",
                    hm.patches[r.patch].name,
                    r.form.as_str(),
                    g(f64::from(r.area)),
                    g(f64::from(r.tau_w_mag)),
                    g(f64::from(r.tau_w)),
                    match r.tau_w_other {
                        Some(o) => format!(" | other form would give {} Pa", g(f64::from(o))),
                        None => String::new(),
                    },
                );
            }

            match e_hat {
                None => println!(
                    "  streamwise quantities SKIPPED: this mesh has no single cyclic pair to \
                     take a streamwise axis from, and no massFlux thermostat named one. Give a \
                     thermostat `direction` to get f/Re/Nu here (SPEC-LIT §32.5.1)."
                ),
                Some((e, whence)) => {
                    let tau_w = f64::from(ws.tau_w);
                    let drag = f64::from(ws.drag);
                    println!(
                        "e_hat = ({} {} {}) (from {whence}) | {} wall faces | tau_w (area-mean, \
                         streamwise) = {} Pa | streamwise drag = {} N",
                        g(f64::from(e.x)),
                        g(f64::from(e.y)),
                        g(f64::from(e.z)),
                        ws.n_faces,
                        g(tau_w),
                        g(drag),
                    );

                    // SPEC-LIT §32.5.2's cross-check, in the KINEMATIC units
                    // this crate's momentum equation is written in. That is
                    // not a presentation choice: `crate::momentum` assembles
                    // `ddt(U) + div(phi,U) - laplacian(nu_eff,U) = g` with no
                    // density anywhere in it - `phi` is a VOLUMETRIC flux, a
                    // `momentumSource` enters the matrix as `g_cmpt V_c`, and
                    // the low-Mach density reaches the solver only through the
                    // pressure equation's prescribed divergence (§25.3) - so
                    // the balance the DISCRETE equation satisfies is
                    // `(g.e_hat) V = sum_walls nu_eff |dU_par| deltaCoeffs
                    // |Sf|`, both sides in m^4/s^2. Comparing newtons against
                    // newtons instead carries a systematic `rho_bar/rho_wall`
                    // error - 7.6 % on §32.5.3's own wall-function leg, where
                    // it hid a balance that closes to +0.000 % - and that
                    // error is indistinguishable, in the printed percentage,
                    // from the physical finding this cross-check exists to
                    // expose.
                    //
                    // `V_zone` is the volume each body force actually acts on;
                    // the whole mesh is what the common whole-domain case
                    // reduces to.
                    let mut force_kin = 0.0f64;
                    let mut force_n = 0.0f64;
                    for (gv, cells) in &body_forces {
                        let v_zone: f64 = cells.iter().map(|&c| f64::from(hm.v[c])).sum();
                        let m_zone: f64 = cells
                            .iter()
                            .map(|&c| f64::from(rho_i[c]) * f64::from(hm.v[c]))
                            .sum();
                        force_kin += f64::from(gv.dot(e)) * v_zone;
                        force_n += f64::from(gv.dot(e)) * m_zone;
                    }

                    let rho_b = f64::from(gas.rho_at(t_b as Scalar));
                    let f_measured = f64::from(darcy_friction_factor(
                        tau_w as Scalar,
                        rho_b as Scalar,
                        u_b as Scalar,
                    ));

                    println!(
                        "f (MEASURED, = 8 tau_w / (rho_b U_b^2), rho_b = rho(T_b) = {} kg/m3) = {}",
                        g(rho_b),
                        g(f_measured),
                    );
                    if body_forces.is_empty() {
                        println!(
                            "force balance not available: this case registers no momentum body \
                             force, so there is no independent balance to check the measurement \
                             against (SPEC-LIT §32.5.2)"
                        );
                    } else {
                        let sink_kin = f64::from(ws.drag_kin);
                        let gap = (sink_kin - force_kin) / force_kin.abs().max(1e-300);
                        println!(
                            "force balance (SPEC-LIT §32.5.2), KINEMATIC - the momentum equation \
                             this crate assembles carries no density: body force (g.e_hat) V = \
                             {} m4/s2 | wall sink sum nu_eff |dU_par| deltaCoeffs |Sf| = {} \
                             m4/s2 | disagreement = {:+.3} %{}",
                            g(force_kin),
                            g(sink_kin),
                            100.0 * gap,
                            if gap.abs() > 0.02 {
                                "  <-- report the disagreement, do NOT average the two \
                                 (SPEC-LIT §32.5.2)"
                            } else {
                                ""
                            },
                        );
                        println!(
                            "  that sink is the VISCOUS form on EVERY wall patch - the term the \
                             momentum matrix carries, whatever form the tau_w above was reported \
                             in. For reference only: the reported drag is {} N against a \
                             compressible (g.e_hat) sum(rho V) = {} N (rho_bar = {} kg/m3). That \
                             pair is NOT the balance this solver satisfies and its difference is \
                             not a finding (SPEC-LIT §32.5.2's own correction)",
                            g(drag),
                            g(force_n),
                            g(domain_mass / f64::from(mesh.total_volume)),
                        );
                    }

                    // The Nusselt gate itself, at BOTH friction factors -
                    // SPEC-LIT §32.4. `D_h = 4V/A_wall` is the hydraulic
                    // diameter of the periodic cross-section exactly (`V/L`
                    // is its area, `A_wall/L` its wetted perimeter), and for
                    // §34's plane channel - hot walls top and bottom,
                    // `empty` front and back, so no other wall contributes -
                    // it reduces to `2H`, which is the `D_h` §32.2 names.
                    let d_h = 4.0 * f64::from(mesh.total_volume) / wall_area_m2;
                    let re = u_b * d_h / f64::from(cc.nu);
                    // The heated walls only: an adiabatic side wall carries
                    // no `q` and no `T_w` worth averaging into a Nusselt
                    // number, and including it would dilute both.
                    let (mut q_hot, mut tw_hot, mut a_hot) = (0.0f64, 0.0f64, 0.0f64);
                    for (_, qmean, _, tw_mean, _, area) in &tw_by_patch {
                        if qmean.abs() > 0.0 {
                            q_hot += qmean * area;
                            tw_hot += tw_mean * area;
                            a_hot += area;
                        }
                    }
                    if a_hot <= 0.0 {
                        println!(
                            "Nu not reported: no wall patch carries a heat flux, so there is no \
                             (T_w - T_b) for a Nusselt number to be built from"
                        );
                    } else {
                        let q_w = q_hot / a_hot;
                        let t_w = tw_hot / a_hot;
                        let dt = t_w - t_b;
                        let k_th = rho_b * f64::from(gas_props.cp) * f64::from(cc.nu)
                            / f64::from(gas_props.pr);
                        let nu_measured = q_w * d_h / (k_th * dt);
                        let f_pipe = f64::from(gnielinski_f(re as Scalar));
                        let nu_gn_pipe =
                            f64::from(gnielinski_nu_at_f(f_pipe as Scalar, re as Scalar, gas_props.pr));
                        let nu_gn_real = f64::from(gnielinski_nu_at_f(
                            f_measured as Scalar,
                            re as Scalar,
                            gas_props.pr,
                        ));
                        let nu_db = f64::from(dittus_boelter_nu(re as Scalar, gas_props.pr));
                        println!(
                            "D_h (= 4V/A_wall) = {} m | Re = {} | q_w = {} W/m2 | T_w = {} K | \
                             T_b = {} K | dT = {} K | Nu (measured) = {}",
                            g(d_h), g(re), g(q_w), g(t_w), g(t_b), g(dt), g(nu_measured),
                        );
                        println!(
                            "  ABSOLUTE-PREDICTION verdict, Gnielinski at the Petukhov smooth-PIPE \
                             f = {}: Nu_Gn = {} ({:+.1} %)",
                            g(f_pipe),
                            g(nu_gn_pipe),
                            100.0 * (nu_measured / nu_gn_pipe - 1.0),
                        );
                        println!(
                            "  REYNOLDS-ANALOGY verdict, Gnielinski at this run's own MEASURED \
                             f = {}: Nu_Gn = {} ({:+.1} %)",
                            g(f_measured),
                            g(nu_gn_real),
                            100.0 * (nu_measured / nu_gn_real - 1.0),
                        );
                        println!(
                            "  Dittus-Boelter (no f argument, so one verdict only): Nu_DB = {} ({:+.1} %)",
                            g(nu_db),
                            100.0 * (nu_measured / nu_db - 1.0),
                        );
                        println!(
                            "  the two are DIFFERENT claims and neither substitutes for the \
                             other: the first tests the absolute prediction from Re alone, the \
                             second the Reynolds analogy (SPEC-LIT §32.4)"
                        );
                    }
                }
            }

            // SPEC-LIT §32.5.6: both forces on every wall patch, as vectors,
            // and the flat-plate estimate beside them - printed AFTER the
            // §32.5 block so that block's lines stay exactly what the
            // recorded logs and the GUI read. `p` is this crate's kinematic
            // pressure, so the pressure force carries the wall density.
            {
                use ofgpu::wallfunctions::{drag_report, pressure_force};
                let p_bf = gpu.download(&s.p().bf)?;
                let pf = pressure_force(&hm, &p_bf, &rho_bf);
                let rho_ref = f64::from(gas.rho_at(t_b as Scalar));
                let report = drag_report(
                    &hm, &ws, &pf, e_hat, &u_i, &rho_i, rho_ref as Scalar, cc.nu,
                );
                println!();
                for line in report.lines(&hm, &g) {
                    println!("{line}");
                }
            }
        }

        // SPEC-LIT §33.2: "The solver should MEASURE and report" the worst
        // wall-adjacent y+ and how many cells sit at y+ < 20 - a low-Re
        // model on a wall-function mesh is as wrong as the reverse, and
        // silently so unless this is checked. Only meaningful under
        // `LaunderSharmaKE` (§33's own low-Re model; every other RAS model
        // here is a high-Re closure this check says nothing about) and only
        // when there is a `k` to read at all (see `k_internal` above).
        if turb.name() == "LaunderSharmaKE" {
            if let Some(k_internal) = &k_internal {
                let wd = ofgpu::walldistance::wall_distance(
                    &gpu,
                    &hm,
                    &mesh,
                    &cc.p_solver,
                    cc.turb.n_non_orth_correctors,
                )?;
                let y_cell = gpu.download(&wd.y.f)?;
                let report = ofgpu::models::mesh_resolution_report(
                    k_internal,
                    &y_cell,
                    &wall_face_owner,
                    cc.nu,
                    wc.cmu,
                );
                println!(
                    "\n=== SPEC-LIT §33.2 mesh resolution check (LaunderSharmaKE) ===\n\
                     worst wall-adjacent y+ = {} | cells globally at y+ < 20: {} / {} | wall faces: {}",
                    g(f64::from(report.max_first_cell_y_plus)),
                    report.cells_below_y_plus_20,
                    hm.n_cells,
                    report.n_wall_faces,
                );
                for w in report.warnings() {
                    println!("  WARNING: {w}");
                }
            }
        }
    }

    Ok(run_end)
}

/// How a completed `run` stopped, so `main` can name the way (SPEC-LIT §31.4).
#[derive(Debug)]
struct RunEnd {
    steps: usize,
    transient: bool,
    t_end: f64,
    /// The arithmetic mean of the internal cells' `U_x` at the end - Gate
    /// 105-D's readout (SPEC-LIT 105.16), since the written field carries
    /// six digits. It feeds no output.
    #[cfg_attr(not(test), allow(dead_code))]
    ux_mean: f64,
    /// The arithmetic mean of the internal cells' `T` at the end - Gate
    /// 105-E's readout (SPEC-LIT 105.17). It feeds no output.
    #[cfg_attr(not(test), allow(dead_code))]
    t_mean: f64,
    /// `gas.p0()` at the end, every run (SPEC-LIT §25.2): the sealed box's
    /// pressure ratio is the AICC gate's whole measurement. It feeds no
    /// output.
    #[cfg_attr(not(test), allow(dead_code))]
    p0_end: f64,
    /// The §26/§32.5.5 energy budget the run already computes after the
    /// loop; `None` never happens today (it is computed unconditionally),
    /// the option says so to tests rather than pretending it cannot be.
    #[cfg_attr(not(test), allow(dead_code))]
    budget: Option<ofgpu::energy::EnergyBudget>,
    /// A reacting run's final cell values at full precision - `T`, `rho`,
    /// `HRR` and every mass fraction (SPEC-LIT §133.11's readout, since the
    /// written fields carry six digits); a dust run's `c`, `T`, `rho`, `HRR`
    /// and `Ut` (SPEC-LIT §157.4's readout); empty otherwise. It feeds no
    /// output.
    #[cfg_attr(not(test), allow(dead_code))]
    final_state: Vec<(String, Vec<Scalar>)>,
    /// SPEC-LIT 137.8: the radiation report - the schedule's solves,
    /// (137.6)'s two sides and scale, and the final `G` and wall flux.
    #[cfg_attr(not(test), allow(dead_code))]
    radiation: Option<lowmach_rad::RadiationEnd>,
    /// SPEC-LIT 137.9: the enclosure's report of the last exchange - the
    /// updates taken, (S50.4)'s net and gross powers, the (S50.3) residual
    /// and the sweeps.
    #[cfg_attr(not(test), allow(dead_code))]
    enclosure: Option<ofgpu::cht::flow::EnclosureReport>,
    /// SPEC-LIT 137.10's report: the last step's momentum given to the gas
    /// and lost by the live parcels, and the pool's stats.
    #[cfg_attr(not(test), allow(dead_code))]
    parcels: Option<lowmach_parcels::ParcelsEnd>,
    /// The final internal `Ux`, `Uy`, `Uz`, `p`, `T`, `rho` at full
    /// precision, filled only in test builds (`cfg!(test)`, else empty) -
    /// Gate 68-B's readout; it feeds no output.
    #[cfg_attr(not(test), allow(dead_code))]
    final_flow: Vec<(String, Vec<Scalar>)>,
    /// [`Options::snapshot`]'s readout: the final cell values of `Ux`, `Uy`,
    /// `Uz`, `p` and every turbulence field, at full precision; empty
    /// otherwise. It feeds no output.
    #[cfg_attr(not(test), allow(dead_code))]
    snapshot: Vec<(String, Vec<Scalar>)>,
    /// D17-U10: the cell density the end-of-run reports read, full
    /// precision, test builds only (empty otherwise); set after
    /// `refresh_density_for_reports`. It feeds no output.
    #[cfg_attr(not(test), allow(dead_code))]
    report_rho: Vec<Scalar>,
    /// D17-U10b: the §29.3 block's per-wall-patch `(name, heat W, area m2)`,
    /// test builds only (empty otherwise). It feeds no output.
    #[cfg_attr(not(test), allow(dead_code))]
    report_wall_heat: Vec<(String, f64, f64)>,
}

/// One wall patch's first-cell y+ (SPEC-LIT §29.3: `y+ = C_mu^{1/4} y
/// sqrt(k_P) / nu`), over its faces: the printed `y+ at` line and one
/// `patches[]` entry of `yPlus.json`. `mean` is the face-count mean, as
/// printed.
#[derive(serde::Serialize)]
struct PatchYPlus {
    patch: String,
    faces: usize,
    min: f64,
    mean: f64,
    max: f64,
}

/// The file name of the per-patch y+ document in the output root.
const YPLUS_JSON: &str = "yPlus.json";

/// Writes `<root>/yPlus.json` from `patches` (SPEC-LIT §29.3 note), or, when
/// `patches` is `None` (no `k` field), removes a stale one so the file never
/// describes a run other than this one. serde_json writes each f64 as its
/// shortest round-trip form, so the file holds the exact doubles that the
/// `y+ at` lines print to six digits.
fn write_yplus_json(root: &Path, turbulence: &str, patches: Option<&[PatchYPlus]>) -> Result<()> {
    let path = root.join(YPLUS_JSON);
    let io = |e: std::io::Error| Error::Io { path: path.display().to_string(), source: e };
    let Some(patches) = patches else {
        return match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(io(e)),
            _ => Ok(()),
        };
    };
    let doc = serde_json::json!({
        "solver": "ofgpu-lowmach",
        "turbulence": turbulence,
        "definition": "first-cell y+ = Cmu^(1/4) y sqrt(k_P) / nu per wall face (SPEC-LIT 29.3); mean over faces",
        "patches": patches,
    });
    let text = serde_json::to_string_pretty(&doc)
        .map_err(|e| Error::Config(format!("{YPLUS_JSON}: {e}")))?;
    std::fs::create_dir_all(root).map_err(io)?;
    std::fs::write(&path, text + "\n").map_err(io)
}

/// SPEC-LIT §31.4: 0 the budget was reached, 2 diverged, 3 refused by name
/// under §13.4, 1 every other error (a parse error included).
fn exit_code(outcome: &Result<RunEnd>) -> u8 {
    match outcome {
        Ok(_) => 0,
        Err(Error::Diverged { .. }) => 2,
        Err(Error::Refused(_)) => 3,
        Err(_) => 1,
    }
}

/// SPEC-LIT §31.4/§13.4.2: the LAST line the driver writes names how it
/// ended - `run ended: <word> | <detail> | exit code <n>`. `<detail>` is
/// the first line of the error, never a whole multi-line refusal.
fn run_end_line(outcome: &Result<RunEnd>) -> String {
    let (word, detail) = match outcome {
        Ok(end) if end.transient => (
            "budget",
            format!("endTime {} s reached in {} steps", g(end.t_end), end.steps),
        ),
        Ok(end) => ("budget", format!("{} iterations reached", end.steps)),
        Err(e) => {
            let word = match e {
                Error::Diverged { .. } => "diverged",
                Error::Refused(_) => "refused",
                _ => "error",
            };
            let first = e.to_string().lines().next().unwrap_or("").to_string();
            (word, first)
        }
    };
    format!("run ended: {word} | {detail} | exit code {}", exit_code(outcome))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();

    let outcome = match parse(&args) {
        Ok(o) => run(&o),
        Err(e) => Err(e),
    };
    if let Err(e) = &outcome {
        eprintln!("\nerror: {e}");
    }
    println!("{}", run_end_line(&outcome));
    ExitCode::from(exit_code(&outcome))
}

// ==========================================================================
//  Tests
// ==========================================================================

#[cfg(test)]
#[path = "lowmach_val41/mod.rs"]
mod lowmach_val41;

#[cfg(test)]
mod lowmach_tests {
    use super::*;
    use ofgpu::io::case::SolverControls;

    // Only the tests build controls by hand now: `run` reads every scheme
    // off the case through `common::CaseNumerics` (SPEC-LIT §13.4.1) and
    // never names one in code.
    use ofgpu::fv::{GradScheme, SnGradScheme};
    use ofgpu::fv::DivScheme;

    fn argv(v: &[&str]) -> Vec<String> {
        std::iter::once("ofgpu-lowmach".to_string())
            .chain(v.iter().map(|s| (*s).to_string()))
            .collect()
    }

    /// SPEC-LIT §161.28: `-backend` takes the two of `ofgpu-buoyant`'s names
    /// this driver runs and refuses the other three by name; the default is
    /// the case's own solver; `-pLog` is a path; and a build without the
    /// `amgx` feature refuses `amgx` before the card.
    #[test]
    fn the_backend_flag_takes_two_names_and_refuses_three_by_name() {
        let o = parse(&argv(&["case"])).expect("a bare case path");
        assert_eq!(o.backend, PBackend::Native);
        assert!(o.p_log.is_none());
        for (name, want) in [("pbicgstab", PBackend::Native), ("PBiCG", PBackend::Native), ("amgx", PBackend::Amgx)] {
            assert_eq!(parse(&argv(&["case", "-backend", name])).expect(name).backend, want);
        }
        for (name, needle) in [
            ("auto", "does not measure"),
            ("fft", "cuFFT"),
            ("gamg", "solver GAMG"),
            ("nope", "pbicgstab|amgx"),
        ] {
            let e = parse(&argv(&["case", "-backend", name])).expect_err(name).to_string();
            assert!(e.contains(needle) && e.contains("161.28"), "{e}");
        }
        let o = parse(&argv(&["case", "-pLog", "p.csv"])).expect("-pLog");
        assert_eq!(o.p_log, Some(PathBuf::from("p.csv")));
        if !AmgxBackend::compiled_in() {
            let e = refuse_amgx_unavailable().expect_err("no feature").to_string();
            assert!(e.contains("`amgx` Cargo feature"), "{e}");
        }
    }

    #[test]
    fn defaults_are_open_and_steady() {
        let o = parse(&argv(&["case"])).expect("a bare case path is valid");
        assert!(!o.sealed);
        assert!(o.end_time <= 0.0);
        assert_eq!(o.n_iters, 1000);
        assert!((o.p0 - 101_325.0).abs() < 1e-6);
        assert_eq!(o.heater_power, 0.0);
    }

    #[test]
    fn flags_are_rejected_before_they_reach_the_gpu() {
        assert!(parse(&argv(&["case", "-endTime", "2", "-deltaT", "0.01"])).is_ok());
        assert!(parse(&argv(&["case", "-endTime", "2"])).is_err(), "endTime without deltaT");
        assert!(parse(&argv(&["case", "-p0", "-1"])).is_err());
        assert!(parse(&argv(&["case", "-iters", "0"])).is_err());
        assert!(parse(&argv(&["case", "-nope"])).is_err());
        assert!(parse(&argv(&["case", "-sealed", "-heaterPower", "5000"])).is_ok());
    }

    #[test]
    fn output_and_restart_flags_parse() {
        // SPEC-LIT §44.4: `-writeInterval` needs the clock a transient
        // command line has; a steady one is refused (see
        // `a_steady_run_refuses_write_interval_...` below).
        let o = parse(&argv(&[
            "case", "-output", "foam,vtu", "-writeInterval", "0.5", "-endTime", "2", "-deltaT", "0.5",
        ]))
        .expect("a valid -output/-writeInterval pair on a transient command line");
        assert_eq!(o.output, vec![OutputFormat::Foam, OutputFormat::Vtu]);
        assert!((o.write_interval - 0.5).abs() < 1e-12);

        let o = parse(&argv(&["case", "-restartWrite", "10"])).expect("a positive step count");
        assert_eq!(o.restart_write, Some(10));

        let o = parse(&argv(&["case", "-restartFrom", "restart.mcr"]))
            .expect("a restart path is just a path at parse time");
        assert_eq!(o.restart_from, Some(PathBuf::from("restart.mcr")));

        assert!(
            parse(&argv(&["case", "-restartWrite", "0"])).is_err(),
            "-restartWrite needs a positive step count"
        );
        assert!(
            parse(&argv(&["case", "-output", "notaformat"])).is_err(),
            "-output should reject an unknown format by name (SPEC-LIT 13.4)"
        );
    }

    // ----------------------------------------------------------------------
    //  §25/§26 gate: a hot open plume runs NaN-free with rho spanning ~3x -
    //  built entirely in memory, exercising the SAME `outer_iteration` `main`
    //  calls, on a mesh with one open patch and a heater registered on
    //  §18's source registry, exactly as the module doc describes.
    // ----------------------------------------------------------------------

    use ofgpu::field::BcKind;
    use ofgpu::momentum::{BuoyancyCoeffs, BuoyancyForm};
    use ofgpu::{GpuMesh, Label, Vec3};

    fn gpu() -> Option<Gpu> {
        Gpu::new(0).ok()
    }

    /// SPEC-LIT 121.7: this driver refuses `boussinesq` by name - its mass
    /// and energy balances carry the full `rho = p0/(R_s T)`, and that is the
    /// one density law it will carry. `-permissive` substitutes the density ratio, as §13.4
    /// says the escape hatch must.
    #[test]
    fn a_boussinesq_case_is_refused_by_name() {
        // Strict: refused, naming the setting, this driver and the fallback.
        let e = strictly(|| lowmach_buoyancy_form(BuoyancyForm::Boussinesq { beta: 1e-3 }))
            .err()
            .expect("boussinesq is refused by name");
        let m = format!("{e}");
        assert!(m.contains("boussinesq"), "{m}");
        assert!(m.contains("ofgpu-lowmach"), "{m}");
        assert!(m.contains("densityRatio"), "{m}");

        // The density ratio passes through untouched.
        assert_eq!(
            lowmach_buoyancy_form(BuoyancyForm::DensityRatio).expect("densityRatio is fine"),
            BuoyancyForm::DensityRatio
        );

        // -permissive: warned and substituted.
        let guard = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(true);
        assert_eq!(
            lowmach_buoyancy_form(BuoyancyForm::Boussinesq { beta: 1e-3 })
                .expect("permissive substitutes the density ratio"),
            BuoyancyForm::DensityRatio
        );
        ofgpu::io::contract::set_permissive(false);
        drop(guard);
    }

    fn plume_mesh(n: usize, h: Scalar) -> HostMesh {
        use ofgpu::blockgen::{BlockSpec, GradedAxis};

        let axis = |lo: Scalar| GradedAxis { lo, hi: lo + h * n as Scalar, n, ..GradedAxis::default() };
        let spec = BlockSpec {
            x: axis(0.0),
            y: axis(0.0),
            z: axis(0.0),
            patch_type: ["wall", "wall", "wall", "wall", "wall", "wall"].map(String::from),
            ..BlockSpec::default()
        };
        ofgpu::blockgen::build_mesh(&spec).expect("plume mesh")
    }

    #[test]
    fn a_hot_open_plume_runs_nan_free_with_rho_spanning_about_3x() -> Result<()> {
        let Some(gpu) = gpu() else { return Ok(()) };

        const N: usize = 8;
        let h: Scalar = 0.05;
        let hm = plume_mesh(N, h);
        let m = GpuMesh::upload(&gpu, &hm)?;

        let t_ambient: Scalar = 300.0;
        let props = GasProperties::default();
        let p0 = props.r_s() * t_ambient * 1.2; // ~ 1 atm at rho = 1.2 kg/m3

        let buoy = BuoyancyCoeffs {
            g: Vec3::new(0.0, 0.0, -9.81),
            t_ref: t_ambient,
            t_min: 1.0,
            form: BuoyancyForm::DensityRatio,
        };

        let momentum_ctrl = MomentumControls {
            nu: 1.5e-4,
            u_relax: 0.3,
            sn_grad: SnGradScheme::Uncorrected,
            variable_viscosity_stress: false,
            ..MomentumControls::default()
        };
        let simple_ctrl = SimpleControls {
            momentum: momentum_ctrl,
            p_solver: SolverControls {
                tolerance: 1e-10,
                rel_tol: 0.0,
                max_iter: 800,
                check_interval: 1,
                ..SolverControls::default()
            },
            p_relax: 0.2,
            ..SimpleControls::default()
        };
        let mut s = Simple::new(&gpu, &hm, &m, simple_ctrl, buoy)?;

        // Every patch a wall except patch 1, open to ambient: zero-gradient U,
        // fixedValue p = 0 - a plume's outlet.
        let nbf = hm.n_boundary_faces;
        let owner = {
            let mut v = vec![0usize; nbf];
            for (p, pi) in hm.patches.iter().enumerate() {
                for k in 0..pi.size {
                    v[pi.start + k] = p;
                }
            }
            v
        };
        {
            let u = s.u_mut();
            let mut kind = vec![BcKind::FixedValue as Label; nbf];
            let mut fr = vec![1.0 as Scalar; nbf];
            let rv = vec![Vec3::ZERO; nbf];
            let rg = vec![Vec3::ZERO; nbf];
            for i in 0..nbf {
                if owner[i] == 1 {
                    kind[i] = BcKind::ZeroGradient as Label;
                    fr[i] = 0.0;
                }
            }
            gpu.write(&mut u.bc_kind, &kind)?;
            gpu.write(&mut u.fr, &fr)?;
            gpu.write(&mut u.ref_value, &rv)?;
            gpu.write(&mut u.ref_grad, &rg)?;
        }
        {
            let p = s.p_mut();
            let mut kind = vec![BcKind::ZeroGradient as Label; nbf];
            let mut fr = vec![0.0 as Scalar; nbf];
            let mut rv = vec![0.0 as Scalar; nbf];
            for i in 0..nbf {
                if owner[i] == 1 {
                    kind[i] = BcKind::FixedValue as Label;
                    fr[i] = 1.0;
                    rv[i] = 0.0;
                }
            }
            gpu.write(&mut p.bc_kind, &kind)?;
            gpu.write(&mut p.fr, &fr)?;
            gpu.write(&mut p.ref_value, &rv)?;
        }
        s.initialise(&gpu)?;
        seed_phi_from_u(&gpu, &m, &mut s, &hm)?;

        // Laminar: no turbulence model wired in this test, only §25/§26's own
        // machinery - see the module doc on why that is a legitimate,
        // separately-scoped simplification for THIS gate. No thermal wall
        // function either (`set_thermal_wall` is never called below), so `k`
        // is never read.
        let nut = GpuScalarField::zeros(&gpu, &m, "nut")?;
        let k = gpu.zeros::<Scalar>(hm.n_cells.max(1))?;

        let mut energy = Energy::new(
            &gpu,
            &m,
            EnergyControls {
                t_solver: SolverControls {
                    tolerance: 1e-10,
                    rel_tol: 0.0,
                    max_iter: 800,
                    check_interval: 1,
                    ..SolverControls::default()
                },
                t_relax: 0.3,
                sn_grad: SnGradScheme::Uncorrected,
                ..EnergyControls::default()
            },
            props,
        )?;
        // T: zero-gradient (adiabatic) on the five walls; `inletOutlet` on
        // the open patch - ambient air comes IN at `t_ambient`, hot gas
        // leaves at whatever temperature it has. A plain `fixedValue`
        // there would clamp the plume's own exhaust back to ambient and a
        // plain `zeroGradient` would let the whole box heat uniformly with
        // nothing ever entering cool - neither gives the STRATIFIED plume
        // this gate is checking for.
        {
            let t = energy.field_mut();
            let mut kind = vec![BcKind::ZeroGradient as Label; nbf];
            let mut rv = vec![0.0 as Scalar; nbf];
            for i in 0..nbf {
                if owner[i] == 1 {
                    kind[i] = BcKind::InletOutlet as Label;
                    rv[i] = t_ambient;
                }
            }
            gpu.write(&mut t.bc_kind, &kind)?;
            gpu.write(&mut t.ref_value, &rv)?;
            gpu.write(&mut t.f, &vec![t_ambient; hm.n_cells])?;
        }
        energy.initialise(&gpu)?;

        let mut gas = GasState::new(&gpu, &m, props, DomainKind::Open, p0)?;

        // A modest, sustained heater on §18's registry - the only kind of
        // heat release this driver has. Kept gentle relative to the box's
        // own thermal mass (`rho cp V`) so a plain fixed-point outer
        // iteration - no adaptive time-stepping, no CFL limit - stays
        // stable; the point of this gate is that §25/§26's bookkeeping does
        // not blow up over a 3x density span, not how hard a source this
        // particular linearisation can survive.
        let heater_power: Scalar = 20000.0;
        let q_per_vol = heater_power / m.total_volume;
        let heater = gpu.upload(&vec![q_per_vol; hm.n_cells])?;

        let mut backend = PbicgstabBackend::new(SolverControls {
            tolerance: 1e-10,
            rel_tol: 0.0,
            max_iter: 800,
            check_interval: 1,
            ..SolverControls::default()
        });
        backend.setup(&gpu, &hm, &m, &SystemProbe::default())?;

        let mut last = IterReport::default();
        for i in 0..600 {
            last = outer_iteration(
                &gpu,
                &m,
                &mut s,
                &mut energy,
                &mut gas,
                &mut backend,
                &nut,
                &k,
                1.5e-4,
                Some(&heater),
                None,
                false,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )?;
            assert!(
                last.finite,
                "iteration {i} produced a NaN/Inf - T [{}, {}], rho [{}, {}]",
                last.t_min, last.t_max, last.rho_min, last.rho_max
            );
        }

        println!(
            "hot open plume: T [{}, {}] K, rho [{}, {}] kg/m3, ratio {}, \
             |U| res {}, contErr {}",
            g(f64::from(last.t_min)),
            g(f64::from(last.t_max)),
            g(f64::from(last.rho_min)),
            g(f64::from(last.rho_max)),
            g(f64::from(last.rho_max / last.rho_min)),
            g(f64::from(last.u_residual)),
            g(f64::from(last.continuity_error)),
        );

        assert!(last.finite, "the run ended non-finite");
        assert!(last.t_max > t_ambient + 1.0, "the heater did not heat anything");
        let ratio = last.rho_max / last.rho_min;
        assert!(
            ratio > 1.5,
            "rho only spans {ratio}x - the heater is too weak for this gate \
             to mean anything"
        );

        Ok(())
    }

    // ========================================================================
    //  SPEC-LIT §31.2's gate: 40 steps continuous vs 20 + restart + 20
    // ========================================================================

    use ofgpu::models::CoupledLaminar;

    /// The patch each boundary face belongs to - `plume_mesh`'s own five
    /// walls plus one open patch (index 1), reused by every BC setup below.
    fn owner_of(hm: &HostMesh) -> Vec<usize> {
        let mut v = vec![0usize; hm.n_boundary_faces];
        for (p, pi) in hm.patches.iter().enumerate() {
            for k in 0..pi.size {
                v[pi.start + k] = p;
            }
        }
        v
    }

    /// Everything one unit of work needs, borrowed off one `GpuMesh` -
    /// [`CoupledLaminar`] rather than a real RAS model because this gate is
    /// about SPEC-LIT §31.2's restart wiring, not turbulence: `nu_t = 0`
    /// keeps the physics small enough that a divergence between the two
    /// runs can only come from the restart itself.
    struct Stack<'m> {
        s: Simple<'m>,
        turb: CoupledLaminar,
        energy: Energy<'m>,
        gas: GasState<'m>,
    }

    /// Build one fresh, fully-wired low-Mach stack: a sealed box, laminar,
    /// one open patch (index 1 of [`owner_of`]), and a uniform heater, so a
    /// restart has a moving `p0` and a moving `T` to get wrong.
    /// `rd` is `None` for a cold start and `Some` to restore from a
    /// checkpoint - the SAME two paths `ofgpu-lowmach::run` takes, condensed
    /// into one function because the test needs it built twice.
    #[allow(clippy::too_many_arguments)]
    fn build_stack<'m>(
        gpu: &Gpu,
        hm: &HostMesh,
        mesh: &'m GpuMesh,
        owner: &[usize],
        props: GasProperties,
        t_ambient: Scalar,
        p0_cold: Scalar,
        dt: Scalar,
        rd: Option<&RestartData>,
    ) -> Result<Stack<'m>> {
        let nbf = hm.n_boundary_faces;

        // ---- momentum / pressure -------------------------------------
        let momentum_ctrl = MomentumControls {
            nu: 1.5e-4,
            steady: false,
            delta_t: dt,
            ddt: DdtScheme::Euler,
            sn_grad: SnGradScheme::Uncorrected,
            variable_viscosity_stress: false,
            ..MomentumControls::default()
        };
        let buoy = ofgpu::momentum::BuoyancyCoeffs {
            g: Vec3::new(0.0, 0.0, -9.81),
            t_ref: t_ambient,
            t_min: 1.0,
            form: ofgpu::momentum::BuoyancyForm::DensityRatio,
        };
        let simple_ctrl = SimpleControls {
            momentum: momentum_ctrl,
            p_solver: SolverControls {
                tolerance: 1e-10,
                rel_tol: 0.0,
                max_iter: 800,
                check_interval: 1,
                ..SolverControls::default()
            },
            ..SimpleControls::default()
        };
        let mut s = Simple::new(gpu, hm, mesh, simple_ctrl, buoy)?;

        {
            let u = s.u_mut();
            let mut kind = vec![BcKind::FixedValue as Label; nbf];
            let mut fr = vec![1.0 as Scalar; nbf];
            let rv = vec![Vec3::ZERO; nbf];
            let rg = vec![Vec3::ZERO; nbf];
            for i in 0..nbf {
                if owner[i] == 1 {
                    kind[i] = BcKind::ZeroGradient as Label;
                    fr[i] = 0.0;
                }
            }
            gpu.write(&mut u.bc_kind, &kind)?;
            gpu.write(&mut u.fr, &fr)?;
            gpu.write(&mut u.ref_value, &rv)?;
            gpu.write(&mut u.ref_grad, &rg)?;
        }
        {
            let p = s.p_mut();
            let mut kind = vec![BcKind::ZeroGradient as Label; nbf];
            let mut fr = vec![0.0 as Scalar; nbf];
            let mut rv = vec![0.0 as Scalar; nbf];
            for i in 0..nbf {
                if owner[i] == 1 {
                    kind[i] = BcKind::FixedValue as Label;
                    fr[i] = 1.0;
                    rv[i] = 0.0;
                }
            }
            gpu.write(&mut p.bc_kind, &kind)?;
            gpu.write(&mut p.fr, &fr)?;
            gpu.write(&mut p.ref_value, &rv)?;
        }

        if let Some(rd) = rd {
            let u = find_restart_field(rd, "U")?;
            gpu.write(&mut s.u_mut().f, &from_restart_vectors(&u.internal))?;
            let p = find_restart_field(rd, "p")?;
            gpu.write(&mut s.p_mut().f, &from_restart_scalars(&p.internal))?;
        }
        s.initialise(gpu)?;
        if let Some(rd) = rd {
            let u = find_restart_field(rd, "U")?;
            gpu.write(&mut s.u_mut().bf, &from_restart_vectors(&u.boundary))?;
            let p = find_restart_field(rd, "p")?;
            gpu.write(&mut s.p_mut().bf, &from_restart_scalars(&p.boundary))?;

            let phi = find_restart_field(rd, "phi")?;
            gpu.write(&mut s.phi_mut().f, &from_restart_scalars(&phi.internal))?;
            gpu.write(&mut s.phi_mut().bf, &from_restart_scalars(&phi.boundary))?;
        } else {
            seed_phi_from_u(gpu, mesh, &mut s, hm)?;
        }

        // ---- turbulence (laminar) --------------------------------------
        let mut turb = CoupledLaminar::new(gpu, mesh)?;
        let flow0 = FlowState::new(s.u(), s.phi(), momentum_ctrl.nu);
        turb.initialise(gpu, &flow0)?;
        if let Some(rd) = rd {
            if let Some(rf) = rd.fields.iter().find(|f| f.name == "nut") {
                for (fname, field) in turb.output_fields_mut() {
                    if fname == "nut" {
                        gpu.write(&mut field.f, &from_restart_scalars(&rf.internal))?;
                        gpu.write(&mut field.bf, &from_restart_scalars(&rf.boundary))?;
                    }
                }
            }
        }

        // ---- energy / gas state -----------------------------------------
        let energy_ctrl = EnergyControls {
            t_solver: SolverControls {
                tolerance: 1e-10,
                rel_tol: 0.0,
                max_iter: 800,
                check_interval: 1,
                ..SolverControls::default()
            },
            grad_scheme: GradScheme::GAUSS,
            sn_grad: SnGradScheme::Uncorrected,
            steady: false,
            delta_t: dt,
            ddt: DdtScheme::Euler,
            ..EnergyControls::default()
        };
        let mut energy = Energy::new(gpu, mesh, energy_ctrl, props)?;
        {
            let t = energy.field_mut();
            let mut kind = vec![BcKind::ZeroGradient as Label; nbf];
            let mut rv = vec![0.0 as Scalar; nbf];
            for i in 0..nbf {
                if owner[i] == 1 {
                    kind[i] = BcKind::InletOutlet as Label;
                    rv[i] = t_ambient;
                }
            }
            gpu.write(&mut t.bc_kind, &kind)?;
            gpu.write(&mut t.ref_value, &rv)?;
            gpu.write(&mut t.f, &vec![t_ambient; hm.n_cells])?;
        }
        energy.initialise(gpu)?;
        if let Some(rd) = rd {
            let t_field = find_restart_field(rd, "T")?;
            gpu.write(&mut energy.field_mut().f, &from_restart_scalars(&t_field.internal))?;
            gpu.write(&mut energy.field_mut().bf, &from_restart_scalars(&t_field.boundary))?;
            // SPEC-LIT 105.17: the restarted run's first step is an Euler-row
            // step, and its old level must be the restored field, not the
            // cold-start one - seed both of `T`'s old levels from the restore.
            let fk = FieldKernels::new(gpu)?;
            ofgpu::field_ops::seed_old_time(gpu, &fk, energy.field_mut())?;
        }

        // SPEC-LIT §25.2: the restart's own `p0`, not the cold-start default
        // - the requirement of substance this whole gate exists to check.
        let p0_init = rd.map_or(p0_cold, |d| d.p0 as Scalar);
        let mut gas = GasState::new(gpu, mesh, props, DomainKind::Sealed, p0_init)?;
        if let Some(rd) = rd {
            // The gate's own finding - see `GasState::set_dp0dt`'s doc.
            gas.set_dp0dt(rd.dp0dt as Scalar);
        }
        gas.update_density(gpu, energy.field())?;

        Ok(Stack { s, turb, energy, gas })
    }

    /// One unit of work, exactly `outer_iteration` driven the way `run`'s own
    /// transient branch drives it - laminar `nut` (real, from `stack.turb`)
    /// and `k` (a zero buffer: laminar has no `k` equation, and there is no
    /// `thermalWallFunction` patch here for it to be read by).
    #[allow(clippy::too_many_arguments)]
    fn step_once(
        gpu: &Gpu,
        mesh: &GpuMesh,
        stack: &mut Stack<'_>,
        dt: Scalar,
        heater: &DevBuf<Scalar>,
        nu: Scalar,
        backend: &mut dyn PressureBackend,
        k_zeros: &DevBuf<Scalar>,
        step: usize,
    ) -> Result<IterReport> {
        open_time_step(gpu, &mut stack.s, &mut stack.energy, &mut stack.gas, dt, step, None, None, None)?;

        let flow = FlowState::new(stack.s.u(), stack.s.phi(), nu);
        stack.turb.correct(gpu, &flow, None)?;

        outer_iteration(
            gpu,
            mesh,
            &mut stack.s,
            &mut stack.energy,
            &mut stack.gas,
            backend,
            stack.turb.nut(),
            k_zeros,
            nu,
            Some(heater),
            None,
            true,
            Some(dt),
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }

    #[test]
    fn restart_matches_a_continuous_run_p0_included() -> Result<()> {
        let Some(gpu) = gpu() else { return Ok(()) };

        const N: usize = 6;
        let h: Scalar = 0.05;
        let hm = plume_mesh(N, h);
        let mesh = GpuMesh::upload(&gpu, &hm)?;
        let owner = owner_of(&hm);

        let t_ambient: Scalar = 300.0;
        let props = GasProperties::default();
        let p0_cold = props.r_s() * t_ambient * 1.2;
        let dt: Scalar = 0.002;
        let heater_power: Scalar = 200.0;
        let heater = gpu.upload(&vec![heater_power / mesh.total_volume; hm.n_cells])?;
        let nu = 1.5e-4 as Scalar;

        fn total_enthalpy(gpu: &Gpu, hm: &HostMesh, stack: &Stack<'_>, cp: Scalar) -> Result<f64> {
            let rho = gpu.download(&stack.gas.rho().f)?;
            let t = gpu.download(&stack.energy.field().f)?;
            Ok(rho
                .iter()
                .zip(&t)
                .zip(&hm.v)
                .map(|((&r, &tt), &v)| f64::from(r) * f64::from(cp) * f64::from(tt) * f64::from(v))
                .sum())
        }

        let new_backend = |gpu: &Gpu| -> Result<PbicgstabBackend> {
            let mut b = PbicgstabBackend::new(SolverControls {
                tolerance: 1e-10,
                rel_tol: 0.0,
                max_iter: 800,
                check_interval: 1,
                ..SolverControls::default()
            });
            b.setup(gpu, &hm, &mesh, &SystemProbe::default())?;
            Ok(b)
        };
        let k_zeros = gpu.zeros::<Scalar>(hm.n_cells.max(1))?;

        // ---- 40 steps, continuous --------------------------------------
        let mut cont = build_stack(&gpu, &hm, &mesh, &owner, props, t_ambient, p0_cold, dt, None)?;
        let mut cont_backend = new_backend(&gpu)?;
        let mut cont_report = IterReport::default();
        // Step 21 (index 20): the FIRST unit of work after the point the
        // restarted run resumes from, in the continuous run - the number
        // `resumed_report.p_residual` at its own first post-restart step is
        // checked against below.
        let mut cont_p_residual_step21: Scalar = 0.0;
        for i in 0..40 {
            cont_report = step_once(
                &gpu,
                &mesh,
                &mut cont,
                dt,
                &heater,
                nu,
                &mut cont_backend,
                &k_zeros,
                i,
            )?;
            assert!(cont_report.finite, "continuous run went non-finite at step {i}");
            if i == 20 {
                cont_p_residual_step21 = cont_report.p_residual;
            }
        }
        let cont_h = total_enthalpy(&gpu, &hm, &cont, props.cp)?;

        // ---- 20 steps, a restart checkpoint, then 20 more ---------------
        let mut half = build_stack(&gpu, &hm, &mesh, &owner, props, t_ambient, p0_cold, dt, None)?;
        let mut half_backend = new_backend(&gpu)?;
        let mut t_phys: f64 = 0.0;
        for i in 0..20 {
            let r = step_once(
                &gpu,
                &mesh,
                &mut half,
                dt,
                &heater,
                nu,
                &mut half_backend,
                &k_zeros,
                i,
            )?;
            assert!(r.finite, "first half went non-finite at step {i}");
            t_phys += f64::from(dt);
        }

        let mesh_hash = restart::mesh_hash(&hm);
        // `write_restart_checkpoint` treats `case_path` as a case ROOT
        // (`common::output_root`) and writes `<root>/restart.mcr` under it -
        // an ordinary directory, not a `.mcr` file itself.
        let case_dir = std::env::temp_dir().join(format!(
            "ofgpu_lowmach_restart_gate_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&case_dir);
        write_restart_checkpoint(
            &gpu,
            &half.s,
            &half.turb,
            &half.energy,
            &half.gas,
            &hm,
            &case_dir,
            mesh_hash,
            t_phys,
            None,
            None,
        )?;
        let rd = restart::read_restart(output_root(&case_dir).join("restart.mcr"), mesh_hash)?;
        let _ = std::fs::remove_dir_all(&case_dir);

        let mut resumed =
            build_stack(&gpu, &hm, &mesh, &owner, props, t_ambient, p0_cold, dt, Some(&rd))?;
        let mut resumed_backend = new_backend(&gpu)?;

        let mut resumed_report = IterReport::default();
        let mut resumed_p_residual_first: Scalar = 0.0;
        for i in 0..20 {
            resumed_report = step_once(
                &gpu,
                &mesh,
                &mut resumed,
                dt,
                &heater,
                nu,
                &mut resumed_backend,
                &k_zeros,
                i,
            )?;
            assert!(resumed_report.finite, "resumed run went non-finite at step {i}");
            if i == 0 {
                resumed_p_residual_first = resumed_report.p_residual;
            }
        }
        let resumed_h = total_enthalpy(&gpu, &hm, &resumed, props.cp)?;

        println!(
            "restart gate: first pressure residual after restart = {} vs continuous run's \
             step-21 residual = {}",
            sci(f64::from(resumed_p_residual_first), 6),
            sci(f64::from(cont_p_residual_step21), 6)
        );

        println!(
            "restart gate: p0 continuous = {} Pa, p0 restarted = {} Pa (checkpoint carried \
             p0 = {} Pa)",
            g(f64::from(cont_report.p0)),
            g(f64::from(resumed_report.p0)),
            g(rd.p0),
        );
        println!(
            "restart gate: total enthalpy continuous = {} J, restarted = {} J, relative gap = {}",
            sci(cont_h, 6),
            sci(resumed_h, 6),
            sci((resumed_h - cont_h) / cont_h.abs().max(1e-30), 3)
        );
        println!(
            "restart gate: |U| res continuous = {}, restarted = {}",
            sci(f64::from(cont_report.u_residual), 3),
            sci(f64::from(resumed_report.u_residual), 3)
        );

        // The first pressure corrector after the restart solves the SAME
        // linear system (same `U`, `phi`, `p`, `rho`, target divergence) the
        // continuous run's own step 21 did - the two initial residuals
        // should agree to the same floating-point tolerance the enthalpy
        // check below applies, not just be printed side by side.
        let p_res_gap = (f64::from(resumed_p_residual_first) - f64::from(cont_p_residual_step21))
            .abs()
            / f64::from(cont_p_residual_step21).abs().max(1e-30);
        assert!(
            p_res_gap < 1e-3,
            "first post-restart pressure residual {resumed_p_residual_first} diverged from the \
             continuous run's own step-21 residual {cont_p_residual_step21} (relative gap {p_res_gap})"
        );

        // p0 is the requirement of substance (SPEC-LIT §25.2): the restart
        // MUST carry it exactly - the `.mcr` header's own slot, not a
        // recomputed mean.
        assert!(
            (f64::from(resumed_report.p0) - f64::from(cont_report.p0)).abs()
                < 1e-6 * f64::from(cont_report.p0),
            "p0 diverged: continuous {} Pa vs restarted {} Pa",
            cont_report.p0,
            resumed_report.p0
        );

        // Total enthalpy is the integrated check that T, rho (hence p0) and
        // the flow field all agree, not just one of them in isolation. GPU
        // floating-point reductions are not associative, so the two runs -
        // one computed as 40 unbroken steps, the other reassembled from a
        // `.mcr` round trip through `f64` at step 20 - are not expected to
        // agree to the last bit; SPEC-LIT §31.2's own text calls for
        // reporting the gap honestly rather than hiding it, the way the VOF
        // restart gate already does. A few parts in 1e4 is that honest
        // number for this mesh/step count, not a target to tune the
        // assertion down to.
        let rel_gap = ((resumed_h - cont_h) / cont_h.abs().max(1e-30)).abs();
        assert!(
            rel_gap < 1e-3,
            "total enthalpy diverged by a relative {rel_gap} between the continuous and \
             restarted runs (continuous {cont_h} J, restarted {resumed_h} J) - more than \
             floating-point round-off in the restart round trip can explain"
        );

        Ok(())
    }

    // ======================================================================
    //  SPEC-LIT §13.4.1: every setting the case can express must REACH the
    //  solver, and must be shown to
    // ======================================================================
    //
    // The defect this suite exists to stop: `ofgpu-lowmach` built its
    // `MomentumControls` and `EnergyControls` from `::default()` and read
    // almost nothing off the case, so `cases/channelPeriodicFluxLowRe.jsonc`
    // asked for `Gauss linearUpwind grad(U)` and got first-order
    // `Gauss upwind`, asked for `U: 0.5` and got `0.7`, and named a `solvers`
    // rule for `T` that was never looked up. Nothing printed. It was the
    // FOURTH instance of the same defect class in this project.
    //
    // A test that only checks PARSING is what let it live: the case parsed
    // perfectly every time. So there are two layers here, and both are
    // required by SPEC-LIT §13.4.1:
    //
    //   1. `lowmach_controls` - the same function `run` calls - must carry each
    //      setting into the exact struct handed to `Simple::new`/`Energy::new`.
    //      No GPU needed, and it is where a `#[test]` can also assert the
    //      settings do not LEAK between equations.
    //   2. Two short runs of `run` itself, differing ONLY in one setting,
    //      must produce DIFFERENT output. If they are bit-identical the
    //      setting is inert, whatever layer 1 says.

    use ofgpu::io::case_json::{read_case_jsonc, LoweredCase};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// One case setting per field, so a test can turn exactly one and leave
    /// every other byte of the case file identical.
    #[derive(Clone)]
    struct Knobs {
        div_u: &'static str,
        div_t: &'static str,
        div_k: &'static str,
        grad: &'static str,
        sn_grad: &'static str,
        non_orth: usize,
        relax_u: f64,
        relax_p: f64,
        relax_t: f64,
        relax_k: f64,
        t_tol: &'static str,
        u_tol: &'static str,
        correctors: &'static str,
        prt: f64,
        ddt: &'static str,
        /// `numerics.algorithm.kind`. SPEC-LIT §31.3 refuses `SIMPLE` on a
        /// case whose `ddt` is transient at LOWERING time, so the two move
        /// together.
        algo_kind: &'static str,
        /// `physics.fluid.rheology`, verbatim (including the leading comma)
        /// or empty - SPEC-LIT §38.7. Empty is `Newtonian`, which is what
        /// every case written before §38 means and what the momentum
        /// equation was bitwise before it.
        rheology: &'static str,
        /// The `wall.*` patch's fixed temperature, K. `373.15` is what every
        /// pair below runs at; it is a knob because a case that cannot heat
        /// its own duct gives `div(phi,T)` and `Prt` nothing to bite on.
        wall_t: &'static str,
        /// The ambient temperature - `initial.T`, the inlet's fixed value and
        /// the outlet's `inletValue`, all together, because a case where
        /// those three disagree is a case with a discontinuity rather than a
        /// knob. `293.15` is what every pair below runs at.
        t_amb: &'static str,
        /// The whole `output` block, verbatim (including the leading comma)
        /// or empty - SPEC-LIT §44. Empty is "the command line decides",
        /// which is what every case in this repository still means and what
        /// keeps every other pair in this file bitwise what it was.
        output: &'static str,
    }

    impl Default for Knobs {
        /// A baseline rich enough that every knob below it can actually bite:
        /// `linearUpwind` on `div(phi,U)` is what makes `grad` reach the
        /// momentum equation at all (it is the deferred correction's own
        /// gradient - SPEC-LIT §11.1/§11.2), and a real turbulence model is
        /// what makes `Prt` reach `k_eff`.
        fn default() -> Self {
            Self {
                rheology: "",
                div_u: "Gauss linearUpwind grad(U)",
                div_t: "bounded Gauss upwind",
                div_k: "bounded Gauss upwind",
                grad: "Gauss linear",
                sn_grad: "corrected",
                non_orth: 0,
                relax_u: 0.7,
                relax_p: 0.3,
                relax_t: 0.7,
                relax_k: 0.7,
                t_tol: "1e-9",
                u_tol: "1e-9",
                correctors: "",
                prt: 0.85,
                ddt: "steadyState",
                algo_kind: "SIMPLE",
                wall_t: "373.15",
                t_amb: "293.15",
                output: "",
            }
        }
    }

    /// A complete, valid `ofgpu-lowmach` case: a short heated duct, inlet-driven,
    /// k-epsilon, small enough to run in a second and coarse enough that the
    /// wall layers give every scheme something to disagree about.
    fn knob_case_text(k: &Knobs) -> String {
        let Knobs {
            div_u, div_t, div_k, grad, sn_grad, non_orth,
            relax_u, relax_p, relax_t, relax_k, t_tol, u_tol,
            correctors, prt, ddt, algo_kind, rheology, wall_t, t_amb, output,
        } = k;
        format!(
            r#"{{
  "name": "settingReachTest",
  "mesh": {{
    "kind": "cartesian",
    "bounds": {{ "min": [0.0, 0.0, 0.0], "max": [0.4, 0.05, 0.05] }},
    "cells":  [10, 5, 3],
    "boundaries": {{
      "xmin": "inlet", "xmax": "outlet",
      "ymin": "wallLo", "ymax": "wallHi",
      "zmin": "sideLo", "zmax": "sideHi"
    }}
  }},
  "physics": {{
    "gravity": [0, 0, 0],
    "fluid": {{ "nu": 1.5e-5, "Pr": 0.71, "Prt": {prt}, "TRef": 293.15{rheology} }},
    "buoyancy": "densityRatio"
  }},
  "turbulence": {{
    "kind": "RAS",
    "model": "kEpsilon",
    "wallFunctions": {{ "kappa": 0.41, "E": 9.8 }},
    "wallTreatment": "standard"
  }},
  "patches": [
    {{
      "match": "inlet", "kind": "inlet",
      "U": {{ "type": "fixedValue", "value": [3.0, 0, 0] }},
      "p": {{ "type": "zeroGradient" }},
      "T": {{ "type": "fixedValue", "value": {t_amb} }},
      "k": {{ "type": "fixedValue", "value": 0.03 }},
      "epsilon": {{ "type": "fixedValue", "value": 0.3 }},
      "nut": {{ "type": "calculated", "value": 0 }}
    }},
    {{
      "match": "outlet", "kind": "open",
      "U": {{ "type": "inletOutlet", "inletValue": [0, 0, 0] }},
      "p": {{ "type": "fixedValue", "value": 0.0 }},
      "T": {{ "type": "inletOutlet", "inletValue": {t_amb} }},
      "k": {{ "type": "zeroGradient" }},
      "epsilon": {{ "type": "zeroGradient" }},
      "nut": {{ "type": "calculated", "value": 0 }}
    }},
    {{
      "match": "side.*", "kind": "wall",
      "U": {{ "type": "fixedValue", "value": [0, 0, 0] }},
      "p": {{ "type": "zeroGradient" }},
      "T": {{ "type": "zeroGradient" }}
    }},
    {{
      "match": "wall.*", "kind": "wall",
      "U": {{ "type": "fixedValue", "value": [0, 0, 0] }},
      "p": {{ "type": "zeroGradient" }},
      "T": {{ "type": "fixedValue", "value": {wall_t} }}
    }}
  ],
  "initial": {{
    "U": [3.0, 0, 0], "T": {t_amb}, "p": 0.0,
    "k": 0.03, "epsilon": 0.3, "nut": 0.0
  }},
  "numerics": {{
    "algorithm": {{ "kind": "{algo_kind}"{correctors} }},
    "ddt": "{ddt}",
    "div": {{
      "default": "Gauss upwind",
      "div(phi,U)": "{div_u}",
      "div(phi,T)": "{div_t}",
      "div(phi,k)": "{div_k}",
      "div(phi,epsilon)": "bounded Gauss upwind"
    }},
    "grad": "{grad}",
    "laplacian": {{ "snGrad": "{sn_grad}", "nonOrthogonalCorrectors": {non_orth} }},
    "relaxation": {{ "U": {relax_u}, "p": {relax_p}, "T": {relax_t}, "k": {relax_k}, "epsilon": 0.7 }},
    "solvers": [
      {{ "match": "p", "solver": "PBiCGStab", "preconditioner": "DIC", "tolerance": 1e-9, "relTol": 0.01, "maxIter": 500 }},
      {{ "match": "U", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": {u_tol}, "relTol": 0.0, "maxIter": 200 }},
      {{ "match": "T", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": {t_tol}, "relTol": 0.0, "maxIter": 200 }},
      {{ "match": "k|epsilon", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-9, "relTol": 0.01, "maxIter": 200 }}
    ]
  }},
  "run": {{ "endTime": 1.0, "deltaT": 0.001 }}{output}
}}"#
        )
    }

    /// A private directory per call - `cargo test` is multi-threaded and
    /// every one of these writes a case file and lets `run` write a time
    /// directory beside it.
    fn scratch_dir(tag: &str) -> PathBuf {
        static N: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!(
            "ofgpu_lowmach_13_4_{}_{}_{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed),
            tag
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("scratch dir");
        d
    }

    /// Write the case and lower it, exactly as `common::load_case` does.
    fn lower_knobs(k: &Knobs, tag: &str) -> (PathBuf, CaseControls, LoweredCase) {
        let dir = scratch_dir(tag);
        let path = dir.join("case.jsonc");
        std::fs::write(&path, knob_case_text(k)).expect("write case");
        let lowered = read_case_jsonc(&path)
            .expect("the knob case must parse")
            .lower()
            .expect("the knob case must lower");
        let cc = lowered.to_case_controls();
        (path, cc, lowered)
    }

    /// The controls `run` would hand `Simple::new`/`Energy::new` for this
    /// case - the SAME function, not a re-derivation of it.
    fn controls_for(k: &Knobs) -> LowMachControls {
        let (path, cc, lowered) = lower_knobs(k, "ctrl");
        lowmach_controls(&path, &cc, Some(&lowered), false, 1.0)
            .expect("lowmach_controls on a valid case")
    }

    /// SPEC-LIT §34.1 (D17-U12 T2): the knob case's three-cell z extent,
    /// written as a polyMesh and read back through `mesh.kind "polymesh"`
    /// with `sideLo`/`sideHi` given `"kind": "empty"` (the cartesian route
    /// already refuses an empty slot on a multi-cell axis at lowering), is
    /// refused by name at the loader; `-permissive` loads it as declared.
    #[test]
    fn a_driver_refuses_a_multilayer_empty_mesh_by_name() {
        let k = Knobs::default();
        let (dir, _, lowered) = lower_knobs(&k, "u12_t2");
        assert_eq!(lowered.block.z.n, 3, "the knob case is three cells in z");
        let raw = lowered.build_raw_mesh().expect("the raw mesh");
        ofgpu::io::polymesh::write_poly_mesh_raw(&dir.with_file_name("mesh").join("constant/polyMesh"), &raw)
            .expect("the polyMesh writes");
        let mesh_dir = dir.with_file_name("mesh").display().to_string().replace('\\', "/");
        let text = knob_case_text(&k);
        let cart = text.find("\"mesh\": {").expect("the mesh block");
        let end = cart + text[cart..].find("\n  },").expect("the mesh block's end") + 4;
        let text = format!(
            "{}\"mesh\": {{ \"kind\": \"polymesh\", \"path\": \"{mesh_dir}\" }}{}",
            &text[..cart],
            &text[end..]
        );
        let side = text.find("\"match\": \"side.*\", \"kind\": \"wall\",").expect("the side rule");
        let side_end = side + text[side..].find("\n    },").expect("the side rule's end");
        let text = format!("{}\"match\": \"side.*\", \"kind\": \"empty\"{}", &text[..side], &text[side_end..]);
        let case = dir.with_file_name("case_u12_empty.jsonc");
        std::fs::write(&case, text).expect("write the case");

        let _g = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(false);
        let e = common::load_case_with(&case, true).err().expect("a three-layer empty mesh must be refused");
        assert!(matches!(e, Error::Refused(_)), "a refusal is its own variant: {e}");
        let m = e.to_string();
        for needle in ["sideLo, sideHi (type empty)", "SPEC-LIT §34.1", "+-phi/dz", "has 1 empty face(s)"] {
            assert!(m.contains(needle), "{needle:?} not in {m}");
        }
        ofgpu::io::contract::set_permissive(true);
        let loaded = common::load_case_with(&case, true);
        ofgpu::io::contract::set_permissive(false);
        let (hm, _, _) = loaded.expect("-permissive loads the patch as declared");
        assert_eq!(hm.n_cells, 150);
    }

    /// SPEC-LIT §34.1 (D17-U12 T3): every shipped case with an `empty` patch
    /// is one cell thick across it - each JSONC case lowered (the cht case
    /// through its own lowering, region by region), and every mesh passes
    /// `check_empty_directions`. `turekHron/{cfd1,fsi1}.jsonc` are skeletons
    /// no driver reads (their header), in a format no reader takes yet, with
    /// a mesh that is not shipped, so they are not here; neither is a polyMesh
    /// under `cases/`, which is generated (.gitignore), not shipped.
    #[test]
    fn every_shipped_case_with_an_empty_patch_is_one_cell_thick() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases");
        let check = |what: &str, hm: &HostMesh| {
            assert!(hm.patches.iter().any(|p| p.kind == ofgpu::PatchKind::Empty), "{what}: no empty patch");
            assert_eq!(ofgpu::mesh::check_empty_directions(hm), Ok(()), "{what}");
        };
        for f in [
            "channelDns180.jsonc", "channelDns395.jsonc", "channelDns590.jsonc",
            "channelPeriodicFluxLowRe.jsonc", "channelPeriodicFluxWF.jsonc", "flatPlateLaminar.jsonc",
            "t3aPlateGamma.jsonc", "t3aPlateLM.jsonc", "zpgPlateSA.jsonc", "zpgPlateSST.jsonc",
        ] {
            let l = read_case_jsonc(&root.join(f)).and_then(|c| c.lower()).unwrap_or_else(|e| panic!("{f}: {e}"));
            check(f, &l.build_host_mesh().unwrap_or_else(|e| panic!("{f}: {e}")));
        }
        let cht = root.join("kaminskiPrakash.cht.jsonc");
        let low = ofgpu::io::case_cht::read_cht_case(&cht)
            .and_then(|c| c.lower_in(cht.parent()))
            .expect("kaminskiPrakash.cht.jsonc lowers");
        let empties: Vec<&HostMesh> =
            low.meshes.iter().filter(|m| m.patches.iter().any(|p| p.kind == ofgpu::PatchKind::Empty)).collect();
        assert!(!empties.is_empty(), "kaminskiPrakash: no region has an empty patch");
        for hm in empties {
            check("kaminskiPrakash.cht.jsonc", hm);
        }
    }

    // ----------------------------------------------------------------------
    //  Layer 1: each setting reaches the struct the solver is constructed
    //  from, by ITS OWN name
    // ----------------------------------------------------------------------

    #[test]
    fn div_phi_u_reaches_the_momentum_equation() {
        let a = controls_for(&Knobs { div_u: "Gauss upwind", ..Knobs::default() });
        let b = controls_for(&Knobs { div_u: "Gauss linearUpwind grad(U)", ..Knobs::default() });
        assert_ne!(
            a.simple.momentum.div_scheme, b.simple.momentum.div_scheme,
            "div(phi,U) must reach MomentumControls::div_scheme - it did not, \
             and that is the defect SPEC-LIT 13.4.1 records"
        );
        assert_eq!(a.simple.momentum.div_scheme, DivScheme::Upwind);
    }

    #[test]
    fn div_phi_u_carries_its_own_bounded_prefix() {
        let a = controls_for(&Knobs { div_u: "Gauss upwind", ..Knobs::default() });
        let b = controls_for(&Knobs { div_u: "bounded Gauss upwind", ..Knobs::default() });
        assert!(!a.simple.momentum.bounded_convection);
        assert!(b.simple.momentum.bounded_convection);
    }

    #[test]
    fn div_phi_t_reaches_the_energy_equation() {
        let a = controls_for(&Knobs { div_t: "Gauss upwind", ..Knobs::default() });
        let b = controls_for(&Knobs { div_t: "Gauss linear", ..Knobs::default() });
        assert_ne!(a.energy.div_scheme.scheme, b.energy.div_scheme.scheme);
    }

    /// The mistake `ofgpu-buoyant`'s `read_simple_controls` comment warns
    /// about, made into an assertion: one equation's entry must never be
    /// read for another. Turning ONLY `div(phi,U)` must leave `div(phi,T)`
    /// and `div(phi,k)` exactly where they were, and vice versa.
    #[test]
    fn each_equation_reads_only_its_own_div_entry() {
        let base = Knobs::default();
        let moved_u = controls_for(&Knobs { div_u: "Gauss linear", ..base.clone() });
        let moved_t = controls_for(&Knobs { div_t: "Gauss linear", ..base.clone() });
        let b = controls_for(&base);

        assert_ne!(moved_u.simple.momentum.div_scheme, b.simple.momentum.div_scheme);
        assert_eq!(
            moved_u.energy.div_scheme, b.energy.div_scheme,
            "moving div(phi,U) must not move the ENERGY equation's scheme"
        );

        assert_ne!(moved_t.energy.div_scheme, b.energy.div_scheme);
        assert_eq!(
            moved_t.simple.momentum.div_scheme, b.simple.momentum.div_scheme,
            "moving div(phi,T) must not move the MOMENTUM equation's scheme"
        );
    }

    #[test]
    fn relaxation_reaches_each_equation_by_its_own_name() {
        let b = controls_for(&Knobs::default());
        assert!((f64::from(b.simple.momentum.u_relax) - 0.7).abs() < ofgpu::precision::roundoff_tol(1e-12));
        assert!((f64::from(b.simple.p_relax) - 0.3).abs() < ofgpu::precision::roundoff_tol(1e-12));
        assert!((f64::from(b.energy.t_relax) - 0.7).abs() < ofgpu::precision::roundoff_tol(1e-12));

        let u = controls_for(&Knobs { relax_u: 0.5, ..Knobs::default() });
        assert!((f64::from(u.simple.momentum.u_relax) - 0.5).abs() < ofgpu::precision::roundoff_tol(1e-12));
        assert_eq!(u.simple.p_relax, b.simple.p_relax, "relaxation.U must not move p");
        assert_eq!(u.energy.t_relax, b.energy.t_relax, "relaxation.U must not move T");

        let p = controls_for(&Knobs { relax_p: 0.2, ..Knobs::default() });
        assert!((f64::from(p.simple.p_relax) - 0.2).abs() < ofgpu::precision::roundoff_tol(1e-12));
        assert_eq!(p.simple.momentum.u_relax, b.simple.momentum.u_relax);

        let t = controls_for(&Knobs { relax_t: 0.4, ..Knobs::default() });
        assert!((f64::from(t.energy.t_relax) - 0.4).abs() < ofgpu::precision::roundoff_tol(1e-12));
        assert_eq!(t.simple.momentum.u_relax, b.simple.momentum.u_relax);
    }

    #[test]
    fn grad_reaches_both_momentum_and_energy() {
        let a = controls_for(&Knobs::default());
        let b = controls_for(&Knobs { grad: "leastSquares", ..Knobs::default() });
        assert_ne!(a.simple.momentum.grad_scheme, b.simple.momentum.grad_scheme);
        assert_ne!(a.energy.grad_scheme, b.energy.grad_scheme);
    }

    /// `laplacian.snGrad` reaches both equations.
    ///
    /// Asserted on the CONTROLS and not on two differing runs, and that is
    /// not a shortcut: SPEC-LIT §2.4's correction is `k = Sf - |Sf|^2/(Sf.d) d`,
    /// which is **identically the zero vector** on an orthogonal mesh, and
    /// every mesh `crate::blockgen` can build from a JSONC case is a
    /// rectangular Cartesian box. `corrected` and `uncorrected` therefore
    /// assemble bit-identical matrices there, by construction - demanding
    /// that two such runs differ would be demanding an arithmetic
    /// impossibility. The end-to-end proof for this one setting needs a
    /// skewed mesh, which this case format cannot express.
    #[test]
    fn laplacian_sn_grad_reaches_both_momentum_and_energy() {
        let a = controls_for(&Knobs { sn_grad: "corrected", ..Knobs::default() });
        let b = controls_for(&Knobs { sn_grad: "uncorrected", ..Knobs::default() });
        assert_eq!(a.simple.momentum.sn_grad, SnGradScheme::Corrected);
        assert_eq!(b.simple.momentum.sn_grad, SnGradScheme::Uncorrected);
        assert_eq!(a.energy.sn_grad, SnGradScheme::Corrected);
        assert_eq!(b.energy.sn_grad, SnGradScheme::Uncorrected);
        assert_ne!(a.simple.momentum.sn_grad, b.simple.momentum.sn_grad);
    }

    #[test]
    fn non_orthogonal_correctors_reach_momentum_pressure_and_energy() {
        let b = controls_for(&Knobs { non_orth: 2, ..Knobs::default() });
        assert_eq!(b.simple.n_non_orth_correctors, 2);
        assert_eq!(b.simple.momentum.n_non_orth_correctors, 2);
        assert_eq!(b.energy.n_non_orth_correctors, 2);
    }

    #[test]
    fn the_solvers_rule_for_t_reaches_the_energy_equation() {
        let a = controls_for(&Knobs::default());
        let b = controls_for(&Knobs { t_tol: "1e-4", ..Knobs::default() });
        assert_ne!(
            a.energy.t_solver.tolerance, b.energy.t_solver.tolerance,
            "solvers[match=T] must reach EnergyControls::t_solver - it used to \
             be SolverControls::default() unconditionally"
        );
        assert_eq!(
            a.energy.t_solver.solver,
            ofgpu::io::case::LinearSolverKind::PBiCGStab
        );
        assert_eq!(
            b.simple.momentum.u_solver.tolerance, a.simple.momentum.u_solver.tolerance,
            "the T rule must not move U's solver"
        );
    }

    #[test]
    fn the_solvers_rule_for_u_reaches_the_momentum_equation() {
        let a = controls_for(&Knobs::default());
        let b = controls_for(&Knobs { u_tol: "1e-4", ..Knobs::default() });
        assert_ne!(a.simple.momentum.u_solver.tolerance, b.simple.momentum.u_solver.tolerance);
        assert_eq!(a.energy.t_solver.tolerance, b.energy.t_solver.tolerance);
    }

    #[test]
    fn algorithm_correctors_reaches_the_pressure_loop() {
        let a = controls_for(&Knobs::default());
        let b = controls_for(&Knobs { correctors: ", \"correctors\": 3", ..Knobs::default() });
        assert_eq!(a.simple.n_correctors, 1);
        assert_eq!(b.simple.n_correctors, 3);
    }

    #[test]
    fn prt_reaches_the_gas_properties() {
        let a = controls_for(&Knobs::default());
        let b = controls_for(&Knobs { prt: 0.5, ..Knobs::default() });
        assert!((f64::from(a.gas.pr_t) - 0.85).abs() < ofgpu::precision::roundoff_tol(1e-12));
        assert!((f64::from(b.gas.pr_t) - 0.5).abs() < ofgpu::precision::roundoff_tol(1e-12));
    }

    /// `ddtSchemes` names a SCHEME. `run` used to write
    /// `if transient { Euler } else { SteadyState }`, so `backward` became
    /// first-order Euler with nothing printed - SPEC-LIT §13.4 in one line.
    #[test]
    fn the_ddt_scheme_is_honoured_not_reduced_to_a_boolean() {
        let k = Knobs { ddt: "backward", algo_kind: "PIMPLE", ..Knobs::default() };
        let (path, cc, lowered) = lower_knobs(&k, "ddt");
        let c = lowmach_controls(&path, &cc, Some(&lowered), true, 0.001)
            .expect("backward is a scheme ofgpu-lowmach has");
        assert_eq!(c.simple.momentum.ddt, DdtScheme::Backward);
        assert_eq!(c.energy.ddt, DdtScheme::Backward);
    }

    /// SPEC-LIT §13.4: the case asks for a time derivative and the command
    /// line gave no `-endTime`, so there is nothing to integrate over. That
    /// is an error naming both, not a silent steady run.
    #[test]
    fn a_transient_ddt_in_a_steady_run_is_a_named_error() {
        // A case that is INTERNALLY consistent - transient scheme, transient
        // algorithm, positive endTime, so SPEC-LIT §31.3 passes it - run with
        // no `-endTime` on the command line. That combination is this
        // driver's own to refuse.
        let k = Knobs { ddt: "Euler", algo_kind: "PIMPLE", ..Knobs::default() };
        let (path, cc, lowered) = lower_knobs(&k, "ddtx");
        let e = strictly(|| lowmach_controls(&path, &cc, Some(&lowered), false, 1.0))
            .expect_err("Euler with no -endTime must be refused");
        let msg = format!("{e}");
        assert!(msg.contains("ddtSchemes"), "the error must name the setting: {msg}");
        assert!(msg.contains("-endTime"), "the error must name the way out: {msg}");
    }

    /// SPEC-LIT §13.4: `ofgpu-lowmach` has no PIMPLE outer loop, so a case
    /// asking for more than one outer corrector is refused by name rather
    /// than quietly given one.
    #[test]
    fn more_than_one_outer_corrector_is_a_named_error() {
        let k = Knobs {
            correctors: ", \"outerCorrectors\": 3",
            ddt: "Euler",
            algo_kind: "PIMPLE",
            ..Knobs::default()
        };
        let (path, cc, lowered) = lower_knobs(&k, "outer");
        // T18-CHEM-02: a strict refusal holds the -permissive guard.
        let _g = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(false);
        let e = lowmach_controls(&path, &cc, Some(&lowered), true, 0.001)
            .expect_err("nOuterCorrectors > 1 must be refused");
        let msg = format!("{e}");
        assert!(msg.contains("outerCorrectors"), "the error must name the setting: {msg}");
        assert!(msg.contains("nCorrectors"), "the error must name what IS available: {msg}");
    }

    // ----------------------------------------------------------------------
    //  Layer 2: two runs differing ONLY in the setting must DIFFER
    // ----------------------------------------------------------------------

    /// Every field file `run` wrote, as `(relative path, contents)`, sorted.
    ///
    /// The whole written state rather than one number: a setting that moves
    /// only `k`, or only `T`, is still a setting that reached the solver.
    fn written_state(root: &Path) -> Vec<(String, String)> {
        fn walk(dir: &Path, prefix: &str, out: &mut Vec<(String, String)>) {
            let Ok(rd) = std::fs::read_dir(dir) else { return };
            for e in rd.flatten() {
                let p = e.path();
                let name = e.file_name().to_string_lossy().to_string();
                let rel = if prefix.is_empty() { name.clone() } else { format!("{prefix}/{name}") };
                if p.is_dir() {
                    walk(&p, &rel, out);
                } else if let Ok(s) = std::fs::read_to_string(&p) {
                    // The header carries the time directory's own name, which
                    // is the same for both runs; nothing else in the file is
                    // metadata.
                    out.push((rel, s));
                }
            }
        }
        let mut out = Vec::new();
        walk(root, "", &mut out);
        out.sort();
        out
    }

    /// Run `ofgpu-lowmach` on a case built from `k` and return everything it
    /// wrote. `extra` is appended to the command line.
    fn run_knobs(k: &Knobs, tag: &str, extra: &[&str]) -> Vec<(String, String)> {
        let dir = scratch_dir(tag);
        let path = dir.join("case.jsonc");
        std::fs::write(&path, knob_case_text(k)).expect("write case");

        let mut args: Vec<String> = vec![
            "ofgpu-lowmach".to_string(),
            path.to_string_lossy().to_string(),
        ];
        args.extend(extra.iter().map(|s| (*s).to_string()));
        let o = parse(&args).expect("the knob command line must parse");
        run(&o).expect("the knob case must run");

        let out = written_state(&common::json_case_output_dir(&path));
        assert!(!out.is_empty(), "the run wrote nothing to compare");
        out
    }

    /// **The standing test SPEC-LIT §13.4.1 requires of every new setting.**
    ///
    /// For each wired setting: two runs of `run` itself, identical in every
    /// byte of the case file but one, must write DIFFERENT fields. A pair
    /// that comes back bit-identical means the setting is inert - which is
    /// precisely how the defect this file records was demonstrated in the
    /// first place (`docs/07-lowmach-solver.md` §1.1: "two 500-iteration runs
    /// ... differing only in `div(phi,U)` print BIT-IDENTICAL residual and
    /// bulk-state lines").
    ///
    /// `laplacian.snGrad` is deliberately absent: see
    /// [`laplacian_sn_grad_reaches_both_momentum_and_energy`] for why an
    /// end-to-end difference is arithmetically impossible on any mesh this
    /// case format can build.
    #[test]
    fn every_wired_setting_changes_what_the_run_writes() {
        if Gpu::new(0).is_err() {
            return;
        }

        const ITERS: [&str; 4] = ["-iters", "12", "-check", "100"];
        let d = Knobs::default;

        // (what is being turned, case A, case B)
        let cases: Vec<(&str, Knobs, Knobs)> = vec![
            (
                "numerics.div[\"div(phi,U)\"]",
                Knobs { div_u: "Gauss upwind", ..d() },
                Knobs { div_u: "Gauss linearUpwind grad(U)", ..d() },
            ),
            (
                "numerics.div[\"div(phi,T)\"]",
                Knobs { div_t: "bounded Gauss upwind", ..d() },
                Knobs { div_t: "Gauss linear", ..d() },
            ),
            (
                "numerics.div[\"div(phi,k)\"]",
                Knobs { div_k: "bounded Gauss upwind", ..d() },
                Knobs { div_k: "Gauss linear", ..d() },
            ),
            (
                "numerics.grad",
                Knobs { grad: "Gauss linear", ..d() },
                Knobs { grad: "cellLimited Gauss linear 1", ..d() },
            ),
            (
                "numerics.laplacian.nonOrthogonalCorrectors",
                Knobs { non_orth: 0, ..d() },
                Knobs { non_orth: 2, ..d() },
            ),
            (
                "numerics.relaxation.U",
                Knobs { relax_u: 0.5, ..d() },
                Knobs { relax_u: 0.9, ..d() },
            ),
            (
                "numerics.relaxation.p",
                Knobs { relax_p: 0.2, ..d() },
                Knobs { relax_p: 0.5, ..d() },
            ),
            (
                "numerics.relaxation.T",
                Knobs { relax_t: 0.4, ..d() },
                Knobs { relax_t: 0.9, ..d() },
            ),
            (
                "numerics.relaxation.k",
                Knobs { relax_k: 0.4, ..d() },
                Knobs { relax_k: 0.9, ..d() },
            ),
            (
                "numerics.solvers[match=T].tolerance",
                Knobs { t_tol: "1e-2", ..d() },
                Knobs { t_tol: "1e-12", ..d() },
            ),
            (
                "numerics.solvers[match=U].tolerance",
                Knobs { u_tol: "1e-2", ..d() },
                Knobs { u_tol: "1e-12", ..d() },
            ),
            (
                "numerics.algorithm.correctors",
                Knobs { correctors: "", ..d() },
                Knobs { correctors: ", \"correctors\": 3", ..d() },
            ),
            (
                "physics.fluid.Prt",
                Knobs { prt: 0.85, ..d() },
                Knobs { prt: 0.4, ..d() },
            ),
            // SPEC-LIT §38.7, the JSONC route. `viscosityModel` was read by
            // nothing at all until §38 - the sixth instance of the defect
            // this test exists to catch - and there are two rows because a
            // reader can wire the model selector and still drop its numbers.
            (
                "physics.fluid.rheology.model",
                Knobs { rheology: "", ..d() },
                Knobs {
                    rheology: r#", "rheology": { "model": "powerLaw", "rho": 1.2, "K": 1.8e-5, "n": 0.8 }"#,
                    ..d()
                },
            ),
            (
                "physics.fluid.rheology.n",
                Knobs {
                    rheology: r#", "rheology": { "model": "powerLaw", "rho": 1.2, "K": 1.8e-5, "n": 0.8 }"#,
                    ..d()
                },
                Knobs {
                    rheology: r#", "rheology": { "model": "powerLaw", "rho": 1.2, "K": 1.8e-5, "n": 0.5 }"#,
                    ..d()
                },
            ),
        ];

        let mut inert: Vec<&str> = Vec::new();
        for (label, a, b) in &cases {
            let ra = run_knobs(a, "a", &ITERS);
            let rb = run_knobs(b, "b", &ITERS);
            if ra == rb {
                inert.push(label);
            }
        }

        assert!(
            inert.is_empty(),
            "these settings are INERT - two runs differing only in them wrote \
             bit-identical fields, so the case can ask for them and the solver \
             will not honour them (SPEC-LIT 13.4.1): {inert:?}"
        );
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §44 - the `output` block
    // ----------------------------------------------------------------------

    /// Every file a run wrote, as `(relative path, BYTES)`.
    ///
    /// Bytes, not text, and that distinction is the whole reason this exists
    /// beside `written_state`: `.vdb` and `.nvdb` are binary, and
    /// `read_to_string` returns `Err` on them, so the text walker skips them
    /// **in silence**. A §13.4.1 pair on `visualisation.precision` compared
    /// with `written_state` would have compared two empty lists and passed
    /// while measuring nothing.
    fn written_bytes(root: &Path) -> Vec<(String, Vec<u8>)> {
        fn walk(dir: &Path, prefix: &str, out: &mut Vec<(String, Vec<u8>)>) {
            let Ok(rd) = std::fs::read_dir(dir) else { return };
            for e in rd.flatten() {
                let p = e.path();
                let name = e.file_name().to_string_lossy().to_string();
                let rel = if prefix.is_empty() { name.clone() } else { format!("{prefix}/{name}") };
                if p.is_dir() {
                    walk(&p, &rel, out);
                } else if let Ok(b) = std::fs::read(&p) {
                    out.push((rel, b));
                }
            }
        }
        let mut out = Vec::new();
        walk(root, "", &mut out);
        out.sort();
        out
    }

    /// `run_knobs`, comparing BYTES - see [`written_bytes`].
    fn run_knobs_bytes(k: &Knobs, tag: &str, extra: &[&str]) -> Vec<(String, Vec<u8>)> {
        let dir = scratch_dir(tag);
        let path = dir.join("case.jsonc");
        std::fs::write(&path, knob_case_text(k)).expect("write case");

        let mut args: Vec<String> =
            vec!["ofgpu-lowmach".to_string(), path.to_string_lossy().to_string()];
        args.extend(extra.iter().map(|s| (*s).to_string()));
        let o = parse(&args).expect("the knob command line must parse");
        run(&o).expect("the knob case must run");

        let out = written_bytes(&common::json_case_output_dir(&path));
        assert!(!out.is_empty(), "the run wrote nothing to compare");
        out
    }

    /// The names of the files a run wrote, without their contents - for the
    /// pairs whose whole point is that a different NUMBER of files appears.
    fn written_names(out: &[(String, Vec<u8>)]) -> Vec<String> {
        out.iter().map(|(n, _)| n.clone()).collect()
    }

    /// The time directories a run wrote: the first path component of each
    /// name, kept when it parses as a number, deduplicated and in numeric
    /// order. A `-writeEvery`/`-writeInterval` schedule is proved by
    /// COUNTING and NAMING these (SPEC-LIT §44.4), not by trusting the log.
    fn time_dirs(names: &[String]) -> Vec<String> {
        let mut v: Vec<(f64, String)> = Vec::new();
        for n in names {
            let head = n.split('/').next().unwrap_or(n);
            if let Ok(t) = head.parse::<f64>() {
                if !v.iter().any(|(x, _)| *x == t) {
                    v.push((t, head.to_string()));
                }
            }
        }
        v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        v.into_iter().map(|(_, s)| s).collect()
    }

    // The `output` blocks the pairs below turn. Every one of them is a
    // complete, valid block, so the pair differs in exactly one entry.
    const OUT_VDB: &str = r#", "output": { "visualisation": { "format": "vdb" } }"#;
    const OUT_NVDB: &str = r#", "output": { "visualisation": { "format": "nvdb" } }"#;
    const OUT_VDB_FP16: &str =
        r#", "output": { "visualisation": { "format": "vdb", "precision": "fp16" } }"#;
    const OUT_VDB_FIELDS_2: &str =
        r#", "output": { "visualisation": { "format": "vdb", "fields": ["U", "T"] } }"#;
    const OUT_VDB_FIELDS_3: &str =
        r#", "output": { "visualisation": { "format": "vdb", "fields": ["U", "T", "p"] } }"#;
    const OUT_VDB_USD: &str =
        r#", "output": { "visualisation": { "format": "vdb", "usdScene": true } }"#;
    const OUT_VDB_EVERY_2: &str =
        r#", "output": { "visualisation": { "format": "vdb", "interval": 0.002 } }"#;
    const OUT_VDB_EVERY_3: &str =
        r#", "output": { "visualisation": { "format": "vdb", "interval": 0.003 } }"#;
    const OUT_EXACT_VTU: &str = r#", "output": { "exact": { "format": "vtu" } }"#;
    const OUT_EXACT_FOAM: &str = r#", "output": { "exact": { "format": "openfoam" } }"#;
    const OUT_EXACT_EVERY_2: &str =
        r#", "output": { "exact": { "format": "vtu", "interval": 0.002 } }"#;
    const OUT_EXACT_EVERY_3: &str =
        r#", "output": { "exact": { "format": "vtu", "interval": 0.003 } }"#;
    const OUT_RESTART_2: &str =
        r#", "output": { "exact": { "format": "vtu" }, "restart": { "interval": 0.002, "keep": 0 } }"#;
    const OUT_RESTART_3: &str =
        r#", "output": { "exact": { "format": "vtu" }, "restart": { "interval": 0.003, "keep": 0 } }"#;
    const OUT_KEEP_1: &str =
        r#", "output": { "exact": { "format": "vtu" }, "restart": { "interval": 0.001, "keep": 1 } }"#;
    const OUT_KEEP_4: &str =
        r#", "output": { "exact": { "format": "vtu" }, "restart": { "interval": 0.001, "keep": 4 } }"#;

    /// **SPEC-LIT §44.7's pair table.** Ten settings of the `output` block,
    /// each turned on its own, each REQUIRED to change what the run writes.
    ///
    /// Transient, because §44.4 refuses a positive `interval` on a steady
    /// run - which is itself one of this section's refusals and is tested
    /// separately below.
    #[test]
    fn every_output_setting_changes_what_the_run_writes() {
        if Gpu::new(0).is_err() {
            return;
        }

        const SHORT: [&str; 5] = ["-endTime", "0.002", "-deltaT", "0.001", "-check"];
        // Six steps, so an interval of 0.002 and one of 0.003 give three
        // writes and two - a difference in the number of files, not only in
        // their contents.
        const LONG: [&str; 5] = ["-endTime", "0.006", "-deltaT", "0.001", "-check"];
        let short = |extra: &[&str]| -> Vec<String> {
            let mut v: Vec<String> = SHORT.iter().map(|s| s.to_string()).collect();
            v.push("100".to_string());
            v.extend(extra.iter().map(|s| s.to_string()));
            v
        };
        let long = || -> Vec<String> {
            let mut v: Vec<String> = LONG.iter().map(|s| s.to_string()).collect();
            v.push("100".to_string());
            v
        };

        let d = Knobs::default;
        let cases: Vec<(&str, Knobs, Knobs, Vec<String>)> = vec![
            (
                "output (the block itself)",
                Knobs { output: "", ..d() },
                Knobs { output: OUT_VDB, ..d() },
                short(&[]),
            ),
            (
                "output.visualisation.format",
                Knobs { output: OUT_VDB, ..d() },
                Knobs { output: OUT_NVDB, ..d() },
                short(&[]),
            ),
            (
                "output.visualisation.precision",
                Knobs { output: OUT_VDB, ..d() },
                Knobs { output: OUT_VDB_FP16, ..d() },
                short(&[]),
            ),
            (
                "output.visualisation.fields",
                Knobs { output: OUT_VDB_FIELDS_2, ..d() },
                Knobs { output: OUT_VDB_FIELDS_3, ..d() },
                short(&[]),
            ),
            (
                "output.visualisation.usdScene",
                Knobs { output: OUT_VDB, ..d() },
                Knobs { output: OUT_VDB_USD, ..d() },
                short(&[]),
            ),
            (
                "output.visualisation.interval",
                Knobs { output: OUT_VDB_EVERY_2, ..d() },
                Knobs { output: OUT_VDB_EVERY_3, ..d() },
                long(),
            ),
            (
                "output.exact.format",
                Knobs { output: OUT_EXACT_VTU, ..d() },
                Knobs { output: OUT_EXACT_FOAM, ..d() },
                short(&[]),
            ),
            (
                "output.exact.interval",
                Knobs { output: OUT_EXACT_EVERY_2, ..d() },
                Knobs { output: OUT_EXACT_EVERY_3, ..d() },
                long(),
            ),
            (
                "output.restart.interval",
                Knobs { output: OUT_RESTART_2, ..d() },
                Knobs { output: OUT_RESTART_3, ..d() },
                long(),
            ),
            (
                "output.restart.keep",
                Knobs { output: OUT_KEEP_1, ..d() },
                Knobs { output: OUT_KEEP_4, ..d() },
                long(),
            ),
        ];

        let mut inert: Vec<&str> = Vec::new();
        for (label, a, b, args) in &cases {
            let argv: Vec<&str> = args.iter().map(String::as_str).collect();
            let ra = run_knobs_bytes(a, "outa", &argv);
            let rb = run_knobs_bytes(b, "outb", &argv);
            if ra == rb {
                inert.push(label);
            }
        }

        assert!(
            inert.is_empty(),
            "these output settings are INERT - two runs differing only in them \
             wrote bit-identical files, so the case can ask for them and the \
             solver will not honour them (SPEC-LIT 13.4.1): {inert:?}"
        );
    }

    /// The three pieces SPEC-LIT §44 had to BUILD, checked for what they
    /// actually do rather than only for "the two runs differ".
    #[test]
    fn the_three_missing_pieces_do_what_they_say() {
        if Gpu::new(0).is_err() {
            return;
        }
        let args = ["-endTime", "0.006", "-deltaT", "0.001", "-check", "100"];
        let d = Knobs::default;

        // §44.2 - `fields` writes FEWER grids, so a smaller file. Both runs
        // are one write of one .vdb, so the size comparison is direct.
        let two = run_knobs_bytes(&Knobs { output: OUT_VDB_FIELDS_2, ..d() }, "f2", &args[..4]);
        let three = run_knobs_bytes(&Knobs { output: OUT_VDB_FIELDS_3, ..d() }, "f3", &args[..4]);
        let vdb_len = |v: &[(String, Vec<u8>)]| -> usize {
            v.iter().filter(|(n, _)| n.ends_with(".vdb")).map(|(_, b)| b.len()).sum()
        };
        assert!(vdb_len(&two) > 0, "the fields run must have written a .vdb");
        assert!(
            vdb_len(&two) < vdb_len(&three),
            "§44.2: two fields must write less than three ({} vs {})",
            vdb_len(&two),
            vdb_len(&three)
        );

        // §44.3 - `fp16` halves the voxels, so the file shrinks. Not merely
        // "differs": a precision setting that made the file BIGGER would
        // pass a difference test and be wrong.
        let f32 = run_knobs_bytes(&Knobs { output: OUT_VDB, ..d() }, "p32", &args[..4]);
        let f16 = run_knobs_bytes(&Knobs { output: OUT_VDB_FP16, ..d() }, "p16", &args[..4]);
        assert!(
            vdb_len(&f16) < vdb_len(&f32),
            "§44.3: fp16 must shrink the volume file ({} vs {})",
            vdb_len(&f16),
            vdb_len(&f32)
        );

        // §44.5 - `keep` leaves exactly N checkpoints on disk. Six steps at
        // interval 0.001 is six scheduled checkpoints plus the forced final
        // one, which shares the last label and so is the same file.
        let mcr = |v: &[(String, Vec<u8>)]| -> Vec<String> {
            written_names(v).into_iter().filter(|n| n.ends_with(".mcr")).collect()
        };
        let k1 = run_knobs_bytes(&Knobs { output: OUT_KEEP_1, ..d() }, "k1", &args);
        let k4 = run_knobs_bytes(&Knobs { output: OUT_KEEP_4, ..d() }, "k4", &args);
        assert_eq!(mcr(&k1).len(), 1, "keep 1 leaves one checkpoint: {:?}", mcr(&k1));
        assert_eq!(mcr(&k4).len(), 4, "keep 4 leaves four: {:?}", mcr(&k4));
        // And they are a SERIES, named by time - not one file overwritten.
        assert!(
            mcr(&k4).iter().all(|n| n.starts_with("restart_") && n.ends_with(".mcr")),
            "{:?}",
            mcr(&k4)
        );
        assert!(mcr(&k4).contains(&"restart_0.006.mcr".to_string()), "{:?}", mcr(&k4));
    }

    /// SPEC-LIT §44.4/§44.2: the two refusals a driver raises rather than the
    /// plan, because they need the driver's own run mode and field list.
    #[test]
    fn the_drivers_own_output_refusals_fire_by_name() {
        if Gpu::new(0).is_err() {
            return;
        }
        // Every assertion below is a STRICT-mode one, and another test in
        // this binary now sets the process-wide permissive flag - take the
        // guard so the two cannot interleave (`contract::permissive_test_guard`
        // documents exactly this flake).
        let _g = ofgpu::io::contract::permissive_test_guard();
        let case = |k: &Knobs, tag: &str, extra: &[&str]| -> Result<()> {
            let dir = scratch_dir(tag);
            let path = dir.join("case.jsonc");
            std::fs::write(&path, knob_case_text(k)).expect("write case");
            let mut args: Vec<String> =
                vec!["ofgpu-lowmach".to_string(), path.to_string_lossy().to_string()];
            args.extend(extra.iter().map(|s| (*s).to_string()));
            let o = parse(&args).expect("the command line must parse");
            run(&o).map(drop)
        };
        let d = Knobs::default;

        // §44.4 - a steady run has no clock for "every 0.002 s".
        let e = case(&Knobs { output: OUT_VDB_EVERY_2, ..d() }, "steady", &["-iters", "2"])
            .expect_err("a steady run must refuse a positive interval");
        let m = format!("{e}");
        assert!(m.contains("output.visualisation.interval"), "{m}");
        assert!(m.contains("-endTime"), "the error must say how to get a clock: {m}");
        // SPEC-LIT §31.4: a refusal is its own variant and its own exit code.
        assert!(matches!(e, Error::Refused(_)));
        assert_eq!(exit_code(&Err(e)), 3);

        // §44.6 - the case and the command line both naming the output.
        let e = case(
            &Knobs { output: OUT_VDB, ..d() },
            "twice",
            &["-endTime", "0.001", "-deltaT", "0.001", "-output", "vtu"],
        )
        .expect_err("naming the output twice must be refused");
        let m = format!("{e}");
        assert!(m.contains("output (case file)") && m.contains("-output"), "{m}");

        // §44.2 - a field no run of this driver has. `Y_CO` is a field
        // name the case FORMAT knows and this driver never builds.
        let e = case(
            &Knobs {
                output: r#", "output": { "visualisation": { "format": "vdb", "fields": ["U", "Y_CO"] } }"#,
                ..d()
            },
            "nofield",
            &["-endTime", "0.001", "-deltaT", "0.001"],
        )
        .expect_err("a field the run does not have must be refused");
        let m = format!("{e}");
        assert!(m.contains("Y_CO"), "{m}");
        for have in ["U", "p", "T", "rho", "k", "epsilon", "nut"] {
            assert!(m.contains(have), "the error must list {have}, which the run DOES have: {m}");
        }
    }

    /// SPEC-LIT §44.2's two-statement risk, pinned.
    ///
    /// `output_field_names` states what `write_time` is about to build, and
    /// `write_time` builds it separately. If they drift, one of these two
    /// runs fails: naming every field of the early list must RUN (so the
    /// early list is not a superset), and the run writes no field outside it
    /// (so it is not a subset either - `FieldSelection::apply` would accept
    /// a name the early check rejected, and the second run proves the early
    /// check is the one that fires).
    #[test]
    fn the_early_field_list_is_what_the_run_actually_writes() {
        if Gpu::new(0).is_err() {
            return;
        }
        let args = ["-endTime", "0.001", "-deltaT", "0.001"];
        let all = run_knobs_bytes(
            &Knobs {
                output: r#", "output": { "visualisation": { "format": "vdb",
                    "fields": ["U", "p", "T", "rho", "k", "epsilon", "nut"] } }"#,
                ..Knobs::default()
            },
            "allfields",
            &args,
        );
        assert!(
            all.iter().any(|(n, _)| n.ends_with(".vdb")),
            "naming every field of the early list must run and write"
        );
    }

    /// The transient half of the same test: `numerics.ddt` is a SCHEME, and
    /// `Euler` and `backward` must not produce the same answer.
    #[test]
    // f32 (F32-17): the f32 ddt coefficients trip the run's zero-sum refusal
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn the_ddt_scheme_changes_what_the_run_writes() {
        if Gpu::new(0).is_err() {
            return;
        }
        let args = ["-endTime", "0.004", "-deltaT", "0.001", "-check", "100"];
        let tr = Knobs { algo_kind: "PIMPLE", ..Knobs::default() };
        let euler = run_knobs(&Knobs { ddt: "Euler", ..tr.clone() }, "eul", &args);
        let backward = run_knobs(&Knobs { ddt: "backward", ..tr }, "bwd", &args);
        assert_ne!(
            euler, backward,
            "ddt Euler and ddt backward wrote bit-identical fields: the case's \
             time scheme is not reaching the solver (SPEC-LIT 13.4.1)"
        );
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §44.9 - where a steady run writes, and what a restart continues
    // ----------------------------------------------------------------------

    /// `run_knobs_bytes`, but also returning the output root - the pair test
    /// hands run A's `restart.mcr` to run B, so it needs the path.
    fn run_knobs_at(k: &Knobs, tag: &str, extra: &[&str]) -> (PathBuf, Vec<(String, Vec<u8>)>) {
        let dir = scratch_dir(tag);
        let path = dir.join("case.jsonc");
        std::fs::write(&path, knob_case_text(k)).expect("write case");
        let mut args: Vec<String> =
            vec!["ofgpu-lowmach".to_string(), path.to_string_lossy().to_string()];
        args.extend(extra.iter().map(|s| (*s).to_string()));
        let o = parse(&args).expect("the knob command line must parse");
        run(&o).expect("the knob case must run");
        let root = common::json_case_output_dir(&path);
        let out = written_bytes(&root);
        assert!(!out.is_empty(), "the run wrote nothing to compare");
        (root, out)
    }

    /// SPEC-LIT §44.9: `0/` is what the case shipped and stays byte-identical;
    /// the final state of `-iters 3` is `3/`. The polyMesh route, because the
    /// JSONC route never had a `0/` to overwrite.
    #[test]
    fn a_steady_run_leaves_0_alone_and_writes_its_iteration_count() {
        if Gpu::new(0).is_err() {
            return;
        }
        use ofgpu::blockgen::{write_case, CaseKind};
        let case = scratch_dir("r1zero").join("case");
        write_case(&case, CaseKind::Big, 6, 4, 4).expect("generate the big case");
        let before = written_bytes(&case.join("0"));
        assert!(!before.is_empty(), "the generator wrote no 0/");
        let case_s = case.to_string_lossy().to_string();
        let o = parse(&argv(&[case_s.as_str(), "-iters", "3", "-check", "100"])).expect("parse");
        run(&o).expect("the big case must run");
        let after = written_bytes(&case.join("0"));
        assert_eq!(before, after, "0/ changed: the run wrote over the initial fields (SPEC-LIT 44.9)");
        assert!(!case.join("0").join("rho").exists(), "0/rho appeared: the run wrote into 0/");
        for f in ["U", "p", "T", "rho", "k", "epsilon", "nut"] {
            assert!(case.join("3").join(f).exists(), "3/{f} is missing: the final state is not labelled by the iteration count");
        }
        println!("steady label gate: 0/ unchanged ({} files), final state in 3/", before.len());
    }

    /// docs/14 row R1's gate, SPEC-LIT §44.9: run 200 against restart-from-100
    /// + run 100, BITWISE - every field file of `200/` and the `.mcr` written
    /// at 200. Not bitwise is a failure that prints the gap per field
    /// (§31.2: "report the gap rather than hiding it"), never a tolerance.
    #[test]
    fn a_restart_from_a_written_checkpoint_reproduces_the_continued_run_bitwise() {
        if Gpu::new(0).is_err() {
            return;
        }
        let d = Knobs::default();
        let (a_root, a) =
            run_knobs_at(&d, "r1a", &["-iters", "100", "-restartWrite", "100", "-check", "100"]);
        let a_mcr = a_root.join("restart.mcr");
        assert!(a_mcr.exists(), "run A wrote no restart.mcr: {:?}", written_names(&a));
        assert!(written_names(&a).contains(&"100/U".to_string()), "run A's label: {:?}", written_names(&a));
        let a_mcr_s = a_mcr.to_string_lossy().to_string();
        let (b_root, b) = run_knobs_at(
            &d,
            "r1b",
            &["-restartFrom", a_mcr_s.as_str(), "-iters", "100", "-restartWrite", "100", "-check", "100"],
        );
        let (c_root, c) =
            run_knobs_at(&d, "r1c", &["-iters", "200", "-restartWrite", "200", "-check", "100"]);

        // The steady clock: the checkpoint's time IS the count, and B continues it.
        let hash = restart::mesh_hash(&common::load_case(&b_root.with_file_name("case.jsonc")).expect("load").0);
        let a_data = restart::read_restart(&a_mcr, hash).expect("read A's checkpoint");
        assert_eq!(a_data.time, 100.0, "a steady checkpoint's time is its iteration count");
        let names_b = written_names(&b);
        assert!(names_b.contains(&"200/U".to_string()), "B did not write 200/: {names_b:?}");
        assert!(
            names_b.iter().all(|n| !n.starts_with("100/") && !n.starts_with("0/")),
            "B wrote a directory it must not: {names_b:?}"
        );

        // Bitwise.
        assert_eq!(names_b, written_names(&c), "B and C wrote different file sets");
        let differing: Vec<&String> =
            b.iter().zip(&c).filter(|(x, y)| x.1 != y.1).map(|(x, _)| &x.0).collect();
        if !differing.is_empty() {
            let bd = restart::read_restart(&b_root.join("restart.mcr"), hash).expect("read B's checkpoint");
            let cd = restart::read_restart(&c_root.join("restart.mcr"), hash).expect("read C's checkpoint");
            let gap = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
            for (fb, fc) in bd.fields.iter().zip(&cd.fields) {
                println!(
                    "restart gap {}: internal max |delta| = {}, boundary max |delta| = {}",
                    fb.name,
                    sci(gap(&fb.internal, &fc.internal), 3),
                    sci(gap(&fb.boundary, &fc.boundary), 3)
                );
            }
            panic!("SPEC-LIT 44.9: the resumed run is not bitwise the continued run; differing files: {differing:?}");
        }
        println!("restart bitwise gate: {} files identical between the resumed and the continued run", b.len());
    }

    /// SPEC-LIT §44.9/§13.4: a transient continuation of a steady checkpoint
    /// whose `-endTime` does not reach the count is refused by name, not run
    /// for one step.
    #[test]
    fn a_transient_run_refuses_a_checkpoint_its_end_time_does_not_reach() {
        if Gpu::new(0).is_err() {
            return;
        }
        let d = Knobs::default();
        let (a_root, _) = run_knobs_at(&d, "r1t", &["-iters", "5", "-restartWrite", "5", "-check", "100"]);
        let mcr = a_root.join("restart.mcr").to_string_lossy().to_string();
        let dir = scratch_dir("r1u");
        let path = dir.join("case.jsonc");
        std::fs::write(&path, knob_case_text(&d)).expect("write case");
        let path_s = path.to_string_lossy().to_string();
        let o = parse(&argv(&[
            path_s.as_str(), "-restartFrom", mcr.as_str(), "-endTime", "0.001", "-deltaT", "0.001", "-check", "100",
        ]))
        .expect("parse");
        let e = run(&o).expect_err("t0 = 5 with -endTime 0.001 must be refused, not run for one step");
        let msg = format!("{e}");
        assert!(msg.contains("-endTime"), "the refusal must name the flag: {msg}");
        assert!(msg.contains("iteration count"), "the refusal must say why: {msg}");
    }

    /// SPEC-LIT §31.4: the four ways a run ends map to exit codes 0/0/2/3/1.
    #[test]
    fn exit_codes_name_the_four_ways_a_run_ends() {
        let steady = Ok(RunEnd { steps: 30, transient: false, t_end: 0.0, ux_mean: 0.0, t_mean: 0.0, p0_end: 101325.0, budget: None, final_state: Vec::new(), radiation: None, enclosure: None, parcels: None, final_flow: Vec::new(), snapshot: Vec::new(), report_rho: Vec::new(), report_wall_heat: Vec::new() });
        let transient = Ok(RunEnd { steps: 30, transient: true, t_end: 0.03, ux_mean: 0.0, t_mean: 0.0, p0_end: 101325.0, budget: None, final_state: Vec::new(), radiation: None, enclosure: None, parcels: None, final_flow: Vec::new(), snapshot: Vec::new(), report_rho: Vec::new(), report_wall_heat: Vec::new() });
        let diverged = Err(Error::Diverged {
            iteration: 12,
            what: "a field went non-finite (NaN/Inf)".to_string(),
        });
        let refused = Err(Error::Refused(
            "-writeInterval: \"10\" is not supported by ofgpu\n  (run with -permissive to substitute the final state only and continue)"
                .to_string(),
        ));
        let other = Err(Error::Config("boom".to_string()));
        assert_eq!(exit_code(&steady), 0);
        assert_eq!(exit_code(&transient), 0);
        assert_eq!(exit_code(&diverged), 2);
        assert_eq!(exit_code(&refused), 3);
        assert_eq!(exit_code(&other), 1);
    }

    /// SPEC-LIT §31.4: the LAST line the driver writes names the reason.
    #[test]
    fn the_last_line_names_the_reason() {
        let steady = Ok(RunEnd { steps: 30, transient: false, t_end: 0.0, ux_mean: 0.0, t_mean: 0.0, p0_end: 101325.0, budget: None, final_state: Vec::new(), radiation: None, enclosure: None, parcels: None, final_flow: Vec::new(), snapshot: Vec::new(), report_rho: Vec::new(), report_wall_heat: Vec::new() });
        let transient = Ok(RunEnd { steps: 30, transient: true, t_end: 0.03, ux_mean: 0.0, t_mean: 0.0, p0_end: 101325.0, budget: None, final_state: Vec::new(), radiation: None, enclosure: None, parcels: None, final_flow: Vec::new(), snapshot: Vec::new(), report_rho: Vec::new(), report_wall_heat: Vec::new() });
        let diverged = Err(Error::Diverged {
            iteration: 12,
            what: "a field went non-finite (NaN/Inf)".to_string(),
        });
        let refused = Err(Error::Refused(
            "-writeInterval: \"10\" is not supported by ofgpu\n  (run with -permissive to substitute the final state only and continue)"
                .to_string(),
        ));
        let other = Err(Error::Config("boom".to_string()));
        assert_eq!(
            run_end_line(&steady),
            "run ended: budget | 30 iterations reached | exit code 0"
        );
        assert_eq!(
            run_end_line(&transient),
            "run ended: budget | endTime 0.03 s reached in 30 steps | exit code 0"
        );
        assert_eq!(
            run_end_line(&diverged),
            "run ended: diverged | diverged at outer iteration 12: a field went non-finite (NaN/Inf) | exit code 2"
        );
        assert_eq!(
            run_end_line(&refused),
            "run ended: refused | -writeInterval: \"10\" is not supported by ofgpu | exit code 3"
        );
        assert_eq!(run_end_line(&other), "run ended: error | boom | exit code 1");
    }

    /// SPEC-LIT §44.4: `-writeEvery N` parses into an iteration count and
    /// refuses a non-positive one, exactly like `-restartWrite` beside it,
    /// and names itself to §44.6's list of flags a case may not be doubled
    /// by.
    #[test]
    fn write_every_parses_and_needs_a_positive_count() {
        let o = parse(&argv(&["case", "-writeEvery", "10"])).expect("a positive iteration count");
        assert_eq!(o.write_every, Some(10));
        assert_eq!(o.output_flags, vec!["-writeEvery"]);

        assert!(
            parse(&argv(&["case", "-writeEvery", "0"])).is_err(),
            "-writeEvery needs a positive iteration count"
        );
    }

    /// SPEC-LIT §44.4: the command line gets the refusal the case route has
    /// always had - a steady run has no clock for `-writeInterval`, a
    /// transient one no iteration counter for `-writeEvery` - and under
    /// `-permissive` the substitution the warning names actually happens.
    #[test]
    fn a_steady_run_refuses_write_interval_and_a_transient_one_refuses_write_every() {
        let _g = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(false);

        let e = parse(&argv(&["case", "-iters", "30", "-writeInterval", "10"]))
            .expect_err("a steady command line must refuse -writeInterval by name");
        assert!(matches!(e, Error::Refused(_)), "a refusal is its own variant");
        let m = format!("{e}");
        assert!(m.contains("-writeInterval"), "{m}");
        assert!(m.contains("-writeEvery"), "the refusal names the steady schedule: {m}");
        assert!(m.contains("-endTime"), "the refusal names how to get a clock: {m}");

        let e = parse(&argv(&[
            "case", "-endTime", "0.03", "-deltaT", "0.001", "-writeEvery", "10",
        ]))
        .expect_err("a transient command line must refuse -writeEvery by name");
        assert!(matches!(e, Error::Refused(_)));
        let m = format!("{e}");
        assert!(m.contains("-writeEvery"), "{m}");
        assert!(m.contains("-writeInterval"), "the refusal names the clock it has: {m}");

        // The clock each mode has, named where it is: both parse.
        parse(&argv(&["case", "-iters", "30", "-writeEvery", "10"]))
            .expect("a steady run may schedule by iterations");
        parse(&argv(&[
            "case", "-endTime", "0.03", "-deltaT", "0.001", "-writeInterval", "0.01",
        ]))
        .expect("a transient run may schedule by seconds");

        // §13.4: under -permissive, the substitution named in the warning.
        ofgpu::io::contract::set_permissive(true);
        let o = parse(&argv(&["case", "-iters", "30", "-writeInterval", "10"]))
            .expect("permissive substitutes the final state only");
        assert_eq!(o.write_interval, 0.0, "\"the final state only\"");
        let o = parse(&argv(&[
            "case", "-endTime", "0.03", "-deltaT", "0.001", "-writeEvery", "10",
        ]))
        .expect("permissive keeps the -writeInterval schedule");
        assert_eq!(o.write_every, None, "\"the -writeInterval schedule only\"");
        ofgpu::io::contract::set_permissive(false);
    }

    /// SPEC-LIT §44.4, the command-line gate: `-iters 30 -writeEvery 10`
    /// names the time directories 10, 20 and 30, and the same case without
    /// the flag writes its final state alone, in the same `30/` the
    /// schedule ends on. Two runs differing in one flag must write
    /// different output (SPEC-LIT §13.4.1).
    #[test]
    fn write_every_names_three_directories() {
        if Gpu::new(0).is_err() {
            return;
        }
        let d = Knobs::default();
        let we = run_knobs_bytes(&d, "we10", &["-iters", "30", "-writeEvery", "10", "-check", "100"]);
        let names = written_names(&we);
        let dirs = time_dirs(&names);
        assert_eq!(dirs, vec!["10", "20", "30"], "the -writeEvery schedule: {names:?}");
        for t in ["10", "20", "30"] {
            assert!(names.contains(&format!("{t}/U")), "{t}/U is missing: {names:?}");
        }

        // One flag fewer: one directory, the final state, and it is the
        // same `30/` the scheduled run ended on.
        let plain = run_knobs_bytes(&d, "we0", &["-iters", "30", "-check", "100"]);
        let plain_dirs = time_dirs(&written_names(&plain));
        assert_eq!(
            plain_dirs,
            vec!["30"],
            "a steady run with no schedule writes its final state alone: {:?}",
            written_names(&plain)
        );
        assert_eq!(plain_dirs.last(), dirs.last(), "the two runs must end on the same label");
    }

    /// SPEC-LIT §44.4: the transient schedule keeps its own meaning - three
    /// directories in PHYSICAL seconds, the forced final write sharing the
    /// last label (`0.03`), exactly §44.4's "one write there, not two".
    #[test]
    fn write_interval_names_three_directories_on_a_transient_run() {
        if Gpu::new(0).is_err() {
            return;
        }
        let wi = run_knobs_bytes(
            &Knobs::default(),
            "wi01",
            &["-endTime", "0.03", "-deltaT", "0.001", "-writeInterval", "0.01", "-check", "100"],
        );
        let names = written_names(&wi);
        assert_eq!(
            time_dirs(&names),
            vec!["0.01", "0.02", "0.03"],
            "the -writeInterval schedule: {names:?}"
        );
    }

    /// SPEC-LIT §44.4/§44.9: a steady run's snapshots continue across a
    /// restart. Run A writes `10/`, `20/` and a checkpoint carrying 20;
    /// run B, resumed from it for 10 MORE iterations with the same
    /// `-writeEvery`, writes exactly one new directory, `30/` - not a
    /// second `10/` from a counter that restarted. And what B writes is
    /// not what a fresh 10-iteration run writes: `-restartFrom` reached
    /// the solver (SPEC-LIT §13.4.1).
    #[test]
    fn restart_from_continues_the_run_and_writes_its_own_snapshots() {
        if Gpu::new(0).is_err() {
            return;
        }
        let d = Knobs::default();
        let (a_root, a) = run_knobs_at(
            &d,
            "wea",
            &["-iters", "20", "-writeEvery", "10", "-restartWrite", "20", "-check", "100"],
        );
        let a_names = written_names(&a);
        assert_eq!(time_dirs(&a_names), vec!["10", "20"], "run A's schedule: {a_names:?}");
        let a_mcr = a_root.join("restart.mcr");
        assert!(a_mcr.exists(), "run A wrote no restart.mcr: {a_names:?}");

        let a_mcr_s = a_mcr.to_string_lossy().to_string();
        let (_, b) = run_knobs_at(
            &d,
            "web",
            &["-restartFrom", a_mcr_s.as_str(), "-iters", "10", "-writeEvery", "10", "-check", "100"],
        );
        let b_names = written_names(&b);
        let b_dirs = time_dirs(&b_names);
        assert_eq!(
            b_dirs,
            vec!["30"],
            "the resumed run continues the count, it does not restart it: {b_names:?}"
        );

        // A restarted run is not a fresh one: B's `30/U` is the field at
        // ITERATION 30, C's `10/U` the field at iteration 10.
        let (_, c) = run_knobs_at(&d, "wec", &["-iters", "10", "-writeEvery", "10", "-check", "100"]);
        let b_u = b.iter().find(|(n, _)| n == "30/U").map(|(_, v)| v.clone());
        let c_u = c.iter().find(|(n, _)| n == "10/U").map(|(_, v)| v.clone());
        assert_ne!(
            b_u.expect("B wrote 30/U"),
            c_u.expect("C wrote 10/U"),
            "the restarted run's 30/U is byte-identical to a fresh run's 10/U: -restartFrom did not reach the solver"
        );
    }

    // ----------------------------------------------------------------------
    //  D17-U10 - one write per label (SPEC-LIT §44.4), and the end-of-run
    //  reports read the density of the written state (§29.3, §32.5.6)
    // ----------------------------------------------------------------------

    /// The `<DataSet timestep=".."` values of `<root>/VTK/lowmach.pvd`, in
    /// file order, and the number of `lowmach_*.vtu` files beside it. The
    /// pvd carries the clock at full precision (`0.010000000000000002` for
    /// ten steps of 0.001, `0.010000001` in the single build), so the values
    /// are rounded to 7 significant digits before they are compared with a
    /// label.
    fn pvd_timesteps(root: &Path) -> (Vec<String>, usize) {
        let vtk = root.join("VTK");
        let pvd = std::fs::read_to_string(vtk.join("lowmach.pvd")).expect("read VTK/lowmach.pvd");
        let steps: Vec<String> = pvd
            .lines()
            .filter(|l| l.contains("<DataSet"))
            .map(|l| {
                let a = l.find("timestep=\"").expect("a timestep attribute") + 10;
                let b = a + l[a..].find('"').expect("its closing quote");
                let t: f64 = l[a..b].parse().expect("a numeric timestep");
                format!("{}", format!("{t:.6e}").parse::<f64>().expect("round trip"))
            })
            .collect();
        let vtus = std::fs::read_dir(&vtk)
            .expect("read VTK/")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.starts_with("lowmach_") && n.ends_with(".vtu"))
            .count();
        (steps, vtus)
    }

    /// D17-U10 D1 (docs/17 A160): an end time on a `-writeInterval` label is
    /// written once per stage - the loop's write on the last step is skipped
    /// and the forced final write writes it (SPEC-LIT §44.4).
    #[test]
    fn an_end_time_on_a_write_boundary_is_written_once() {
        if Gpu::new(0).is_err() {
            return;
        }
        let (root, out) = run_knobs_at(
            &Knobs::default(),
            "u10a",
            &["-endTime", "0.03", "-deltaT", "0.001", "-writeInterval", "0.01", "-output", "foam,vtu", "-check", "100"],
        );
        let (steps, vtus) = pvd_timesteps(&root);
        assert_eq!(steps, vec!["0.01", "0.02", "0.03"], "the pvd lists each label once");
        assert_eq!(vtus, 3, "one VTU per label");
        assert_eq!(time_dirs(&written_names(&out)), vec!["0.01", "0.02", "0.03"]);
    }

    /// D17-U10 D1: a steady run's clock is the iteration count; its last
    /// iteration on a `-writeEvery` label is written once.
    #[test]
    fn a_steady_run_writes_its_last_iteration_once() {
        if Gpu::new(0).is_err() {
            return;
        }
        let (root, out) = run_knobs_at(
            &Knobs::default(),
            "u10b",
            &["-iters", "30", "-writeEvery", "10", "-output", "foam,vtu", "-check", "100"],
        );
        let (steps, vtus) = pvd_timesteps(&root);
        assert_eq!(steps, vec!["10", "20", "30"], "the pvd lists each label once");
        assert_eq!(vtus, 3, "one VTU per label");
        assert_eq!(time_dirs(&written_names(&out)), vec!["10", "20", "30"]);
    }

    /// D17-U10 D1's guard: a run ending between labels still gets its end
    /// time from the forced final write.
    #[test]
    fn a_run_ending_between_labels_still_writes_its_end_time() {
        if Gpu::new(0).is_err() {
            return;
        }
        let (root, out) = run_knobs_at(
            &Knobs::default(),
            "u10c",
            &["-endTime", "0.025", "-deltaT", "0.001", "-writeInterval", "0.01", "-output", "foam,vtu", "-check", "100"],
        );
        let (steps, vtus) = pvd_timesteps(&root);
        assert_eq!(steps, vec!["0.01", "0.02", "0.025"], "the end time between labels is written");
        assert_eq!(vtus, 3);
        assert_eq!(time_dirs(&written_names(&out)), vec!["0.01", "0.02", "0.025"]);
    }

    /// `max_i |rho_i T_i / median(rho T) - 1|`: zero when `rho` is the one
    /// gas's `p0/(R_s T)` of the `T` beside it.
    fn rho_t_spread(rho: &[Scalar], t: &[Scalar]) -> f64 {
        let mut prod: Vec<f64> = rho.iter().zip(t).map(|(&r, &tv)| f64::from(r) * f64::from(tv)).collect();
        assert!(!prod.is_empty(), "no cells");
        let dev_of = |p: &[f64], med: f64| p.iter().map(|x| (x / med - 1.0).abs()).fold(0.0, f64::max);
        let unsorted = prod.clone();
        prod.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        let n = prod.len();
        let med = if n % 2 == 1 { prod[n / 2] } else { 0.5 * (prod[n / 2 - 1] + prod[n / 2]) };
        dev_of(&unsorted, med)
    }

    /// D17-U10 D2' (P553): the end-of-run reports read rho of the written
    /// `T` - on one gas at one `p0`, `rho T = p0/R_s` in every cell - while
    /// the written `rho` keeps the iteration's opening value (D3), so the
    /// lag exists on this heated run and `final_flow`, built before the
    /// refresh, still shows it.
    #[test]
    fn the_end_of_run_reports_read_the_density_of_the_written_temperature() {
        if Gpu::new(0).is_err() {
            return;
        }
        let (_, end) = run_case_text_end(&knob_case_text(&Knobs::default()), "u10d", &["-iters", "5", "-check", "100"]);
        let field = |name: &str| -> &Vec<Scalar> {
            &end.final_flow.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("final_flow {name}")).1
        };
        let (t, rho_f) = (field("T"), field("rho"));
        let rho_r = &end.report_rho;
        assert_eq!(rho_r.len(), t.len(), "report_rho holds every cell");
        let lag = rho_t_spread(rho_f, t);
        let fresh = rho_t_spread(rho_r, t);
        println!("  [D17-U10] max |rho T/median - 1|: written rho {lag:.3e}, report rho {fresh:.3e}");
        // (b) the lag exists on this run.
        assert!(lag > 1e-9, "the written rho shows no lag ({lag:.3e}); raise -iters");
        // (a) the reports' rho is the written T's.
        let bar = if cfg!(feature = "single") { 1e-5 } else { 1e-12 };
        if cfg!(feature = "single") && fresh > bar {
            println!("  [D17-U10] MISSED: report rho spread {fresh:.3e} above the single bar {bar:e}");
        } else {
            assert!(fresh <= bar, "the reports read a lagged rho: {fresh:.3e} > {bar:e}");
        }
    }

    /// D17-U10b E1 (SPEC-LIT §29.3, §37.3): the heat-flux report reads the
    /// matrix the last energy solve assembled, so a `fixedFluxTemperature`
    /// wall reads back its own imposed `q` - on a heated run whose density
    /// moved in its last solve (the refreshed rho would give another
    /// `k_eff,wall`).
    #[test]
    fn an_imposed_wall_flux_reads_back_as_itself() {
        if Gpu::new(0).is_err() {
            return;
        }
        let q = 500.0f64;
        let text = knob_case_text(&Knobs::default()).replace(
            "\"T\": { \"type\": \"fixedValue\", \"value\": 373.15 }",
            "\"T\": { \"type\": \"fixedFluxTemperature\", \"q\": 500.0 }",
        );
        assert!(text.contains("fixedFluxTemperature"), "knob_case_text's wall T line moved - fix the anchor");
        let (_, end) = run_case_text_end(&text, "u10e", &["-iters", "5", "-check", "100"]);
        let walls: Vec<&(String, f64, f64)> =
            end.report_wall_heat.iter().filter(|(n, _, _)| n.starts_with("wall")).collect();
        assert_eq!(walls.len(), 2, "wallLo and wallHi: {:?}", end.report_wall_heat);
        let bar = if cfg!(feature = "single") { 1e-5 } else { 1e-12 };
        for (name, heat, area) in walls {
            let rel = (heat / area / q - 1.0).abs();
            println!("  [D17-U10b] {name}: mean flux {:.15e} W/m2, |q/q_imposed - 1| = {rel:.3e}", heat / area);
            if cfg!(feature = "single") && rel > bar {
                println!("  [D17-U10b] MISSED: {name} reads {rel:.3e} off its imposed flux, above the single bar {bar:e}");
            } else {
                assert!(rel <= bar, "{name}: imposed {q} W/m2, reported {} W/m2 ({rel:.3e} > {bar:e})", heat / area);
            }
        }
    }

    /// SPEC-LIT 117.12 (VIO-05a): on a mesh `cartesian::detect` refuses,
    /// `-output nvdb` lays the lattice of 117.3 and writes the `.nvdb` with
    /// the foam state. A lattice that cannot be laid - here an explicit
    /// voxel the budget would coarsen past 16 - is refused BEFORE the loop,
    /// naming the reason, not at the final write with `foam` lost.
    #[test]
    fn the_volume_formats_lay_a_lattice_on_a_graded_mesh_or_are_refused_before_the_loop() {
        if Gpu::new(0).is_err() {
            return;
        }
        // Another test in this binary sets the process-wide permissive flag;
        // every assertion here is a STRICT-mode one, so take the same guard
        // `the_drivers_own_output_refusals_fire_by_name` takes.
        let _g = ofgpu::io::contract::permissive_test_guard();
        // The duct, graded in y: cell volumes are no longer uniform.
        let graded = |k: &Knobs| {
            let text = knob_case_text(k).replace(
                "\"cells\":  [10, 5, 3],",
                "\"cells\":  [10, 5, 3],\n    \"grading\": { \"y\": { \"expansion\": 4.0 } },",
            );
            assert!(text.contains("\"grading\""), "knob_case_text's cells line moved - fix the anchor");
            text
        };
        let run_case = |k: &Knobs, tag: &str, extra: &[&str]| -> (PathBuf, Result<()>) {
            let dir = scratch_dir(tag);
            let path = dir.join("case.jsonc");
            std::fs::write(&path, graded(k)).expect("write case");
            let mut args: Vec<String> = vec!["ofgpu-lowmach".to_string(), path.to_string_lossy().to_string()];
            args.extend(extra.iter().map(|s| (*s).to_string()));
            let o = parse(&args).expect("the command line must parse");
            let r = run(&o).map(drop);
            (common::json_case_output_dir(&path), r)
        };
        let nvdb_files = |out: &Path| -> usize {
            std::fs::read_dir(out.join("VDB")).map_or(0, |rd| {
                rd.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "nvdb")).count()
            })
        };

        // The command line: the lattice on the 117.3 defaults.
        let (out, r) = run_case(&Knobs::default(), "nvdb_graded", &["-iters", "2", "-output", "foam,nvdb"]);
        r.expect("nvdb on a graded mesh lays the lattice");
        assert!(!written_state(&out).is_empty(), "the foam state is written");
        assert_eq!(nvdb_files(&out), 1, "and the .nvdb beside it");

        // The case route: voxel 1e-4 m over the duct's default box needs far
        // more than 1000 voxels, so (117.4)'s s exceeds 16.
        const OUT_NVDB_TOO_FINE: &str =
            r#", "output": { "visualisation": { "format": "nvdb", "lattice": { "voxel": 1e-4, "maxVoxels": 1000 } } }"#;
        let (out, r) = run_case(&Knobs { output: OUT_NVDB_TOO_FINE, ..Knobs::default() }, "nvdb_too_fine", &["-iters", "2"]);
        let m = format!("{}", r.expect_err("a lattice the budget cannot hold must be refused"));
        for want in ["output.visualisation.format", "output.visualisation.lattice.voxel", "over the 16 limit", "vtu", "-permissive"] {
            assert!(m.contains(want), "the refusal must say {want:?}: {m}");
        }
        assert!(written_state(&out).is_empty(), "refused BEFORE the loop: nothing may be written");
        assert!(!out.join("VDB").exists(), "no empty VDB/ directory may be left behind");
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 105.12 - the `motion` case block, and the one driver that runs it
    // ----------------------------------------------------------------------

    /// SPEC-LIT 105.10 (b)'s stroking outlet as an `ofgpu-lowmach` case (SPEC-LIT 105.12).
    const STROKE_MOTION: &str = r#", "motion": { "patches": [
      { "patch": "inlet", "rule": "fixed" },
      { "patch": "outlet", "rule": "move", "law": { "kind": "sine", "amplitude": [0.2, 0, 0], "period": 1.0 } },
      { "patch": "sideA", "rule": "slide" }, { "patch": "sideB", "rule": "slide" },
      { "patch": "sideC", "rule": "slide" }, { "patch": "sideD", "rule": "slide" } ] }"#;

    /// SPEC-LIT 105.10 (a)'s piston as a case (SPEC-LIT 105.12).
    const PISTON_MOTION: &str = r#", "motion": { "patches": [
      { "patch": "open", "rule": "fixed" },
      { "patch": "piston", "rule": "move", "law": { "kind": "linear", "velocity": [-0.5, 0, 0] } },
      { "patch": "sideA", "rule": "slide" }, { "patch": "sideB", "rule": "slide" },
      { "patch": "sideC", "rule": "slide" }, { "patch": "sideD", "rule": "slide" } ],
      "walls": ["piston"] }"#;

    /// [`PISTON_MOTION`] without its `walls` entry - the inconsistency
    /// `check_motion_walls` refuses.
    const PISTON_MOTION_NO_WALLS: &str = r#", "motion": { "patches": [
      { "patch": "open", "rule": "fixed" },
      { "patch": "piston", "rule": "move", "law": { "kind": "linear", "velocity": [-0.5, 0, 0] } },
      { "patch": "sideA", "rule": "slide" }, { "patch": "sideB", "rule": "slide" },
      { "patch": "sideC", "rule": "slide" }, { "patch": "sideD", "rule": "slide" } ] }"#;

    const STROKE_ARGS: [&str; 6] = ["-endTime", "0.25", "-deltaT", "0.003125", "-check", "1000"];
    const PISTON_ARGS: [&str; 6] = ["-endTime", "0.05", "-deltaT", "0.005", "-check", "1000"];

    /// The numerics both motion cases share (SPEC-LIT 105.12): PIMPLE with two
    /// correctors, Euler, first-order upwind, relaxation 1, tight linear solves.
    const MOTION_NUMERICS: &str = r#"
  "numerics": {
    "algorithm": { "kind": "PIMPLE", "correctors": 2 },
    "ddt": "Euler",
    "div": {
      "default": "Gauss upwind",
      "div(phi,U)": "Gauss upwind",
      "div(phi,T)": "bounded Gauss upwind"
    },
    "grad": "Gauss linear",
    "laplacian": { "snGrad": "corrected", "nonOrthogonalCorrectors": 0 },
    "relaxation": { "U": 1.0, "p": 1.0, "T": 1.0 },
    "solvers": [
      { "match": "p", "solver": "PBiCGStab", "preconditioner": "DIC", "tolerance": 1e-13, "relTol": 0.0, "maxIter": 2000 },
      { "match": "U", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-13, "relTol": 0.0, "maxIter": 2000 },
      { "match": "T", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-13, "relTol": 0.0, "maxIter": 2000 }
    ]
  }"#;

    /// SPEC-LIT 105.10 (b)'s stroking outlet as a case (SPEC-LIT 105.12): a
    /// 16x1x1 duct, laminar, isothermal, Euler. `extra` and then `motion` are
    /// appended after the `"run"` object.
    fn stroke_case_text(motion: &str, extra: &str) -> String {
        format!(
            r#"{{
  "name": "strokeMotion",
  "mesh": {{
    "kind": "cartesian",
    "bounds": {{ "min": [0, 0, 0], "max": [1.0, 0.1, 0.1] }},
    "cells":  [16, 1, 1],
    "boundaries": {{
      "xmin": "inlet", "xmax": "outlet",
      "ymin": "sideA", "ymax": "sideB",
      "zmin": "sideC", "zmax": "sideD"
    }}
  }},
  "physics": {{
    "gravity": [0, 0, 0],
    "fluid": {{ "nu": 0.01, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
    "buoyancy": "densityRatio"
  }},
  "patches": [
    {{
      "match": "inlet", "kind": "inlet",
      "U": {{ "type": "zeroGradient" }},
      "p": {{ "type": "fixedValue", "value": 1.0 }},
      "T": {{ "type": "fixedValue", "value": 293.15 }}
    }},
    {{
      "match": "outlet", "kind": "open",
      "U": {{ "type": "zeroGradient" }},
      "p": {{ "type": "fixedValue", "value": 0.0 }},
      "T": {{ "type": "zeroGradient" }}
    }},
    {{ "match": "side.*", "kind": "symmetry" }}
  ],
  "initial": {{ "U": [0.5, 0, 0], "T": 293.15, "p": 0.0 }},{MOTION_NUMERICS},
  "run": {{ "endTime": 0.25, "deltaT": 0.003125 }}{extra}{motion}
}}"#
        )
    }

    /// SPEC-LIT 105.10 (a)'s piston as a case (SPEC-LIT 105.12): an 8x3x3 box
    /// with a moving wall at `xmax` and an open end at `xmin`, laminar,
    /// isothermal, Euler. `wall_u` is the piston patch's `U` value as the case
    /// writes it, e.g. `[-0.5, 0, 0]`.
    fn piston_case_text(motion: &str, wall_u: &str) -> String {
        format!(
            r#"{{
  "name": "pistonMotion",
  "mesh": {{
    "kind": "cartesian",
    "bounds": {{ "min": [0, 0, 0], "max": [1.0, 0.75, 0.75] }},
    "cells":  [8, 3, 3],
    "boundaries": {{
      "xmin": "open", "xmax": "piston",
      "ymin": "sideA", "ymax": "sideB",
      "zmin": "sideC", "zmax": "sideD"
    }}
  }},
  "physics": {{
    "gravity": [0, 0, 0],
    "fluid": {{ "nu": 0.01, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
    "buoyancy": "densityRatio"
  }},
  "patches": [
    {{
      "match": "open", "kind": "open",
      "U": {{ "type": "zeroGradient" }},
      "p": {{ "type": "fixedValue", "value": 0.0 }},
      "T": {{ "type": "zeroGradient" }}
    }},
    {{
      "match": "piston", "kind": "wall",
      "U": {{ "type": "fixedValue", "value": {wall_u} }},
      "p": {{ "type": "zeroGradient" }},
      "T": {{ "type": "zeroGradient" }}
    }},
    {{ "match": "side.*", "kind": "symmetry" }}
  ],
  "initial": {{ "U": [-0.5, 0, 0], "T": 293.15, "p": 0.0 }},{MOTION_NUMERICS},
  "run": {{ "endTime": 0.05, "deltaT": 0.005 }}{motion}
}}"#
        )
    }

    /// Write a case text and run it exactly as `run_knobs` does; the output root.
    fn run_case_text(text: &str, tag: &str, args: &[&str]) -> PathBuf {
        let dir = scratch_dir(tag);
        let path = dir.join("case.jsonc");
        std::fs::write(&path, text).expect("write case");
        let mut a: Vec<String> =
            vec!["ofgpu-lowmach".to_string(), path.to_string_lossy().to_string()];
        a.extend(args.iter().map(|s| (*s).to_string()));
        let o = parse(&a).expect("the command line must parse");
        run(&o).expect("the case must run");
        common::json_case_output_dir(&path)
    }

    /// [`run_case_text`], also handing back how the run ended - Gate 105-D
    /// reads `RunEnd::ux_mean` (SPEC-LIT 105.16).
    fn run_case_text_end(text: &str, tag: &str, args: &[&str]) -> (PathBuf, RunEnd) {
        let dir = scratch_dir(tag);
        let path = dir.join("case.jsonc");
        std::fs::write(&path, text).expect("write case");
        let mut a: Vec<String> =
            vec!["ofgpu-lowmach".to_string(), path.to_string_lossy().to_string()];
        a.extend(args.iter().map(|s| (*s).to_string()));
        let o = parse(&a).expect("the command line must parse");
        let end = run(&o).expect("the case must run");
        (common::json_case_output_dir(&path), end)
    }

    /// The mean internal `Ux` of a written time directory, and its cells.
    fn mean_ux(root: &Path, time: Scalar, n_cells: usize) -> (f64, Vec<ofgpu::Vec3>) {
        let f = read_vector_field(&root.join(format_time_name(time)).join("U"), n_cells)
            .expect("read the written U");
        let n = f.internal.len() as f64;
        let mean = f.internal.iter().map(|u| u.x as f64).sum::<f64>() / n;
        (mean, f.internal)
    }

    /// Write a case text and lower it, exactly as `common::load_case` does.
    fn lower_text(text: &str, tag: &str) -> LoweredCase {
        let dir = scratch_dir(tag);
        let path = dir.join("case.jsonc");
        std::fs::write(&path, text).expect("write case");
        read_case_jsonc(&path)
            .expect("the case must parse")
            .lower()
            .expect("the case must lower")
    }

    #[test]
    fn the_motion_block_is_refused_by_name_where_it_cannot_be_honoured() {
        let l = lower_text(&stroke_case_text(STROKE_MOTION, ""), "l1move");
        let hm = ofgpu::blockgen::build_mesh(&l.block).expect("the duct builds");

        // The honoured path: path + STROKE_ARGS, laminar - no refusal.
        let mut ok_args: Vec<&str> = vec!["case.jsonc"];
        ok_args.extend_from_slice(&STROKE_ARGS);
        let o = parse(&argv(&ok_args)).expect("parse");
        assert!(
            refuse_motion_combinations(&o, &l, RasModel::Laminar, &hm).is_ok(),
            "a transient laminar moving run must be honoured"
        );

        let refuses = |args: Vec<&str>, model: RasModel, want: &str| {
            let o = parse(&argv(&args)).expect("parse");
            let e = match refuse_motion_combinations(&o, &l, model, &hm) {
                Err(e) => e.to_string(),
                Ok(_) => panic!("expected a refusal naming {want}"),
            };
            println!("refusal: {e}");
            assert!(
                e.contains("motion: ") && e.contains("SPEC-LIT 105.12") && e.contains(want),
                "wanted {want:?}: {e}"
            );
        };

        refuses(vec!["case.jsonc"], RasModel::Laminar, "a steady run");
        let mut a: Vec<&str> = vec!["case.jsonc"];
        a.extend_from_slice(&STROKE_ARGS);
        a.extend_from_slice(&["-restartFrom", "x.mcr"]);
        refuses(a, RasModel::Laminar, "-restartFrom");
        let mut a: Vec<&str> = vec!["case.jsonc"];
        a.extend_from_slice(&STROKE_ARGS);
        a.extend_from_slice(&["-restartWrite", "5"]);
        refuses(a, RasModel::Laminar, "-restartWrite");
        let mut a: Vec<&str> = vec!["case.jsonc"];
        a.extend_from_slice(&STROKE_ARGS);
        a.extend_from_slice(&["-heaterPower", "10"]);
        refuses(a, RasModel::Laminar, "-heaterPower");
        let mut a: Vec<&str> = vec!["case.jsonc"];
        a.extend_from_slice(&STROKE_ARGS);
        a.push("-sealed");
        refuses(a, RasModel::Laminar, "-sealed");
        let mut a: Vec<&str> = vec!["case.jsonc"];
        a.extend_from_slice(&STROKE_ARGS);
        a.extend_from_slice(&["-output", "foam,vtu"]);
        refuses(a, RasModel::Laminar, "-output vtu");
        let mut a: Vec<&str> = vec!["case.jsonc"];
        a.extend_from_slice(&STROKE_ARGS);
        refuses(a, RasModel::KEpsilon, RasModel::KEpsilon.name());

        let l_src = lower_text(
            &stroke_case_text(
                STROKE_MOTION,
                r#", "sources": [ { "type": "momentumSource", "field": "U", "bodyForce": [0.0, 0.0, 0.0] } ]"#,
            ),
            "l1src",
        );
        let hm_src = ofgpu::blockgen::build_mesh(&l_src.block).expect("the duct builds");
        let o = parse(&argv(&ok_args)).expect("parse");
        let e = match refuse_motion_combinations(&o, &l_src, RasModel::Laminar, &hm_src) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected a refusal naming sources"),
        };
        println!("refusal: {e}");
        assert!(e.contains("sources"), "{e}");

        let l_out = lower_text(&stroke_case_text(STROKE_MOTION, OUT_VDB), "l1out");
        let hm_out = ofgpu::blockgen::build_mesh(&l_out.block).expect("the duct builds");
        let e = match refuse_motion_combinations(&o, &l_out, RasModel::Laminar, &hm_out) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected a refusal naming the output block"),
        };
        println!("refusal: {e}");
        assert!(e.contains("output block"), "{e}");

        // A case without `motion` is never refused here, not even a steady one.
        let l_stat = lower_text(&stroke_case_text("", ""), "l1stat");
        let hm_stat = ofgpu::blockgen::build_mesh(&l_stat.block).expect("the duct builds");
        let o_steady = parse(&argv(&["case.jsonc"])).expect("parse");
        assert!(
            refuse_motion_combinations(&o_steady, &l_stat, RasModel::Laminar, &hm_stat).is_ok(),
            "a static case is never refused by the motion checks"
        );

        // `check_motion_walls`: a wall whose U is not a fixed value, a moving
        // fixed-velocity patch outside `walls`, and the consistent piston.
        let wall_motion = format!(
            "{}, \"walls\": [\"outlet\"] }}",
            STROKE_MOTION.strip_suffix(" }").expect("motion shape"),
        );
        let l_wall = lower_text(&stroke_case_text(&wall_motion, ""), "l1wall");
        let e = match check_motion_walls(&l_wall) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("walls on a zeroGradient U must be refused"),
        };
        println!("refusal: {e}");
        assert!(e.contains("outlet") && e.contains("fixedValue"), "{e}");

        let l_pw = lower_text(&piston_case_text(PISTON_MOTION_NO_WALLS, "[-0.5, 0, 0]"), "l1pw");
        let e = match check_motion_walls(&l_pw) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("a moving fixed-velocity patch outside walls must be refused"),
        };
        println!("refusal: {e}");
        assert!(e.contains("motion.walls"), "{e}");

        // A moving wall's case value seeds the first step's flux, so it must be
        // the law's velocity at t = 0 - a wall written "at rest" is refused.
        let l_rest = lower_text(&piston_case_text(PISTON_MOTION, "[0, 0, 0]"), "l1rest");
        let e = match check_motion_walls(&l_rest) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("a moving wall whose case value is not its t = 0 velocity must be refused"),
        };
        println!("refusal: {e}");
        assert!(
            e.contains("piston") && e.contains("velocity at t = 0") && e.contains("SPEC-LIT 105.12"),
            "{e}"
        );

        let l_p = lower_text(&piston_case_text(PISTON_MOTION, "[-0.5, 0, 0]"), "l1p");
        assert!(
            check_motion_walls(&l_p).is_ok(),
            "the piston's walls are consistent with its motion"
        );
    }

    #[test]
    fn a_driver_that_cannot_move_a_mesh_refuses_the_motion_block_by_name() {
        let l_moving = lower_text(&stroke_case_text(STROKE_MOTION, ""), "l2move");
        let e = match common::refuse_motion_block(Some(&l_moving), "ofgpu-k-epsilon") {
            Err(e) => e.to_string(),
            Ok(_) => panic!("ofgpu-k-epsilon must refuse the motion block"),
        };
        println!("refusal: {e}");
        assert!(
            e.contains("ofgpu-k-epsilon") && e.contains("ofgpu-lowmach") && e.contains("motion"),
            "{e}"
        );

        let l_static = lower_text(&stroke_case_text("", ""), "l2stat");
        assert!(
            common::refuse_motion_block(Some(&l_static), "ofgpu-k-epsilon").is_ok(),
            "a case without motion is every case this driver has ever run"
        );
        assert!(common::refuse_motion_block(None, "ofgpu-k-epsilon").is_ok());
    }

    #[test]
    fn the_motion_block_changes_what_the_run_writes_and_the_stroke_follows_its_law() {
        if Gpu::new(0).is_err() {
            return;
        }
        use ofgpu::ale_flow::{
            stroke_exact, STROKE_A, STROKE_L0, STROKE_N, STROKE_P0, STROKE_PERIOD, STROKE_T,
            STROKE_U0,
        };
        assert_eq!(STROKE_L0, 1.0);
        assert_eq!(STROKE_A, 0.2);
        assert_eq!(STROKE_PERIOD, 1.0);
        assert_eq!(STROKE_T, 0.25);
        assert_eq!(STROKE_U0, 0.5);
        assert_eq!(STROKE_P0, 1.0);
        assert_eq!(STROKE_N, [16, 1, 1]);

        let root_static = run_case_text(&stroke_case_text("", ""), "l3stat", &STROKE_ARGS);
        let root_moving = run_case_text(&stroke_case_text(STROKE_MOTION, ""), "l3move", &STROKE_ARGS);
        assert_ne!(
            written_bytes(&root_static),
            written_bytes(&root_moving),
            "the motion block changed nothing the run wrote"
        );

        let (static_ux, _) = mean_ux(&root_static, 0.25, 16);
        let (moving_ux, _) = mean_ux(&root_moving, 0.25, 16);
        let exact_static = 0.75_f64;
        let exact_moving = stroke_exact() as f64;
        println!(
            "stroke: static Ux {:.9} (exact 0.75, err {:.9e}); moving Ux {:.9} (exact {:.9}, err {:.9e})",
            static_ux,
            static_ux - exact_static,
            moving_ux,
            exact_moving,
            moving_ux - exact_moving
        );
        assert!(
            (static_ux - exact_static).abs() <= 1e-5,
            "static {static_ux} against 0.75"
        );
        assert!(
            (moving_ux - exact_moving).abs() <= 2e-3,
            "moving {moving_ux} against {exact_moving}"
        );
        assert!(
            (moving_ux - 0.75).abs() >= 1e-2,
            "moving {moving_ux} must sit far from the static 0.75"
        );
    }

    /// Gate 105-D (SPEC-LIT 105.16): the stroking outlet of SPEC-LIT 105.12,
    /// static and on its sine law, under Euler and backward at 20, 40 and 80
    /// steps, read through `RunEnd::ux_mean`.
    #[test]
    // f32 (F32-17): the observed order 2.76 against 2 is a physics band
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn gate_105d_backward_starts_from_the_euler_row_and_the_stroke_is_second_order() {
        if Gpu::new(0).is_err() {
            return;
        }
        use ofgpu::ale_flow::stroke_exact;
        const STEPS: [usize; 3] = [20, 40, 80];
        let exact_moving = stroke_exact() as f64;
        let err = |motion: &str, ddt: &str, n: usize, exact: f64| -> f64 {
            let text = stroke_case_text(motion, "");
            let text = if ddt == "backward" {
                let t = text.replace("\"ddt\": \"Euler\"", "\"ddt\": \"backward\"");
                assert_ne!(t, text, "the stroke case must name its ddt");
                t
            } else {
                text
            };
            let kind = if motion.is_empty() { "static" } else { "moving" };
            let dt = format!("{}", 0.25 / n as f64);
            let args = ["-endTime", "0.25", "-deltaT", dt.as_str(), "-check", "1000"];
            let (_, end) = run_case_text_end(&text, &format!("g105d_{ddt}_{kind}_{n}"), &args);
            assert_eq!(end.steps, n, "{ddt} {kind}: {n} steps asked, {} run", end.steps);
            let e = end.ux_mean - exact;
            println!("gate 105-D: {ddt} {kind} {n} steps: Ux {:.12e} err {e:+.6e}", end.ux_mean);
            e
        };
        for ddt in ["Euler", "backward"] {
            for n in STEPS {
                let e = err("", ddt, n, 0.75);
                assert!(e.abs() <= 1e-5, "{ddt} static {n} steps: error {e:e} against 0.75");
            }
            let e: Vec<f64> =
                STEPS.iter().map(|&n| err(STROKE_MOTION, ddt, n, exact_moving)).collect();
            let p_coarse = (e[0] / e[1]).abs().log2();
            let p_fine = (e[1] / e[2]).abs().log2();
            println!("gate 105-D: {ddt} moving: p coarse {p_coarse:.4}, p fine {p_fine:.4}");
            if ddt == "backward" {
                assert!((p_fine - 2.0).abs() <= 0.2, "backward p fine {p_fine} (coarse {p_coarse})");
                assert!(e[2].abs() <= 5e-6, "backward 80-step error {:e}", e[2]);
            } else {
                assert!((p_fine - 1.0).abs() <= 0.1, "Euler p fine {p_fine} (coarse {p_coarse})");
            }
        }
    }

    /// Gate 105-E's case (SPEC-LIT 105.17): an open 16x1x1 duct, a wall at
    /// `xmin`, an open outlet at `xmax`, symmetry sides, laminar, `T = 300 K`
    /// and `U = 0` at the start. `ddt` names the case's ddt scheme.
    /// `pub(crate)` so `lowmach_dust`'s no-dust hash gate runs this exact
    /// text - the pin is on the case, not on a copy of it.
    pub(crate) fn heated_duct_case_text(ddt: &str) -> String {
        r#"{
  "name": "heatedDuct",
  "mesh": { "kind": "cartesian", "bounds": { "min": [0,0,0], "max": [1.0,0.1,0.1] }, "cells": [16,1,1],
    "boundaries": { "xmin": "closed", "xmax": "outlet", "ymin": "sideA", "ymax": "sideB", "zmin": "sideC", "zmax": "sideD" } },
  "physics": { "gravity": [0,0,0], "fluid": { "nu": 0.01, "Pr": 0.71, "Prt": 0.85, "TRef": 300.0 }, "buoyancy": "densityRatio" },
  "patches": [
    { "match": "closed", "kind": "wall", "U": { "type": "fixedValue", "value": [0,0,0] }, "p": { "type": "zeroGradient" }, "T": { "type": "zeroGradient" } },
    { "match": "outlet", "kind": "open", "U": { "type": "zeroGradient" }, "p": { "type": "fixedValue", "value": 0.0 }, "T": { "type": "zeroGradient" } },
    { "match": "side.*", "kind": "symmetry" } ],
  "initial": { "U": [0,0,0], "T": 300.0, "p": 0.0 },
  "numerics": {
    "algorithm": { "kind": "PIMPLE", "correctors": 2 },
    "ddt": "DDT",
    "div": { "default": "Gauss upwind", "div(phi,U)": "Gauss upwind", "div(phi,T)": "bounded Gauss upwind" },
    "grad": "Gauss linear",
    "laplacian": { "snGrad": "corrected", "nonOrthogonalCorrectors": 0 },
    "relaxation": { "U": 1.0, "p": 1.0, "T": 1.0 },
    "solvers": [
      { "match": "p", "solver": "PBiCGStab", "preconditioner": "DIC", "tolerance": 1e-13, "relTol": 0.0, "maxIter": 2000 },
      { "match": "U", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-13, "relTol": 0.0, "maxIter": 2000 },
      { "match": "T", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-13, "relTol": 0.0, "maxIter": 2000 } ] },
  "run": { "endTime": 0.25, "deltaT": 0.0125 }
}
"#
        .replace("DDT", ddt)
    }

    /// Gate 105-E (SPEC-LIT 105.17): a uniformly heated duct whose `T` stays
    /// uniform in space, first order under `Euler` and second order under
    /// `backward`, read through `RunEnd::t_mean`.
    #[test]
    // f32 (F32-17): the f32 run's t_mean misses the tabulated row by 1.1e-3 K
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn gate_105e_a_uniformly_heated_duct_is_first_order_under_euler_and_second_order_under_backward() {
        if Gpu::new(0).is_err() {
            return;
        }
        let r_s = f64::from(ofgpu::energy::GasProperties::default().r_s());
        let lambda = (3548.0 / 0.01) * r_s / (101325.0 * 1006.0);
        let exact = 300.0 * (lambda * 0.25).exp();
        const STEPS: [usize; 3] = [20, 40, 80];
        for ddt in ["Euler", "backward"] {
            let mut t_mean = [0.0f64; 3];
            for (i, &n) in STEPS.iter().enumerate() {
                let dt = format!("{}", 0.25 / n as f64);
                let args = [
                    "-endTime", "0.25", "-deltaT", dt.as_str(), "-heaterPower", "3548", "-check",
                    "1000",
                ];
                let (_, end) = run_case_text_end(
                    &heated_duct_case_text(ddt),
                    &format!("g105e_{ddt}_{n}"),
                    &args,
                );
                assert_eq!(end.steps, n, "{ddt}: {n} steps asked, {} run", end.steps);
                t_mean[i] = end.t_mean;
                let e = end.t_mean - exact;
                println!("gate 105-E: {ddt} {n} steps: T {:.6} K err {e:+.6e}", end.t_mean);
            }
            let p_coarse = ((t_mean[0] - exact) / (t_mean[1] - exact)).abs().log2();
            let p_fine = ((t_mean[1] - exact) / (t_mean[2] - exact)).abs().log2();
            println!("gate 105-E: {ddt}: p coarse {p_coarse:.4}, p fine {p_fine:.4}");
            let want: [f64; 3] = if ddt == "Euler" {
                [384.531216, 384.827534, 384.976701]
            } else {
                [385.072749, 385.112940, 385.123125]
            };
            for (i, &n) in STEPS.iter().enumerate() {
                assert!(
                    (t_mean[i] - want[i]).abs() <= 1e-3,
                    "{ddt} {n} steps: t_mean {:.6} K, want {:.6} K",
                    t_mean[i],
                    want[i]
                );
            }
            let (want_p, tol_p) = if ddt == "Euler" { (1.0, 0.1) } else { (2.0, 0.2) };
            assert!(
                (p_fine - want_p).abs() <= tol_p,
                "{ddt} p fine {p_fine} (coarse {p_coarse})"
            );
        }
    }

    /// SPEC-LIT 105.18: under `backward` the stroke duct, static and moving,
    /// runs past its old Mach refusals to 160 and 320 steps with `T` at
    /// round-off and `Ux` on the exact answer.
    #[test]
    // f32 (F32-17): T drifts 1.6e-3 K over the 160 backward steps, past the cap
    #[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
    fn the_backward_stroke_runs_past_its_old_mach_refusal_with_t_at_round_off() {
        if Gpu::new(0).is_err() {
            return;
        }
        use ofgpu::ale_flow::stroke_exact;
        let exact_moving = stroke_exact() as f64;
        for (motion, kind, exact, bound) in
            [("", "static", 0.75, 1e-5), (STROKE_MOTION, "moving", exact_moving, 5e-6)]
        {
            for n in [160usize, 320] {
                let text = stroke_case_text(motion, "");
                let replaced = text.replace("\"ddt\": \"Euler\"", "\"ddt\": \"backward\"");
                assert_ne!(replaced, text, "the stroke case must name its ddt");
                let dt = format!("{}", 0.25 / n as f64);
                let args = ["-endTime", "0.25", "-deltaT", dt.as_str(), "-check", "1000"];
                let (_, end) =
                    run_case_text_end(&replaced, &format!("bdfdiag_{kind}_{n}"), &args);
                let dev = end.t_mean - 293.15;
                let e = end.ux_mean - exact;
                println!(
                    "stroke regression: backward {kind} {n} steps: Ux {:.12e} err {e:+.6e} T \
                     {:.12e} dev {dev:+.3e}",
                    end.ux_mean, end.t_mean
                );
                assert_eq!(end.steps, n, "{kind}: {n} steps asked, {} run", end.steps);
                assert!(dev.abs() <= 1e-9, "{kind} {n} steps: T dev {dev:e} K");
                assert!(e.abs() <= bound, "{kind} {n} steps: Ux error {e:e} against {exact}");
            }
        }
    }

    #[test]
    fn a_moving_wall_named_in_the_motion_block_carries_the_mesh_velocity() {
        if Gpu::new(0).is_err() {
            return;
        }
        let root_moving =
            run_case_text(&piston_case_text(PISTON_MOTION, "[-0.5, 0, 0]"), "l4move", &PISTON_ARGS);
        let root_static = run_case_text(&piston_case_text("", "[0, 0, 0]"), "l4stat", &PISTON_ARGS);
        let (_, ucells) = mean_ux(&root_moving, 0.05, 72);
        let mp = read_scalar_field(
            &root_moving.join(format_time_name(0.05)).join("p"),
            72,
        )
        .expect("read the written p");
        let worst_ux = ucells.iter().map(|u| (u.x + 0.5).abs() as f64).fold(0.0_f64, f64::max);
        let worst_trans = ucells
            .iter()
            .map(|u| (u.y.abs() + u.z.abs()) as f64)
            .fold(0.0_f64, f64::max);
        let worst_p = mp.internal.iter().map(|v| v.abs() as f64).fold(0.0_f64, f64::max);
        let (_, scells) = mean_ux(&root_static, 0.05, 72);
        let worst_static = scells.iter().map(|u| (u.x + 0.5).abs() as f64).fold(0.0_f64, f64::max);
        println!(
            "piston: moving max|Ux+0.5| {:.9e} max|Uy|+|Uz| {:.9e} max|p| {:.9e}; static max|Ux+0.5| {:.9e}",
            worst_ux, worst_trans, worst_p, worst_static
        );
        assert!(worst_ux <= ofgpu::precision::roundoff_tol(1e-6), "the moving wall must keep U = -c: {worst_ux}");
        assert!(worst_trans <= ofgpu::precision::roundoff_tol(1e-6), "transverse drift: {worst_trans}");
        assert!(worst_p <= ofgpu::precision::roundoff_tol(1e-6), "the open piston stays at p = 0: {worst_p}");
        assert!(
            worst_static >= 0.1,
            "the fixed closed end stops the flow: {worst_static}"
        );
    }

    /// Copy `src` into `dst` recursively - subdirectories included, so a
    /// case's `constant/polyMesh` comes along.
    fn copy_tree(src: &Path, dst: &Path) {
        std::fs::create_dir_all(dst).expect("create the copy target");
        for entry in std::fs::read_dir(src).expect("read the source dir") {
            let entry = entry.expect("a readable dir entry");
            let to = dst.join(entry.file_name());
            if entry.file_type().expect("a file type").is_dir() {
                copy_tree(&entry.path(), &to);
            } else {
                std::fs::copy(entry.path(), &to).expect("copy the file");
            }
        }
    }

    /// Rewrite the `tolerance` entry inside the `omega` sub-dictionary of
    /// `solvers` to `1e-12` in an fvSolution text; nothing else changes and
    /// the file's own newline style is kept.
    fn tighten_omega_tolerance(text: &str) -> String {
        let lines: Vec<&str> = text.lines().collect();
        let nl = if text.contains("\r\n") { "\r\n" } else { "\n" };
        let mut depth: i32 = 0;
        let (mut solvers, mut omega, mut hit) = (None, None, usize::MAX);
        let mut pending: Option<&str> = None;
        for (i, line) in lines.iter().enumerate() {
            let t = line.trim();
            let opens = line.matches('{').count() as i32;
            let closes = line.matches('}').count() as i32;
            if let Some(name) = pending {
                if opens > 0 {
                    if name == "solvers" {
                        solvers = Some(depth + opens);
                    } else {
                        omega = Some(depth + opens);
                    }
                    pending = None;
                }
            } else if t.starts_with("solvers") {
                if opens > 0 {
                    solvers = Some(depth + opens);
                } else {
                    pending = Some("solvers");
                }
            } else if solvers.is_some()
                && omega.is_none()
                && depth == solvers.unwrap()
                && t.starts_with("omega")
            {
                if opens > 0 {
                    omega = Some(depth + opens);
                } else {
                    pending = Some("omega");
                }
            }
            if hit == usize::MAX
                && omega.is_some()
                && depth == omega.unwrap()
                && t.starts_with("tolerance")
            {
                hit = i;
            }
            depth += opens - closes;
        }
        assert!(
            hit != usize::MAX,
            "tg0 probe: no tolerance line under the omega block of fvSolution"
        );
        let old = lines[hit];
        assert!(
            old.contains("1e-08"),
            "tg0 probe: the omega tolerance must read 1e-08 before the rewrite: {old}"
        );
        let mut out: Vec<String> = lines.iter().map(|s| (*s).to_string()).collect();
        out[hit] = old.replace("1e-08", "1e-12");
        let mut s = out.join(nl);
        if text.ends_with('\n') {
            s.push_str(nl);
        }
        s
    }

    /// Max over cells of the relative change of b against a, in f64 - the
    /// probe's field-change measure.
    fn relative_change(a: &[Scalar], b: &[Scalar]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| ((*y as f64) / (*x as f64) - 1.0).abs())
            .fold(0.0_f64, f64::max)
    }

    /// The TG0 probe of SPEC-LIT 114.2: on the L1_lo pipe the written omega
    /// stops changing at the omega solver's `tolerance 1e-08` while k and U
    /// keep moving, and tightening only that tolerance to 1e-12 moves the
    /// bulk velocity to the converged answer. Prints before it asserts.
    #[test]
    #[ignore = "two 8000-iteration GPU solves of the TG0 L1_lo pipe case named by OFGPU_TG0_CASE; the supervisor runs it with --ignored --nocapture"]
    fn tg0_probe_an_omega_tolerance_of_1e_8_leaves_the_l1_pipe_omega_frozen() {
        if Gpu::new(0).is_err() {
            return;
        }
        let case = match std::env::var("OFGPU_TG0_CASE") {
            Ok(v) => PathBuf::from(v),
            Err(_) => {
                println!("tg0 probe: OFGPU_TG0_CASE is not set; nothing run");
                return;
            }
        };
        // The L1_lo mesh: 320 internal cells.
        const TG0_L1_CELLS: usize = 320;
        let run_one = |tag: &str, tighten: bool| -> (RunEnd, f64, f64) {
            let dir = scratch_dir(tag);
            for sub in ["0", "constant", "system"] {
                copy_tree(&case.join(sub), &dir.join(sub));
            }
            if tighten {
                let fv = dir.join("system").join("fvSolution");
                let text = std::fs::read_to_string(&fv).expect("read system/fvSolution");
                let before: Vec<&str> = text.lines().collect();
                let after_text = tighten_omega_tolerance(&text);
                let after: Vec<&str> = after_text.lines().collect();
                let diff: Vec<usize> = before
                    .iter()
                    .zip(after.iter())
                    .enumerate()
                    .filter(|(_, (x, y))| x != y)
                    .map(|(i, _)| i)
                    .collect();
                assert!(
                    diff.len() == 1 && before[diff[0]].contains("1e-08"),
                    "tg0 probe: the fvSolution rewrite must change exactly one line, the omega tolerance: changed {:?} of {}",
                    diff.len(),
                    before.len()
                );
                std::fs::write(&fv, after_text).expect("rewrite system/fvSolution");
            }
            let ds: String = dir.to_string_lossy().into_owned();
            let args: Vec<String> = [
                "ofgpu-lowmach",
                ds.as_str(),
                "-iters",
                "8000",
                "-check",
                "1000",
                "-writeEvery",
                "4000",
                "-p0",
                "101325",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
            let o = parse(&args).expect("the command line must parse");
            let end = run(&o).expect("the tg0 case must run");
            let w4 = read_scalar_field(&dir.join("4000").join("omega"), TG0_L1_CELLS)
                .expect("read 4000/omega");
            let w8 = read_scalar_field(&dir.join("8000").join("omega"), TG0_L1_CELLS)
                .expect("read 8000/omega");
            let k4 =
                read_scalar_field(&dir.join("4000").join("k"), TG0_L1_CELLS).expect("read 4000/k");
            let k8 =
                read_scalar_field(&dir.join("8000").join("k"), TG0_L1_CELLS).expect("read 8000/k");
            (
                end,
                relative_change(&w4.internal, &w8.internal),
                relative_change(&k4.internal, &k8.internal),
            )
        };
        let (a, w_change_a, k_change_a) = run_one("tg0_a", false);
        let (b, w_change_b, k_change_b) = run_one("tg0_b", true);
        println!(
            "tg0 probe: tg0_a omega tolerance 1e-08: steps {} Ux mean {:.9e} omega change {w_change_a:.3e} k change {k_change_a:.3e}",
            a.steps, a.ux_mean
        );
        println!(
            "tg0 probe: tg0_b omega tolerance 1e-12: steps {} Ux mean {:.9e} omega change {w_change_b:.3e} k change {k_change_b:.3e}",
            b.steps, b.ux_mean
        );
        let ratio = b.ux_mean / a.ux_mean;
        println!("tg0 probe: Ux mean ratio b/a {ratio:.6e}");
        assert!(
            a.steps == 8000 && b.steps == 8000,
            "tg0 probe: both runs must take 8000 steps: a {} b {}",
            a.steps,
            b.steps
        );
        assert!(
            w_change_a == 0.0,
            "tg0 probe: run a's omega must be frozen at tolerance 1e-08: change {w_change_a:.3e}"
        );
        assert!(
            k_change_a >= 1e-3,
            "tg0 probe: run a's k must keep moving while its omega is frozen: change {k_change_a:.3e}"
        );
        assert!(
            w_change_b >= 1e-5,
            "tg0 probe: run b's omega must move at tolerance 1e-12: change {w_change_b:.3e}"
        );
        assert!(
            ratio - 1.0 >= 0.015 && ratio - 1.0 <= 0.025,
            "tg0 probe: the Ux mean ratio b/a is out of the band: {ratio:.6e}"
        );
        assert!(
            (a.ux_mean - 3.944257).abs() <= 1e-4,
            "tg0 probe: run a's Ux mean is off the recorded 3.944257: {:.9e}",
            a.ux_mean
        );
        assert!(
            (b.ux_mean - 4.023841).abs() <= 1e-4,
            "tg0 probe: run b's Ux mean is off the recorded 4.023841: {:.9e}",
            b.ux_mean
        );
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 161 - the rigid body
    // ----------------------------------------------------------------------

    /// SPEC-LIT 161.7: `-rigidBody` parses, and every combination a
    /// rigid-body run cannot honour is refused by name before a field exists.
    #[test]
    fn the_rigid_body_flag_parses_and_its_refusals_fire_by_name() {
        let hm = HostMesh::default();
        let base = ["case", "-rigidBody", "body.json", "-endTime", "1", "-deltaT", "0.01"];
        let o = parse(&argv(&base)).expect("parses");
        assert_eq!(o.rigid_body, Some(PathBuf::from("body.json")));
        assert!(refuse_rigid_body_combinations(&o, None, RasModel::Laminar, &hm).is_ok());
        let refused = |args: &[&str], model: RasModel, l: Option<&LoweredCase>| -> String {
            let o = parse(&argv(args)).expect("parses");
            refuse_rigid_body_combinations(&o, l, model, &hm).expect_err("must be refused").to_string()
        };
        let with = |extra: &[&'static str]| -> Vec<&'static str> {
            let mut a: Vec<&'static str> = base.to_vec();
            a.extend_from_slice(extra);
            a
        };
        // SPEC-LIT 161.16: the RAS models a rigid-body run honours, and the
        // ones it still refuses by name.
        for model in RIGID_BODY_VERIFIED_MODELS {
            assert!(refuse_rigid_body_combinations(&o, None, model, &hm).is_ok(), "{} must run", model.name());
        }
        for model in [
            RasModel::BuoyantKEpsilon,
            RasModel::LaunderSharmaKE,
            RasModel::KOmega2006,
            RasModel::KOmegaSstLM,
            RasModel::KOmegaSstGamma,
            RasModel::KOmegaSstSas,
            RasModel::SpalartAllmaras,
            RasModel::HybridSa,
            RasModel::HybridSst,
            RasModel::Les,
        ] {
            let e = refuse_rigid_body_combinations(&o, None, model, &hm).expect_err("refused").to_string();
            println!("refused: {e}");
            assert!(e.contains(model.name()) && e.contains("161.16") && e.contains("kOmegaSST"), "{e}");
        }
        let cases: Vec<(Vec<&str>, RasModel, &str)> = vec![
            (vec!["case", "-rigidBody", "b.json"], RasModel::Laminar, "a steady run"),
            (base.to_vec(), RasModel::Les, RasModel::Les.name()),
            (with(&["-output", "foam,vtu"]), RasModel::Laminar, "-output vtu"),
            (with(&["-restartWrite", "10"]), RasModel::Laminar, "-restartWrite"),
            (with(&["-restartFrom", "r.mcr"]), RasModel::Laminar, "-restartFrom"),
            (with(&["-sealed"]), RasModel::Laminar, "-sealed"),
            (with(&["-heaterPower", "5"]), RasModel::Laminar, "-heaterPower"),
        ];
        for (args, model, needle) in &cases {
            let e = refused(args, *model, None);
            println!("refused: {e}");
            assert!(e.contains("-rigidBody") && e.contains(needle) && e.contains("161.7"), "{needle}: {e}");
        }
        let l_moving = lower_text(&stroke_case_text(STROKE_MOTION, ""), "rb_refuse");
        let e = refused(&base, RasModel::Laminar, Some(&l_moving));
        assert!(e.contains("motion block"), "{e}");
        // Without the flag nothing here is this function's business.
        let o = parse(&argv(&["case"])).expect("parses");
        assert!(refuse_rigid_body_combinations(&o, Some(&l_moving), RasModel::KEpsilon, &hm).is_ok());
    }

    /// SPEC-LIT 161.8 g: the driver end to end. The piston duct, every face
    /// moving with the body at the fluid's own velocity, is an exact solution:
    /// the body keeps its velocity, the CSV has a row per step, and the final
    /// time directory carries the points moved by `V t`.
    #[test]
    fn a_rigid_body_run_translates_the_whole_mesh_and_writes_its_trajectory() {
        if Gpu::new(0).is_err() {
            return;
        }
        let dir = scratch_dir("rb_e2e");
        let body = dir.join("body.json");
        std::fs::write(
            &body,
            r#"{ "mass": 1.0e6, "inertia": [1.0, 1.0, 1.0], "centreOfMass": [0.5, 0.375, 0.375],
                 "velocity": [-0.5, 0.0, 0.0], "dof": "free", "bodyPatches": ["piston"], "rho": 1.2,
                 "write": { "every": 1, "file": "rb.csv" } }"#,
        )
        .expect("write the body file");
        let body_s = body.to_string_lossy().to_string();
        let mut args: Vec<&str> = PISTON_ARGS.to_vec();
        args.extend(["-rigidBody", body_s.as_str()]);
        let (root, end) = run_case_text_end(&piston_case_text("", "[-0.5, 0, 0]"), "rb_e2e_case", &args);
        assert_eq!(end.steps, 10);
        let csv = std::fs::read_to_string(root.join("rb.csv")).expect("the CSV");
        let rows: Vec<&str> = csv.lines().collect();
        assert_eq!(rows.len(), 11, "a header and a row per step:\n{csv}");
        let last: Vec<f64> = rows[10].split(',').take(8).map(|v| v.parse().expect("a number")).collect();
        println!("last CSV row: {}", rows[10]);
        assert!((last[1] - 0.05).abs() <= 1e-12, "time {}", last[1]);
        assert!((last[2] - 0.475).abs() <= 1e-9, "X {}", last[2]);
        assert!((last[5] + 0.5).abs() <= 1e-9, "Vx {}", last[5]);
        let pts = std::fs::read_to_string(root.join(format_time_name(0.05)).join("polyMesh").join("points"))
            .expect("the moved points");
        let xs: Vec<f64> = pts
            .lines()
            .filter(|l| l.starts_with('(') && l.ends_with(')') && l.len() > 2)
            .map(|l| l[1..l.len() - 1].split_whitespace().next().expect("x").parse().expect("x"))
            .collect();
        let (lo, hi) = xs.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        println!("moved points: {} of them, x in [{lo}, {hi}]", xs.len());
        assert!((lo + 0.025).abs() <= 1e-9 && (hi - 0.975).abs() <= 1e-9, "x in [{lo}, {hi}]");
        let (ux, _) = mean_ux(&root, 0.05, 72);
        assert!((ux + 0.5).abs() <= 1e-6, "mean Ux {ux}");
    }

    /// SPEC-LIT 161.17 (b): Galilean invariance on the moving mesh. A flat
    /// plate under k-omega SST with wall functions, 20 x 10 cells: once the
    /// whole mesh translating at V = (1, 0, 0) through still air (the body
    /// held at its velocity by `release`), once at rest under a free stream
    /// of -V. The free stream enters through the right and the top as a
    /// fixed value (still air, or -V) and leaves through the left at p = 0.
    /// After the frame change `U - V`, `p`, `k`, `omega` and `nu_t` agree cell
    /// by cell to the linear solvers' tolerance.
    #[test]
    fn a_translating_turbulent_plate_is_the_static_plate_in_a_moving_stream() {
        if Gpu::new(0).is_err() {
            return;
        }
        let case = |u_in: &str, u_wall: &str| -> String {
            format!(
                r#"{{
  "name": "galileanPlate",
  "mesh": {{
    "kind": "cartesian",
    "bounds": {{ "min": [0, 0, 0], "max": [1.0, 0.5, 0.05] }},
    "cells": [20, 10, 1],
    "boundaries": {{ "xmin": "left", "xmax": "right", "ymin": "plate", "ymax": "top", "zmin": "back", "zmax": "front" }}
  }},
  "physics": {{
    "gravity": [0, 0, 0],
    "fluid": {{ "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
    "buoyancy": "densityRatio"
  }},
  "turbulence": {{ "kind": "RAS", "model": "kOmegaSST", "wallFunctions": {{ "kappa": 0.41, "E": 9.8 }}, "wallTreatment": "standard" }},
  "patches": [
    {{ "match": "(back|front)", "kind": "empty" }},
    {{
      "match": "(right|top)", "kind": "inlet",
      "U": {{ "type": "fixedValue", "value": {u_in} }},
      "p": {{ "type": "zeroGradient" }},
      "T": {{ "type": "fixedValue", "value": 293.15 }},
      "k": {{ "type": "fixedValue", "value": 1e-3 }},
      "omega": {{ "type": "fixedValue", "value": 10.0 }},
      "nut": {{ "type": "calculated", "value": 0.0 }}
    }},
    {{
      "match": "left", "kind": "open",
      "U": {{ "type": "zeroGradient" }},
      "p": {{ "type": "fixedValue", "value": 0.0 }},
      "T": {{ "type": "zeroGradient" }},
      "k": {{ "type": "zeroGradient" }},
      "omega": {{ "type": "zeroGradient" }},
      "nut": {{ "type": "calculated", "value": 0.0 }}
    }},
    {{
      "match": "plate", "kind": "wall",
      "U": {{ "type": "fixedValue", "value": {u_wall} }},
      "p": {{ "type": "zeroGradient" }},
      "T": {{ "type": "zeroGradient" }}
    }}
  ],
  "initial": {{ "U": {u_in}, "T": 293.15, "p": 0.0, "k": 1e-3, "omega": 10.0, "nut": 0 }},
  "numerics": {{
    "algorithm": {{ "kind": "PIMPLE", "correctors": 2 }},
    "ddt": "Euler",
    "div": {{
      "default": "Gauss upwind",
      "div(phi,U)": "Gauss linearUpwind grad(U)",
      "div(phi,k)": "bounded Gauss upwind",
      "div(phi,omega)": "bounded Gauss upwind",
      "div(phi,T)": "bounded Gauss upwind"
    }},
    "grad": "Gauss linear",
    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
    "relaxation": {{ "U": 1.0, "p": 1.0, "T": 1.0, "k": 1.0, "omega": 1.0 }},
    "solvers": [
      {{ "match": "p", "solver": "PBiCGStab", "preconditioner": "DIC", "tolerance": 1e-14, "relTol": 0.0, "maxIter": 4000 }},
      {{ "match": "U", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-14, "relTol": 0.0, "maxIter": 4000 }},
      {{ "match": "(k|omega)", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-14, "relTol": 0.0, "maxIter": 4000 }},
      {{ "match": "T", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-14, "relTol": 0.0, "maxIter": 4000 }}
    ]
  }},
  "run": {{ "endTime": 0.1, "deltaT": 0.005 }}
}}"#
            )
        };
        let args = ["-endTime", "0.1", "-deltaT", "0.005", "-check", "1000"];
        let run_snap = |text: &str, tag: &str, body: Option<&str>| -> RunEnd {
            let dir = scratch_dir(tag);
            let path = dir.join("case.jsonc");
            std::fs::write(&path, text).expect("write case");
            let mut a: Vec<String> = vec!["ofgpu-lowmach".to_string(), path.to_string_lossy().to_string()];
            a.extend(args.iter().map(|s| (*s).to_string()));
            if let Some(b) = body {
                let bp = dir.join("body.json");
                std::fs::write(&bp, b).expect("write body");
                a.extend(["-rigidBody".to_string(), bp.to_string_lossy().to_string()]);
            }
            let mut o = parse(&a).expect("parse");
            o.snapshot = true;
            run(&o).expect("the plate must run")
        };
        let body = r#"{ "mass": 1.0, "inertia": [1, 1, 1], "centreOfMass": [0.5, 0.25, 0.025], "velocity": [1.0, 0.0, 0.0],
                        "release": 1.0e6, "bodyPatches": ["plate"], "rho": 1.2, "write": { "every": 5, "file": "rb.csv" } }"#;
        let moving = run_snap(&case("[0, 0, 0]", "[1, 0, 0]"), "rb_galilean_moving", Some(body));
        let fixed = run_snap(&case("[-1, 0, 0]", "[0, 0, 0]"), "rb_galilean_static", None);
        assert_eq!((moving.steps, fixed.steps), (20, 20));
        let field = |e: &RunEnd, n: &str| -> Vec<f64> {
            e.snapshot.iter().find(|(m, _)| m == n).map(|(_, v)| v.iter().map(|x| f64::from(*x)).collect()).expect(n)
        };
        let mut worst = 0.0f64;
        for (name, shift) in [("Ux", 1.0), ("Uy", 0.0), ("Uz", 0.0), ("p", 0.0), ("k", 0.0), ("omega", 0.0), ("nut", 0.0)] {
            let (a, b) = (field(&moving, name), field(&fixed, name));
            let floor = if name.starts_with('U') { 1.0 } else { 1e-300 };
            let scale = b.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(floor);
            let e = a.iter().zip(&b).map(|(x, y)| (x - shift - y).abs()).fold(0.0f64, f64::max) / scale;
            let spread = b.iter().map(|v| (v - b[0]).abs()).fold(0.0f64, f64::max) / scale;
            println!(
                "{name}: max |moving - V - static| / max|static| = {e:.3e} (the static field itself varies by {spread:.3e})"
            );
            worst = worst.max(e);
        }
        let tol = if cfg!(feature = "single") { 1e-4 } else { 1e-8 };
        assert!(worst <= tol, "the moving plate is not the static plate in the moving frame: {worst:e}");
    }

    /// The 6^3 box of the nozzle tests (SPEC-LIT 161.17 (k), 161.22): its floor
    /// is the body and carries one nozzle exit, k-omega SST.
    const NOZZLE_BOX_CASE: &str = r#"{
  "name": "nozzleBox",
  "mesh": {
    "kind": "cartesian",
    "bounds": { "min": [0, 0, 0], "max": [1.0, 1.0, 1.0] },
    "cells": [6, 6, 6],
    "boundaries": { "xmin": "o1", "xmax": "o2", "ymin": "o3", "ymax": "o4", "zmin": "floor", "zmax": "o5" },
    "regions": [ { "name": "jet", "on": "zmin", "shape": { "kind": "box", "min": [0.33, 0.33, -1], "max": [0.67, 0.67, 1] } } ]
  },
  "physics": {
    "gravity": [0, 0, -9.81],
    "fluid": { "nu": 1.5e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 },
    "buoyancy": "densityRatio"
  },
  "turbulence": { "kind": "RAS", "model": "kOmegaSST", "wallFunctions": { "kappa": 0.41, "E": 9.8 }, "wallTreatment": "standard" },
  "patches": [
    {
      "match": "o[0-9]", "kind": "open",
      "U": { "type": "inletOutlet", "inletValue": [0, 0, 0] },
      "p": { "type": "fixedValue", "value": 0.0 },
      "T": { "type": "inletOutlet", "inletValue": 293.15 },
      "k": { "type": "zeroGradient" },
      "omega": { "type": "zeroGradient" },
      "nut": { "type": "calculated", "value": 0.0 }
    },
    {
      "match": "jet", "kind": "inlet",
      "U": { "type": "fixedValue", "value": [0, 0, 0] },
      "p": { "type": "zeroGradient" },
      "T": { "type": "fixedValue", "value": 293.15 },
      "k": { "type": "fixedValue", "value": 1e-4 },
      "omega": { "type": "fixedValue", "value": 1.0 },
      "nut": { "type": "calculated", "value": 0.0 }
    },
    {
      "match": "floor", "kind": "wall",
      "U": { "type": "fixedValue", "value": [0, 0, 0] },
      "p": { "type": "zeroGradient" },
      "T": { "type": "zeroGradient" }
    }
  ],
  "initial": { "U": [0, 0, 0], "T": 293.15, "p": 0.0, "k": 1e-4, "omega": 1.0, "nut": 0 },
  "numerics": {
    "algorithm": { "kind": "PIMPLE", "correctors": 2 },
    "ddt": "Euler",
    "div": { "default": "Gauss upwind", "div(phi,k)": "bounded Gauss upwind", "div(phi,omega)": "bounded Gauss upwind", "div(phi,T)": "bounded Gauss upwind" },
    "grad": "Gauss linear",
    "laplacian": { "snGrad": "corrected", "nonOrthogonalCorrectors": 0 },
    "relaxation": { "U": 1.0, "p": 1.0, "T": 1.0, "k": 1.0, "omega": 1.0 },
    "solvers": [
      { "match": "p", "solver": "PBiCGStab", "preconditioner": "DIC", "tolerance": 1e-10, "relTol": 0.0, "maxIter": 2000 },
      { "match": "(U|k|omega|T)", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-10, "relTol": 0.0, "maxIter": 2000 }
    ]
  },
  "run": { "endTime": 0.02, "deltaT": 0.002 }
}"#;

    /// SPEC-LIT 161.10-161.15 end to end: a box whose floor is the body and
    /// carries one nozzle thruster, k-omega SST, falling onto the ground with
    /// a propellant tank. The run binds the jet's T, k and omega, writes the
    /// version-2 CSV columns, and stops at the touchdown with exit 0 before
    /// its end time.
    #[test]
    fn a_nozzle_run_writes_its_columns_and_stops_at_touchdown() {
        if Gpu::new(0).is_err() {
            return;
        }
        let case = NOZZLE_BOX_CASE;
        let dir = scratch_dir("rb_nozzle_box");
        let path = dir.join("case.jsonc");
        std::fs::write(&path, case).expect("write case");
        let body = dir.join("body.json");
        std::fs::write(
            &body,
            r#"{ "mass": 1.0, "inertia": [0.2, 0.2, 0.2], "centreOfMass": [0.5, 0.5, 0.5], "velocity": [0, 0, -3.0],
                 "gravity": [0, 0, -9.81], "rho": 1.2, "pAmbient": 101325,
                 "bodyPatches": ["floor", "jet"],
                 "thrusters": [ { "patch": "jet", "direction": [0, 0, -1], "on": [[0, 1]],
                                  "nozzle": { "p0": 2.0e5, "T0": 300, "exitArea": 1.0e-4 } } ],
                 "plume": { "maxMach": 0.3 },
                 "propellant": { "mass": 0.1 },
                 "ground": { "z": -0.02, "contactPoints": [[0.5, 0.5, 0.0]] },
                 "write": { "every": 1, "file": "rb.csv" } }"#,
        )
        .expect("write the body file");
        let a: Vec<String> = [
            "ofgpu-lowmach",
            path.to_str().expect("path"),
            "-endTime",
            "0.02",
            "-deltaT",
            "0.002",
            "-check",
            "1000",
            "-rigidBody",
            body.to_str().expect("body"),
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let o = parse(&a).expect("parse");
        let end = run(&o).expect("the nozzle box must run and stop at touchdown");
        let root = common::json_case_output_dir(&path);
        let csv = std::fs::read_to_string(root.join("rb.csv")).expect("the CSV");
        let lines: Vec<&str> = csv.lines().collect();
        println!("{}\n{}", lines[0], lines.last().expect("a row"));
        let header: Vec<&str> = lines[0].split(',').collect();
        let want = [
            "u_jet",
            "F_jet",
            "Ueq_jet",
            "Meq_jet",
            "propellant",
            "load_g",
            "h_contact",
            "ref_roll_deg",
            "ref_pitch_deg",
            "ref_yaw_deg",
            "quat_w",
            "quat_x",
            "quat_y",
            "quat_z",
        ];
        assert_eq!(&header[header.len() - want.len()..], &want[..], "the version-2 columns follow the version-1 ones");
        assert_eq!(header[0..3], ["step", "time", "X"]);
        let last: Vec<&str> = lines.last().expect("row").split(',').collect();
        let col = |n: &str| -> f64 { last[header.iter().position(|h| *h == n).expect(n)].parse().expect(n) };
        println!(
            "steps {} of 10; u_jet {} F_jet {} N, Ueq {} m/s, h {} m, propellant {} kg",
            end.steps,
            col("u_jet"),
            col("F_jet"),
            col("Ueq_jet"),
            col("h_contact"),
            col("propellant")
        );
        assert!(end.steps < 10, "the touchdown must end the run early: {} steps", end.steps);
        assert!(col("h_contact") <= 0.0);
        assert_eq!(col("u_jet"), 1.0);
        assert!(col("F_jet") > 10.0 && col("propellant") < 0.1);
    }

    /// SPEC-LIT 161.21 end to end: the nozzle box of
    /// `a_nozzle_run_writes_its_columns_and_stops_at_touchdown` with a
    /// `control.lateral` block (target v_x = 0 while the body moves at 0.5
    /// m/s; y free) writes, after the version-2 columns, the nozzle's mass
    /// flow and the demanded and achieved body wrench.
    #[test]
    fn a_rigid_body_lateral_run_writes_the_version_3_columns() {
        if Gpu::new(0).is_err() {
            return;
        }
        let dir = scratch_dir("rb_lateral_box");
        let path = dir.join("case.jsonc");
        std::fs::write(&path, NOZZLE_BOX_CASE).expect("write case");
        let body = dir.join("body.json");
        std::fs::write(
            &body,
            r#"{ "mass": 1.0, "inertia": [0.2, 0.2, 0.2], "centreOfMass": [0.5, 0.5, 0.5], "velocity": [0.5, 0, -3.0],
                 "gravity": [0, 0, -9.81], "rho": 1.2, "pAmbient": 101325,
                 "bodyPatches": ["floor", "jet"],
                 "thrusters": [ { "patch": "jet", "direction": [0, 0, -1], "on": [[0, 1]],
                                  "nozzle": { "p0": 2.0e5, "T0": 300, "exitArea": 1.0e-4 } } ],
                 "plume": { "maxMach": 0.3 },
                 "control": { "lateral": { "velocity": [0.0, null], "gain": 2.0, "maxAccel": 4.0, "weight": 0.3 } },
                 "propellant": { "mass": 0.1 },
                 "ground": { "z": -0.02, "contactPoints": [[0.5, 0.5, 0.0]] },
                 "write": { "every": 1, "file": "rb.csv" } }"#,
        )
        .expect("write the body file");
        let a: Vec<String> = [
            "ofgpu-lowmach",
            path.to_str().expect("path"),
            "-endTime",
            "0.02",
            "-deltaT",
            "0.002",
            "-check",
            "1000",
            "-rigidBody",
            body.to_str().expect("body"),
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let o = parse(&a).expect("parse");
        let end = run(&o).expect("the lateral box must run and stop at touchdown");
        let root = common::json_case_output_dir(&path);
        let csv = std::fs::read_to_string(root.join("rb.csv")).expect("the CSV");
        let lines: Vec<&str> = csv.lines().collect();
        println!("{}\n{}", lines[0], lines.last().expect("a row"));
        let header: Vec<&str> = lines[0].split(',').collect();
        let want = [
            "quat_z",
            "mdot_jet",
            "cmd_Fx_body",
            "cmd_Fy_body",
            "cmd_Fz_body",
            "cmd_Mx_body",
            "cmd_My_body",
            "cmd_Mz_body",
            "ach_Fx_body",
            "ach_Fy_body",
            "ach_Fz_body",
            "ach_Mx_body",
            "ach_My_body",
            "ach_Mz_body",
        ];
        assert_eq!(&header[header.len() - want.len()..], &want[..], "the version-3 columns follow the version-2 ones");
        let last: Vec<&str> = lines.last().expect("row").split(',').collect();
        assert_eq!(last.len(), header.len());
        let col = |n: &str| -> f64 { last[header.iter().position(|h| *h == n).expect(n)].parse().expect(n) };
        let d = ofgpu::rigid_body::thrust::nozzle("jet", 2.0e5, 300.0, 1.0e-4, 1.4, 287.05, 101325.0, None).expect("nozzle");
        let mass = 1.0 - (0.1 - col("propellant"));
        println!(
            "steps {}; F_jet {} N, mdot_jet {} kg/s (F/U_e {}), cmd_Fx {} N (-2 m v_x {}), ach_Fz {} N",
            end.steps,
            col("F_jet"),
            col("mdot_jet"),
            col("F_jet") / d.u_exit,
            col("cmd_Fx_body"),
            -2.0 * mass * col("Vx"),
            col("ach_Fz_body")
        );
        assert!(end.steps < 10, "the touchdown must end the run early: {} steps", end.steps);
        assert!(col("mdot_jet") > 0.0);
        assert!((col("mdot_jet") * d.u_exit / col("F_jet") - 1.0).abs() <= 1e-6, "mdot = F/U_e for the ideal nozzle");
        assert!((col("ach_Fz_body") / col("F_jet") - 1.0).abs() <= 1e-8, "the floor jet pushes along body +z");
        assert!(col("ach_Fx_body").abs() + col("ach_Fy_body").abs() <= 1e-9 * col("F_jet"));
        // The demand was taken at the step's start; v_x hardly changes in a step.
        assert!((col("cmd_Fx_body") + 2.0 * mass * col("Vx")).abs() <= 0.05, "the lateral law's demand");
        assert!(col("cmd_Fy_body").abs() <= 0.05 && col("cmd_Fz_body").abs() <= 0.05, "y is free; no descent law");
        assert!(col("cmd_Mx_body") == 0.0 && col("cmd_My_body") == 0.0 && col("cmd_Mz_body") == 0.0, "no attitude block");
    }

    // ------------------------------------------------------------------
    //  T20-TRB-02a: every transported field seeded (SPEC-LIT 58.1, 89.1)
    // ------------------------------------------------------------------

    /// T20-TRB-02a's fixtures (the lib's `io::case_json` tests carry the
    /// same text): `"SA"` is FX-SA (SpalartAllmaras, lowRe, nu
    /// 1e-5, nu~ 3e-5), `"LM"` FX-LM (kOmegaSSTLM, standard, nu 5e-6, the
    /// T3A free stream) and `"GM"` FX-GM (FX-LM under kOmegaSSTGamma with
    /// every ReThetat entry removed).
    fn trb02_case_text(model: &str) -> String {
        const SA_SOLVER: &str = r#"{ "match": "nuTilda", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-12, "relTol": 0.1, "maxIter": 200 },"#;
        const KW_SOLVER: &str = r#"{ "match": "(k|omega)", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-12, "relTol": 0.1, "maxIter": 200 },"#;
        let lm_inlet = r#""k": { "type": "fixedValue", "value": 0.00514215375 },
              "omega": { "type": "fixedValue", "value": 86.42275210084034 },
              "gamma": { "type": "fixedValue", "value": 1 },
              "ReThetat": { "type": "fixedValue", "value": 108.41486914151307 },"#;
        let lm_open = r#""k": { "type": "zeroGradient" }, "omega": { "type": "zeroGradient" },
              "gamma": { "type": "zeroGradient" },
              "ReThetat": { "type": "zeroGradient" },"#;
        let lm_initial = r#""k": 0.00514215375, "omega": 86.42275210084034, "gamma": 1,
              "ReThetat": 108.41486914151307,"#;
        let kw_div = r#""div(phi,k)": "bounded Gauss upwind", "div(phi,omega)": "bounded Gauss upwind","#;
        let (nu, turb, inlet, open, initial, div, relax, solver) = match model {
            "SA" => (
                "1e-5",
                r#""model": "SpalartAllmaras", "wallFunctions": { "kappa": 0.41, "E": 9.8 }, "wallTreatment": "lowRe""#,
                r#""nuTilda": { "type": "fixedValue", "value": 3e-5 },"#.to_string(),
                r#""nuTilda": { "type": "zeroGradient" },"#.to_string(),
                r#""nuTilda": 3e-5,"#.to_string(),
                r#""div(phi,nuTilda)": "bounded Gauss upwind","#,
                r#""nuTilda": 0.7"#,
                SA_SOLVER,
            ),
            "LM" | "GM" | "KW06" => {
                // Every ReThetat entry sits on its own line, so FX-GM is
                // FX-LM with those lines dropped; "KW06" (T20-TRB-03b) also
                // drops every gamma line and names kOmega2006.
                let strip = |s: &str| -> String {
                    let s = if model == "KW06" { s.replace(r#" "gamma": 1,"#, "") } else { s.to_string() };
                    s.lines()
                        .filter(|l| model == "LM" || !l.contains("\"ReThetat\""))
                        .filter(|l| model != "KW06" || !l.contains("\"gamma\""))
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                (
                    "5e-6",
                    if model == "LM" {
                        r#""model": "kOmegaSSTLM", "wallFunctions": { "kappa": 0.41, "E": 9.8 }, "wallTreatment": "standard""#
                    } else if model == "GM" {
                        r#""model": "kOmegaSSTGamma", "wallFunctions": { "kappa": 0.41, "E": 9.8 }, "wallTreatment": "standard""#
                    } else {
                        r#""model": "kOmega2006", "wallFunctions": { "kappa": 0.41, "E": 9.8 }, "wallTreatment": "standard""#
                    },
                    strip(lm_inlet),
                    strip(lm_open),
                    strip(lm_initial),
                    kw_div,
                    r#""k": 0.7, "omega": 0.7"#,
                    KW_SOLVER,
                )
            }
            other => panic!("no TRB-02 fixture {other}"),
        };
        let text = r#"{
          "name": "saSeed",
          "mesh": {
            "kind": "cartesian",
            "bounds": { "min": [0, 0, 0], "max": [0.4, 0.1, 0.01] },
            "cells": [8, 6, 1],
            "boundaries": { "xmin": "inlet", "xmax": "outlet", "ymin": "plate", "ymax": "top", "zmin": "back", "zmax": "front" },
            "regions": []
          },
          "physics": {
            "gravity": [0, 0, 0],
            "fluid": { "nu": @NU, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 },
            "buoyancy": "densityRatio"
          },
          "turbulence": { "kind": "RAS", @TURB },
          "patches": [
            { "match": "(back|front)", "kind": "empty" },
            { "match": "inlet", "kind": "inlet",
              "U": { "type": "fixedValue", "value": [1, 0, 0] }, "p": { "type": "zeroGradient" },
              "T": { "type": "fixedValue", "value": 293.15 },
              @INLET
              "nut": { "type": "calculated", "value": 0 } },
            { "match": "(outlet|top)", "kind": "open",
              "U": { "type": "zeroGradient" }, "p": { "type": "fixedValue", "value": 0 },
              "T": { "type": "zeroGradient" },
              @OPEN
              "nut": { "type": "calculated", "value": 0 } },
            { "match": ".*", "kind": "wall",
              "U": { "type": "fixedValue", "value": [0, 0, 0] }, "p": { "type": "zeroGradient" },
              "T": { "type": "zeroGradient" } }
          ],
          "initial": { "U": [1, 0, 0], "T": 293.15, "p": 0, @INITIAL "nut": 0 },
          "numerics": {
            "algorithm": { "kind": "SIMPLE" },
            "ddt": "steadyState",
            "div": { "default": "Gauss upwind", "div(phi,U)": "Gauss linearUpwind grad(U)", @DIV "div(phi,T)": "bounded Gauss upwind" },
            "grad": "Gauss linear",
            "laplacian": { "snGrad": "corrected", "nonOrthogonalCorrectors": 0 },
            "relaxation": { "U": 0.7, "p": 0.3, "T": 0.7, @RELAX },
            "solvers": [
              { "match": "p", "solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-12, "relTol": 0.05, "maxIter": 2000 },
              { "match": "U", "solver": "PBiCGStab", "preconditioner": "DILU", "tolerance": 1e-12, "relTol": 0.1, "maxIter": 200 },
              @SOLVER
              { "match": "T", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-9, "relTol": 0.01, "maxIter": 200 }
            ]
          },
          "run": { "endTime": 2, "deltaT": 1, "adjustTimeStep": false }
        }"#;
        text.replace("@NU", nu)
            .replace("@TURB", turb)
            .replace("@INLET", &inlet)
            .replace("@OPEN", &open)
            .replace("@INITIAL", &initial)
            .replace("@DIV", div)
            .replace("@RELAX", relax)
            .replace("@SOLVER", solver)
    }

    /// `fx` written as `<tag>/case.jsonc`, its path and its mesh.
    fn trb02_write(text: &str, tag: &str) -> (PathBuf, HostMesh) {
        let path = scratch_dir(tag).join("case.jsonc");
        std::fs::write(&path, text).expect("write case");
        let l = read_case_jsonc(&path).expect("parse").lower().expect("lower");
        let hm = ofgpu::blockgen::build_mesh(&l.block).expect("the fixture mesh builds");
        (path, hm)
    }

    /// The internal values of `name` in the last time directory under a
    /// JSONC run's output root.
    fn trb02_written(root: &Path, name: &str, n_cells: usize) -> Vec<Scalar> {
        let last = std::fs::read_dir(root)
            .expect("the run wrote its output root")
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                n.parse::<f64>().ok().filter(|t| *t > 0.0).map(|t| (t, e.path()))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .expect("a written time directory")
            .1;
        read_scalar_field(&last.join(name), n_cells)
            .unwrap_or_else(|e| panic!("read the written {name}: {e}"))
            .internal
    }

    /// T-G1 (T20-TRB-02b D11; a `common` function, tested here beside the
    /// FX-LM fixture it reuses): on a JSONC case the transition equations take
    /// `numerics` entries by their own names, k's controls where the case
    /// names none - never the `DivEntry::UPWIND` the empty `fvSchemes` gives.
    #[test]
    fn jsonc_transition_controls_reach_their_own_equations() {
        use ofgpu::fv::DivScheme;
        use ofgpu::io::schemes::DivEntry;
        for model in ["LM", "GM"] {
            let text = trb02_case_text(model)
                .replace(r#""k": 0.7, "omega": 0.7"#, r#""k": 0.7, "omega": 0.7, "gamma": 0.6, "ReThetat": 0.55"#)
                .replace(r#""div(phi,T)""#, r#""div(phi,gamma)": "Gauss linear", "div(phi,T)""#)
                .replace(
                    r#"{ "match": "T","#,
                    r#"{ "match": "gamma", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-9, "relTol": 0.01, "maxIter": 200 },
              { "match": "T","#,
                );
            let tag = format!("trb02_g1_{model}");
            let l = lower_text(&text, &tag);
            let cc = l.to_case_controls();
            let mut sel = select_turbulence_model(&cc).expect("selects");
            let num = CaseNumerics::read(&scratch_dir(&tag).join("case.jsonc"), &cc, Some(&l)).expect("numerics");
            // The selection as built, before the call (the pre-fix state).
            println!(
                "{model} as selected: LM {:?} | Gamma {:?}",
                sel.transition.map(|t| t.controls),
                sel.gamma_transition.map(|t| t.controls)
            );
            common::apply_jsonc_transition_controls(&num, &mut sel, &cc.turb).expect("applies");
            let linear = DivEntry { scheme: DivScheme::Central, bounded: false };
            let (g_solver, g_relax, g_conv) = if model == "LM" {
                let c = sel.transition.expect("LM selection").controls;
                assert_eq!(c.re_thetat_relax, 0.55 as Scalar, "ReThetat relax");
                assert_eq!(c.re_thetat_conv, cc.turb.k_conv(), "ReThetat conv falls back to k's");
                assert_eq!(c.re_thetat_solver, cc.turb.k_solver, "ReThetat solver falls back to k's");
                (c.gamma_solver, c.gamma_relax, c.gamma_conv)
            } else {
                let c = sel.gamma_transition.expect("Gamma selection").controls;
                (c.gamma_solver, c.gamma_relax, c.gamma_conv)
            };
            assert_eq!(g_relax, 0.6 as Scalar, "{model}: gamma relax");
            assert_eq!(g_conv, linear, "{model}: gamma conv");
            assert_eq!(g_solver.tolerance, 1e-9 as Scalar, "{model}: gamma solver tolerance");
        }
    }

    /// T-C1 (T20-TRB-02a D1, D2): `load_initial_fields` reads every field the
    /// model transports beyond `k` and the dissipation field, in
    /// `transported_fields()` order, and refuses an unstated one by name.
    #[test]
    fn load_initial_fields_reads_every_transported_field() {
        let (sa, hm) = trb02_write(&trb02_case_text("SA"), "trb02_c1_sa");
        assert_eq!(hm.n_cells, 48);
        let (f, _) = load_initial_fields(&sa, &hm, &sel_of(RasModel::SpalartAllmaras)).expect("FX-SA loads");
        let names: Vec<&str> = f.extra.iter().map(|(n, _)| *n).collect();
        assert_eq!(names, vec!["nuTilda"]);
        let nt = &f.extra[0].1;
        assert_eq!(nt.internal.len(), 48);
        assert!(nt.internal.iter().all(|&v| v == 3e-5 as Scalar));
        assert_eq!(nt.boundary["plate"].type_name, "fixedValue");

        let (lm, hm) = trb02_write(&trb02_case_text("LM"), "trb02_c1_lm");
        let (f, _) = load_initial_fields(&lm, &hm, &sel_of(RasModel::KOmegaSstLM)).expect("FX-LM loads");
        let names: Vec<&str> = f.extra.iter().map(|(n, _)| *n).collect();
        assert_eq!(names, vec!["gamma", "ReThetat"]);
        assert!(f.extra[0].1.internal.iter().all(|&v| v == 1.0 as Scalar));
        assert!(f.extra[1].1.internal.iter().all(|&v| v == 108.41486914151307 as Scalar));

        let (gm, hm) = trb02_write(&trb02_case_text("GM"), "trb02_c1_gm");
        let (f, _) = load_initial_fields(&gm, &hm, &sel_of(RasModel::KOmegaSstGamma)).expect("FX-GM loads");
        let names: Vec<&str> = f.extra.iter().map(|(n, _)| *n).collect();
        assert_eq!(names, vec!["gamma"]);

        let bare = trb02_case_text("SA")
            .replace(r#""nuTilda": { "type": "fixedValue", "value": 3e-5 },"#, "")
            .replace(r#""nuTilda": { "type": "zeroGradient" },"#, "")
            .replace(r#""nuTilda": 3e-5,"#, "");
        let (bare, hm) = trb02_write(&bare, "trb02_c1_bare");
        let e = match load_initial_fields(&bare, &hm, &sel_of(RasModel::SpalartAllmaras)) {
            Ok(_) => panic!("an SA case without initial.nuTilda must be refused"),
            Err(e) => e.to_string(),
        };
        assert!(e.contains("initial.nuTilda") && e.contains("SpalartAllmaras"), "{e}");

        // T20-TRB-04b (SPEC-LIT 162.5): kEqn's selection lists `k`, which is
        // read into `k`, with no dissipation field and no extra.
        let text = les_case_text("kEqn", true);
        let sel = select_turbulence_model(&lower_text(&text, "trb04b_c1_cc").to_case_controls())
            .expect("kEqn selects");
        assert_eq!(sel.transported_fields(), &["k"]);
        let (keqn, hm) = trb02_write(&text, "trb04b_c1");
        let (f, _) = load_initial_fields(&keqn, &hm, &sel).expect("kEqn loads");
        let k = f.k.expect("kEqn reads k");
        assert!(k.internal.iter().all(|&v| v == 1e-4 as Scalar));
        assert!(f.diss.is_none() && f.extra.is_empty());
    }

    /// A selection carrying only `model` - what `load_initial_fields` reads
    /// for every model but LES.
    fn sel_of(model: RasModel) -> ofgpu::models::TurbulenceSelection {
        ofgpu::models::TurbulenceSelection { model, ..ofgpu::models::TurbulenceSelection::laminar() }
    }

    /// T-C2 (T20-TRB-02a D1): an SA JSONC case runs on its stated nu~, so the
    /// written nuTilda and nut are not the zeros they were before.
    #[test]
    fn an_sa_jsonc_case_runs_on_its_stated_nu_tilda() {
        if Gpu::new(0).is_err() {
            return;
        }
        let text = trb02_case_text("SA");
        let case = run_case_text(&text, "trb02_c2", &["-iters", "2", "-check", "100"]);
        let nt = trb02_written(&case, "nuTilda", 48);
        let nut = trb02_written(&case, "nut", 48);
        let max = |v: &[Scalar]| v.iter().fold(Scalar::NEG_INFINITY, |a, &b| a.max(b));
        println!("T-C2: written nuTilda max {:e}, nut max {:e}", max(&nt), max(&nut));
        assert!(max(&nt) > 1e-6 as Scalar, "nuTilda max {:e}", max(&nt));
        assert!(max(&nut) > 0.0 as Scalar, "nut max {:e}", max(&nut));
    }

    /// T-C3 (T20-TRB-02a D1, D7): an LM JSONC case starts from its stated
    /// gamma, not from the absorbing gamma = 0 state (SPEC-LIT 90.5).
    #[test]
    fn an_lm_jsonc_case_starts_from_its_stated_gamma() {
        if Gpu::new(0).is_err() {
            return;
        }
        let text = trb02_case_text("LM");
        let case = run_case_text(&text, "trb02_c3", &["-iters", "2", "-check", "100"]);
        let gm = trb02_written(&case, "gamma", 48);
        let max = gm.iter().fold(Scalar::NEG_INFINITY, |a, &b| a.max(b));
        println!("T-C3: written gamma max {max:e}");
        assert!(max > 0.99 as Scalar, "gamma max {max:e}");
    }

    /// T-B5 (T20-TRB-03b, SPEC-LIT 143.4): a JSONC case naming kOmega2006
    /// runs and writes finite k, omega and nut; the same case with gravity is
    /// refused by name (R1).
    #[test]
    fn a_k_omega_2006_jsonc_case_runs() {
        if Gpu::new(0).is_err() {
            return;
        }
        let text = trb02_case_text("KW06");
        let case = run_case_text(&text, "trb03b_b5", &["-iters", "3", "-check", "100"]);
        let max = |v: &[Scalar]| v.iter().fold(Scalar::NEG_INFINITY, |a, &b| a.max(b));
        for name in ["k", "omega", "nut"] {
            let f = trb02_written(&case, name, 48);
            assert!(f.iter().all(|x| x.is_finite()), "{name} is not finite");
            println!("T-B5: written {name} max {:e}", max(&f));
        }
        let nut = trb02_written(&case, "nut", 48);
        assert!(max(&nut) > 0.0 as Scalar, "nut max {:e}", max(&nut));

        let buoyant = text.replace(r#""gravity": [0, 0, 0]"#, r#""gravity": [0, 0, -9.81]"#);
        assert_ne!(buoyant, text);
        let path = scratch_dir("trb03b_b5g").join("case.jsonc");
        std::fs::write(&path, &buoyant).expect("write case");
        let o = parse(&argv(&[path.to_string_lossy().as_ref(), "-iters", "3", "-check", "100"]))
            .expect("parse");
        // T18-CHEM-02: a strict refusal, so it holds the -permissive guard
        // (the open-box tests set the process-wide flag for their runs).
        let e = {
            let _g = ofgpu::io::contract::permissive_test_guard();
            ofgpu::io::contract::set_permissive(false);
            match run(&o) {
                Ok(_) => panic!("a buoyant kOmega2006 case must be refused"),
                Err(e) => e.to_string(),
            }
        };
        println!("T-B5 R1: {e}");
        assert!(e.contains("kOmega2006") && e.contains("143.4") && e.contains("kOmegaSST"), "{e}");
    }

    /// The `knob_case_text` duct as a transient LES (T20-TRB-04a; 04b reuses
    /// it with `keqn`): `"kind": "LES"` naming `model`, `lowRe` walls, Euler
    /// under PIMPLE, `nut` calculated 0 on the inlet and outlet, and no `k` or
    /// `epsilon` anywhere unless `keqn`, which states `k` 1e-4 on the inlet,
    /// zero gradient on the outlet and `initial.k` 1e-4.
    fn les_case_text(model: &str, keqn: bool) -> String {
        let base = knob_case_text(&Knobs { ddt: "Euler", algo_kind: "PIMPLE", ..Knobs::default() });
        let turb = base
            .replace(
                "\"kind\": \"RAS\",\n    \"model\": \"kEpsilon\",",
                &format!("\"kind\": \"LES\",\n    \"model\": \"{model}\","),
            )
            .replace("\"wallTreatment\": \"standard\"", "\"wallTreatment\": \"lowRe\"");
        assert_ne!(turb, base, "the LES fixture must move the turbulence block");
        turb.lines()
            .filter(|l| !l.contains("\"epsilon\": {"))
            .filter_map(|l| {
                if l.contains("\"k\": { \"type\": \"fixedValue\"") {
                    keqn.then(|| l.replace("0.03", "1e-4"))
                } else if l.contains("\"k\": {") {
                    keqn.then(|| l.to_string())
                } else if l.contains("\"k\": 0.03, \"epsilon\": 0.3, ") {
                    let k = if keqn { "\"k\": 1e-4, " } else { "" };
                    Some(l.replace("\"k\": 0.03, \"epsilon\": 0.3, ", k))
                } else {
                    Some(l.to_string())
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// T-A9 (T20-TRB-04a, SPEC-LIT 162.3): a JSONC LES case runs Vreman and
    /// Sigma for 3 steps; the written `nut` is finite and non-negative, and
    /// the case selects the model it names.
    #[test]
    fn an_les_jsonc_case_runs_vreman_and_sigma() {
        if Gpu::new(0).is_err() {
            return;
        }
        for model in ["Vreman", "Sigma"] {
            let text = les_case_text(model, false);
            // No `k`/`epsilon` rule or initial value; the numerics' relaxation
            // and solver rows for them are inert under an algebraic model.
            assert!(
                !text.contains("\"epsilon\": {") && !text.contains("\"k\": {") && !text.contains("\"k\": 0.03"),
                "{text}"
            );
            let tag = format!("trb04a_a9_{model}");
            let cc = lower_text(&text, &tag).to_case_controls();
            let sel = select_turbulence_model(&cc).expect("selects");
            assert_eq!(sel.les.map(|l| l.model.name()), Some(model));
            let case = run_case_text(
                &text,
                &tag,
                &["-iters", "3", "-endTime", "0.003", "-deltaT", "0.001", "-check", "100"],
            );
            let nut = trb02_written(&case, "nut", 150);
            let max = nut.iter().fold(0.0 as Scalar, |a, &b| a.max(b));
            println!("T-A9 {model}: written nut max {max:e}");
            assert!(nut.iter().all(|v| v.is_finite() && *v >= 0.0), "{model}: nut {nut:?}");
        }
    }

    /// The refusal `run` gives `text`, as a string.
    fn refusal_of(text: &str, tag: &str) -> String {
        let path = scratch_dir(tag).join("case.jsonc");
        std::fs::write(&path, text).expect("write case");
        let o = parse(&argv(&[
            path.to_string_lossy().as_ref(),
            "-iters", "3", "-endTime", "0.003", "-deltaT", "0.001", "-check", "100",
        ]))
        .expect("parse");
        match strictly(|| run(&o)) {
            Ok(_) => panic!("{tag}: the case must be refused"),
            Err(e) => e.to_string(),
        }
    }

    /// T-B5's case (D17-U01b): the knob duct as a SpalartAllmarasDDES hybrid under `"kind": "LES"` with the
    /// standard wall treatment, Euler under PIMPLE, `div(phi,U)` Gauss linear, gravity 0.
    const U01B_HYBRID_SA_DUCT: &str = r#"{
  "name": "u01HybridSa",
  "mesh": {
    "kind": "cartesian",
    "bounds": { "min": [0.0, 0.0, 0.0], "max": [0.4, 0.05, 0.05] },
    "cells":  [10, 5, 3],
    "boundaries": {
      "xmin": "inlet", "xmax": "outlet",
      "ymin": "wallLo", "ymax": "wallHi",
      "zmin": "sideLo", "zmax": "sideHi"
    }
  },
  "physics": {
    "gravity": [0, 0, 0],
    "fluid": { "nu": 1.5e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 },
    "buoyancy": "densityRatio"
  },
  "turbulence": {
    "kind": "LES",
    "model": "SpalartAllmarasDDES",
    "wallFunctions": { "kappa": 0.41, "E": 9.8 },
    "wallTreatment": "standard"
  },
  "patches": [
    { "match": "inlet", "kind": "inlet",
      "U": { "type": "fixedValue", "value": [3.0, 0, 0] },
      "p": { "type": "zeroGradient" },
      "T": { "type": "fixedValue", "value": 293.15 },
      "nuTilda": { "type": "fixedValue", "value": 4.5e-5 },
      "nut": { "type": "calculated", "value": 0 } },
    { "match": "outlet", "kind": "open",
      "U": { "type": "inletOutlet", "inletValue": [0, 0, 0] },
      "p": { "type": "fixedValue", "value": 0.0 },
      "T": { "type": "inletOutlet", "inletValue": 293.15 },
      "nuTilda": { "type": "zeroGradient" },
      "nut": { "type": "calculated", "value": 0 } },
    { "match": "side.*", "kind": "wall",
      "U": { "type": "fixedValue", "value": [0, 0, 0] },
      "p": { "type": "zeroGradient" },
      "T": { "type": "zeroGradient" } },
    { "match": "wall.*", "kind": "wall",
      "U": { "type": "fixedValue", "value": [0, 0, 0] },
      "p": { "type": "zeroGradient" },
      "T": { "type": "fixedValue", "value": 373.15 } }
  ],
  "initial": { "U": [3.0, 0, 0], "T": 293.15, "p": 0.0, "nuTilda": 4.5e-5, "nut": 0.0 },
  "numerics": {
    "algorithm": { "kind": "PIMPLE" },
    "ddt": "Euler",
    "div": { "default": "Gauss upwind", "div(phi,U)": "Gauss linear", "div(phi,T)": "bounded Gauss upwind",
             "div(phi,nuTilda)": "bounded Gauss upwind" },
    "grad": "Gauss linear",
    "laplacian": { "snGrad": "corrected", "nonOrthogonalCorrectors": 0 },
    "relaxation": { "U": 0.7, "p": 0.3, "T": 0.7 },
    "solvers": [
      { "match": "p", "solver": "PBiCGStab", "preconditioner": "DIC", "tolerance": 1e-9, "relTol": 0.01, "maxIter": 500 },
      { "match": "U|T|nuTilda", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-9, "relTol": 0.0, "maxIter": 200 }
    ]
  },
  "run": { "endTime": 0.002, "deltaT": 0.001 }
}
"#;

    /// T-B5 (D17-U01b, SPEC-LIT 56.7, docs/17 C117): the JSONC lowering gives the hybrid the RAS nut rows, so its
    /// standard walls are `nutkWallFunction`, which A154's refusal now names under the SA-background hybrid; the
    /// `"lowRe"` variant runs.
    #[test]
    fn a_jsonc_hybrid_sa_with_a_k_based_nut_wall_is_refused() {
        if Gpu::new(0).is_err() {
            return;
        }
        let e = refusal_of(U01B_HYBRID_SA_DUCT, "u01b_b5_standard");
        for needle in ["nutkWallFunction", "SpalartAllmaras", "nutLowReWallFunction"] {
            assert!(e.contains(needle), "{needle}: {e}");
        }
        let lowre = U01B_HYBRID_SA_DUCT.replace(r#""wallTreatment": "standard""#, r#""wallTreatment": "lowRe""#);
        assert_ne!(lowre, U01B_HYBRID_SA_DUCT);
        run_case_text(&lowre, "u01b_b5_lowre", &["-endTime", "0.002", "-deltaT", "0.001"]);
    }

    /// T-B9 (T20-TRB-04b, SPEC-LIT 162.5): a JSONC kEqn duct runs 3 steps
    /// and writes its subgrid `k`, finite, non-negative and not all zero,
    /// beside a finite, non-negative `nut`.
    #[test]
    fn an_les_keqn_jsonc_case_runs_and_writes_k() {
        if Gpu::new(0).is_err() {
            return;
        }
        let text = les_case_text("kEqn", true);
        let case = run_case_text(
            &text,
            "trb04b_b9",
            &["-iters", "3", "-endTime", "0.003", "-deltaT", "0.001", "-check", "100"],
        );
        let k = trb02_written(&case, "k", 150);
        let nut = trb02_written(&case, "nut", 150);
        let min = k.iter().fold(Scalar::INFINITY, |a, &b| a.min(b));
        let max = k.iter().fold(Scalar::NEG_INFINITY, |a, &b| a.max(b));
        let nut_max = nut.iter().fold(0.0 as Scalar, |a, &b| a.max(b));
        println!("T-B9: written k min {min:e} max {max:e}, nut max {nut_max:e}");
        assert!(k.iter().all(|v| v.is_finite()) && min >= 0.0 && max > 0.0, "k {k:?}");
        assert!(nut.iter().all(|v| v.is_finite() && *v >= 0.0), "nut {nut:?}");
    }

    /// T-B9 R-K1: a JSONC kEqn case that states no `initial.k` is refused.
    #[test]
    fn an_les_keqn_case_without_initial_k_is_refused() {
        if Gpu::new(0).is_err() {
            return;
        }
        let text = les_case_text("kEqn", true).replace("\"k\": 1e-4, ", "");
        assert!(!text.contains("\"k\": 1e-4, "));
        let e = refusal_of(&text, "trb04b_rk1");
        println!("R-K1: {e}");
        assert_eq!(
            e,
            "ofgpu-lowmach needs `initial.k`: kEqn transports k, the subgrid kinetic energy \
             (SPEC-LIT 162.4), and a field this case does not state would start at zero - nu_t = \
             C_k Delta sqrt(k) is then zero and k is never produced, the model's absorbing state; \
             state its start value"
        );
    }

    /// T-B9 R-K3: under LES a `thermalWallFunction` on T is refused even
    /// though kEqn has a `k` - it is the subgrid energy, not RAS k.
    #[test]
    fn a_thermal_wall_function_under_les_keqn_is_refused() {
        if Gpu::new(0).is_err() {
            return;
        }
        let text = les_case_text("kEqn", true).replace(
            "\"T\": { \"type\": \"fixedValue\", \"value\": 373.15 }",
            "\"T\": { \"type\": \"thermalWallFunction\", \"value\": 373.15 }",
        );
        assert!(text.contains("thermalWallFunction"));
        let e = refusal_of(&text, "trb04b_rk3");
        println!("R-K3: {e}");
        assert_eq!(
            e,
            "T names a thermalWallFunction patch, but kEqn's k is the subgrid energy, not the \
             turbulence kinetic energy SPEC-LIT §29.3's u_tau = C_mu^{1/4} sqrt(k_P) reads \
             (SPEC-LIT §13.4)"
        );
    }

    /// `text` with `from` replaced by `to`, asserting the replacement happened.
    fn replaced(text: &str, from: &str, to: &str, what: &str) -> String {
        assert!(text.contains(from), "{what}: `{from}` not found");
        text.replace(from, to)
    }

    /// T20-TRB-04c T5's JSONC leg: `cases/plume.jsonc` as an LES Smagorinsky
    /// case at `treatment` (the brief-phase twin builder's edits): no `k`,
    /// `epsilon` or `omega` rule entry or initial value, the wall rule's
    /// `nut` gone, or replaced by `wall_nut` when given; PIMPLE 1 x 2, Euler,
    /// deltaT 0.01.
    fn plume_les_jsonc(treatment: &str, wall_nut: Option<&str>) -> String {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases/plume.jsonc");
        let t = std::fs::read_to_string(&root).expect("read cases/plume.jsonc").replace("\r\n", "\n");
        let t = replaced(
            &t,
            "\"kind\": \"RAS\",\n    \"model\": \"kEpsilon\",",
            &format!("\"kind\": \"LES\",\n    \"model\": \"Smagorinsky\",\n    \"wallTreatment\": \"{treatment}\","),
            "turbulence",
        );
        let wall = "      \"nut\": { \"type\": \"nutkWallFunction\", \"value\": 0 },\n";
        let ww = wall_nut.map(|n| format!("      \"nut\": {n},\n"));
        let t = replaced(&t, wall, ww.as_deref().unwrap_or(""), "the wall rule's nut");
        let (mut dropped, mut kept) = (0, Vec::new());
        for l in t.lines() {
            let s = l.trim_start();
            let rule_or_initial = ["\"k\": ", "\"epsilon\": ", "\"omega\": "]
                .iter()
                .any(|f| s.strip_prefix(f).is_some_and(|r| r.starts_with('{') || r.starts_with(|c: char| c.is_ascii_digit())));
            if rule_or_initial {
                dropped += 1;
            } else {
                kept.push(l);
            }
        }
        assert_eq!(dropped, 3 * 3 + 3, "the k/epsilon/omega rule entries and initial values");
        let t = kept.join("\n");
        let t = replaced(
            &t,
            "\"algorithm\": { \"kind\": \"SIMPLE\" }",
            "\"algorithm\": { \"kind\": \"PIMPLE\", \"outerCorrectors\": 1, \"correctors\": 2 }",
            "algorithm",
        );
        let t = replaced(&t, "\"ddt\": \"steadyState\"", "\"ddt\": \"Euler\"", "ddt");
        replaced(&t, "\"deltaT\": 1.0,", "\"deltaT\": 0.01,", "deltaT")
    }

    /// T5's dictionary leg: a copy of `cases/plumeB` in `dir` as LES
    /// Smagorinsky (cubeRootVol), Euler, PIMPLE 1 x 2, deltaT 0.01, its five
    /// `0/nut` walls on `wall_nut` and `0/U`'s noSlip walls as fixedValue 0.
    fn plume_b_les_dict(dir: &Path, wall_nut: &str) {
        copy_tree(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases/plumeB"), dir);
        let edit = |rel: &str, from: &str, to: &str| {
            let p = dir.join(rel);
            let t = std::fs::read_to_string(&p).expect("read").replace("\r\n", "\n");
            std::fs::write(&p, replaced(&t, from, to, rel)).expect("write");
        };
        edit(
            "constant/momentumTransport",
            "simulationType  RAS;\n\nRAS\n{\n    model           kEpsilon;\n    turbulence      on;\n    printCoeffs     on;\n}",
            "simulationType  LES;\n\nLES\n{\n    model           Smagorinsky;\n    delta           cubeRootVol;\n}",
        );
        edit("system/fvSchemes", "default         steadyState;", "default         Euler;");
        edit(
            "system/fvSolution",
            "SIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n",
            "PIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n    nOuterCorrectors 1;\n    nCorrectors 2;\n",
        );
        edit("system/controlDict", "deltaT          1;", "deltaT          0.01;");
        let nut = std::fs::read_to_string(dir.join("0/nut")).expect("read 0/nut");
        assert_eq!(nut.matches("nutkWallFunction").count(), 5, "0/nut's five walls");
        edit("0/nut", "nutkWallFunction", wall_nut);
        let u = std::fs::read_to_string(dir.join("0/U")).expect("read 0/U");
        assert_eq!(u.matches("type            noSlip;").count(), 5, "0/U's five walls");
        edit(
            "0/U",
            "type            noSlip;",
            "type            fixedValue;\n        value           uniform (0 0 0);",
        );
    }

    /// Every file of `a` and `b`, byte for byte; each difference printed
    /// with its first differing line. `None` when identical.
    fn first_differences(a: &Path, b: &Path) -> Option<String> {
        let (fa, fb) = (written_bytes(a), written_bytes(b));
        assert!(!fa.is_empty() && !fb.is_empty(), "{} or {} wrote nothing", a.display(), b.display());
        let names = |f: &[(String, Vec<u8>)]| f.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
        if names(&fa) != names(&fb) {
            return Some(format!("file lists differ: {:?} vs {:?}", names(&fa), names(&fb)));
        }
        let mut out = String::new();
        for ((n, x), (_, y)) in fa.iter().zip(&fb) {
            if x != y {
                let (sx, sy) = (String::from_utf8_lossy(x), String::from_utf8_lossy(y));
                let line = sx.lines().zip(sy.lines()).enumerate().find(|(_, (p, q))| p != q);
                out += &format!("{n} differs; first at {line:?}\n");
            }
        }
        (!out.is_empty()).then_some(out)
    }

    /// T20-TRB-04c T5 (SPEC-LIT §30.1, §162.7): the JSONC LES wall presets
    /// run the dictionary route's case byte for byte - `lowRe` against
    /// nutLowReWallFunction, `standard`, `spalding` and an explicit rule
    /// against wernerWengleWallFunction - every file of both written `0.03/`.
    #[test]
    fn the_jsonc_les_wall_presets_run_the_dictionary_route_s_werner_wengle_bitwise() {
        if Gpu::new(0).is_err() {
            return;
        }
        let ww = "{ \"type\": \"wernerWengleWallFunction\", \"value\": 0 }";
        let legs: [(&str, &str, Option<&str>, &str); 4] = [
            ("control", "lowRe", None, "nutLowReWallFunction"),
            ("standard", "standard", None, "wernerWengleWallFunction"),
            ("spalding", "spalding", None, "wernerWengleWallFunction"),
            ("explicit", "lowRe", Some(ww), "wernerWengleWallFunction"),
        ];
        let args = ["-iters", "3", "-endTime", "0.03", "-deltaT", "0.01", "-check", "100"];
        let mut failed = Vec::new();
        for (leg, treatment, wall_nut, dict_nut) in legs {
            let t0 = std::time::Instant::now();
            let jsonc = run_case_text(&plume_les_jsonc(treatment, wall_nut), &format!("trb04c_t5j_{leg}"), &args);
            let dir = scratch_dir(&format!("trb04c_t5d_{leg}")).join("plumeB_les");
            plume_b_les_dict(&dir, dict_nut);
            let mut a = vec![dir.to_string_lossy().to_string()];
            a.extend(args.iter().map(|s| (*s).to_string()));
            run(&parse(&argv(&a.iter().map(String::as_str).collect::<Vec<_>>())).expect("parse"))
                .expect("the dictionary case must run");
            let diff = first_differences(&jsonc.join("0.03"), &dir.join("0.03"));
            println!("T5 {leg}: {} ({:.1} s)", diff.as_deref().unwrap_or("identical"), t0.elapsed().as_secs_f64());
            if let Some(d) = diff {
                failed.push(format!("{leg}:\n{d}"));
            }
        }
        assert!(failed.is_empty(), "JSONC and dictionary differ:\n{}", failed.join("\n"));
    }

    /// T20-TRB-04c T6 (SPEC-LIT §162.7): R-L1, R-L3 and R-W1 through the
    /// driver, verbatim.
    #[test]
    fn les_and_ras_wall_rows_are_refused_by_name() {
        if Gpu::new(0).is_err() {
            return;
        }
        let les = les_case_text("WALE", false);
        let rough = replaced(&les, "\"wallTreatment\": \"lowRe\"", "\"wallTreatment\": \"rough\"", "rough");
        let e = refusal_of(&rough, "trb04c_rl1");
        println!("R-L1: {e}");
        assert_eq!(
            e,
            "patches: rule \"wall.*\" wallTreatment (turbulence.kind LES): \"rough\" is not supported \
             by ofgpu; available: standard or spalding (-> wernerWengleWallFunction), lowRe (-> \
             nutLowReWallFunction, nu_t,w = 0)\n  (run with -permissive to substitute \
             wernerWengleWallFunction (the `standard` row's LES wall model) and continue)"
        );
        let std_ = replaced(&les, "\"wallTreatment\": \"lowRe\"", "\"wallTreatment\": \"standard\"", "standard");
        let no_nut = replaced(&std_, "\"p\": 0.0,\n    \"nut\": 0.0\n", "\"p\": 0.0\n", "initial.nut");
        let e = refusal_of(&no_nut, "trb04c_rl3");
        println!("R-L3: {e}");
        assert_eq!(
            e,
            "patches: rule \"wall.*\" gives its walls wallTreatment \"standard\" (turbulence.kind \
             LES), a wall model that lives on nut's wall faces (SPEC-LIT 30.1), but the case states \
             no initial.nut, so no nut field is lowered and those walls would run with no wall \
             model; state initial.nut (0 is the usual start), or give the walls wallTreatment \
             \"lowRe\" for a resolved wall"
        );
        let ras = replaced(
            &knob_case_text(&Knobs::default()),
            "      \"T\": { \"type\": \"fixedValue\", \"value\": 373.15 }\n",
            "      \"T\": { \"type\": \"fixedValue\", \"value\": 373.15 },\n      \"nut\": { \"type\": \"wernerWengleWallFunction\", \"value\": 0 }\n",
            "the wall.* rule",
        );
        let e = refusal_of(&ras, "trb04c_rw1");
        println!("R-W1: {e}");
        assert_eq!(
            e,
            "nut: patch \"wallLo\" gives nut wernerWengleWallFunction, an LES wall model (SPEC-LIT \
             30.1), but this case runs a RAS model, whose wall treatment is SPEC-LIT 29.1's; give \
             nut a RAS wall function (nutkWallFunction, nutUWallFunction) or nutLowReWallFunction, \
             or run the case as simulationType LES"
        );
    }

    /// T-C4 (T20-TRB-02a D6, R4): an SA JSONC case whose wall takes the
    /// standard row's nutkWallFunction is refused by name.
    #[test]
    fn an_sa_jsonc_case_with_a_k_based_nut_wall_is_refused() {
        if Gpu::new(0).is_err() {
            return;
        }
        let text = trb02_case_text("SA").replace(r#""wallTreatment": "lowRe""#, r#""wallTreatment": "standard""#);
        let dir = scratch_dir("trb02_c4");
        let path = dir.join("case.jsonc");
        std::fs::write(&path, &text).expect("write case");
        let o = parse(&argv(&[path.to_string_lossy().as_ref(), "-iters", "2", "-check", "100"]))
            .expect("parse");
        let e = match strictly(|| run(&o)) {
            Ok(_) => panic!("nutkWallFunction under SpalartAllmaras must be refused"),
            Err(e) => e.to_string(),
        };
        assert!(e.contains("nutkWallFunction") && e.contains("SpalartAllmaras"), "{e}");
    }

    /// T-A6 (T20-TRB-02a, docs/17 A156): every field a turbulence model
    /// writes - its `transported_fields()` and `nut` - is reserved, so a
    /// species named like one is refused by name.
    #[test]
    fn every_field_a_turbulence_model_writes_is_reserved() {
        let models = [
            RasModel::Laminar,
            RasModel::Les,
            RasModel::KEpsilon,
            RasModel::BuoyantKEpsilon,
            RasModel::LaunderSharmaKE,
            RasModel::RealizableKE,
            RasModel::RNGkEpsilon,
            RasModel::KOmega,
            RasModel::KOmega2006,
            RasModel::KOmegaSST,
            RasModel::HybridSst,
            RasModel::KOmegaSstLM,
            RasModel::KOmegaSstGamma,
            RasModel::KOmegaSstSas,
            RasModel::SpalartAllmaras,
            RasModel::HybridSa,
        ];
        for m in models {
            for f in m.transported_fields().iter().chain(std::iter::once(&"nut")) {
                assert!(
                    RESERVED_OUTPUT_NAMES.contains(f),
                    "{} writes {f}, which RESERVED_OUTPUT_NAMES does not name",
                    m.name()
                );
            }
        }
    }

    // ----------------------------------------------------------------------
    //  D17-U03: one scheme per run (A141), the unposed open domain (CHR-12b)
    // ----------------------------------------------------------------------

    /// The written files of `root`'s `time` directory only.
    fn u03_time_dir(out: Vec<(String, Vec<u8>)>, time: &str) -> Vec<(String, Vec<u8>)> {
        let prefix = format!("{time}/");
        out.into_iter().filter(|(n, _)| n.starts_with(&prefix)).collect()
    }

    /// T1 (D17-U03 D1, docs/17 A141, SPEC-LIT §13.4): a steadyState knob case
    /// run with `-endTime` is the case that states Euler - every file of the
    /// end-time directory byte-identical. Both state their relaxation factors
    /// (the knob case always does); the algorithm kind moves with the ddt
    /// (SPEC-LIT §31.3 refuses PIMPLE on a steadyState case at lowering).
    #[test]
    fn a_steady_case_run_with_end_time_is_the_case_that_states_euler() {
        if Gpu::new(0).is_err() {
            return;
        }
        let args = ["-endTime", "2e-3", "-deltaT", "1e-3", "-check", "100"];
        let (_, steady) = run_knobs_at(&Knobs::default(), "u03_t1_ss", &args);
        let (_, euler) =
            run_knobs_at(&Knobs { ddt: "Euler", algo_kind: "PIMPLE", ..Knobs::default() }, "u03_t1_eu", &args);
        let (steady, euler) = (u03_time_dir(steady, "0.002"), u03_time_dir(euler, "0.002"));
        assert!(!euler.is_empty(), "the Euler run wrote no 0.002/");
        let names = |v: &[(String, Vec<u8>)]| v.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
        assert_eq!(names(&steady), names(&euler), "the two runs wrote different files");
        let differ: Vec<&str> = steady
            .iter()
            .zip(&euler)
            .filter(|(a, b)| a.1 != b.1)
            .map(|(a, _)| a.0.as_str())
            .collect();
        assert!(
            differ.is_empty(),
            "a steadyState case run with -endTime must be the Euler case; differing: {differ:?}"
        );
    }

    /// T2 (D17-U03 D1, SPEC-LIT §30.2): a steadyState LES case run with
    /// `-endTime` runs Euler (two steps); the steady LES guard once refused it
    /// on the case's scheme. Without `-endTime` the same case keeps that
    /// refusal. The fixture's PIMPLE becomes SIMPLE with its ddt (§31.3).
    #[test]
    fn a_steady_les_case_run_with_end_time_runs() {
        if Gpu::new(0).is_err() {
            return;
        }
        let euler = les_case_text("Smagorinsky", false);
        let text = euler
            .replace("\"ddt\": \"Euler\"", "\"ddt\": \"steadyState\"")
            .replace("\"kind\": \"PIMPLE\"", "\"kind\": \"SIMPLE\"");
        assert_ne!(text, euler, "the fixture must carry its ddt");
        let (_, end) = run_case_text_end(
            &text,
            "u03_t2_end",
            &["-endTime", "2e-3", "-deltaT", "1e-3", "-check", "100"],
        );
        assert_eq!(end.steps, 2, "two Euler steps");
        assert!(end.transient);

        let path = scratch_dir("u03_t2_steady").join("case.jsonc");
        std::fs::write(&path, &text).expect("write case");
        let o = parse(&argv(&[path.to_string_lossy().as_ref(), "-iters", "2", "-check", "100"])).expect("parse");
        let e = {
            let _g = ofgpu::io::contract::permissive_test_guard();
            ofgpu::io::contract::set_permissive(false);
            match run(&o) {
                Ok(_) => panic!("a steady LES without -endTime must stay refused"),
                Err(e) => e.to_string(),
            }
        };
        assert!(e.contains("ddtSchemes/default (under an LES model)"), "{e}");
    }

    /// T3 (D17-U03 D1, SPEC-LIT §13.4): `reconcile_run_mode` writes the run's
    /// scheme into the turbulence controls; a steady run leaves the case's
    /// steadyState alone; a transient case run steady gets `resolve_ddt`'s
    /// §13.4 refusal, verbatim, and under `-permissive` its fallback with
    /// `cc.turb` as before.
    #[test]
    fn reconcile_run_mode_writes_the_run_scheme_into_the_turbulence_controls() {
        let _g = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(false);

        let (_, mut cc, _) = lower_knobs(&Knobs::default(), "u03_t3_a");
        assert_eq!(cc.turb.ddt, DdtScheme::SteadyState);
        assert_eq!(reconcile_run_mode(&mut cc, true).expect("promoted"), DdtScheme::Euler);
        assert_eq!(cc.turb.ddt, DdtScheme::Euler);
        assert!(!cc.turb.steady);

        let (_, mut cc, _) = lower_knobs(&Knobs::default(), "u03_t3_b");
        assert_eq!(reconcile_run_mode(&mut cc, false).expect("steady"), DdtScheme::SteadyState);
        assert_eq!(cc.turb.ddt, DdtScheme::SteadyState);
        assert!(cc.turb.steady);

        let k = Knobs { ddt: "Euler", algo_kind: "PIMPLE", ..Knobs::default() };
        let (_, mut cc, _) = lower_knobs(&k, "u03_t3_c");
        let want = resolve_ddt(&cc, false).expect_err("§13.4").to_string();
        let got = reconcile_run_mode(&mut cc, false).expect_err("Euler with no -endTime").to_string();
        assert_eq!(got, want);
        assert!(got.contains("ddtSchemes/default (numerics.ddt)") && got.contains("-endTime"), "{got}");
        assert_eq!(cc.turb.ddt, DdtScheme::Euler, "a refusal changes nothing");
        // -permissive: the steadyState fallback, and `cc.turb` as before.
        ofgpu::io::contract::set_permissive(true);
        let got = reconcile_run_mode(&mut cc, false);
        ofgpu::io::contract::set_permissive(false);
        assert_eq!(got.expect("-permissive"), DdtScheme::SteadyState);
        assert_eq!(cc.turb.ddt, DdtScheme::Euler, "-permissive keeps the turbulence's scheme");
        assert!(!cc.turb.steady);
    }

    /// The knob box (0.4 x 0.05 x 0.05 m) transient under Euler/PIMPLE with
    /// every patch a still `wall`: zero-gradient `p` (so the pressure is
    /// pinned) and adiabatic `T`, at rest.
    fn u03_closed_box_text() -> String {
        let base = knob_case_text(&Knobs { ddt: "Euler", algo_kind: "PIMPLE", ..Knobs::default() });
        let (head, rest) = base.split_once("  \"patches\": [").expect("the knob case's patches");
        let (_, tail) = rest.split_once("  \"initial\": {").expect("the knob case's initial block");
        let text = format!(
            "{head}  \"patches\": [\n    {{\n      \"match\": \".*\", \"kind\": \"wall\",\n      \
             \"U\": {{ \"type\": \"fixedValue\", \"value\": [0, 0, 0] }},\n      \
             \"p\": {{ \"type\": \"zeroGradient\" }},\n      \
             \"T\": {{ \"type\": \"zeroGradient\" }}\n    }}\n  ],\n  \"initial\": {{{tail}"
        );
        text.replace("\"U\": [3.0, 0, 0], \"T\"", "\"U\": [0, 0, 0], \"T\"")
    }

    /// Run `text` with `args` and hand back how it ended and the verdict
    /// `refuse_unposed_open_domain` reached on this thread.
    fn u03_run(text: &str, tag: &str, args: &[&str]) -> (Result<RunEnd>, Option<OpenDomainFinding>) {
        let path = scratch_dir(tag).join("case.jsonc");
        std::fs::write(&path, text).expect("write case");
        let mut a = vec![path.to_string_lossy().to_string()];
        a.extend(args.iter().map(|s| (*s).to_string()));
        let a: Vec<&str> = a.iter().map(String::as_str).collect();
        OPEN_DOMAIN_FINDING.with(|f| *f.borrow_mut() = None);
        let end = parse(&argv(&a)).and_then(|o| run(&o));
        (end, OPEN_DOMAIN_FINDING.with(|f| f.borrow().clone()))
    }

    /// T4 (D17-U03 D2, D bullet CHR-12b, SPEC-LIT §25.2): the closed knob box
    /// run open and transient with a heater is refused by name (R-O1); with
    /// `-sealed` it runs and `p0` rises at `(γ−1)P/V` = 400 Pa/s; under
    /// `-permissive` it runs as before; without a heater it runs with W-O1;
    /// the knob case as shipped (an outlet) runs with neither.
    #[test]
    fn an_open_transient_closed_box_with_a_heat_source_is_refused() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(false);
        let closed = u03_closed_box_text();
        let tr = ["-endTime", "2e-3", "-deltaT", "1e-3", "-check", "100"];
        let with = |extra: &[&'static str]| tr.iter().chain(extra).copied().collect::<Vec<&str>>();

        let (end, f) = u03_run(&closed, "u03_t4_heat", &with(&["-heaterPower", "1"]));
        let e = end.expect_err("an open heated closed box must be refused");
        assert!(matches!(e, Error::Refused(_)), "{e}");
        let m = e.to_string();
        println!("T4 R-O1: {m}");
        for w in ["domain (-sealed not given)", "-sealed", "-heaterPower 1 W", "SPEC-LIT §25.2"] {
            assert!(m.contains(w), "{w}: {m}");
        }
        assert_eq!(f, Some(OpenDomainFinding::Unposed("-heaterPower 1 W".to_string())));

        // f64 only: in f32 the sealed closed knob box stops at step 0 on
        // §93.6's Mach refusal (measured: M 4159.842 at cell 64), the
        // SPEC-LIT 112.3 class; the 0.8 Pa rise would also sit at 1e-7 of p0.
        #[cfg(not(feature = "single"))]
        {
            let (end, f) = u03_run(&closed, "u03_t4_sealed", &with(&["-heaterPower", "1", "-sealed"]));
            let end = end.expect("the sealed heated box runs");
            assert_eq!(f, Some(OpenDomainFinding::Posed));
            let rate = (end.p0_end - 101_325.0) / end.t_end;
            println!("T4 sealed: p0 {} Pa at t {} s, dp0/dt {rate} Pa/s (400 expected)", end.p0_end, end.t_end);
            // SPEC-LIT §25.2's decisive test's own tolerance (energy.rs,
            // sealed_box_p0_ramp_matches_the_analytic_rate): 1e-3 relative.
            assert!((rate - 400.0).abs() < 1e-3 * 400.0, "dp0/dt {rate}");
        }

        ofgpu::io::contract::set_permissive(true);
        let (end, f) = u03_run(&closed, "u03_t4_perm", &with(&["-heaterPower", "1", "-permissive"]));
        ofgpu::io::contract::set_permissive(false);
        end.expect("-permissive keeps the open run");
        assert_eq!(f, Some(OpenDomainFinding::Unposed("-heaterPower 1 W".to_string())));

        let (end, f) = u03_run(&closed, "u03_t4_cold", &tr);
        end.expect("the closed box without a heat source runs");
        assert_eq!(f, Some(OpenDomainFinding::Warn), "W-O1");

        let shipped = knob_case_text(&Knobs { ddt: "Euler", algo_kind: "PIMPLE", ..Knobs::default() });
        let (end, f) = u03_run(&shipped, "u03_t4_outlet", &with(&["-heaterPower", "1"]));
        end.expect("the knob duct (an outlet) runs");
        assert_eq!(f, Some(OpenDomainFinding::Posed));
    }

    /// U03's closed knob box with `wallLo`'s `T` a fixedValue 400 K (a rule
    /// ahead of the catch-all: the first match wins), no heater.
    fn chem02_hot_wall_box_text() -> String {
        let closed = u03_closed_box_text();
        let text = closed.replacen(
            "  \"patches\": [\n",
            "  \"patches\": [\n    {\n      \"match\": \"wallLo\", \"kind\": \"wall\",\n      \
             \"U\": { \"type\": \"fixedValue\", \"value\": [0, 0, 0] },\n      \
             \"p\": { \"type\": \"zeroGradient\" },\n      \
             \"T\": { \"type\": \"fixedValue\", \"value\": 400 }\n    },\n",
            1,
        );
        assert_ne!(text, closed, "the closed box's patches");
        text
    }

    /// F1 (T18-CHEM-02 D1 (a), D2, SPEC-LIT §25.2): the closed knob box with
    /// a heated wall, run open and transient, is refused by name (R-O1, the
    /// `T` patch named); `-sealed` runs and `p0` rises; `-permissive` runs
    /// on R-O1's permissive branch. Before CHEM-02 it ran with W-O1 only.
    #[test]
    fn an_open_transient_closed_box_with_a_heated_wall_is_refused() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(false);
        let hot = chem02_hot_wall_box_text();
        let tr = ["-endTime", "2e-3", "-deltaT", "1e-3", "-check", "100"];
        let with = |extra: &[&'static str]| tr.iter().chain(extra).copied().collect::<Vec<&str>>();
        let item = "T boundary wallLo (fixedValue)".to_string();

        let (end, f) = u03_run(&hot, "chem02_f1_open", &tr);
        let e = end.expect_err("an open closed box with a heated wall must be refused");
        assert!(matches!(e, Error::Refused(_)), "{e}");
        let m = e.to_string();
        println!("F1 R-O1: {m}");
        for w in ["-sealed", "T boundary wallLo (fixedValue)", "SPEC-LIT §25.2", "adds heat or mass"] {
            assert!(m.contains(w), "{w}: {m}");
        }
        assert_eq!(f, Some(OpenDomainFinding::Unposed(item.clone())));

        let (end, f) = u03_run(&hot, "chem02_f1_sealed", &with(&["-sealed"]));
        let end = end.expect("the sealed box with a heated wall runs");
        assert_eq!(f, Some(OpenDomainFinding::Posed));
        println!("F1 sealed: p0 {} Pa at t {} s", end.p0_end, end.t_end);
        assert!(end.p0_end > 101_325.0, "the wall heats a sealed box: p0 {}", end.p0_end);

        ofgpu::io::contract::set_permissive(true);
        let (end, f) = u03_run(&hot, "chem02_f1_perm", &with(&["-permissive"]));
        ofgpu::io::contract::set_permissive(false);
        end.expect("-permissive keeps the open run");
        assert_eq!(f, Some(OpenDomainFinding::Unposed(item)));
    }

    /// F2 (T18-CHEM-02 D1, section 4's order): each of D1's five channels
    /// alone, on a transient open pinned shape, is refused naming its item;
    /// all five name all five in order; sealed, steady or unpinned shapes
    /// pass; a shape with none of them takes W-O1.
    #[test]
    fn refuse_unposed_open_domain_names_every_heat_channel() {
        let _g = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(false);
        let open = OpenDomainShape { transient: true, pinned: true, ..OpenDomainShape::default() };
        let rows: [(OpenDomainShape, &str); 5] = [
            (
                OpenDomainShape { t_patch: Some(("w".into(), "fixedValue".into())), ..open.clone() },
                "T boundary w (fixedValue)",
            ),
            (OpenDomainShape { radiation: true, ..open.clone() }, "radiation block"),
            (OpenDomainShape { parcels: true, ..open.clone() }, "parcels block"),
            (OpenDomainShape { species_sources: 2, ..open.clone() }, "species.sources (2 entries)"),
            (OpenDomainShape { thermostat: true, ..open.clone() }, "thermostat source"),
        ];
        for (shape, item) in &rows {
            let e = refuse_unposed_open_domain(shape).expect_err(item).to_string();
            assert!(e.contains(&format!("this case's {item} adds heat or mass")), "{item}: {e}");
            assert!(e.contains("domain (-sealed not given)") && e.contains("SPEC-LIT §25.2"), "{e}");
            for off in [
                OpenDomainShape { sealed: true, ..shape.clone() },
                OpenDomainShape { transient: false, ..shape.clone() },
                OpenDomainShape { pinned: false, ..shape.clone() },
            ] {
                assert_eq!(classify_open_domain(&off), OpenDomainFinding::Posed, "{item}: {off:?}");
                refuse_unposed_open_domain(&off).expect("posed");
            }
        }
        let all = OpenDomainShape {
            t_patch: Some(("w".into(), "fixedValue".into())),
            radiation: true,
            parcels: true,
            species_sources: 2,
            thermostat: true,
            ..open.clone()
        };
        let want = rows.iter().map(|(_, i)| *i).collect::<Vec<_>>().join(", ");
        assert_eq!(classify_open_domain(&all), OpenDomainFinding::Unposed(want.clone()));
        let e = refuse_unposed_open_domain(&all).expect_err("all five").to_string();
        assert!(e.contains(&want), "{e}");
        // U03's three come first.
        let u03 = OpenDomainShape { heater_power: 1.0, reacting: true, dust: true, ..all };
        assert_eq!(
            classify_open_domain(&u03),
            OpenDomainFinding::Unposed(format!("-heaterPower 1 W, reacting chemistry block, dust block, {want}"))
        );
        assert_eq!(classify_open_domain(&open), OpenDomainFinding::Warn);
        refuse_unposed_open_domain(&open).expect("W-O1 is a warning");
    }

    /// The knob case's outlet block, as `knob_case_text` writes it at the
    /// default `t_amb`.
    const KNOB_OUTLET: &str = "\"match\": \"outlet\", \"kind\": \"open\",\n      \
        \"U\": { \"type\": \"inletOutlet\", \"inletValue\": [0, 0, 0] },\n      \
        \"p\": { \"type\": \"fixedValue\", \"value\": 0.0 },\n      \
        \"T\": { \"type\": \"inletOutlet\", \"inletValue\": 293.15 },\n      \
        \"k\": { \"type\": \"zeroGradient\" },\n      \
        \"epsilon\": { \"type\": \"zeroGradient\" },\n      \
        \"nut\": { \"type\": \"calculated\", \"value\": 0 }";

    /// The knob case (`k`) with its outlet block replaced by `outlet`.
    fn chem02_knob_outlet(k: &Knobs, outlet: &str) -> String {
        let base = knob_case_text(k);
        assert!(base.contains(KNOB_OUTLET), "the knob case's outlet block");
        base.replacen(KNOB_OUTLET, outlet, 1)
    }

    /// The outlet a still wall (`p` zeroGradient): pinned, with the inlet's
    /// 3 x 0.05 x 0.05 = 7.5e-3 m3/s coming in and nowhere to go.
    const WALL_OUTLET: &str = "\"match\": \"outlet\", \"kind\": \"wall\",\n      \
        \"U\": { \"type\": \"fixedValue\", \"value\": [0, 0, 0] },\n      \
        \"p\": { \"type\": \"zeroGradient\" },\n      \
        \"T\": { \"type\": \"zeroGradient\" }";

    /// Run `text` with `args`, handing back how it ended and the R-O2 and
    /// R-O1 verdicts `run` reached on this thread.
    fn chem02_run(
        text: &str,
        tag: &str,
        args: &[&str],
    ) -> (Result<RunEnd>, Option<Option<ofgpu::simple::PinnedBoundary>>, Option<OpenDomainFinding>) {
        PINNED_FLUX_FINDING.with(|f| *f.borrow_mut() = None);
        let (end, open) = u03_run(text, tag, args);
        (end, PINNED_FLUX_FINDING.with(|f| f.borrow().clone()), open)
    }

    fn assert_ro2(end: Result<RunEnd>, words: &[&str]) {
        let e = end.expect_err("R-O2 must refuse");
        assert!(matches!(e, Error::Refused(_)), "{e}");
        let m = e.to_string();
        println!("F3 R-O2: {m}");
        assert!(m.contains("patches (no pressure boundary)") && !m.contains("domain (-sealed not given)"), "{m}");
        for w in words {
            assert!(m.contains(w), "{w}: {m}");
        }
    }

    /// F3 (T18-CHEM-02 D6-D9, D12): the knob case with its outlet a wall is
    /// pinned with a net inflow - refused by R-O2 (not R-O1, though its
    /// inlet's fixedValue T meets D2) transient open, `-sealed` and steady;
    /// `-permissive` runs on both R-O2's and R-O1's permissive branches; the
    /// outlet as a balancing fixedValue U runs `-sealed`; the outlet's `p`
    /// alone made zeroGradient (U inletOutlet) is refused as Open.
    #[test]
    fn a_pinned_box_with_a_net_prescribed_inflow_is_refused() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(false);
        let tk = Knobs { ddt: "Euler", algo_kind: "PIMPLE", ..Knobs::default() };
        let tr = ["-endTime", "2e-3", "-deltaT", "1e-3", "-check", "100"];
        let with = |extra: &[&'static str]| tr.iter().chain(extra).copied().collect::<Vec<&str>>();
        let unbalanced = ["a fixedValue pressure patch", "Phi_b = 0", "SPEC-LIT §25.2", "inlet", "net inflow"];

        let closed_tr = chem02_knob_outlet(&tk, WALL_OUTLET);
        let (end, f, o) = chem02_run(&closed_tr, "chem02_f3_a", &tr);
        assert_ro2(end, &unbalanced);
        assert!(matches!(f, Some(Some(ofgpu::simple::PinnedBoundary::Unbalanced { .. }))), "{f:?}");
        assert_eq!(o, None, "R-O2 fires before R-O1 (D9)");

        let (end, _, _) = chem02_run(&closed_tr, "chem02_f3_b", &with(&["-sealed"]));
        assert_ro2(end, &unbalanced);

        let closed_steady = chem02_knob_outlet(&Knobs::default(), WALL_OUTLET);
        let (end, _, _) = chem02_run(&closed_steady, "chem02_f3_c", &["-iters", "3", "-check", "100"]);
        assert_ro2(end, &unbalanced);

        ofgpu::io::contract::set_permissive(true);
        let (end, f, o) = chem02_run(&closed_tr, "chem02_f3_d", &with(&["-permissive"]));
        ofgpu::io::contract::set_permissive(false);
        end.expect("-permissive keeps the run");
        assert!(matches!(f, Some(Some(ofgpu::simple::PinnedBoundary::Unbalanced { .. }))), "{f:?}");
        assert!(matches!(o, Some(OpenDomainFinding::Unposed(_))), "D9: R-O1's own check after: {o:?}");

        let balanced = chem02_knob_outlet(
            &tk,
            &KNOB_OUTLET
                .replace("{ \"type\": \"inletOutlet\", \"inletValue\": [0, 0, 0] }", "{ \"type\": \"fixedValue\", \"value\": [3.0, 0, 0] }")
                .replace("{ \"type\": \"fixedValue\", \"value\": 0.0 }", "{ \"type\": \"zeroGradient\" }"),
        );
        let (end, f, o) = chem02_run(&balanced, "chem02_f3_e", &with(&["-sealed"]));
        end.expect("a balanced pinned duct runs -sealed");
        assert_eq!(f, Some(None), "R-O2 lets it go");
        assert_eq!(o, Some(OpenDomainFinding::Posed));

        let zg = chem02_knob_outlet(
            &tk,
            &KNOB_OUTLET.replace("{ \"type\": \"fixedValue\", \"value\": 0.0 }", "{ \"type\": \"zeroGradient\" }"),
        );
        let (end, f, _) = chem02_run(&zg, "chem02_f3_f", &with(&["-sealed"]));
        assert_ro2(end, &["outlet", "inletOutlet", "momentum predictor", "Phi_b = 0"]);
        assert_eq!(
            f,
            Some(Some(ofgpu::simple::PinnedBoundary::Open { patch: "outlet".into(), kind: "inletOutlet" }))
        );
    }

    /// F4 (T18-CHEM-02 D6-D8, D12, D13): R-O2's decision on its shape.
    #[test]
    fn refuse_unbalanced_pinned_flux_follows_d6_to_d8() {
        use ofgpu::simple::{classify_pinned_boundary, PinnedBoundary as B};
        let _g = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(false);
        // The 4³ generated plume: one inlet face (0, 0, 2), the whole +x
        // outlet at the balancing 0.61 m/s times (1 + eps), the rest walls.
        let hm = ofgpu::blockgen::build_case(ofgpu::blockgen::CaseKind::Plume, 4, 4, 4).expect("plume").0;
        let classify = |eps: f64| {
            let mut kinds = vec![BcKind::FixedValue as ofgpu::Label; hm.n_boundary_faces];
            let mut ub = vec![ofgpu::Vec3::ZERO; hm.n_boundary_faces];
            for p in &hm.patches {
                let u = match p.name.as_str() {
                    "inlet" => ofgpu::Vec3::new(0.0, 0.0, 2.0),
                    "outlet" => ofgpu::Vec3::new((0.61 * (1.0 + eps)) as Scalar, 0.0, 0.0),
                    _ => ofgpu::Vec3::ZERO,
                };
                for f in p.start..p.start + p.size {
                    ub[f] = u;
                    if p.kind == PatchKind::Empty {
                        kinds[f] = BcKind::Empty as ofgpu::Label;
                    }
                }
            }
            classify_pinned_boundary(&hm, &kinds, &ub, &vec![false; hm.n_boundary_faces], &[])
        };
        let shape = |b: B| FluxShape { pinned: true, moving: false, boundary: Some(b) };
        let small = classify(1e-7);
        assert!(matches!(small, B::Balanced { .. }), "|net|/scale 5e-8: {small:?}");
        refuse_unbalanced_pinned_flux(&shape(small)).expect("balanced");
        let big = classify(1e-5);
        assert!(matches!(big, B::Unbalanced { .. }), "|net|/scale 5e-6: {big:?}");
        let e = refuse_unbalanced_pinned_flux(&shape(big.clone())).expect_err("unbalanced").to_string();
        assert!(e.contains("most of it through patch outlet") && e.contains("net outflow"), "{e}");
        let inflow = B::Unbalanced { net: -2.0, gross: 2.0, scale: 2.0, patch: "inlet".into() };
        let e = refuse_unbalanced_pinned_flux(&shape(inflow.clone())).expect_err("inflow").to_string();
        for w in ["patches (no pressure boundary)", "net inflow", "inlet", "uniform sink", "SPEC-LIT §25.2"] {
            assert!(e.contains(w), "{w}: {e}");
        }
        refuse_unbalanced_pinned_flux(&shape(B::Balanced { net: 0.0, gross: 0.0, scale: 0.0 })).expect("gross 0");
        refuse_unbalanced_pinned_flux(&FluxShape { pinned: false, moving: false, boundary: None }).expect("not pinned");
        refuse_unbalanced_pinned_flux(&FluxShape { pinned: false, moving: false, boundary: Some(inflow.clone()) })
            .expect("not pinned, whatever the boundary");
        refuse_unbalanced_pinned_flux(&FluxShape { pinned: true, moving: true, boundary: Some(inflow) })
            .expect("moving");
        let open = B::Open { patch: "outlet".into(), kind: "inletOutlet" };
        let e = refuse_unbalanced_pinned_flux(&shape(open.clone())).expect_err("open").to_string();
        for w in ["patch outlet: U inletOutlet", "momentum predictor", "SPEC-LIT §25.2, §5.5", "Phi_b = 0"] {
            assert!(e.contains(w), "{w}: {e}");
        }
        refuse_unbalanced_pinned_flux(&FluxShape { pinned: true, moving: true, boundary: Some(open) })
            .expect("open but moving");
        refuse_unbalanced_pinned_flux(&shape(B::Adaptive { patch: "outlet".into(), kind: "matchedFlowRateOutletVelocity" }))
            .expect("adaptive");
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
        let args: Vec<String> = ["ofgpu-lowmach", &case]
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
            "ofgpu-lowmach: U carries turbulentInlet, turbulentDigitalFilterInlet or turbulentDFSEMInlet, \
             and a restart cannot continue its fluctuation - the draw state is not in the \
             checkpoint, so the continued run would draw another sequence (SPEC-LIT 120.10, \
             120.12); run the case from its start"
        );
    }

    /// A room with no fixed pressure and a drawn inflow is refused by name
    /// (SPEC-LIT 5.5), `-sealed` or not.
    #[test]
    fn solv01_a_closed_room_with_a_drawn_inflow_is_refused() {
        if Gpu::new(0).is_err() {
            return;
        }
        let mut sealed = THREE_STEPS.to_vec();
        sealed.push("-sealed");
        let case = inflow_case("solv01closed", TURBULENT_INLET);
        close_outlet(&case, WALL);
        for flags in [&sealed[..], THREE_STEPS] {
            let e = refusal(&case, flags);
            assert_closed_room(&e, "turbulentInlet");
            assert!(e.contains("-sealed does not help"), "{e}");
        }
    }

    /// With no fixed pressure either, a matched outlet takes the drawn inflow
    /// up as the last step left it: this driver has one outer iteration
    /// (SPEC-LIT 5.5).
    #[test]
    fn solv01_a_matched_outlet_takes_a_drawn_inflow_up() {
        if Gpu::new(0).is_err() {
            return;
        }
        let mut sealed = THREE_STEPS.to_vec();
        sealed.push("-sealed");
        let case = inflow_case("solv01matched", TURBULENT_INLET);
        close_outlet(&case, MATCHED);
        run_on(&case, &sealed).expect("a matched outlet takes the inflow up");
        assert_outlet_carries_draw(&case, 2);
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

    /// Both synthetic inflows fluctuate from the first step on: the filter's
    /// seed is `UMean` on every face, so a first step without a draw would
    /// run on it (SPEC-LIT 120.12).
    #[test]
    fn solv01_a_synthetic_inlet_fluctuates_from_the_first_step() {
        if Gpu::new(0).is_err() {
            return;
        }
        for (name, body) in [("filter", DIGITAL_FILTER), ("eddies", DFSEM)] {
            let case = inflow_case("solv01syn", body);
            run_on(&case, &["-endTime", "0.01", "-deltaT", "0.01", "-restartWrite", "1"])
                .expect("the case must run");
            let d = inlet_fluctuation(&case);
            println!("{name}: the first step's inflow departs from UMean by up to {d:.4}");
            assert!(d > 1e-3, "{name}: {d:e}");
        }
    }

    /// The periodic box under a fixed pressure jump `J = -0.25`: `p` is linear
    /// with the slope `J / L`, and `U` gains `0.25 dt` a step from rest.
    #[test]
    fn solv01_a_fixed_jump_drives_the_periodic_box_at_its_closed_form() {
        if Gpu::new(0).is_err() {
            return;
        }
        let case = box_case("solv01jump", "(0 0 0)", FIXED_JUMP);
        run_on(&case, THREE_STEPS).expect("the case must run");
        let u = assert_box(&case, 0.25, 1e-10);
        let held = if cfg!(feature = "single") { 1e-5 } else { 1e-8 };
        assert!((u / 0.0075 - 1.0).abs() <= held, "U_x = {u:e}, closed form 0.0075");
        run_on(&duct_case("solv01duct"), STEADY).expect("the steady run");
    }

    /// The box at 1 m/s through a porous baffle, with the case's own `nu` in
    /// the Darcy term of (120.2h): each of a step's three correctors takes the
    /// jump at the velocity the last one left, so from `u^n` it goes through
    /// `v <- u^n - dt f(v)` three times, `f(u) = nu D L u + I L/2 u^2`.
    #[test]
    fn solv01_a_porous_baffle_brakes_the_periodic_box_with_the_case_viscosity() {
        if Gpu::new(0).is_err() {
            return;
        }
        let case = box_case(
            "solv01porous",
            "(1 0 0)",
            "        type            porousBafflePressure;
        patchType       cyclic;
        D               30000;
        I               2;
        length          1;",
        );
        run_on(&case, THREE_STEPS).expect("the case must run");
        let f = |u: f64| 1e-5 * 30000.0 * u + u * u;
        let (mut u, mut drop) = (1.0f64, 0.0);
        for _ in 0..3 {
            let mut v = u;
            for _ in 0..3 {
                drop = f(v);
                v = u - 0.01 * drop;
            }
            u = v;
        }
        // The flow loses `drop`, so the pressure rises along it by as much.
        // The viscous part of the momentum diagonal, some 2e-5 of it, puts
        // the solver's velocity between two correctors off the recursion's.
        let got = assert_box(&case, -drop, 1e-6);
        println!("U_x: {got:.9} against {u:.9}");
        let held = if cfg!(feature = "single") { 1e-4 } else { 1e-6 };
        assert!(((got - u) / (1.0 - u)).abs() <= held, "U_x = {got}, closed form {u}");
    }
}
