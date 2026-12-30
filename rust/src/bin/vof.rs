// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! `ofgpu-vof` - two-phase flow by volume of fluid, and the dam break.
//!
//! ```text
//! ofgpu-vof <caseDir> [options]
//!
//!   -endTime T        physical end time in seconds (default: controlDict)
//!   -deltaT dt        time step (default: controlDict deltaT)
//!   -maxCo C          adapt the step to hold the material Courant number at
//!                     C; 0 (the default) keeps deltaT fixed
//!   -maxDeltaT dt     ceiling on the adapted step
//!   -writeInterval W  write every W seconds of physical time
//!   -noWrite          do not write fields
//!   -surge            report the surge-front position against time in the
//!                     dimensionless variables of Martin & Moyce (1952)
//!   -a A              the column width those variables are scaled by; the
//!                     default is read from the initial alpha field
//!   -forceSplitDouble single build only: evaluate the VOF face
//!                     pressure/gravity force split in double precision, to
//!                     cut the small spurious velocity (about 1e-5 m/s) that
//!                     f32 round-off leaves at a large density jump such as
//!                     water/air; a little slower. Off by default; no effect
//!                     in the f64 build (SPEC-LIT 120.7)
//!   -tankHistory      write <caseDir>/tankHistory.csv, one row per step: the
//!                     tank's coordinates, g_eff, the liquid volume and its
//!                     centroid, the interface area (SPEC-LIT 20.14). A case
//!                     with a tank motion writes it without the flag
//!   -restartWrite N   write <caseDir>/restart.mcr every N steps: what a run
//!                     goes on from bit for bit, with T, phase change, a RAS
//!                     model and the adaptive step (SPEC-LIT 20.6), and not
//!                     with ddt backward
//!   -restartFrom FILE go on from one; the case runs the models it was
//!                     written with
//!   -permissive       SPEC-LIT 13.4's escape hatch
//! ```
//!
//! Written from:
//!   ofgpu `SPEC-LIT.md` §20 (the method), §22 (the dam break benchmark),
//!     §13.4 (what happens to a setting this solver does not have)
//!   C. W. Hirt, B. D. Nichols, *J. Comput. Phys.* 39 (1981) 201
//!   S. T. Zalesak, *J. Comput. Phys.* 31 (1979) 335
//!   J. U. Brackbill, D. B. Kothe, C. Zemach, *J. Comput. Phys.* 100 (1992) 335
//!   J. C. Martin, W. J. Moyce, *Phil. Trans. R. Soc. A* 244 (1952) 312 - the
//!     collapsing-column experiment this driver's `-surge` report is written to
//!     be compared against
//!   R. I. Issa, *J. Comput. Phys.* 62 (1986) 40 - PISO
//! No GPL-licensed source was consulted.
//!
//! # What `-surge` reports, and what it does not
//!
//! Martin & Moyce released a column of liquid of width `a` and height `n^2 a`
//! and photographed the position `z` of the surge front against time. The
//! natural dimensionless groups of that problem are
//!
//! ```text
//! Z = z/a          T = t sqrt(g/a)
//! ```
//!
//! and `-surge` prints exactly those, together with the raw `t` and `z` in
//! seconds and metres so a reader can rescale into whichever convention the
//! copy of the paper in front of them uses. **The paper's tabulated data is
//! not reproduced in this source.** It is in the tree as an answer key,
//! `reference/martin_moyce_1952/surge_front.csv` (Table 2, `n^2 = 2`, copied
//! as printed, SPEC-LIT §145.1), whose `T` carries the factor `n` this report
//! does not: `T_key = 2^(1/2) T` here (145.2). `ofgpu-validate`'s Gate 145-A
//! (SPEC-LIT §145.2, `src/bin/validate_gates/martin_moyce.rs`) runs this
//! sampler's dam break live and holds it against that key.
//!
//! What the code *also* asserts about the surge front is in
//! `ofgpu::vof`'s tests and in `ofgpu-validate`: the phase volume is conserved,
//! `alpha` stays in `[0, 1]`, and the front never outruns `2 sqrt(g h0)`, the
//! characteristic speed limit of the frictionless shallow-water dam break
//! (Ritter 1892) - which is an analytic bound and not somebody's output.
//!
//! # The front, as measured here
//!
//! The furthest `x` at which the depth-integrated liquid fraction along the
//! bottom row of cells still exceeds half a cell. Reading it off the bottom row
//! rather than from the whole field is what makes it the SURGE front - the
//! tongue running along the floor - rather than the outline of the collapsing
//! bulk.
//!
//! # A `p_rgh` with no fixedValue anywhere
//!
//! A tank whose `p_rgh` has no Dirichlet patch is pinned, and its pressure
//! equation then owns none of the boundary flux. When the velocity conditions
//! prescribe a net inflow or outflow (an inlet under a closed top, R-V2) or
//! leave a patch's flux to the momentum predictor (`U` `zeroGradient`,
//! `inletOutlet` or `pressureInletOutletVelocity` there, R-V1), the
//! difference is removed as a uniform source in every cell every step - the
//! phase fraction is pushed past 1 or the other phase is destroyed - and the
//! run used to finish silently. Both are refused by name at setup, before the
//! first step or any write, from `ofgpu::simple::pinned_boundary`'s verdict
//! (SPEC-LIT §5.5, §20.5); `-permissive` keeps today's run. A `p_rgh` that
//! carries a VOF-family rule (`phaseHydrostaticPressure`) is not checked: its
//! pinned state is re-decided from `alpha` every step.
//!
//! # A moving tank
//!
//! `constant/tankMotionDict`, or `vof.motion` in JSONC, moves the tank as a
//! rigid body (SPEC-LIT §20.14): six coordinates, each a sum of harmonics, or
//! a table. The run is solved in the frame fixed to the tank, so the mesh
//! stands still, a wall is `U = 0`, and the motion enters as the body force
//! [`Vof::set_motion`] takes before every step, at the time the step ends.
//!
//! # A JSONC case
//!
//! A `.jsonc`/`.json` path is read by `ofgpu::io::case_vof` (SPEC-LIT §20.12),
//! which builds the same properties, controls, models and start fields the
//! dictionary readers build; everything after those reads is one path. The
//! run writes under `<stem>_jsonc/` beside the file.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ofgpu::field_ops::{self, FieldKernels};
use ofgpu::field_setup::{
    harvest_scalar_field, harvest_vector_field, setup_scalar_field, setup_scalar_field_with,
    setup_vector_field_with, validate_wall_rows, BcInputs, NutRoughness, PrghInputs, WallFaces,
};
use ofgpu::io::case::{find_start_time, format_time_name, LinearSolverKind, PressureReference};
use ofgpu::io::case_json::{read_case_jsonc, LoweredCase};
use ofgpu::io::case_vof;
use ofgpu::io::dict::FoamDict;
use ofgpu::io::fields::{read_scalar_field, read_vector_field, RawScalarField};
use ofgpu::io::polymesh::{build_host_mesh, read_poly_mesh};
use ofgpu::models::{build_coupled, CoupledTurbulence};
use ofgpu::monitor::{Monitor, PressureForm, Program, Traction, View};
use ofgpu::restart::{self, FieldKind, RestartData, RestartField};
use ofgpu::tank_motion::{Pose, TankMotion, TankMotionSpec};
use ofgpu::timescheme::DdtScheme;
use ofgpu::turbulence::FlowState;
use ofgpu::vof::{phase_names, PhaseChangeModel, Vof, VofControls, VofProperties, VofRas, VofThermal};
use ofgpu::vof_gas_space::{self, GasState};
use ofgpu::vof_interface_gravity::InterfaceGravity;
use ofgpu::vof_interface_layer::{Dissipation, Energy, Renewal, SurfaceLayer};
use ofgpu::vof_thinc::{ThincControls, ThincGeometry};
use ofgpu::types::to_dvec3;
use ofgpu::progress::At;
use ofgpu::{Error, Gpu, GpuMesh, GpuScalarField, HostMesh, Result, Scalar, Vec3};

#[path = "common/mod.rs"]
mod common;

use common::progress::Progress;
use common::{
    build_writers, device_banner, find_restart_field, from_restart_scalars, from_restart_vectors,
    g, mean, next_arg, parse_output_formats, restart_scalar, restart_shell, restart_surface,
    restart_vector, sci, OutputFormat,
};

// ==========================================================================
//  Command line
// ==========================================================================

struct Options {
    case_dir: PathBuf,
    end_time: f64,
    delta_t: f64,
    max_co: f64,
    max_delta_t: f64,
    write_interval: f64,
    do_write: bool,
    surge: bool,
    /// Non-positive means "work it out from the initial condition".
    column_width: f64,
    /// `-output foam|vtu|nvdb|vdb|usda`, comma list.
    output: Vec<OutputFormat>,
    /// `-restartWrite N` - write a `.mcr` checkpoint every N STEPS.
    restart_write: Option<u64>,
    /// `-restartFrom FILE` - load state from a `.mcr` checkpoint instead of
    /// the case's own start-time directory, and skip straight past the
    /// zero-velocity flux initialisation that directory would otherwise get.
    restart_from: Option<PathBuf>,
    /// `-reportEvery N` - print the per-step residual line every N steps
    /// (always also on step 1 and the last step).
    report_every: u64,
    /// `-forceSplitDouble` - `VofControls::force_split_double`.
    force_split_double: bool,
    /// `-tankHistory` - the history file without a motion too.
    tank_history: bool,
    /// `-graph` - each step as one CUDA graph, SPEC-LIT 81.16.
    graph: bool,
    /// `-monitor FILE` - SPEC-LIT §166.1's three blocks.
    monitor: Option<PathBuf>,
}

fn usage() {
    eprintln!(
        "usage: ofgpu-vof <caseDir | case.jsonc> [-endTime T] [-deltaT dt] [-maxCo C] \
         [-maxDeltaT dt]\n       \
         [-writeInterval W] [-noWrite] [-surge] [-a A] [-output LIST]\n       \
         [-restartWrite N] [-restartFrom FILE] [-reportEvery N]\n       \
         [-forceSplitDouble] [-tankHistory] [-monitor FILE] [-graph]\n\
         -forceSplitDouble: single build only - evaluate the VOF face pressure/gravity \
         force split in double precision, to cut the ~1e-5 m/s spurious velocity f32 \
         round-off leaves at a water/air density jump; a little slower. Off by default; \
         no effect in the f64 build.\n\
         -tankHistory: write tankHistory.csv (g_eff, liquid volume and centroid, interface area \
         per step); a case with a tank motion writes it without the flag (SPEC-LIT 20.14).\n\
         -restartWrite, -restartFrom: restart.mcr every N steps, and a run that goes on from one \
         bit for bit, with the models it was written with (SPEC-LIT 20.6); not with ddt backward.\n\
         -monitor: a file with the blocks probes, forces and average of a case's output block, for a case \
         written as dictionaries (SPEC-LIT 166.1).\n\
         -graph: send each step to the card as one CUDA graph; the same numbers, sooner on a mesh of up to some \
         hundred thousand cells or a card that other programs use. Refused beside what a graph cannot hold: the \
         single build, a turbulence closure, GAMG, ddt backward, nOuterCorrectors above 1 (SPEC-LIT 81.16).\n\
         {}",
        ofgpu::io::contract::PERMISSIVE_USAGE
    );
}

/// A physical time or length from the command line.
///
/// Deliberately strict: `-deltaT 0.001` read by an integer parser is zero, and
/// a zero time step does not fail - it makes `1/dt` infinite and fills every
/// matrix with NaN several hundred launches away from the mistake.
fn parse_number(flag: &str, s: &str) -> Result<f64> {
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
        return Err(Error::Config("no case directory given".to_string()));
    }

    let mut o = Options {
        case_dir: PathBuf::from(&args[1]),
        end_time: -1.0,
        delta_t: -1.0,
        max_co: 0.0,
        max_delta_t: -1.0,
        write_interval: -1.0,
        do_write: true,
        surge: false,
        column_width: -1.0,
        output: vec![OutputFormat::Foam],
        restart_write: None,
        restart_from: None,
        report_every: 20,
        force_split_double: false,
        tank_history: false,
        graph: false,
        monitor: None,
    };

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "-endTime" => o.end_time = parse_number("-endTime", &next_arg(args, &mut i)?)?,
            "-deltaT" => o.delta_t = parse_number("-deltaT", &next_arg(args, &mut i)?)?,
            "-maxCo" => o.max_co = parse_number("-maxCo", &next_arg(args, &mut i)?)?,
            "-maxDeltaT" => {
                o.max_delta_t = parse_number("-maxDeltaT", &next_arg(args, &mut i)?)?
            }
            "-writeInterval" => {
                o.write_interval = parse_number("-writeInterval", &next_arg(args, &mut i)?)?
            }
            "-noWrite" => o.do_write = false,
            "-surge" => o.surge = true,
            "-forceSplitDouble" => o.force_split_double = true,
            "-graph" => o.graph = true,
            "-tankHistory" => o.tank_history = true,
            "-monitor" => o.monitor = Some(PathBuf::from(next_arg(args, &mut i)?)),
            "-a" => o.column_width = parse_number("-a", &next_arg(args, &mut i)?)?,
            "-output" => o.output = parse_output_formats(&next_arg(args, &mut i)?)?,
            "-restartWrite" => {
                let n = parse_number("-restartWrite", &next_arg(args, &mut i)?)?;
                if n <= 0.0 {
                    return Err(Error::Config("-restartWrite needs a positive step count".into()));
                }
                o.restart_write = Some(n as u64);
            }
            "-restartFrom" => o.restart_from = Some(PathBuf::from(next_arg(args, &mut i)?)),
            "-reportEvery" => {
                let n = parse_number("-reportEvery", &next_arg(args, &mut i)?)?;
                if n <= 0.0 {
                    return Err(Error::Config("-reportEvery needs a positive step count".into()));
                }
                o.report_every = n as u64;
            }
            // Set before any dictionary is opened, so every rejection this run
            // makes sees the same policy.
            "-permissive" => ofgpu::io::contract::set_permissive(true),
            other => {
                usage();
                return Err(Error::Config(format!("unknown option {other}")));
            }
        }
        i += 1;
    }

    Ok(o)
}

// ==========================================================================
//  The surge front
// ==========================================================================

/// The bottom row of cells, in ascending `x`, and the column width the initial
/// condition implies.
///
/// "Bottom" is the row whose centres have the smallest coordinate along
/// gravity. Found from the geometry rather than assumed, so a case whose
/// gravity is along `-z` reports the same thing as one along `-y`.
struct FloorRow {
    /// Cell indices, ascending in the horizontal coordinate.
    cells: Vec<usize>,
    /// The horizontal coordinate of each, in the same order.
    x: Vec<Scalar>,
    /// Which component of a position is horizontal, and which vertical.
    horizontal: usize,
    /// Cell size along `horizontal`, for the half-cell threshold.
    dx: Scalar,
}

impl FloorRow {
    fn find(m: &HostMesh, gravity: Vec3) -> Result<Self> {
        // The vertical is the component gravity is largest in; the horizontal
        // is the largest of the two that are left, measured by how far the
        // mesh extends in each - which on a 2-D case excludes the direction
        // the `empty` patches suppress.
        let gcmpt = |i: usize| gravity.component(i).abs();
        let vertical = (0..3).max_by(|a, b| gcmpt(*a).total_cmp(&gcmpt(*b))).unwrap_or(2);

        let extent = |i: usize| -> Scalar {
            let mut lo = Scalar::MAX;
            let mut hi = Scalar::MIN;
            for c in 0..m.n_cells {
                let v = m.c[c].component(i);
                lo = lo.min(v);
                hi = hi.max(v);
            }
            hi - lo
        };

        let horizontal = (0..3)
            .filter(|i| *i != vertical)
            .max_by(|a, b| extent(*a).total_cmp(&extent(*b)))
            .ok_or_else(|| Error::Config("the mesh has no cells".to_string()))?;

        let mut zmin = Scalar::MAX;
        for c in 0..m.n_cells {
            zmin = zmin.min(m.c[c].component(vertical));
        }

        // Half the layer spacing, so exactly one layer of cells qualifies.
        //
        // The spacing is the smallest difference from the bottom that is
        // BIGGER THAN THE NOISE, and the noise is real: a cell centre comes
        // out of a pyramid decomposition over the cell's faces (SPEC-LIT
        // §2.2), so two cells nominally on the same level differ in the last
        // few bits. Taking the smallest positive difference instead - which is
        // what this did first - picks up one of those bit-level differences,
        // and the "bottom row" comes out as the two cells that happened to
        // round the same way.
        let extent_v = extent(vertical).max(Scalar::MIN_POSITIVE);
        let noise = 1e-6 * extent_v;

        let mut spacing = Scalar::MAX;
        for c in 0..m.n_cells {
            let d = m.c[c].component(vertical) - zmin;
            if d > noise {
                spacing = spacing.min(d);
            }
        }
        let tol = if spacing < Scalar::MAX { 0.5 * spacing } else { noise };

        let mut rows: Vec<(Scalar, usize)> = (0..m.n_cells)
            .filter(|c| m.c[*c].component(vertical) - zmin < tol)
            .map(|c| (m.c[c].component(horizontal), c))
            .collect();
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));

        if rows.len() < 2 {
            return Err(Error::Config(format!(
                "the surge report needs a bottom row of at least two cells                  and found {}",
                rows.len()
            )));
        }

        // The mean spacing, not the first gap: on a graded mesh the first gap
        // is the smallest cell and would understate the half-cell the front
        // interpolation is offset by.
        let dx = (rows[rows.len() - 1].0 - rows[0].0) / (rows.len() - 1) as Scalar;

        Ok(Self {
            cells: rows.iter().map(|r| r.1).collect(),
            x: rows.iter().map(|r| r.0).collect(),
            horizontal,
            dx,
        })
    }

    /// The furthest `x` along the floor at which `alpha` is still above a half.
    ///
    /// Linearly interpolated between the last cell above and the first below,
    /// so the answer moves smoothly rather than in cell-sized jumps.
    fn front(&self, alpha: &[Scalar]) -> Scalar {
        let mut last = None;
        for (i, c) in self.cells.iter().enumerate() {
            if alpha[*c] >= 0.5 {
                last = Some(i);
            }
        }
        let Some(i) = last else { return self.x[0] };
        if i + 1 >= self.cells.len() {
            return self.x[i];
        }

        let a0 = alpha[self.cells[i]];
        let a1 = alpha[self.cells[i + 1]];
        let f = if (a0 - a1).abs() > 1e-30 {
            ((a0 - 0.5) / (a0 - a1)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.x[i] + f * (self.x[i + 1] - self.x[i])
    }

    /// The column width the initial condition implies: the front at `t = 0`,
    /// measured from the wall the column stands against.
    fn initial_width(&self, alpha: &[Scalar]) -> Scalar {
        // The wall is half a cell before the first cell centre.
        self.front(alpha) - (self.x[0] - 0.5 * self.dx)
    }
}

// ==========================================================================
//  Driving
// ==========================================================================

/// SPEC-LIT §5.5, §20.5 (T20-VOF-12, R-V1/R-V2): `None` when p_rgh is not pinned or carries a VOF-family rule (D4).
/// Ok for Balanced and Adaptive; Open -> R-V1, Unbalanced -> R-V2, through `unsupported_note`.
fn refuse_unposed_pinned_tank(b: Option<&ofgpu::simple::PinnedBoundary>) -> Result<()> {
    use ofgpu::simple::PinnedBoundary;
    let Some(b) = b else {
        return Ok(());
    };
    let Some(value) = b.value() else {
        return Ok(());
    };
    let note = match b {
        PinnedBoundary::Open { patch, .. } => format!(
            "no patch of this mesh fixes p_rgh, so the flux through {patch} is whatever the momentum predictor \
             makes it, nothing balances it against the rest of the boundary, and the difference appears or \
             vanishes as a uniform source in every cell every step (SPEC-LIT §5.5, §20.5); give {patch} a \
             fixedValue p_rgh (an atmosphere), or a velocity condition that fixes or closes its flux (fixedValue, \
             a wall, slip)"
        ),
        PinnedBoundary::Drawn { .. } => ofgpu::simple::PINNED_DRAWN_NOTE.to_string(),
        _ => "no patch of this mesh fixes p_rgh, so the volume the velocity conditions put in cannot leave (or the \
              volume they take out cannot be replaced): continuity has no solution, and the pressure equation \
              removes the imbalance every step as a uniform sink (or source) in every cell - the phase fraction \
              is pushed past 1 or the other phase is destroyed (SPEC-LIT §5.5, §20.5); give p_rgh a fixedValue \
              patch (an atmosphere), or balance the prescribed inflow and outflow"
            .to_string(),
    };
    ofgpu::io::contract::unsupported_note(
        "patches (no pressure boundary)",
        &value,
        &["a fixedValue p_rgh patch (an atmosphere)"],
        &note,
        "the run as before (the boundary imbalance removed as a uniform source every step)",
        (),
    )
}

/// Where the case comes from (SPEC-LIT §20.12): an OpenFOAM case directory,
/// or a lowered JSONC file with the directory its run writes under.
enum CaseSource {
    Dictionary,
    Json { lowered: Box<LoweredCase>, out: PathBuf, walls: Option<String> },
}

impl CaseSource {
    /// Read, judge and lower a JSONC case, and make its output directory.
    /// Nothing is read of a case directory here; `run` reads it.
    fn open(case: &Path) -> Result<Self> {
        if !common::is_json_case(case) {
            return Ok(Self::Dictionary);
        }
        let json = read_case_jsonc(case)?;
        let lowered = case_vof::lower_for_vof(&json)?;
        let walls = case_vof::walls_without_t(&json, &lowered)?;
        common::refuse_motion_block(Some(&lowered), "ofgpu-vof")?;
        let out = common::json_case_output_dir(case);
        std::fs::create_dir_all(&out)
            .map_err(|e| Error::Io { path: out.display().to_string(), source: e })?;
        Ok(Self::Json { lowered: Box::new(lowered), out, walls })
    }

    /// SPEC-LIT §13.4.2: which file runs, and the required `physics.fluid`
    /// keys this driver has no equation for.
    fn print_banner(&self, case: &Path) {
        let Self::Json { lowered, out, walls } = self else { return };
        println!("case: {} (JSONC, SPEC-LIT 20.12); writing under {}", case.display(), out.display());
        println!(
            "    physics.fluid         {} are not read by ofgpu-vof: each phase states its own rho and mu|nu in \
             vof.phases, and the mixture has no single Pr (SPEC-LIT 20.12)",
            if lowered.t_field.is_some() { "nu, Pr and TRef" } else { "nu, Pr, Prt and TRef" }
        );
        if let Some(walls) = walls {
            println!("{walls}");
        }
    }
}

fn run(o: &Options) -> Result<()> {
    let case = o.case_dir.as_path();
    let source = CaseSource::open(case)?;
    let gpu = Gpu::new(0)?;
    if o.graph {
        gpu.use_step_kernels();
    }
    println!("{}", device_banner(&gpu, "vof")?);
    source.print_banner(case);
    // Every path this run writes is under `out`; only the dictionary route
    // reads under `case`.
    let out = match &source {
        CaseSource::Dictionary => case,
        CaseSource::Json { out, .. } => out.as_path(),
    };

    // ---- mesh -------------------------------------------------------------
    let raw = match &source {
        CaseSource::Dictionary => read_poly_mesh(case)?,
        CaseSource::Json { lowered: l, .. } => case_vof::vof_raw_mesh(l)?,
    };
    let hm = build_host_mesh(&raw)?;
    // SPEC-LIT §34.1 (D17-U12 A2): an empty patch on a resolved direction.
    common::refuse_multilayer_empty(&hm)?;
    hm.print_report();
    let m = GpuMesh::upload(&gpu, &hm)?;
    let mesh_hash = restart::mesh_hash(&hm);

    // ---- restart, if asked for ---------------------------------------------
    //
    // Read (and hash-check) up front, before anything else touches the case,
    // so a bad `-restartFrom` fails before a single kernel launches rather
    // than after the mesh and case dictionaries were already read for
    // nothing.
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
    let (output, cart, volume) = common::command_line_volume(&raw, &hm, &o.output, o.do_write)?;

    // ---- the case ---------------------------------------------------------
    let names = match &source {
        CaseSource::Dictionary => phase_names(case)?,
        CaseSource::Json { lowered: l, .. } => case_vof::phase_names(l)?,
    };
    // SPEC-LIT 20.7 (T20-VOF-04): the energy equation is on iff the
    // start-time directory has a `T`; then `dSigmaDT` is `VofThermal`'s to
    // read. The probe does not fail: a case without a start time fails
    // where it always failed, below.
    let t_present = match &source {
        CaseSource::Dictionary => {
            find_start_time(case).map(|s| case.join(s).join("T").exists()).unwrap_or(false)
        }
        CaseSource::Json { lowered: l, .. } => l.t_field.is_some(),
    };
    let props = match &source {
        CaseSource::Dictionary => {
            if t_present {
                VofProperties::from_case_with_energy(case)?
            } else {
                VofProperties::from_case(case)?
            }
        }
        CaseSource::Json { lowered: l, .. } => case_vof::vof_properties(l)?,
    };
    let mut ctrl = match &source {
        CaseSource::Dictionary => VofControls::from_case(case)?,
        CaseSource::Json { lowered: l, .. } => case_vof::vof_controls(l)?,
    };
    // SPEC-LIT 20.13: THINC, when the case names it on its alpha flux.
    let thinc = match &source {
        CaseSource::Dictionary => ThincControls::from_case(case, &names[0])?,
        CaseSource::Json { lowered: l, .. } => case_vof::vof_thinc(l)?,
    };

    // A JSONC case has no controlDict: its end time is `run.endTime`, and the
    // write interval, which it cannot state, falls back to the end time.
    let control_dict = case.join("system").join("controlDict");
    let cd = match &source {
        CaseSource::Dictionary if control_dict.exists() => FoamDict::read(&control_dict)?,
        _ => FoamDict::default(),
    };

    if o.delta_t > 0.0 {
        ctrl.delta_t = o.delta_t as Scalar;
    }
    ctrl.force_split_double = o.force_split_double;
    if o.force_split_double && !cfg!(feature = "single") {
        println!(
            "-forceSplitDouble: this is the f64 build, where the split is \
             already double; nothing changes"
        );
    }
    // SPEC-LIT 20.19: the clock is f64 in both builds, and so are the numbers
    // it is made of, as the case writes them.
    let (case_end, case_step) = match &source {
        CaseSource::Dictionary => (cd.number("endTime", 1.0), cd.number("deltaT", f64::from(ctrl.delta_t))),
        CaseSource::Json { lowered: l, .. } => (l.run.written[0], l.run.written[1]),
    };
    let end_time = if o.end_time > 0.0 { o.end_time } else { case_end };
    let first_step = if o.delta_t > 0.0 { o.delta_t } else { case_step };
    let write_interval = if o.write_interval > 0.0 {
        o.write_interval
    } else {
        cd.number("writeInterval", end_time)
    };
    // SPEC-LIT §13.4 and §20.2. `maxDeltaT`/`maxCo`/`adjustTimeStep` come off
    // `VofControls` rather than being re-read from `controlDict` here, so
    // there is ONE reader of the case's adaptive-step settings and not two -
    // the flags still win where they are given, and the case's own numbers
    // are what a run with neither gets. `-maxCo` used to be the ONLY way to
    // reach the adaptive branch: `controlDict/maxCo` and `adjustTimeStep`
    // were read by nothing, so a case asking for an adaptive step ran fixed.
    let max_delta_t = if o.max_delta_t > 0.0 {
        o.max_delta_t as Scalar
    } else {
        ctrl.max_delta_t
    };
    // `-maxCo` wins; otherwise the case's own `maxCo`, and only when it also
    // wrote `adjustTimeStep yes` - writing a Courant ceiling and switching
    // adaptation off is a case saying "not now", and honouring the number
    // anyway would be this driver overruling it.
    let max_co = if o.max_co > 0.0 {
        o.max_co as Scalar
    } else if ctrl.adjust_time_step {
        ctrl.max_co
    } else {
        0.0
    };

    // SPEC-LIT 20.14: the tank's motion, held against the mesh and the
    // run's times before a kernel launches.
    let t_start = restart_data.as_ref().map_or(0.0, |d| d.time);
    let motion = match &source {
        CaseSource::Dictionary => TankMotionSpec::from_case(case)?.map(|s| (s, case.join("constant"))),
        CaseSource::Json { lowered: l, .. } => {
            case_vof::vof_motion(l)?.map(|s| (s, case.parent().unwrap_or(Path::new(".")).to_path_buf()))
        }
    }
    .map(|(s, dir)| TankMotion::new(&s, &dir))
    .transpose()?;
    if let Some(mo) = &motion {
        mo.check_mesh(&hm)?;
        mo.check_times(t_start, end_time)?;
    }

    // SPEC-LIT 20.6 (T20-VOF-03): a RAS case runs its model in the mixture.
    // `None` for every laminar case, which then takes exactly the path it
    // always took.
    let mut ras = match &source {
        CaseSource::Dictionary => VofRas::from_case(case, &props, &ctrl)?,
        CaseSource::Json { lowered: l, .. } => case_vof::vof_ras(l, &props, &ctrl)?,
    };
    // The models are handed the step whenever it can differ from the one they
    // are built with. In a run of a whole number of fixed steps it cannot: a
    // last step clipped to endTime is clipped by the rounding of the time.
    let steps = (end_time - t_start) / first_step;
    let step_varies = max_co > 0.0 || (steps - steps.round()).abs() > 1e-6 * steps.max(1.0);
    // For the line on stderr (SPEC-LIT 31.5).
    let whole_steps = (max_co <= 0.0).then(|| (steps - REST).ceil().max(1.0) as u64);

    println!("\n{}", props.describe(&names));
    println!("Atwood number {}", g(f64::from(props.atwood())));
    // SPEC-LIT 20.20: a fluid by its name, and where each number came from.
    let fluid = match &source {
        CaseSource::Dictionary => ofgpu::vof_fluid::of_directory(case, t_present)?,
        CaseSource::Json { lowered: l, .. } => l.vof.as_ref().and_then(|v| v.fluid.clone()),
    };
    if let Some(f) = &fluid {
        println!("{}", f.describe());
    }
    println!(
        "PISO: {} corrector(s), {} non-orthogonal; momentum predictor {}",
        ctrl.n_correctors,
        ctrl.n_non_orth_correctors,
        if ctrl.momentum_predictor { "on" } else { "off" }
    );
    if ctrl.n_outer_correctors > 1 {
        // SPEC-LIT 20.11 (D10): the outer loop, when the case asks for one.
        println!(
            "PIMPLE: {} outer correctors around the alpha step, the properties,{} the momentum predictor \
             and the PISO correctors; alpha advected by the mean of the last step's and the last pass's flux \
             after the first; U relaxed by {} on all but the last (SPEC-LIT 20.11)",
            ctrl.n_outer_correctors,
            if t_present { " the energy equation," } else { "" },
            g(f64::from(ctrl.u_relax))
        );
    }
    if ctrl.n_alpha_sub_cycles > 0 {
        // T20-VOF-01, SPEC-LIT §20.2: a prescribed count, maxAlphaCo its guard.
        println!(
            "alpha: {} sub-cycles prescribed by nAlphaSubCycles (maxAlphaCo {} is \
             the guard), {} Zalesak limiter iteration(s), cAlpha {}",
            ctrl.n_alpha_sub_cycles,
            g(f64::from(ctrl.max_alpha_co)),
            ctrl.n_limiter_iters,
            g(f64::from(props.c_alpha))
        );
    } else {
        println!(
            "alpha: maxAlphaCo {}, up to {} sub-cycles, {} Zalesak limiter \
             iteration(s), cAlpha {}",
            g(f64::from(ctrl.max_alpha_co)),
            ctrl.max_sub_cycles,
            ctrl.n_limiter_iters,
            g(f64::from(props.c_alpha))
        );
    }
    if let Some(t) = &thinc {
        println!(
            "  THINC: div(phi,alpha.{}) {}: the alpha step's high-order face value is the face average of a tanh \
             reconstruction of the upwind cell (SPEC-LIT 20.13); cAlpha compression off",
            names[0],
            t.scheme_text()
        );
    }
    if ctrl.interface_gravity == InterfaceGravity::Sharp {
        println!(
            "gravity: interfaceGravity sharp: the face force takes g . x on the interface of its two cells, not at the \
             face (SPEC-LIT 20.15)"
        );
    }
    // SPEC-LIT §13.4.2: the numerics this run will actually use, per entry
    // and by that entry's own key. Everything but the first line here was
    // read by nobody before this sweep - see `VofControls::from_case`.
    println!(
        "div(rhoPhi,U) {} (unbounded - SPEC-LIT §20.3) | ddt {} | grad(U) {} | \
         grad(p_rgh) {} | grad({alpha_key}) {} | laplacian snGrad {} | relax U {}",
        ctrl.div_scheme.describe(),
        // SPEC-LIT 20.11 (D7, D10): what backward covers, and what it does not.
        match ctrl.ddt {
            DdtScheme::Backward => format!(
                "backward (BDF2 on U and T with the BDF2 mass flux; alpha explicit; step 1 Euler; SPEC-LIT 20.11{})",
                if ras.is_some() { "; the turbulence models stay Euler" } else { "" }
            ),
            _ => "Euler".to_string(),
        },
        ctrl.grad_u.describe(),
        ctrl.grad_p.describe(),
        ctrl.grad_alpha.describe(),
        ctrl.sn_grad.describe(),
        g(f64::from(ctrl.u_relax)),
        alpha_key = format!("alpha.{}", names[0]),
    );
    println!(
        "time step: deltaT {}{} | endTime {} | writeInterval {}",
        g(f64::from(ctrl.delta_t)),
        if max_co > 0.0 {
            format!(
                ", adaptive to maxCo {} (ceiling maxDeltaT {})",
                g(f64::from(max_co)),
                g(f64::from(max_delta_t))
            )
        } else {
            ", fixed".to_string()
        },
        g(f64::from(end_time)),
        g(f64::from(write_interval))
    );
    if let Some(r) = &ras {
        println!("{}", r.describe(max_co > 0.0));
    }

    // ---- fields -----------------------------------------------------------
    // A JSONC case has no start directory: it starts at time 0, and the
    // messages below that name `<start>/T` are answered by its own refusals.
    let start = match &source {
        CaseSource::Dictionary => find_start_time(case)?,
        CaseSource::Json { .. } => "0".to_string(),
    };
    let dir = case.join(&start);
    let alpha_name = format!("alpha.{}", names[0]);

    // SPEC-LIT 20.7: the mixture energy equation, and through it §87's
    // Marangoni model from the case. `None` for a case without `T`, which
    // then takes exactly the path it always took.
    let thermal = match &source {
        CaseSource::Dictionary => VofThermal::from_case(case, &props, &dir)?,
        CaseSource::Json { lowered: l, .. } => case_vof::vof_thermal(l, &props)?,
    };
    // SPEC-LIT 20.11 (D8): backward differences against U^{n-1} and the last
    // deltaT, neither of which the checkpoint carries.
    if ctrl.ddt == DdtScheme::Backward {
        for (flag, set) in [
            ("-restartWrite", o.restart_write.is_some()),
            ("-restartFrom", o.restart_from.is_some()),
        ] {
            if set {
                return Err(Error::Config(format!(
                    "{flag}: the .mcr checkpoint carries neither U at the previous time level nor the last \
                     deltaT, which ddtSchemes/default backward differences against, so a backward run cannot be \
                     written to or resumed from one (SPEC-LIT 20.11)"
                )));
            }
        }
    }
    if let Some(th) = &thermal {
        println!("{}", th.describe(&names));
    }

    // SPEC-LIT 20.8: cavitation as a mass-transfer hook. `None` for a case
    // without `phaseChangeModel`, which then takes exactly the path it always
    // took. Refused beside a start-time `T`; SPEC-LIT 20.9, 20.16: the thermal
    // models through the same hook need it instead.
    let mut phase_change = match &source {
        CaseSource::Dictionary => PhaseChangeModel::from_case(case, &props)?,
        CaseSource::Json { lowered: l, .. } => case_vof::vof_phase_change(l)?,
    };
    // SPEC-LIT 20.21: a closed tank, whose saturation is then its tables', and
    // the expansion of the liquid of a case with buoyancy.
    let (gas_space, beta) = match &source {
        CaseSource::Dictionary => vof_gas_space::of_directory(case, &props, thermal.as_ref(), &mut phase_change)?,
        CaseSource::Json { lowered: l, .. } => case_vof::vof_gas_space(l)?,
    };
    // SPEC-LIT 20.17: whether a surface that breaks is renewed here.
    if let Some(PhaseChangeModel::InterfaceHeat { layer, .. }) = phase_change.as_mut() {
        let (settled, note) = layer.settled(&props, ras.is_some())?;
        *layer = settled;
        if let Some(note) = note {
            println!("{note}");
        }
    }
    if let Some(pc) = &phase_change {
        let name = pc.name();
        // SPEC-LIT 20.11 (D9, B8): the BDF2 mass flux carries no source term.
        if ctrl.ddt == DdtScheme::Backward {
            return Err(Error::Config(format!(
                "phaseChangeModel {name}: a mass-transfer model with ddtSchemes/default backward is not \
                 assembled - the BDF2 mass flux of SPEC-LIT 20.11 carries no source term; use Euler"
            )));
        }
        if pc.is_thermal() && thermal.is_none() {
            return Err(Error::Config(format!(
                "phaseChangeModel {name} needs the energy equation, and {start}/T does not exist (SPEC-LIT {})",
                pc.section()
            )));
        }
        if !pc.is_thermal() && thermal.is_some() {
            return Err(Error::Config(format!(
                "phaseChangeModel {name} with a start-time T: the cavitation models of SPEC-LIT 20.8 carry no \
                 latent heat, and the energy equation of SPEC-LIT 20.7 would read the mass exchange as sensible \
                 heat; run without 0/T"
            )));
        }
        // SPEC-LIT 20.6: the closures beside a flux that diverges.
        if let Some(r) = ras.as_mut() {
            r.beside_phase_change(pc)?;
        }
        println!("{}", pc.describe(&names, &props));
    }

    if let Some(rd) = &restart_data {
        refuse_foreign_checkpoint(rd, thermal.is_some(), phase_change.as_ref(), ras.as_ref(), [gas_space.is_some(), beta.is_some()])?;
    }

    // `json_t` and `json_turb` are the JSONC case's `T` and closure fields,
    // which the dictionary route reads where it needs them, below.
    let (mut raw_alpha, mut raw_u, mut raw_p, json_t, json_turb) = match &source {
        CaseSource::Dictionary => {
            let alpha_path = dir.join(&alpha_name);
            if !alpha_path.exists() {
                return Err(Error::Config(format!(
                    "{}: no phase fraction field. This solver expects \"{alpha_name}\", \
                     named for the first entry of `phases` in \
                     constant/transportProperties.",
                    alpha_path.display()
                )));
            }
            (
                read_scalar_field(&alpha_path, hm.n_cells)?,
                read_vector_field(&dir.join("U"), hm.n_cells)?,
                read_scalar_field(&dir.join("p_rgh"), hm.n_cells)?,
                None,
                None,
            )
        }
        CaseSource::Json { lowered: l, .. } => {
            let f = case_vof::vof_fields(l, &hm)?;
            for (i, n) in f.region_cells.iter().enumerate() {
                println!("initial.regions[{i}]: {n} cells (SPEC-LIT 125.8.1, 20.12)");
            }
            (f.alpha, f.u, f.p_rgh, f.t, f.turb)
        }
    };

    let mut vof = Vof::new(&gpu, &hm, &m, props, ctrl)?;
    if let Some(b) = vof.p_rgh_gamg() {
        // SPEC-LIT 20.10: p_rgh's own GAMG backend.
        let c = b.run_controls();
        let role = match c.solver {
            LinearSolverKind::Gamg => "solver",
            LinearSolverKind::PCG => "preconditioner of PCG",
            LinearSolverKind::PBiCGStab => "preconditioner of PBiCGStab",
        };
        println!(
            "p_rgh: GAMG as the {role} on a hierarchy of its own, re-gathered on the kept aggregation while the \
             matrix moves (cacheAgglomeration {}; SPEC-LIT 20.10, 141.8)",
            if c.gamg.cache_agglomeration { "on" } else { "off" }
        );
    }
    if let Some(g) = vof.p_rgh_cartesian_mg() {
        let [nx, ny, nz] = g.sides()[0];
        println!(
            "p_rgh: cartesianMG as the preconditioner of PCG, a box of {nx} x {ny} x {nz} cells in {} levels \
             (SPEC-LIT 20.18, 141.13)",
            g.sides().len()
        );
    }
    if let Some(th) = thermal {
        vof.enable_energy(&gpu, th)?;
    }
    if let Some(pc) = phase_change {
        vof.enable_phase_change(&gpu, pc)?;
    }
    if let Some(s) = &gas_space {
        println!("{}", vof_gas_space::describe(s, fluid.is_some()));
        vof.enable_gas_space(&gpu, s)?;
    }
    if let Some(beta) = beta {
        println!(
            "buoyancy: the liquid expands by {beta} 1/K, the gas by one over its temperature; each phase counts from its mean \
             temperature at the start (SPEC-LIT 20.21)"
        );
        vof.enable_buoyancy(&gpu, beta)?;
    }
    if let Some(t) = thinc {
        vof.enable_thinc(&gpu, &ThincGeometry::new(&raw, &hm)?, t)?;
    }

    // SPEC-LIT 20.14: the frame of the initial state, before anything reads a
    // gravity.
    let g0 = to_dvec3(props.g);
    if let Some(mo) = &motion {
        println!("{}", mo.describe());
        vof.set_motion(&gpu, mo.frame(f64::from(t_start), g0))?;
    }

    // SPEC-LIT 120.14: this driver runs `Vof::refresh_vof_family` every
    // step, so it - and only it - honours the four VOF-family names, each
    // weighted by this case's own phase fraction. A case naming none of the
    // four takes the plain path it always took, bit for bit.
    let vof_family = BcInputs {
        vof_family: Some(alpha_name.as_str()),
        ..BcInputs::default()
    };
    setup_scalar_field_with(&gpu, vof.alpha_mut(), &raw_alpha, &hm, vof_family)?;
    setup_vector_field_with(&gpu, vof.u_mut(), &raw_u, &hm, vof_family)?;

    // SPEC-LIT 120.7: `p_rgh` is the one field the buoyant pressure family
    // can be written in, so this driver - and only this driver - honours the
    // four names, in the ABSOLUTE form: `rho_f` is the face's mixture density
    // from the initial `alpha`, and `u_b` the initial velocity's boundary
    // faces. A case naming none of the four takes the plain path it always
    // took, bit for bit; every other driver refuses the names (its pressure
    // is not `p_rgh`).
    const PRGH_NAMES: [&str; 4] = [
        "prghPressure",
        "prghTotalPressure",
        "prghTotalHydrostaticPressure",
        "uniformDensityHydrostaticPressure",
    ];
    if raw_p.boundary.values().any(|s| PRGH_NAMES.contains(&s.type_name.as_str())) {
        // SPEC-LIT 120.14: the faces the family reads are the VOF-family
        // conditions' own values, not their seeds (nothing, without one).
        vof.refresh_vof_family(&gpu)?;
        let fk = FieldKernels::new(&gpu)?;
        let ub = {
            let u = vof.u_mut();
            field_ops::correct_boundary_conditions_vector(&gpu, &fk, u, &m)?;
            gpu.download(&u.bf)?
        };
        let rho_b = vof.boundary_density(&gpu)?;
        let g = vof.gravity();
        setup_scalar_field_with(
            &gpu,
            vof.p_rgh_mut(),
            &raw_p,
            &hm,
            BcInputs {
                prgh: Some(PrghInputs {
                    g,
                    rho_b: Some(&rho_b),
                    u_b: Some(&ub),
                    ph_rgh_b: None,
                }),
                ..vof_family
            },
        )?;
    } else {
        setup_scalar_field_with(&gpu, vof.p_rgh_mut(), &raw_p, &hm, vof_family)?;
    }

    // SPEC-LIT 20.7: `T`, set up as any scalar field; `raw_t` is the template
    // `write_time` harvests into.
    let mut raw_t = match vof.temperature_mut() {
        Some(t) => {
            let raw = match json_t {
                Some(raw) => raw,
                None => read_scalar_field(&dir.join("T"), hm.n_cells)?,
            };
            setup_scalar_field_with(&gpu, t, &raw, &hm, BcInputs::default())?;
            Some(raw)
        }
        None => None,
    };

    // SPEC-LIT S39: the contact angle, out of the SAME alpha field entries
    // `setup_scalar_field` just read. A case naming neither
    // `constantAlphaContactAngle` nor `dynamicAlphaContactAngle` on any patch
    // leaves the model off, and `vofFaceUnitNormalBoundary` then writes the
    // literal zero it always wrote - which is what makes every VOF result
    // recorded before S39 bit-identical.
    let (ca_faces, ca_banner) =
        ofgpu::contact_angle::ContactAngleFaces::from_alpha_field(&raw_alpha, &hm)?;
    vof.set_contact_angle(&gpu, &ca_faces)?;
    if vof.n_contact_angle_faces() > 0 {
        println!(
            "contact angle (SPEC-LIT 39): {} faces | {}",
            vof.n_contact_angle_faces(),
            ca_banner.join(" | ")
        );
    }

    if let Some(rd) = &restart_data {
        // Overwrite only the INTERNAL cell values with the restart's numbers.
        // The boundary condition TYPES just read from `dir` above
        // (`fixedValue`, `zeroGradient`, ...) are case parameters that do not
        // change during a run - only the field itself does - and
        // `vof.initialise` below re-derives every boundary cell from the
        // restored internal ones regardless.
        let a = find_restart_field(rd, &alpha_name)?;
        gpu.write(&mut vof.alpha_mut().f, &from_restart_scalars(&a.internal))?;
        let u = find_restart_field(rd, "U")?;
        gpu.write(&mut vof.u_mut().f, &from_restart_vectors(&u.internal))?;
        let p = find_restart_field(rd, "p_rgh")?;
        gpu.write(&mut vof.p_rgh_mut().f, &from_restart_scalars(&p.internal))?;
        if let Some(t) = vof.temperature_mut() {
            gpu.write(&mut t.f, &from_restart_scalars(&find_restart_field(rd, "T")?.internal))?;
        }
    }

    if let Some(rd) = &restart_data {
        // The conservative flux this restart was written with - SPEC-LIT
        // 5.1. `initialise_flux_from_velocity` would throw it away for
        // `interpolate(U) & Sf`, exactly the non-conservative fallback a
        // restart exists to skip.
        let phi = find_restart_field(rd, "phi")?;
        gpu.write(&mut vof.phi_mut().f, &from_restart_scalars(&phi.internal))?;
        gpu.write(&mut vof.phi_mut().bf, &from_restart_scalars(&phi.boundary))?;
        println!("restart: phi loaded from the checkpoint - not re-derived from U");
    } else {
        // A flux to start from. The first pressure correction makes it
        // conservative; this only decides how much work that correction has
        // to do, and starting from a velocity of zero it is exactly zero
        // anyway.
        vof.initialise_flux_from_velocity(&gpu)?;
    }
    vof.initialise(&gpu)?;
    // SPEC-LIT §8.5 (D17-U01a, R-U2)
    let fv_solution_path = case.join("system").join("fvSolution");
    let fv_solution = match &source {
        CaseSource::Dictionary if fv_solution_path.exists() => FoamDict::read(&fv_solution_path)?,
        // A JSONC case states no pressure reference.
        _ => FoamDict::default(),
    };
    PressureReference::read(&fv_solution)?.refuse_unhonoured(vof.pressure_is_pinned(), vof.reference_cell(), "p_rgh")?;

    if let Some(rd) = &restart_data {
        // `initialise` re-derives every boundary cell generically
        // (`correct_boundary_conditions[_vector]`), which assumes a COLD
        // start: it does not first run `update_inlet_outlet[_vector]`, so on
        // a patch whose flow direction has flipped since the case's own `0/`
        // files were written, it evaluates the WRONG branch of an
        // `inletOutlet`/`pressureInletOutletVelocity` condition. The
        // checkpoint's own boundary values do not have that problem - they
        // are exactly what the continuous run had - so they overwrite
        // whatever `initialise` just computed.
        let a = find_restart_field(rd, &alpha_name)?;
        gpu.write(&mut vof.alpha_mut().bf, &from_restart_scalars(&a.boundary))?;
        let u = find_restart_field(rd, "U")?;
        gpu.write(&mut vof.u_mut().bf, &from_restart_vectors(&u.boundary))?;
        let p = find_restart_field(rd, "p_rgh")?;
        gpu.write(&mut vof.p_rgh_mut().bf, &from_restart_scalars(&p.boundary))?;

        // `initialise` also reseeds `alpha_phi`/`rho_phi` with the cold-start
        // upwind approximation (`seed_alpha_flux`) and rebuilds `rho0` from
        // the just-restored `alpha` (`rho0 == rho`, i.e. a zero density ddt
        // for the next step) - both wrong for a resumed run. Put back the
        // exact values the checkpoint carries, same reasoning as the
        // boundary restore above - see `Vof::alpha_phi_mut`.
        let aphi = find_restart_field(rd, "alphaPhi")?;
        gpu.write(&mut vof.alpha_phi_mut().f, &from_restart_scalars(&aphi.internal))?;
        gpu.write(&mut vof.alpha_phi_mut().bf, &from_restart_scalars(&aphi.boundary))?;
        let rphi = find_restart_field(rd, "rhoPhi")?;
        gpu.write(&mut vof.rho_phi_mut().f, &from_restart_scalars(&rphi.internal))?;
        gpu.write(&mut vof.rho_phi_mut().bf, &from_restart_scalars(&rphi.boundary))?;
        let rho0 = find_restart_field(rd, "rho0")?;
        gpu.write(vof.rho_old_mut(), &from_restart_scalars(&rho0.internal))?;
        if let Some(t) = vof.temperature_mut() {
            gpu.write(&mut t.bf, &from_restart_scalars(&find_restart_field(rd, "T")?.boundary))?;
        }
        // After `alpha`'s faces: the interface is found again from them.
        if vof.heat_state().is_some() {
            let kept = HEAT_FIELDS.map(|f| find_restart_field(rd, f).map(|f| from_restart_scalars(&f.internal)));
            let [liquid, gas, written, owed] = kept;
            let [evaporated, used, ..] = Ledger::of(rd).unwrap_or_default().0;
            let age = match vof.layer_age() {
                Some(_) => Some((
                    from_restart_scalars(&find_restart_field(rd, LAYER_AGE)?.internal),
                    find_restart_field(rd, LAYER_BUDGET)?.internal[0],
                    match vof.liquid_energy(&gpu)? {
                        Some(_) => Some(Energy::of(&restart_values(find_restart_field(rd, FLUIDS_ENERGY)?))),
                        None => None,
                    },
                )),
                None => None,
            };
            let age = age.as_ref().map(|(age, budget, energy)| (&age[..], *budget, *energy));
            vof.restore_heat_state(&gpu, [&liquid?, &gas?, &written?, &owed?], [evaporated, used], age)?;
        }
        if gas_space.is_some() {
            let age = from_restart_scalars(&find_restart_field(rd, GAS_LAYER_AGE)?.internal);
            vof.restore_gas_state(&gpu, &GasState::of(&restart_values(find_restart_field(rd, GAS_SPACE)?)), &age)?;
        }
        if beta.is_some() {
            vof.set_buoyancy_levels(restart_values(find_restart_field(rd, BUOYANCY_LEVELS)?));
        }
    }

    // SPEC-LIT §5.5, §20.5 (T20-VOF-12, R-V1/R-V2): a pinned p_rgh owns none
    // of the boundary flux, so the velocity conditions must close it - checked
    // after `initialise` and the restart overwrite, before the RAS build, the
    // first step and any write. A p_rgh VOF-family rule re-decides the pinned
    // state every step from alpha, so it is not decided here (D4).
    let check = vof.pressure_is_pinned() && vof.p_rgh().vof_rules.is_empty();
    let pinned_b = if check { Some(ofgpu::simple::pinned_boundary(&gpu, &hm, vof.u())?) } else { None };
    refuse_unposed_pinned_tank(pinned_b.as_ref())?;

    // SPEC-LIT 20.6: the model, built and seeded the way ofgpu-buoyant
    // builds its own (§30.2), on the VOF flux. `raws` are the `0/`
    // templates `write_time` harvests into, in the order they are written.
    let mut turb: Option<(Box<dyn CoupledTurbulence + '_>, Vec<(&'static str, RawScalarField)>)> = None;
    if let Some(r) = &ras {
        let diss = r.dissipation();
        let [mut raw_k, mut raw_diss, mut raw_nut] = match json_turb {
            Some(raws) => raws,
            None => {
                for f in ["k", diss, "nut"] {
                    let p = dir.join(f);
                    if !p.exists() {
                        return Err(Error::Config(format!(
                            "{}: no {f} field. A turbulent ofgpu-vof run ({}) needs k, {diss} and nut at \
                             the start time; nut's patch types are its wall treatment (SPEC-LIT 15.5, 20.6)",
                            p.display(),
                            r.selection.model.name()
                        )));
                    }
                }
                [
                    read_scalar_field(&dir.join("k"), hm.n_cells)?,
                    read_scalar_field(&dir.join(diss), hm.n_cells)?,
                    read_scalar_field(&dir.join("nut"), hm.n_cells)?,
                ]
            }
        };
        {
            let (eps_slot, omega_slot) = if diss == "omega" {
                (None, Some(&mut raw_diss))
            } else {
                (Some(&mut raw_diss), None)
            };
            validate_wall_rows(&hm.patches, Some(&mut raw_nut), Some(&mut raw_k), eps_slot, omega_slot)?;
        }
        let wall = WallFaces::from_case(&raw_diss, Some(&raw_nut), &hm)?;
        let rough = NutRoughness::from_case(Some(&raw_nut), &hm)?;
        let mut model = build_coupled(&gpu, &hm, &m, &r.cc, &r.selection, &wall, &rough)?;
        for (fname, field) in model.output_fields_mut() {
            let raw = match fname {
                "k" => &raw_k,
                "nut" => &raw_nut,
                n if n == diss => &raw_diss,
                other => {
                    return Err(Error::Config(format!(
                        "ofgpu-vof: the {} model owns a field {other} this driver does not read \
                         (SPEC-LIT 20.6)",
                        r.selection.model.name()
                    )))
                }
            };
            setup_scalar_field(&gpu, field, raw, &hm)?;
        }
        model.initialise(&gpu, &FlowState::new(vof.u(), vof.phi(), r.nu))?;
        if let Some(rd) = &restart_data {
            // After `initialise`, which bounds the fields and rebuilds nut.
            for (name, f) in model.output_fields_mut() {
                let from = if name == "nut" { nut_field(r.selection.model.name()) } else { name.to_string() };
                let from = find_restart_field(rd, &from)?;
                gpu.write(&mut f.f, &from_restart_scalars(&from.internal))?;
                gpu.write(&mut f.bf, &from_restart_scalars(&from.boundary))?;
            }
        }
        println!("turbulence model: {}", model.name());
        turb = Some((model, vec![("k", raw_k), (diss, raw_diss), ("nut", raw_nut)]));
    }
    if o.graph {
        if turb.is_some() {
            return Err(Error::Config(
                "-graph: the turbulence closure of simulationType RAS runs between the steps and reads its solves on \
                 the host, and a step beside it is not recorded yet; leave -graph out (SPEC-LIT 81.16)"
                    .into(),
            ));
        }
        vof.enable_step_graph(&gpu)?;
        println!("each step goes to the card as one CUDA graph, from the second on (SPEC-LIT 81.16)");
    }
    let turb_fk = match &turb {
        Some(_) => Some(FieldKernels::new(&gpu)?),
        None => None,
    };

    println!(
        "interface normal eps = {} (SPEC-LIT 20.1, stated as the section asks)",
        sci(f64::from(vof.interface_eps()), 3)
    );
    println!(
        "p_rgh is {}",
        if vof.pressure_is_pinned() {
            "pinned: no fixedValue anywhere, so its level is set by the solver"
        } else {
            "set by a boundary Dirichlet"
        }
    );

    // ---- the surge report -------------------------------------------------
    let floor = if o.surge {
        Some(FloorRow::find(&hm, props.g)?)
    } else {
        None
    };
    let mut column_width = o.column_width as Scalar;
    if let Some(f) = &floor {
        let a = gpu.download(&vof.alpha().f)?;
        if !(column_width > 0.0) {
            column_width = f.initial_width(&a);
        }
        let axis = ["x", "y", "z"][f.horizontal];
        println!(
            "surge front measured along {axis} on the bottom row of {} cells; \
             column width a = {} m",
            f.cells.len(),
            g(f64::from(column_width))
        );
        println!("\n{:>10} {:>10} {:>12} {:>10} {:>10}", "t", "T", "z", "Z", "dZ/dT");
    }

    let v0 = vof.phase_volume(&gpu)?;
    let gmag = props.g.mag();

    // ---- the time loop ----------------------------------------------------
    let mut t = t_start;
    // An adaptive step is a number of the build, which a checkpoint keeps.
    let mut dt = if max_co > 0.0 { f64::from(first_step as Scalar) } else { first_step };
    // SPEC-LIT 20.2: an adaptive run goes on at the step it had come to.
    if let Some(f) = restart_data.as_ref().filter(|_| max_co > 0.0).and_then(|rd| find_restart_field(rd, "deltaT").ok()) {
        dt = f64::from(from_restart_scalars(&f.internal[..1])[0].min(max_delta_t));
    }
    let mut next_write = write_interval;
    let mut step = 0u64;
    let mut z_prev = 0.0 as Scalar;
    let mut t_prev = 0.0;

    // SPEC-LIT 20.16: the liquid the run started with, and when, for the
    // boil-off rate: the first run's, however often it was resumed.
    let ledger = restart_data.as_ref().and_then(Ledger::of);
    let Ledger([evaporated0, _, liquid0, t_first]) =
        ledger.unwrap_or(Ledger([0.0, 0.0, f64::from(v0) * f64::from(props.rho1), t_start]));
    let gas_start = vof.gas_space(&gpu)?;
    let mut history = if o.do_write && (motion.is_some() || o.tank_history) {
        let resume = restart_data.is_some().then_some(t);
        let heat = vof.superheat().map(|_| (liquid0, t, evaporated0));
        let aged = vof.layer_age().is_some();
        let energy = vof.liquid_energy(&gpu)?.is_some();
        let mut h = TankHistory::open(out, resume, vof.phase_change_is_on(), heat, [aged, energy], gas_start.is_some())?;
        h.row(&gpu, &mut vof, motion.as_ref(), t)?;
        vof.measure_each_step(true);
        Some(h)
    } else {
        None
    };

    // SPEC-LIT §166: the numbers are in the axes the case is written in, which
    // a motion carries with the tank (§20.14).
    let mut monitor = {
        let spec = ofgpu::monitor::spec_from(
            match &source {
                CaseSource::Json { lowered, .. } => lowered.output.as_ref(),
                CaseSource::Dictionary => None,
            },
            o.monitor.as_deref(),
        )?;
        let program = Program {
            name: "ofgpu-vof",
            steady: false,
            moving_mesh: false,
            frame: if motion.is_some() {
                "the tank's axes, which move with it (SPEC-LIT 20.14)"
            } else {
                "the case's axes, fixed"
            },
            per_density: false,
            full: "p_rgh + rho g_eff.x, g_eff of the step's end and x from the origin p_rgh has, N/m^2",
            solved: "p_rgh, N/m^2",
            cell_only: vec![alpha_name.clone(), "p_rgh".to_string(), "rho".to_string()],
            out: o.do_write.then(|| out.to_path_buf()),
        };
        let model = turb.as_ref().map(|(model, _)| &**model);
        let view = monitor_view(&vof, model, &alpha_name);
        Monitor::new(&gpu, &hm, spec.as_ref(), &program, &view, restart_data.as_ref())?
    };

    let clock = Instant::now();
    let mut progress = Progress::start();

    while t < end_time - no_time(end_time) {
        // Do not step past the end; `free` is the step without it.
        let free = dt;
        dt = step_towards(end_time, t, dt);
        // SPEC-LIT 20.14: the frame at the time this step ends.
        if let Some(mo) = &motion {
            vof.set_motion(&gpu, mo.frame(t + dt, g0))?;
        }

        // SPEC-LIT 20.6's order under RAS: the step with nu_t^n, then the
        // inletOutlet faces of the transported fields from the NEW phi, then
        // the model on the new U and phi.
        let mut turb_res = String::new();
        let perf = match turb.as_mut() {
            None => vof.step(&gpu, dt as Scalar)?,
            Some((model, _)) => {
                if vof.layer_age().is_some() {
                    let of = |n: &str| model.output_fields().into_iter().find(|(name, _)| *name == n).map(|(_, f)| &f.f);
                    let eps = match (of("epsilon"), of("k"), of("omega")) {
                        (Some(e), ..) => Dissipation::Epsilon(e),
                        (None, Some(k), Some(omega)) => Dissipation::Omega { k, omega },
                        _ => {
                            return Err(Error::Config(
                                "InterfaceHeatCoeffs/layer age: the turbulence model has no epsilon and no omega \
                                 (SPEC-LIT 20.17)"
                                    .into(),
                            ))
                        }
                    };
                    vof.set_surface_dissipation(&gpu, eps)?;
                }
                let perf = vof.step_with_nut(&gpu, dt as Scalar, model.nut())?;
                let fk = turb_fk.as_ref().expect("built with the model");
                for (name, f) in model.output_fields_mut() {
                    if name != "nut" {
                        field_ops::update_inlet_outlet_scalar(&gpu, fk, f, vof.phi())?;
                    }
                }
                if step_varies {
                    model.set_delta_t(dt as Scalar)?;
                }
                let nu = ras.as_ref().expect("a model is built only under RAS").nu;
                let (d, k) = model.correct(&gpu, &FlowState::new(vof.u(), vof.phi(), nu), None)?;
                let diss = ras.as_ref().expect("RAS").dissipation();
                turb_res = format!(
                    "  {diss} {}  k {}",
                    sci(f64::from(d.initial_residual), 2),
                    sci(f64::from(k.initial_residual), 2)
                );
                perf
            }
        };
        t += dt;
        step += 1;
        // Their number is not known where the step varies.
        progress.at(At::steps(step, whole_steps, t, end_time));
        if let Some(h) = history.as_mut() {
            h.row(&gpu, &mut vof, motion.as_ref(), t)?;
        }
        if let Some(mon) = monitor.as_mut() {
            let model = turb.as_ref().map(|(model, _)| &**model);
            mon.step(&gpu, &m, t, dt, &monitor_view(&vof, model, &alpha_name))?;
        }

        if let Some(f) = &floor {
            let a = gpu.download(&vof.alpha().f)?;
            let z = f.front(&a) - (f.x[0] - 0.5 * f.dx);
            let tt = t * f64::from((gmag / column_width).sqrt());
            let zz = z / column_width;
            let rate = if t > t_prev {
                f64::from(zz - z_prev) / ((t - t_prev) * f64::from((gmag / column_width).sqrt()))
            } else {
                0.0
            };
            println!(
                "{:>10} {:>10} {:>12} {:>10} {:>10}",
                g(t),
                g(tt),
                g(f64::from(z)),
                g(f64::from(zz)),
                g(rate)
            );
            z_prev = zz;
            t_prev = t;
        } else if step == 1 || step % o.report_every == 0 || t >= end_time {
            // `T` with the energy equation (SPEC-LIT 20.7), the step's
            // mass-transfer rate with phase change (SPEC-LIT 20.8), cells only.
            let [alpha, t_seen, mdot_seen] = vof.ranges(&gpu)?;
            let (lo, hi) = alpha.expect("a run has a phase fraction");
            let text = |name: &str, r: Option<(Scalar, Scalar)>| {
                r.map_or(String::new(), |(a, b)| format!("  {name} [{}, {}]", g(f64::from(a)), g(f64::from(b))))
            };
            let (t_range, mdot_range) = (text("T", t_seen), text("mdot", mdot_seen));
            println!(
                "step {step:>5}  t = {:>10}  dt {:>10}  alphaCo {:>8}  x{} sub  p_rgh {} -> {} in {} \
                 iters{outer}  continuity {}  alpha [{}, {}]{turb_res}{t_range}{mdot_range}",
                g(t),
                g(dt),
                g(f64::from(perf.alpha_courant)),
                perf.n_sub_cycles,
                sci(f64::from(perf.p_rgh.initial_residual), 16),
                sci(f64::from(perf.p_rgh.final_residual), 2),
                perf.p_rgh.n_iterations,
                sci(f64::from(perf.continuity_error), 2),
                sci(f64::from(lo), 2),
                g(f64::from(hi)),
                // SPEC-LIT 20.11 (D10): only when the loop takes more than one pass.
                outer = if perf.n_outer > 1 { format!(" x{} outer", perf.n_outer) } else { String::new() },
            );
        }

        // Adaptive stepping, if asked for. The Courant number the alpha
        // equation reports is the material one, so it is the right thing to
        // hold: the momentum equation is implicit and does not need it, but a
        // VOF interface moving more than a cell a step is a VOF interface
        // whose sub-cycling is doing all the work.
        let ended = dt;
        dt = free;
        if max_co > 0.0 && perf.alpha_courant > 0.0 {
            let want = ended * f64::from(max_co) / f64::from(perf.alpha_courant);
            // Never more than a 20 % rise in one step: an adaptive step that
            // doubles lands on a state the previous one has not settled into.
            dt = f64::from(want.min(1.2 * dt).min(f64::from(max_delta_t)) as Scalar);
        }

        if o.do_write && t + 1e-12 >= next_write {
            write_time(
                &gpu, &vof, &hm, out, t, &output, cart.as_ref(), volume.as_ref(), &alpha_name,
                &mut raw_alpha, &mut raw_u, &mut raw_p,
                turb.as_mut().map(|(t, raws)| (&**t, raws)),
                raw_t.as_mut(),
                monitor.as_ref(),
            )?;
            next_write += write_interval;
        }

        if let Some(interval) = o.restart_write {
            if step % interval == 0 {
                let more = Carried {
                    turb: turb.as_ref().map(|(m, _)| (&**m, ras.as_ref().expect("RAS").selection.model.name())),
                    start: [liquid0, t_first],
                    next_dt: (max_co > 0.0).then_some(dt as Scalar),
                };
                write_restart_checkpoint(&gpu, &vof, &hm, out, mesh_hash, t, &alpha_name, &more, monitor.as_mut())?;
            }
        }

    }
    progress.end();

    if let Some(mon) = monitor.as_mut() {
        mon.flush()?;
    }
    let elapsed = clock.elapsed().as_secs_f64();
    let v1 = vof.phase_volume(&gpu)?;
    let (lo, hi) = vof.alpha_bounds(&gpu)?;

    println!(
        "\n{step} steps to t = {} in {:.2} s ({:.1} steps/s)",
        g(t),
        elapsed,
        step as f64 / elapsed.max(1e-12)
    );
    if let Some((kept, launched)) = vof.step_graphs() {
        println!("CUDA graphs: {kept} recorded and kept, {launched} launched");
    }
    println!(
        "phase volume {} -> {} (relative change {})",
        sci(f64::from(v0), 6),
        sci(f64::from(v1), 6),
        sci(f64::from((v1 - v0) / v0.max(Scalar::MIN_POSITIVE)), 2)
    );
    println!("alpha in [{}, {}]", sci(f64::from(lo), 3), g(f64::from(hi)));
    if let Some(k) = vof.interface_heat(&gpu)? {
        let days = (t - t_first) / 86400.0;
        println!(
            "evaporated {} kg of {} kg of liquid, {} % a day on average; {} kg owed to the next step (SPEC-LIT 20.16)",
            sci(k.evaporated_mass, 6),
            sci(liquid0, 6),
            g(100.0 * k.evaporated_mass / liquid0 / days),
            sci(k.pending_mass, 2)
        );
        // Superheat in the bulk is not converted: there is no nucleation.
        let (a, th) = (gpu.download(&vof.alpha().f)?, vof.superheat().map(|[liquid, _]| gpu.download(liquid)).transpose()?);
        let liquid = a.iter().zip(th.iter().flatten()).take(hm.n_cells).filter(|(a, _)| **a >= 0.5);
        let most = liquid.map(|(_, th)| f64::from(*th)).fold(f64::NEG_INFINITY, f64::max);
        println!("largest T - TSat in a cell of liquid: {} K", g(most));
        if let Some(e) = k.energy {
            if e.broke > 0.0 {
                println!(
                    "the surface broke, for {} s of {}; at the end the liquid loses {} W/kg, {} of it by breaking \
                     (SPEC-LIT 20.17)",
                    g(e.broke),
                    g(e.time),
                    sci(e.loss, 2),
                    sci(e.breaking, 2)
                );
            } else {
                println!("the surface did not break (SPEC-LIT 20.17)");
            }
        }
        if let Some(share) = vof.layer_unseen_share(&gpu)? {
            println!(
                "surface with no liquid near enough to give its strain, taken as 0: {} % (SPEC-LIT 20.17)",
                g(100.0 * share)
            );
        }
    }
    if let (Some(s), Some(a), Some(b)) = (&gas_space, gas_start, vof.gas_space(&gpu)?) {
        println!(
            "gas space: {:.1} Pa at the start, {:.1} at the end; saturation {:.4} and {:.4} K; {:.5e} and {:.5e} kg of gas, at \
             {:.4} K in the mean",
            a.p, b.p, a.t_sat, b.t_sat, a.mass, b.mass, b.t
        );
        if let Some(set) = s.vent {
            let broke = vof.interface_heat(&gpu)?.and_then(|k| k.energy).is_some_and(|e| e.broke > 0.0);
            let (vented, end) = (b.vented, t - t_first);
            if vented > 0.0 && liquid0 > 0.0 {
                println!(
                    "boil-off: {vented:.4e} kg vented at {set:.1} Pa in a run of {} s, {:.3} % of the liquid a day; it holds for this \
                     motion and this age of the layer alone{}",
                    g(end),
                    100.0 * 86400.0 * vented / (liquid0 * end),
                    if broke { "; the surface broke, so it depends on the cells and the step too" } else { "" }
                );
            } else if vented > 0.0 {
                println!("vent: {vented:.4e} kg let out at {set:.1} Pa in a run of {} s", g(end));
            } else {
                println!("vent: shut all the time, the pressure did not pass {set:.1} Pa");
            }
        }
    }
    if let Some(b) = vof.p_rgh_gamg() {
        println!("{}", b.summary());
    }

    if o.do_write {
        write_time(
            &gpu, &vof, &hm, out, t, &output, cart.as_ref(), volume.as_ref(), &alpha_name,
            &mut raw_alpha, &mut raw_u, &mut raw_p,
            turb.as_mut().map(|(t, raws)| (&**t, raws)),
            raw_t.as_mut(),
            monitor.as_ref(),
        )?;
    }

    Ok(())
}

/// The state SPEC-LIT §166's monitor reads after a step (§166.3's table).
fn monitor_view<'a>(vof: &'a Vof<'_>, model: Option<&'a dyn CoupledTurbulence>, alpha_name: &'a str) -> View<'a> {
    let mut scalars = vec![(alpha_name, vof.alpha()), ("p_rgh", vof.p_rgh()), ("rho", vof.rho())];
    scalars.extend(vof.temperature().map(|t| ("T", t)));
    if let Some(model) = model {
        scalars.extend(model.output_fields());
    }
    View {
        u: vof.u(),
        scalars,
        traction: Traction {
            p: Some(&vof.p_rgh().bf),
            full: PressureForm { q: to_dvec3(vof.gravity()), ..PressureForm::plain() },
            solved: PressureForm::plain(),
            // `p_rgh + rho_P g . x_f` is the cell's pressure and its half column.
            column: None,
            rho: Some(&vof.rho().bf),
            mu: Some(&vof.mu().bf),
            mu0: 0.0,
            kinematic: false,
            nut: model.map(|m| &m.nut().bf),
        },
    }
}

/// `<out>/tankHistory.csv` (SPEC-LIT 20.14): one row per step, the first the
/// state the run starts from.
struct TankHistory {
    file: std::fs::File,
    path: PathBuf,
    /// A resumed run whose file already ends in the state it starts from.
    skip_first: bool,
    /// SPEC-LIT 20.16's columns: the liquid at the start, kg, and the time
    /// and the evaporated mass of the row before.
    heat: Option<(f64, f64, f64)>,
    /// SPEC-LIT 20.17's columns: the age's, and those of the liquid's energy.
    aged: [bool; 2],
    /// SPEC-LIT 20.21's columns.
    closed: bool,
}

impl TankHistory {
    /// A new file, or with `resume_at` the file as it stands, its rows after
    /// that time dropped. `heat` is given with InterfaceHeat alone.
    fn open(
        out: &Path,
        resume_at: Option<f64>,
        phase_change: bool,
        heat: Option<(f64, f64, f64)>,
        aged: [bool; 2],
        closed: bool,
    ) -> Result<Self> {
        let path = out.join("tankHistory.csv");
        let io = |source| Error::Io { path: path.display().to_string(), source };
        let mut header = "t,tx,ty,tz,rx,ry,rz,geffx,geffy,geffz,liquidVolume,cx,cy,cz,interfaceArea".to_string();
        if phase_change {
            header.push_str(",liquidMassRate");
        }
        if heat.is_some() {
            header.push_str(",evaporatedMass,liquidHeat,vapourHeat,interfaceAreaLinks,meanHTC,borPerDay");
        }
        if aged[0] {
            header.push_str(",meanLayerAge");
        }
        if aged[1] {
            header.push_str(",energyLoss,breakingLoss,renewalVelocity");
        }
        if closed {
            header.push_str(",p0,TSat,gasMass,gasTemperature,liquidTemperature,ventedMass,ventRate,owedMass");
        }
        let mut text = format!("{header}\n");
        let mut skip_first = false;
        if let Some(t) = resume_at.filter(|_| path.exists()) {
            let old = std::fs::read_to_string(&path).map_err(io)?;
            let mut lines = old.lines();
            if lines.next() != Some(header.as_str()) {
                return Err(Error::Config(format!(
                    "{}: its first line is not this run's \"{header}\", so a resumed run cannot append to it \
                     (SPEC-LIT 20.14); move the file away",
                    path.display()
                )));
            }
            for row in lines {
                let at = row.split(',').next().and_then(|w| w.parse::<f64>().ok());
                // A checkpoint of before OUT-01 has its time in the build's
                // `Scalar`, and so did the row of that time.
                let same = |at: f64| at == t || (f64::from(t as Scalar) == t && at as Scalar == t as Scalar);
                let Some(at) = at.filter(|at| *at <= t || same(*at)) else { continue };
                skip_first = same(at);
                text.push_str(row);
                text.push('\n');
            }
        }
        std::fs::write(&path, text).map_err(io)?;
        let file = std::fs::OpenOptions::new().append(true).open(&path).map_err(io)?;
        println!("tank history: {} (SPEC-LIT 20.14)", path.display());
        Ok(Self { file, path, skip_first, heat, aged, closed })
    }

    fn row(&mut self, gpu: &Gpu, vof: &mut Vof<'_>, motion: Option<&TankMotion>, t: f64) -> Result<()> {
        if std::mem::take(&mut self.skip_first) {
            return Ok(());
        }
        let m = vof.tank_measure(gpu)?;
        let pose = motion.map_or(Pose::default(), |mo| mo.pose(t));
        let geff = vof.motion().map_or(to_dvec3(vof.gravity()), |s| s.g_eff);
        let q = pose.q;
        let mut v = vec![q[0], q[1], q[2], q[3].to_degrees(), q[4].to_degrees(), q[5].to_degrees()];
        v.extend([geff.x, geff.y, geff.z, m.liquid_volume, m.centroid.x, m.centroid.y, m.centroid.z]);
        v.push(m.interface_area);
        v.extend(m.liquid_mass_rate);
        // The shortest text that reads back as the same number.
        let mut line = format!("{t}");
        for x in v {
            line.push_str(&format!(",{x:e}"));
        }
        if let (Some((liquid0, t0, m0)), Some(k)) = (self.heat, vof.interface_heat(gpu)?) {
            // Without a superheat or a surface there is no coefficient.
            let htc = if k.mean_superheat.abs() < 1e-6 || k.area <= 0.0 {
                String::new()
            } else {
                format!("{:e}", k.liquid_heat / (k.area * k.mean_superheat))
            };
            let rate = if t > t0 { (k.evaporated_mass - m0) / (t - t0) } else { 0.0 };
            line.push_str(&format!(
                ",{:e},{:e},{:e},{:e},{htc},{:e}",
                k.evaporated_mass,
                k.liquid_heat,
                k.vapour_heat,
                k.area,
                100.0 * 86400.0 * rate / liquid0
            ));
            if self.aged[0] {
                line.push(',');
                line.push_str(&k.mean_age.map_or(String::new(), |a| format!("{a:e}")));
            }
            if let Some(e) = k.energy {
                line.push_str(&format!(",{:e},{:e},", e.loss, e.breaking));
                // The heat over the level surface, m/s.
                if k.mean_superheat.abs() >= 1e-6 && e.level > 0.0 {
                    let rc = vof.liquid_heat_capacity().unwrap_or(1.0);
                    line.push_str(&format!("{:e}", k.liquid_heat / (rc * e.level * k.mean_superheat)));
                }
            }
            if let Some(s) = vof.gas_space(gpu)?.filter(|_| self.closed) {
                line.push_str(&format!(
                    ",{:e},{:e},{:e},{:e},{:e},{:e},{:e},{:e}",
                    s.p,
                    s.t_sat,
                    s.mass,
                    s.t,
                    s.t_surface + k.mean_superheat,
                    s.vented,
                    if t > t0 { s.vent / (t - t0) } else { 0.0 },
                    k.pending_mass
                ));
            }
            self.heat = Some((liquid0, t, k.evaporated_mass));
        }
        line.push('\n');
        self.file
            .write_all(line.as_bytes())
            .map_err(|source| Error::Io { path: self.path.display().to_string(), source })
    }
}

/// The share of a step below which what is left of the run is no step of its
/// own but goes with the one before it (SPEC-LIT 20.19).
const REST: f64 = 0.01;

/// What the rounding of a sum of steps leaves between the clock and `end`.
fn no_time(end: f64) -> f64 {
    1e-12 * end.max(1.0)
}

/// The step from `t`: `dt`, or what is left to `end` where `dt` would pass it
/// or leave less than [`REST`] of a step.
fn step_towards(end: f64, t: f64, dt: f64) -> f64 {
    let rest = end - (t + dt);
    if rest < 0.0 || (rest > no_time(end) && rest < REST * dt) {
        end - t
    } else {
        dt
    }
}

/// [`Vof::heat_state`]'s four fields in a checkpoint (SPEC-LIT 20.16).
const HEAT_FIELDS: [&str; 4] = ["superheatLiquid", "superheatGas", "superheatT", "massOwed"];

/// [`Vof::layer_age`] in a checkpoint (SPEC-LIT 20.17).
const LAYER_AGE: &str = "layerAge";
/// [`Vof::layer_budget`] beside it.
const LAYER_BUDGET: &str = "layerBudget";
/// [`Vof::liquid_energy`], with `renewal breaking` alone. `liquidEnergy` of
/// older checkpoints was a balance of the liquid alone, and is not read.
const FLUIDS_ENERGY: &str = "fluidsEnergy";
/// [`Vof::gas_state`], and [`Vof::buoyancy_levels`] (SPEC-LIT 20.21).
const GAS_SPACE: &str = "gasSpace";
const GAS_LAYER_AGE: &str = "gasLayerAge";
const BUOYANCY_LEVELS: &str = "buoyancyLevels";

/// A checkpoint of a run with a phase change model has a field of this name
/// and the model's, holding [`Ledger`]; one of a turbulent run names its
/// closure in `nut`'s ([`nut_field`]). SPEC-LIT 20.6, 20.8.
const PHASE_CHANGE_TAG: &str = "phaseChangeModel ";

fn nut_field(model: &str) -> String {
    format!("nut {model}")
}

/// SPEC-LIT 20.16, kg: evaporated, the heat used over `L`, the liquid of the
/// run's start; and the time of that start, s. The first run's, and zeros but
/// for the last two without InterfaceHeat.
#[derive(Default)]
struct Ledger([f64; 4]);

impl Ledger {
    fn of(rd: &RestartData) -> Option<Self> {
        let f = rd.fields.iter().find(|f| f.name.starts_with(PHASE_CHANGE_TAG))?;
        let mut v = [0.0; 4];
        v.iter_mut().zip(f.internal.iter().chain(&f.boundary)).for_each(|(v, x)| *v = *x);
        Some(Self(v))
    }
}

/// A field of the checkpoint that holds a few numbers, in f64: the first of
/// its cells, then of its faces.
fn restart_numbers(name: String, values: &[f64], hm: &HostMesh) -> RestartField {
    let mut internal = values.to_vec();
    internal.resize(internal.len().max(hm.n_cells + hm.n_boundary_faces), 0.0);
    let boundary = internal[hm.n_cells..][..hm.n_boundary_faces].to_vec();
    internal.truncate(hm.n_cells);
    RestartField { name, kind: FieldKind::CellScalar, internal, boundary }
}

/// The first `N` of [`restart_numbers`].
fn restart_values<const N: usize>(f: &RestartField) -> [f64; N] {
    let mut all = f.internal.iter().chain(&f.boundary);
    std::array::from_fn(|_| all.next().copied().unwrap_or(0.0))
}

/// What this case would read from a checkpoint and does not find there, or
/// finds written by another model, refused by name before the first step.
fn refuse_foreign_checkpoint(
    rd: &RestartData,
    energy: bool,
    phase_change: Option<&PhaseChangeModel>,
    ras: Option<&VofRas>,
    [closed, buoyancy]: [bool; 2],
) -> Result<()> {
    if !closed && find_restart_field(rd, GAS_SPACE).is_ok() {
        return Err(Error::Config(
            "restart file: it was written by a run of a closed tank, and this case states no gasSpace; go on with the one that \
             wrote it (SPEC-LIT 20.21)"
                .into(),
        ));
    }
    let tagged = |tag: &str| rd.fields.iter().find_map(|f| f.name.strip_prefix(tag));
    let of = |what: &str, wrote: Option<&str>, runs: Option<&str>| {
        if wrote == runs || wrote.is_none() {
            return Ok(());
        }
        Err(Error::Config(format!(
            "restart file: it was written by a run with {what} {}, and this case runs {}; go on with the model that \
             wrote it (SPEC-LIT 20.6, 20.8)",
            wrote.unwrap_or_default(),
            runs.map_or("without one".to_string(), |r| format!("{what} {r}")),
        )))
    };
    let (pc, model) = (phase_change.map(PhaseChangeModel::name), ras.map(|r| r.selection.model.name()));
    of("phaseChangeModel", tagged(PHASE_CHANGE_TAG), pc)?;
    of("turbulence model", tagged("nut "), model)?;
    let mut needs: Vec<String> = Vec::new();
    needs.extend(energy.then(|| "T".to_string()));
    needs.extend(pc.map(|name| format!("{PHASE_CHANGE_TAG}{name}")));
    if let Some(PhaseChangeModel::InterfaceHeat { layer, .. }) = phase_change {
        needs.extend(HEAT_FIELDS.map(String::from));
        if let SurfaceLayer::Age { renewal, .. } = layer {
            needs.extend([LAYER_AGE, LAYER_BUDGET].map(String::from));
            needs.extend((*renewal == Some(Renewal::Breaking)).then(|| FLUIDS_ENERGY.to_string()));
        }
    }
    needs.extend([GAS_SPACE, GAS_LAYER_AGE].iter().filter(|_| closed).map(|f| f.to_string()));
    needs.extend(buoyancy.then(|| BUOYANCY_LEVELS.to_string()));
    if let (Some(r), Some(model)) = (ras, model) {
        needs.extend(["k".to_string(), r.dissipation().to_string(), nut_field(model)]);
    }
    needs.iter().try_for_each(|f| find_restart_field(rd, f).map(|_| ()))
}

/// What a checkpoint holds beyond the seven fields every run writes.
struct Carried<'a> {
    /// The closure, and the name the case selects it by.
    turb: Option<(&'a dyn CoupledTurbulence, &'static str)>,
    /// [`Ledger`]'s last two.
    start: [f64; 2],
    /// The step an adaptive run takes next.
    next_dt: Option<Scalar>,
}

/// Everything one restart interval needs: `alpha`, `U`, `p_rgh` and `phi`,
/// including their boundary face values (`phi`'s in particular, since a
/// `SurfaceScalar` restart field's boundary array is `phi.bf` itself, not a
/// per-patch `PatchFieldSpec`). See `common::restart_scalar` and friends.
/// Then `more`, after them, with `T` and the phase change model's own state.
#[allow(clippy::too_many_arguments)]
fn write_restart_checkpoint(
    gpu: &Gpu,
    vof: &Vof<'_>,
    hm: &HostMesh,
    case: &Path,
    mesh_hash: u64,
    t: f64,
    alpha_name: &str,
    more: &Carried<'_>,
    monitor: Option<&mut Monitor>,
) -> Result<()> {
    let alpha_i = gpu.download(&vof.alpha().f)?;
    let alpha_b = gpu.download(&vof.alpha().bf)?;
    let u_i = gpu.download(&vof.u().f)?;
    let u_b = gpu.download(&vof.u().bf)?;
    let p_i = gpu.download(&vof.p_rgh().f)?;
    let p_b = gpu.download(&vof.p_rgh().bf)?;
    let phi_i = gpu.download(&vof.phi().f)?;
    let phi_b = gpu.download(&vof.phi().bf)?;
    // The Zalesak-limited advective fluxes `solve_alpha` last produced, and
    // the density level the momentum ddt is differenced against - not part
    // of the case's own fields, but load-bearing state a restart loses
    // silently otherwise. See `Vof::alpha_phi_mut`'s doc.
    let aphi_i = gpu.download(&vof.alpha_phi().f)?;
    let aphi_b = gpu.download(&vof.alpha_phi().bf)?;
    let rphi_i = gpu.download(&vof.rho_phi().f)?;
    let rphi_b = gpu.download(&vof.rho_phi().bf)?;
    let rho0 = gpu.download(vof.rho_old())?;

    let p0 = mean(&p_i);
    let mut data = restart_shell(mesh_hash, t, p0, hm);
    data.fields.push(restart_scalar(alpha_name, &alpha_i, &alpha_b));
    data.fields.push(restart_vector("U", &u_i, &u_b));
    data.fields.push(restart_scalar("p_rgh", &p_i, &p_b));
    data.fields.push(restart_surface("phi", &phi_i, &phi_b));
    data.fields.push(restart_surface("alphaPhi", &aphi_i, &aphi_b));
    data.fields.push(restart_surface("rhoPhi", &rphi_i, &rphi_b));
    // `rho0` has no natural boundary array (it is a plain cell buffer, not a
    // `GpuScalarField`) - padded with zeros to satisfy the `CellScalar`
    // layout; never read back on the boundary side.
    let no_faces = vec![0.0 as Scalar; hm.n_boundary_faces];
    data.fields.push(restart_scalar("rho0", &rho0, &no_faces));
    let whole = |name: &str, f: &GpuScalarField| -> Result<RestartField> {
        Ok(restart_scalar(name, &gpu.download(&f.f)?, &gpu.download(&f.bf)?))
    };
    if let Some(tf) = vof.temperature() {
        data.fields.push(whole("T", tf)?);
    }
    let heat = vof.heat_state();
    if let Some(pc) = vof.phase_change() {
        let [evaporated, used] = heat.as_ref().map_or([0.0; 2], |(_, totals)| *totals);
        let ledger = [evaporated, used, more.start[0], more.start[1]];
        data.fields.push(restart_numbers(format!("{PHASE_CHANGE_TAG}{}", pc.name()), &ledger, hm));
    }
    if let Some((fields, _)) = heat {
        for (name, f) in HEAT_FIELDS.iter().zip(fields) {
            data.fields.push(restart_scalar(name, &gpu.download(f)?, &no_faces));
        }
    }
    if let Some(age) = vof.layer_age() {
        data.fields.push(restart_scalar(LAYER_AGE, &gpu.download(age)?, &no_faces));
        let budget = vof.layer_budget(gpu)?.expect("an age has a budget");
        data.fields.push(restart_numbers(LAYER_BUDGET.to_string(), &[budget], hm));
        if let Some(e) = vof.liquid_energy(gpu)? {
            data.fields.push(restart_numbers(FLUIDS_ENERGY.to_string(), &e.numbers(), hm));
        }
    }
    if let Some((state, age)) = vof.gas_state(gpu)? {
        data.fields.push(restart_numbers(GAS_SPACE.to_string(), &state.numbers(), hm));
        data.fields.push(restart_scalar(GAS_LAYER_AGE, &gpu.download(age)?, &no_faces));
    }
    if let Some(level) = vof.buoyancy_levels() {
        data.fields.push(restart_numbers(BUOYANCY_LEVELS.to_string(), &level, hm));
    }
    if let Some((model, selected)) = more.turb {
        for (name, f) in model.output_fields() {
            let name = if name == "nut" { nut_field(selected) } else { name.to_string() };
            data.fields.push(whole(&name, f)?);
        }
    }
    if let Some(dt) = more.next_dt {
        data.fields.push(restart_numbers("deltaT".to_string(), &[f64::from(dt)], hm));
    }
    if let Some(mon) = monitor {
        data.fields.extend(mon.restart_fields(gpu, hm)?);
    }

    let path = case.join("restart.mcr");
    restart::write_restart(&path, &data)?;
    println!(
        "  restart checkpoint written to {} (t = {}, p0 = {})",
        path.display(),
        g(t),
        sci(f64::from(p0), 3)
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_time(
    gpu: &Gpu,
    vof: &Vof<'_>,
    hm: &HostMesh,
    case: &Path,
    t: f64,
    output: &[OutputFormat],
    cart: Option<&ofgpu::io::CartesianInfo>,
    volume: Option<&ofgpu::io::VolumeTarget>,
    alpha_name: &str,
    raw_alpha: &mut ofgpu::io::fields::RawScalarField,
    raw_u: &mut ofgpu::io::fields::RawVectorField,
    raw_p: &mut ofgpu::io::fields::RawScalarField,
    // SPEC-LIT 20.6: the model and its `0/` templates (k, the dissipation
    // field, nut), written after alpha, U and p_rgh; `None` for a laminar run.
    turb: Option<(&dyn CoupledTurbulence, &mut Vec<(&'static str, RawScalarField)>)>,
    // SPEC-LIT 20.7: `T`'s `0/` template, written after every field above;
    // `None` without the energy equation.
    raw_t: Option<&mut RawScalarField>,
    // SPEC-LIT §166.6: the averages, written last.
    monitor: Option<&Monitor>,
) -> Result<()> {
    let t = t as Scalar;
    let name = format_time_name(t);

    harvest_scalar_field(gpu, raw_alpha, vof.alpha(), hm)?;
    harvest_vector_field(gpu, raw_u, vof.u(), hm)?;
    harvest_scalar_field(gpu, raw_p, vof.p_rgh(), hm)?;

    let raws: &[(&'static str, RawScalarField)] = match turb {
        Some((model, raws)) => {
            for (fname, raw) in raws.iter_mut() {
                let f = model
                    .output_fields()
                    .into_iter()
                    .find(|(n, _)| n == fname)
                    .map(|(_, f)| f)
                    .ok_or_else(|| Error::Config(format!("ofgpu-vof: the model has no {fname} field")))?;
                harvest_scalar_field(gpu, raw, f, hm)?;
            }
            &raws[..]
        }
        None => &[],
    };
    let raw_t: Option<&RawScalarField> = match raw_t {
        Some(raw) => {
            let t = vof.temperature().ok_or_else(|| {
                Error::Config("ofgpu-vof: a T template without the energy equation (SPEC-LIT 20.7)".into())
            })?;
            harvest_scalar_field(gpu, raw, t, hm)?;
            Some(&*raw)
        }
        None => None,
    };

    // One seam call per requested format, replacing what used to be three
    // scattered `fields::write_*` sites - see `ofgpu::io::writer`.
    let mut foam_fields = vec![
        ofgpu::io::FoamField::scalar(alpha_name, raw_alpha),
        ofgpu::io::FoamField::vector("U", raw_u),
        ofgpu::io::FoamField::scalar("p_rgh", raw_p),
    ];
    let mut vis_fields = vec![
        ofgpu::io::OutputField::scalar(alpha_name, &raw_alpha.internal),
        ofgpu::io::OutputField::vector("U", &raw_u.internal),
        ofgpu::io::OutputField::scalar("p_rgh", &raw_p.internal),
    ];
    for (fname, raw) in raws {
        foam_fields.push(ofgpu::io::FoamField::scalar(fname, raw));
        vis_fields.push(ofgpu::io::OutputField::scalar(fname, &raw.internal));
    }
    if let Some(raw) = raw_t {
        foam_fields.push(ofgpu::io::FoamField::scalar("T", raw));
        vis_fields.push(ofgpu::io::OutputField::scalar("T", &raw.internal));
    }
    let averages = ofgpu::monitor::averages_of(monitor, gpu, hm)?;
    averages.push(&mut foam_fields, &mut vis_fields);
    let ctx = ofgpu::io::WriteCtx {
        time: t,
        step: 0,
        name: &name,
        mesh: hm,
        cart,
        vox: volume.and_then(|v| v.vox()),
        fields: &vis_fields,
        foam: &foam_fields,
    };
    let mut writers = build_writers(case, "vof", output, ofgpu::io::nvdb::Precision::F32)?;
    for w in &mut writers {
        w.write_step(&ctx)?;
    }

    println!("  written to {}", case.join(&name).display());
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();

    let o = match parse(&args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("ofgpu-vof: {e}");
            return ExitCode::from(2);
        }
    };

    match run(&o) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("\nofgpu-vof: {e}");
            ExitCode::from(1)
        }
    }
}

// ==========================================================================
//  Tests - SPEC-LIT 13.4.1's standing requirement
// ==========================================================================
//
// Named `vof_tests` rather than `tests` because `common/mod.rs` is included
// by `#[path]` and already contributes a `tests` module to this crate.
//
// Before this sweep `VofControls::from_case` read nine entries and this
// driver read `controlDict` for three more; everything else a two-phase case
// can write - `gradSchemes` in its entirety, `laplacianSchemes`, the
// `bounded` prefix on the momentum convection, `ddtSchemes`,
// `nOuterCorrectors`, `relaxationFactors/fields/p_rgh`, `residualControl`,
// `adjustTimeStep`/`maxCo`, and every entry a case wrote in a `SIMPLE` or
// `PISO` dictionary rather than a `PIMPLE` one - parsed perfectly and
// reached nothing.

#[cfg(test)]
mod vof_tests {
    use super::*;
    use common::knobs::{apply, assert_none_inert, scratch_dir, written_time_dirs, Knob, NO_PRE};
    use ofgpu::blockgen::{write_case, CaseKind};

    /// OUT-01 (SPEC-LIT 20.19): the clock of a run of fixed steps, as the
    /// loop keeps it. A million steps are a million, and at `n dt` to 1e-10 of
    /// it; what is left over is a step where it is one.
    #[test]
    fn the_clock_takes_the_steps_it_is_given() {
        let march = |end: f64, dt: f64| {
            let (mut t, mut n, mut last) = (0.0, 0u64, 0.0);
            while t < end - no_time(end) {
                last = step_towards(end, t, dt);
                t += last;
                n += 1;
            }
            (n, t, last)
        };
        for dt in [2e-4, 1e-3, 0.1, 1.0 / 3.0] {
            let end = 1e6 * dt;
            let (n, t, last) = march(end, dt);
            assert_eq!(n, 1_000_000, "dt {dt}");
            assert!(((t - end) / end).abs() < 1e-10 && ((last - dt) / dt).abs() < 1e-3, "dt {dt}: {t} {last}");
        }
        assert_eq!(march(0.1005, 0.001).0, 101);
        assert_eq!(march(0.100_005, 0.001).0, 100, "half a hundredth of a step is none");
        assert_eq!(march(0.100_02, 0.001).0, 101);
        assert_eq!(march(1e-4, 1e-3), (1, 1e-4, 1e-4), "the end before the first step's");
    }

    fn argv(v: &[&str]) -> Vec<String> {
        std::iter::once("ofgpu-vof".to_string())
            .chain(v.iter().map(|s| (*s).to_string()))
            .collect()
    }

    fn dam_break(tag: &str) -> PathBuf {
        let dir = scratch_dir(tag);
        let case = dir.join("case");
        write_case(&case, CaseKind::DamBreak, 20, 30, 1).expect("generate the damBreak case");
        case
    }

    /// Build a fresh case, apply `k` if `side` is set, run `ofgpu-vof`'s own
    /// `parse` + `run`, and return every TIME DIRECTORY it wrote.
    ///
    /// Deliberately not `written_state(&case)`: the case root also holds the
    /// dictionaries the knob edits, so comparing it would compare the knob
    /// with itself.
    fn run_knob(k: &Knob, side: bool, tag: &str) -> Vec<(String, String)> {
        let case = dam_break(tag);
        apply(&case, k, side);

        let args = argv(&[
            case.to_string_lossy().as_ref(),
            "-endTime",
            "0.004",
            "-deltaT",
            "0.0005",
            "-reportEvery",
            "1000",
        ]);
        let o = parse(&args).expect("the knob command line must parse");
        run(&o).expect("the knob case must run");

        let out = written_time_dirs(&case);
        assert!(!out.is_empty(), "the run wrote nothing to compare");
        out
    }

    /// **The standing test SPEC-LIT 13.4.1 requires of every setting this
    /// driver claims to honour.**
    ///
    /// `gradSchemes/grad(p_rgh)`, `laplacianSchemes` and `snGradSchemes` are
    /// absent for 13.4.1's one admissible reason: §2.4's correction is
    /// `k = Sf - |Sf|^2/(Sf.d) d`, identically zero on the rectangular
    /// Cartesian box `blockgen` builds, so the entries that scale it cannot
    /// change a single bit here whatever the reader does. They are asserted
    /// on `VofControls` instead, in
    /// `the_pressure_gradient_and_the_laplacian_entry_reach_the_controls`.

    /// What the two sides of the §39.6 regression gate may be compared on.
    ///
    /// The knob edits `0/alpha.water`'s patch TYPE, and this driver writes
    /// the type back out with the solution, so the two runs' `alpha` files
    /// differ by the knob itself whatever the solver did - and by more than
    /// the token, because the writer emits a `value` list for a
    /// `constantAlphaContactAngle` patch and not for a `zeroGradient` one.
    /// Comparing them raw would compare the knob with itself, which is the
    /// failure `written_time_dirs` warns about one level up.
    ///
    /// So `alpha.water` is compared on its INTERNAL field alone, and every
    /// other written file - `U`, `p_rgh`, `phi` - in full, boundary values
    /// included. Those are what carry the physics a wrong contact angle would
    /// change, and none of them is touched by the knob.
    fn solution_only(files: Vec<(String, String)>) -> Vec<(String, String)> {
        files
            .into_iter()
            .map(|(name, text)| {
                if name.ends_with("alpha.water") {
                    let cut = text.find("boundaryField").unwrap_or(text.len());
                    (name, text[..cut].to_string())
                } else {
                    (name, text)
                }
            })
            .collect()
    }

    /// **SPEC-LIT §39.6's regression gate, end to end.**
    ///
    /// `theta = 90` is what the pre-§39 solver applied to every wall - it is
    /// what `n_hat . Sf = 0` MEANS. So a case that names
    /// `constantAlphaContactAngle; theta0 90;` on every wall must write
    /// exactly what a case that names `zeroGradient` writes, BIT FOR BIT.
    ///
    /// This is the test the `cos(pi/2)` trap breaks. `cos(pi/2)` in double
    /// precision is `6.123233995736766e-17`; `|Sf|` times that is far too
    /// small to see in a plot and far too large to be nothing, so a solver
    /// that wrote `|Sf| cos(theta)` unconditionally would move every recorded
    /// VOF measurement and no test would say why. Two guards stop it - the
    /// `enabled` flag in `vofFaceUnitNormalBoundary` and the exact-90 case in
    /// `contact_angle::cos_deg` - and this is what proves BOTH of them,
    /// through the driver, on a real dam break.
    #[test]
    fn a_ninety_degree_contact_angle_is_bit_identical_to_no_model() {
        if Gpu::new(0).is_err() {
            return;
        }
        let k = Knob {
            label: "0/alpha.water theta0 90",
            file: "0/alpha.water",
            from: "    leftWall\n    {\n        type            zeroGradient;\n    }\n    lowerWall\n    {\n        type            zeroGradient;\n    }\n    rightWall\n    {\n        type            zeroGradient;\n    }",
            to: "    leftWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          90;\n    }\n    lowerWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          90;\n    }\n    rightWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          90;\n    }",
            pre: NO_PRE,
        };
        let none = solution_only(run_knob(&k, false, "ca90a"));
        let ninety = solution_only(run_knob(&k, true, "ca90b"));
        assert_eq!(
            none, ninety,
            "a contact angle of ninety degrees is the no-wall-adhesion angle the \
             solver applied before SPEC-LIT 39, so the two runs must be \
             bit-identical - cos(pi/2) is 6.1e-17 and not zero, and this is what \
             catches a kernel that forgot to special-case it (SPEC-LIT 39.6)"
        );
    }

    /// And the same pair with a real angle must NOT be bit-identical, or the
    /// test above would pass for a model that is simply never called.
    #[test]
    fn a_forty_five_degree_contact_angle_is_not_bit_identical_to_no_model() {
        if Gpu::new(0).is_err() {
            return;
        }
        let k = Knob {
            label: "0/alpha.water theta0 45",
            file: "0/alpha.water",
            from: "    leftWall\n    {\n        type            zeroGradient;\n    }\n    lowerWall\n    {\n        type            zeroGradient;\n    }\n    rightWall\n    {\n        type            zeroGradient;\n    }",
            to: "    leftWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          45;\n    }\n    lowerWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          45;\n    }\n    rightWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          45;\n    }",
            pre: NO_PRE,
        };
        assert_ne!(
            solution_only(run_knob(&k, false, "ca45a")),
            solution_only(run_knob(&k, true, "ca45b")),
            "a 45-degree contact angle wrote the same fields as no model at all"
        );
    }

    /// **SPEC-LIT 120.7's driver gate.** The atmosphere is where a VOF case
    /// names a buoyant pressure condition, and the knob turns the case's own
    /// `fixedValue` of a static `p uniform 0` into `prghPressure` of the same
    /// static `p`: (120.7b) writes `p - rho_f (g . x_f)` there, which is NOT
    /// 0 unless the patch sits on the `g . x = 0` plane - so the two runs'
    /// `p_rgh` levels differ, and both must run to the end without a refusal.
    /// The refusals by name are `tests/bc_buoyant_pressure.rs`'s.
    #[test]
    fn prgh_pressure_on_the_atmosphere_changes_what_the_run_writes() {
        if Gpu::new(0).is_err() {
            return;
        }
        let k = Knob {
            label: "0/p_rgh atmosphere prghPressure",
            file: "0/p_rgh",
            from: "    atmosphere\n    {\n        type            fixedValue;\n        value           uniform 0;\n    }",
            to: "    atmosphere\n    {\n        type            prghPressure;\n        p               uniform 0;\n    }",
            pre: NO_PRE,
        };
        assert_ne!(
            solution_only(run_knob(&k, false, "prghaa")),
            solution_only(run_knob(&k, true, "prghab")),
            "prghPressure on the atmosphere wrote the same run as a plain \
             fixedValue of the same static pressure"
        );
    }

    /// **SPEC-LIT 120.14's driver gate.** This driver passes
    /// `BcInputs::vof_family` and runs `Vof::refresh_vof_family` every step,
    /// so a VOF-family name in a case is read and run, not refused. The knob
    /// turns the atmosphere's `fixedValue 0` into (120.14d): the face is in
    /// the AIR, so `fr = alpha_f = 0` and the patch is zero-gradient - the
    /// level is no longer fixed there, and the run writes something else.
    /// The closed forms, the refusals and the gates are
    /// `tests/bc_vof_family.rs`'s.
    #[test]
    fn phase_hydrostatic_pressure_on_the_atmosphere_changes_what_the_run_writes() {
        if Gpu::new(0).is_err() {
            return;
        }
        let k = Knob {
            label: "0/p_rgh atmosphere phaseHydrostaticPressure",
            file: "0/p_rgh",
            from: "    atmosphere\n    {\n        type            fixedValue;\n        value           uniform 0;\n    }",
            to: "    atmosphere\n    {\n        type            phaseHydrostaticPressure;\n        rho             1000;\n        pRefValue       0;\n        pRefPoint       (0 0 0);\n        value           uniform 0;\n    }",
            pre: NO_PRE,
        };
        assert_ne!(
            solution_only(run_knob(&k, false, "phhaa")),
            solution_only(run_knob(&k, true, "phhab")),
            "phaseHydrostaticPressure on the dry atmosphere wrote the same run \
             as a fixedValue level"
        );
    }

    #[test]
    fn every_wired_setting_changes_what_the_run_writes() {
        if Gpu::new(0).is_err() {
            return;
        }

        let cases: Vec<Knob> = vec![
            Knob {
                label: "divSchemes/div(rhoPhi,U)",
                file: "system/fvSchemes",
                from: "div(rhoPhi,U)    Gauss upwind;",
                to: "div(rhoPhi,U)    Gauss linear;",
                pre: NO_PRE,
            },
            // The interface normal reads `grad(alpha.water)` on every step,
            // unconditionally (§20.1/§20.4), so this knob turns ONE entry.
            Knob {
                label: "gradSchemes/grad(alpha.water)",
                file: "system/fvSchemes",
                from: "gradSchemes\n{\n    default         Gauss linear;\n}",
                to: "gradSchemes\n{\n    default         Gauss linear;\n    grad(alpha.water) cellLimited Gauss linear 1;\n}",
                pre: NO_PRE,
            },
            // `grad(U)` is read only by a scheme that carries a deferred
            // correction, so the knob turns the convection entry with it.
            Knob {
                label: "gradSchemes/grad(U)",
                file: "system/fvSchemes",
                from: "gradSchemes\n{\n    default         Gauss linear;\n}\n\ndivSchemes\n{\n    default         none;\n// The convecting flux of the two-phase momentum equation is the MASS\n// flux rhoPhi (SPEC-LIT S20.3), and it is not phi.\n    div(rhoPhi,U)    Gauss upwind;",
                to: "gradSchemes\n{\n    default         Gauss linear;\n    grad(U)         cellLimited Gauss linear 1;\n}\n\ndivSchemes\n{\n    default         none;\n    div(rhoPhi,U)    Gauss linearUpwind grad(U);",
                pre: NO_PRE,
            },
            Knob {
                label: "PIMPLE/nCorrectors",
                file: "system/fvSolution",
                from: "    nCorrectors     3;",
                to: "    nCorrectors     1;",
                pre: NO_PRE,
            },
            Knob {
                label: "PIMPLE/momentumPredictor",
                file: "system/fvSolution",
                from: "    momentumPredictor yes;",
                to: "    momentumPredictor no;",
                pre: NO_PRE,
            },
            // 0.01 rather than a round fraction of 0.5: over the four
            // 0.5 ms steps this test runs, the released column reaches an
            // alpha Courant number of about 0.024, so anything above that is
            // below BOTH limits and one sub-cycle satisfies them equally -
            // the pair would be bit-identical for a reason that has nothing
            // to do with whether the entry is read. 0.01 forces three
            // sub-cycles, comfortably inside maxAlphaSubCycles.
            Knob {
                label: "PIMPLE/maxAlphaCo",
                file: "system/fvSolution",
                from: "    maxAlphaCo      0.5;",
                to: "    maxAlphaCo      0.01;",
                pre: NO_PRE,
            },
            // SPEC-LIT 39. The contact angle is the only wall setting an
            // `alpha` file can carry, and before 39 the solver had no model
            // for it at all: `vofFaceUnitNormalBoundary` wrote a literal zero
            // on every wall face, which IS ninety degrees. Two knobs, because
            // a reader can wire the condition and still drop the angle.
            Knob {
                label: "0/alpha.water walls constantAlphaContactAngle",
                file: "0/alpha.water",
                from: "    leftWall\n    {\n        type            zeroGradient;\n    }\n    lowerWall\n    {\n        type            zeroGradient;\n    }\n    rightWall\n    {\n        type            zeroGradient;\n    }",
                to: "    leftWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          45;\n    }\n    lowerWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          45;\n    }\n    rightWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          45;\n    }",
                pre: NO_PRE,
            },
            // The SAME condition on both sides, differing in one angle. The
            // condition goes in through `pre`, so the pair differs in
            // leftWall's `theta0` alone.
            Knob {
                label: "0/alpha.water theta0",
                file: "0/alpha.water",
                from: "        type            constantAlphaContactAngle;\n        theta0          45;",
                to: "        type            constantAlphaContactAngle;\n        theta0          135;",
                pre: ("0/alpha.water", "    leftWall\n    {\n        type            zeroGradient;\n    }\n    lowerWall\n    {\n        type            zeroGradient;\n    }\n    rightWall\n    {\n        type            zeroGradient;\n    }", "    leftWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          45;\n    }\n    lowerWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          45;\n    }\n    rightWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          45;\n    }"),
            },
            // Static against dynamic, on the lowerWall - where the surge
            // front runs, so there is a contact line actually moving for the
            // correlation to see. Anchored on the patch NAME because `edit`
            // replaces the first match and leftWall comes first in the file.
            Knob {
                label: "0/alpha.water dynamicAlphaContactAngle",
                file: "0/alpha.water",
                from: "    lowerWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          45;\n    }",
                to: "    lowerWall\n    {\n        type            dynamicAlphaContactAngle;\n        theta0          45;\n        correlation     JiangOhSlattery;\n    }",
                pre: ("0/alpha.water", "    leftWall\n    {\n        type            zeroGradient;\n    }\n    lowerWall\n    {\n        type            zeroGradient;\n    }\n    rightWall\n    {\n        type            zeroGradient;\n    }", "    leftWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          45;\n    }\n    lowerWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          45;\n    }\n    rightWall\n    {\n        type            constantAlphaContactAngle;\n        theta0          45;\n    }"),
            },
            Knob {
                label: "PIMPLE/nAlphaLimiterIters",
                file: "system/fvSolution",
                from: "    nAlphaLimiterIters 3;",
                to: "    nAlphaLimiterIters 0;",
                pre: NO_PRE,
            },
            Knob {
                label: "PIMPLE/cAlpha",
                file: "system/fvSolution",
                from: "    cAlpha          1;",
                to: "    cAlpha          0;",
                pre: NO_PRE,
            },
            // T20-VOF-01. The released column needs one sub-cycle (see
            // maxAlphaCo above), so a prescribed three is a different run.
            Knob {
                label: "solvers/alpha.water/nAlphaSubCycles",
                file: "system/fvSolution",
                from: "solvers\n{\n",
                to: "solvers\n{\n    alpha.water\n    {\n        nAlphaSubCycles 3;\n    }\n",
                pre: NO_PRE,
            },
            Knob {
                label: "PIMPLE/nAlphaSubCycles",
                file: "system/fvSolution",
                from: "    nAlphaLimiterIters 3;\n",
                to: "    nAlphaLimiterIters 3;\n    nAlphaSubCycles 3;\n",
                pre: NO_PRE,
            },
            // SPEC-LIT 20.15 (SLO-01b): gravity at the interface.
            Knob {
                label: "PIMPLE/interfaceGravity",
                file: "system/fvSolution",
                from: "    nAlphaLimiterIters 3;\n",
                to: "    nAlphaLimiterIters 3;\n    interfaceGravity sharp;\n",
                pre: NO_PRE,
            },
            // The alpha-dictionary spellings of two `<algo>` entries; the
            // `<algo>` one goes in `pre`, so the pair differs in one entry.
            Knob {
                label: "solvers/alpha.water/nLimiterIter",
                file: "system/fvSolution",
                from: "solvers\n{\n",
                to: "solvers\n{\n    alpha.water\n    {\n        nLimiterIter 0;\n    }\n",
                pre: ("system/fvSolution", "    nAlphaLimiterIters 3;\n", ""),
            },
            Knob {
                label: "solvers/alpha.water/cAlpha",
                file: "system/fvSolution",
                from: "solvers\n{\n",
                to: "solvers\n{\n    alpha.water\n    {\n        cAlpha 0;\n    }\n",
                pre: ("system/fvSolution", "    cAlpha          1;\n", ""),
            },
            Knob {
                label: "relaxationFactors/equations/U",
                file: "system/fvSolution",
                from: "        U               1;",
                to: "        U               0.4;",
                pre: NO_PRE,
            },
            Knob {
                label: "solvers/p_rgh/tolerance",
                file: "system/fvSolution",
                from: "        tolerance       1e-09;\n        relTol          0.001;",
                to: "        tolerance       1e-02;\n        relTol          0.5;",
                pre: NO_PRE,
            },
            // SPEC-LIT 20.10 (T20-VOF-07): p_rgh by the native GAMG on a
            // backend of its own. The p_rgh block comes before U's, and U
            // takes `diagonal`, so the match is p_rgh's.
            Knob {
                label: "solvers/p_rgh/solver GAMG",
                file: "system/fvSolution",
                from: "        solver          PBiCGStab;\n        preconditioner  DIC;",
                to: "        solver          GAMG;",
                pre: NO_PRE,
            },
            // SPEC-LIT 20.18 (SPD-01): the V-cycle of a Cartesian box.
            Knob {
                label: "solvers/p_rgh/preconditioner cartesianMG",
                file: "system/fvSolution",
                from: "        solver          PBiCGStab;\n        preconditioner  DIC;",
                to: "        solver          PCG;\n        preconditioner  cartesianMG;",
                pre: NO_PRE,
            },
            Knob {
                label: "solvers/p_rgh/smoother",
                file: "system/fvSolution",
                from: "        solver          GAMG;",
                to: "        solver          GAMG;\n        smoother        l1Jacobi;",
                pre: (
                    "system/fvSolution",
                    "        solver          PBiCGStab;\n        preconditioner  DIC;",
                    "        solver          GAMG;",
                ),
            },
            // SPEC-LIT 20.11 (T20-VOF-08): the outer loop and backward.
            Knob {
                label: "PIMPLE/nOuterCorrectors",
                file: "system/fvSolution",
                from: "    nCorrectors     3;",
                to: "    nCorrectors     3;\n    nOuterCorrectors 2;",
                pre: NO_PRE,
            },
            Knob {
                label: "ddtSchemes/default",
                file: "system/fvSchemes",
                from: "ddtSchemes\n{\n    default         Euler;\n}",
                to: "ddtSchemes\n{\n    default         backward;\n}",
                pre: NO_PRE,
            },
            // The whole algorithm dictionary under its OTHER legal name.
            // `AlgorithmControls::read` accepts all three; this module used
            // to look up the literal `PIMPLE/...` strings, so every entry
            // below moved to `PISO` fell back to `VofControls::default()`.
            Knob {
                label: "the algorithm dictionary spelled PISO rather than PIMPLE",
                file: "system/fvSolution",
                from: "PIMPLE\n{\n    momentumPredictor yes;\n    nCorrectors     3;",
                to: "PISO\n{\n    momentumPredictor no;\n    nCorrectors     1;",
                pre: NO_PRE,
            },
            // Honoured as of this sweep: `controlDict` used to be read for
            // `deltaT` and `maxDeltaT` only, so a case asking for an adaptive
            // step ran fixed unless `-maxCo` was typed.
            Knob {
                label: "controlDict/adjustTimeStep + maxCo",
                file: "system/controlDict",
                from: "deltaT          0.0002;",
                to: "deltaT          0.0002;\nadjustTimeStep  yes;\nmaxCo           0.02;",
                pre: NO_PRE,
            },
            Knob {
                label: "constant/transportProperties sigma",
                file: "constant/transportProperties",
                from: "sigma           [1 0 -2 0 0 0 0] 0.0728;",
                to: "sigma           [1 0 -2 0 0 0 0] 0.5;",
                pre: NO_PRE,
            },
            Knob {
                label: "constant/transportProperties mu (water)",
                file: "constant/transportProperties",
                from: "    mu              [1 -1 -1 0 0 0 0] 1.002e-03;",
                to: "    mu              [1 -1 -1 0 0 0 0] 1.002e-01;",
                pre: NO_PRE,
            },
            Knob {
                label: "constant/g",
                file: "constant/g",
                from: "(0 -9.81 0)",
                to: "(0 -1.62 0)",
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

    /// 13.4.1's one admissible exception, on the controls the solver is
    /// CONSTRUCTED from and through the same `from_case` the driver calls.
    ///
    /// `laplacianSchemes` must WIN over `snGradSchemes` where the case names
    /// one - `resolve_sn_grad`'s rule, which this module bypassed by reading
    /// `snGradSchemes/default` directly.
    #[test]
    fn the_pressure_gradient_and_the_laplacian_entry_reach_the_controls() {
        let case = dam_break("lap");
        apply(
            &case,
            &Knob {
                label: "gradSchemes/grad(p_rgh) and laplacianSchemes/default",
                file: "system/fvSchemes",
                from: "gradSchemes\n{\n    default         Gauss linear;\n}",
                to: "gradSchemes\n{\n    default         Gauss linear;\n    grad(p_rgh)     leastSquares;\n}",
                pre: NO_PRE,
            },
            true,
        );
        apply(
            &case,
            &Knob {
                label: "laplacianSchemes/default",
                file: "system/fvSchemes",
                from: "    default         Gauss linear uncorrected;",
                to: "    default         Gauss linear corrected;",
                pre: NO_PRE,
            },
            true,
        );

        let c = VofControls::from_case(&case).expect("controls");
        assert_eq!(c.grad_p.describe(), "leastSquares");
        assert_eq!(
            c.grad_u.describe(),
            "Gauss linear",
            "grad(p_rgh) must not move the momentum equation's gradient"
        );
        assert_eq!(
            c.sn_grad,
            ofgpu::fv::SnGradScheme::Corrected,
            "laplacianSchemes must win over snGradSchemes/default uncorrected"
        );
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.6 (T20-VOF-03): the RAS closures in the mixture
    // ----------------------------------------------------------------------

    /// One `0/<name>` turbulence field in the shape of the generated
    /// `0/p_rgh`: uniform `internal`, `wall` on the three walls, `atm` on
    /// the atmosphere, `empty` front and back.
    fn turb_file(name: &str, dims: &str, internal: &str, wall: &str, atm: &str) -> String {
        let patch = |p: &str, body: &str| format!("    {p}\n    {{\n{body}    }}\n");
        let wall_body = format!("        type            {wall};\n        value           uniform {internal};\n");
        let atm_body = if atm == "inletOutlet" {
            format!(
                "        type            inletOutlet;\n        inletValue      uniform {internal};\n        value           uniform {internal};\n"
            )
        } else {
            format!("        type            {atm};\n        value           uniform {internal};\n")
        };
        let empty = "        type            empty;\n";
        format!(
            "FoamFile\n{{\n    format      ascii;\n    class       volScalarField;\n    location    \"0\";\n    object      {name};\n}}\n\n\
             dimensions      {dims};\n\ninternalField   uniform {internal};\n\nboundaryField\n{{\n{}{}{}{}{}{}}}\n",
            patch("atmosphere", &atm_body),
            patch("back", empty),
            patch("front", empty),
            patch("leftWall", &wall_body),
            patch("lowerWall", &wall_body),
            patch("rightWall", &wall_body),
        )
    }

    /// `dam_break(tag)` made turbulent with `model` (SPEC-LIT 20.6).
    fn ras_dam_break(tag: &str, model: &str) -> PathBuf {
        let case = dam_break(tag);
        let diss = if model == "kOmegaSST" { "omega" } else { "epsilon" };
        std::fs::write(
            case.join("constant").join("momentumTransport"),
            format!("simulationType RAS;\nRAS {{ model {model}; turbulence on; }}\n"),
        )
        .expect("momentumTransport");
        let edit = |file: &str, from: &str, to: &str| {
            let p = case.join(file);
            let text = std::fs::read_to_string(&p).expect("read");
            assert!(text.contains(from), "{file}: generator text drifted, no {from:?}");
            std::fs::write(&p, text.replacen(from, to, 1)).expect("write");
        };
        let rho_u = "div(rhoPhi,U)    Gauss upwind;";
        edit(
            "system/fvSchemes",
            rho_u,
            &format!("{rho_u}\n    div(phi,k)      Gauss upwind;\n    div(phi,{diss}) Gauss upwind;"),
        );
        edit(
            "system/fvSolution",
            "    U\n    {",
            "    \"(k|epsilon|omega)\"\n    {\n        solver          PBiCGStab;\n        preconditioner  diagonal;\n        \
             tolerance       1e-08;\n        relTol          0;\n        maxIter         200;\n    }\n\n    U\n    {",
        );
        let zero = case.join("0");
        let (diss_dims, diss_value, diss_wall) = if diss == "omega" {
            ("[0 0 -1 0 0 0 0]", "1.1111111111111112", "omegaWallFunction")
        } else {
            ("[0 2 -3 0 0 0 0]", "1e-5", "epsilonWallFunction")
        };
        for (name, text) in [
            ("k", turb_file("k", "[0 2 -2 0 0 0 0]", "1e-4", "kqRWallFunction", "inletOutlet")),
            (diss, turb_file(diss, diss_dims, diss_value, diss_wall, "inletOutlet")),
            ("nut", turb_file("nut", "[0 2 -1 0 0 0 0]", "0", "nutkWallFunction", "calculated")),
        ] {
            std::fs::write(zero.join(name), text).expect("0/ field");
        }
        case
    }

    fn ras_args(case: &Path, extra: &[&str]) -> Vec<String> {
        let c = case.to_string_lossy().to_string();
        let mut v = vec![c.as_str(), "-endTime", "0.004", "-deltaT", "0.0005", "-reportEvery", "1000"];
        v.extend_from_slice(extra);
        argv(&v)
    }

    /// The internal values of one written field, parsed.
    fn written_internal(file: &str) -> Vec<f64> {
        let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{file}: {e}"));
        let at = text.find("internalField").expect("internalField");
        let rest = &text[at..];
        if let Some(u) = rest.strip_prefix("internalField   uniform ") {
            let v: f64 = u.split(';').next().unwrap().trim().parse().expect("uniform value");
            return vec![v];
        }
        let open = rest.find('(').expect("list");
        let close = rest.find(')').expect("list end");
        rest[open + 1..close].split_whitespace().map(|t| t.parse().expect("number")).collect()
    }

    /// **SPEC-LIT 20.6 and 13.4.1's pair for `momentumTransport` in this
    /// driver.** Each of the three closures runs a dam break, writes its
    /// fields, and writes a different `U` from the laminar run of the same
    /// case.
    #[test]
    fn a_turbulent_dam_break_runs_with_each_of_the_three_models() {
        if Gpu::new(0).is_err() {
            return;
        }
        let lam = dam_break("rasLam");
        std::fs::write(lam.join("constant").join("momentumTransport"), "simulationType laminar;\n")
            .expect("laminar momentumTransport");
        run(&parse(&ras_args(&lam, &[])).expect("parse")).expect("the laminar run");
        let lam_dirs = written_time_dirs(&lam);
        let lam_u = lam_dirs.iter().find(|(n, _)| n == "0.004/U").expect("laminar U");

        for model in ["kEpsilon", "realizableKE", "kOmegaSST"] {
            let case = ras_dam_break(&format!("ras{model}"), model);
            run(&parse(&ras_args(&case, &[])).expect("parse")).unwrap_or_else(|e| panic!("{model}: {e}"));
            let diss = if model == "kOmegaSST" { "omega" } else { "epsilon" };
            let tdir = case.join("0.004");
            for f in ["k", diss, "nut"] {
                let v = written_internal(&tdir.join(f).to_string_lossy());
                assert!(v.iter().all(|x| x.is_finite()), "{model}: {f} has a non-finite value");
                if f == "nut" {
                    let max = v.iter().cloned().fold(f64::MIN, f64::max);
                    assert!(max > 0.0, "{model}: nut's internal max is {max}");
                }
            }
            let dirs = written_time_dirs(&case);
            let u = dirs.iter().find(|(n, _)| *n == lam_u.0).expect("turbulent U");
            assert_ne!(u.1, lam_u.1, "{model}: the turbulent run wrote the laminar U");
        }
    }

    /// SPEC-LIT 20.6: what a turbulent run cannot honour, refused by name.
    #[test]
    fn a_turbulent_run_refuses_what_it_cannot_honour() {
        if Gpu::new(0).is_err() {
            return;
        }
        let check = |case: &Path, extra: &[&str], wants: &[&str]| {
            let o = parse(&ras_args(case, extra)).expect("parse");
            let e = run(&o).err().unwrap_or_else(|| panic!("{extra:?} must be refused")).to_string();
            for w in wants {
                assert!(e.contains(w), "{extra:?}: missing {w:?} in {e}");
            }
        };
        let case = ras_dam_break("rasRefD", "kEpsilon");
        std::fs::remove_file(case.join("0").join("nut")).expect("remove nut");
        check(&case, &[], &["nut"]);

        // Beside phase change, a convection entry without `bounded`.
        for (tag, model, kept) in [("rasRefK", "kEpsilon", "k"), ("rasRefW", "kOmegaSST", "omega")] {
            let case = ras_dam_break(tag, model);
            append_block(&case, &merkle());
            if kept != "k" {
                edit(&case, "system/fvSchemes", "div(phi,k)      Gauss", "div(phi,k)      bounded Gauss");
            }
            let entry = format!("div(phi,{kept}) bounded Gauss upwind");
            check(&case, &[], &["Merkle", "SPEC-LIT 20.6", &entry]);
        }
    }

    /// SPEC-LIT 20.6: a turbulent run takes an adaptive step, by flag and by
    /// case, and a number of steps that is not whole.
    #[test]
    fn a_turbulent_run_changes_its_step() {
        if Gpu::new(0).is_err() {
            return;
        }
        let fixed = ras_dam_break("rasStF", "kOmegaSST");
        run_case(&fixed, &[]).expect("a fixed step");
        let flag = ras_dam_break("rasStA", "kOmegaSST");
        run_case(&flag, &["-maxCo", "0.02"]).expect("-maxCo");
        let case = ras_dam_break("rasStB", "kOmegaSST");
        let cd = case.join("system").join("controlDict");
        let text = std::fs::read_to_string(&cd).expect("controlDict");
        std::fs::write(&cd, format!("{text}\nadjustTimeStep yes;\nmaxCo 0.02;\n")).expect("controlDict");
        run_case(&case, &[]).expect("adjustTimeStep");
        let k = |c: &Path| written(c, "k").expect("k");
        assert!(k(&flag) == k(&case) && k(&flag) != k(&fixed), "the flag and the case adapt alike, and not as a fixed step");
        let odd = ras_dam_break("rasStE", "kOmegaSST");
        run_with(&odd, &["-endTime", "0.0042", "-deltaT", "0.0005"]).expect("a clipped last step");
        assert!(odd.join("0.0042").join("omega").exists());

        // A resumed run counts its steps from its own start: 3.5 here, whose
        // last is the half step a third run is built with.
        let mcr = |c: &Path| c.join("restart.mcr").to_string_lossy().to_string();
        let [whole, parts] = ["rasStR", "rasStP"].map(|t| ras_dam_break(t, "kOmegaSST"));
        for c in [&whole, &parts] {
            run_with(c, &["-endTime", "0.0005", "-deltaT", "0.0005", "-restartWrite", "1"]).expect("the first step");
        }
        run_with(&whole, &["-endTime", "0.004", "-deltaT", "0.001", "-restartFrom", &mcr(&whole)]).expect("3.5 steps");
        let leg = ["-endTime", "0.0035", "-deltaT", "0.001", "-restartWrite", "3", "-restartFrom"];
        run_with(&parts, &[&leg[..], &[&mcr(&parts)]].concat()).expect("three steps");
        run_with(&parts, &["-endTime", "0.004", "-deltaT", "0.0005", "-restartFrom", &mcr(&parts)]).expect("the half step");
        let last = |c: &Path| written_internal(&c.join("0.004").join("k").to_string_lossy());
        let off = last(&whole).iter().zip(&last(&parts)).map(|(a, b)| (a / b - 1.0).abs()).fold(0.0, f64::max);
        println!("[20.6] a resumed run's clipped step: k off by {off:.1e}");
        // Under `single` the two legs' last steps differ in the time's last digits.
        assert!(off < if cfg!(feature = "single") { 1e-4 } else { 1e-10 }, "the model did not take the clipped step: {off:e}");
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 13.4: recognised, not implemented -> a named error
    // ----------------------------------------------------------------------

    fn refusal(k: Knob, tag: &str) -> String {
        let case = dam_break(tag);
        apply(&case, &k, true);
        let e = VofControls::from_case(&case)
            .err()
            .unwrap_or_else(|| panic!("{} must be refused", k.label));
        format!("{e}")
    }

    /// The `bounded` prefix used to be parsed and dropped. The substituted
    /// answer is the RIGHT one here (§20.3), which is exactly why it has to
    /// be said out loud rather than applied in silence.
    #[test]
    fn a_bounded_prefix_on_the_momentum_convection_is_a_named_error() {
        let msg = refusal(
            Knob {
                label: "divSchemes/div(rhoPhi,U) bounded",
                file: "system/fvSchemes",
                from: "div(rhoPhi,U)    Gauss upwind;",
                to: "div(rhoPhi,U)    bounded Gauss upwind;",
                pre: NO_PRE,
            },
            "bnd",
        );
        assert!(msg.contains("div(rhoPhi,U)"), "must name the entry: {msg}");
        assert!(msg.contains("bounded"), "must name what was written: {msg}");
        assert!(msg.contains("20.3") || msg.contains("§20.3"), "must name the section: {msg}");
    }

    #[test]
    fn a_ddt_scheme_other_than_euler_is_a_named_error() {
        let msg = refusal(
            Knob {
                label: "ddtSchemes/default",
                file: "system/fvSchemes",
                from: "ddtSchemes\n{\n    default         Euler;\n}",
                to: "ddtSchemes\n{\n    default         CrankNicolson 0.9;\n}",
                pre: NO_PRE,
            },
            "ddt",
        );
        assert!(msg.contains("ddtSchemes"), "must name the entry: {msg}");
        assert!(msg.contains("Euler"), "must name what IS available: {msg}");
        assert!(msg.contains("backward"), "must name what IS available: {msg}");
    }

    /// SPEC-LIT 20.11: the outer loop takes 1 to 1024 passes.
    #[test]
    fn a_zero_outer_corrector_count_is_a_named_error() {
        let msg = refusal(
            Knob {
                label: "PIMPLE/nOuterCorrectors",
                file: "system/fvSolution",
                from: "    nCorrectors     3;",
                to: "    nCorrectors     3;\n    nOuterCorrectors 0;",
                pre: NO_PRE,
            },
            "outer",
        );
        assert!(msg.contains("nOuterCorrectors"), "must name the entry: {msg}");
    }

    /// `case` with `default backward;` in `ddtSchemes`.
    fn backward(case: &Path) {
        edit(case, "system/fvSchemes", "ddtSchemes\n{\n    default         Euler;\n}", "ddtSchemes\n{\n    default         backward;\n}");
    }

    /// SPEC-LIT 20.11 (D8): the checkpoint carries neither `U^{n-1}` nor the
    /// last deltaT, so a backward run is neither written to nor resumed from
    /// one.
    #[test]
    fn a_backward_run_refuses_a_checkpoint_by_name() {
        if Gpu::new(0).is_err() {
            return;
        }
        // A real checkpoint, from an Euler run of the same case: the
        // driver reads `-restartFrom` before the case.
        let euler = dam_break("bwCk");
        let o = parse(&argv(&[euler.to_string_lossy().as_ref(), "-endTime", "0.0005", "-deltaT", "0.0005", "-restartWrite", "1"]))
            .expect("the command line parses");
        run(&o).expect("the Euler run writes its checkpoint");
        let mcr = euler.join("restart.mcr");
        assert!(mcr.exists(), "no checkpoint at {}", mcr.display());
        let mcr = mcr.to_string_lossy().to_string();
        for (tag, flag, value) in [("bwRw", "-restartWrite", "1"), ("bwRf", "-restartFrom", mcr.as_str())] {
            let case = dam_break(tag);
            backward(&case);
            let o = parse(&argv(&[case.to_string_lossy().as_ref(), "-endTime", "0.001", "-deltaT", "0.0005", flag, value]))
                .expect("the command line parses");
            let msg = run(&o).expect_err("a backward checkpoint must be refused").to_string();
            for w in [flag, "backward", "SPEC-LIT 20.11"] {
                assert!(msg.contains(w), "{flag}: must contain {w:?}: {msg}");
            }
        }
    }

    /// SPEC-LIT 20.11 (D9, B8): a mass-transfer model under backward.
    #[test]
    fn a_backward_run_refuses_phase_change_by_name() {
        if Gpu::new(0).is_err() {
            return;
        }
        let case = cavitating_dam_break("bwPc", &merkle());
        backward(&case);
        let o = parse(&argv(&[case.to_string_lossy().as_ref(), "-endTime", "0.001", "-deltaT", "0.0005"]))
            .expect("the command line parses");
        let msg = run(&o).expect_err("phase change under backward must be refused").to_string();
        for w in ["phaseChangeModel", "backward"] {
            assert!(msg.contains(w), "must contain {w:?}: {msg}");
        }
    }

    /// SPEC-LIT 20.11: the damBreak with backward and two outer passes runs,
    /// and writes finite U, alpha and p_rgh.
    #[test]
    fn a_backward_outer_loop_dam_break_runs_and_reports_its_passes() {
        if Gpu::new(0).is_err() {
            return;
        }
        let case = dam_break("bwOuter");
        backward(&case);
        edit(&case, "system/fvSolution", "    nCorrectors     3;", "    nCorrectors     3;\n    nOuterCorrectors 2;");
        let o = parse(&argv(&[case.to_string_lossy().as_ref(), "-endTime", "0.002", "-deltaT", "0.0005"]))
            .expect("the command line parses");
        run(&o).expect("a backward outer-loop dam break runs");
        let out = written_time_dirs(&case);
        for f in ["U", "alpha.water", "p_rgh"] {
            let (name, text) = out
                .iter()
                .find(|(n, _)| n.split_once('/').map(|(_, r)| r) == Some(f))
                .unwrap_or_else(|| panic!("{f} was not written: {:?}", out.iter().map(|x| &x.0).collect::<Vec<_>>()));
            let body = text.split("internalField").nth(1).unwrap_or("");
            for tok in body.split(|c: char| c.is_whitespace() || "();".contains(c)) {
                if let Ok(v) = tok.parse::<f64>() {
                    assert!(v.is_finite(), "{name}: {v}");
                }
                assert!(!tok.eq_ignore_ascii_case("nan") && !tok.eq_ignore_ascii_case("inf"), "{name}: {tok}");
            }
        }
    }

    /// SPEC-LIT 20.10: ofgpu-vof builds a GAMG hierarchy for p_rgh only, so
    /// a U entry naming GAMG is refused when the case is read.
    #[test]
    fn a_gamg_entry_on_u_is_a_named_error() {
        let msg = refusal(
            Knob {
                label: "solvers/U/preconditioner GAMG",
                file: "system/fvSolution",
                from: "        preconditioner  diagonal;",
                to: "        preconditioner  GAMG;",
                pre: NO_PRE,
            },
            "gamgU",
        );
        for w in ["solvers/U/preconditioner", "GAMG", "p_rgh"] {
            assert!(msg.contains(w), "must contain {w:?}: {msg}");
        }
    }

    #[test]
    fn relaxing_the_pressure_is_a_named_error() {
        let msg = refusal(
            Knob {
                label: "relaxationFactors/fields/p_rgh",
                file: "system/fvSolution",
                from: "relaxationFactors\n{\n    equations\n    {",
                to: "relaxationFactors\n{\n    fields\n    {\n        p_rgh           0.3;\n    }\n\n    equations\n    {",
                pre: NO_PRE,
            },
            "prelax",
        );
        assert!(msg.contains("p_rgh"), "must name the entry: {msg}");
        assert!(msg.contains("PISO"), "must say why: {msg}");
    }

    #[test]
    fn residual_control_is_a_named_error() {
        let msg = refusal(
            Knob {
                label: "PIMPLE/residualControl",
                file: "system/fvSolution",
                from: "    nCorrectors     3;",
                to: "    nCorrectors     3;\n    residualControl { p_rgh 1e-4; U 1e-4; }",
                pre: NO_PRE,
            },
            "rc",
        );
        assert!(msg.contains("residualControl"), "must name the entry: {msg}");
        assert!(msg.contains("-endTime"), "must name what stops the run: {msg}");
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.7 (T20-VOF-04): the energy equation in the mixture
    // ----------------------------------------------------------------------

    const WATER_MU: &str = "    mu              [1 -1 -1 0 0 0 0] 1.002e-03;\n";
    const AIR_MU: &str = "    mu              [1 -1 -1 0 0 0 0] 1.8e-05;\n";
    const SIGMA: &str = "sigma           [1 0 -2 0 0 0 0] 0.0728;\n";
    const MARANGONI: &str = "dSigmaDT -5e-4;\nT0 350;\n";
    const RHO_U: &str = "div(rhoPhi,U)    Gauss upwind;";
    const RHO_T: &str = "div(rhoPhi,T)    Gauss upwind;";

    /// `case`'s `file` with the first `from` turned into `to`.
    fn edit(case: &Path, file: &str, from: &str, to: &str) {
        let p = case.join(file);
        let text = std::fs::read_to_string(&p).expect("read");
        assert!(text.contains(from), "{file}: generator text drifted, no {from:?}");
        std::fs::write(&p, text.replacen(from, to, 1)).expect("write");
    }

    /// `0/T` in the shape of the generated `0/p_rgh`: 300 K inside, the left
    /// wall at 400 K, the other walls zeroGradient, the atmosphere
    /// inletOutlet at 300 K.
    fn t_file() -> String {
        let patch = |p: &str, body: &str| format!("    {p}\n    {{\n{body}    }}\n");
        let zg = "        type            zeroGradient;\n";
        let empty = "        type            empty;\n";
        format!(
            "FoamFile\n{{\n    format      ascii;\n    class       volScalarField;\n    location    \"0\";\n    object      T;\n}}\n\n\
             dimensions      [0 0 0 1 0 0 0];\n\ninternalField   uniform 300;\n\nboundaryField\n{{\n{}{}{}{}{}{}}}\n",
            patch(
                "atmosphere",
                "        type            inletOutlet;\n        inletValue      uniform 300;\n        value           uniform 300;\n"
            ),
            patch("back", empty),
            patch("front", empty),
            patch("leftWall", "        type            fixedValue;\n        value           uniform 400;\n"),
            patch("lowerWall", zg),
            patch("rightWall", zg),
        )
    }

    /// The three edits that turn a dam break into an energy run. The
    /// coefficients are NOT physical: `D = kappa/(rho cp)` of about 1 m^2/s
    /// moves `T` within eight steps of 5e-4 s at the writer's six digits. A
    /// wiring fixture.
    fn add_energy(case: &Path) {
        let tp = "constant/transportProperties";
        edit(case, tp, WATER_MU, &format!("{WATER_MU}    cp              1;\n    kappa           1000;\n"));
        edit(case, tp, AIR_MU, &format!("{AIR_MU}    cp              1;\n    kappa           1;\n"));
        edit(case, "system/fvSchemes", RHO_U, &format!("{RHO_U}\n    {RHO_T}"));
        std::fs::write(case.join("0").join("T"), t_file()).expect("0/T");
    }

    /// `dam_break(tag)` with `add_energy`'s three edits (SPEC-LIT 20.7).
    fn energy_dam_break(tag: &str) -> PathBuf {
        let case = dam_break(tag);
        add_energy(&case);
        case
    }

    /// `parse` + `run` with the fixture's flags plus `extra`.
    fn run_case(case: &Path, extra: &[&str]) -> Result<()> {
        run(&parse(&ras_args(case, extra)).expect("parse"))
    }

    /// The text of file `f` in the time directory the run wrote.
    fn written(case: &Path, f: &str) -> Option<String> {
        std::fs::read_to_string(case.join("0.004").join(f)).ok()
    }

    /// **SPEC-LIT 20.7 and 13.4.1's pairs** for `0/T`, `kappa` (and `cp`,
    /// the same read), `dSigmaDT`, `T0` and `div(rhoPhi,T)`, and the proof
    /// that the energy equation without Marangoni leaves the flow bit for
    /// bit as it was (d).
    #[test]
    fn a_two_phase_energy_run_writes_t_and_each_entry_moves_the_answer() {
        if Gpu::new(0).is_err() {
            return;
        }
        let tp = "constant/transportProperties";
        // (a) the base run.
        let a = energy_dam_break("enA");
        run_case(&a, &[]).expect("(a) the energy run");
        let t_a = written(&a, "T").expect("(a) wrote no T");
        let v = written_internal(&a.join("0.004").join("T").to_string_lossy());
        assert!(v.iter().all(|x| x.is_finite() && (299.0..=401.0).contains(x)), "(a) T out of [299, 401]");
        let max = v.iter().cloned().fold(f64::MIN, f64::max);
        assert!(max > 300.5, "(a) T's internal max is {max}: the hot wall did not reach the cells");

        // (b) water's kappa.
        let b = energy_dam_break("enB");
        edit(&b, tp, "    kappa           1000;", "    kappa           2000;");
        run_case(&b, &[]).expect("(b)");
        assert_ne!(written(&b, "T"), Some(t_a.clone()), "(b) kappa did not move T");

        // (c) the Marangoni variant moves U.
        let c = energy_dam_break("enC");
        edit(&c, tp, SIGMA, &format!("{SIGMA}{MARANGONI}"));
        run_case(&c, &[]).expect("(c)");
        let u_c = written(&c, "U").expect("(c) U");
        assert_ne!(Some(u_c.clone()), written(&a, "U"), "(c) dSigmaDT did not move U");

        // (d) without Marangoni the flow is the plain dam break's, bit for bit.
        let d = dam_break("enD");
        run_case(&d, &[]).expect("(d)");
        for f in ["alpha.water", "U", "p_rgh"] {
            assert_eq!(written(&d, f), written(&a, f), "(d) {f} moved under a passive energy equation");
        }
        assert!(written(&d, "T").is_none(), "(d) a run without 0/T wrote T");

        // (e) T0 moves U.
        let e = energy_dam_break("enE");
        edit(&e, tp, SIGMA, &format!("{SIGMA}{}", MARANGONI.replace("T0 350", "T0 330")));
        run_case(&e, &[]).expect("(e)");
        assert_ne!(written(&e, "U"), Some(u_c), "(e) T0 did not move U");

        // (f) div(rhoPhi,T).
        let f = energy_dam_break("enF");
        edit(&f, "system/fvSchemes", RHO_T, "div(rhoPhi,T)    Gauss linear;");
        run_case(&f, &[]).expect("(f)");
        assert_ne!(written(&f, "T"), Some(t_a), "(f) div(rhoPhi,T) did not move T");
    }

    /// SPEC-LIT 20.7: what an energy run cannot honour, refused by name.
    #[test]
    fn a_two_phase_energy_run_refuses_what_it_cannot_honour() {
        if Gpu::new(0).is_err() {
            return;
        }
        let tp = "constant/transportProperties";
        let check = |tag: &str, prep: &dyn Fn(&Path), extra: &[&str], wants: &[&str]| {
            let case = energy_dam_break(tag);
            prep(&case);
            let e = run_case(&case, extra).err().unwrap_or_else(|| panic!("{tag} must be refused")).to_string();
            for w in wants {
                assert!(e.contains(w), "{tag}: missing {w:?} in {e}");
            }
        };
        let cp_kappa = |k: &str| format!("    cp              1;\n    kappa           {k};\n");
        check("enRa", &|c| edit(c, tp, &cp_kappa("1000"), "    kappa           1000;\n"), &[], &["water/cp", "SPEC-LIT 20.7"]);
        check("enRb", &|c| edit(c, tp, &cp_kappa("1"), "    cp              1;\n"), &[], &["air/kappa"]);
        check(
            "enRc",
            &|c| std::fs::remove_file(c.join("0").join("T")).expect("remove 0/T"),
            &[],
            &["water/cp", "0/T"],
        );
        // (d) a plain dam break with the Marangoni lines and nothing else.
        let d = dam_break("enRd");
        edit(&d, tp, SIGMA, &format!("{SIGMA}{MARANGONI}"));
        let e = run_case(&d, &[]).expect_err("(d) dSigmaDT without 0/T").to_string();
        assert!(e.contains("dSigmaDT") && e.contains("SPEC-LIT 20.7"), "(d): {e}");
        check("enRe", &|c| edit(c, tp, SIGMA, &format!("{SIGMA}dSigmaDT -5e-4;\n")), &[], &["T0"]);
        check(
            "enRg",
            &|c| edit(c, "system/fvSolution", "        U               1;", "        U               1;\n        T               0.9;"),
            &[],
            &["relaxationFactors"],
        );
        check("enRh", &|c| edit(c, "system/fvSchemes", RHO_T, "div(rhoPhi,T)    bounded Gauss upwind;"), &[], &["bounded"]);
        check(
            "enRi",
            &|c| std::fs::copy(c.join("0").join("T"), c.join("0").join("alphat")).map(|_| ()).expect("0/alphat"),
            &[],
            &["alphat"],
        );
        // SPEC-LIT 20.10: T naming GAMG is refused when the case is read.
        let t_gamg = "solvers\n{\n    T\n    {\n        solver          GAMG;\n        tolerance       1e-08;\n        relTol          0;\n    }\n";
        check(
            "enRj",
            &|c| edit(c, "system/fvSolution", "solvers\n{\n", t_gamg),
            &[],
            &["solvers/T/solver", "SPEC-LIT 20.10"],
        );
    }

    /// **SPEC-LIT 20.7 under 20.6**: a turbulent energy run writes `T` beside
    /// the model's fields, and `Prt` is read (13.4.1's pair). `Prt 0.001`
    /// makes `rho cp nu_t / Prt` about 90 W/(m K) against `kappa 1000`, a
    /// change the six-digit `T` shows; 0.85 would not.
    #[test]
    fn a_turbulent_two_phase_energy_run_writes_t_and_reads_prt() {
        if Gpu::new(0).is_err() {
            return;
        }
        let a = ras_dam_break("enTa", "kEpsilon");
        add_energy(&a);
        run_case(&a, &[]).expect("(a) the turbulent energy run");
        for f in ["T", "k", "epsilon", "nut"] {
            assert!(written(&a, f).is_some(), "(a) no {f} written");
        }
        let v = written_internal(&a.join("0.004").join("T").to_string_lossy());
        assert!(v.iter().all(|x| x.is_finite()), "(a) T has a non-finite value");

        let b = ras_dam_break("enTb", "kEpsilon");
        add_energy(&b);
        edit(&b, "constant/transportProperties", SIGMA, &format!("{SIGMA}Prt 0.001;\n"));
        run_case(&b, &[]).expect("(b)");
        assert_ne!(written(&b, "T"), written(&a, "T"), "(b) Prt did not move T");
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.8 (T20-VOF-05): cavitation in the mixture
    // ----------------------------------------------------------------------

    /// A `MerkleCoeffs` case block. The numbers are NOT physical: they move
    /// `alpha` at the writer's six digits in eight steps of 5e-4 s with a
    /// dilatation under 0.1 /s. A wiring fixture.
    fn merkle_block(p_sat: &str, u_inf: &str, t_inf: &str, c_c: &str, c_v: &str) -> String {
        format!(
            "phaseChangeModel Merkle;\npSat             {p_sat};\nMerkleCoeffs\n{{\n    UInf    {u_inf};\n    \
             tInf    {t_inf};\n    Cc      {c_c};\n    Cv      {c_v};\n}}\n"
        )
    }

    /// The base block `MERKLE` of T-P1.
    fn merkle() -> String {
        merkle_block("1000", "1", "0.001", "1e-7", "2e-11")
    }

    const KUNZ: &str =
        "phaseChangeModel Kunz;\npSat 1000;\nKunzCoeffs\n{\n    UInf 1;\n    tInf 0.001;\n    Cc 1e-3;\n    Cv 1e-5;\n}\n";

    /// A `SchnerrSauerCoeffs` block with `n` bubbles per m^3 of liquid.
    fn ss_block(n: &str) -> String {
        format!("phaseChangeModel SchnerrSauer;\npSat 1000;\nSchnerrSauerCoeffs\n{{\n    n {n};\n    Cc 1e-5;\n    Cv 1e-5;\n}}\n")
    }

    /// `dam_break(tag)` with `block` appended to `constant/transportProperties`.
    fn cavitating_dam_break(tag: &str, block: &str) -> PathBuf {
        let case = dam_break(tag);
        append_block(&case, block);
        case
    }

    fn append_block(case: &Path, block: &str) {
        let p = case.join("constant").join("transportProperties");
        let text = std::fs::read_to_string(&p).expect("read transportProperties");
        std::fs::write(&p, format!("{text}\n{block}")).expect("write transportProperties");
    }

    /// **SPEC-LIT 20.8 and 13.4.1's pairs** for `phaseChangeModel`, `pSat`,
    /// `UInf`, `tInf`, `Cc`, `Cv` and `n`, and (z) the proof that a model with
    /// zero rates leaves the run bit for bit as it was.
    #[test]
    fn a_cavitating_dam_break_runs_each_model_and_each_entry_moves_the_answer() {
        if Gpu::new(0).is_err() {
            return;
        }
        let aw = "alpha.water";
        let ran = |tag: &str, block: &str| -> PathBuf {
            let case = cavitating_dam_break(tag, block);
            run_case(&case, &[]).unwrap_or_else(|e| panic!("({tag}) {e}"));
            case
        };
        // (p) the plain run, (a) MERKLE.
        let p = dam_break("pcP");
        run_case(&p, &[]).expect("(p) the plain run");
        let alpha_p = written(&p, aw).expect("(p) alpha.water");
        let a = ran("pcA", &merkle());
        let alpha_a = written(&a, aw).expect("(a) alpha.water");
        assert_ne!(alpha_a, alpha_p, "(a) MERKLE did not move alpha.water");
        // (b), (d)-(f) each entry against (a).
        for (tag, block) in [
            ("pcB", merkle_block("1000", "1", "0.001", "1e-7", "2e-10")),
            ("pcD", merkle_block("2000", "1", "0.001", "1e-7", "2e-11")),
            ("pcE", merkle_block("1000", "2", "0.001", "1e-7", "2e-11")),
            ("pcF", merkle_block("1000", "1", "0.002", "1e-7", "2e-11")),
        ] {
            let c = ran(tag, &block);
            assert_ne!(written(&c, aw), Some(alpha_a.clone()), "({tag}) did not move alpha.water against (a)");
        }
        // (c) Cc against its own base (c0): with pSat 1000, p = p_rgh + rho g.x
        // exceeds pSat only where 1 - alpha is round-off (a -reportEvery 1 run
        // of (a) printed mdot at most 4e-36), so condensation needs a pSat
        // below the air's gauge pressure; with -1000 every air cell condenses.
        let c0 = ran("pcC0", &merkle_block("-1000", "1", "0.001", "1e-7", "2e-11"));
        let c = ran("pcC", &merkle_block("-1000", "1", "0.001", "1e-6", "2e-11"));
        assert_ne!(written(&c, aw), written(&c0, aw), "(c) Cc did not move alpha.water against (c0)");
        // (g) KUNZ, (h) SS against the plain run; (i) n against (h).
        let g = ran("pcG", KUNZ);
        assert_ne!(written(&g, aw), Some(alpha_p.clone()), "(g) KUNZ did not move alpha.water");
        let h = ran("pcH", &ss_block("1e9"));
        let alpha_h = written(&h, aw).expect("(h) alpha.water");
        assert_ne!(alpha_h, alpha_p, "(h) SS did not move alpha.water");
        let i = ran("pcI", &ss_block("1e10"));
        assert_ne!(written(&i, aw), Some(alpha_h), "(i) n did not move alpha.water");
        // (z) zero rates: byte-identical to the plain run.
        let z = ran("pcZ", &merkle_block("1000", "1", "0.001", "0", "0"));
        for f in [aw, "U", "p_rgh"] {
            assert_eq!(written(&z, f), written(&p, f), "(z) {f} moved under zero rates");
        }
    }

    /// SPEC-LIT 20.8: what a cavitating run cannot honour, refused by name.
    #[test]
    fn a_cavitating_run_refuses_what_it_cannot_honour() {
        if Gpu::new(0).is_err() {
            return;
        }
        let check = |tag: &str, case: &Path, extra: &[&str], wants: &[&str]| {
            let e = run_case(case, extra).err().unwrap_or_else(|| panic!("({tag}) must be refused")).to_string();
            for w in wants {
                assert!(e.contains(w), "({tag}): missing {w:?} in {e}");
            }
        };
        let no_psat = merkle().replace("pSat             1000;\n", "");
        check("a", &cavitating_dam_break("pcRa", &no_psat), &[], &["pSat", "SPEC-LIT 20.8"]);
        let no_uinf = merkle().replace("    UInf    1;\n", "");
        check("b", &cavitating_dam_break("pcRb", &no_uinf), &[], &["MerkleCoeffs/UInf"]);
        check("c", &cavitating_dam_break("pcRc", "phaseChangeModel Zwart;\n"), &[], &["phaseChangeModel"]);
        let mix = "phaseChangeTwoPhaseMixture SchnerrSauer;\n";
        check("d", &cavitating_dam_break("pcRd", mix), &[], &["phaseChangeTwoPhaseMixture"]);
        check("e", &cavitating_dam_break("pcRe", "pSat 1000;\n"), &[], &["pSat", "phaseChangeModel"]);
        let en = energy_dam_break("pcRg");
        append_block(&en, &merkle());
        check("g", &en, &[], &["phaseChangeModel", "SPEC-LIT 20.8", "T"]);
        check("i", &cavitating_dam_break("pcRi", &ss_block("0")), &[], &["SchnerrSauerCoeffs/n"]);
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.9 (T20-VOF-06): thermal phase change, Lee's model
    // ----------------------------------------------------------------------

    /// A `LeeCoeffs` case block. The numbers are NOT physical: with
    /// `add_energy`'s `cp 1` they move `alpha.water` and `T` at the writer's
    /// six digits in eight steps with `Co_lat` near 1e-5; `TSat 350` puts the
    /// water by the 400 K wall above saturation and the 300 K air below it.
    /// A wiring fixture.
    fn lee_block(t_sat: &str, latent: &str, r_evap: &str, r_cond: &str) -> String {
        format!(
            "phaseChangeModel Lee;\nLeeCoeffs\n{{\n    TSat        {t_sat};\n    latentHeat  {latent};\n    \
             rEvap       {r_evap};\n    rCond       {r_cond};\n}}\n"
        )
    }

    /// The base block `LEE` of T-L1.
    fn lee() -> String {
        lee_block("350", "1e5", "1e-4", "1e-4")
    }

    /// `energy_dam_break(tag)` with `block` appended to
    /// `constant/transportProperties`.
    fn boiling_dam_break(tag: &str, block: &str) -> PathBuf {
        let case = energy_dam_break(tag);
        append_block(&case, block);
        case
    }

    /// `a` and `b` the same text, or differing only where both tokens parse
    /// to the same number (a written `-0` against `0`); the count of such
    /// tokens.
    fn same_by_value(a: &str, b: &str, what: &str) -> usize {
        if a == b {
            return 0;
        }
        let (ta, tb): (Vec<&str>, Vec<&str>) = (a.split_whitespace().collect(), b.split_whitespace().collect());
        assert_eq!(ta.len(), tb.len(), "{what}: the token counts differ");
        let mut n = 0;
        for (x, y) in ta.iter().zip(&tb) {
            if x == y {
                continue;
            }
            let p = |s: &str| s.trim_matches(|c| c == '(' || c == ')' || c == ';').parse::<f64>().ok();
            match (p(x), p(y)) {
                (Some(u), Some(v)) if u == v => n += 1,
                _ => panic!("{what}: {x:?} against {y:?}"),
            }
        }
        n
    }

    /// **SPEC-LIT 20.9 and 13.4.1's pairs** for `phaseChangeModel Lee`,
    /// `TSat`, `latentHeat`, `rEvap` and `rCond`, and (z) the proof that Lee
    /// with zero rates is the energy run without phase change.
    #[test]
    fn a_boiling_dam_break_runs_lee_and_each_entry_moves_the_answer() {
        if Gpu::new(0).is_err() {
            return;
        }
        let aw = "alpha.water";
        let ran = |tag: &str, block: &str| -> PathBuf {
            let case = boiling_dam_break(tag, block);
            run_case(&case, &[]).unwrap_or_else(|e| panic!("({tag}) {e}"));
            case
        };
        // (p) the energy run, (a) LEE.
        let p = energy_dam_break("leP");
        run_case(&p, &[]).expect("(p) the energy run");
        let a = ran("leA", &lee());
        let (alpha_a, t_a) = (written(&a, aw).expect("(a) alpha.water"), written(&a, "T").expect("(a) T"));
        assert_ne!(Some(alpha_a.clone()), written(&p, aw), "(a) LEE did not move alpha.water");
        assert_ne!(Some(t_a.clone()), written(&p, "T"), "(a) LEE did not move T");
        // (b)-(e), each entry against (a).
        let b = ran("leB", &lee_block("360", "1e5", "1e-4", "1e-4"));
        assert_ne!(written(&b, aw), Some(alpha_a.clone()), "(b) TSat did not move alpha.water");
        let c = ran("leC", &lee_block("350", "2e5", "1e-4", "1e-4"));
        assert_ne!(written(&c, "T"), Some(t_a.clone()), "(c) latentHeat did not move T");
        let d = ran("leD", &lee_block("350", "1e5", "2e-4", "1e-4"));
        assert_ne!(written(&d, aw), Some(alpha_a.clone()), "(d) rEvap did not move alpha.water");
        let e = ran("leE", &lee_block("350", "1e5", "1e-4", "2e-4"));
        let (e_alpha, e_t) = (written(&e, aw) != Some(alpha_a), written(&e, "T") != Some(t_a));
        println!("  T-L1 (e) rCond: moves alpha.water {e_alpha}, moves T {e_t}");
        assert!(e_alpha || e_t, "(e) rCond moved neither alpha.water nor T");
        // (z) zero rates: the energy run, byte for byte (a signed zero by value).
        let z = ran("leZ", &lee_block("350", "1e5", "0", "0"));
        for f in [aw, "U", "p_rgh", "T"] {
            let (wz, wp) = (written(&z, f).expect("(z) written"), written(&p, f).expect("(p) written"));
            let n = same_by_value(&wz, &wp, &format!("(z) {f}"));
            println!("  T-L1 (z) {f}: {}", if n == 0 { "byte-identical".to_string() } else { format!("{n} signed zeros") });
        }
    }

    /// SPEC-LIT 20.9: what a boiling run cannot honour, refused by name.
    #[test]
    fn a_boiling_run_refuses_what_it_cannot_honour() {
        if Gpu::new(0).is_err() {
            return;
        }
        let check = |tag: &str, case: &Path, extra: &[&str], wants: &[&str]| {
            let e = run_case(case, extra).err().unwrap_or_else(|| panic!("({tag}) must be refused")).to_string();
            for w in wants {
                assert!(e.contains(w), "({tag}): missing {w:?} in {e}");
            }
        };
        check("a", &cavitating_dam_break("leRa", &lee()), &[], &["Lee", "T", "SPEC-LIT 20.9"]);
        let no_tsat = lee().replace("    TSat        350;\n", "");
        check("b", &boiling_dam_break("leRb", &no_tsat), &[], &["LeeCoeffs/TSat"]);
        let ras = ras_dam_break("leRd", "kEpsilon");
        add_energy(&ras);
        append_block(&ras, &lee());
        check("d", &ras, &[], &["phaseChangeModel Lee", "div(phi,k) bounded"]);
        check("e", &boiling_dam_break("leRe", &lee_block("350", "1e5", "1e9", "1e-4")), &[], &["rEvap", "deltaT"]);
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.16 (SLO-02): the heat at the interface
    // ----------------------------------------------------------------------

    /// An `InterfaceHeatCoeffs` case block, `more` its other entries; a
    /// wiring fixture as [`lee_block`] is.
    fn interface_heat(more: &str) -> String {
        format!("phaseChangeModel InterfaceHeat;\nInterfaceHeatCoeffs\n{{\n    TSat 350;\n    latentHeat 1e5;\n{more}}}\n")
    }

    /// **SPEC-LIT 20.16 and 13.4.1's pairs**: the model and each of its
    /// entries move what the run writes, a run without it writes none of its
    /// columns, and the columns say what the fields do.
    #[test]
    fn an_interface_heat_run_reads_its_entries_and_moves_the_answer() {
        if Gpu::new(0).is_err() {
            return;
        }
        let ran = |tag: &str, block: &str| -> PathBuf {
            let case = boiling_dam_break(tag, block);
            run_case(&case, &["-tankHistory"]).unwrap_or_else(|e| panic!("({tag}) {e}"));
            case
        };
        let fields = |c: &Path| (written(c, "alpha.water").expect("alpha.water"), written(c, "T").expect("T"));
        let schrage = |sigma: &str, w: &str, p: &str| {
            interface_heat(&format!("    kinetics Schrage;\n    sigma {sigma};\n    molarMass {w};\n    pRef {p};\n"))
        };
        let plain = ran("ihP", "");
        let runs = [
            ("ihA", interface_heat("")),
            ("ihT", interface_heat("").replace("TSat 350", "TSat 360")),
            ("ihL", interface_heat("").replace("1e5", "2e5")),
            ("ihK", interface_heat("    kinetics Tanasawa;\n    sigma 0.5;\n    molarMass 0.02;\n")),
            ("ihS", schrage("0.5", "0.02", "1e5")),
            ("ihS1", schrage("0.25", "0.02", "1e5")),
            ("ihS2", schrage("0.5", "0.04", "1e5")),
            ("ihS3", schrage("0.5", "0.02", "2e5")),
            ("ihG", interface_heat("    layer age;\n")),
            ("ihG1", interface_heat("    layer age;\n    initialAge 5;\n")),
            ("ihG2", interface_heat("    layer age;\n    initialAge 5;\n    strain resolved;\n")),
        ];
        let mut seen = vec![("plain", fields(&plain))];
        for (tag, block) in &runs {
            let f = fields(&ran(tag, block));
            for (other, g) in &seen {
                assert!(f.0 != g.0 && f.1 != g.1, "({tag}) writes the alpha.water or the T of {other}");
            }
            seen.push((tag, f));
        }
        // `none` spelt out is the default.
        assert_eq!(fields(&ran("ihN", &interface_heat("    kinetics none;\n"))), seen[1].1, "kinetics none");
        assert_eq!(fields(&ran("ihN1", &interface_heat("    layer none;\n"))), seen[1].1, "layer none");
        // SPEC-LIT 20.17: no surface breaks before a natural period is over;
        // tests/vof_interface_layer.rs has one that does.
        let quiet = ran("ihN2", &interface_heat("    layer age;\n    strain none;\n    renewal none;\n"));
        assert_eq!(fields(&quiet), seen.iter().find(|(n, _)| *n == "ihG").expect("ran").1, "strain none, renewal none");

        let table = |c: &Path| -> (Vec<String>, Vec<Vec<Option<f64>>>) {
            let text = std::fs::read_to_string(c.join("tankHistory.csv")).expect("tankHistory.csv");
            let mut lines = text.lines().map(|l| l.split(',').map(String::from).collect::<Vec<_>>());
            let head = lines.next().expect("a header");
            (head, lines.map(|l| l.iter().map(|w| w.parse().ok()).collect()).collect())
        };
        let (head, _) = table(&plain);
        assert_eq!(head.last().map(String::as_str), Some("interfaceArea"), "a run without the model has its columns");
        let (head, rows) = table(&ran("ihH", &interface_heat("")));
        assert_eq!(head[15..], ["liquidMassRate", "evaporatedMass", "liquidHeat", "vapourHeat", "interfaceAreaLinks", "meanHTC", "borPerDay"]);
        // SPEC-LIT 20.17's columns, and only with their keys.
        let (still, _) = table(&quiet);
        assert_eq!(still[..still.len() - 1], head[..]);
        assert_eq!(still.last().map(String::as_str), Some("meanLayerAge"));
        let (aged, ages) = table(&ran("ihH1", &interface_heat("    layer age;\n    initialAge 5;\n")));
        assert_eq!(aged[..head.len()], head[..]);
        assert_eq!(aged[head.len()..], ["meanLayerAge", "energyLoss", "breakingLoss", "renewalVelocity"]);
        assert_eq!(ages[0][head.len()..head.len() + 3], [None, Some(0.0), Some(0.0)], "no step has found a surface yet");
        assert!(ages[1..].iter().any(|r| r[head.len() + 1] != Some(0.0)), "no loss is weighed");
        for r in &ages[1..] {
            let age = r[head.len()].expect("an age");
            assert!(age > 0.0 && age < 6.0, "meanLayerAge {age}");
        }
        let at = |r: &Vec<Option<f64>>, k: &str| r[head.iter().position(|h| h == k).expect("a column")];
        let mut mass = 0.0;
        for w in rows.windows(2) {
            assert_eq!(w[1].len(), head.len());
            let dt = at(&w[1], "t").expect("t") - at(&w[0], "t").expect("t");
            mass -= dt * at(&w[1], "liquidMassRate").expect("a rate");
            let (e0, e1) = (at(&w[0], "evaporatedMass").expect("kg"), at(&w[1], "evaporatedMass").expect("kg"));
            let tol = if cfg!(feature = "single") { 1e-4 } else { 1e-10 };
            assert!((e1 - mass).abs() <= tol * mass.abs(), "evaporatedMass {e1:e} against the rate's {mass:e}");
            let liquid = 1000.0 * at(&rows[0], "liquidVolume").expect("m3");
            let bor = 100.0 * 86400.0 * (e1 - e0) / dt / liquid;
            let got = at(&w[1], "borPerDay").expect("a rate");
            assert!((got - bor).abs() <= 0.05 * bor.abs(), "borPerDay {got:e} against {bor:e}");
        }
        let last = rows.last().expect("rows");
        assert!(mass != 0.0 && at(last, "interfaceAreaLinks").expect("m2") > 0.0);
        assert!(at(last, "liquidHeat").expect("W") != 0.0 && at(last, "vapourHeat").expect("W") != 0.0);
    }

    /// SPEC-LIT 20.16: what the model cannot honour, refused by name.
    #[test]
    fn an_interface_heat_run_refuses_what_it_cannot_honour() {
        if Gpu::new(0).is_err() {
            return;
        }
        let check = |tag: &str, case: &Path, extra: &[&str], wants: &[&str]| {
            let e = run_case(case, extra).err().unwrap_or_else(|| panic!("({tag}) must be refused")).to_string();
            for w in wants {
                assert!(e.contains(w), "({tag}): missing {w:?} in {e}");
            }
        };
        let with = |tag: &str, more: &str| boiling_dam_break(tag, &interface_heat(more));
        check("a", &cavitating_dam_break("ihRa", &interface_heat("")), &[], &["InterfaceHeat", "/T", "SPEC-LIT 20.16"]);
        let swap = |tag: &str, from: &str, to: &str| boiling_dam_break(tag, &interface_heat("").replace(from, to));
        check("b", &swap("ihRb", "    TSat 350;\n", ""), &[], &["InterfaceHeatCoeffs/TSat"]);
        check("c", &swap("ihRc", "1e5", "0"), &[], &["InterfaceHeatCoeffs/latentHeat"]);
        let tanasawa = |s: &str, w: &str| format!("    kinetics Tanasawa;\n    sigma {s};\n    molarMass {w};\n");
        check("e", &with("ihRe", &tanasawa("0", "0.02")), &[], &["InterfaceHeatCoeffs/sigma"]);
        check("f", &with("ihRf", &tanasawa("1.1", "0.02")), &[], &["InterfaceHeatCoeffs/sigma", "at most 1"]);
        check("g", &with("ihRg", &tanasawa("0.5", "28")), &[], &["InterfaceHeatCoeffs/molarMass", "g/mol"]);
        check("h", &with("ihRh", "    kinetics Hertz;\n"), &[], &["kinetics", "Hertz", "Schrage"]);
        check("i", &with("ihRi", "    sigma 0.5;\n"), &[], &["InterfaceHeatCoeffs/sigma", "does not read"]);
        check("o", &with("ihRo", "    layer thin;\n"), &[], &["layer", "thin", "age"]);
        check("p", &with("ihRp", "    initialAge 5;\n"), &[], &["InterfaceHeatCoeffs/initialAge", "20.17"]);
        check("s", &with("ihRs", "    strain resolved;\n"), &[], &["InterfaceHeatCoeffs/strain", "20.17"]);
        check("t", &with("ihRt", "    layer age;\n    renewal waves;\n"), &[], &["InterfaceHeatCoeffs/renewal", "breaking"]);
        let closed = ras_dam_break("ihRu", "kOmegaSST");
        bound(&closed, "omega");
        add_energy(&closed);
        append_block(&closed, &interface_heat("    layer age;\n    renewal breaking;\n"));
        check("u", &closed, &[], &["InterfaceHeatCoeffs/renewal", "closure", "20.17"]);
        check("q", &with("ihRq", "    layer age;\n    initialAge -1;\n"), &[], &["InterfaceHeatCoeffs/initialAge"]);
        let ras = ras_dam_break("ihRj", "kEpsilon");
        add_energy(&ras);
        append_block(&ras, &interface_heat(""));
        check("j", &ras, &[], &["phaseChangeModel InterfaceHeat", "div(phi,k) bounded"]);
        let stray = energy_dam_break("ihRk");
        append_block(&stray, "InterfaceHeatCoeffs\n{\n    TSat 350;\n}\n");
        check("k", &stray, &[], &["InterfaceHeatCoeffs", "20.16"]);
        let backwards = with("ihRl", "");
        edit(&backwards, "system/fvSchemes", "Euler", "backward");
        check("l", &backwards, &[], &["backward"]);
        let upside = with("ihRm", "");
        edit(&upside, "constant/transportProperties", "(water air)", "(air water)");
        assert!(run_case(&upside, &[]).is_err(), "(m) the gas listed as the liquid must be refused");
        let central = with("ihRn", "");
        edit(&central, "system/fvSchemes", RHO_T, "div(rhoPhi,T)    Gauss linear;");
        check("n", &central, &[], &["div(rhoPhi,T)", "SPEC-LIT 20.16"]);
    }

    /// T-A5 (D17-U01a, SPEC-LIT 8.5 and 20.5): the open dam break fixes p_rgh on its atmosphere, so a stated
    /// reference is inert and accepted; the sealed copy pins p_rgh at cell 0, so `pRefCell 3` is refused, and so is
    /// `pRefValue 0`, because the entry names p and p there is rho (g . x), not 0.
    #[test]
    fn a_pressure_reference_is_refused_only_where_p_rgh_is_pinned() {
        if Gpu::new(0).is_err() {
            return;
        }
        let edit = |case: &Path, file: &str, from: &str, to: &str| {
            let p = case.join(file);
            let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{file}: {e}"));
            assert!(text.contains(from), "{file} does not contain {from:?}");
            std::fs::write(&p, text.replacen(from, to, 1)).expect("write the edited file");
        };
        let case_for = |tag: &str, sealed: bool, entries: &str| {
            let case = dam_break(tag);
            edit(
                &case,
                "system/fvSolution",
                "    nNonOrthogonalCorrectors 0;\n",
                &format!("    nNonOrthogonalCorrectors 0;\n{entries}"),
            );
            if sealed {
                edit(
                    &case,
                    "0/p_rgh",
                    "    atmosphere\n    {\n        type            fixedValue;\n        value           uniform 0;\n    }",
                    "    atmosphere\n    {\n        type            zeroGradient;\n    }",
                );
                edit(
                    &case,
                    "0/U",
                    "        type            pressureInletOutletVelocity;\n        value           uniform (0 0 0);",
                    "        type            noSlip;",
                );
                edit(
                    &case,
                    "0/alpha.water",
                    "        type            inletOutlet;\n        inletValue      uniform 0;\n        value           uniform 0;",
                    "        type            zeroGradient;",
                );
            }
            case
        };
        let go = |case: &Path| {
            let c = case.to_string_lossy().to_string();
            let o = parse(&argv(&[c.as_str(), "-endTime", "0.001", "-deltaT", "0.0005", "-noWrite"]))
                .expect("the command line must parse");
            run(&o).map(|_| ())
        };
        let stated = "    pRefCell 3;\n    pRefValue 1e5;\n";
        go(&case_for("u01a_a5_open", false, stated)).expect("an unpinned run accepts the inert entries");
        match go(&case_for("u01a_a5_sealed", true, stated)) {
            Err(Error::Refused(m)) => assert!(m.contains("PIMPLE/pRefCell"), "{m}"),
            other => panic!("sealed + pRefCell 3: expected Error::Refused, got {other:?}"),
        }
        match go(&case_for("u01a_a5_sealed0", true, "    pRefCell 0;\n    pRefValue 0;\n")) {
            Err(Error::Refused(m)) => assert!(m.contains("PIMPLE/pRefValue") && m.contains("SPEC-LIT 20.5"), "{m}"),
            other => panic!("sealed + pRefValue 0: expected Error::Refused, got {other:?}"),
        }
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT §5.5, §20.5 (T20-VOF-12): a pinned p_rgh's boundary
    // ----------------------------------------------------------------------

    const VOF12_UNBALANCED: &[&str] = &[
        "patches (no pressure boundary)",
        "net inflow",
        "lowerWall",
        "a fixedValue p_rgh patch (an atmosphere)",
        "past 1",
        "SPEC-LIT §5.5",
    ];
    const VOF12_OPEN: &[&str] =
        &["atmosphere", "pressureInletOutletVelocity", "momentum predictor", "p_rgh", "SPEC-LIT §5.5"];

    /// The refusal's text, or a panic naming `what`.
    fn vof12_refused(r: Result<()>, what: &str) -> String {
        match r {
            Err(Error::Refused(m)) => m,
            other => panic!("{what}: expected Error::Refused, got {other:?}"),
        }
    }

    fn vof12_has_all(t: &str, want: &[&str], what: &str) {
        for w in want {
            assert!(t.contains(w), "{what}: the refusal does not name {w:?}:\n{t}");
        }
    }

    /// T-V1 (T20-VOF-12 D2-D6): None, Balanced and Adaptive run; Unbalanced
    /// is R-V2 and Open is R-V1, both by name.
    #[test]
    fn refuse_unposed_pinned_tank_follows_d2_to_d6() {
        use ofgpu::simple::PinnedBoundary;
        let _g = ofgpu::io::contract::permissive_test_guard();
        assert!(!ofgpu::io::contract::permissive(), "the flag must be off here");
        let p = |s: &str| s.to_string();
        assert!(refuse_unposed_pinned_tank(None).is_ok());
        let bal = PinnedBoundary::Balanced { net: 0.0, gross: 6.25e-5, scale: 6.25e-5 };
        assert!(refuse_unposed_pinned_tank(Some(&bal)).is_ok());
        let ada = PinnedBoundary::Adaptive { patch: p("lowerWall"), kind: "variableHeightFlowRateInletVelocity" };
        assert!(refuse_unposed_pinned_tank(Some(&ada)).is_ok());

        let unb = PinnedBoundary::Unbalanced { net: -3.125e-5, gross: 3.125e-5, scale: 3.125e-5, patch: p("lowerWall") };
        let t = vof12_refused(refuse_unposed_pinned_tank(Some(&unb)), "Unbalanced");
        vof12_has_all(&t, VOF12_UNBALANCED, "Unbalanced");

        let open = PinnedBoundary::Open { patch: p("atmosphere"), kind: "pressureInletOutletVelocity" };
        let t = vof12_refused(refuse_unposed_pinned_tank(Some(&open)), "Open");
        vof12_has_all(&t, VOF12_OPEN, "Open");

        let drawn = PinnedBoundary::Drawn { patch: p("lowerWall"), kind: "turbulentInlet" };
        let t = vof12_refused(refuse_unposed_pinned_tank(Some(&drawn)), "Drawn");
        vof12_has_all(&t, &["lowerWall", "turbulentInlet", "nothing takes up", "SPEC-LIT §5.5"], "Drawn");
    }

    const VOF12_ATM_U: &str =
        "    atmosphere\n    {\n        type            pressureInletOutletVelocity;\n        value           uniform (0 0 0);\n    }";
    const VOF12_ATM_ALPHA: &str =
        "    atmosphere\n    {\n        type            inletOutlet;\n        inletValue      uniform 0;\n        value           uniform 0;\n    }";
    const VOF12_ATM_P: &str = "    atmosphere\n    {\n        type            fixedValue;\n        value           uniform 0;\n    }";
    const VOF12_ATM_ZG: &str = "    atmosphere\n    {\n        type            zeroGradient;\n    }";
    const VOF12_LOWER_U: &str = "    lowerWall\n    {\n        type            noSlip;\n    }";
    const VOF12_LOWER_ALPHA: &str = "    lowerWall\n    {\n        type            zeroGradient;\n    }";

    /// The bottom made an inlet: a `patch`, U (0 0.05 0), alpha 1, so
    /// Φ_in = 3.125e-5 m3/s over the 6.25e-4 m2 floor.
    fn vof12_inlet(case: &Path) {
        let b = "constant/polyMesh/boundary";
        edit(case, b, "    lowerWall\n    {\n        type            wall;", "    lowerWall\n    {\n        type            patch;");
        edit(case, "0/U", VOF12_LOWER_U, "    lowerWall\n    {\n        type            fixedValue;\n        value           uniform (0 0.05 0);\n    }");
        edit(case, "0/alpha.water", VOF12_LOWER_ALPHA, "    lowerWall\n    {\n        type            fixedValue;\n        value           uniform 1;\n    }");
    }

    /// The atmosphere made a wall: U noSlip, alpha and p_rgh zeroGradient.
    fn vof12_closed_top(case: &Path) {
        let b = "constant/polyMesh/boundary";
        edit(case, b, "    atmosphere\n    {\n        type            patch;", "    atmosphere\n    {\n        type            wall;");
        edit(case, "0/U", VOF12_ATM_U, "    atmosphere\n    {\n        type            noSlip;\n    }");
        edit(case, "0/alpha.water", VOF12_ATM_ALPHA, VOF12_ATM_ZG);
        edit(case, "0/p_rgh", VOF12_ATM_P, VOF12_ATM_ZG);
    }

    /// The bin tests' own command line on `case`.
    fn vof12_run(case: &Path) -> Result<()> {
        let c = case.to_string_lossy().to_string();
        let o = parse(&argv(&[c.as_str(), "-endTime", "0.004", "-deltaT", "0.0005", "-reportEvery", "1000"]))
            .expect("the command line must parse");
        run(&o)
    }

    /// T-V2 (T20-VOF-12 R-V2): an inlet and a closed top, so the inflow has
    /// nowhere to go; refused before the first step, with nothing written.
    #[test]
    fn a_closed_tank_with_a_net_inflow_is_refused_before_any_step() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        assert!(!ofgpu::io::contract::permissive());
        let case = dam_break("vof12_closed");
        vof12_inlet(&case);
        vof12_closed_top(&case);
        let t = vof12_refused(vof12_run(&case), "inlet + closed top");
        vof12_has_all(&t, VOF12_UNBALANCED, "inlet + closed top");
        assert!(written_time_dirs(&case).is_empty(), "a refused run wrote a time directory");
    }

    /// T-V3 (T20-VOF-12 R-V1): only the atmosphere's p_rgh made
    /// zeroGradient, so its pressureInletOutletVelocity flux is the momentum
    /// predictor's.
    #[test]
    fn a_dam_break_with_no_fixed_p_rgh_is_refused_naming_the_atmosphere() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        assert!(!ofgpu::io::contract::permissive());
        let case = dam_break("vof12_open0");
        edit(&case, "0/p_rgh", VOF12_ATM_P, VOF12_ATM_ZG);
        let t = vof12_refused(vof12_run(&case), "open top");
        vof12_has_all(&t, &["atmosphere", "pressureInletOutletVelocity"], "open top");
        assert!(written_time_dirs(&case).is_empty(), "a refused run wrote a time directory");
    }

    /// T-V4 (T20-VOF-12, the false-positive guard): (a) an inlet balanced by
    /// a fixedValue (0 0.05 0) top is Balanced, and (b) a
    /// variableHeightFlowRateInletVelocity inlet under a closed top is
    /// Adaptive (D6); both still run and write.
    #[test]
    fn a_balanced_pinned_tank_and_an_adaptive_inflow_still_run() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        assert!(!ofgpu::io::contract::permissive());

        let a = dam_break("vof12_balanced");
        vof12_inlet(&a);
        edit(&a, "0/U", VOF12_ATM_U, "    atmosphere\n    {\n        type            fixedValue;\n        value           uniform (0 0.05 0);\n    }");
        edit(&a, "0/alpha.water", VOF12_ATM_ALPHA, VOF12_ATM_ZG);
        edit(&a, "0/p_rgh", VOF12_ATM_P, VOF12_ATM_ZG);
        vof12_run(&a).unwrap_or_else(|e| panic!("(a) balanced: {e}"));
        assert!(!written_time_dirs(&a).is_empty(), "(a) balanced: nothing written");

        let b = dam_break("vof12_vhfr");
        let bd = "constant/polyMesh/boundary";
        edit(&b, bd, "    lowerWall\n    {\n        type            wall;", "    lowerWall\n    {\n        type            patch;");
        edit(
            &b,
            "0/U",
            VOF12_LOWER_U,
            "    lowerWall\n    {\n        type            variableHeightFlowRateInletVelocity;\n        flowRate        3.125e-05;\n        alpha           alpha.water;\n        value           uniform (0 0 0);\n    }",
        );
        edit(
            &b,
            "0/alpha.water",
            VOF12_LOWER_ALPHA,
            "    lowerWall\n    {\n        type            variableHeightFlowRate;\n        lowerBound      0;\n        upperBound      1;\n        value           uniform 1;\n    }",
        );
        vof12_closed_top(&b);
        vof12_run(&b).unwrap_or_else(|e| panic!("(b) adaptive: {e}"));
        assert!(!written_time_dirs(&b).is_empty(), "(b) adaptive: nothing written");
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.12 (T20-VOF-09): the JSONC route
    // ----------------------------------------------------------------------

    use ofgpu::io::case_vof::twin::{base_json, json_text, write_dictionary_twin, Group};
    use serde_json::{json, Value};

    /// Every file under every time directory of `root` but `0`, as bytes.
    /// `written_time_dirs` skips what is not text, and a skipped file cannot
    /// differ.
    fn time_dir_bytes(root: &Path) -> Vec<(String, Vec<u8>)> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(root).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if !e.path().is_dir() || !name.parse::<f64>().is_ok_and(|t| t != 0.0) {
                continue;
            }
            for f in std::fs::read_dir(e.path()).expect("a time directory").flatten() {
                let bytes = std::fs::read(f.path()).expect("a written file");
                out.push((format!("{name}/{}", f.file_name().to_string_lossy()), bytes));
            }
        }
        out.sort();
        out
    }

    /// The first file and line in which two runs differ.
    fn first_difference(a: &[(String, Vec<u8>)], b: &[(String, Vec<u8>)]) -> Option<String> {
        let names = |v: &[(String, Vec<u8>)]| v.iter().map(|x| x.0.clone()).collect::<Vec<_>>();
        if names(a) != names(b) {
            return Some(format!("the files: {:?} against {:?}", names(a), names(b)));
        }
        let (x, y) = a.iter().zip(b).find(|(x, y)| x.1 != y.1)?;
        let (tx, ty) = (String::from_utf8_lossy(&x.1), String::from_utf8_lossy(&y.1));
        let line = tx.lines().zip(ty.lines()).position(|(p, q)| p != q).unwrap_or(0);
        let at = |t: &str| t.lines().nth(line).unwrap_or("<end>").to_string();
        Some(format!("{} line {}: {:?} against {:?}", x.0, line + 1, at(&tx), at(&ty)))
    }

    /// `text` as `<dir>/case.jsonc`.
    fn json_case(dir: &Path, text: &str) -> PathBuf {
        let p = dir.join("case.jsonc");
        std::fs::write(&p, text).expect("write the JSONC case");
        p
    }

    fn run_with(case: &Path, flags: &[&str]) -> Result<()> {
        let c = case.to_string_lossy().to_string();
        let mut v = vec![c.as_str()];
        v.extend_from_slice(flags);
        run(&parse(&argv(&v)).expect("the command line must parse"))
    }

    const TWIN_FLAGS: &[&str] = &["-writeInterval", "0.002", "-reportEvery", "1000"];
    const STEP_FLAGS: &[&str] =
        &["-writeInterval", "0.002", "-reportEvery", "1000", "-endTime", "0.004", "-deltaT", "0.0005"];

    /// Both routes of `g`, run with the same flags and compared byte for
    /// byte; a group other than G1 must also write something else than G1.
    fn twin_gate(g: Group) {
        if Gpu::new(0).is_err() {
            return;
        }
        let dir = scratch_dir(&format!("j9_{g:?}"));
        let flags = if matches!(g, Group::G1 | Group::G1b) { TWIN_FLAGS } else { STEP_FLAGS };
        let case = json_case(&dir, &json_text(g));
        let twin = dir.join("twin");
        write_dictionary_twin(g, &twin).unwrap_or_else(|e| panic!("{g:?}: the twin: {e}"));
        run_with(&case, flags).unwrap_or_else(|e| panic!("{g:?}: the JSONC run: {e}"));
        run_with(&twin, flags).unwrap_or_else(|e| panic!("{g:?}: the dictionary run: {e}"));
        let (j, d) = (time_dir_bytes(&dir.join("case_jsonc")), time_dir_bytes(&twin));
        assert!(!j.is_empty(), "{g:?}: the JSONC run wrote nothing");
        if let Some(at) = first_difference(&j, &d) {
            panic!("{g:?}: JSONC against dictionary, {at}; both kept in {}", dir.display());
        }
        println!("[20.12] twin {g:?}: {} files identical", j.len());
        if g != Group::G1 {
            let base = scratch_dir(&format!("j9_{g:?}_base"));
            let case = json_case(&base, &base_json());
            run_with(&case, flags).expect("the base run");
            let b = time_dir_bytes(&base.join("case_jsonc"));
            // On the files G1 writes too: T or k alone would differ by name.
            let u = |v: &[(String, Vec<u8>)]| {
                v.iter().filter(|(n, _)| b.iter().any(|(m, _)| m == n)).cloned().collect::<Vec<_>>()
            };
            assert!(first_difference(&u(&j), &b).is_some(), "{g:?}: the group's settings moved no field of G1's");
        }
    }

    #[test]
    fn the_jsonc_g1_case_writes_what_its_dictionary_twin_writes() {
        twin_gate(Group::G1);
    }

    #[test]
    fn the_jsonc_g1b_case_writes_what_its_dictionary_twin_writes() {
        twin_gate(Group::G1b);
    }

    #[test]
    fn the_jsonc_g2_case_writes_what_its_dictionary_twin_writes() {
        twin_gate(Group::G2);
    }

    #[test]
    fn the_jsonc_g2w_case_writes_what_its_dictionary_twin_writes() {
        twin_gate(Group::G2w);
    }

    #[test]
    fn the_jsonc_g3_case_writes_what_its_dictionary_twin_writes() {
        twin_gate(Group::G3);
    }

    #[test]
    fn the_jsonc_g4c_case_writes_what_its_dictionary_twin_writes() {
        twin_gate(Group::G4c);
    }

    #[test]
    fn the_jsonc_g4l_case_writes_what_its_dictionary_twin_writes() {
        twin_gate(Group::G4L);
    }

    #[test]
    fn the_jsonc_g4_interface_heat_case_writes_what_its_dictionary_twin_writes() {
        twin_gate(Group::G4H);
    }

    #[test]
    fn the_jsonc_g5_case_writes_what_its_dictionary_twin_writes() {
        twin_gate(Group::G5);
    }

    #[test]
    fn the_jsonc_g6_case_writes_what_its_dictionary_twin_writes() {
        twin_gate(Group::G6);
    }

    /// `text` with each pointer set, or removed by `null`.
    fn mutate(text: &str, edits: &[(&str, Value)]) -> String {
        let mut v: Value = serde_json::from_str(text).expect("the group text is plain JSON");
        for (ptr, to) in edits {
            let (parent, leaf) = ptr.rsplit_once('/').expect("a pointer");
            let at = v.pointer_mut(parent).unwrap_or_else(|| panic!("no {parent}"));
            if to.is_null() {
                at.as_object_mut().expect("an object").remove(leaf);
            } else if let Some(a) = at.as_array_mut() {
                a[leaf.parse::<usize>().expect("an index")] = to.clone();
            } else {
                at[leaf] = to.clone();
            }
        }
        v.to_string()
    }

    /// The text of a run that must be refused.
    fn refused(case: &Path, flags: &[&str], what: &str) -> String {
        match run_with(case, flags) {
            Err(e) => e.to_string(),
            Ok(()) => panic!("{what}: accepted"),
        }
    }

    /// T-J10: what the dictionary route refuses, the JSONC route refuses,
    /// each by its own key.
    #[test]
    fn the_jsonc_route_refuses_what_the_dictionary_route_refuses() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        assert!(!ofgpu::io::contract::permissive());
        let tp = "constant/transportProperties";
        let (sol, sch) = ("system/fvSolution", "system/fvSchemes");
        let append = |c: &Path, file: &str, block: &str| {
            let p = c.join(file);
            let text = std::fs::read_to_string(&p).expect("read");
            std::fs::write(&p, format!("{text}\n{block}")).expect("write");
        };
        let merkle_json = json!({ "model": "Merkle", "pSat": 1000, "UInf": 1, "tInf": 0.001, "Cc": 1e-7, "Cv": 2e-11 });
        let lee_json = json!({ "model": "Lee", "TSat": 350, "latentHeat": 1e5, "rEvap": 1e-4, "rCond": 1e-4 });
        let div = |k: &str, v: &str| json!({ "default": "Gauss upwind", k: v });
        let rho_u = "div(rhoPhi,U)    Gauss linearUpwind grad(U);";
        type Edit<'a> = Box<dyn Fn(&Path) + 'a>;
        let e = |file: &'static str, from: &'static str, to: &'static str| -> Edit<'static> {
            Box::new(move |c: &Path| edit(c, file, from, to))
        };
        let none = || -> Edit<'static> { Box::new(|_: &Path| {}) };
        #[rustfmt::skip]
        let rows: Vec<(&str, Group, Vec<(&str, Value)>, &[&str], &str, Edit<'_>, &str)> = vec![
            // name, group, JSONC edits, flags, JSONC key, dictionary edit, dictionary entry
            ("1 cavitation with T", Group::G3, vec![("/vof/phaseChange", merkle_json)], &[],
                "vof.phaseChange", Box::new(|c| append(c, tp, &merkle())), "phaseChangeModel"),
            ("2 cavitation with RAS and an unbounded k", Group::G2, vec![("/vof/phaseChange", json!({ "model": "Merkle", "pSat": 1000, "UInf": 1, "tInf": 0.001, "Cc": 1e-7, "Cv": 2e-11 }))], &[],
                "div(phi,k) bounded Gauss upwind", Box::new(|c| append(c, tp, &merkle())), "div(phi,k) bounded Gauss upwind"),
            ("3 backward with a checkpoint", Group::G6, vec![], &["-restartWrite", "4"],
                "-restartWrite", none(), "-restartWrite"),
            ("4 Lee without T", Group::G1, vec![("/vof/phaseChange", lee_json)], &[],
                "vof.phaseChange", Box::new(|c| append(c, tp, &lee())), "phaseChangeModel Lee"),
            ("4b InterfaceHeat without T", Group::G1, vec![("/vof/phaseChange", json!({ "model": "InterfaceHeat", "TSat": 350, "latentHeat": 1e5 }))], &[],
                "vof.phaseChange", Box::new(|c| append(c, tp, &interface_heat(""))), "phaseChangeModel InterfaceHeat"),
            ("4c a sigma over 1", Group::G4H, vec![("/vof/phaseChange/sigma", json!(1.5))], &[],
                "InterfaceHeatCoeffs/sigma", e(tp, "sigma 0.5;", "sigma 1.5;"), "InterfaceHeatCoeffs/sigma"),
            ("5 backward with phase change", Group::G4c, vec![("/numerics/ddt", json!("backward"))], &[],
                "numerics.ddt", Box::new(|c| backward(c)), "ddtSchemes/default"),
            ("7 GAMG on U", Group::G1, vec![("/numerics/solvers/1/solver", json!("GAMG"))], &[],
                "numerics.solvers[\"U\"]", e(sol, "    U\n    {\n        solver          PBiCGStab;", "    U\n    {\n        solver          GAMG;"), "solvers/U/solver"),
            ("8 no outer pass", Group::G1, vec![("/numerics/algorithm/outerCorrectors", json!(0))], &[],
                "numerics.algorithm.outerCorrectors", e(sol, "    nCorrectors     2;", "    nCorrectors     2;\n    nOuterCorrectors 0;"), "nOuterCorrectors"),
            ("9 CrankNicolson", Group::G1, vec![("/numerics/ddt", json!("CrankNicolson 0.9"))], &[],
                "numerics.ddt", e(sch, "default         Euler;", "default         CrankNicolson 0.9;"), "ddtSchemes/default"),
            ("10 an alpha scheme", Group::G1, vec![("/numerics/div", div("div(phi,alpha)", "Gauss vanLeer"))], &[],
                "numerics.div.div(phi,alpha)", e(sch, rho_u, "div(rhoPhi,U)    Gauss linear;\n    div(phi,alpha)  Gauss vanLeer;"), "divSchemes/div(phi,alpha)"),
            ("11 a bounded div", Group::G1, vec![("/numerics/div", div("div(rhoPhi,U)", "bounded Gauss upwind"))], &[],
                "numerics.div.div(rhoPhi,U)", e(sch, rho_u, "div(rhoPhi,U)    bounded Gauss upwind;"), "divSchemes/div(rhoPhi,U)"),
            ("12 p_rgh relaxed", Group::G1, vec![("/numerics/relaxation", json!({ "p_rgh": 0.7 }))], &[],
                "numerics.relaxation.p_rgh", e(sol, "        U               0.9;", "        U               0.9;\n        p_rgh           0.7;"), "relaxationFactors/equations/p_rgh"),
            ("14 rho 0", Group::G1, vec![("/vof/phases/1/rho", json!(0))], &[],
                "vof.phases[1].rho", e(tp, "[1 -3 0 0 0 0 0] 1.2;", "[1 -3 0 0 0 0 0] 0;"), "air/rho"),
            ("15 sigma -1", Group::G1, vec![("/vof/sigma", json!(-1))], &[],
                "vof.sigma", e(tp, "[1 0 -2 0 0 0 0] 0.0728;", "[1 0 -2 0 0 0 0] -1;"), "sigma"),
        ];
        let mut n = 0;
        for (i, (what, g, edits, flags, key, prep, entry)) in rows.iter().enumerate() {
            let dir = scratch_dir(&format!("j10_{i}"));
            let case = json_case(&dir, &mutate(&json_text(*g), edits));
            let twin = dir.join("twin");
            write_dictionary_twin(*g, &twin).expect("the twin");
            prep(&twin);
            let j = refused(&case, flags, &format!("{what}, JSONC"));
            assert!(j.contains(key), "{what}, JSONC: does not name {key}: {j}");
            let d = refused(&twin, flags, &format!("{what}, dictionary"));
            assert!(d.contains(entry), "{what}, dictionary: does not name {entry}: {d}");
            assert!(time_dir_bytes(&dir.join("case_jsonc")).is_empty(), "{what}: a refused JSONC run wrote");
            n += 1;
        }
        // 13: energy with -restartFrom a run without it.
        let dir = scratch_dir("j10_13");
        let g1 = json_case(&dir, &base_json());
        run_with(&g1, &["-endTime", "0.0005", "-restartWrite", "1"]).expect("the checkpoint's run");
        let mcr = dir.join("case_jsonc").join("restart.mcr");
        let mcr = mcr.to_string_lossy().to_string();
        let case = json_case(&dir, &json_text(Group::G3));
        let twin = dir.join("twin");
        write_dictionary_twin(Group::G3, &twin).expect("the twin");
        for (route, c) in [("JSONC", &case), ("dictionary", &twin)] {
            let t = refused(c, &["-restartFrom", &mcr], &format!("13 energy with -restartFrom, {route}"));
            assert!(t.contains("no field named \"T\""), "13, {route}: {t}");
        }
        println!("[20.12] T-J10 {} refusals on both routes", n + 1);

        // The parity row: a wall rule that states no T gives
        // thermalWallFunction; whatever that does, both routes do it.
        let dir = scratch_dir("j10_tw");
        let case = json_case(&dir, &mutate(&json_text(Group::G3), &[("/patches/3/T", Value::Null)]));
        let twin = dir.join("twin");
        write_dictionary_twin(Group::G3, &twin).expect("the twin");
        for w in ["lowerWall", "rightWall"] {
            edit(
                &twin,
                "0/T",
                &format!("    {w}\n    {{\n        type            zeroGradient;"),
                &format!("    {w}\n    {{\n        type            thermalWallFunction;"),
            );
        }
        match (run_with(&case, TWIN_FLAGS), run_with(&twin, TWIN_FLAGS)) {
            (Ok(()), Ok(())) => {
                let (j, d) = (time_dir_bytes(&dir.join("case_jsonc")), time_dir_bytes(&twin));
                assert_eq!(first_difference(&j, &d), None, "thermalWallFunction");
                println!("[20.12] T-J10 thermalWallFunction on T: both routes run, {} files identical", j.len());
            }
            (Err(j), Err(d)) => {
                let (j, d) = (j.to_string(), d.to_string());
                assert!(j.contains("thermalWallFunction") && d.contains("thermalWallFunction"), "{j}\n{d}");
                println!("[20.12] T-J10 thermalWallFunction on T: both routes refuse: {j}");
            }
            (j, d) => panic!("thermalWallFunction: JSONC {j:?}, dictionary {d:?}"),
        }
    }

    /// T-J11: what only a JSONC case can state, refused by its key before
    /// anything is written, and the shared loaders' refusal of a `vof` block.
    #[test]
    fn the_jsonc_only_refusals_name_their_key() {
        let _g = ofgpu::io::contract::permissive_test_guard();
        assert!(!ofgpu::io::contract::permissive());
        let gas = json!({ "gamma": 1.4, "W": 0.029, "viscosity": { "model": "const", "mu": 0 }, "pOperating": 1e5 });
        #[rustfmt::skip]
        let rows: Vec<(&str, Vec<(&str, Value)>)> = vec![
            ("vof", vec![("/vof", Value::Null), ("/initial/alpha", Value::Null), ("/initial/regions", Value::Null)]),
            ("output", vec![("/output", json!({ "exact": { "format": "vtu" } }))]),
            ("sources", vec![("/sources", json!([{ "type": "momentumSource", "field": "U", "bodyForce": [1, 0, 0] }]))]),
            ("motion", vec![("/motion", json!({ "patches": [ { "patch": "leftWall", "rule": "fixed" } ] }))]),
            ("parcels", vec![("/parcels", json!({ "capacity": 10, "injectors": [] }))]),
            ("species", vec![("/species", json!({ "names": ["O2", "N2"] }))]),
            ("chemistry", vec![("/chemistry", json!({ "mechanism": "a.ck", "thermo": "b.dat" }))]),
            ("combustion", vec![("/combustion", json!({ "model": "laminar" }))]),
            ("radiation", vec![("/radiation", json!({ "model": "P1" }))]),
            ("dust", vec![("/dust", json!({ "thermo": "formula", "phi": 0.62 }))]),
            ("vent", vec![("/vent", json!({ "normal": [1, 0, 0], "pStat": 5000 }))]),
            ("physics.compressible", vec![("/physics/compressible", gas.clone())]),
            ("numerics.solvers", vec![("/numerics/solvers/0/match", json!("p"))]),
            ("numerics.div.div(phi,Y)", vec![("/numerics/div", json!({ "default": "Gauss upwind", "div(phi,Y)": "Gauss upwind" }))]),
        ];
        for (key, edits) in &rows {
            let dir = scratch_dir("j11");
            let case = json_case(&dir, &mutate(&base_json(), edits));
            let t = refused(&case, TWIN_FLAGS, key);
            assert!(t.starts_with(key), "{key}: {t}");
            assert!(t.contains("20.12") || *key == "motion", "{key}: {t}");
            let left: Vec<_> = std::fs::read_dir(&dir).expect("scratch").flatten().map(|e| e.file_name()).collect();
            assert_eq!(left, ["case.jsonc"], "{key}: a refused run left something behind");
        }

        // The other drivers' seam: the vof text answers, ahead of the gas
        // block's (SPEC-LIT 125.8.3 keeps that one last).
        let dir = scratch_dir("j11_seam");
        for (what, text) in [
            ("a vof case", base_json()),
            ("a vof case with a gas block", mutate(&json_text(Group::G3), &[("/physics/compressible", gas)])),
        ] {
            let case = json_case(&dir, &text);
            for (loader, r) in [
                ("load_case", common::load_case(&case)),
                ("load_case_with", common::load_case_with(&case, true)),
                ("load_case_vented", common::load_case_vented(&case)),
                ("load_case_reading", common::load_case_reading(&case, true)),
            ] {
                let t = r.err().unwrap_or_else(|| panic!("{loader} took {what}")).to_string();
                assert_eq!(
                    t, "vof: the vof block is run by ofgpu-vof (SPEC-LIT 20.12); this driver solves one phase",
                    "{loader}, {what}"
                );
            }
        }
    }

    /// T-J12 (D): a JSONC run writes under `<stem>_jsonc/` only, and resumes
    /// from its own checkpoint as its twin does.
    #[test]
    fn a_jsonc_run_writes_only_under_its_output_directory() {
        if Gpu::new(0).is_err() {
            return;
        }
        let dir = scratch_dir("j12");
        let case = json_case(&dir, &base_json());
        let twin = scratch_dir("j12_twin").join("twin");
        write_dictionary_twin(Group::G1, &twin).expect("the twin");
        let mut w = TWIN_FLAGS.to_vec();
        w.extend(["-restartWrite", "4"]);
        let half = [w.as_slice(), &["-endTime", "0.002"]].concat();
        run_with(&case, &half).expect("the JSONC run to its checkpoint");
        run_with(&twin, &half).expect("the twin's run to its checkpoint");
        let mut left: Vec<_> = std::fs::read_dir(&dir).expect("scratch").flatten().map(|e| e.file_name()).collect();
        left.sort();
        assert_eq!(left, ["case.jsonc", "case_jsonc"], "written beside the case file");
        let ck = |root: &Path| root.join("restart.mcr").to_string_lossy().to_string();
        let out = dir.join("case_jsonc");
        assert!(out.join("restart.mcr").exists(), "no checkpoint under case_jsonc/");
        for (c, mcr) in [(&case, ck(&out)), (&twin, ck(&twin))] {
            run_with(c, &["-restartFrom", &mcr, "-reportEvery", "1000", "-writeInterval", "1"]).expect("the resumed run");
        }
        let last = |root: &Path| {
            let mut v = time_dir_bytes(root);
            v.retain(|(n, _)| n.starts_with("0.004/"));
            v
        };
        let (j, d) = (last(&out), last(&twin));
        assert!(!j.is_empty(), "the resumed run wrote no 0.004/");
        assert_eq!(first_difference(&j, &d), None, "the resumed runs");
        println!("[20.12] T-J12 resumed: {} files identical", j.len());
    }

    /// T-V2's JSONC twin (T20-VOF-12 R-V2): the check runs on the lowered
    /// case too, before a step or a write.
    #[test]
    fn a_closed_jsonc_tank_with_a_net_inflow_is_refused_before_any_step() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        assert!(!ofgpu::io::contract::permissive());
        let inlet = json!({
            "match": "lowerWall", "kind": "inlet",
            "U": { "type": "fixedValue", "value": [0, 0.05, 0] }, "alpha": { "type": "fixedValue", "value": 1 }
        });
        let dir = scratch_dir("j12_closed");
        // The atmosphere's rule becomes the inlet's, so `.*` makes the top a
        // wall.
        let case = json_case(&dir, &mutate(&base_json(), &[("/patches/1", inlet)]));
        let t = vof12_refused(run_with(&case, TWIN_FLAGS), "a JSONC inlet under a closed top");
        vof12_has_all(&t, VOF12_UNBALANCED, "a JSONC inlet under a closed top");
        assert!(time_dir_bytes(&dir.join("case_jsonc")).is_empty(), "a refused run wrote a time directory");

        // R-V1: an open top whose p_rgh nothing fixes.
        let dir = scratch_dir("j12_open");
        let open = json!({ "match": "atmosphere", "kind": "open" });
        let case = json_case(&dir, &mutate(&base_json(), &[("/patches/1", open)]));
        let t = vof12_refused(run_with(&case, TWIN_FLAGS), "a JSONC tank with no fixed p");
        vof12_has_all(&t, &["atmosphere", "inletOutlet", "momentum predictor"], "a JSONC tank with no fixed p");
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.13 (T20-VOF-10a): THINC
    // ----------------------------------------------------------------------

    const THINC_FLAGS: &[&str] = &["-endTime", "0.004", "-deltaT", "0.0005", "-reportEvery", "1000"];

    /// `dam_break` with `scheme` on `div(phi,alpha.water)` and no `cAlpha`.
    fn thinc_dam_break(tag: &str, scheme: &str) -> PathBuf {
        let case = dam_break(tag);
        let rho_u = "    div(rhoPhi,U)    Gauss upwind;\n";
        edit(&case, "system/fvSchemes", rho_u, &format!("{rho_u}    div(phi,alpha.water) {scheme};\n"));
        edit(&case, "system/fvSolution", "    cAlpha          1;\n", "");
        case
    }

    /// F5 (SPEC-LIT 20.20): the shipped nitrogen tank on fewer cells, by name,
    /// with the numbers that run prints typed in, and as a case directory by
    /// name write the same files; the name, the pressure and a number of the
    /// case's own each move them.
    #[test]
    fn a_named_fluid_writes_what_its_numbers_typed_in_write_and_each_word_moves_the_answer() {
        if let Ok(case) = std::env::var("OFGPU_TEST_FLUID_CASE") {
            return run_with(Path::new(&case), SHORT).expect("the child's run");
        }
        const SHORT: &[&str] = &["-endTime", "0.02", "-writeInterval", "0.01", "-reportEvery", "1000", "-tankHistory"];
        if Gpu::new(0).is_err() {
            return;
        }
        let dir = scratch_dir("slo04b");
        let shipped = read_case_jsonc(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases/nitrogenTankAccurate.jsonc"));
        let mut v = serde_json::to_value(shipped.expect("the shipped tank reads")).expect("a tree");
        v["mesh"]["cells"] = json!([25, 20, 1]);
        v["vof"] = json!({ "fluid": "nitrogen", "pressure": 101325, "phaseChange": { "model": "InterfaceHeat", "layer": "age" },
            "motion": v["vof"]["motion"] });
        let place = |tag: &str, v: &Value| {
            let d = dir.join(tag);
            std::fs::create_dir_all(&d).expect("a folder");
            json_case(&d, &v.to_string())
        };
        let files = |case: &Path| {
            let root = case.parent().expect("a folder").join("case_jsonc");
            let mut f = time_dir_bytes(&root);
            f.push(("tankHistory".into(), history(&root).expect("a history").into_bytes()));
            f
        };
        let named = place("named", &v);
        let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
            .args(["--exact", "vof_tests::a_named_fluid_writes_what_its_numbers_typed_in_write_and_each_word_moves_the_answer"])
            .arg("--nocapture")
            .env("OFGPU_TEST_FLUID_CASE", &named)
            .output()
            .expect("the child runs");
        let said = String::from_utf8_lossy(&out.stdout).to_string();
        assert!(out.status.success(), "{said}\n{}", String::from_utf8_lossy(&out.stderr));
        let by_name = files(&named);

        // What the run printed, typed into a case without the name.
        assert!(said.contains("  nitrogen at 101325 Pa: saturated at 77.35500 K, molar mass 28.01348 g/mol"), "{said}");
        let mut typed = v.clone();
        let vof = typed["vof"].as_object_mut().expect("the block");
        vof.remove("fluid");
        vof.remove("pressure");
        vof.insert("phases".into(), json!([{ "name": "nitrogenLiquid" }, { "name": "nitrogenVapour" }]));
        let mut numbers = 0;
        for l in said.lines().filter(|l| l.ends_with(" (the table)")) {
            let (key, value) = l.trim().split_once(" = ").expect("a number");
            let at = format!("/{}", key.replace(['.', '['], "/").replace(']', ""));
            let (block, key) = at.rsplit_once('/').expect("a key");
            let value: f64 = value.split(' ').next().and_then(|n| n.parse().ok()).expect("its value");
            typed.pointer_mut(block).expect("its block")[key] = json!(value);
            numbers += 1;
        }
        assert_eq!(numbers, 11, "{said}");
        let run = |tag: &str, v: &Value| {
            let case = place(tag, v);
            run_with(&case, SHORT).unwrap_or_else(|e| panic!("{tag}: {e}"));
            files(&case)
        };
        assert!(by_name.len() > 6, "{} files", by_name.len());
        assert_eq!(first_difference(&by_name, &run("typed", &typed)), None, "the numbers typed in");

        for (tag, ptr, to) in [
            ("name", "/vof/fluid", json!("oxygen")),
            ("pressure", "/vof/pressure", json!(103000)),
            ("own", "/vof/phaseChange/latentHeat", json!(2.5e5)),
        ] {
            let (block, key) = ptr.rsplit_once('/').expect("a pointer");
            let mut w = v.clone();
            w.pointer_mut(block).expect("the block")[key] = to;
            let moved = run(tag, &w);
            assert!(first_difference(&moved, &by_name).is_some(), "{ptr} moved nothing");
        }

        // The directory: the generated dam break as nitrogen under a warm start.
        let tank = |tag: &str, text: &str| {
            let case = energy_dam_break(tag);
            std::fs::write(case.join("constant").join("transportProperties"), text).expect("write");
            let alpha = std::fs::read(case.join("0").join("alpha.water")).expect("0/alpha.water");
            std::fs::write(case.join("0").join("alpha.nitrogenLiquid"), alpha).expect("write");
            run_with(&case, &["-endTime", "0.004", "-deltaT", "0.0005", "-writeInterval", "0.002", "-reportEvery", "1000"])
                .unwrap_or_else(|e| panic!("{tag}: {e}"));
            time_dir_bytes(&case)
        };
        let lee = "phaseChangeModel Lee;\nLeeCoeffs { rEvap 1e-4; rCond 1e-4;";
        let named = tank("slo04bDir", &format!("fluid nitrogen;\npressure 101325;\n{lee} }}\n"));
        let n = ofgpu::saturation::Fluid::Nitrogen.at_pressure(101325.0).expect("nitrogen at 1 atm");
        let phase = |p: ofgpu::saturation::Phase| format!("rho {:.8e}; mu {:.8e}; cp {:.8e}; kappa {:.8e};", p.rho, p.mu, p.cp, p.kappa);
        let typed = tank(
            "slo04bDirTyped",
            &format!(
                "phases (nitrogenLiquid nitrogenVapour);\nnitrogenLiquid {{ {} }}\nnitrogenVapour {{ {} }}\nsigma {:.8e};\n\
                 {lee} TSat {:.8e}; latentHeat {:.8e}; }}\n",
                phase(n.liquid), phase(n.vapour), n.sigma, n.t, n.latent
            ),
        );
        assert!(named.len() > 6);
        assert_eq!(first_difference(&named, &typed), None, "a directory by name");
        println!("[20.20] F5: {} files of a JSONC case and {} of a directory identical", by_name.len(), named.len());
    }

    /// What `ofgpu-vof` prints for `case`: this test binary again, on the one
    /// test that finds the case in the environment and runs it.
    fn printed(case: &Path) -> String {
        let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
            .args(["--exact", "vof_tests::a_thinc_run_reads_its_scheme_and_moves_the_answer", "--nocapture"])
            .env("OFGPU_TEST_THINC_CASE", case)
            .output()
            .expect("the child runs");
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).to_string()
    }

    /// T-T1: the scheme, its beta and its surface each reach the fields, and
    /// the banner says so; a run without THINC says nothing.
    #[test]
    fn a_thinc_run_reads_its_scheme_and_moves_the_answer() {
        if Gpu::new(0).is_err() {
            return;
        }
        if let Some(case) = std::env::var_os("OFGPU_TEST_THINC_CASE") {
            run_with(Path::new(&case), THINC_FLAGS).expect("the case runs");
            return;
        }
        let alpha = |case: &Path| written(case, "alpha.water").expect("the run wrote alpha.water");
        let line = "THINC: div(phi,alpha.water) Gauss THINC 1.5: the alpha step's high-order face value is the face \
                    average of a tanh reconstruction of the upwind cell (SPEC-LIT 20.13); cAlpha compression off";

        let plain = dam_break("thPlain");
        let text = printed(&plain);
        assert!(!text.contains("THINC"), "(e) a plain run prints a THINC line:\n{text}");

        let a = thinc_dam_break("thA", "Gauss THINC 1.5");
        let text = printed(&a);
        assert!(text.contains(line), "(d) no banner line in:\n{text}");
        assert_ne!(alpha(&a), alpha(&plain), "(a) THINC wrote what the compression writes");

        let b = thinc_dam_break("thB", "Gauss THINC 2.5");
        run_with(&b, THINC_FLAGS).expect("(b) runs");
        assert_ne!(alpha(&b), alpha(&a), "(b) beta moved nothing");
        let c = thinc_dam_break("thC", "Gauss THINCQQ 1.5");
        run_with(&c, THINC_FLAGS).expect("(c) runs");
        assert_ne!(alpha(&c), alpha(&a), "(c) the quadratic surface moved nothing");
    }

    /// T-T2: what a THINC run cannot honour is refused by name.
    #[test]
    fn a_thinc_run_refuses_what_it_cannot_honour() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        assert!(!ofgpu::io::contract::permissive());
        let check = |row: &str, case: &Path, wanted: &[&str]| {
            let e = run_with(case, THINC_FLAGS).err().unwrap_or_else(|| panic!("({row}) ran")).to_string();
            for w in wanted {
                assert!(e.contains(w), "({row}) {e} does not name {w}");
            }
        };
        let kept = thinc_dam_break("thKept", "Gauss THINC 1.5");
        edit(&kept, "system/fvSolution", "    nCorrectors     3;", "    nCorrectors     3;\n    cAlpha          1;");
        check("a", &kept, &["cAlpha", "SPEC-LIT 20.13"]);
        let phirb = thinc_dam_break("thPhirb", "Gauss THINC 1.5;\n    div(phirb,alpha.water) Gauss linear");
        check("b", &phirb, &["div(phirb,alpha.water)", "SPEC-LIT 20.13"]);
        check("c", &thinc_dam_break("thBeta", "Gauss THINC 9"), &["beta", "div(phi,alpha.water)"]);
    }

    /// T-T3: THINC keeps nothing across a step, so a run resumed from a
    /// checkpoint writes the straight run's bytes.
    #[test]
    fn a_thinc_run_restarts_bit_for_bit() {
        if Gpu::new(0).is_err() {
            return;
        }
        let straight = thinc_dam_break("thS", "Gauss THINC 1.5");
        run_with(&straight, THINC_FLAGS).expect("the straight run");
        let resumed = thinc_dam_break("thR", "Gauss THINC 1.5");
        run_with(&resumed, &["-endTime", "0.002", "-deltaT", "0.0005", "-reportEvery", "1000", "-restartWrite", "4"])
            .expect("the first half");
        let mcr = resumed.join("restart.mcr").to_string_lossy().to_string();
        let mut flags = THINC_FLAGS.to_vec();
        flags.extend(["-restartFrom", mcr.as_str()]);
        run_with(&resumed, &flags).expect("the second half");
        for f in ["alpha.water", "U", "p_rgh"] {
            let (s, r) = (written(&straight, f), written(&resumed, f));
            assert!(s.is_some(), "{f} was not written");
            assert!(s == r, "{f}: the resumed run differs from the straight one");
        }
    }

    /// T-J7: G7's JSONC case and its dictionary twin, byte for byte.
    #[test]
    fn the_thinc_twin_writes_the_same_bytes() {
        twin_gate(Group::G7);
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.14 (SLO-01): the moving tank
    // ----------------------------------------------------------------------

    const MOTION: &str = "centre (0.125 0.01 0);\nrampTime 0.003;\n\
        translation { x ( { amplitude 0.002; period 0.02; phase 30; } ); }\n\
        rotation { z ( { amplitude 4; period 0.03; phase 20; } ); }\n";

    fn moving_dam_break(tag: &str, motion: &str) -> PathBuf {
        let case = dam_break(tag);
        std::fs::write(case.join("constant").join("tankMotionDict"), motion).expect("write");
        case
    }

    fn history(case: &Path) -> Option<String> {
        std::fs::read_to_string(case.join("tankHistory.csv")).ok()
    }

    /// Every entry of the motion reaches the fields, a table included, and
    /// the file has the stated columns, one row per step, and the motion the
    /// case states.
    #[test]
    fn each_motion_entry_moves_the_answer_and_the_history_records_it() {
        if Gpu::new(0).is_err() {
            return;
        }
        let fields = |case: &Path| (written(case, "alpha.water").expect("alpha"), written(case, "U").expect("U"));
        let run = |tag: &str, motion: &str| {
            let case = moving_dam_break(tag, motion);
            run_with(&case, THINC_FLAGS).unwrap_or_else(|e| panic!("{tag}: {e}"));
            case
        };
        let base = run("moBase", MOTION);
        let still = dam_break("moStill");
        run_with(&still, THINC_FLAGS).expect("the still run");
        assert!(history(&still).is_none(), "a run without a motion wrote a history");
        assert_ne!(fields(&base), fields(&still), "the motion moved nothing");
        for (tag, from, to) in [
            ("moCentre", "0.125 0.01 0", "0.0 0.05 0"),
            ("moRamp", "rampTime 0.003", "rampTime 0.006"),
            ("moAmp", "amplitude 0.002", "amplitude 0.004"),
            ("moPeriod", "period 0.02;", "period 0.05;"),
            ("moPhase", "phase 30", "phase 90"),
            ("moAngle", "amplitude 4", "amplitude 2"),
            ("moRollPeriod", "period 0.03", "period 0.06"),
            ("moRollPhase", "phase 20", "phase 70"),
        ] {
            assert!(MOTION.contains(from), "{tag}");
            assert_ne!(fields(&run(tag, &MOTION.replace(from, to))), fields(&base), "{tag} moved nothing");
        }
        let table = dam_break("moTable");
        std::fs::write(table.join("constant").join("tankMotionDict"), "centre (0 0 0);\ntable \"roll.csv\";\n")
            .expect("write");
        let rows: String = (0..9).map(|i| format!("{} 0 0 0 0 0 {}\n", 1e-3 * i as f64, (i * i) as f64)).collect();
        std::fs::write(table.join("constant").join("roll.csv"), rows).expect("write");
        run_with(&table, THINC_FLAGS).expect("the table run");
        assert_ne!(fields(&table), fields(&still), "the table moved nothing");

        let text = history(&base).expect("the history");
        let mut lines = text.lines();
        assert_eq!(
            lines.next(),
            Some("t,tx,ty,tz,rx,ry,rz,geffx,geffy,geffz,liquidVolume,cx,cy,cz,interfaceArea"),
            "the columns"
        );
        let rows: Vec<Vec<f64>> =
            lines.map(|l| l.split(',').map(|w| w.parse().expect("a number")).collect()).collect();
        assert_eq!(rows.len(), 9, "the initial state and one row per step");
        let motion = TankMotion::new(&TankMotionSpec::from_dict_text(MOTION).expect("reads"), Path::new("."))
            .expect("harmonics");
        for (i, r) in rows.iter().enumerate() {
            assert_eq!(r.len(), 15, "row {i}");
            assert!((r[0] - 5e-4 * i as f64).abs() < 1e-8, "row {i} is at t = {}", r[0]);
            let (p, f) = (motion.pose(r[0]), motion.frame(r[0], ofgpu::DVec3::new(0.0, -9.81, 0.0)));
            let want = [p.q[0], p.q[1], p.q[2], 0.0, 0.0, p.q[5].to_degrees(), f.g_eff.x, f.g_eff.y, f.g_eff.z];
            for (k, w) in want.iter().enumerate() {
                assert!((r[k + 1] - w).abs() <= 1e-5 * w.abs().max(1e-3), "row {i} column {}: {} {w}", k + 1, r[k + 1]);
            }
            assert!(r[10] > 0.0 && r[14] > 0.0 && (0.0..0.25).contains(&r[11]) && (0.0..0.15).contains(&r[12]));
        }
        assert!(rows[0][11] != rows[8][11], "the centroid stood still");
    }

    /// `-tankHistory` writes the file for a tank at rest and moves no field;
    /// `-noWrite` writes none; phase change adds its column.
    #[test]
    fn the_tank_history_flag_writes_the_file_alone() {
        if Gpu::new(0).is_err() {
            return;
        }
        let with_flag = |flag: &'static str| {
            let mut f = THINC_FLAGS.to_vec();
            f.push(flag);
            f
        };
        let (a, b) = (dam_break("thiPlain"), dam_break("thiFlag"));
        run_with(&a, THINC_FLAGS).expect("plain");
        run_with(&b, &with_flag("-tankHistory")).expect("with the flag");
        let (x, y) = (time_dir_bytes(&a), time_dir_bytes(&b));
        assert!(!x.is_empty() && first_difference(&x, &y).is_none(), "{:?}", first_difference(&x, &y));
        assert!(history(&a).is_none());
        let text = history(&b).expect("the history");
        assert_eq!(text.lines().count(), 10);
        let second = text.lines().nth(2).expect("a row");
        assert!(second.contains(",0e0,0e0,0e0,0e0,0e0,0e0,0e0,-9.8"), "{second}");

        let quiet = moving_dam_break("thiQuiet", MOTION);
        run_with(&quiet, &with_flag("-noWrite")).expect("-noWrite");
        assert!(history(&quiet).is_none(), "-noWrite wrote a history");

        let dir = scratch_dir("thiKunz");
        let mut v: Value = serde_json::from_str(&json_text(Group::G4c)).expect("plain JSON");
        v["vof"]["motion"] = json!({ "translation": { "x": [ { "amplitude": 0.001, "period": 0.02 } ] } });
        run_with(&json_case(&dir, &v.to_string()), THINC_FLAGS).expect("cavitation in a moving tank");
        let text = history(&dir.join("case_jsonc")).expect("the history");
        assert!(text.lines().next().is_some_and(|l| l.ends_with(",interfaceArea,liquidMassRate")), "{text}");
        assert!(text.lines().skip(1).all(|l| l.split(',').count() == 16), "{text}");
    }

    /// A run resumed half way writes the straight run's fields and history.
    #[test]
    fn a_moving_tank_restarts_with_the_same_history() {
        if Gpu::new(0).is_err() {
            return;
        }
        let straight = moving_dam_break("moS", MOTION);
        run_with(&straight, THINC_FLAGS).expect("the straight run");
        let resumed = moving_dam_break("moR", MOTION);
        // One step past the checkpoint: its row is the one to drop.
        run_with(&resumed, &["-endTime", "0.0025", "-deltaT", "0.0005", "-reportEvery", "1000", "-restartWrite", "4"])
            .expect("the first part");
        assert_eq!(history(&resumed).expect("a history").lines().count(), 7);
        let mcr = resumed.join("restart.mcr").to_string_lossy().to_string();
        let mut flags = THINC_FLAGS.to_vec();
        flags.extend(["-restartFrom", mcr.as_str()]);
        run_with(&resumed, &flags).expect("the second part");
        for f in ["alpha.water", "U", "p_rgh"] {
            assert!(written(&straight, f).is_some() && written(&straight, f) == written(&resumed, f), "{f} differs");
        }
        assert_eq!(history(&straight), history(&resumed), "the histories differ");

        let p = resumed.join("tankHistory.csv");
        std::fs::write(&p, "t,x\n0,1\n").expect("write");
        let e = run_with(&resumed, &flags).expect_err("another file").to_string();
        assert!(e.contains("tankHistory.csv") && e.contains("SPEC-LIT 20.14"), "{e}");
    }

    /// What the mesh or the table cannot carry is refused before a step.
    #[test]
    fn a_motion_the_run_cannot_honour_is_refused_before_a_step() {
        if Gpu::new(0).is_err() {
            return;
        }
        let refused = |tag: &str, motion: &str, wanted: &[&str]| {
            let case = moving_dam_break(tag, motion);
            std::fs::write(case.join("constant").join("m.csv"), "0 0 0 0 0 0 0\n1e-3 0 0 0 0 0 1\n2e-3 0 0 0 0 0 0\n3e-3 0 0 0 0 0 1\n")
                .expect("write");
            let e = run_with(&case, THINC_FLAGS).err().unwrap_or_else(|| panic!("{tag} ran")).to_string();
            for w in wanted {
                assert!(e.contains(w), "{tag}: {e} does not name {w}");
            }
            assert!(history(&case).is_none() && time_dir_bytes(&case).is_empty(), "{tag} wrote something");
        };
        refused("moZ", "translation { z ( { amplitude 1; period 1; } ); }", &["translation.z", "empty"]);
        refused("moX", "centre (0 0 0); rotation { x ( { amplitude 1; period 1; } ); }", &["rotation.x", "empty"]);
        refused("moT", "centre (0 0 0); table m.csv;", &["m.csv", "0 s to 0.003 s", "endTime 0.004"]);
        refused("moK", "centre (0 0 0); tabel m.csv;", &["tabel", "tankMotionDict"]);
    }

    /// T-J8: the JSONC motion and its dictionary twin, byte for byte.
    #[test]
    fn the_moving_tank_twin_writes_the_same_bytes() {
        twin_gate(Group::G8);
    }

    // ----------------------------------------------------------------------
    //  SPEC-LIT 20.15 (SLO-01b): gravity at the interface's potential
    // ----------------------------------------------------------------------

    fn sharp_dam_break(tag: &str) -> PathBuf {
        let case = dam_break(tag);
        edit(&case, "system/fvSolution", "    nCorrectors     3;", "    nCorrectors     3;\n    interfaceGravity sharp;");
        case
    }

    /// T5: the key moves the answer and the banner says so, `mixture` is the
    /// run without it, and a resumed run writes the straight run's bytes.
    #[test]
    fn the_interface_gravity_key_moves_the_answer_and_restarts() {
        if Gpu::new(0).is_err() {
            return;
        }
        let fields = |case: &Path| ["alpha.water", "U", "p_rgh"].map(|f| written(case, f).expect(f));
        let banner = "gravity: interfaceGravity sharp";
        let plain = dam_break("igPlain");
        run_with(&plain, THINC_FLAGS).expect("the plain run");
        let named = dam_break("igMixture");
        edit(&named, "system/fvSolution", "    nCorrectors     3;", "    nCorrectors     3;\n    interfaceGravity mixture;");
        run_with(&named, THINC_FLAGS).expect("mixture");
        assert!(fields(&named) == fields(&plain), "mixture is not the run without the key");
        let sharp = sharp_dam_break("igSharp");
        let text = printed(&sharp);
        assert!(text.contains(banner), "no banner line in:\n{text}");
        for (f, (a, b)) in ["alpha.water", "U", "p_rgh"].iter().zip(fields(&sharp).iter().zip(&fields(&plain))) {
            assert!(a != b, "{f}: sharp moved nothing");
        }

        let resumed = sharp_dam_break("igResumed");
        run_with(&resumed, &["-endTime", "0.002", "-deltaT", "0.0005", "-reportEvery", "1000", "-restartWrite", "4"])
            .expect("the first half");
        let mcr = resumed.join("restart.mcr").to_string_lossy().to_string();
        let mut flags = THINC_FLAGS.to_vec();
        flags.extend(["-restartFrom", mcr.as_str()]);
        run_with(&resumed, &flags).expect("the second half");
        assert!(fields(&resumed) == fields(&sharp), "the resumed run differs from the straight one");
    }

    /// T5: what the option cannot stand beside is refused by name.
    #[test]
    fn a_sharp_gravity_refuses_what_it_cannot_honour() {
        if Gpu::new(0).is_err() {
            return;
        }
        let _g = ofgpu::io::contract::permissive_test_guard();
        assert!(!ofgpu::io::contract::permissive());
        let check = |row: &str, case: &Path, flags: &[&str], wanted: &[&str]| {
            let e = run_with(case, flags).err().unwrap_or_else(|| panic!("({row}) ran")).to_string();
            for w in wanted.iter().chain(&["interfaceGravity", "20.15"]) {
                assert!(e.contains(w), "({row}) {e} does not name {w}");
            }
        };
        let word = sharp_dam_break("igWord");
        edit(&word, "system/fvSolution", "interfaceGravity sharp;", "interfaceGravity smooth;");
        check("word", &word, THINC_FLAGS, &["PIMPLE/interfaceGravity", "smooth", "mixture", "sharp"]);
        let mut split = THINC_FLAGS.to_vec();
        split.push("-forceSplitDouble");
        check("split", &sharp_dam_break("igSplit"), &split, &["-forceSplitDouble"]);
    }

    /// Every group of 20.12's twins with the key on: a fixed and an adaptive
    /// step, k-epsilon, kOmegaSST, Marangoni, Merkle, Lee, GAMG, backward,
    /// THINC and a moving tank. Each runs, keeps alpha in its bounds and,
    /// without a phase change, the water it began with.
    #[test]
    fn a_sharp_gravity_runs_beside_every_other_option() {
        if Gpu::new(0).is_err() {
            return;
        }
        let mut flags = STEP_FLAGS.to_vec();
        flags.push("-tankHistory");
        for g in Group::ALL {
            let run = |key: &str| {
                let dir = scratch_dir(&format!("ig_{g:?}_{key}"));
                let mut v: Value = serde_json::from_str(&json_text(g)).expect("plain JSON");
                v["vof"]["interfaceGravity"] = json!(key);
                run_with(&json_case(&dir, &v.to_string()), &flags).unwrap_or_else(|e| panic!("{g:?} {key}: {e}"));
                let out = dir.join("case_jsonc");
                let last = std::fs::read_dir(&out)
                    .expect("the output directory")
                    .flatten()
                    .filter_map(|e| e.file_name().to_string_lossy().parse::<f64>().ok().map(|t| (t, e.path())))
                    .fold((0.0, PathBuf::new()), |m, e| if e.0 > m.0 { e } else { m })
                    .1;
                let read = |f: &str| written_internal(&last.join(f).to_string_lossy());
                // The liquid volume, in full where the fields hold six digits.
                let text = history(&out).expect("tankHistory.csv");
                let water = |l: &str| l.split(',').nth(10).expect("a column").parse::<f64>().expect("a volume");
                let kept = water(text.lines().last().expect("a row")) / water(text.lines().nth(1).expect("a row")) - 1.0;
                (read("alpha.water"), read("p_rgh"), std::fs::read(last.join("U")).expect("U"), kept)
            };
            let (a, p, u, kept) = run("sharp");
            let (_, _, u_mixture, plain) = run("mixture");
            let (lo, hi) = a.iter().fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
            println!(
                "[20.15] beside {g:?}: alpha from {lo:.3e} to 1 {:+.3e}, water {kept:+.3e}, and {plain:+.3e} without the key",
                hi - 1.0
            );
            let tol = ofgpu::precision::roundoff_tol(1e-9);
            assert!(lo >= -tol && hi <= 1.0 + tol, "{g:?}: alpha left its bounds");
            assert!(p.iter().all(|v| v.is_finite()), "{g:?}: p_rgh is not finite");
            assert!(u != u_mixture, "{g:?}: the key moved nothing");
            if !matches!(g, Group::G4c | Group::G4L | Group::G4H) {
                assert!(kept.abs() <= tol, "{g:?}: the water changed by {kept:e}");
            }
        }
    }

    // ----------------------------------------------------------------------
    //  SLO-03: checkpoints with T, phase change, RAS and an adaptive step
    // ----------------------------------------------------------------------

    /// The two closure entries `bounded`, as phase change asks (SPEC-LIT 20.6).
    fn bound(case: &Path, diss: &str) {
        edit(case, "system/fvSchemes", "div(phi,k)      Gauss", "div(phi,k)      bounded Gauss");
        let entry = format!("div(phi,{diss}) ");
        edit(case, "system/fvSchemes", &format!("{entry}Gauss"), &format!("{entry}bounded Gauss"));
    }

    /// [`run_with`] in a child that prints: the last line on the evaporated
    /// mass, empty without InterfaceHeat.
    fn run_told(case: &Path, flags: &[&str]) -> String {
        let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
            .args(["--exact", "vof_tests::a_resumed_run_is_the_straight_one", "--nocapture"])
            .env("OFGPU_TEST_RESUME", format!("{}\n{}", case.display(), flags.join("\n")))
            .output()
            .expect("the child runs");
        let text = String::from_utf8_lossy(&out.stdout).to_string();
        assert!(out.status.success(), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
        text.lines().filter(|l| l.starts_with("evaporated ") || l.starts_with("largest T")).collect()
    }

    const SCHRAGE: &str = "    kinetics Schrage;\n    sigma 0.5;\n    molarMass 0.02;\n    pRef 1e5;\n";

    /// The cases of R4: a name, the case, and its own flags.
    fn resume_cases(tag: &str) -> Vec<(&'static str, PathBuf, Vec<&'static str>)> {
        let t = |s: &str| format!("rs{tag}{s}");
        let turbulent = |s: &str, model: &str, energy: bool, block: &str| {
            let case = ras_dam_break(&t(s), model);
            bound(&case, if model == "kOmegaSST" { "omega" } else { "epsilon" });
            if energy {
                add_energy(&case);
            }
            append_block(&case, block);
            case
        };
        let full = turbulent("Full", "kOmegaSST", true, &interface_heat(""));
        edit(&full, "system/fvSchemes", RHO_U, &format!("{RHO_U}\n    div(phi,alpha.water) Gauss THINC 1.5;"));
        edit(&full, "system/fvSolution", "    cAlpha          1;\n", "");
        std::fs::write(full.join("constant").join("tankMotionDict"), MOTION).expect("write");
        let json = json_case(&scratch_dir(&t("Json")), &json_text(Group::G4H));
        let co = vec!["-maxCo", "0.02"];
        vec![
            ("T and Marangoni", boiling_dam_break(&t("T"), MARANGONI), vec![]),
            ("Lee", boiling_dam_break(&t("Lee"), &lee()), vec![]),
            ("Merkle, kEpsilon", turbulent("Mk", "kEpsilon", false, &merkle()), vec![]),
            ("InterfaceHeat", boiling_dam_break(&t("Ih"), &interface_heat("")), vec![]),
            ("InterfaceHeat, Schrage, realizableKE", turbulent("Rk", "realizableKE", true, &interface_heat(SCHRAGE)), vec![]),
            ("InterfaceHeat, kOmegaSST, motion, THINC", full, vec![]),
            ("InterfaceHeat by its age", boiling_dam_break(&t("Ag"), &interface_heat("    layer age;\n    initialAge 5;\n")), vec![]),
            (
                "InterfaceHeat by its age, strain resolved, renewal none",
                boiling_dam_break(&t("Ar"), &interface_heat("    layer age;\n    strain resolved;\n    renewal none;\n")),
                vec![],
            ),
            (
                "InterfaceHeat by its age, kOmegaSST",
                turbulent("As", "kOmegaSST", true, &interface_heat("    layer age;\n    initialAge 5;\n")),
                vec![],
            ),
            ("adaptive, sharp gravity", sharp_dam_break(&t("Ad")), co.clone()),
            ("adaptive, Lee, kOmegaSST", turbulent("Al", "kOmegaSST", true, &lee()), co),
            ("JSONC, InterfaceHeat, Schrage", json, vec![]),
        ]
    }

    /// **R4.** Twenty steps against eight, a checkpoint and the rest: the time
    /// directory, the history, what the run says it evaporated, and the
    /// checkpoint at the end, which holds the whole state in full.
    #[test]
    fn a_resumed_run_is_the_straight_one() {
        if Gpu::new(0).is_err() {
            return;
        }
        if let Some(args) = std::env::var_os("OFGPU_TEST_RESUME") {
            let args = args.into_string().expect("utf-8");
            let mut args = args.lines();
            let case = PathBuf::from(args.next().expect("the case"));
            run_with(&case, &args.collect::<Vec<_>>()).expect("the case runs");
            return;
        }
        let mut wrong = Vec::new();
        for ((what, straight, own), (_, resumed, _)) in resume_cases("S").into_iter().zip(resume_cases("R")) {
            let out = |c: &Path| if c.is_dir() { c.to_path_buf() } else { c.with_file_name("case_jsonc") };
            let flags = |more: &[&'static str]| {
                let mut f = vec!["-deltaT", "0.0005", "-reportEvery", "1000", "-tankHistory", "-writeInterval", "1"];
                f.extend(own.iter().copied().chain(more.iter().copied()));
                f
            };
            let told = run_told(&straight, &flags(&["-endTime", "0.01", "-restartWrite", "1"]));
            // One step past the checkpoint, whose row has to go.
            let part = if own.is_empty() { ["-endTime", "0.0045", "-restartWrite", "8"] } else { ["-endTime", "0.0053", "-restartWrite", "8"] };
            run_told(&resumed, &flags(&part));
            let mcr = out(&resumed).join("restart.mcr").to_string_lossy().to_string();
            let mut rest = flags(&["-endTime", "0.01", "-restartWrite", "1"]);
            rest.extend(["-restartFrom", mcr.as_str()]);
            let told_resumed = run_told(&resumed, &rest);
            let last = |c: &Path| {
                let mut v = time_dir_bytes(&out(c));
                v.retain(|(n, _)| n.starts_with("0.01/"));
                v.push(("tankHistory.csv".into(), history(&out(c)).expect("a history").into_bytes()));
                v.push(("restart.mcr".into(), std::fs::read(out(c).join("restart.mcr")).expect("a checkpoint")));
                v
            };
            let (a, b) = (last(&straight), last(&resumed));
            assert_eq!(told.is_empty(), !what.contains("InterfaceHeat"), "{what}: {told:?}");
            assert!(a.len() > 4, "{what}: nothing written");
            let rows = history(&out(&straight)).expect("a history").lines().count() - 2;
            assert!(rows >= 16, "{what}: {rows} steps are no test");
            let off: Vec<&str> = a.iter().filter(|x| !b.contains(x)).map(|x| x.0.as_str()).collect();
            let same = off.is_empty() && a.len() == b.len() && told == told_resumed;
            println!("[20.6] R4 {what}: {rows} steps, {} files, {}", a.len(), if same { "identical".into() } else { format!("DIFFERENT {off:?}") });
            if told != told_resumed {
                println!("[20.6] R4 {what}: \"{told}\" against \"{told_resumed}\"");
            }
            if !same {
                wrong.push(what);
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    /// **R5.** A checkpoint that lacks what the case reads, or that another
    /// model wrote, is refused by name before the first step.
    #[test]
    fn a_checkpoint_of_another_run_is_refused_by_name() {
        if Gpu::new(0).is_err() {
            return;
        }
        let mcr = |case: &Path| {
            run_case(case, &["-endTime", "0.001", "-restartWrite", "2"]).expect("the checkpoint's run");
            case.join("restart.mcr")
        };
        let turbulent = |tag: &str, model: &str| ras_dam_break(tag, model);
        let kunz = || cavitating_dam_break("rfKunz", KUNZ);
        let heat = || boiling_dam_break("rfIh", &interface_heat(""));
        let plain = mcr(&dam_break("rfPlain"));
        let ke = mcr(&turbulent("rfKe", "kEpsilon"));
        let merkle_mcr = mcr(&cavitating_dam_break("rfMerkle", &merkle()));
        let lee_mcr = mcr(&boiling_dam_break("rfLee", &lee()));
        let whole = mcr(&heat());
        #[rustfmt::skip]
        let rows: Vec<(&str, PathBuf, &PathBuf, Vec<&str>)> = vec![
            ("T", energy_dam_break("rfT"), &plain, vec!["no field named \"T\""]),
            ("k", turbulent("rfK", "realizableKE"), &plain, vec!["no field named \"k\""]),
            ("the closure", turbulent("rfRk", "realizableKE"), &ke, vec!["turbulence model kEpsilon", "realizableKE"]),
            ("no closure", dam_break("rfLam"), &ke, vec!["turbulence model kEpsilon", "without one"]),
            ("the model", kunz(), &merkle_mcr, vec!["phaseChangeModel Merkle", "Kunz"]),
            ("the thermal model", heat(), &lee_mcr, vec!["phaseChangeModel Lee", "InterfaceHeat"]),
            ("no model", kunz(), &plain, vec!["no field named \"phaseChangeModel Kunz\""]),
        ];
        let refused = |what: &str, case: &Path, from: &Path, wants: &[&str]| {
            std::fs::remove_dir_all(case.join("0.001")).ok();
            let from = from.to_string_lossy().to_string();
            let e = run_case(case, &["-restartFrom", &from]).err().unwrap_or_else(|| panic!("({what}) ran")).to_string();
            println!("[20.6] R5 {what}: {e}");
            for w in wants {
                assert!(e.contains(w), "({what}) {e} does not name {w}");
            }
            assert!(written_time_dirs(case).is_empty(), "({what}) wrote something");
        };
        for (what, case, from, wants) in &rows {
            refused(what, case, from, wants);
        }
        // One field at a time out of a whole checkpoint of InterfaceHeat.
        let hm = build_host_mesh(&read_poly_mesh(&heat()).expect("mesh")).expect("mesh");
        let data = restart::read_restart(&whole, restart::mesh_hash(&hm)).expect("the checkpoint");
        for f in HEAT_FIELDS {
            let mut less = data.clone();
            less.fields.retain(|x| x.name != f);
            assert_eq!(less.fields.len() + 1, data.fields.len(), "{f} is not in the checkpoint");
            let p = whole.with_file_name("less.mcr");
            restart::write_restart(&p, &less).expect("write");
            refused(f, &heat(), &p, &[&format!("no field named \"{f}\"")]);
        }
        let aged = boiling_dam_break("rfAge", &interface_heat("    layer age;\n"));
        refused("the age", &aged, &whole, &["no field named \"layerAge\""]);
        let quiet = mcr(&boiling_dam_break("rfQuiet", &interface_heat("    layer age;\n    renewal none;\n")));
        refused("the fluids' energy", &aged, &quiet, &["no field named \"fluidsEnergy\""]);
    }

    /// **R6.** 20.16's E6 tank at resonance on 50 x 40 cells, one natural
    /// period at `-maxCo 0.5`, laminar and with kOmegaSST. No bar and no
    /// claim: SPEC-LIT 20.16 says what the mesh is of these figures.
    #[test]
    #[ignore = "R: recorded run, no bar, some minutes (SPEC-LIT 20.16)"]
    fn r6_the_e6_tank_with_and_without_komegasst() {
        if Gpu::new(0).is_err() {
            return;
        }
        let k = std::f64::consts::PI / 0.2;
        let period = 2.0 * std::f64::consts::PI / (9.81 * k * (k * 0.1).tanh()).sqrt();
        for (turbulent, layer) in [(false, "none"), (true, "none"), (false, "age"), (true, "age")] {
            let mut v: Value = serde_json::from_str(&json_text(Group::G4H)).expect("plain JSON");
            v["mesh"]["bounds"] = json!({ "min": [0, 0, 0], "max": [0.2, 0.16, 0.01] });
            v["mesh"]["cells"] = json!([50, 40, 1]);
            v["vof"]["phases"] = json!([
                { "name": "water", "rho": 806.1, "mu": 1.6e-4, "cp": 2041, "kappa": 0.146 },
                { "name": "air", "rho": 4.612, "mu": 5.4e-6, "cp": 1124, "kappa": 0.0075 }
            ]);
            v["vof"]["sigma"] = json!(8.9e-3);
            v["vof"]["phaseChange"] = json!({ "model": "InterfaceHeat", "TSat": 77.355, "latentHeat": 1.992e5, "layer": layer });
            v["vof"]["motion"] = json!({ "centre": [0, 0, 0], "rampTime": 0,
                "translation": { "x": [ { "amplitude": 2e-3, "period": period, "phase": 90 } ] } });
            v["initial"]["T"] = json!(77.355);
            v["initial"]["regions"] =
                json!([{ "box": { "min": [0, 0, -1], "max": [0.2, 0.1, 1] }, "alpha": 1, "T": 79.355 }]);
            v["numerics"]["relaxation"] = json!({});
            v["run"]["maxDeltaT"] = json!(0.02);
            v["patches"][2]["T"] = json!({ "type": "zeroGradient" });
            if turbulent {
                let w: Value = serde_json::from_str(&json_text(Group::G2w)).expect("plain JSON");
                v["turbulence"] = w["turbulence"].clone();
                for i in [1, 2, 3] {
                    for f in ["k", "omega", "nut"] {
                        v["patches"][i][f] = w["patches"][i][f].clone();
                    }
                }
                v["initial"]["k"] = json!(1e-6);
                v["initial"]["omega"] = json!(1);
                v["initial"]["nut"] = json!(1e-6);
                v["numerics"]["div"]["div(phi,k)"] = json!("bounded Gauss upwind");
                v["numerics"]["div"]["div(phi,omega)"] = json!("bounded Gauss upwind");
                v["numerics"]["solvers"] = w["numerics"]["solvers"].clone();
            }
            let mut solvers = v["numerics"]["solvers"].as_array().expect("solvers").clone();
            if !solvers.iter().any(|s| s["match"].as_str().is_some_and(|m| m.contains('T'))) {
                solvers.push(json!({ "match": "T", "solver": "PBiCGStab", "preconditioner": "diagonal",
                    "tolerance": 1e-10, "relTol": 0, "maxIter": 400 }));
            }
            v["numerics"]["solvers"] = json!(solvers);
            let dir = scratch_dir(&format!("r6_{turbulent}_{layer}"));
            let case = json_case(&dir, &v.to_string());
            let end = format!("{period}");
            let clock = std::time::Instant::now();
            run_with(&case, &["-endTime", &end, "-deltaT", "0.001", "-maxCo", "0.5", "-tankHistory", "-reportEvery", "100"])
                .expect("the tank runs");
            let text = history(&dir.join("case_jsonc")).expect("a history");
            let at = text.lines().next().expect("a head").split(',').position(|c| c == "evaporatedMass").expect("a column");
            let mass: f64 = text.lines().last().expect("a row").split(',').nth(at).expect("a mass").parse().expect("a number");
            println!(
                "[20.16] R6 {}, layer {layer}: evaporated {mass:.4e} kg in one period of {period:.4} s, {} steps, {:.0} s",
                if turbulent { "kOmegaSST" } else { "laminar" },
                text.lines().count() - 2,
                clock.elapsed().as_secs_f64()
            );
            assert!(mass.is_finite());
        }
    }
}
