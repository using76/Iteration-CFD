// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! `ofgpu-cht` - the multi-region conduction driver, SPEC-LIT §46 and §47.
//!
//! Provenance: ORIGINAL - a driver, not numerics. Every equation it reaches is
//! specified in SPEC-LIT §46 (the solid energy equation, the harmonic
//! multi-material face conductivity, diagonal anisotropic `K`) and §47 (the
//! conjugate interface and its contact resistance), and implemented in
//! `crate::cht`; this file reads a case, runs it, and reports what it did.
//! No GPL-licensed source was consulted.
//!
//! ```text
//! ofgpu-cht <case.jsonc> [-csv <out.csv>] [-history <out.csv>]
//!           [-snapshots <dir> -snapshotInterval <seconds>]
//! ```
//!
//! # What it solves, and what it does not
//!
//! A stack of solid regions coupled through conformal interfaces:
//! `(rho c) dT/dt = div(K grad T) + q'''`, steady or transient, with contact
//! resistances and mesh-axis-diagonal anisotropic conductivities. That is
//! `cases/dieStack.cht.jsonc`, and it is the semiconductor-package problem.
//!
//! **It now also solves a conjugate FLUID/solid case** - SPEC-LIT §59 and
//! §60. A region that says `"kind": "fluid"` gets §26's energy equation over
//! §47.4's concatenated mesh and §5's SIMPLE loop on the fluid block, driven
//! by §9's body force. That is `cases/kaminskiPrakash.cht.jsonc`, and it is
//! §47.12's Gate 5.
//!
//! **A fluid region may now be open** - SPEC-LIT §79. A fluid patch that says
//! `"kind": "inlet"` carries a velocity and a `fixedValue` `T`; one that says
//! `"kind": "outlet"` takes `inletOutlet` or `zeroGradient`, and the pressure
//! equation owns its flux. Exactly one of each, or neither - and neither is
//! §60.2's closed cavity, unchanged in every bit. That is
//! `cases/quMudawar.cht.jsonc`, the forced-convection micro-channel §60.6
//! recorded as UNREACHABLE, and it is §47.12's Gate 6.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[path = "common/mod.rs"]
mod common;
use common::output_root;
use common::progress::of_library;

use ofgpu::cht::flow::{run_flow_case, ChtFlowSolution};
use ofgpu::cht::{run_case_observed, ChtSolution, StepReport};
use ofgpu::error::{IoContext, Result};
use ofgpu::io::case_cht::{read_cht_case, LoweredBc, LoweredChtCase};
use ofgpu::io::output_plan::{build_writers, has_volume_format, volume_target, FieldSelection, VolumeTarget};
use ofgpu::io::{cartesian_info, OutputField, WriteCtx};
use ofgpu::solid::case::{
    banner_lines, run_stress, summary_lines, thermal_converged, write_region_vtu, RegionStress,
};
use ofgpu::{Gpu, Scalar};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut case_path: Option<PathBuf> = None;
    let mut csv: Option<PathBuf> = None;
    let mut watch = WatchArgs::default();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-csv" => {
                i += 1;
                match args.get(i) {
                    Some(p) => csv = Some(PathBuf::from(p)),
                    None => {
                        eprintln!("-csv needs a path");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "-history" => {
                i += 1;
                match args.get(i) {
                    Some(p) => watch.history = Some(PathBuf::from(p)),
                    None => {
                        eprintln!("-history needs a path");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "-snapshots" => {
                i += 1;
                match args.get(i) {
                    Some(p) => watch.snapshots = Some(PathBuf::from(p)),
                    None => {
                        eprintln!("-snapshots needs a directory");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "-snapshotInterval" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<f64>().ok()) {
                    Some(v) if v > 0.0 => watch.interval = Some(v),
                    _ => {
                        eprintln!("-snapshotInterval needs a positive number of seconds");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            other if other.starts_with('-') => {
                eprintln!("unknown option `{other}`\n\n{USAGE}");
                return ExitCode::FAILURE;
            }
            other => case_path = Some(PathBuf::from(other)),
        }
        i += 1;
    }

    let Some(case_path) = case_path else {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };

    // SPEC-LIT 163.10: the two snapshot options name one thing together.
    if watch.snapshots.is_some() != watch.interval.is_some() {
        eprintln!("-snapshots <dir> and -snapshotInterval <seconds> are given together or not at all");
        return ExitCode::FAILURE;
    }

    match run(&case_path, csv.as_deref(), &watch) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("\nofgpu-cht: {e}");
            ExitCode::FAILURE
        }
    }
}

/// SPEC-LIT 163.10's three options.
#[derive(Default)]
struct WatchArgs {
    history: Option<PathBuf>,
    snapshots: Option<PathBuf>,
    interval: Option<f64>,
}

const USAGE: &str = "\
ofgpu-cht <case.jsonc> [-csv <out.csv>] [-history <out.csv>]
          [-snapshots <dir> -snapshotInterval <seconds>]

Multi-region conduction with conjugate interfaces - SPEC-LIT 46/47 - and,
when a region says \"kind\": \"fluid\", conjugate natural convection in a
closed cavity - SPEC-LIT 59/60.
Writes a per-cell temperature CSV when -csv is given.

A transient conduction case also takes (SPEC-LIT 163.10):
  -history <out.csv>   one line per region and time step: the region's
                       minimum, volume-mean and maximum temperature, and on
                       a reacting region its reaction power and mean state
                       of charge.
  -snapshots <dir> -snapshotInterval <seconds>
                       the temperature of every cell at t = 0 and then every
                       <seconds>: <dir>/cells.csv once, <dir>/T_NNNN.f32
                       (little-endian f32, cells.csv's order) per snapshot,
                       <dir>/snapshots.csv listing them.

A `mechanics` block on a solid region and `\"mode\": \"stress\"` on `run`
solve SPEC-LIT 95's displacement after the thermal solve (SPEC-LIT 96);
the case's output block (`exact.format: vtu`) writes one VTU per region.";

fn run(case_path: &Path, csv: Option<&Path>, watch: &WatchArgs) -> Result<()> {
    let case = read_cht_case(case_path)?;
    // The case directory is what a region's `polyMesh` path is resolved
    // against (SPEC-LIT 97.2); all-block cases never touch it.
    let low = case.lower_in(case_path.parent())?;
    // R8's conflict notes - the explicit form won, and the reader says so
    // (SPEC-LIT 97).
    for n in &low.notes {
        println!("  note: {n}");
    }

    println!(
        "ofgpu-cht | case '{}' | {} | {}",
        low.name,
        if low.steady { "steady" } else { "transient" },
        if low.has_fluid() { "conjugate fluid/solid (SPEC-LIT 59/60)" } else { "conduction (SPEC-LIT 46/47)" }
    );
    for (i, name) in low.region_names.iter().enumerate() {
        if let Some(f) = &low.fluids[i] {
            println!(
                "  region {i} '{name}': {} cells, FLUID rho = {:.4} kg/m^3, cp = {:.4} J/(kg K), \
                 k = {:.4e} W/(m K), mu = {:.4e} Pa s -> nu = {:.4e}, alpha = {:.4e} m^2/s, \
                 Pr = {:.4}",
                low.meshes[i].n_cells,
                f64::from(f.rho),
                f64::from(f.cp),
                f64::from(f.kappa),
                f64::from(f.mu),
                f64::from(f.nu()),
                f64::from(f.alpha()),
                f64::from(f.pr()),
            );
            if let Some(p) = low.conduction_curves[i].as_ref().and_then(|c| c.kappa.as_ref()) {
                println!(
                    "    kappa: {} - evaluated on the device at the current T inside every \
                     energy correction (SPEC-LIT 100.10); the k above is the curve at the initial T",
                    p.describe()
                );
            }
            // SPEC-LIT §100.14 and §100.13.
            if let Some((p, _)) = &low.viscosity {
                println!(
                    "    mu: {} - nu_lam = mu(T)/rho rewritten from the current T every SIMPLE \
                     iteration (SPEC-LIT 100.14); the mu above is the curve at the initial T",
                    p.describe()
                );
            }
            if low.viscous_dissipation {
                println!("    viscous dissipation: a heat source every SIMPLE iteration (SPEC-LIT 100.13)");
            }
            // SPEC-LIT §100.11: a fluid region's sources, which this branch skipped.
            if low.sources[i] != 0.0 {
                println!("    source {:.4e} W/m^3", f64::from(low.sources[i]));
            }
            for s in low.volumetric.iter().filter(|s| s.region == i) {
                let cells = s.cells.as_ref().map_or(String::new(), |c| format!(", {} cells", c.len()));
                println!("    source {} ({}{cells})", s.law.describe(), s.path);
            }
            continue;
        }
        let m = &low.materials[i];
        let (kmin, kmax) = m.k.range();
        println!(
            "  region {i} '{name}': {} cells, rho c = {:.4e} J/(m^3 K), k = {:.4} .. {:.4} W/(m K), \
             alpha = {:.4e} m^2/s, e = {:.4e}",
            low.meshes[i].n_cells,
            f64::from(m.rho_c()),
            f64::from(kmin),
            f64::from(kmax),
            f64::from(m.diffusivity()),
            f64::from(m.effusivity()),
        );
        if let Some(cv) = &low.conduction_curves[i] {
            let say = |p: &Option<ofgpu::properties::Property>| {
                p.as_ref().map_or("the number above".to_string(), |c| c.describe())
            };
            println!(
                "    kappa: {}; c: {} - rebuilt from the current T every outer pass (SPEC-LIT \
                 100.6); the numbers above are the curves at the initial T",
                say(&cv.kappa),
                say(&cv.c)
            );
        }
        if low.sources[i] != 0.0 {
            println!("    source {:.4e} W/m^3", f64::from(low.sources[i]));
        }
        // SPEC-LIT §100.11: a curve, a table in t, a box.
        for s in low.volumetric.iter().filter(|s| s.region == i) {
            let cells = s.cells.as_ref().map_or(String::new(), |c| format!(", {} cells", c.len()));
            println!("    source {} ({}{cells})", s.law.describe(), s.path);
        }
        // SPEC-LIT §163: what this region starts at and what it reacts by.
        if low.region_initial_t[i] != low.initial_t {
            println!("    initialT {:.4} K (the case's is {:.4} K)", f64::from(low.region_initial_t[i]), f64::from(low.initial_t));
        }
        if let Some(rx) = &low.reactions[i] {
            println!("    reaction {} (SPEC-LIT 163)", rx.describe());
        }
    }
    if let Some(b) = &low.buoyancy {
        // SPEC-LIT 121.7: the banner names the form the case asked for.
        let law = match b.form {
            ofgpu::momentum::BuoyancyForm::DensityRatio => {
                "SPEC-LIT 9's b = g(TRef/T - 1)".to_string()
            }
            ofgpu::momentum::BuoyancyForm::Boussinesq { beta } => format!(
                "b = -beta (T - TRef) g, beta = {:.4e} 1/K",
                f64::from(beta)
            ),
        };
        println!(
            "  buoyancy: g = ({:.4e}, {:.4e}, {:.4e}) m/s^2, TRef = {:.4} K ({})",
            f64::from(b.g.x),
            f64::from(b.g.y),
            f64::from(b.g.z),
            f64::from(b.t_ref),
            law
        );
    }

    // SPEC-LIT §98.7: the enclosure, BEFORE the run.
    if let Some(r) = &low.radiation {
        let walls: Vec<String> = low
            .patch_bcs
            .iter()
            .filter_map(|(reg, p, bc)| match bc {
                LoweredBc::S2sWall { emissivity, q } => Some(format!(
                    "{}:{p} eps {} q {} W/m^2",
                    low.region_names[*reg],
                    f64::from(*emissivity),
                    f64::from(*q)
                )),
                _ => None,
            })
            .collect();
        println!(
            "  radiation: {}/constant/radiationProperties - viewFactor, emissivity {}, \
             radiationRelaxation {}, radiositySweeps {} (0 is the (S50.8) count); s2sWall: {}; \
             radiating interfaces: {} (SPEC-LIT 98.7)",
            r.dir,
            f64::from(r.config.emissivity),
            f64::from(r.config.relaxation),
            r.config.sweeps,
            if walls.is_empty() { "none".to_string() } else { walls.join(", ") },
            r.interfaces.len()
        );
    }

    // SPEC-LIT 13.4.2: say what the mechanical half will use, BEFORE the run.
    for line in banner_lines(&low) {
        println!("{line}");
    }

    let gpu = Gpu::new(0)?;
    println!("  device {}", gpu.ctx().name()?);

    let watching = watch.history.is_some() || watch.snapshots.is_some();
    if watching && (low.has_fluid() || low.steady) {
        return Err(ofgpu::error::Error::Config(
            "-history and -snapshots follow a transient conduction case step by step; this case \
             is steady or has a fluid region, and has one state to show (SPEC-LIT 163.10)"
                .to_string(),
        ));
    }

    if low.has_fluid() {
        let case = low
            .flow_case()
            .expect("has_fluid implies buoyancy and numerics/flow, which lower() enforces");
        let sol = of_library(|| run_flow_case(&gpu, &case))?;
        report_flow(&low, &sol);
        if let Some(path) = csv {
            write_flow_csv(path, &sol)?;
            println!("  wrote {}", path.display());
        }
        return Ok(());
    }

    // SPEC-LIT 117.3 / 117.12 (VIO-05b): what each region's `.vdb`/`.nvdb`
    // samples onto, laid ONCE, before the solve, and only when the case's
    // output.visualisation names a volume format.
    let volumes = region_volume_targets(&low)?;

    let mut watcher = Watcher::open(watch, f64::from(low.delta_t))?;
    let sol = if watching {
        let mut obs = |r: &StepReport<'_>| watcher.step(r);
        of_library(|| run_case_observed(&gpu, &low, Some(&mut obs)))?
    } else {
        of_library(|| run_case_observed(&gpu, &low, None))?
    };
    watcher.close()?;
    report(&low, &sol);
    for line in watcher.written() {
        println!("  wrote {line}");
    }

    // SPEC-LIT 96.2: `mode stress` refuses to go on unless every region's
    // thermal solve converged, then solves 95's displacement per region.
    let stress = if low.stress {
        thermal_converged(&low, &sol)?;
        let stress = of_library(|| run_stress(&gpu, &low, &sol))?;
        for line in summary_lines(&low, &stress) {
            println!("{line}");
        }
        Some(stress)
    } else {
        None
    };

    // The region VTU is output.exact's. A block that names only
    // `visualisation` asked for the volume files alone (VIO-05b); any other
    // block keeps the VTU it always wrote.
    if low.output.as_ref().is_some_and(|p| p.exact.is_some() || p.vis.is_none()) {
        let dir = output_root(case_path).join("VTK");
        let paths = write_region_vtu(&dir, &low, &sol, stress.as_deref().unwrap_or(&[]))?;
        for p in &paths {
            println!("  wrote {}", p.display());
        }
    }
    if !volumes.is_empty() {
        write_region_volumes(&output_root(case_path), &low, &volumes, &sol, stress.as_deref().unwrap_or(&[]))?;
    }

    if let Some(path) = csv {
        write_csv(path, &sol)?;
        println!("  wrote {}", path.display());
    }
    Ok(())
}

/// SPEC-LIT 117.3 per region (VIO-05b): one [`VolumeTarget`] per region
/// when the case's `output.visualisation` writes `vdb`/`nvdb`, else none.
/// A uniform Cartesian region's cells are its voxels (117.6); any other
/// region gets the lattice of `output.visualisation.lattice` laid on that
/// region alone, so the default box is the region's own bounding box.
/// Lowering already refused a region on which no lattice can be laid
/// (`io::case_cht`), so `volume_target` only builds here. Each region's
/// report of 117.7 is printed under its name.
fn region_volume_targets(low: &LoweredChtCase) -> Result<Vec<VolumeTarget>> {
    let Some(vis) = low.output.as_ref().and_then(|p| p.vis.as_ref()) else { return Ok(Vec::new()) };
    if !has_volume_format(&vis.formats) {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(low.meshes.len());
    for (r, hm) in low.meshes.iter().enumerate() {
        let cart = ofgpu::pressure::cartesian::detect(hm).ok().map(|c| cartesian_info(hm, &c));
        let t = volume_target(Some(&low.raw[r]), hm, cart, &vis.lattice)?;
        for line in t.report_lines() {
            println!("  region '{}': {line}", low.region_names[r]);
        }
        out.push(t);
    }
    Ok(out)
}

/// One `.vdb`/`.nvdb` per region and format, `<root>/VDB/<region>_000000.*`,
/// of the cell fields [`write_region_vtu`] writes for that region: `T`, and
/// in a stress run on a region with `mechanics` also `u, sigma, vonMises,
/// sigmaPrincipal, magU`. `output.visualisation.fields` was checked at
/// lowering against that menu (SPEC-LIT 44.2); a region keeps the selected
/// names it has, in the selection's order, and a region with none of them
/// writes no volume file and says so.
fn write_region_volumes(
    root: &Path,
    low: &LoweredChtCase,
    volumes: &[VolumeTarget],
    sol: &ChtSolution,
    stress: &[RegionStress],
) -> Result<()> {
    let Some(vis) = low.output.as_ref().and_then(|p| p.vis.as_ref()) else { return Ok(()) };
    for (r, target) in volumes.iter().enumerate() {
        let name = &low.region_names[r];
        let t_c: Vec<Scalar> = sol.t[sol.mesh.regions[r].cells()].to_vec();
        let mut fields = vec![OutputField::scalar("T", &t_c)];
        if let Some(s) = stress.iter().find(|s| s.region == r) {
            fields.extend([
                OutputField::vector("u", &s.u),
                OutputField::tensor("sigma", &s.sigma),
                OutputField::scalar("vonMises", &s.von_mises),
                OutputField::vector("sigmaPrincipal", &s.principal),
                OutputField::scalar("magU", &s.mag_u),
            ]);
        }
        let selection = match &vis.fields {
            FieldSelection::All => FieldSelection::All,
            FieldSelection::Named(names) => FieldSelection::Named(
                names.iter().filter(|n| fields.iter().any(|f| f.name == n.as_str())).cloned().collect(),
            ),
        };
        let selected = selection.apply(&fields)?;
        if selected.is_empty() {
            println!("  region '{name}': none of output.visualisation.fields is a field of this region; no volume file");
            continue;
        }
        let ctx = WriteCtx {
            time: 0.0,
            step: 0,
            name: "0",
            mesh: &low.meshes[r],
            cart: target.cart(),
            vox: target.vox(),
            fields: &selected,
            foam: &[],
        };
        for w in &mut build_writers(root, name, &vis.formats, vis.precision)? {
            w.write_step(&ctx)?;
        }
        for f in &vis.formats {
            println!("  wrote {}", root.join("VDB").join(format!("{name}_000000.{}", f.name())).display());
        }
    }
    Ok(())
}

/// SPEC-LIT §59/§60's own report.
fn report_flow(low: &LoweredChtCase, sol: &ChtFlowSolution) {
    let m = &sol.mesh;
    println!(
        "\n  thermal mesh: {} cells, {} internal faces, {} boundary faces, {} interface face pairs",
        m.host.n_cells,
        m.host.n_internal_faces,
        m.host.n_boundary_faces,
        m.pairs.len()
    );
    if !m.pairs.is_empty() {
        println!(
            "  interface: area {:.6e} m^2, worst non-orthogonality {:.4} deg",
            f64::from(m.report.total_area),
            f64::from(m.report.non_orth_deg()),
        );
    }
    println!(
        "\n  {} outer iterations, converged {} | residuals U {:.3e} p {:.3e} T {:.3e} | \
         continuity {:.3e} m^3/s | max |U| {:.4e} m/s",
        sol.iterations,
        sol.converged,
        f64::from(sol.residuals.0),
        f64::from(sol.residuals.1),
        f64::from(sol.residuals.2),
        f64::from(sol.continuity),
        f64::from(sol.max_speed()),
    );
    for (i, name) in low.region_names.iter().enumerate() {
        let (lo, hi) = sol.region_range(i);
        println!(
            "  region '{name}': T = {:.6} .. {:.6} K, volume mean {:.6} K",
            f64::from(lo),
            f64::from(hi),
            f64::from(sol.region_mean(i))
        );
    }

    // SPEC-LIT §79.4 and §79.7: the openings, and the two balances they make checkable
    // from the output alone.
    if let Some(o) = &sol.openings {
        println!(
            "\n  openings (SPEC-LIT 79): inlet flux {:+.6e} m^3/s, outlet {:+.6e}, \
             imbalance {:.3e} (both signed OUTWARD)",
            f64::from(o.inlet_flux),
            f64::from(o.outlet_flux),
            f64::from(o.imbalance()),
        );
        println!(
            "    flux establishment: laplacian(Phi) = 0 in {} iterations, residual {:.3e}, \
             max_c |sum_f phi_f| {:.3e} m^3/s",
            o.potential.iterations,
            f64::from(o.potential.final_residual),
            f64::from(o.potential.max_div_phi),
        );
        println!(
            "    outlet bulk (mixing-cup) T {:.6} K; enthalpy carried out {:+.6e} W",
            f64::from(o.outlet_bulk_t),
            f64::from(o.enthalpy_rise),
        );
        // SPEC-LIT §79.5. `inletOutlet`'s `inletValue` is read on exactly the
        // faces the flow came back in through, so a run that reports zero of
        // them has stated a number the solver never read - which is worth
        // saying out loud rather than leaving a reader to assume either way.
        println!(
            "    outflow: {} of {} outlet faces had inflow ({:.1} %){}",
            o.n_backflow,
            o.n_outlet_faces,
            100.0 * f64::from(o.backflow_fraction()),
            if o.n_backflow == 0 {
                " - so an `inletOutlet` inletValue could not have moved this answer"
            } else {
                ""
            }
        );
    }

    // Every patch that is not an interface, so a reader can close the energy
    // balance from the output alone.
    println!("\n  patch heat flow, W (positive = INTO the domain):");
    for (region, patch, _) in &low.patch_bcs {
        if let Ok(q) = sol.patch_heat_flow(*region, patch) {
            println!(
                "    {}:{patch}: {:+.6e}",
                low.region_names[*region],
                f64::from(q)
            );
        }
    }

    if !m.pairs.is_empty() {
        println!("\n  interface heat flow, W (positive = INTO that side):");
        for (name, into_a, into_b) in sol.interface_flows() {
            println!("    {name}: {:+.6e} / {:+.6e}", f64::from(into_a), f64::from(into_b));
        }
        println!(
            "  conservation imbalance |sum q_A + sum q_B|/sum|q_A| = {:.3e}  (SPEC-LIT 47.12 Gate 4)",
            f64::from(sol.interface.imbalance())
        );
        let mut worst_jump: Scalar = 0.0;
        for p in &m.pairs {
            worst_jump = worst_jump.max((sol.bt[p.bf_a as usize] - sol.bt[p.bf_b as usize]).abs());
        }
        println!("  largest interface temperature JUMP: {:.6e} K", f64::from(worst_jump));
    }

    // SPEC-LIT §100.12-§100.13: what the sources and the dissipation delivered.
    if sol.source_power != 0.0 || low.viscous_dissipation {
        println!(
            "\n  volumetric sources {:+.6e} W; viscous dissipation {:+.6e} W (SPEC-LIT 100.13)",
            f64::from(sol.source_power),
            f64::from(sol.dissipation_power)
        );
    }

    // SPEC-LIT §98.8: the enclosure, and the split it makes checkable.
    if let Some(e) = &sol.enclosure {
        println!(
            "\n  enclosure (SPEC-LIT 98.8): {} radiating faces, {} updates, radiationRelaxation {}, \
             {} sweeps",
            e.faces.len(),
            e.updates,
            f64::from(e.relaxation),
            e.sweeps
        );
        println!("    view factors: {}", e.view_factors);
        println!(
            "    SUM A q_r = {:+.6e} W against SUM A |q_r| = {:.6e} W; radiosity residual {:.3e}",
            f64::from(e.net_power),
            f64::from(e.gross_power),
            f64::from(e.radiosity_residual)
        );
        for (region, patch, bc) in &low.patch_bcs {
            if !matches!(bc, LoweredBc::S2sWall { .. }) {
                continue;
            }
            if let Ok((q_ext, q_in, q_rad, lin)) = sol.radiative_split(*region, patch) {
                println!(
                    "    {}:{patch}: external {:+.6e}, conducted in {:+.6e}, radiated out {:+.6e}, \
                     (S98.10) L {:.3e} W",
                    low.region_names[*region],
                    f64::from(q_ext),
                    f64::from(q_in),
                    f64::from(q_rad),
                    f64::from(lin)
                );
            }
        }
        if e.faces.iter().any(|f| f.interface) {
            println!(
                "    radiating interfaces: radiated {:+.6e} W, (S98.9) cell source {:+.6e} W",
                f64::from(sol.interface_radiated()),
                f64::from(e.interface_source)
            );
        }
    }
}

fn write_flow_csv(path: &Path, sol: &ChtFlowSolution) -> Result<()> {
    use std::fmt::Write as _;

    let m = &sol.mesh;
    let mut out = String::with_capacity(96 * m.host.n_cells);
    out.push_str("region,cell,x,y,z,T,Ux,Uy,Uz\n");
    for (r, block) in m.regions.iter().enumerate() {
        for c in block.cells() {
            let p = m.host.c[c];
            let u = sol.u.get(c).copied().unwrap_or(ofgpu::Vec3::ZERO);
            let _ = writeln!(
                out,
                "{},{c},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e}",
                m.regions[r].name,
                f64::from(p.x),
                f64::from(p.y),
                f64::from(p.z),
                f64::from(sol.t[c]),
                f64::from(u.x),
                f64::from(u.y),
                f64::from(u.z),
            );
        }
    }
    std::fs::write(path, out).path(path)
}

fn report(low: &LoweredChtCase, sol: &ChtSolution) {
    let m = &sol.mesh;
    println!(
        "\n  thermal mesh: {} cells, {} internal faces, {} boundary faces, {} interface face pairs",
        m.host.n_cells,
        m.host.n_internal_faces,
        m.host.n_boundary_faces,
        m.pairs.len()
    );
    if !m.pairs.is_empty() {
        println!(
            "  interface: area {:.6e} m^2, worst non-orthogonality {:.4} deg, worst centroid \
             mismatch {:.3e} m",
            f64::from(m.report.total_area),
            f64::from(m.report.non_orth_deg()),
            f64::from(m.report.worst_centroid),
        );
    }

    println!("\n  steps {} | last residual {:.3e}", sol.steps, f64::from(sol.residual));
    if !sol.outer_changes.is_empty() {
        println!(
            "  outer loop: {} passes in the last step, last relative change {:.3e} against \
             {:e} (SPEC-LIT 100.7)",
            sol.outer_changes.len(),
            f64::from(*sol.outer_changes.last().unwrap()),
            f64::from(low.outer.tolerance)
        );
    }

    // The per-region story behind that global number (the §13.4.2 rule of
    // saying what was used, applied to the linear solve): one line per
    // region, and a converged verdict that has LOOKED at every region
    // rather than one that only saw the global residual.
    if sol.region_residuals.is_empty() {
        println!(
            "  per-region residuals: not measured (reportResiduals is off); converged: not observed"
        );
    } else {
        let regions = &sol.mesh.regions;
        let w = regions.iter().map(|r| r.name.len()).max().unwrap_or(0) + 2;
        let max_rs = sol.region_row_scale.iter().copied().fold(0.0 as Scalar, Scalar::max);
        println!(
            "\n  linear solve per region (SPEC-LIT 8.4 on each region's own rows; \
             row scale = mean |diag| per cell; tolerance {:.3e}, relTol {:.3e}):",
            f64::from(low.solver.tolerance),
            f64::from(low.solver.rel_tol)
        );
        for (i, reg) in regions.iter().enumerate() {
            let rp = &sol.region_residuals[i];
            let share = if max_rs > 0.0 {
                sol.region_row_scale[i] / max_rs
            } else {
                0.0
            };
            println!(
                "    region {:<w$} row scale {:.3e} of largest | residual initial {:.3e} -> \
                 final {:.3e} | {}",
                format!("'{}'", reg.name),
                f64::from(share),
                f64::from(rp.initial_residual),
                f64::from(rp.final_residual),
                if rp.converged { "met" } else { "NOT met" },
                w = w
            );
        }
        if sol.converged {
            println!("  converged: yes");
        } else if let Some((i, rp)) = sol
            .region_residuals
            .iter()
            .enumerate()
            .find(|(_, rp)| !rp.converged)
        {
            println!(
                "  converged: no - region '{}' final {:.3e} > tolerance {:.3e}; the global \
                 residual {:.3e} does not see it",
                regions[i].name,
                f64::from(rp.final_residual),
                f64::from(low.solver.tolerance),
                f64::from(sol.residual)
            );
        } else {
            println!("  converged: no - the global solve did not converge");
        }
    }

    for (i, name) in low.region_names.iter().enumerate() {
        let (lo, hi) = sol.region_range(i);
        println!(
            "  region '{name}': T = {:.4} .. {:.4} K, volume mean {:.4} K",
            f64::from(lo),
            f64::from(hi),
            f64::from(sol.region_mean(i))
        );
    }
    // SPEC-LIT §163.7: what each reacting region released over the run.
    if !sol.reaction_energy.is_empty() {
        let total: f64 = sol.reaction_energy.iter().map(|e| f64::from(*e)).sum();
        println!("\n  reaction heat released over the run: {total:.6e} J in all (SPEC-LIT 163.7)");
        for (i, name) in low.region_names.iter().enumerate() {
            if low.reactions[i].is_some() {
                println!("    region '{name}': {:.6e} J", f64::from(sol.reaction_energy[i]));
            }
        }
    }

    if !m.pairs.is_empty() {
        // SPEC-LIT §47.12 Gate 4. Printed every run, because it is the
        // cheapest possible detector for a mis-paired face or a sign error.
        println!("\n  interface heat flow, W (positive = INTO that side):");
        for (name, into_a, into_b) in sol.interface_flows() {
            println!(
                "    {name}: {:+.6e} / {:+.6e}",
                f64::from(into_a),
                f64::from(into_b)
            );
        }
        println!(
            "  conservation imbalance |sum q_A + sum q_B|/sum|q_A| = {:.3e}  (SPEC-LIT 47.12 Gate 4)",
            f64::from(sol.interface.imbalance())
        );

        // The contact-resistance jump, which is the one thing the reported
        // FACE values are for (SPEC-LIT §47.3).
        let mut worst_jump: Scalar = 0.0;
        for p in &m.pairs {
            worst_jump =
                worst_jump.max((sol.bt[p.bf_a as usize] - sol.bt[p.bf_b as usize]).abs());
        }
        println!("  largest interface temperature JUMP: {:.6} K", f64::from(worst_jump));
    }
}

/// SPEC-LIT 163.10: the history file and the snapshot directory, written as
/// the run goes - a run that is stopped keeps what it had reached.
struct Watcher {
    history: Option<(PathBuf, std::io::BufWriter<std::fs::File>)>,
    snapshots: Option<(PathBuf, f64)>,
    dt: f64,
    index: String,
    n_snap: usize,
    rows: usize,
}

impl Watcher {
    fn open(args: &WatchArgs, dt: f64) -> Result<Self> {
        use std::io::Write as _;
        let history = match &args.history {
            None => None,
            Some(p) => {
                if let Some(d) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                    std::fs::create_dir_all(d).path(d)?;
                }
                let mut w = std::io::BufWriter::new(std::fs::File::create(p).path(p)?);
                writeln!(w, "step,time,region,T_min,T_mean,T_max,reaction_W,soc").path(p)?;
                Some((p.clone(), w))
            }
        };
        let snapshots = match (&args.snapshots, args.interval) {
            (Some(d), Some(every)) => {
                std::fs::create_dir_all(d).path(d)?;
                Some((d.clone(), every))
            }
            _ => None,
        };
        Ok(Self { history, snapshots, dt, index: "index,step,time,file\n".to_string(), n_snap: 0, rows: 0 })
    }

    fn step(&mut self, r: &StepReport<'_>) -> Result<()> {
        use std::fmt::Write as _;
        use std::io::Write as _;
        let (m, time) = (r.mesh, f64::from(r.time));
        if let Some((path, w)) = &mut self.history {
            for (i, block) in m.regions.iter().enumerate() {
                let (mut lo, mut hi, mut num, mut den) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0);
                for c in block.cells() {
                    let (t, v) = (f64::from(r.t[c]), f64::from(m.host.v[c]));
                    lo = lo.min(t);
                    hi = hi.max(t);
                    num += t * v;
                    den += v;
                }
                let power = r.reaction_power.get(i).map_or(0.0, |p| f64::from(*p));
                let soc = match r.soc.get(i).copied().flatten() {
                    Some(s) => format!("{:.6}", f64::from(s)),
                    None => String::new(),
                };
                writeln!(
                    w,
                    "{},{time:.6},{},{lo:.4},{:.4},{hi:.4},{power:.6e},{soc}",
                    r.step,
                    block.name,
                    if den > 0.0 { num / den } else { 0.0 }
                )
                .path(&*path)?;
            }
            self.rows += 1;
            if self.rows % 50 == 0 {
                w.flush().path(&*path)?;
            }
        }
        if let Some((dir, every)) = &self.snapshots {
            // a snapshot at step 0 and at the first step at or past each k*every
            let due = if r.step == 0 {
                true
            } else {
                let k_now = ((time + 1.0e-9 * self.dt) / every).floor();
                let k_before = ((time - self.dt + 1.0e-9 * self.dt) / every).floor();
                k_now > k_before
            };
            if due {
                if self.n_snap == 0 {
                    let mut out = String::with_capacity(64 * m.host.n_cells);
                    out.push_str("region,cell,x,y,z,V\n");
                    for block in &m.regions {
                        for c in block.cells() {
                            let p = m.host.c[c];
                            let _ = writeln!(
                                out,
                                "{},{c},{:.9e},{:.9e},{:.9e},{:.9e}",
                                block.name,
                                f64::from(p.x),
                                f64::from(p.y),
                                f64::from(p.z),
                                f64::from(m.host.v[c])
                            );
                        }
                    }
                    let p = dir.join("cells.csv");
                    std::fs::write(&p, out).path(&p)?;
                }
                let name = format!("T_{:04}.f32", self.n_snap);
                let mut bytes = Vec::with_capacity(4 * r.t.len());
                for t in r.t {
                    bytes.extend_from_slice(&(f64::from(*t) as f32).to_le_bytes());
                }
                let p = dir.join(&name);
                std::fs::write(&p, bytes).path(&p)?;
                let _ = writeln!(self.index, "{},{},{time:.6},{name}", self.n_snap, r.step);
                self.n_snap += 1;
                let p = dir.join("snapshots.csv");
                std::fs::write(&p, &self.index).path(&p)?;
            }
        }
        Ok(())
    }

    fn close(&mut self) -> Result<()> {
        use std::io::Write as _;
        if let Some((path, w)) = &mut self.history {
            w.flush().path(&*path)?;
        }
        Ok(())
    }

    fn written(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some((p, _)) = &self.history {
            out.push(format!("{} ({} time levels)", p.display(), self.rows));
        }
        if let Some((d, every)) = &self.snapshots {
            out.push(format!("{} ({} snapshots, one every {every} s)", d.display(), self.n_snap));
        }
        out
    }
}

fn write_csv(path: &Path, sol: &ChtSolution) -> Result<()> {
    use std::fmt::Write as _;

    let m = &sol.mesh;
    let mut out = String::with_capacity(64 * m.host.n_cells);
    out.push_str("region,cell,x,y,z,T\n");
    for (r, block) in m.regions.iter().enumerate() {
        for c in block.cells() {
            let p = m.host.c[c];
            let _ = writeln!(
                out,
                "{},{c},{:.9e},{:.9e},{:.9e},{:.9e}",
                m.regions[r].name,
                f64::from(p.x),
                f64::from(p.y),
                f64::from(p.z),
                f64::from(sol.t[c])
            );
        }
    }
    std::fs::write(path, out).path(path)
}
