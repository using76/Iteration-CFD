// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Bits every ofgpu executable needs, and nothing a library user would.
//!
//! Not a directory cargo builds: `src/bin/<name>/` becomes a binary target
//! only when it contains `main.rs`, so this one is invisible to the target
//! auto-discovery and is pulled in with `#[path = "common/mod.rs"] mod common;`
//! by each binary that wants it.
//!
//! Everything here exists for one reason: **the C++ build and this port have
//! to be runnable side by side and diffed.** That makes the exact shape of a
//! printed number part of the interface, and `std::ostream`'s default is not
//! Rust's — `1e-05` versus `0.00001`, `1.500e-07` versus `1.5e-7`. The two
//! formatters below close that gap.
//!
//! Provenance: ORIGINAL - the drivers' shared case-reading seam, including
//! `CaseNumerics`, the one reader that answers a driver's OWN equations'
//! scheme, relaxation and linear-solver entries for BOTH case formats, per
//! equation and by that equation's own key (SPEC-LIT.md S13.4.1;
//! `PROVENANCE.md`'s *DESIGN* table carries the row); the shared S13.4
//! refusals for the case-format blocks NO driver implements
//! (`refuse_unimplemented_blocks`, `refuse_buoyancy_without_temperature`,
//! `refuse_non_orth_correctors_without_another_equation`); S138.9's notice
//! of what a mesh-only binary does not use (`unused_case_settings`,
//! `unused_notice`, T20-PAR-03b); and the `knobs`
//! test scaffolding that gives every driver S13.4.1's standing
//! "two runs must differ" pair. Argument parsing, case loading and reporting
//! loops are this project's own throughout. No GPL-licensed source was
//! consulted.

#![allow(dead_code)]

pub mod progress;

use std::path::{Path, PathBuf};

use ofgpu::io::case::CaseControls;
use ofgpu::io::case_json::{read_case_jsonc, LoweredCase};
use ofgpu::io::polymesh::{build_host_mesh_local, read_poly_mesh, PolyMeshRaw};
use ofgpu::models::RasModel;
use ofgpu::types::DVec3;
use ofgpu::{Error, Gpu, HostMesh, Result, Scalar};

// ==========================================================================
//  JSONC case loading - docs/05-io-redesign.md phase 1 (B3)
// ==========================================================================
//
// Every driver that used to take only an OpenFOAM case DIRECTORY now takes
// either that or a `.jsonc`/`.json` case FILE, told apart by extension. This
// is the one seam: [`load_case`] returns the same `(HostMesh, CaseControls)`
// pair either way, so everything past this call in a driver's `main` runs
// unchanged. What is JSONC-specific (which raw fields exist, since a JSONC
// case has no `0/` directory to list) comes back as the `Option<LoweredCase>`
// - `None` on the OpenFOAM path, `Some` on the JSONC one - and a driver pulls
// the fields IT needs off it with `LoweredScalarField::to_raw`/
// `LoweredVectorField::to_raw` in place of `io::fields::read_scalar_field`/
// `read_vector_field`.

/// Whether `path` names a JSONC/JSON case FILE rather than an OpenFOAM case
/// DIRECTORY - the extension is the discriminator
/// `docs/05-io-redesign.md`'s phase 1 gate asks every driver to use.
pub fn is_json_case(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("jsonc") | Some("json")
    )
}

/// Where a JSONC case's OUTPUT lives: a directory next to the case FILE,
/// named after its own stem with a `_jsonc` suffix. Not just `<stem>` (the
/// case file's own directory with the extension dropped): `cases/plume.jsonc`
/// must never collide with `cases/plume` - a pre-existing, unrelated
/// OpenFOAM-format case directory of that name is exactly the kind of silent
/// overwrite SPEC-LIT 13.4's spirit rules out.
pub fn json_case_output_dir(path: &Path) -> PathBuf {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("case");
    path.with_file_name(format!("{stem}_jsonc"))
}

/// Refuse a restart whose `U` carries an inflow fluctuation: the draw's step
/// counter and its filter or eddy state are not in the checkpoint (SPEC-LIT
/// 120.10, 120.12).
pub fn refuse_inflow_restart(
    driver: &str,
    restart: bool,
    u: &ofgpu::GpuVectorField,
) -> Result<()> {
    if !restart || (u.turbulent.is_empty() && u.synthetic.is_empty()) {
        return Ok(());
    }
    Err(Error::Refused(format!(
        "{driver}: U carries turbulentInlet, turbulentDigitalFilterInlet or \
         turbulentDFSEMInlet, and a restart cannot continue its fluctuation - the draw \
         state is not in the checkpoint, so the continued run would draw another sequence \
         (SPEC-LIT 120.10, 120.12); run the case from its start"
    )))
}

/// The mesh and controls a driver needs, from either format.
///
/// The OpenFOAM branch is exactly what every driver's `run()` did before this
/// existed (`read_poly_mesh` + `build_host_mesh` + `read_case_controls`); the
/// JSONC branch reads the `.jsonc`/`.json` FILE, lowers it, and builds the
/// mesh straight into memory with `blockgen::build_mesh` - no disk polyMesh
/// at any point, which is `docs/05-io-redesign.md`'s whole point 4.
pub fn load_case(case_path: &Path) -> Result<(HostMesh, CaseControls, Option<LoweredCase>)> {
    load_case_with(case_path, false)
}

/// [`load_case`], with a JSONC case's `species`, `chemistry` and `combustion`
/// blocks let through when `allow_chemistry` is set - SPEC-LIT §133.11:
/// `ofgpu-lowmach` is the one driver that runs them (CHR-12b), and every
/// other driver keeps §137.7's refusal through [`load_case`]. The same flag
/// also lets `parcels` and `radiation` through, which the same driver runs
/// from a JSONC case (SPEC-LIT §137.8, §137.10). The dictionary
/// route is refused on both, by `read_case_controls`. Both refuse a case
/// that states the gas block (`physics.compressible`), last, which only
/// `ofgpu-compressible` runs (SPEC-LIT §125.8.3).
pub fn load_case_with(
    case_path: &Path,
    allow_chemistry: bool,
) -> Result<(HostMesh, CaseControls, Option<LoweredCase>)> {
    load_case_inner(case_path, allow_chemistry, false, allow_chemistry, false, true)
}

/// [`load_case_with`], with the gas block let through: the seam of a binary
/// that reads a case without running its physics (`ofgpu-sample`,
/// `ofgpu-decompose`; SPEC-LIT §125.8.3). Every other refusal is
/// `load_case_with`'s.
pub fn load_case_reading(
    case_path: &Path,
    allow_chemistry: bool,
) -> Result<(HostMesh, CaseControls, Option<LoweredCase>)> {
    load_case_inner(case_path, allow_chemistry, false, allow_chemistry, true, false)
}

/// [`load_case`], with a JSONC case's `vent` block AND its `dust` block let
/// through - SPEC-LIT §158.8: `ofgpu-compressible` is the one driver of the
/// vent, and SPEC-LIT §158.6 makes it the one driver of the dust model on
/// the mixture gas, so this loader is that driver's alone. The chemistry
/// refusal stays: the two combustions never share a case. The gas block
/// (`physics.compressible`) is let through too: this driver runs it
/// (SPEC-LIT §125.8.3).
pub fn load_case_vented(
    case_path: &Path,
) -> Result<(HostMesh, CaseControls, Option<LoweredCase>)> {
    load_case_inner(case_path, false, true, true, true, true)
}

/// [`load_case_with`]'s body, with the vent refusal of its own key, the
/// dust seam's own, and the gas block's (`allow_compressible`, SPEC-LIT
/// §125.8.3). `solver` is false only for [`load_case_reading`], the seam of
/// the binaries that read a case without solving it: they skip SPEC-LIT
/// §34.1's empty-direction refusal ([`refuse_multilayer_empty`]).
fn load_case_inner(
    case_path: &Path,
    allow_chemistry: bool,
    allow_vent: bool,
    allow_dust: bool,
    allow_compressible: bool,
    solver: bool,
) -> Result<(HostMesh, CaseControls, Option<LoweredCase>)> {
    if is_json_case(case_path) {
        let json = read_case_jsonc(case_path)?;
        let lowered = json.lower()?;
        // SPEC-LIT §159.10: a dust cloud is run by ofgpu-lowmach alone
        // (`allow_chemistry`); every other loader refuses it below through
        // `refuse_parcels`, whose first call is `refuse_cloud`.
        // SPEC-LIT §137.6/§137.10: parcels are run by ofgpu-lowmach only (the
        // same flag).
        // SPEC-LIT §137.7: a case's chemistry is refused by every driver but
        // the one that asks for it (§133.11) - and the same flag names
        // radiation, which §137.8 hands to the same single driver.
        if !allow_chemistry {
            lowered.refuse_parcels()?;
            lowered.refuse_chemistry()?;
            lowered.refuse_radiation()?;
        }
        // SPEC-LIT §157.4: a case's dust model is refused the same way -
        // DST-06's part 3 wires it into ofgpu-lowmach, DST-10's part 3 into
        // ofgpu-compressible, and every other driver refuses it here.
        if allow_chemistry {
            // SPEC-LIT §158.6: ofgpu-lowmach's route runs the dust model on
            // its OWN two pseudo-species; a gas block beside the model would
            // be lowered here and then ignored, which is the substitution
            // §13.4 exists to stop.
            if lowered.dust.is_some() && lowered.compressible.is_some() {
                return Err(Error::Refused(
                    "physics.compressible: a dust case with a gas block runs on \
                     ofgpu-compressible (SPEC-LIT §158.6); ofgpu-lowmach would ignore \
                     the gas"
                        .into(),
                ));
            }
        } else if !allow_dust {
            lowered.refuse_dust()?;
        }
        // SPEC-LIT §158.8: a case's vent block is refused the same way -
        // DST-09's part 3 wires it into ofgpu-compressible only.
        if !allow_vent {
            lowered.refuse_vent()?;
        }
        // SPEC-LIT §20.12: a two-phase case is run by ofgpu-vof, which does
        // not load through here.
        lowered.refuse_vof()?;
        // SPEC-LIT §125.8.3: the gas block is refused the same way, last, so
        // every refusal above keeps its text - ofgpu-compressible runs it,
        // and ofgpu-sample/ofgpu-decompose only read the case.
        if !allow_compressible {
            lowered.refuse_compressible()?;
        }
        // SPEC-LIT 119.3: `build_host_mesh` is `blockgen::build_mesh` for
        // every case without `mesh.wedge` (bit for bit what the line below
        // always built) and the 119.0 wedge mesh - with the case's own
        // boundary names - for a wedge one.
        let hm = lowered.build_host_mesh()?;
        // SPEC-LIT §34.1 (D17-U12 A2): an empty patch on a resolved direction.
        if solver {
            refuse_multilayer_empty(&hm)?;
        }
        let cc = lowered.to_case_controls();
        Ok((hm, cc, Some(lowered)))
    } else {
        let raw = read_poly_mesh(case_path)?;
        // SPEC-LIT 118.7 (F32-10): the OpenFOAM path stores the mesh about a
        // LOCAL origin, so the kernels' absolute f32 differences stay small
        // however far from the axis the case sits. One line says so when the
        // case actually moved; an axis through zero is never shifted.
        let hm = build_host_mesh_local(&raw)?;
        // SPEC-LIT §34.1 (D17-U12 A2): an empty patch on a resolved direction.
        if solver {
            refuse_multilayer_empty(&hm)?;
        }
        if hm.origin != DVec3::ZERO {
            println!(
                "local origin: ({}, {}, {}) m (SPEC-LIT 118.7)",
                hm.origin.x, hm.origin.y, hm.origin.z
            );
        }
        let cc = ofgpu::io::case::read_case_controls(case_path)?;
        Ok((hm, cc, None))
    }
}

/// SPEC-LIT §34.1 (D17-U12 A2/A3): `check_empty_directions` through
/// `unsupported_note` (R-E1). Called by every SOLVER loader right after its
/// host mesh exists - [`load_case`], [`load_case_with`],
/// [`load_case_vented`] and the drivers that read their polyMesh themselves -
/// and by no tool. `-permissive` keeps the patch as declared, so a permissive
/// run is today's run.
pub fn refuse_multilayer_empty(hm: &HostMesh) -> Result<()> {
    let Err(f) = ofgpu::mesh::check_empty_directions(hm) else {
        return Ok(());
    };
    ofgpu::io::contract::unsupported_note(
        &format!("{} (type empty)", f.patches.join(", ")),
        &format!(
            "a patch on a direction the mesh resolves (cell {} has {} empty face(s), \
             a one-cell-thick mesh has {} on every cell)",
            f.cell, f.count, f.expected
        ),
        &["empty on a one-cell-thick direction", "symmetry", "slip or zeroGradient walls"],
        "an empty patch contributes nothing to any surface integral (SPEC-LIT §34.1), so \
         on a mesh more than one cell thick across it the Gauss gradient of a uniform \
         field is +-phi/dz in the first and last layers; make the mesh one cell thick \
         there, or give the patch a kind that carries the faces",
        "the empty patch as declared (its faces contribute nothing)",
        (),
    )
}

/// The raw polyMesh of the case [`load_case`] loaded, which it does not keep:
/// the lattice of SPEC-LIT 117.4 is laid from it (VIO-05a). A JSONC case
/// builds it again from its lowering (`lowered` is `load_case`'s third
/// value); an OpenFOAM case reads `constant/polyMesh` again. Called only by
/// a run that writes `vdb`/`nvdb` on a mesh that is not a uniform Cartesian
/// box, once, before the time loop.
pub fn case_raw_mesh(case_path: &Path, lowered: Option<&LoweredCase>) -> Result<PolyMeshRaw> {
    match lowered {
        Some(l) => l.build_raw_mesh(),
        None => read_poly_mesh(case_path),
    }
}

/// SPEC-LIT 117.12 on the command-line route of a driver that reads its
/// polyMesh itself and has no `output` block (`ofgpu-sa`, `ofgpu-vof`,
/// `ofgpu-buoyant`; VIO-05b): what `-output` writes and what the volume
/// writers sample onto, decided once, after the mesh is read and before the
/// time loop. The command line states no lattice, so the 117.3 defaults
/// apply.
///
/// Returns `(formats, cart, volume)`: `formats` is `output` with `vdb`/`nvdb`
/// dropped under `-permissive` when no lattice can be laid (strict: the
/// refusal of `drop_volume_formats_without_a_lattice`); `cart` is
/// `cartesian::detect` as a `CartesianInfo` (`None` off a uniform box), the
/// `WriteCtx.cart` of every write; `volume` is `Some` only when a volume
/// format is written, and its `vox()` is every write's `WriteCtx.vox`.
pub fn command_line_volume(
    raw: &PolyMeshRaw,
    hm: &HostMesh,
    output: &[OutputFormat],
    do_write: bool,
) -> Result<(Vec<OutputFormat>, Option<ofgpu::io::CartesianInfo>, Option<ofgpu::io::VolumeTarget>)> {
    let defaults = ofgpu::io::voxelmap::LatticeSpec::default();
    let cart = ofgpu::pressure::cartesian::detect(hm).ok().map(|c| ofgpu::io::cartesian_info(hm, &c));
    let mut formats = output.to_vec();
    if do_write && cart.is_none() && ofgpu::io::has_volume_format(&formats) {
        let no_lattice = ofgpu::io::voxelmap::lattice_shape(raw, hm, &defaults).err().map(|e| e.to_string());
        formats = ofgpu::io::output_plan::drop_volume_formats_without_a_lattice(&formats, no_lattice.as_deref())?;
    }
    let volume = if do_write && ofgpu::io::has_volume_format(&formats) {
        let t = ofgpu::io::volume_target(Some(raw), hm, cart, &defaults)?;
        for line in t.report_lines() {
            println!("{line}");
        }
        Some(t)
    } else {
        None
    };
    Ok((formats, cart, volume))
}

// ==========================================================================
//  The numerics seam - SPEC-LIT 13.4.1
// ==========================================================================
//
// `load_case` gives every driver the same `CaseControls` from either format,
// and `CaseControls` carries the settings the TURBULENCE equations need
// because that is what `read_case_controls` was written for. It does NOT
// carry `div(phi,U)`, `div(phi,T)`, `relaxationFactors/equations/U`,
// `solvers/T` or anything else belonging to an equation a driver assembles
// itself - and on the JSONC path `CaseControls::schemes` is empty, because a
// JSONC case has no `fvSchemes` dictionary at all.
//
// Every driver that solves such an equation therefore has to reach past
// `CaseControls` for it, and a driver that does not simply runs on
// `MomentumControls::default()`. That has now been the SAME defect four
// times (SPEC-LIT 13.4.1). This type is the one place a driver asks, so
// there is nothing left to forget: it answers for BOTH case formats, and it
// answers **per equation, by that equation's own name**.

use ofgpu::fv::{GradScheme, SnGradScheme};
use ofgpu::io::case::{
    read_solver_controls, relaxation_factor, resolve_sn_grad, SolverControls,
};
use ofgpu::io::dict::FoamDict;
use ofgpu::io::schemes::DivEntry;

/// Everything `system/fvSchemes`/`system/fvSolution` (OpenFOAM) or the
/// `numerics` block (JSONC) says about the equations a DRIVER assembles,
/// from either format.
///
/// Held rather than re-read per lookup because the OpenFOAM branch needs
/// `system/fvSolution` for its per-field solver and relaxation entries and
/// `CaseControls` does not keep it; reading it once here is also what stops
/// a driver from growing its own private copy of `read_solver_controls`
/// that predates `solver` being honoured.
///
/// Every accessor takes the entry's own key. `div("div(phi,U)")` is the
/// MOMENTUM equation's scheme and `div("div(phi,T)")` the ENERGY equation's;
/// asking one for the other is the exact mistake this type exists to make
/// hard - see `read_simple_controls` in `src/bin/buoyant.rs`, whose comment
/// records what it cost the third time.
pub struct CaseNumerics<'a> {
    cc: &'a CaseControls,
    json: Option<&'a LoweredCase>,
    /// The OpenFOAM `system/fvSolution`, or an empty dictionary - for a JSONC
    /// case, and for an OpenFOAM case that has no such file (which gets the
    /// documented defaults, exactly as `read_case_controls` does).
    fv_solution: FoamDict,
}

impl<'a> CaseNumerics<'a> {
    /// Read whatever the format needs. `json` is [`load_case`]'s own third
    /// return value: `Some` for a JSONC case, `None` for an OpenFOAM one.
    pub fn read(
        case_path: &Path,
        cc: &'a CaseControls,
        json: Option<&'a LoweredCase>,
    ) -> Result<Self> {
        let fv_solution = if json.is_some() {
            FoamDict::default()
        } else {
            let p = case_path.join("system").join("fvSolution");
            if p.exists() {
                FoamDict::read(&p)?
            } else {
                FoamDict::default()
            }
        };
        Ok(Self { cc, json, fv_solution })
    }

    /// This equation's convection entry - `"div(phi,U)"`, `"div(phi,T)"`,
    /// `"div(phi,k)"`, ... - scheme AND `bounded` prefix together, since a
    /// case may bound one equation and not another.
    pub fn div(&self, key: &str) -> Result<DivEntry> {
        match self.json {
            Some(l) => Ok(l.div_for(key)),
            None => self.cc.schemes.div(key),
        }
    }

    /// [`Self::div`] restricted to entries the case NAMED - `None` where it
    /// did not, with no fall back to the case's `default`.
    ///
    /// For an equation whose driver-side default is deliberately stricter
    /// than a case's catch-all: `ofgpu-lowmach`'s species convection is bounded
    /// upwind by SPEC-LIT S19, and a case's `divSchemes/default Gauss upwind`
    /// is upwind and NOT bounded, so falling back there would quietly unbound
    /// an equation the case never mentioned.
    pub fn div_named(&self, key: &str) -> Result<Option<DivEntry>> {
        match self.json {
            Some(l) => Ok(l.div_named(key)),
            None => {
                if self.cc.schemes.dict().has(&format!("divSchemes/{key}")) {
                    Ok(Some(self.cc.schemes.div(key)?))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// This equation's `gradSchemes` entry - `"grad(U)"`, `"grad(T)"`.
    ///
    /// JSONC has one `numerics.grad` for the whole case (the format does not
    /// spell a per-field gradient), so the key only discriminates on the
    /// OpenFOAM path. It is still taken, and still named for the field,
    /// because the day the JSONC format grows per-field gradients this call
    /// site must not have to change.
    pub fn grad(&self, key: &str) -> Result<GradScheme> {
        match self.json {
            Some(l) => Ok(l.grad),
            None => self.cc.schemes.grad(key),
        }
    }

    /// How much of SPEC-LIT 2.4's non-orthogonal correction this equation's
    /// laplacian applies - `laplacianSchemes` where the case names one,
    /// `snGradSchemes` otherwise (`resolve_sn_grad`'s own rule), or
    /// `numerics.laplacian.snGrad`.
    pub fn sn_grad(&self, key: &str) -> Result<SnGradScheme> {
        match self.json {
            Some(l) => Ok(l.laplacian_sn_grad),
            None => resolve_sn_grad(&self.cc.schemes, key),
        }
    }

    /// How many EXTRA passes each laplacian makes -
    /// `nNonOrthogonalCorrectors`. One number for the whole case in both
    /// formats, and already folded into `CaseControls::algorithm` by both
    /// readers, so this is a naming convenience rather than a second source.
    pub fn n_non_orth_correctors(&self) -> usize {
        self.cc.algorithm.n_non_orth_correctors
    }

    /// This equation's under-relaxation factor, by the equation's own name.
    ///
    /// `fallback` is what the case gets when it names none - the control
    /// struct's own default, so this never invents a number the caller did
    /// not already have.
    pub fn relax(&self, var: &str, fallback: Scalar) -> Result<Scalar> {
        match self.json {
            Some(l) => Ok(l.relax_for(var, fallback)),
            None => relaxation_factor(&self.fv_solution, var, fallback),
        }
    }

    /// [`Self::relax`] for a field relaxed as a FIELD rather than as an
    /// equation - the pressure (Patankar 1980 6.7): the correction is applied
    /// to the solution, not folded into the matrix, so OpenFOAM puts it under
    /// `relaxationFactors/fields`. The `equations` spelling is accepted too,
    /// because cases in the wild carry it; JSONC has one `numerics.relaxation`
    /// map and no such split.
    pub fn relax_field(&self, var: &str, fallback: Scalar) -> Result<Scalar> {
        match self.json {
            Some(l) => Ok(l.relax_for(var, fallback)),
            // Exact keys, not the pattern resolver: an OpenFOAM
            // `relaxationFactors { equations { ".*" 0.7; } }` relaxes the
            // EQUATIONS it matches, and the pressure is not one of them - it
            // is relaxed as a field. Widening the p lookup to that pattern
            // would be this module inventing a relaxation the case did not
            // ask for, which is §13.4 read backwards.
            None => {
                let eq = self
                    .fv_solution
                    .scalar(&format!("relaxationFactors/equations/{var}"), fallback);
                Ok(self
                    .fv_solution
                    .scalar(&format!("relaxationFactors/fields/{var}"), eq))
            }
        }
    }

    /// This equation's linear-solver settings, by the equation's own name.
    ///
    /// `fallback` is the starting point every entry the case does NOT name
    /// keeps, which is how a driver gives one equation a tighter default
    /// than `SolverControls::default` without losing the case's own
    /// `tolerance`/`relTol`/`maxIter` where it gave them.
    pub fn solver(&self, var: &str, fallback: SolverControls) -> Result<SolverControls> {
        match self.json {
            // A JSONC rule is all-or-nothing by construction - every field of
            // `JsonSolverRule` but `relTol`/`maxIter` is required - so a
            // matched rule replaces the fallback outright, and an unmatched
            // `var` (which `solver_for` answers with `SolverControls::default`)
            // leaves the caller's own fallback standing.
            Some(l) => {
                let sc = l.solver_for(var)?;
                Ok(if sc == SolverControls::default() { fallback } else { sc })
            }
            None => {
                let mut sc = fallback;
                read_solver_controls(&mut sc, &self.fv_solution, var)?;
                Ok(sc)
            }
        }
    }

    /// Whether the case is a JSONC one (`load_case`'s third value was `Some`).
    pub fn is_json(&self) -> bool {
        self.json.is_some()
    }
}

/// SPEC-LIT §89.2 / §91.2 on a JSONC case (T20-TRB-02b, D11): the transition
/// equations' solver, relaxation and convection, each by its own name from
/// `numerics`, with `k`'s controls (`base`) as the fallback - the rule
/// `registry::lm_controls`/`gamma_controls` apply on the dictionary route,
/// where `c.fv_solution` and `c.schemes` exist. On a JSONC case both are
/// empty, so without this the selection carried k's solver and relaxation
/// and `DivEntry::UPWIND` convection whatever `numerics` said. A no-op on
/// the dictionary route.
pub fn apply_jsonc_transition_controls(
    num: &CaseNumerics<'_>,
    sel: &mut ofgpu::models::registry::TurbulenceSelection,
    base: &ofgpu::io::case::TurbulenceControls,
) -> Result<()> {
    if !num.is_json() {
        return Ok(());
    }
    let conv = |key: &str| -> Result<DivEntry> { Ok(num.div_named(key)?.unwrap_or(base.k_conv())) };
    if let Some(lm) = sel.transition.as_mut() {
        let c = &mut lm.controls;
        c.gamma_solver = num.solver("gamma", base.k_solver)?;
        c.gamma_relax = num.relax("gamma", base.k_relax)?;
        c.gamma_conv = conv("div(phi,gamma)")?;
        c.re_thetat_solver = num.solver("ReThetat", base.k_solver)?;
        c.re_thetat_relax = num.relax("ReThetat", base.k_relax)?;
        c.re_thetat_conv = conv("div(phi,ReThetat)")?;
    }
    if let Some(gm) = sel.gamma_transition.as_mut() {
        let c = &mut gm.controls;
        c.gamma_solver = num.solver("gamma", base.k_solver)?;
        c.gamma_relax = num.relax("gamma", base.k_relax)?;
        c.gamma_conv = conv("div(phi,gamma)")?;
    }
    Ok(())
}

// ==========================================================================
//  The blocks of the case format NO driver implements - SPEC-LIT 13.4
// ==========================================================================
//
// 13.4.1's four instances were all settings a driver COULD honour and did
// not. These are the other half of the same sweep: whole blocks of the case
// format that no driver in this crate implements at all, and that
// `docs/case-example.json` documents at length as meaningful.
//
// The choice made here is REFUSAL, not a printed note, and the reasoning is
// worth stating because 13.4.2 previously blessed the note:
//
//   1. A note is per driver. `ofgpu-lowmach` printed one for `output`;
//      `ofgpu-k-epsilon`, which reads the same format, printed nothing - so
//      the same case file was silently ignored by one of the two drivers
//      that can read it. One shared refusal cannot drift that way.
//   2. Three of the `output` block's knobs (`visualisation.fields`,
//      `visualisation.precision`, `restart.keep`) had NO implementation
//      anywhere in this crate. Honouring the two that did exist
//      (`format`, `interval`) and dropping the other three would have
//      manufactured a fresh instance of 13.4.1's defect inside the fix.
//   3. `-permissive` is the documented escape and prints what it
//      substituted, which is exactly what 13.4 asks of a case migrated from
//      elsewhere.
//
// **Point 2 no longer applies, and the `output` block is no longer refused.**
// SPEC-LIT S44 built the three missing pieces - `FieldSelection`,
// `Precision` on both volume writers, `restart::Checkpoints` - and then wired
// the whole block through `ofgpu::io::output_plan`. What is left here is the
// `run` half, which is a different claim: no driver that calls this adjusts
// its own time step, and `ofgpu-vof` (the one that does) reads the three
// `run` keys from its own JSONC cases without it (SPEC-LIT 20.12).

/// Refuse the case-format blocks no driver in this crate reads.
///
/// Call once, straight after [`load_case`], from every driver that accepts a
/// JSONC case. `None` - an OpenFOAM case directory - is a no-op, because the
/// OpenFOAM format has no such blocks; the equivalent `controlDict` entries
/// are refused by `read_control_dict` in the library.
///
/// What is refused, and what the message names instead:
///
/// * `run.adjustTimeStep: true` -> `-deltaT` for a fixed step, `ofgpu-vof`
///   for the one adaptive loop this crate has
/// * `run.maxCo`, `run.maxDeltaT` -> the same
///
/// **The `output` block is no longer here.** SPEC-LIT S44 implemented it;
/// [`output_plan`] resolves it and `ofgpu::io::output_plan` carries its own
/// S13.4 refusals, which are about individual entries rather than the block.
///
/// `run.endTime`/`run.deltaT` are NOT refused: both formats' readers already
/// turn them into `TurbulenceControls::n_outer_iterations`/`delta_t`
/// (`JsonCase::lower`, `read_control_dict`), so they reach the solver. A
/// driver whose run mode comes from the command line instead says so in its
/// own banner - `ofgpu-lowmach` does.
pub fn refuse_unimplemented_blocks(json: Option<&LoweredCase>) -> Result<()> {
    let Some(l) = json else { return Ok(()) };

    if l.run.adjust_time_step {
        ofgpu::io::contract::unsupported_note(
            "run.adjustTimeStep",
            "true",
            &["false"],
            "this driver does not adjust its own time step; the step is run.deltaT, or -deltaT on the command line. ofgpu-vof is the one adaptive loop in this crate (-maxCo, or controlDict/adjustTimeStep + maxCo) and it reads run.adjustTimeStep, run.maxCo and run.maxDeltaT from its own JSONC cases (SPEC-LIT 20.12)",
            "a fixed time step of run.deltaT",
            (),
        )?;
    }

    if let Some(co) = l.run.max_co {
        ofgpu::io::contract::unsupported_note(
            "run.maxCo",
            &g(f64::from(co)),
            &[],
            "run.maxCo only means anything to a loop that adjusts its step, and of the drivers that read a JSONC case only ofgpu-vof has one (SPEC-LIT 20.12) - see run.adjustTimeStep",
            "a fixed time step of run.deltaT",
            (),
        )?;
    }

    if let Some(dt) = l.run.max_delta_t {
        ofgpu::io::contract::unsupported_note(
            "run.maxDeltaT",
            &g(f64::from(dt)),
            &[],
            "run.maxDeltaT only means anything to a loop that adjusts its step, and of the drivers that read a JSONC case only ofgpu-vof has one (SPEC-LIT 20.12) - see run.adjustTimeStep",
            "a fixed time step of run.deltaT",
            (),
        )?;
    }

    Ok(())
}

/// SPEC-LIT 105.12: the `motion` block, refused by name in every driver that
/// cannot move a mesh. `ofgpu-lowmach` is the one driver that runs it, and it
/// does not call this.
pub fn refuse_motion_block(json: Option<&LoweredCase>, driver: &str) -> Result<()> {
    match json.and_then(|l| l.motion.as_ref()) {
        None => Ok(()),
        Some(_) => Err(Error::Config(format!(
            "motion: {driver} cannot move a mesh - the case's `motion` block is run by \
             ofgpu-lowmach only (SPEC-LIT 105.12)"
        ))),
    }
}

// ---- SPEC-LIT 138.9: what a mesh-only binary does not use ----
//
// T20-PAR-03's helpers, moved here from `ofgpu-par` by T20-PAR-03b so that
// `ofgpu-par`'s case mode and `ofgpu-decompose` share one rule for what a
// case "states" (contract C-H).

use ofgpu::error::IoContext;

/// The first whitespace-delimited word of `s`.
pub fn first_word(s: &str) -> &str {
    s.split_whitespace().next().unwrap_or("")
}

/// SPEC-LIT 138.9 (T20-PAR-03): one statement of a mode's input that the
/// mode does not use. `label` names it ("system/fvSolution", "0/",
/// "physics"); `entries` are its stated names, possibly empty.
pub struct UnusedGroup {
    pub label: String,
    pub entries: Vec<String>,
}

impl UnusedGroup {
    /// "label (e1, e2, ...)", or "label" when `entries` is empty.
    pub fn line(&self) -> String {
        if self.entries.is_empty() {
            self.label.clone()
        } else {
            format!("{} ({})", self.label, self.entries.join(", "))
        }
    }
}

/// SPEC-LIT 138.9: a dictionary's stated entries, as N1 lists them:
/// `d.sub_keys("")` without `FoamFile`, with `solvers` replaced by
/// `solvers/<name>` for each of `d.sub_keys("solvers")`, byte-sorted.
/// T18-PAR-02 reuses it on its `-fvSolution` file (contract C-H).
pub fn stated_entries(d: &FoamDict) -> Vec<String> {
    let mut out = Vec::new();
    for k in d.sub_keys("") {
        if k == "FoamFile" {
            continue;
        }
        let solvers = if k == "solvers" { d.sub_keys("solvers") } else { Vec::new() };
        if solvers.is_empty() {
            out.push(k);
        } else {
            out.extend(solvers.into_iter().map(|n| format!("solvers/{n}")));
        }
    }
    out.sort();
    out.dedup();
    out
}

/// The regular files directly in `dir` whose names do not start with `.`,
/// byte-sorted; none when `dir` is not a directory.
fn regular_files(dir: &Path) -> Result<Vec<String>> {
    let mut out = Vec::new();
    if !dir.is_dir() {
        return Ok(out);
    }
    for e in std::fs::read_dir(dir).path(dir)? {
        let p = e.path(dir)?.path();
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if p.is_file() && !name.is_empty() && !name.starts_with('.') {
            out.push(name);
        }
    }
    out.sort();
    Ok(out)
}

/// SPEC-LIT 138.9 (D2.3): the two statements the case mode honours
/// trivially - a `dynamicMeshDict` naming no mesh motion (the mesh IS
/// static) and a `radiationProperties` naming no model. In `ofgpu-par`
/// every other value of either is refused earlier by `refuse_unconverted`
/// (SPEC-LIT 139.10).
fn honoured_trivially(label: &str, d: &FoamDict) -> bool {
    match label {
        "constant/dynamicMeshDict" => {
            matches!(first_word(d.get_or("dynamicFvMesh", "")), "" | "staticFvMesh")
        }
        "constant/radiationProperties" => {
            matches!(first_word(d.get_or("radiationModel", "")), "" | "none")
        }
        _ => false,
    }
}

/// The JSONC blocks N1 lists in this order when present; any other key the
/// reader keeps follows, byte-sorted (SPEC-LIT 138.9, D2).
const JSONC_ORDER: [&str; 8] =
    ["physics", "turbulence", "patches", "initial", "numerics", "run", "output", "sources"];

/// SPEC-LIT 138.9, Table H row 1: every group `case` states outside its mesh
/// (D2), in N1's order. A directory: each regular file directly in
/// `system/`, then in `constant/` (byte-sorted, dot-files skipped, the two
/// trivially honoured statements skipped), then one `0/` group. A .json or
/// .jsonc file ([`is_json_case`]): its blocks other than `$schema`,
/// `name` and `mesh`, with `patches` listed by its rules' keys other than
/// `match` and `kind`. The rule enumerates; it holds no list of file names.
pub fn unused_case_settings(case: &Path) -> Result<Vec<UnusedGroup>> {
    if is_json_case(case) {
        return unused_jsonc_blocks(case);
    }
    let mut out = Vec::new();
    for dir in ["system", "constant"] {
        for name in regular_files(&case.join(dir))? {
            let label = format!("{dir}/{name}");
            let parsed = FoamDict::read(&case.join(dir).join(&name)).ok();
            if parsed.as_ref().is_some_and(|d| honoured_trivially(&label, d)) {
                continue;
            }
            let entries = parsed.map(|d| stated_entries(&d)).unwrap_or_default();
            out.push(UnusedGroup { label, entries });
        }
    }
    let zero = regular_files(&case.join("0"))?;
    if !zero.is_empty() {
        out.push(UnusedGroup { label: "0/".to_string(), entries: zero });
    }
    Ok(out)
}

/// The JSONC route of [`unused_case_settings`]: the case as the reader keeps
/// it, serialised, so an optional block is listed exactly when it is stated
/// (every optional block is `skip_serializing_if`).
fn unused_jsonc_blocks(case: &Path) -> Result<Vec<UnusedGroup>> {
    let jc = read_case_jsonc(case)?;
    let v = serde_json::to_value(&jc)
        .map_err(|e| Error::Config(format!("{}: {e}", case.display())))?;
    let Some(obj) = v.as_object() else {
        return Ok(Vec::new());
    };
    let mut keys: Vec<&str> = JSONC_ORDER.into_iter().filter(|k| obj.contains_key(*k)).collect();
    let mut rest: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !JSONC_ORDER.contains(k) && !matches!(*k, "$schema" | "name" | "mesh"))
        .collect();
    rest.sort();
    keys.extend(rest);
    let mut out = Vec::new();
    for k in keys {
        if k == "patches" {
            let mut fields: Vec<String> = obj[k]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|r| r.as_object())
                .flat_map(|r| r.keys().cloned())
                .filter(|f| f != "match" && f != "kind")
                .collect();
            fields.sort();
            fields.dedup();
            if !fields.is_empty() {
                out.push(UnusedGroup { label: k.to_string(), entries: fields });
            }
        } else {
            out.push(UnusedGroup { label: k.to_string(), entries: Vec::new() });
        }
    }
    Ok(out)
}

/// SPEC-LIT 138.9, contract C-H: the notice N1, or `None` when `groups` is
/// empty. The caller prints it with ONE `eprintln!`. `prog` is the binary's
/// name ("ofgpu-par", "ofgpu-decompose").
pub fn unused_notice(
    prog: &str,
    head: &str,
    groups: &[UnusedGroup],
    tail: &str,
) -> Option<String> {
    if groups.is_empty() {
        return None;
    }
    let lines: Vec<String> = groups.iter().map(|g| format!("  {}", g.line())).collect();
    Some(format!("{prog}: note: {head} Not used:\n{}\n  ({tail})", lines.join("\n")))
}

/// Refuse `nNonOrthogonalCorrectors` to a driver whose ONLY equations are
/// the turbulence ones.
///
/// SPEC-LIT §13.4, and a finding OF the standing pair test rather than of
/// the audit that prompted it: **no turbulence model in this crate loops over
/// `n_non_orth_correctors`.** `energy.rs`, `momentum.rs`,
/// `scalar_transport.rs` and `simple.rs` each carry
/// `for _pass in 0..=ctrl.n_non_orth_correctors` around their
/// assemble-and-solve; `models/*.rs` carry none, so the `k` and
/// `epsilon`/`omega` equations always make exactly one pass.
///
/// The correction ITSELF is applied - `RasCore::assemble_after_diffusivity`
/// calls `fvm_laplacian_non_orth_correction` - so what a case loses is the
/// re-evaluation of that explicit term against a fresher solution
/// (Jasak §3.4.3), not the term. That is a smaller thing than §13.4.1's five
/// instances, and it is still a setting the case states and the solver drops.
///
/// Refused HERE and not in `RasCore::new`, and the line is exact: in
/// `ofgpu-plume`, `ofgpu-buoyant` and `ofgpu-lowmach` the same entry reaches
/// `T`, `U` and `p`, so it is NOT inert there and a blanket refusal would be
/// telling a user "not supported" about a setting three of their four
/// equations honour - both of those drivers' pair tests carry it and both
/// pass. In `ofgpu-k-epsilon` and `ofgpu-k-omega` there is no other
/// equation, so it is inert in the full sense §13.4.1 means, which is
/// exactly what `every_wired_setting_changes_what_the_run_writes` measured
/// before this refusal existed.
pub fn refuse_non_orth_correctors_without_another_equation(
    cc: &CaseControls,
    driver: &str,
) -> Result<()> {
    if cc.turb.n_non_orth_correctors == 0 {
        return Ok(());
    }
    ofgpu::io::contract::unsupported_note(
        "nNonOrthogonalCorrectors",
        &cc.turb.n_non_orth_correctors.to_string(),
        &["0"],
        &format!(
            "no turbulence model in ofgpu loops over the non-orthogonal corrector count: the k and epsilon/omega equations make one pass, with SPEC-LIT 2.4's correction applied once and not refreshed. {driver} solves nothing else, so the entry would reach no equation at all. ofgpu-plume, ofgpu-buoyant and ofgpu-lowmach do honour it, on their T, U and p equations"
        ),
        "one pass - the correction applied once, exactly as nNonOrthogonalCorrectors 0",
        (),
    )
}

/// Refuse a case that names gravity to a driver with no temperature to build
/// SPEC-LIT §17's `G_b = (nu_t/Pr_t) g.grad(T)/T` from.
///
/// `ofgpu-k-epsilon` and `ofgpu-k-omega` solve the two turbulence transport
/// equations on a FROZEN `U` and `phi` and read no `T` at all, so gravity
/// cannot reach their `k` and `epsilon`/`omega` equations - and both models
/// have a `set_buoyancy` that nothing was calling. A case naming
/// `physics.gravity` (or `constant/g`) therefore got a run with `G_b`
/// identically zero and was not told, which is §13.4's silent substitution
/// with a named term missing from the equations.
///
/// Both case formats reach this through `CaseControls::buoyancy`, so one
/// call covers a JSONC case and an OpenFOAM one alike.
///
/// **The `named` test is not optional and not a nicety.**
/// `BuoyancyCoeffs::default()` is `(0 0 -9.81)`, deliberately - see its own
/// doc comment - so `cc.buoyancy.is_active()` is TRUE for every OpenFOAM case
/// that has no `constant/g` at all, `cases/channel` included. Refusing on
/// `is_active()` alone would refuse every case in this repository over a
/// number no case file contains, which is §13.4 read backwards: an error
/// about a setting the user never wrote is as wrong as silence about one
/// they did.
///
/// So the refusal fires only where the CASE named gravity: `constant/g`
/// present on the OpenFOAM path, and always on the JSONC path, where
/// `physics.gravity` is a required field and `[0, 0, 0]` is how a case says
/// "none".
pub fn refuse_buoyancy_without_temperature(
    case_path: &Path,
    cc: &CaseControls,
    json: Option<&LoweredCase>,
    driver: &str,
) -> Result<()> {
    let named = match json {
        Some(_) => true,
        None => case_path.join("constant").join("g").exists(),
    };
    if !named || !cc.buoyancy.is_active() {
        return Ok(());
    }
    let gv = cc.buoyancy.g;
    ofgpu::io::contract::unsupported_note(
        "physics.gravity (constant/g)",
        &format!("({} {} {})", g(f64::from(gv.x)), g(f64::from(gv.y)), g(f64::from(gv.z))),
        &["(0 0 0)"],
        &format!(
            "{driver} solves the turbulence transport equations on a frozen U and phi and reads no temperature field, so SPEC-LIT §17's buoyancy production G_b = (nu_t/Pr_t) g.grad(T)/T has nothing to be built from. ofgpu-plume, ofgpu-buoyant and ofgpu-lowmach transport T and do wire G_b into k and epsilon/omega"
        ),
        "no buoyancy production - G_b identically zero, exactly as gravity (0 0 0)",
        (),
    )
}

/// SPEC-LIT §13.4 for `constant/physicalProperties`' `viscosityModel` in a
/// driver that solves NO momentum equation.
///
/// §38 makes the laminar viscosity a function of the local strain-rate
/// magnitude, and the strain rate comes from `grad(U)`. A driver that holds
/// `U` frozen and solves only the turbulence transport equations reads that
/// entry and can do nothing with it - which is precisely the defect §13.4.1's
/// standing test exists to catch, and precisely how `viscosityModel` sat in
/// every generated case, read by nothing at all, until §38.
///
/// So it is refused BY NAME, and the refusal says which drivers do solve
/// momentum. `Newtonian`/`constant` is not refused: that is the case's own
/// single `nu`, which this driver does read.
pub fn refuse_rheology_without_momentum(cc: &CaseControls, driver: &str) -> Result<()> {
    if cc.rheology.is_newtonian() {
        return Ok(());
    }
    ofgpu::io::contract::unsupported_note(
        "constant/physicalProperties: viscosityModel",
        cc.rheology.model.name(),
        &["Newtonian", "constant"],
        &format!(
            "{driver} solves the turbulence transport equations on a frozen U and assembles no momentum equation, so SPEC-LIT 38's nu(gdot) has no strain rate to be evaluated at and would be read by nothing. ofgpu-buoyant and ofgpu-lowmach assemble momentum and do apply it"
        ),
        "Newtonian - the case's own single nu",
        (),
    )
}

/// The SPEC-LIT §13.4.2 disclosure line for ONE equation a driver assembles
/// itself, spelled the way the case's own entries spell it.
///
/// `print_effective_settings` (`src/io/case.rs`) prints what
/// [`CaseControls`] carries, which is the turbulence equations plus whichever
/// `divSchemes` keys the case happens to name; it cannot print what a driver
/// resolved for an equation `CaseControls` knows nothing about, and in
/// particular it prints `gradSchemes/default` where the equation may have
/// been given `gradSchemes/grad(T)`. This is that missing line, written once
/// so two drivers cannot spell the same disclosure differently.
///
/// `field` is the equation's own field name - `"T"`, `"U"` - and every key
/// printed is derived from it, because §13.4.1(a) is exactly the rule that
/// the entry and the equation must carry the same name.
pub fn equation_settings_line(
    field: &str,
    laplacian_key: &str,
    div: DivEntry,
    grad: GradScheme,
    sn: SnGradScheme,
    n_non_orth: usize,
    relax: Scalar,
    solver: &SolverControls,
) -> String {
    format!(
        "{field} equation: div(phi,{field}) {}{} | grad({field}) {} | {laplacian_key} snGrad {}, {n_non_orth} corrector(s) | relax {} | solvers/{field} {} + {}, tol {:e}, relTol {}, maxIter {}",
        if div.bounded { "bounded " } else { "" },
        div.scheme.describe(),
        grad.describe(),
        sn.describe(),
        g(f64::from(relax)),
        solver.solver.name(),
        solver.precon.name(),
        solver.tolerance,
        solver.rel_tol,
        solver.max_iter,
    )
}

/// The output ROOT a driver should write into - the case directory itself
/// for an OpenFOAM case, [`json_case_output_dir`] for a JSONC one.
pub fn output_root(case_path: &Path) -> PathBuf {
    if is_json_case(case_path) {
        json_case_output_dir(case_path)
    } else {
        case_path.to_path_buf()
    }
}

// ==========================================================================
//  Number formatting, C++ `std::ostream` style
// ==========================================================================

/// `std::ostream << double` with the default `precision(6)`, i.e. `%g`.
///
/// `1000`, `0.5`, `1e-05`, `1e+07`. Rust's `{}` writes the last two as
/// `0.00001` and `10000000`, which is a diff on every line that carries a
/// viscosity or a residual.
pub fn g(x: f64) -> String {
    g_prec(x, 6)
}

/// [`g`] with an explicit significant-digit count.
pub fn g_prec(x: f64, prec: i32) -> String {
    if x == 0.0 {
        return "0".to_string();
    }
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".to_string() } else { "-inf".to_string() };
    }

    // Decimal exponent AFTER rounding to `prec` significant digits: 9.999996e2
    // rounds to 1e3 and must be treated as exponent 3, not 2.
    let mut exp = x.abs().log10().floor() as i32;
    if format!("{:.*}", (prec - 1) as usize, x.abs() / 10f64.powi(exp)).starts_with("10") {
        exp += 1;
    }

    let trimmed = |s: String| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    };

    if exp < -4 || exp >= prec {
        let mantissa = trimmed(format!("{:.*}", (prec - 1) as usize, x / 10f64.powi(exp)));
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exp.abs())
    } else {
        trimmed(format!("{:.*}", (prec - 1 - exp).max(0) as usize, x))
    }
}

/// `std::scientific` with `setprecision(prec)`, i.e. `%.*e`.
///
/// The exponent is padded to two digits with an explicit sign, which is what
/// C and C++ do and what Rust's `{:e}` does not.
pub fn sci(x: f64, prec: usize) -> String {
    if !x.is_finite() {
        return g(x);
    }

    let s = format!("{:.*e}", prec, x);

    match s.split_once('e') {
        Some((mantissa, exp)) => {
            let (sign, digits) = match exp.strip_prefix('-') {
                Some(d) => ('-', d),
                None => ('+', exp.trim_start_matches('+')),
            };
            format!("{mantissa}e{sign}{digits:0>2}")
        }
        None => s,
    }
}

// ==========================================================================
//  Device banner
// ==========================================================================

/// `float` or `double`, whichever the `single` feature selected. Mirrors
/// `OFGPU_SCALAR_IS_FLOAT` in the C++ build.
pub fn precision_name() -> &'static str {
    if std::mem::size_of::<Scalar>() == 4 {
        "float"
    } else {
        "double"
    }
}

/// The header line every driver opens with:
/// `ofgpu k-epsilon | <device> sm_<cc> | <n> MiB | precision double`.
pub fn device_banner(gpu: &Gpu, tag: &str) -> Result<String> {
    let ctx = gpu.ctx();
    if gpu.is_processor() {
        // The engine's name says the threads and the instructions; no memory of a card.
        return Ok(format!("ofgpu {tag} | {} | precision {}", ctx.name()?, precision_name()));
    }
    let (major, minor) = ctx.compute_capability()?;
    let total = ctx.total_mem()?;

    Ok(format!(
        "ofgpu {tag} | {} sm_{major}{minor} | {} MiB | precision {}",
        ctx.name()?,
        total >> 20,
        precision_name()
    ) + if env!("OFGPU_SAME_MATH_BUILD") == "1" { " | OFGPU_SAME_MATH, for tests" } else { "" })
}

/// Resident device memory on the whole card, `total - free` from
/// `mem_get_info`: every process on the card, not this one. Under the
/// Windows display driver it counts another process only some of the time,
/// which is what `docs/11`'s 4.72 M-cell "cliff" was. For this process's own
/// bytes use `Gpu::pool_usage` (SPEC-LIT 111.1, 111.2).
pub fn resident_mib(gpu: &Gpu) -> Result<(usize, usize)> {
    let (free, total) = gpu.mem_info()?;
    Ok(((total - free) >> 20, total >> 20))
}

// ==========================================================================
//  The output seam - `-output foam|vtu|nvdb|vdb|usda`, comma list
// ==========================================================================

// `OutputFormat`, `OUTPUT_FORMAT_NAMES`, `parse_output_formats` and
// `build_writers` used to live here. SPEC-LIT S44 moved them into
// `ofgpu::io::output_plan` UNCHANGED and re-exports them from here, so no
// driver's `use common::{...}` line had to change. The reason for the move is
// the whole point of S44: the case file's `output` block and the command
// line's `-output` must build the SAME writers in the SAME order, and two
// copies of that mapping is one copy too many.
// Not every binary uses every one of these - `ofgpu-k-omega` reads no JSONC
// case and so never sees an `OutputPlan` - and each `[[bin]]` compiles this
// file separately, so an unqualified re-export warns in five of the six.
#[allow(unused_imports)]
pub use ofgpu::io::output_plan::{
    build_writers, parse_output_formats, refuse_output_named_twice, OutputFormat, OutputPipeline,
    OutputPlan, OUTPUT_FORMAT_NAMES,
};

/// The usage line every driver that supports `-output` prints.
pub const OUTPUT_USAGE: &str =
    "  -output LIST     comma list of foam,vtu,nvdb,vdb,usda (default: foam)";

/// The case's `output` block, resolved - SPEC-LIT S44.
///
/// `None` on the OpenFOAM path (that format has no such block) and for a
/// JSONC case that names none, which is every case written before S44 and
/// which keeps the command-line route bitwise what it was.
pub fn output_plan(json: Option<&LoweredCase>) -> Result<Option<OutputPlan>> {
    let Some(l) = json else { return Ok(None) };
    let Some(o) = &l.output else { return Ok(None) };
    let plan = OutputPlan::from_json(o)?;
    // Under `-permissive` every sub-block can be substituted away; an empty
    // plan is no plan, and the driver falls back to its command line.
    Ok(if plan.is_empty() { None } else { Some(plan) })
}

// ==========================================================================
//  Restart (`.mcr`) - shared helpers for ofgpu-buoyant and ofgpu-vof
// ==========================================================================
//
// `ofgpu::restart` gives the format; every driver still has to say WHICH of
// its fields go in, which is genuinely driver-specific (a buoyant run has
// `k`/`epsilon`/`T`, a VOF run has `alpha`/`p_rgh`). The `Scalar`/`Vec3` <->
// `f64` conversion at the seam now lives in `ofgpu::restart`
// (`widen_scalars`/`widen_vectors`/`narrow_scalars`/`narrow_vectors`,
// SPEC-LIT §118.6) so the integration test exercises the production seam;
// these thin wrappers keep the drivers' call sites unchanged.

use ofgpu::restart::{
    narrow_scalars, narrow_vectors, widen_scalars, widen_vectors, FieldKind, RestartData,
    RestartField,
};
use ofgpu::Vec3;

/// A `CellScalar` [`RestartField`] from a field's own `Scalar` buffers.
pub fn restart_scalar(name: &str, internal: &[Scalar], boundary: &[Scalar]) -> RestartField {
    RestartField {
        name: name.to_string(),
        kind: FieldKind::CellScalar,
        internal: widen_scalars(internal),
        boundary: widen_scalars(boundary),
    }
}

/// A `CellVector` [`RestartField`], xyz-interleaved.
pub fn restart_vector(name: &str, internal: &[Vec3], boundary: &[Vec3]) -> RestartField {
    RestartField {
        name: name.to_string(),
        kind: FieldKind::CellVector,
        internal: widen_vectors(internal),
        boundary: widen_vectors(boundary),
    }
}

/// A `SurfaceScalar` [`RestartField`] - `phi`, always: one value per
/// INTERNAL face in `internal`, one per boundary face in `boundary`.
pub fn restart_surface(name: &str, internal: &[Scalar], boundary: &[Scalar]) -> RestartField {
    RestartField {
        name: name.to_string(),
        kind: FieldKind::SurfaceScalar,
        internal: widen_scalars(internal),
        boundary: widen_scalars(boundary),
    }
}

/// The inverse of [`restart_scalar`]'s `internal`/`boundary` - `f64` back to
/// this build's `Scalar` (identity under `f64`, a narrowing cast under
/// `single`).
pub fn from_restart_scalars(v: &[f64]) -> Vec<Scalar> {
    narrow_scalars(v)
}

/// The inverse of [`restart_vector`] - de-interleave `f64` triples back into
/// `Vec3`.
pub fn from_restart_vectors(v: &[f64]) -> Vec<Vec3> {
    narrow_vectors(v)
}

/// The named field, or a named error - a restart file missing a field this
/// driver needs is corrupt or was written by a different driver, and saying
/// which field is missing is more useful than an index-out-of-range panic.
pub fn find_restart_field<'a>(data: &'a RestartData, name: &str) -> Result<&'a RestartField> {
    data.fields
        .iter()
        .find(|f| f.name == name)
        .ok_or_else(|| Error::Config(format!("restart file has no field named \"{name}\"")))
}

/// The mean of a field's internal cell values - what this crate's restart
/// carries as `p0` (see `ofgpu::restart`'s module doc). *DESIGN* - `Simple`
/// and `Vof` both re-pin their pressure to zero at a reference cell after
/// every correction (`fix_pressure_level`), so nothing in this crate reads
/// `p0` back on restart; it is carried purely as a diagnostic record of the
/// pressure level a restart was written at; the pressure FIELD itself is
/// restored exactly through the ordinary `CellScalar` `p`/`p_rgh` entry.
pub fn mean(v: &[Scalar]) -> Scalar {
    if v.is_empty() {
        0.0
    } else {
        v.iter().copied().sum::<Scalar>() / v.len() as Scalar
    }
}

/// Build the header half of a [`RestartData`] from the mesh alone - callers
/// fill in `fields`.
pub fn restart_shell(mesh_hash: u64, time: f64, p0: Scalar, hm: &ofgpu::HostMesh) -> RestartData {
    RestartData {
        mesh_hash,
        time,
        p0: f64::from(p0),
        // `ofgpu-buoyant`/`ofgpu-vof` have no `p0` ODE (SPEC-LIT §25.2 is
        // `ofgpu-lowmach`-only) and so nothing to carry here; `ofgpu-lowmach`'s
        // own `write_restart_checkpoint` overwrites this field with
        // `GasState::dp0dt()` after calling this - see `.mcr`'s "Version 2"
        // doc in `ofgpu::restart`.
        dp0dt: 0.0,
        n_cells: hm.n_cells as u64,
        n_internal: hm.n_internal_faces as u64,
        n_boundary: hm.n_boundary_faces as u64,
        fields: Vec::new(),
    }
}

// ==========================================================================
//  Command line
// ==========================================================================

/// The value following a flag, or a diagnostic naming the flag that is
/// missing one.
///
/// The C++ called `std::exit(1)` from inside its lambda; returning an error
/// lets the caller print it the same way it prints every other failure.
pub fn next_arg(args: &[String], i: &mut usize) -> Result<String> {
    let flag = args.get(*i).cloned().unwrap_or_default();
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| ofgpu::Error::Config(format!("missing value after {flag}")))
}

/// `std::atoi`: the leading integer, or zero. Deliberately not
/// `str::parse`, because the C++ accepts `50x` and a stricter reader here
/// would reject a command line the reference build runs.
pub fn atoi(s: &str) -> i64 {
    let t = s.trim_start();
    let (sign, digits) = match t.strip_prefix('-') {
        Some(d) => (-1i64, d),
        None => (1i64, t.strip_prefix('+').unwrap_or(t)),
    };

    let mut v: i64 = 0;
    for c in digits.chars() {
        match c.to_digit(10) {
            Some(d) => v = v.saturating_mul(10).saturating_add(i64::from(d)),
            None => break,
        }
    }

    sign * v
}

// ==========================================================================
//  Which driver builds which model - SPEC-LIT 13.4's "name the alternative"
// ==========================================================================

/// Which binary builds a given model, so a refusal can point somewhere real.
///
/// Written out rather than derived from the name: `RasModel::name()` is what a
/// CASE FILE writes, and mangling it into a binary name gave
/// `ofgpu-laundersharmake` and `ofgpu-realizableke` - neither of which exists.
/// A table of six entries the compiler checks for exhaustiveness cannot drift
/// the way a `to_lowercase().replace(..)` chain did.
pub fn driver_for(m: RasModel) -> &'static str {
    match m {
        // All three k-epsilon variants live in one driver: same two fields,
        // same two `0/` files, same three outputs.
        RasModel::KEpsilon | RasModel::RealizableKE | RasModel::RNGkEpsilon => "ofgpu-k-epsilon",
        // SPEC-LIT 165.1 (T20-TRB-06a): kEpsilon with section 17's G_b, so
        // only where a temperature is solved and the case has gravity.
        RasModel::BuoyantKEpsilon => {
            "ofgpu-buoyant, ofgpu-lowmach or ofgpu-plume (with gravity; SPEC-LIT 165.1)"
        }
        // SPEC-LIT §33 needs `wallTreatment lowRe` and a wall-resolving mesh,
        // which is a different CASE, not a different coefficient set - the
        // coupled drivers are where it is reachable.
        RasModel::LaunderSharmaKE => "ofgpu-buoyant or ofgpu-lowmach",
        RasModel::KOmega => "ofgpu-k-omega",
        // SPEC-LIT 143.4 (T20-TRB-03b D8): Wilcox 2006 is built only through
        // `build_coupled`, and refused there in a case with gravity (it has
        // no G_b). `ofgpu-k-omega` builds the 1988 `KOmega` alone.
        RasModel::KOmega2006 => "ofgpu-lowmach or ofgpu-buoyant, with gravity (0 0 0) (SPEC-LIT 143.4)",
        // SST is built only where SPEC-LIT 6.6's wall distance is computed:
        // `KOmegaSst::new` takes it and checks its length, `build_coupled`
        // computes it, and `ofgpu-k-omega` does neither.
        // The scale-adaptive SST (SPEC-LIT 164.3) needs the same distance.
        RasModel::KOmegaSST | RasModel::KOmegaSstSas => "ofgpu-buoyant or ofgpu-lowmach",
        // SPEC-LIT S88/S89: the transition model is `kOmegaSST` with two more
        // equations bolted on, and it is reachable exactly where SST is
        // reachable through `build_coupled`. NOT `ofgpu-k-omega`: SST needs
        // the wall distance of SPEC-LIT 6.6, which `build_coupled` computes
        // and that driver does not, so naming it here would have the driver's
        // own refusal point straight back at it - the circular pointer
        // S13.4's "name the alternative" exists to stop.
        RasModel::KOmegaSstLM => "ofgpu-buoyant or ofgpu-lowmach",
        // SPEC-LIT 91.5: the 2015 gamma model is `kOmegaSST` with one more
        // equation bolted on, and it is reachable exactly where SST is
        // reachable through `build_coupled` - NOT `ofgpu-k-omega`, which
        // computes no wall distance and so could not build SST even if it
        // accepted the model name (SPEC-LIT 6.6's wall distance is what
        // `KOmegaSst::new` asks for, and `build_coupled` is what computes it).
        RasModel::KOmegaSstGamma => "ofgpu-buoyant or ofgpu-lowmach",
        // SPEC-LIT S56/S57: SA and its SA-background hybrids have their own
        // standalone driver in `ofgpu-sa`, which builds the model directly
        // rather than through `build_coupled`.
        // SPEC-LIT §56.8 refuses SA in a buoyant solver - §17's G_b enters a
        // k equation and it has none - but with gravity (0 0 0) the coupled
        // drivers run plain SA since T20-TRB-02a, which seeds its nuTilda
        // (§58.1). Its SA-background hybrids stay with `ofgpu-sa`. The
        // SST-background hybrids go through `build_coupled` like SST itself.
        RasModel::SpalartAllmaras => {
            "ofgpu-lowmach or ofgpu-buoyant with gravity (0 0 0), or ofgpu-sa on a frozen U"
        }
        RasModel::HybridSa => "ofgpu-sa",
        RasModel::HybridSst => "ofgpu-buoyant or ofgpu-lowmach",
        RasModel::Les => "ofgpu-buoyant or ofgpu-lowmach",
        RasModel::Laminar => "any driver",
    }
}

/// SPEC-LIT §89.1, §90.5, §91.5 (T20-TRB-02a D9): the transition banner's
/// line for the model that runs, or `None` for a model that transports no
/// `gamma`. `kOmegaSSTGamma`'s line closes with a claim that has a gate
/// behind it (§90.7 measured the frame dependence LM2009 has and this model
/// does not); `kOmegaSSTLM`'s carries no such claim.
pub fn gamma_banner(model: RasModel, lo: f64, hi: f64) -> Option<String> {
    match model {
        RasModel::KOmegaSstGamma => Some(format!(
            "transition: kOmegaSSTGamma (SPEC-LIT 90), initial gamma in [{}, {}] | \
             Galilean invariant (Gate 90-G)",
            g(lo),
            g(hi)
        )),
        RasModel::KOmegaSstLM => Some(format!(
            "transition: kOmegaSSTLM (SPEC-LIT 89), initial gamma in [{}, {}]",
            g(lo),
            g(hi)
        )),
        _ => None,
    }
}

/// SPEC-LIT §89.1, §90.5, §91.5: the transition banner's `gamma`-range half.
///
/// The coupled drivers print `turbulence model: <name>` BEFORE any `0/`
/// field is uploaded, so the initial `gamma` range cannot ride that line -
/// it is printed here instead, at the call site just before the first outer
/// iteration's `correct`, on the field that `correct` will actually read
/// (after `turb.initialise`, and after a restart's `.mcr` has overwritten
/// it, which is the state worth reporting). [`gamma_banner`] words the line
/// for `model` (T20-TRB-02a D9). Silent on every model that transports no
/// `gamma`.
pub fn report_gamma_range(
    gpu: &Gpu,
    model: RasModel,
    fields: &[(&'static str, &ofgpu::GpuScalarField)],
) -> Result<()> {
    let Some((_, gamma)) = fields.iter().find(|(n, _)| *n == "gamma") else {
        return Ok(());
    };
    let v = gpu.download(&gamma.f)?;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &x in &v {
        let x = f64::from(x);
        lo = lo.min(x);
        hi = hi.max(x);
    }
    if v.is_empty() {
        (lo, hi) = (0.0, 0.0);
    }
    if let Some(line) = gamma_banner(model, lo, hi) {
        println!("{line}");
    }
    Ok(())
}

// ==========================================================================
//  Test scaffolding for SPEC-LIT 13.4.1's standing requirement
// ==========================================================================
//
// > Two short runs of the driver, differing in exactly one setting of the
// > case file and nothing else, must write DIFFERENT output. If they are
// > bit-identical, the setting is inert.
//
// `ofgpu-lowmach` has had such a test since instance 4
// (`every_wired_setting_changes_what_the_run_writes`), built on generated
// JSONC case TEXT. The other five drivers take an OpenFOAM case DIRECTORY,
// so theirs is built on `blockgen::write_case` plus a textual edit of one
// dictionary entry - which is the same idea and, if anything, a stricter one:
// the edit is applied to a case this repository itself ships the generator
// for, so a knob that stops matching is a knob whose spelling changed.
//
// Shared here rather than copied into five test modules because every
// `[[bin]]` includes this file, and five copies of a test harness is five
// chances for one of them to stop checking what it claims to.
#[cfg(test)]
pub mod knobs {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A private directory per call - `cargo test` is multi-threaded, and
    /// every one of these lets a driver write a time directory into it.
    pub fn scratch_dir(tag: &str) -> PathBuf {
        static N: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!(
            "ofgpu_13_4_1_{}_{}_{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed),
            tag
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("scratch dir");
        d
    }

    /// Every file under `root`, as `(relative path, contents)`, sorted.
    ///
    /// The whole written state rather than one number: a setting that moves
    /// only `k`, or only `T`, is still a setting that reached the solver.
    pub fn written_state(root: &Path) -> Vec<(String, String)> {
        fn walk(dir: &Path, prefix: &str, out: &mut Vec<(String, String)>) {
            let Ok(rd) = std::fs::read_dir(dir) else { return };
            for e in rd.flatten() {
                let p = e.path();
                let name = e.file_name().to_string_lossy().to_string();
                let rel = if prefix.is_empty() {
                    name.clone()
                } else {
                    format!("{prefix}/{name}")
                };
                if p.is_dir() {
                    walk(&p, &rel, out);
                } else if let Ok(s) = std::fs::read_to_string(&p) {
                    out.push((rel, s));
                }
            }
        }
        let mut out = Vec::new();
        walk(root, "", &mut out);
        out.sort();
        out
    }

    /// Every TIME DIRECTORY a run wrote, as `(relative path, contents)`.
    ///
    /// A driver that writes into `<case>/<time>/` rather than one fixed
    /// directory cannot be compared with [`written_state`] on the case root:
    /// the root also holds `system/` and `constant/`, and a knob that edits
    /// `system/fvSchemes` would then make the two sides differ BY THE KNOB
    /// ITSELF - a test that passes without the setting ever reaching the
    /// solver, which is the precise failure 13.4.1 is about.
    ///
    /// `0` is excluded because it is the start time, i.e. an input.
    pub fn written_time_dirs(case: &Path) -> Vec<(String, String)> {
        let mut out = Vec::new();
        let Ok(rd) = std::fs::read_dir(case) else { return out };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if !e.path().is_dir() {
                continue;
            }
            match name.parse::<f64>() {
                Ok(t) if t != 0.0 => {}
                _ => continue,
            }
            for (rel, text) in written_state(&e.path()) {
                out.push((format!("{name}/{rel}"), text));
            }
        }
        out.sort();
        out
    }

    /// One setting turned: which dictionary FILE it lives in, the text as
    /// `blockgen::write_case` writes it, and the text to put there instead.
    ///
    /// A textual edit rather than a struct field, because the point of the
    /// test is that the CASE FILE reaches the solver - patching a control
    /// struct would skip exactly the reader under test.
    pub struct Knob {
        /// What is being turned, for the failure message.
        pub label: &'static str,
        /// Relative to the case root - `"system/fvSchemes"`.
        pub file: &'static str,
        pub from: &'static str,
        pub to: &'static str,
        /// An edit applied to BOTH sides of the pair, before the one above.
        ///
        /// Some entries bite only through another. `gradSchemes` is read by
        /// a convection scheme that carries a limiter or a deferred
        /// correction and by nothing else, so in a case whose `div(phi,k)` is
        /// first-order upwind no gradient is ever formed and turning
        /// `gradSchemes` alone is inert BY ARITHMETIC, whatever the reader
        /// does. Putting the enabling entry here rather than folding it into
        /// `to` keeps the two sides differing in exactly one setting, which
        /// is what makes the result a statement about THAT setting.
        ///
        /// `NO_PRE` - the common case - is no prerequisite.
        pub pre: (&'static str, &'static str, &'static str),
    }

    /// No prerequisite edit, for the `pre` field of a plain knob.
    pub const NO_PRE: (&str, &str, &str) = ("", "", "");

    /// Apply one knob to a freshly generated case, and fail loudly if the
    /// text it was written against is no longer there.
    ///
    /// The `assert` is the part that matters: a knob whose `from` has drifted
    /// out of `blockgen`'s generator would silently turn NOTHING, and the
    /// test would then pass by comparing two identical runs against
    /// themselves - a green test measuring nothing, which is the failure mode
    /// this whole subsection exists to prevent.
    pub fn apply(case: &Path, k: &Knob, side: bool) {
        let (pre_file, pre_from, pre_to) = k.pre;
        if !pre_file.is_empty() {
            edit(case, k.label, pre_file, pre_from, pre_to);
        }
        if !side {
            return;
        }
        edit(case, k.label, k.file, k.from, k.to);
    }

    fn edit(case: &Path, label: &str, file: &str, from: &str, to: &str) {
        let p = case.join(file);
        let text =
            std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        assert!(
            text.contains(from),
            "knob {label:?} no longer matches {file}: the generator's text for {from:?} has changed, so this knob turns nothing and the pair it is in would pass vacuously"
        );
        std::fs::write(&p, text.replacen(from, to, 1))
            .unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    }

    /// The message every driver's pair test fails with, so all six read the
    /// same and name SPEC-LIT the same.
    pub fn assert_none_inert(inert: &[&str]) {
        assert!(
            inert.is_empty(),
            "these settings are INERT - two runs of the driver differing only in \
             them wrote bit-identical fields, so a case can ask for them and the \
             solver will not honour them (SPEC-LIT 13.4.1): {inert:?}"
        );
    }

    /// Replace the body of `patch`'s entry in `<case>/0/<field>` (the lines
    /// between its `{` and `}`) with `body`; panics naming the file and patch
    /// when the entry is absent.
    pub fn set_patch(case: &Path, field: &str, patch: &str, body: &str) {
        let p = case.join("0").join(field);
        let text =
            std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        let head = format!("\n    {patch}\n    {{\n");
        let from = text
            .find(&head)
            .map(|i| i + head.len())
            .unwrap_or_else(|| panic!("{}: no boundaryField entry for patch {patch}", p.display()));
        let len = text[from..]
            .find("\n    }")
            .unwrap_or_else(|| panic!("{}: patch {patch}'s entry is not closed", p.display()));
        let new = format!("{}{}{}", &text[..from], body.trim_end(), &text[from + len..]);
        std::fs::write(&p, new).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    }
}

// ==========================================================================
//  Tests
// ==========================================================================

/// These run once per binary that includes the module, because each `[[bin]]`
/// is its own crate. That is the cost of sharing host code between binaries
/// without a third crate, and it is worth paying: a formatter that silently
/// drifts from `std::ostream` turns every side-by-side diff against the C++
/// build into noise, which is the one thing this module exists to prevent.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g_matches_ostream_defaults() {
        assert_eq!(g(1000.0), "1000");
        assert_eq!(g(0.5), "0.5");
        assert_eq!(g(1e-5), "1e-05");
        assert_eq!(g(1.0), "1");
        assert_eq!(g(0.0), "0");
        assert_eq!(g(1e7), "1e+07");
        assert_eq!(g(-0.001), "-0.001");
        // Six significant digits, trailing zeros stripped.
        assert_eq!(g(6.355280e-05), "6.35528e-05");
        assert_eq!(g(0.09), "0.09");
    }

    #[test]
    fn sci_pads_the_exponent_to_two_digits() {
        // Rust's own `{:e}` writes `6.813e-1`; C and C++ write `6.813e-01`,
        // and these lines are diffed against the C++ build.
        assert_eq!(sci(0.6813, 3), "6.813e-01");
        assert_eq!(sci(0.0, 3), "0.000e+00");
        assert_eq!(sci(1.0, 3), "1.000e+00");
        assert_eq!(sci(7e-18, 0), "7e-18");
        assert_eq!(sci(1.5e7, 3), "1.500e+07");
        assert_eq!(sci(-2.5e-13, 3), "-2.500e-13");
    }

    #[test]
    fn atoi_takes_the_leading_integer_like_c() {
        assert_eq!(atoi("50"), 50);
        assert_eq!(atoi("-7"), -7);
        assert_eq!(atoi("  12abc"), 12);
        // A flag misread as a positional argument must become 0, which is what
        // the C++ benchmark's argument loop relies on.
        assert_eq!(atoi("-iters"), 0);
        assert_eq!(atoi(""), 0);
    }

    /// SPEC-LIT 91.5: `driver_for(KOmegaSstGamma)` names a binary that
    /// exists and is NOT `ofgpu-k-omega` - a driver that computes no wall
    /// distance cannot build the SST the 2015 model is bolted onto. The
    /// coupled drivers are where `build_coupled` reaches the 2015 model,
    /// exactly as for `kOmegaSSTLM`.
    #[test]
    fn the_gamma_model_reaches_the_coupled_drivers() {
        let d = driver_for(RasModel::KOmegaSstGamma);
        assert!(!d.contains("ofgpu-k-omega"), "{d}");
        assert!(d.contains("ofgpu-buoyant"), "{d}");
        assert!(d.contains("ofgpu-lowmach"), "{d}");
        // And the same answer its predecessor gets: one route, two models.
        assert_eq!(d, driver_for(RasModel::KOmegaSstLM));
    }

    /// SPEC-LIT 6.6: `driver_for(KOmegaSST)` names a binary that exists and
    /// is NOT `ofgpu-k-omega` - a driver that cannot compute the wall
    /// distance `KOmegaSst::new` takes cannot be the answer. The coupled
    /// drivers are where `build_coupled` computes that distance before
    /// building the model, exactly as for the two transitional models.
    #[test]
    fn plain_sst_reaches_the_coupled_drivers() {
        let d = driver_for(RasModel::KOmegaSST);
        assert!(!d.contains("ofgpu-k-omega"), "{d}");
        assert!(d.contains("ofgpu-buoyant"), "{d}");
        assert!(d.contains("ofgpu-lowmach"), "{d}");
        // And the same answer the transitional models get: one route, three.
        assert_eq!(d, driver_for(RasModel::KOmegaSstLM));
        assert_eq!(d, driver_for(RasModel::KOmegaSstGamma));
        assert_eq!(d, driver_for(RasModel::KOmegaSstSas));
    }

    /// T-B5 (T20-TRB-06a, SPEC-LIT 165.1): `buoyantKEpsilon` runs in the three
    /// drivers that solve a temperature, never in `ofgpu-k-epsilon`.
    #[test]
    fn the_buoyant_k_epsilon_name_reaches_the_buoyant_drivers() {
        assert_eq!(
            driver_for(RasModel::BuoyantKEpsilon),
            "ofgpu-buoyant, ofgpu-lowmach or ofgpu-plume (with gravity; SPEC-LIT 165.1)"
        );
    }

    /// T-E1 (T20-TRB-02a D9): kOmegaSSTGamma's banner is today's line byte
    /// for byte; kOmegaSSTLM's names its own model and makes no Galilean
    /// claim (SPEC-LIT 90.7 measured LM2009 frame-dependent); a model that
    /// transports no gamma prints nothing.
    #[test]
    fn gamma_banner_names_the_model_that_runs() {
        assert_eq!(
            gamma_banner(RasModel::KOmegaSstGamma, 0.0, 1.0).as_deref(),
            Some(
                "transition: kOmegaSSTGamma (SPEC-LIT 90), initial gamma in [0, 1] | \
                 Galilean invariant (Gate 90-G)"
            )
        );
        let lm = gamma_banner(RasModel::KOmegaSstLM, 1.0, 1.0).expect("LM has a banner");
        assert!(lm.contains("kOmegaSSTLM") && lm.contains("[1, 1]"), "{lm}");
        assert!(!lm.contains("Galilean"), "{lm}");
        assert!(gamma_banner(RasModel::KOmegaSST, 0.0, 1.0).is_none());
    }

    /// T-E2 (T20-TRB-02a D10): a refusal of SpalartAllmaras points at the
    /// coupled drivers (gravity 0) and still at `ofgpu-sa`.
    #[test]
    fn driver_for_points_sa_at_the_coupled_drivers() {
        let d = driver_for(RasModel::SpalartAllmaras);
        assert!(d.contains("ofgpu-lowmach") && d.contains("ofgpu-sa"), "{d}");
        assert_eq!(driver_for(RasModel::HybridSa), "ofgpu-sa");
    }

    /// SPEC-LIT 143.4 (T20-TRB-03b, D8): kOmega2006 is built only through
    /// `build_coupled`, so `driver_for` names the coupled drivers.
    #[test]
    fn driver_for_points_k_omega_2006_at_the_coupled_drivers() {
        let d = driver_for(RasModel::KOmega2006);
        assert!(d.contains("ofgpu-lowmach") && d.contains("ofgpu-buoyant") && d.contains("143.4"), "{d}");
        assert!(!d.contains("ofgpu-k-omega"), "{d}");
    }
}

/// The cases and the closed forms of the inflow fluctuation (SPEC-LIT 120.10,
/// 120.12) and of the cyclic jumps (120.2), for the two drivers that run them
/// - `ofgpu-lowmach` and `ofgpu-buoyant`.
#[cfg(test)]
pub mod inflow_cases {
    use super::knobs::{scratch_dir, set_patch};
    use super::*;
    use ofgpu::blockgen::{write_case, write_case_cyclic, CaseKind};
    use ofgpu::field::mapped::{turbulent_advance, turbulent_seed, TurbulentInletRule};
    use ofgpu::restart::RestartData;
    use ofgpu::Vec3;

    /// The generated `inlet`'s faces: the first patch, 4 x 4.
    pub const N_INLET: usize = 16;

    pub const TURBULENT_INLET: &str = "        type            turbulentInlet;
        referenceField  uniform (1 0 0);
        fluctuationScale (0.1 0.05 0.05);
        alpha           0.5;
        seed            7;
        value           uniform (1 0 0);";

    pub const DIGITAL_FILTER: &str = "        type            turbulentDigitalFilterInlet;
        R               (0.04 0.01 0 0.02 0 0.01);
        UMean           (1 0 0);
        L               (0.2 0.25 0.2 0.1 0.1 0.1 0.1 0.2 0.1);
        planeDivisions  (4 4);
        seed            3;
        value           uniform (1 0 0);";

    pub const DFSEM: &str = "        type            turbulentDFSEMInlet;
        R               (0.01 0 0 0.005 0 0.005);
        UMean           (1 0 0);
        sigma           0.25;
        seed            3;
        value           uniform (1 0 0);";

    /// `p_outlet - p_inlet = -0.25`: the pressure falls along +x at
    /// `G = 0.25` over the unit box, by (120.2a).
    pub const FIXED_JUMP: &str = "        type            fixedJump;
        patchType       cyclic;
        jump            uniform -0.25;";

    /// The generated `big` room of 6 x 4 x 4 cells with `body` on U's inlet.
    pub fn inflow_case(tag: &str, body: &str) -> PathBuf {
        let case = scratch_dir(tag).join("case");
        write_case(&case, CaseKind::Big, 6, 4, 4).expect("generate the big case");
        set_patch(&case, "U", "inlet", body);
        case
    }

    pub const WALL: &str = "        type            noSlip;";

    pub const MATCHED: &str = "        type            matchedFlowRateOutletVelocity;
        inletPatch      inlet;
        value           uniform (0 0 0);";

    /// `u_body` on U's outlet and no fixed pressure there: none is left.
    pub fn close_outlet(case: &Path, u_body: &str) {
        set_patch(case, "U", "outlet", u_body);
        set_patch(case, "p", "outlet", "        type            zeroGradient;");
    }

    /// What the refusal of a closed room with a drawn `inlet` says.
    pub const CLOSED_ROOM: &[&str] = &[
        "patches (no pressure boundary)",
        "patch inlet: U ",
        "draws another net flux every time step",
        "nothing takes up",
        "a fixedValue patch",
        "matchedFlowRateOutletVelocity",
        "SPEC-LIT §5.5, §120.10",
    ];

    pub fn assert_closed_room(e: &str, name: &str) {
        for w in CLOSED_ROOM.iter().chain([&name]) {
            assert!(e.contains(w), "{name}: no {w:?} in: {e}");
        }
    }

    /// Assert that after three steps the inlet brings in draw 3's flux and the
    /// rest of the boundary, the outlet, carries out draw `n`'s.
    pub fn assert_outlet_carries_draw(case: &Path, n: usize) {
        let rd = checkpoint(case);
        let phi = &field(&rd, "phi").boundary;
        let (inflow, out) = phi.split_at(N_INLET);
        let d = draws(3);
        // The inlet's faces are 1/16 m2 each, their outward normal -x.
        let of = |k: usize| d[k].chunks(3).map(|v| f64::from(v[0])).sum::<f64>() / N_INLET as f64;
        let (i, o) = (-inflow.iter().sum::<f64>(), out.iter().sum::<f64>());
        println!("in {i:e}, out {o:e}; draws 2 and 3 bring {:e} and {:e}", of(2), of(3));
        let held = if cfg!(feature = "single") { 1e-5 } else { 1e-12 };
        assert!((i - of(3)).abs() <= held, "the inlet brings {i:e}");
        assert!((o - of(n)).abs() <= held, "the outlet carries {o:e}, draw {n} brings {:e}", of(n));
        assert!((of(3) - of(2)).abs() > 1e-2, "draws 2 and 3 bring the same");
    }

    /// Every `from` in the file becomes `to`; at least one there.
    fn edit(case: &Path, file: &str, from: &str, to: &str) {
        let p = case.join(file);
        let text = std::fs::read_to_string(&p).expect("read the generated file");
        assert!(text.contains(from), "{file} no longer holds {from:?}");
        std::fs::write(&p, text.replace(from, to)).expect("write the edited file");
    }

    /// The unit box of 8 x 4 x 4 cells, every pair cyclic, laminar, without
    /// gravity, at the uniform velocity `u0`, with `body` on p's `inlet` - the
    /// owner half of the x pair. Three pressure correctors: a step from
    /// `p = 0` is uniform again to `(d/A)^3`, some 1e-14, `A` the momentum
    /// diagonal and `d` its viscous part. `p` unrelaxed: a relaxed `p` would
    /// carry a part of its slope against the whole jump.
    pub fn box_case(tag: &str, u0: &str, body: &str) -> PathBuf {
        let case = scratch_dir(tag).join("case");
        write_case_cyclic(&case, CaseKind::Big, 8, 4, 4, &[0, 1, 2]).expect("generate the box");
        edit(&case, "constant/momentumTransport", "simulationType  RAS;", "simulationType  laminar;");
        edit(&case, "system/fvSchemes", "Gauss linearUpwind grad(U);", "Gauss linear;");
        edit(
            &case,
            "system/fvSolution",
            "    nNonOrthogonalCorrectors 0;",
            "    nNonOrthogonalCorrectors 0;\n    nCorrectors 3;",
        );
        edit(&case, "system/fvSolution", "        p               0.3;", "        p               1;");
        std::fs::write(
            case.join("constant/g"),
            "dimensions      [0 1 -2 0 0 0 0];\nvalue           (0 0 0);\n",
        )
        .expect("write constant/g");
        // Every solve to the round-off of the build.
        let tol = if cfg!(feature = "single") { "1e-06" } else { "1e-15" };
        edit(&case, "system/fvSolution", "tolerance       1e-08;", &format!("tolerance       {tol};"));
        edit(&case, "system/fvSolution", "relTol          0.01;", "relTol          0;");
        edit(&case, "system/fvSolution", "relTol          0.1;", "relTol          0;");
        let p = case.join("0").join("U");
        let text = std::fs::read_to_string(&p).expect("read 0/U");
        let (a, b) = (
            text.find("internalField").expect("internalField"),
            text.find("boundaryField").expect("boundaryField"),
        );
        let new = format!("{}internalField   uniform {u0};\n\n{}", &text[..a], &text[b..]);
        std::fs::write(&p, new).expect("write 0/U");
        set_patch(&case, "p", "inlet", body);
        case
    }

    /// The generated `big` room as a duct along x, `inlet` to `outlet` a
    /// cyclic pair between walls, with [`FIXED_JUMP`] driving it. Its walls
    /// give it a steady state, which [`box_case`] has not.
    pub fn duct_case(tag: &str) -> PathBuf {
        let case = scratch_dir(tag).join("case");
        write_case_cyclic(&case, CaseKind::Big, 8, 4, 4, &[0]).expect("generate the duct");
        set_patch(&case, "p", "inlet", FIXED_JUMP);
        case
    }

    /// The face values of [`TURBULENT_INLET`] for the draws `0..=n`, by the
    /// host twins of SPEC-LIT 120.10.
    pub fn draws(n: u64) -> Vec<Vec<Scalar>> {
        let rule = TurbulentInletRule {
            start: 0,
            size: N_INLET,
            ncomp: 3,
            reference: [1.0, 0.0, 0.0].repeat(N_INLET),
            scale: Vec3::new(0.1, 0.05, 0.05),
            alpha: 0.5,
            seed: 7,
        };
        let mut v = vec![0.0 as Scalar; 3 * N_INLET];
        turbulent_seed(&rule, &mut v);
        let mut out = vec![v.clone()];
        for k in 1..=n {
            turbulent_advance(&rule, k, &mut v);
            out.push(v.clone());
        }
        out
    }

    /// `<case>/restart.mcr`.
    pub fn checkpoint(case: &Path) -> RestartData {
        let hm = load_case(case).expect("read the mesh").0;
        ofgpu::restart::read_restart(&case.join("restart.mcr"), ofgpu::restart::mesh_hash(&hm))
            .expect("read the checkpoint")
    }

    fn field<'a>(rd: &'a RestartData, name: &str) -> &'a ofgpu::restart::RestartField {
        rd.fields.iter().find(|f| f.name == name).unwrap_or_else(|| panic!("no {name}"))
    }

    /// U's values on the inlet in a checkpoint, component-fastest.
    pub fn inlet_u(rd: &RestartData) -> Vec<Scalar> {
        field(rd, "U").boundary[..3 * N_INLET].iter().map(|&v| v as Scalar).collect()
    }

    /// Assert that the checkpoint's inlet is draw `n`, bit for bit.
    pub fn assert_inlet_is_draw(case: &Path, n: usize) {
        let d = draws(n as u64);
        let got = inlet_u(&checkpoint(case));
        for (i, (a, b)) in got.iter().zip(&d[n]).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "face {} component {}: the run holds {a}, draw {n} is {b}, draw {} is {}",
                i / 3,
                i % 3,
                n - 1,
                d[n - 1][i]
            );
        }
        assert!((d[n][0] - d[n - 1][0]).abs() > 1e-3, "draws {n} and {} agree on face 0", n - 1);
    }

    /// Assert that `<case>/<time>/U` was written with draw `n` on the inlet.
    pub fn assert_written_draw(case: &Path, time: &str, n: usize) {
        let want = draws(n as u64).remove(n);
        let u = ofgpu::io::fields::read_vector_field(&case.join(time).join("U"), 96)
            .expect("read the written U");
        let got = &u.boundary["inlet"].value_v;
        assert_eq!(got.len(), N_INLET, "{time}/U: the inlet's list");
        for (i, v) in got.iter().enumerate() {
            for (k, a) in [v.x, v.y, v.z].into_iter().enumerate() {
                let b = want[3 * i + k];
                assert!(
                    (f64::from(a) - f64::from(b)).abs() <= 5e-6 * f64::from(b).abs() + 1e-12,
                    "{time}/U face {i} component {k}: written {a}, draw {n} is {b}"
                );
            }
        }
    }

    /// The largest departure of the inlet's U from (1 0 0).
    pub fn inlet_fluctuation(case: &Path) -> f64 {
        let u = inlet_u(&checkpoint(case));
        u.chunks(3)
            .map(|v| (v[0] - 1.0).abs().max(v[1].abs()).max(v[2].abs()))
            .fold(0.0, Scalar::max)
            .into()
    }

    /// The uniform `U_x` of a box whose pressure falls along x by `drop` in
    /// all: each row's `p` steps by `-drop / 8` a cell to `tol` relative, `U`
    /// is uniform and along x. The single build is held at 1e-5.
    pub fn assert_box(case: &Path, drop: f64, tol: f64) -> f64 {
        let single = cfg!(feature = "single");
        let held = |t: f64| if single { 1e-5 } else { t };
        let rd = checkpoint(case);
        let p = &field(&rd, "p").internal;
        let want = -drop / 8.0;
        let worst = p
            .chunks(8)
            .flat_map(|row| row.windows(2).map(|w| ((w[1] - w[0]) / want - 1.0).abs()))
            .fold(0.0, f64::max);
        println!("p steps by {want:e} a cell, worst {worst:.3e} relative");
        assert!(worst <= held(tol), "p does not step by {want:e} a cell: {worst:e}");
        let u = &field(&rd, "U").internal;
        let mean = u.chunks(3).map(|v| v[0]).sum::<f64>() / (u.len() / 3) as f64;
        let spread = u.chunks(3).map(|v| (v[0] - mean).abs()).fold(0.0, f64::max);
        let across = u.chunks(3).map(|v| v[1].abs().max(v[2].abs())).fold(0.0, f64::max);
        println!("U_x = {mean:e}, spread {spread:.3e}, |U_y|, |U_z| <= {across:.3e}");
        assert!(spread <= held(1e-12) * mean.abs(), "U_x is not uniform: {spread:e}");
        assert!(across <= if single { 1e-5 * mean.abs() } else { 1e-14 }, "U_y, U_z: {across:e}");
        mean
    }
}
