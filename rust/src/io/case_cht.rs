// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! The multi-region conduction case - SPEC-LIT §46 and §47.4, the case format
//! side.
//!
//! Provenance: ORIGINAL. This is meteor-cfd's own case format, in the JSONC
//! style `crate::io::case_json` established (`docs/05-io-redesign.md`); the
//! physics it names is SPEC-LIT §46's solid energy equation and §47's
//! conjugate interface, and the numbers a user types are the ones the
//! literature cited in those sections defines. Nothing was transcribed from
//! another code's case format. No GPL-licensed source was consulted.
//!
//! # What this format is for, and what it is not
//!
//! A stack of **solid** regions coupled through conformal interfaces, with
//! contact resistances, anisotropic conductivities and volumetric heat
//! sources: a package, a board, a wall assembly. That is the whole of
//! SPEC-LIT §46 plus §47's interface, and it is what
//! [`crate::cht::ConjugateHeat`] solves.
//!
//! **SPEC-LIT §60 added the fluid region this used to refuse.** A region may
//! now say `"kind": "fluid"`, and it then carries a `fluid` block (four
//! constant properties) instead of a `material` one, the case carries a
//! `buoyancy` block and a `numerics.flow` block, and the whole thing is
//! solved by `crate::cht::flow::run_flow_case` - §26's energy equation over
//! §47.4's concatenated mesh (§59) beside §5's SIMPLE loop on the fluid
//! block alone.
//!
//! **SPEC-LIT §79 opened it.** A fluid patch may now say
//! `"kind": "inlet"` (and carry `U`) or `"kind": "outlet"` (and carry
//! `inletOutlet` on `T`), which is the entry §60.2 recorded as not existing -
//! and the reason §60.6's Gate 6, Qu & Mudawar's forced-convection
//! micro-channel, was UNREACHABLE rather than refused. Exactly one of each, or
//! neither; **neither is §60.2's closed cavity, unchanged in every bit**, and
//! a case with no opening still writes a no-slip wall on every non-`empty`
//! fluid patch.
//!
//! One more thing moved with it: `buoyancy` is REQUIRED by a closed cavity,
//! which has nothing else that could drive it, and OPTIONAL once a case names
//! an inlet. Absent, the fluid has constant density `fluid.rho` and no body
//! force - Qu & Mudawar's own assumptions (4) and (6), and the right model for
//! a liquid, which SPEC-LIT §25's `rho = p0/(R_s T)` is not.
//!
//! §47.9's `coupledTemperature` is still refused as a patch entry, because on
//! this format an interface is declared by the `interfaces` block, and a patch
//! that named the condition without an interface behind it would be a setting
//! the case can say and the solver ignores.
//!
//! # The rule that shapes it
//!
//! **Every patch of every region must be named exactly once**, by a `patches`
//! rule or by an `interfaces` entry. Not defaulted, not inferred. An unnamed
//! patch is an error listing the patches that were named and the ones that
//! were not, because "adiabatic unless you say otherwise" is precisely how a
//! case comes to say something the solver ignores.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::blockgen::{self, BlockSpec, GradedAxis};
use crate::cht::flow::{
    Buoyancy, FlowCase, FlowControls, FlowRadiation, FlowRegion, FluidMaterial, Openings,
};
use crate::cht::{
    Conductivity, InterfaceRequest, PairingTolerances, RegionKind, SolidMaterial,
};
use crate::fv::DivScheme;
use crate::error::{Error, Result};
use crate::field::BcKind;
use crate::io::case::{LinearSolverKind, Preconditioner, SolverControls};
use crate::io::case_json::{BuoyancyModel, JsonBounds, JsonGrading, JsonGradingAxis, JsonOutput};
use crate::io::output_plan::{OutputFormat, OutputPlan};
use crate::io::polymesh::{build_host_mesh, read_poly_mesh, PolyMeshRaw};
use crate::mesh::{HostMesh, PatchKind};
use crate::momentum::BuoyancyForm;
use crate::properties::{Piece, Property};
use crate::cht::reaction::{ShortGate, Stage, ThermalRunaway};
use crate::cht::volumetric::{LoweredSource, SourceLaw, TimeTable};
use crate::sources::CellSelector;
use crate::solid::{BondTreatment, Material, NotBuilt};
use crate::{Label, Scalar, Vec3};

// ==========================================================================
//  1. The document
// ==========================================================================

/// A multi-region conduction case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtCase {
    #[serde(rename = "$schema", default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    pub name: String,
    /// At least one. Region order fixes the concatenated cell numbering
    /// (SPEC-LIT §47.4), so it is the case's own decision and not this
    /// reader's.
    pub regions: Vec<ChtRegion>,
    /// R8: the region LAYOUT the case composes from - `mesh/regions.json`,
    /// one polyMesh per region (SPEC-LIT §97). The path is RELATIVE TO THE
    /// CASE FILE'S DIRECTORY, resolved through the same rules a region's
    /// own `polyMesh` path follows. `None` is every case written before §97,
    /// unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<ChtMeshManifest>,
    /// SPEC-LIT §98.7: the directory, RELATIVE TO THE CASE FILE'S DIRECTORY,
    /// whose `constant/radiationProperties` §51.1 reads - the enclosure a
    /// conjugate case radiates in. A path and not a block: SPEC-LIT 51.1 keeps
    /// one place for those entries. `None` is every case written before §98.7.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radiation: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interfaces: Vec<ChtInterface>,
    /// SPEC-LIT §9's face body force. **Required by a fluid region and
    /// refused without one** - a body force on a stack of solids is a setting
    /// the solver would ignore, which is the §13.4.1 defect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buoyancy: Option<ChtBuoyancy>,
    /// SPEC-LIT §163: named reaction heat models a solid region may carry by
    /// writing `"reaction": "<name>"`. An entry no region names is refused -
    /// a setting the solver would ignore (§13.4.1). Empty on every case
    /// written before §163.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub reactions: BTreeMap<String, ChtReaction>,
    pub initial: ChtInitial,
    pub run: ChtRun,
    #[serde(default)]
    pub numerics: ChtNumerics,
    /// SPEC-LIT §44.1's `output` block, unchanged - on this format it
    /// selects the per-region VTU write (§96.2). Resolved through
    /// `OutputPlan::from_json` at lowering, with §96.3 row 17's refusals
    /// applied; refused whole on a case with a fluid region (row 18).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<JsonOutput>,
}

/// SPEC-LIT §9's `constant/g` and `TRef`, as a conjugate case states them.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtBuoyancy {
    /// Gravitational acceleration, m/s^2.
    pub g: [f64; 3],
    /// The reference temperature of `b = g(TRef/T - 1)`, K.
    #[serde(rename = "TRef")]
    pub t_ref: f64,
    /// SPEC-LIT 121.7: `"densityRatio"` - the default when absent - or
    /// `"boussinesq"`, lowered through
    /// [`crate::momentum::BuoyancyForm::lower`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<BuoyancyModel>,
    /// Thermal expansion coefficient [1/K] - read only under
    /// `"model": "boussinesq"`, SPEC-LIT 121.7. There is no default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
}

/// One region: a block of cells, one material, its own boundary conditions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ChtRegion {
    pub name: String,
    /// `"solid"` or `"fluid"` - SPEC-LIT §60.2. Anything else is a §13.4
    /// error listing both. A fluid region must be the FIRST region and there
    /// can be at most one (§47.4's numbering invariant).
    #[serde(default = "solid_kind")]
    pub kind: String,
    /// One region's mesh: an axis-aligned block this reader builds, or a
    /// polyMesh (or a single-volume `.msh`) read from disk - SPEC-LIT §97.1.
    /// `None` is legal exactly when the case names a `mesh.regions` manifest
    /// that lists this region (R8): the manifest's own mesh is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<ChtRegionMesh>,
    /// A **solid** region's material - SPEC-LIT §46.5. Required on a solid
    /// region and refused on a fluid one, which carries [`Self::fluid`]
    /// instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<ChtMaterial>,
    /// A **fluid** region's four constant properties - SPEC-LIT §60.2.
    /// Required on a fluid region and refused on a solid one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fluid: Option<ChtFluid>,
    /// SPEC-LIT §96.1's `mechanics` block: `Some` on a solid region whose
    /// §95 displacement is solved after the thermal one. Refused on a fluid
    /// region (§96.3 row 8), and legal only with `"mode": "stress"` on
    /// `run` - in both directions (row 14).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mechanics: Option<ChtMechanics>,
    /// Volumetric heat source `q'''`, W/m^3 - SPEC-LIT (S46.1): the die's
    /// own dissipation, in the case this format exists for. A number, a
    /// curve in `T`, or a table in `t` (SPEC-LIT §100.11).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<ChtSource>,
    /// SPEC-LIT §100.11: boxes whose sources ADD on the cells of this region
    /// whose centroids they hold.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_boxes: Vec<ChtSourceBox>,
    /// SPEC-LIT §163: the name of one entry of the case's `reactions` - the
    /// heat this region's own material releases as it reacts, on every cell
    /// of the region, each cell with its own progress. A solid region of a
    /// transient case only (§163.8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reaction: Option<String>,
    /// SPEC-LIT §163.6: this region's own uniform initial temperature, K, in
    /// place of `initial.T` - the cell a nail has already heated. A
    /// pure-conduction case only (§163.8).
    #[serde(rename = "initialT", default, skip_serializing_if = "Option::is_none")]
    pub initial_t: Option<f64>,
    /// One rule per patch. Every patch must appear here or in an
    /// `interfaces` entry; see the module doc.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patches: Vec<ChtPatchRule>,
}

fn solid_kind() -> String {
    "solid".to_string()
}

/// One region's mesh: an axis-aligned block this reader builds, or a
/// polyMesh (or a single-volume `.msh`) read from disk - SPEC-LIT §97.1.
///
/// Untagged, with the block form FIRST, so every document written before §97
/// deserialises exactly as it always did. Each form is a newtype over its own
/// `deny_unknown_fields` struct - not a struct variant - so a mistyped key is
/// refused under either form, and a document carrying both `polyMesh` and
/// `cells` matches neither variant and is a parse error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ChtRegionMesh {
    Block(ChtBlockMesh),
    PolyMesh(ChtPolyMeshRef),
}

/// The block form - what [`ChtRegionMesh`] alone was before §97, field for
/// field unchanged. An axis-aligned block; patch names are the case's, one
/// per face.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtBlockMesh {
    pub bounds: JsonBounds,
    pub cells: [u32; 3],
    /// The six face names, `-x +x -y +y -z +z`.
    pub boundaries: ChtBoundaries,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grading: Option<JsonGrading>,
}

/// The imported form - SPEC-LIT §97.1. `polyMesh` is a path RELATIVE TO THE
/// CASE FILE'S DIRECTORY: a polyMesh directory, or a case root / `constant`
/// holding one - the three probes [`read_poly_mesh`] makes - or a `.msh`
/// file with ONE volume entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtPolyMeshRef {
    #[serde(rename = "polyMesh")]
    pub poly_mesh: String,
}

/// R8's `mesh.regions` - the region LAYOUT a case composes from (SPEC-LIT
/// §97): one polyMesh per region and the conformal interface patch pairs,
/// written by `ofgpu-regions split`. One key, and the path is RELATIVE TO
/// THE CASE FILE'S DIRECTORY exactly as a region's own `polyMesh` path is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtMeshManifest {
    pub regions: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtBoundaries {
    pub xmin: String,
    pub xmax: String,
    pub ymin: String,
    pub ymax: String,
    pub zmin: String,
    pub zmax: String,
}

impl ChtBoundaries {
    fn names(&self) -> [&str; 6] {
        [
            &self.xmin, &self.xmax, &self.ymin, &self.ymax, &self.zmin, &self.zmax,
        ]
    }
}

/// SPEC-LIT §46.5's three entries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtMaterial {
    /// `rho_s`, kg/m^3.
    pub rho: f64,
    /// `c_s`, J/(kg K). A number or a curve in T (SPEC-LIT §100.2).
    pub c: ChtScalarOrCurve,
    /// `k_s`: one number for an isotropic material, three for `diag(kx,ky,kz)`
    /// in the MESH axes. Nine is a §13.4 error naming the two that are
    /// implemented - SPEC-LIT §46.4.
    pub kappa: ChtKappa,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// A fluid region's constant properties - SPEC-LIT §60.2.
///
/// Four numbers, and `Pr = mu cp/kappa` is DERIVED from them and printed
/// rather than stated: a case that stated both could contradict itself, and
/// the reader would have to pick a winner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtFluid {
    /// `rho_f` at `buoyancy.TRef`, kg/m^3.
    pub rho: f64,
    /// `c_p`, J/(kg K). A number or a curve in T (SPEC-LIT §100.2).
    pub cp: ChtScalarOrCurve,
    /// `k_f`, W/(m K). A **scalar**: an anisotropic fluid conductivity is not
    /// a thing, and three or nine components are a §13.4 error.
    /// A number or a curve in T (SPEC-LIT §100.2).
    pub kappa: ChtScalarOrCurve,
    /// Dynamic viscosity, Pa s. A number or a curve in T (SPEC-LIT §100.2).
    pub mu: ChtScalarOrCurve,
    /// SPEC-LIT §100.13: register viscous dissipation as a heat source of
    /// the fluid. Absent or `false`: no term, the bits as before.
    #[serde(default, rename = "viscousDissipation", skip_serializing_if = "is_false")]
    pub viscous_dissipation: bool,
}

/// `kappa` written either way. A user with an isotropic material should not
/// have to type a one-element list, and one with an anisotropic material
/// should not have to type three separate entries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ChtKappa {
    Isotropic(f64),
    Components(Vec<f64>),
    /// A curve in T (SPEC-LIT §100.2) - isotropic.
    Curve(ChtCurve),
}

impl ChtKappa {
    fn values(&self) -> Vec<Scalar> {
        match self {
            Self::Isotropic(k) => vec![*k as Scalar],
            Self::Components(v) => v.iter().map(|x| *x as Scalar).collect(),
            Self::Curve(_) => Vec::new(),
        }
    }
}

/// A property entry written as a number or as a curve in `T` - SPEC-LIT
/// §100.2. Untagged with the number FIRST, so every document written before
/// §100 deserialises exactly as it did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ChtScalarOrCurve {
    Number(f64),
    Curve(ChtCurve),
}

impl ChtScalarOrCurve {
    /// §100.2: the number as `Property::Constant`, or the curve lowered and
    /// validated under `path`.
    pub fn lower(&self, path: &str) -> Result<Property> {
        match self {
            Self::Number(x) => Ok(Property::Constant(*x as Scalar)),
            Self::Curve(c) => c.lower(path),
        }
    }
}

/// A volumetric source written three ways - SPEC-LIT §100.11. Untagged with
/// the number FIRST, so every document written before §100.11 deserialises
/// exactly as it did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ChtSource {
    /// W/m^3.
    Number(f64),
    /// `q'''(T)`: any of §100.1's three curve forms.
    Curve(ChtCurve),
    /// `q'''(t)`: `{ "time": [[t, q], ...] }`.
    Time(ChtTimeTable),
}

/// (S100.11) as a case writes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtTimeTable {
    /// `[[t, q'''], ...]`, `t` in s and strictly increasing from `t >= 0`,
    /// `q'''` in W/m^3.
    pub time: Vec<[f64; 2]>,
}

/// One entry of a region's `sourceBoxes` - SPEC-LIT §100.11.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtSourceBox {
    /// The closed box the covered cells' centroids fall in - §18's test.
    pub bounds: JsonBounds,
    pub source: ChtSource,
}

/// SPEC-LIT §163: one named reaction heat model, one key: `{ "thermalRunaway":
/// .. }`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum ChtReaction {
    /// (S163.1)-(S163.6): four Arrhenius decomposition reactions and the
    /// internal short circuit of a lithium-ion cell.
    ThermalRunaway(ChtThermalRunaway),
}

/// SPEC-LIT (S163.1)-(S163.6) as a case writes it. Every number is the case's;
/// nothing here has a default but the sub-step limit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ChtThermalRunaway {
    /// `R` of `k = A exp(-Ea/(R T))`, in the unit `Ea` is written per: the
    /// Boltzmann constant, J/K, for `Ea` in J per particle; 8.314 J/(mol K)
    /// for `Ea` in J/mol.
    pub gas_constant: f64,
    /// SEI decomposition, (S163.1): `dc/dt = -k c`.
    pub sei: ChtReactionStage,
    /// Anode-electrolyte reaction, (S163.2): `dc/dt = -k c exp(-t_sei/tSei0)`,
    /// `dt_sei/dt = +k c exp(-t_sei/tSei0)`.
    pub anode: ChtAnodeStage,
    /// Cathode decomposition, (S163.3): `dc/dt = +k c (1 - c)`.
    pub cathode: ChtReactionStage,
    /// Electrolyte decomposition, (S163.4): `dc/dt = -k c`.
    pub electrolyte: ChtReactionStage,
    /// The internal short circuit, (S163.5).
    pub short: ChtShortCircuit,
    /// The largest temperature change one adiabatic sub-step may make, K
    /// (S163.7). Absent: 2 K.
    #[serde(default = "default_max_temperature_step")]
    pub max_temperature_step: f64,
    /// (S163.11): `"cell"` - the default - every thermal cell reacts at its
    /// own temperature with its own progress; `"regionMean"` - the region
    /// carries ONE set of progress variables, advanced at its volume-mean
    /// temperature, and its heat is spread evenly over its mass: a lumped
    /// cell's chemistry on a conducting body. Anything else is refused
    /// listing both.
    #[serde(default = "default_kinetics")]
    pub kinetics: String,
    /// SPEC-LIT §163.12 (S163.12): the short circuit's drain is multiplied by
    /// `1/(1 + exp(-(T - temperature)/width))` at the cell's temperature - a
    /// short that needs the separator to fail first. Absent: no gate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_circuit_gate: Option<ChtShortCircuitGate>,
    /// SPEC-LIT §163.12 (S163.13): `S0` of the smooth limiter `S/(S + S0)`,
    /// `S = max(SOC, 0)`, that replaces the hard `[SOC > 0]` on the drain.
    /// Absent: the hard cut-off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soc_limiter: Option<f64>,
}

/// SPEC-LIT §163.12: the logistic gate on the short circuit's drain.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtShortCircuitGate {
    /// `Tg`, K: where the gate is one half.
    pub temperature: f64,
    /// `w`, K: the logistic scale, positive.
    pub width: f64,
}

fn default_max_temperature_step() -> f64 {
    2.0
}

fn default_kinetics() -> String {
    "cell".to_string()
}

/// One Arrhenius reaction of §163.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ChtReactionStage {
    /// Frequency factor, 1/s.
    #[serde(rename = "A")]
    pub a: f64,
    /// Activation energy, in the unit `gasConstant` is written per.
    #[serde(rename = "Ea")]
    pub ea: f64,
    /// Heat of reaction, J per kg of REACTANT.
    #[serde(rename = "H")]
    pub h: f64,
    /// Kilograms of reactant per kilogram of the region's material.
    pub mass_fraction: f64,
    /// The progress variable at t = 0, in [0, 1].
    pub c0: f64,
}

/// The anode reaction of §163, which also carries the SEI thickness scale.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ChtAnodeStage {
    #[serde(rename = "A")]
    pub a: f64,
    #[serde(rename = "Ea")]
    pub ea: f64,
    #[serde(rename = "H")]
    pub h: f64,
    pub mass_fraction: f64,
    pub c0: f64,
    /// `t_sei,0` of (S163.2), which is also where `t_sei` starts.
    pub t_sei0: f64,
}

/// The internal short circuit of (S163.5).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ChtShortCircuit {
    /// Frequency factor, 1/s.
    #[serde(rename = "A")]
    pub a: f64,
    #[serde(rename = "Ea")]
    pub ea: f64,
    /// The cell's electrical energy `h_ec`, J per kg of the region's material.
    pub energy: f64,
    /// `eta`: the fraction of `h_ec` that leaves with the vented gas and
    /// heats nothing.
    pub efficiency: f64,
    /// `gamma`: the fraction of `h_ec` already spent raising this cell to its
    /// `initialT` - the nail's local heating. Absent: 0.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub spent: f64,
    /// State of charge at t = 0, in [0, 1].
    pub soc0: f64,
}

fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

impl ChtThermalRunaway {
    /// The lowered model, validated under `path` (§163.8).
    pub fn lower(&self, name: &str, path: &str) -> Result<ThermalRunaway> {
        let stage = |a: f64, ea: f64, h: f64, x: f64, c0: f64, what: &str| -> Result<Stage> {
            if !(x > 0.0 && x <= 1.0) {
                return Err(Error::Config(format!(
                    "{path}/{what}/massFraction = {x} is not in (0, 1] - it is kilograms of \
                     reactant per kilogram of the region's material (SPEC-LIT 163.8)"
                )));
            }
            Ok(Stage { a, ea, heat: x * h, c0 })
        };
        let region_mean = match self.kinetics.as_str() {
            "cell" => false,
            "regionMean" => true,
            other => {
                return Err(Error::Config(format!(
                    "{path}/kinetics: \"{other}\" is not one of [cell, regionMean] (SPEC-LIT 163.11)"
                )))
            }
        };
        let (s, n, p, e, sc) = (&self.sei, &self.anode, &self.cathode, &self.electrolyte, &self.short);
        for (v, what) in [(sc.efficiency, "efficiency"), (sc.spent, "spent")] {
            if !(0.0..=1.0).contains(&v) {
                return Err(Error::Config(format!(
                    "{path}/short/{what} = {v} is not in [0, 1] (SPEC-LIT 163.8)"
                )));
            }
        }
        let m = ThermalRunaway {
            name: name.to_string(),
            gas_constant: self.gas_constant,
            sei: stage(s.a, s.ea, s.h, s.mass_fraction, s.c0, "sei")?,
            anode: stage(n.a, n.ea, n.h, n.mass_fraction, n.c0, "anode")?,
            t_sei0: n.t_sei0,
            cathode: stage(p.a, p.ea, p.h, p.mass_fraction, p.c0, "cathode")?,
            electrolyte: stage(e.a, e.ea, e.h, e.mass_fraction, e.c0, "electrolyte")?,
            short_a: sc.a,
            short_ea: sc.ea,
            short_heat: sc.energy * (1.0 - sc.efficiency - sc.spent),
            soc0: sc.soc0,
            max_temperature_step: self.max_temperature_step,
            region_mean,
            short_gate: self
                .short_circuit_gate
                .map(|g| ShortGate { temperature: g.temperature, width: g.width }),
            soc_limiter: self.soc_limiter,
        };
        if !(sc.energy > 0.0) || !sc.energy.is_finite() {
            return Err(Error::Config(format!(
                "{path}/short/energy = {} is not positive (SPEC-LIT 163.8)",
                sc.energy
            )));
        }
        m.validate(path)?;
        Ok(m)
    }
}

/// §100.1's three curve forms, one key each: `{ "table": .. }`,
/// `{ "polynomial": .. }`, `{ "sutherland": .. }`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum ChtCurve {
    /// (S100.2): `[[T, value], ...]`, `T` in K and strictly increasing.
    Table(Vec<[f64; 2]>),
    /// (S100.3).
    Polynomial(ChtPolynomial),
    /// (S100.4).
    Sutherland(ChtSutherland),
}

/// (S100.3) as a case writes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtPolynomial {
    /// The exponents `e_j`, one per coefficient of every piece.
    pub exponents: Vec<f64>,
    /// The pieces, contiguous and ascending in `T`.
    pub pieces: Vec<ChtPolynomialPiece>,
    /// `T_s`, K. Default 1.
    #[serde(default = "one_f64")]
    pub scale: f64,
    /// `F`. Default 1.
    #[serde(default = "one_f64")]
    pub factor: f64,
}

fn one_f64() -> f64 {
    1.0
}

/// One piece of (S100.3): its closed range in K and one coefficient per
/// exponent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtPolynomialPiece {
    pub range: [f64; 2],
    pub coefficients: Vec<f64>,
}

/// (S100.4) as a case writes it: `value` is the property at `TRef`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtSutherland {
    pub value: f64,
    #[serde(rename = "TRef")]
    pub t_ref: f64,
    #[serde(rename = "S")]
    pub s: f64,
    pub range: [f64; 2],
}

impl ChtCurve {
    /// §100.1: the curve as a validated [`Property`], every refusal naming
    /// `path`.
    pub fn lower(&self, path: &str) -> Result<Property> {
        match self {
            Self::Table(k) => {
                let knots: Vec<(Scalar, Scalar)> =
                    k.iter().map(|p| (p[0] as Scalar, p[1] as Scalar)).collect();
                Property::table(path, &knots)
            }
            Self::Polynomial(p) => {
                let e: Vec<Scalar> = p.exponents.iter().map(|x| *x as Scalar).collect();
                let pieces: Vec<Piece> = p
                    .pieces
                    .iter()
                    .map(|q| Piece {
                        lo: q.range[0] as Scalar,
                        hi: q.range[1] as Scalar,
                        coefficients: q.coefficients.iter().map(|c| *c as Scalar).collect(),
                    })
                    .collect();
                Property::polynomial(path, &e, &pieces, p.scale as Scalar, p.factor as Scalar)
            }
            Self::Sutherland(s) => Property::sutherland(
                path,
                s.value as Scalar,
                s.t_ref as Scalar,
                s.s as Scalar,
                s.range[0] as Scalar,
                s.range[1] as Scalar,
            ),
        }
    }
}

/// One patch's temperature condition, and - on a fluid region - what the patch
/// IS.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ChtPatchRule {
    /// The patch name, as `mesh.boundaries` spells it. Exact, not a pattern:
    /// a conduction stack has a handful of named faces and a pattern would
    /// only make it possible to match none of them by accident.
    #[serde(rename = "match")]
    pub match_: String,
    /// `"wall"` (the default), `"inlet"` or `"outlet"` - SPEC-LIT §79.2.
    ///
    /// This is the entry §60.2 said did not exist. Until §79 every non-`empty`
    /// patch of a fluid region was a no-slip wall and the document had no
    /// spelling for anything else, which is why §60.6's Gate 6 was
    /// UNREACHABLE rather than refused. An `inlet` carries [`Self::u`] and a
    /// `fixedValue` `T`; an `outlet` carries neither and takes `inletOutlet`
    /// or `zeroGradient`. Only a FLUID region may say either.
    #[serde(default = "wall_patch_kind")]
    pub kind: String,
    /// The inlet velocity vector, m/s - required on an `inlet` and refused
    /// anywhere else. Uniform over the patch: SPEC-LIT §79.4's
    /// flux-establishment pass takes one normal speed, and a profile is
    /// refused by name rather than averaged.
    #[serde(rename = "U", default, skip_serializing_if = "Option::is_none")]
    pub u: Option<[f64; 3]>,
    #[serde(rename = "T")]
    pub t: ChtScalarBc,
}

fn wall_patch_kind() -> String {
    "wall".to_string()
}

/// What a patch can say about `T` - SPEC-LIT §4's triple, reached by name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum ChtScalarBc {
    /// A held temperature, K.
    #[serde(rename = "fixedValue")]
    FixedValue { value: f64 },
    /// Adiabatic.
    #[serde(rename = "zeroGradient")]
    ZeroGradient,
    /// A prescribed wall heat flux, W/m^2, positive INTO the solid -
    /// SPEC-LIT §32.2.
    #[serde(rename = "fixedFluxTemperature")]
    FixedFluxTemperature { q: f64 },
    /// SPEC-LIT §79.5's outflow condition: `zeroGradient` while the flux
    /// leaves, `fixedValue inletValue` on any face where it comes back in.
    ///
    /// Legal ONLY on an `outlet` patch. On a wall the flux is identically
    /// zero, so the switch would never fire and the condition would be
    /// `zeroGradient` wearing another name - a setting the case can say and
    /// the solver ignores, which is the §13.4.1 defect.
    #[serde(rename = "inletOutlet")]
    InletOutlet {
        #[serde(rename = "inletValue")]
        inlet_value: f64,
    },
    /// SPEC-LIT §98.1: the face loses heat at a film coefficient `h`,
    /// W/(m^2 K), to an ambient at `TInf`, K, that nobody meshed -
    /// `-k dT/dn = h (T_b - TInf)`. A wall condition, on a solid or a fluid
    /// region.
    #[serde(rename = "externalConvection")]
    ExternalConvection {
        h: ChtFilmCoefficient,
        #[serde(rename = "TInf")]
        t_inf: f64,
    },
    /// SPEC-LIT §98.1: grey radiation at `emissivity`, in (0, 1], to a
    /// surround at `TEnv`, K, large enough that its temperature does not
    /// move - `-k dT/dn = eps sigma (T_b^4 - TEnv^4)`.
    #[serde(rename = "externalRadiation")]
    ExternalRadiation {
        emissivity: f64,
        #[serde(rename = "TEnv")]
        t_env: f64,
    },
    /// SPEC-LIT §98.1: both on one face, summed - the `h_total` a datasheet
    /// quotes (S98.4).
    #[serde(rename = "externalConvectionRadiation")]
    ExternalConvectionRadiation {
        h: ChtFilmCoefficient,
        #[serde(rename = "TInf")]
        t_inf: f64,
        emissivity: f64,
        #[serde(rename = "TEnv")]
        t_env: f64,
    },
    /// SPEC-LIT §98.7: a wall of the FLUID region that radiates in the
    /// enclosure the case's `radiation` names - §50.8's grey diffuse wall.
    /// `emissivity`, in (0, 1], defaults to `radiationProperties`' own; `q` is
    /// §50.3's external flux, W/m^2, delivered to the face from outside
    /// (default zero: an adiabatic, re-radiating wall).
    #[serde(rename = "s2sWall")]
    S2sWall {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        emissivity: Option<f64>,
        #[serde(default)]
        q: f64,
    },
    /// The 2-D front/back plane: the patch contributes to no surface integral
    /// at all.
    ///
    /// Spelled as a `T` condition rather than as a mesh flag because the
    /// format's one rule is that **every patch is named exactly once** (module
    /// doc), and a mesh flag that silently claimed two patches would be
    /// exactly the "adiabatic unless you say otherwise" default that rule
    /// exists to stop. `empty` patches come in opposite pairs and the axis
    /// they lie on must have one cell; `blockgen` refuses anything else,
    /// naming the axis.
    #[serde(rename = "empty")]
    Empty,
}

impl ChtScalarBc {
    /// One of §98's three words - a wall condition, legal on no opening.
    fn is_external(&self) -> bool {
        matches!(
            self,
            Self::ExternalConvection { .. }
                | Self::ExternalRadiation { .. }
                | Self::ExternalConvectionRadiation { .. }
        )
    }
}

/// SPEC-LIT §98.1's `h`: a number, W/(m^2 K), or §98.4's correlation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ChtFilmCoefficient {
    Value(f64),
    Correlation(ChtCorrelation),
}

/// SPEC-LIT §98.4: Churchill & Chu's vertical-plate correlation (S98.6),
/// evaluated ONCE at lowering from the Rayleigh number stated here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtCorrelation {
    /// `"churchillChu"`, the one that exists.
    pub correlation: String,
    /// The Rayleigh number on `L`, in `[1e-1, 1e12]`.
    #[serde(rename = "Ra")]
    pub ra: f64,
    /// The ambient fluid's Prandtl number.
    #[serde(rename = "Pr")]
    pub pr: f64,
    /// The ambient fluid's conductivity, W/(m K).
    pub kappa: f64,
    /// The plate's height, m.
    #[serde(rename = "L")]
    pub l: f64,
}

/// One conformal interface between two regions - SPEC-LIT §47.4/§47.5.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ChtInterface {
    pub region_a: String,
    pub patch_a: String,
    pub region_b: String,
    pub patch_b: String,
    /// The contact resistance, m^2 K/W. Absent is perfect contact.
    ///
    /// Mutually exclusive with `thicknessLayers`/`kappaLayers`: a case that
    /// writes both has said the same number twice and this reader has no
    /// business deciding which one it meant.
    #[serde(rename = "Rc", default, skip_serializing_if = "Option::is_none")]
    pub rc: Option<f64>,
    /// OpenFOAM's spelling of the same thing, summed by SPEC-LIT (S47.11):
    /// `R_c = sum_i t_i/k_i`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thickness_layers: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa_layers: Option<Vec<f64>>,
    /// SPEC-LIT §98.7: the interface radiates in the enclosure `radiation`
    /// names, from its fluid side, at this grey emissivity in (0, 1] - through
    /// §98.8's cell source, never through the interface's triple. Absent: it
    /// does not radiate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissivity: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtInitial {
    /// Uniform initial temperature, K. A region of a pure-conduction case
    /// may state its own uniform `initialT` instead (SPEC-LIT §163.6); an
    /// initial FIELD inside a region is not implemented.
    #[serde(rename = "T")]
    pub t: f64,
}

/// Steady, or a fixed-step transient.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ChtRun {
    /// `true`: drop `dT/dt` and solve the steady problem - SPEC-LIT §46.1's
    /// quasi-steady solid, which is a control flag and not a second code
    /// path.
    #[serde(default)]
    pub steady: bool,
    /// `"thermal"` (the default - §46's conduction, what this format has
    /// always solved) or `"stress"` (§96.1's thermo-elastic run: after the
    /// thermal solve converges, every solid region carrying a `mechanics`
    /// block has §95's displacement solved on it). Anything else is refused
    /// listing both (§96.3 row 19).
    #[serde(default = "thermal_mode")]
    pub mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_time: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_t: Option<f64>,
    /// Outer SIMPLE iterations. **Required by a fluid region and refused
    /// without one**; meaningless on a pure-conduction case, where the
    /// coupled system is solved in one pass (SPEC-LIT §47.3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterations: Option<u32>,
}

fn thermal_mode() -> String {
    "thermal".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ChtNumerics {
    /// `PCG` (the default - a pure conduction matrix is symmetric, including
    /// its coupled interface entries, SPEC-LIT §47.2) or `PBiCGStab`.
    pub solver: String,
    /// `DIC`, `DILU`, `diagonal` or `none`.
    pub preconditioner: String,
    pub tolerance: f64,
    pub max_iter: u32,
    /// Non-orthogonal corrector passes - SPEC-LIT §2.4. Zero on an
    /// orthogonal mesh, where the correction is identically zero.
    #[serde(default)]
    pub n_non_orthogonal_correctors: u32,
    /// The outer loop's own settings. **Required by a fluid region and
    /// refused without one**, for the same §13.4.1 reason as `buoyancy`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow: Option<ChtFlow>,
    /// SPEC-LIT §100.7: the conduction path's outer loop. Refused on a case
    /// with a fluid region, and on one with nothing nonlinear in it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outer: Option<ChtOuter>,
}

/// SPEC-LIT §100.7's `numerics.outer` block: the conduction path's outer
/// loop. Both entries optional; absent, the loop runs §98.3's criterion
/// and cap, so a case that states nothing runs as it did.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ChtOuter {
    /// (S100.7)'s `epsilon`: a step stops when `max|T - T_prev| <= epsilon
    /// max|T|`. In `(0, 1)`. Absent: `1e-10` (`1e-4` in the f32 build).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    /// The most passes one step may take before it is refused. Absent: 50.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_outer: Option<u32>,
}

/// SPEC-LIT §60.1's `numerics.flow` block - the SIMPLE loop's own settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ChtFlow {
    /// Momentum's implicit under-relaxation, SPEC-LIT §5.2.
    pub relax_u: f64,
    /// The pressure FIELD's explicit relaxation. Patankar §6.7 pairs it with
    /// `relaxU` as `alpha_p ~ 1 - alpha_U`; SIMPLEC permits `1.0`.
    pub relax_p: f64,
    /// `T`'s implicit under-relaxation.
    pub relax_t: f64,
    /// SIMPLEC (SPEC-LIT §5.3) rather than plain SIMPLE.
    #[serde(default)]
    pub simplec: bool,
    /// `div(phi,U)`, a `divSchemes` entry - SPEC-LIT §11.
    #[serde(default = "linear_scheme")]
    pub div_scheme_u: String,
    /// `div(phi,T)`.
    #[serde(default = "linear_scheme")]
    pub div_scheme_t: String,
    /// Stop when all three initial residuals are below this. `0` runs the
    /// full `run.iterations`.
    #[serde(default)]
    pub residual: f64,
    #[serde(default = "default_flow_tolerance")]
    pub u_tolerance: f64,
    #[serde(default = "default_flow_tolerance")]
    pub p_tolerance: f64,
    #[serde(default = "default_flow_max_iter")]
    pub u_max_iter: u32,
    #[serde(default = "default_flow_max_iter")]
    pub p_max_iter: u32,
}

fn linear_scheme() -> String {
    "Gauss linear".to_string()
}

fn default_flow_tolerance() -> f64 {
    1e-14
}

fn default_flow_max_iter() -> u32 {
    1000
}

impl Default for ChtNumerics {
    fn default() -> Self {
        Self {
            solver: "PCG".to_string(),
            preconditioner: "DIC".to_string(),
            tolerance: 1e-12,
            max_iter: 2000,
            n_non_orthogonal_correctors: 0,
            flow: None,
            outer: None,
        }
    }
}

// ==========================================================================
//  1b. The mechanics block - SPEC-LIT §96
// ==========================================================================

/// SPEC-LIT §96.1's `mechanics` block: the elastic half of a thermo-elastic
/// region. `Some` on a solid region whose §95 displacement is to be solved
/// after the thermal one; refused on a fluid one (§96.3 row 8), and legal
/// only with `"mode": "stress"` on `run`, in both directions (row 14).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtMechanics {
    /// One elastic material for the whole region - or [`Self::materials`]'s
    /// zone list instead, and never both (§96.3 row 9).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<ChtElastic>,
    /// docs/10's R4 zone list: a bonded two-material solid (a bimetal strip)
    /// is ONE region with one entry per material, not two regions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub materials: Option<Vec<ChtElasticZone>>,
    /// How the zones meet at their shared faces: `"series"` (the default) or
    /// `"linear"`. Only legal with [`Self::materials`] - one material has no
    /// bond face (§96.3 row 13).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bond: Option<String>,
    /// Every non-empty patch of the region's mesh, exactly once - interface
    /// patches included, the module doc's rule carried over whole.
    pub patches: Vec<ChtMechanicalPatchRule>,
    /// The outer loop's own settings. Both knobs optional, both defaulted.
    #[serde(default)]
    pub solver: ChtSolidSolver,
}

/// The elastic constants of one material or one zone - SPEC-LIT §96.1.
///
/// Validated at lowering by [`crate::solid::Material::validate`], which is
/// where `E <= 0`, the `nu` range and the measured 0.45 edge are refused
/// (§96.3 rows 1-2); this struct carries no logic of its own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtElastic {
    /// Young's modulus `E`, Pa. A number or a curve in T (SPEC-LIT §100.2).
    #[serde(rename = "E")]
    pub e: ChtScalarOrCurve,
    /// Poisson's ratio, in (-1, 0.5) and at most the measured edge 0.45.
    pub nu: f64,
    /// Linear thermal expansion coefficient `alpha`, 1/K.
    /// A number or a curve in T (SPEC-LIT §100.2).
    pub alpha: ChtScalarOrCurve,
    /// The stress-free temperature, K: the thermal strain is
    /// `alpha (T - TRef)`, so `alpha > 0` without it is refused (§96.3
    /// row 3), and it without `alpha` is a reference nothing reads (row 4).
    #[serde(rename = "TRef", default, skip_serializing_if = "Option::is_none")]
    pub t_ref: Option<f64>,
    /// ALWAYS refused (§96.3 row 5): nothing in §95's static solve reads a
    /// density. Present as a field, rather than left to
    /// `deny_unknown_fields`, so the message can say WHY - the same idiom
    /// `JsonExact::precision` uses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rho: Option<f64>,
}

/// One bonded material of a `materials` zone list - docs/10's R4. The zone
/// is the CLOSED box test on the cell CENTROID, and every cell must land in
/// exactly one zone (§96.3 rows 10-11).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtElasticZone {
    /// The zone's name, as the refusal and the banner print it.
    pub name: String,
    /// The closed box the zone's cells' centroids must fall in.
    pub bounds: JsonBounds,
    /// The zone's elastic constants.
    pub material: ChtElastic,
}

/// One `mechanics.patches` rule - the [`ChtPatchRule`] shape carried over:
/// the exact patch name, one condition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChtMechanicalPatchRule {
    /// The patch name, as `mesh.boundaries` spells it. An interface patch
    /// is named here too - the displacement problem does not read the
    /// thermal `interfaces` block.
    #[serde(rename = "match")]
    pub match_: String,
    /// The mechanical condition on the face.
    pub u: ChtMechanicalBc,
}

/// What a patch can say about `u` - §95's per-component statement, reached
/// by name and lowered into [`LoweredMechanicalBc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum ChtMechanicalBc {
    /// `u_i = value` per component; `null` leaves that component
    /// traction-free.
    #[serde(rename = "fixedDisplacement")]
    FixedDisplacement {
        /// Per axis; `null` is traction-free in that component.
        value: [Option<f64>; 3],
    },
    /// `(sigma . n)_i = value`, Pa, global axes. `traction [0,0,0]` is a
    /// free surface.
    #[serde(rename = "traction")]
    Traction {
        /// The traction vector, Pa.
        value: [f64; 3],
    },
    /// The normal component fixed 0, the tangential traction 0. The axis
    /// is the patch's slot in `-x +x -y +y -z +z`, divided by two.
    #[serde(rename = "symmetry")]
    Symmetry,
    /// Traction `(0, 0, 0)`.
    #[serde(rename = "free")]
    Free,
}

/// The outer displacement loop's own settings - SPEC-LIT §96.1. Two knobs,
/// both optional and defaulted; the two entries that are NOT offered
/// (`relaxation`, `ddtScheme`) are present as fields so their refusals can
/// say why, exactly as `JsonExact::precision` does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ChtSolidSolver {
    /// The outer loop's stop: the residual decades it must fall. Default
    /// `1e-6`.
    #[serde(default = "default_solid_tolerance")]
    pub tolerance: f64,
    /// The outer loop's iteration cap. Default `500`.
    #[serde(default = "default_solid_max_outer")]
    pub max_outer: u32,
    /// `false` (the default) runs §95.3's segregated outer loop; `true` runs
    /// the block-coupled solve of §109 - the three displacement components in
    /// one matrix, PBiCGStab with block-DILU, inside the same outer loop and
    /// its controls (§109.8). Only with a single `material` (§96.3 row 22).
    #[serde(default)]
    pub coupled: bool,
    /// The outer iteration around the map: `"anderson"` (the default) is
    /// §95.3's Anderson of depth five; `"gmres"` is §142.2's restarted
    /// GMRES(50) on the block map's state, only with `coupled: true`
    /// (§96.3 row 23). Any other name is refused listing both.
    #[serde(default = "default_solid_outer")]
    pub outer: String,
    /// ALWAYS refused (§96.3 row 7): the outer loop is Aitken delta-squared
    /// on the increment and its first omega is 1 - a static relaxation
    /// factor is not offered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relaxation: Option<f64>,
    /// ALWAYS refused (§96.3 row 6) through §95's inertia refusal:
    /// Newmark, HHT and generalised-alpha are not built.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ddt_scheme: Option<String>,
}

impl Default for ChtSolidSolver {
    fn default() -> Self {
        Self {
            tolerance: default_solid_tolerance(),
            max_outer: default_solid_max_outer(),
            coupled: false,
            outer: default_solid_outer(),
            relaxation: None,
            ddt_scheme: None,
        }
    }
}

fn default_solid_outer() -> String {
    "anderson".to_string()
}

fn default_solid_tolerance() -> f64 {
    1e-6
}

fn default_solid_max_outer() -> u32 {
    500
}

// ==========================================================================
//  2. Reading
// ==========================================================================

pub fn read_cht_case(path: &Path) -> Result<ChtCase> {
    crate::io::case_json::parse_jsonc_file(path)
}

pub fn parse_cht_case(text: &str, what: &str) -> Result<ChtCase> {
    crate::io::case_json::parse_jsonc_str(text, what)
}

// ==========================================================================
//  3. Lowering
// ==========================================================================

/// A patch's condition, resolved onto SPEC-LIT §4's triple.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoweredBc {
    /// `fr = 1`, `refValue = value`.
    FixedValue(Scalar),
    /// `fr = 0`, `refGrad = 0`.
    ZeroGradient,
    /// `fr = 0`, and `refGrad` is written from `q` and the face's own
    /// conductance - SPEC-LIT §32.2.
    FixedFlux(Scalar),
    /// SPEC-LIT §79.5: `refValue = inletValue`, `refGrad = 0`, and `fr`
    /// rewritten from the sign of the face flux every outer iteration by
    /// `field_ops::update_inlet_outlet`.
    InletOutlet(Scalar),
    /// SPEC-LIT §98.2: the external loss, whose triple (S98.3) is written
    /// from the face's own `C_b` - once on a face that only convects,
    /// re-linearised every Newton pass (§98.3) on one that radiates.
    External(crate::cht::ambient::ExternalLoss),
    /// SPEC-LIT §98.7: a wall of the enclosure, at its resolved emissivity and
    /// external flux `q`, W/m^2. Its triple is (S50.12), rewritten by
    /// `S2s::update` every SIMPLE iteration (§98.8).
    S2sWall { emissivity: Scalar, q: Scalar },
}

impl LoweredBc {
    pub fn kind(self) -> BcKind {
        match self {
            Self::FixedValue(_) => BcKind::FixedValue,
            Self::ZeroGradient => BcKind::ZeroGradient,
            Self::FixedFlux(_) => BcKind::FixedFluxTemperature,
            Self::InletOutlet(_) => BcKind::InletOutlet,
            Self::External(_) => BcKind::Mixed,
            Self::S2sWall { .. } => BcKind::S2sWall,
        }
    }
}

/// SPEC-LIT §98.7: the enclosure a conjugate case radiates in, resolved.
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredRadiation {
    /// `radiation`, as the case wrote it.
    pub dir: String,
    /// §51.1's dictionary, read from `<dir>/constant/radiationProperties`.
    pub config: crate::s2s::S2sConfig,
    /// `(index into interfaces, emissivity)`, one per radiating interface.
    pub interfaces: Vec<(usize, Scalar)>,
}

/// SPEC-LIT §100.6: the conduction curves one solid region wrote - `None`
/// where it wrote a number - and the region's JSON path
/// (`regions/<name>/material`), which every refusal names.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductionCurves {
    pub kappa: Option<Property>,
    pub c: Option<Property>,
    pub path: String,
}

/// SPEC-LIT §100.7: the outer loop's criterion and cap, resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OuterControls {
    /// (S100.7)'s `epsilon`.
    pub tolerance: Scalar,
    /// Passes per step before the refusal.
    pub max_outer: usize,
    /// `true` when the case wrote `numerics.outer`.
    pub stated: bool,
}

impl Default for OuterControls {
    /// §98.3's two numbers.
    fn default() -> Self {
        Self {
            tolerance: crate::cht::ambient::NEWTON_RTOL,
            max_outer: crate::cht::ambient::NEWTON_MAX_PASSES,
            stated: false,
        }
    }
}

/// SPEC-LIT §100.3: the curves one elastic zone wrote - `None` where it
/// wrote a number - and the zone's JSON path an evaluation's refusal names.
#[derive(Debug, Clone, PartialEq)]
pub struct ElasticCurves {
    pub e: Option<Property>,
    pub alpha: Option<Property>,
    pub path: String,
}

/// SPEC-LIT §96.2: one elastic zone of a region's `mechanics` block,
/// validated and in [`crate::solid::Material`]'s own units.
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredElasticZone {
    /// The zone's name, as the case spelled it.
    pub name: String,
    /// The zone's validated constants.
    pub material: crate::solid::Material,
    /// The zone's `TRef`, K - present because §96.3 row 3 required it
    /// whenever `alpha > 0`.
    pub t_ref: Scalar,
    /// §100.3: `E(T)`/`alpha(T)` if the case wrote curves; `material`
    /// then holds their values at the lower end of each range, a placeholder
    /// `crate::solid::case::run_stress` replaces.
    pub curves: ElasticCurves,
}

/// A mechanical patch condition, resolved onto §95's per-component
/// statement.
#[derive(Debug, Clone, PartialEq)]
pub enum LoweredMechanicalBc {
    /// `u_i = value` per component; `None` is traction-free in that
    /// component.
    Fixed([Option<Scalar>; 3]),
    /// `(sigma . n) = value`, Pa, global axes.
    Traction(Vec3),
    /// The normal component fixed 0, the tangential traction 0, on `axis`.
    Symmetry {
        /// The axis the plane is normal to: the patch's slot in
        /// `-x +x -y +y -z +z`, divided by two.
        axis: usize,
    },
    /// Traction `(0, 0, 0)`.
    Free,
}

/// `mechanics.solver`, resolved - SPEC-LIT §96.2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolidOuterControls {
    /// The outer loop's stop.
    pub tolerance: Scalar,
    /// The outer loop's iteration cap.
    pub max_outer: usize,
    /// `true`: the block-coupled solve (§109.8).
    pub coupled: bool,
    /// The outer iteration: Anderson of depth five, or GMRES(50) (§142.2).
    pub outer: crate::solid::outer::Relaxation,
}

/// A region's `mechanics` block, everything resolved - what
/// `crate::solid::case` (SPEC-LIT §96.2) reads.
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredMechanics {
    /// The region's index.
    pub region: usize,
    /// One zone at least - the whole region, when the case named one
    /// `material`.
    pub zones: Vec<LoweredElasticZone>,
    /// `[meshes[region].n_cells]`: the zone of every cell.
    pub zone_of_cell: Vec<usize>,
    /// How zones meet: `series` (the default) or `linear`.
    pub bond: crate::solid::BondTreatment,
    /// `(patch name, condition)`, every non-empty patch exactly once.
    pub patch_bcs: Vec<(String, LoweredMechanicalBc)>,
    /// The outer loop's settings.
    pub solver: SolidOuterControls,
}

/// Everything [`crate::cht`] needs, with every name already resolved.
#[derive(Debug)]
pub struct LoweredChtCase {
    pub name: String,
    pub region_names: Vec<String>,
    pub kinds: Vec<RegionKind>,
    pub meshes: Vec<HostMesh>,
    /// One raw polyMesh per region, in region order - bitwise what
    /// `blockgen::raw_mesh` built the matching `meshes[r]` from. `HostMesh`
    /// keeps no point set and no face polygons (SPEC-LIT §49.3), so the raw
    /// geometry travels with the lowered case instead.
    pub raw: Vec<PolyMeshRaw>,
    /// `[n_regions]`, `Some` exactly on a solid region carrying §96.1's
    /// `mechanics` block. Everything resolved and refused at lowering; read
    /// by `crate::solid::case` (§96.2).
    pub mechanics: Vec<Option<LoweredMechanics>>,
    /// `run.mode == "stress"`: §96.2's thermo-elastic run. Refused without a
    /// region carrying `mechanics`, and refused WITH one in thermal mode.
    pub stress: bool,
    /// The case's `output` block, resolved through
    /// [`crate::io::output_plan::OutputPlan::from_json`] with §96.3 row 17's
    /// refusals applied. `None` when the case says nothing.
    pub output: Option<crate::io::output_plan::OutputPlan>,
    /// `[n_regions]` the conduction entry for every region. A **fluid**
    /// region's entry is a placeholder built from its own `rho`/`cp`/`kappa`
    /// - SPEC-LIT (S59.3) masks every coefficient it produces on a fluid face
    /// away, because a fluid face carries the LIVE `k_eff`.
    pub materials: Vec<SolidMaterial>,
    /// `[n_regions]` SPEC-LIT §100.6: `Some` exactly on a solid region that
    /// wrote a curve for `kappa` or `c`; `materials` then holds the curves'
    /// values at `initial_t`, the placeholder the first pass solves with.
    pub conduction_curves: Vec<Option<ConductionCurves>>,
    /// `[n_regions]`, `Some` exactly on the fluid region - SPEC-LIT §60.2.
    pub fluids: Vec<Option<FluidMaterial>>,
    /// SPEC-LIT §9's body force. `Some` exactly when there is a fluid region.
    pub buoyancy: Option<Buoyancy>,
    /// The outer loop's settings. `Some` exactly when there is a fluid region.
    pub flow: Option<FlowControls>,
    /// SPEC-LIT §79.2's inlet/outlet pair, on the fluid region. `None` is
    /// §60.2's closed cavity, unchanged.
    pub openings: Option<Openings>,
    /// `[n_regions]` uniform volumetric source, W/m^3.
    pub sources: Vec<Scalar>,
    /// SPEC-LIT §100.11: every source that is not a region's number - a
    /// curve in `T`, a table in `t`, a box - in case order. Empty on every
    /// case written before §100.11.
    pub volumetric: Vec<LoweredSource>,
    /// SPEC-LIT §100.14: the fluid's `mu` curve and its JSON path; `None` is
    /// the number `FluidMaterial::mu` carries.
    pub viscosity: Option<(Property, String)>,
    /// SPEC-LIT §100.13: register viscous dissipation on the fluid.
    pub viscous_dissipation: bool,
    /// R8's notes, one per region the manifest ALSO lists but the case gives
    /// its own `mesh` to: the explicit form wins and the conflict is printed
    /// by `ofgpu-cht` (`  note: ...`), never silently swallowed (SPEC-LIT
    /// §97).
    pub notes: Vec<String>,
    pub interfaces: Vec<InterfaceRequest>,
    /// `(region, patch name, condition)`, one per patch that is not an
    /// interface.
    pub patch_bcs: Vec<(usize, String, LoweredBc)>,
    /// SPEC-LIT §98.7: `Some` exactly when the case names an enclosure.
    pub radiation: Option<LoweredRadiation>,
    pub initial_t: Scalar,
    /// `[n_regions]` SPEC-LIT §163.6: each region's own initial temperature -
    /// its `initialT`, or `initial_t` when it states none.
    pub region_initial_t: Vec<Scalar>,
    /// `[n_regions]` SPEC-LIT §163: `Some` exactly on a solid region that
    /// names a `reactions` entry.
    pub reactions: Vec<Option<ThermalRunaway>>,
    pub steady: bool,
    pub end_time: Scalar,
    pub delta_t: Scalar,
    pub solver: SolverControls,
    pub n_non_orthogonal_correctors: usize,
    /// SPEC-LIT §100.7: the conduction path's outer loop.
    pub outer: OuterControls,
    pub tolerances: PairingTolerances,
}

impl LoweredChtCase {
    /// The region kinds, in order.
    pub fn kinds(&self) -> Vec<RegionKind> {
        self.kinds.clone()
    }

    /// Does this case carry a fluid region - i.e. is it
    /// `crate::cht::flow::run_flow_case`'s business rather than
    /// `crate::cht::run_case`'s?
    pub fn has_fluid(&self) -> bool {
        self.kinds.iter().any(|k| *k == RegionKind::Fluid)
    }

    /// The conjugate fluid/solid case, borrowed out of this one - SPEC-LIT
    /// §60. `None` on a pure-conduction case.
    pub fn flow_case(&self) -> Option<FlowCase<'_>> {
        let flow = self.flow.clone()?;
        Some(FlowCase {
            name: self.name.clone(),
            regions: self
                .region_names
                .iter()
                .zip(&self.kinds)
                .zip(&self.materials)
                .zip(&self.fluids)
                .zip(&self.sources)
                .map(|((((name, kind), mat), fl), src)| FlowRegion {
                    name: name.clone(),
                    kind: *kind,
                    solid: (*kind == RegionKind::Solid).then(|| mat.clone()),
                    fluid: fl.clone(),
                    source: *src,
                })
                .collect(),
            meshes: &self.meshes,
            interfaces: self.interfaces.clone(),
            patch_bcs: self.patch_bcs.clone(),
            buoyancy: self.buoyancy,
            openings: self.openings.clone(),
            initial_t: self.initial_t,
            flow,
            t_solver: self.solver,
            n_non_orthogonal_correctors: self.n_non_orthogonal_correctors,
            tolerances: self.tolerances,
            conduction_curves: self.conduction_curves.clone(),
            volumetric: self.volumetric.clone(),
            viscosity: self.viscosity.clone(),
            viscous_dissipation: self.viscous_dissipation,
            radiation: self.radiation.as_ref().map(|r| FlowRadiation {
                config: r.config,
                interfaces: r.interfaces.clone(),
                raw: &self.raw,
            }),
            p0: AMBIENT_PRESSURE,
        })
    }
}

/// The ambient pressure SPEC-LIT §25's gas state is pinned at, Pa.
///
/// Not a case entry. `p0` and the molar mass are the SAME one-parameter
/// family in `rho = p0/(R_s T)` (see `FluidMaterial::gas_properties`), so a
/// case that could set both could contradict its own `fluid.rho` - and the
/// density is the number a reader checks. One standard atmosphere.
pub const AMBIENT_PRESSURE: Scalar = 101_325.0;

impl ChtCase {
    /// [`Self::lower_in`]`(None)`: every all-block case ever written needs no
    /// disk, and this is what it lowers through. A document with a `polyMesh`
    /// region is refused here BY NAME - the path is relative to the case
    /// file's directory, and with no directory there is nothing to resolve it
    /// against (SPEC-LIT §97.2).
    pub fn lower(&self) -> Result<LoweredChtCase> {
        self.lower_in(None)
    }

    /// Resolve every name, build or READ every region mesh, and refuse
    /// everything §13.4 and §97.2 say must be refused. `case_dir` is the
    /// directory holding the case file (`ofgpu-cht` passes
    /// `case_path.parent()`); `None` is [`Self::lower`], block regions only.
    pub fn lower_in(&self, case_dir: Option<&Path>) -> Result<LoweredChtCase> {
        if self.regions.is_empty() {
            return Err(Error::Config(format!(
                "{}: a conduction case needs at least one region",
                self.name
            )));
        }

        let mut index: BTreeMap<&str, usize> = BTreeMap::new();
        for (i, r) in self.regions.iter().enumerate() {
            if index.insert(r.name.as_str(), i).is_some() {
                return Err(Error::Config(format!(
                    "regions: '{}' is declared twice; region names are how \
                     `interfaces` refers to them and must be unique",
                    r.name
                )));
            }
        }

        let mut region_names = Vec::new();
        let mut kinds = Vec::new();
        let mut meshes = Vec::new();
        let mut raws = Vec::new();
        let mut materials = Vec::new();
        let mut conduction_curves: Vec<Option<ConductionCurves>> = Vec::new();
        let t0 = self.initial.t as Scalar;
        // SPEC-LIT §163: one entry per region, and which `reactions` entries
        // some region named.
        let mut region_initial_t: Vec<Scalar> = Vec::new();
        let mut reactions: Vec<Option<ThermalRunaway>> = Vec::new();
        let mut reaction_used: BTreeMap<&str, bool> =
            self.reactions.keys().map(|k| (k.as_str(), false)).collect();
        let mut fluids: Vec<Option<FluidMaterial>> = Vec::new();
        let mut sources = Vec::new();
        let mut volumetric: Vec<LoweredSource> = Vec::new();
        let mut viscosity: Option<(Property, String)> = None;
        let mut viscous_dissipation = false;
        // Which patches of which region have been spoken for, and by what.
        let mut claimed: Vec<BTreeMap<String, &'static str>> = Vec::new();
        // §97.2: each region's own patch names, as the BUILT mesh spells
        // them - the two listing refusals below read these, because an
        // imported region's names are the mesh's, not the document's.
        let mut all_patch_names: Vec<Vec<String>> = Vec::new();
        // SPEC-LIT §96.2: one lowered `mechanics` per region, `None` when
        // the region says nothing.
        let mut mechanics: Vec<Option<LoweredMechanics>> = Vec::new();
        // R8's notes - one per region the manifest also lists but the case
        // gives its own `mesh` to. `ofgpu-cht` prints them; nothing swallows
        // them.
        let mut notes: Vec<String> = Vec::new();
        // R8: the layout the case composes from, loaded BEFORE the region
        // loop so every region can look its manifest entry up by name. The
        // manifest path resolves through the SAME four checks a region's own
        // `polyMesh` path follows - there is no second mechanism.
        let layout = match &self.mesh {
            Some(m) => {
                let path = resolve_case_path("mesh/regions", case_dir, &m.regions)?;
                Some(crate::io::regions::load(&path)?)
            }
            None => None,
        };
        let by_name: BTreeMap<&str, &crate::io::regions::LoadedRegion> = match &layout {
            Some(l) => l.regions.iter().map(|r| (r.name.as_str(), r)).collect(),
            None => BTreeMap::new(),
        };

        for (i, r) in self.regions.iter().enumerate() {
            // SPEC-LIT §163.6: this region's own initial temperature is what
            // every curve of the region is first read at.
            let t0 = match r.initial_t {
                None => t0,
                Some(t) => {
                    if !(t > 0.0) || !t.is_finite() {
                        return Err(Error::Config(format!(
                            "regions/{}/initialT = {t} K is not a positive absolute temperature \
                             (SPEC-LIT 163.8)",
                            r.name
                        )));
                    }
                    t as Scalar
                }
            };
            let kind = match r.kind.as_str() {
                "solid" => RegionKind::Solid,
                "fluid" => RegionKind::Fluid,
                other => {
                    // `-permissive` cannot substitute here, and the code
                    // says so rather than reaching an `unreachable!()`: a
                    // region is solid or fluid, and there is no third
                    // thing to run instead of the one the case named.
                    crate::io::contract::unsupported(
                        &format!("regions/{}/kind", r.name),
                        other,
                        &["solid", "fluid"],
                        "solid (SPEC-LIT 46's conducting region) or fluid \
                         (SPEC-LIT 60.2's closed buoyant cavity). There is no \
                         third kind",
                        (),
                    )?;
                    return Err(Error::Config(format!(
                        "regions/{}/kind: \"{other}\" is not solid or fluid, \
                         and cannot be substituted even under -permissive - \
                         there is no third thing to run instead",
                        r.name
                    )));
                }
            };

            // SPEC-LIT 47.4's numbering invariant, checked here so the message
            // names the case's own region rather than a cell index.
            if kind == RegionKind::Fluid && i != 0 {
                return Err(Error::Config(format!(
                    "regions/{}: the fluid region is region {i}; it must be the \
                     FIRST region so the fluid block keeps its own cell and \
                     boundary-face numbering in the concatenated thermal mesh \
                     (SPEC-LIT 47.4)",
                    r.name
                )));
            }

            // Which patches are `empty` has to be known BEFORE the mesh is
            // built or read, because it is the mesh's patch TYPE and not a
            // condition written onto it afterwards.
            let empties: Vec<&str> = r
                .patches
                .iter()
                .filter(|p| matches!(p.t, ChtScalarBc::Empty))
                .map(|p| p.match_.as_str())
                .collect();
            // SPEC-LIT §79.2: an opening is the mesh's patch TYPE, exactly as
            // `empty` is, so it has to be known before the block is built. A
            // solid region cannot carry one - it has no flow - and the message
            // names the region rather than a face index.
            let mut flow_patches: Vec<&str> = Vec::new();
            for rule in &r.patches {
                match rule.kind.as_str() {
                    "wall" => {}
                    "inlet" | "outlet" => {
                        if kind != RegionKind::Fluid {
                            return Err(Error::Config(format!(
                                "regions/{}/patches: patch '{}' is an `{}`, but region '{}' is \
                                 SOLID. An opening is a place flow enters or leaves and a \
                                 conducting solid has none (SPEC-LIT 79.2); put it on the fluid \
                                 region",
                                r.name, rule.match_, rule.kind, r.name
                            )));
                        }
                        flow_patches.push(rule.match_.as_str());
                    }
                    other => {
                        // The fallback NAME is deliberately not the name of a
                        // patch kind, because there is no substitution to
                        // make: `-permissive` reaches the refusal below
                        // whatever it says here, so a `fallback_name` reading
                        // "wall" would promise, in the non-permissive
                        // message, a substitution that never happens. This is
                        // §60.3's own idiom for `regions/kind`, with the
                        // promise taken back out of it.
                        crate::io::contract::unsupported(
                            &format!("regions/{}/patches/{}/kind", r.name, rule.match_),
                            other,
                            &["wall", "inlet", "outlet"],
                            "NOTHING - the patch TYPE decides whether the pressure equation owns \
                             the face's flux, so there is no third answer to guess and this is \
                             refused under -permissive too",
                            (),
                        )?;
                        return Err(Error::Config(format!(
                            "regions/{}/patches/{}/kind: \"{other}\" is not wall, inlet or outlet, \
                             and cannot be substituted even under -permissive - the patch TYPE \
                             decides whether the pressure equation owns the face's flux, and there \
                             is no third answer to guess",
                            r.name, rule.match_
                        )));
                    }
                }
            }
            // R8, the four (mesh, manifest) combinations. The case's own
            // `mesh` wins over the manifest's, and the conflict is a printed
            // `note`, not a silence; a region with neither is refused by
            // name.
            let (mesh, rmesh) = match (&r.mesh, by_name.get(r.name.as_str())) {
                (Some(_), manifest) => {
                    let out =
                        build_region_mesh(r, kind, &empties, &flow_patches, case_dir)?;
                    if manifest.is_some() {
                        notes.push(format!(
                            "regions/{}: the case gives `mesh` and {} also \
                             lists the region; the case's mesh is used (R8: \
                             the explicit form wins)",
                            r.name,
                            self.mesh
                                .as_ref()
                                .map(|m| m.regions.as_str())
                                .unwrap_or_default()
                        ));
                    }
                    out
                }
                (None, Some(l)) => {
                    let lkind = match l.kind {
                        RegionKind::Fluid => "fluid",
                        RegionKind::Solid => "solid",
                    };
                    if lkind != r.kind {
                        return Err(Error::Config(format!(
                            "regions/{}/kind: the case says '{}' and the \
                             manifest {} says '{}' - the two name the \
                             region's physics, and they must agree",
                            r.name,
                            r.kind,
                            self.mesh
                                .as_ref()
                                .map(|m| m.regions.as_str())
                                .unwrap_or_default(),
                            lkind
                        )));
                    }
                    check_imported_patches(&r.name, kind, &l.raw, &empties, &flow_patches)?;
                    (l.mesh.clone(), l.raw.clone())
                }
                (None, None) => {
                    return Err(match &self.mesh {
                        Some(m) => Error::Config(format!(
                            "regions/{}: neither a `mesh` nor an entry in {} - \
                             a region the case composes from a layout still \
                             needs its own `mesh`, unless the manifest names \
                             it (R8)",
                            r.name, m.regions
                        )),
                        None => Error::Config(format!(
                            "regions/{}/mesh: required when the case has no \
                             `mesh.regions` manifest",
                            r.name
                        )),
                    });
                }
            };

            // SPEC-LIT §97.2: for an IMPORTED region the patch list lives on
            // disk, not in the document - so the `seen` set, and every
            // refusal below that lists a region's patches, reads the BUILT
            // mesh's patch names. For a block the two lists are the same six
            // names in the same order, so no existing message moves.
            let patch_names: Vec<String> =
                mesh.patches.iter().map(|p| p.name.clone()).collect();
            let mut seen: BTreeMap<String, &'static str> = BTreeMap::new();
            for n in &patch_names {
                seen.entry(n.clone()).or_insert("unnamed");
            }

            // SPEC-LIT §96.2: the region's `mechanics` block, if it says
            // one, lowered against the mesh just built - it is the mesh's
            // own centroids and patch slots the zones and the symmetry axes
            // are measured on.
            let mech = lower_mechanics(i, r, &mesh, &empties, &patch_names)?;

            let (mat, fluid, curves) = match (kind, &r.material, &r.fluid) {
                (RegionKind::Solid, Some(m), None) => {
                    // SPEC-LIT §100.6: a number is the constant it always was;
                    // a curve is lowered, every sample must be positive, and
                    // the material holds its value at the initial T.
                    let base = format!("regions/{}/material", r.name);
                    let kappa_path = format!("{base}/kappa");
                    let (k, kappa_curve) = match &m.kappa {
                        ChtKappa::Curve(cv) => {
                            let p = cv.lower(&kappa_path)?;
                            let v = p.value(&kappa_path, t0)?;
                            (Conductivity::Isotropic(v), Some(p))
                        }
                        _ => (
                            Conductivity::parse(
                                &m.kappa.values(),
                                &format!("regions/{}/material/kappa", r.name),
                            )?,
                            None,
                        ),
                    };
                    let c_path = format!("{base}/c");
                    let c_prop = m.c.lower(&c_path)?;
                    let c = c_prop.value(&c_path, t0)?;
                    let c_curve = (!c_prop.is_constant()).then_some(c_prop);
                    for (p, s, what) in
                        [(&kappa_curve, &kappa_path, "kappa"), (&c_curve, &c_path, "c")]
                    {
                        let Some(p) = p else { continue };
                        for t in p.samples() {
                            let v = p.value(s, t)?;
                            if !(v > 0.0) || !v.is_finite() {
                                return Err(Error::Config(format!(
                                    "{s}: at T = {t} K the curve gives {what} = {v:e}, which \
                                     is not positive (SPEC-LIT 100.6)"
                                )));
                            }
                        }
                    }
                    let mat = SolidMaterial { name: r.name.clone(), rho: m.rho as Scalar, c, k };
                    mat.validate()?;
                    let curves = (kappa_curve.is_some() || c_curve.is_some()).then(|| {
                        ConductionCurves { kappa: kappa_curve, c: c_curve, path: base.clone() }
                    });
                    (mat, None, curves)
                }
                (RegionKind::Fluid, None, Some(f)) => {
                    let base = format!("regions/{}/fluid", r.name);
                    // SPEC-LIT §100.10: the fluid's kappa may be a curve; the
                    // material then holds its value at the initial T.
                    let kappa_path = format!("{base}/kappa");
                    let kappa_prop = f.kappa.lower(&kappa_path)?;
                    let kappa = kappa_prop.value(&kappa_path, t0)?;
                    for t in kappa_prop.samples() {
                        let v = kappa_prop.value(&kappa_path, t)?;
                        if !(v > 0.0) || !v.is_finite() {
                            return Err(Error::Config(format!(
                                "{kappa_path}: at T = {t} K the curve gives kappa = {v:e}, which \
                                 is not positive (SPEC-LIT 100.10)"
                            )));
                        }
                    }
                    let fluid_curves = (!kappa_prop.is_constant()).then(|| ConductionCurves {
                        kappa: Some(kappa_prop.clone()),
                        c: None,
                        path: base.clone(),
                    });
                    // SPEC-LIT §100.14: the fluid's mu may be a curve; the
                    // material then holds its value at the initial T.
                    let mu_path = format!("{base}/mu");
                    let mu_prop = f.mu.lower(&mu_path)?;
                    let mu = mu_prop.value(&mu_path, t0)?;
                    for t in mu_prop.samples() {
                        let v = mu_prop.value(&mu_path, t)?;
                        if !(v > 0.0) || !v.is_finite() {
                            return Err(Error::Config(format!(
                                "{mu_path}: at T = {t} K the curve gives mu = {v:e}, which is \
                                 not positive (SPEC-LIT 100.14)"
                            )));
                        }
                    }
                    if !mu_prop.is_constant() {
                        viscosity = Some((mu_prop.clone(), mu_path.clone()));
                    }
                    viscous_dissipation = f.viscous_dissipation;
                    let fl = FluidMaterial {
                        name: r.name.clone(),
                        rho: f.rho as Scalar,
                        cp: number_only(
                            &f.cp,
                            &format!("{base}/cp"),
                            "the energy equation's rho cp is built from a constant",
                        )?,
                        kappa,
                        mu,
                    };
                    fl.validate()?;
                    // The conduction entry a fluid region still needs; every
                    // coefficient it produces on a fluid face is masked away
                    // by SPEC-LIT (S59.3).
                    let mat = SolidMaterial {
                        name: r.name.clone(),
                        rho: fl.rho,
                        c: fl.cp,
                        k: Conductivity::Isotropic(fl.kappa),
                    };
                    (mat, Some(fl), fluid_curves)
                }
                (RegionKind::Solid, None, _) => {
                    return Err(Error::Config(format!(
                        "regions/{}: a solid region needs a `material` block \
                         (rho, c, kappa) - SPEC-LIT 46.5",
                        r.name
                    )))
                }
                (RegionKind::Solid, Some(_), Some(_)) => {
                    return Err(Error::Config(format!(
                        "regions/{}: a SOLID region carries `material`, not \
                         `fluid`. The two name different physics (SPEC-LIT 46.5 \
                         against 60.2) and this reader will not choose between \
                         them",
                        r.name
                    )))
                }
                (RegionKind::Fluid, _, None) => {
                    return Err(Error::Config(format!(
                        "regions/{}: a fluid region needs a `fluid` block (rho, \
                         cp, kappa, mu) - SPEC-LIT 60.2",
                        r.name
                    )))
                }
                (RegionKind::Fluid, Some(_), Some(_)) => {
                    return Err(Error::Config(format!(
                        "regions/{}: a FLUID region carries `fluid`, not \
                         `material`. The two name different physics (SPEC-LIT \
                         60.2 against 46.5) and this reader will not choose \
                         between them",
                        r.name
                    )))
                }
            };

            // SPEC-LIT 60.3 refused a source on a fluid region because
            // SPEC-LIT 18's registry was not wired to this format's fluid
            // side, and a source that is read and dropped is the 13.4.1
            // defect. It is wired now: the number lowers into `sources`
            // exactly as a solid region's does, and `run_flow_case` registers
            // every region's onto its own cells of the thermal mesh in
            // `EnergySources` - the same registry, and the same energy
            // balance, a solid region's source reaches. Nothing is refused
            // here any more, and nothing is dropped either.

            // SPEC-LIT §100.11: the region's `source` and its boxes, on the
            // region's own mesh. `region_names.len()` is this region's index.
            let (source_number, source_terms) =
                lower_sources(r, region_names.len(), &mesh, t0, self.run.steady)?;
            // SPEC-LIT §163.8: the region's reaction, by name.
            let reaction = match &r.reaction {
                None => None,
                Some(name) => {
                    let path = format!("regions/{}/reaction", r.name);
                    let Some(doc) = self.reactions.get(name) else {
                        let known: Vec<&str> = self.reactions.keys().map(String::as_str).collect();
                        return Err(Error::Config(format!(
                            "{path}: \"{name}\" is not an entry of `reactions`, which holds \
                             [{}] (SPEC-LIT 163.8)",
                            known.join(", ")
                        )));
                    };
                    if kind == RegionKind::Fluid {
                        return Err(Error::Config(format!(
                            "{path}: a reaction on a fluid region - §163's source is the heat a \
                             SOLID region's own material releases, and the conjugate path does \
                             not carry it (SPEC-LIT 163.8)"
                        )));
                    }
                    if self.run.steady {
                        return Err(Error::Config(format!(
                            "{path}: a reaction on a steady case - its progress is integrated in \
                             time and a steady solve has none. Set run.steady to false and give \
                             endTime/deltaT (SPEC-LIT 163.8)"
                        )));
                    }
                    if curves.as_ref().is_some_and(|c| c.c.is_some()) {
                        return Err(Error::Config(format!(
                            "{path}: region '{}' writes its specific heat as a curve in T, and \
                             the adiabatic sub-steps divide by one number (SPEC-LIT 163.8)",
                            r.name
                        )));
                    }
                    if let Some(u) = reaction_used.get_mut(name.as_str()) {
                        *u = true;
                    }
                    let ChtReaction::ThermalRunaway(tr) = doc;
                    Some(tr.lower(name, &format!("reactions/{name}/thermalRunaway"))?)
                }
            };
            region_initial_t.push(t0);
            reactions.push(reaction);
            region_names.push(r.name.clone());
            kinds.push(kind);
            meshes.push(mesh);
            raws.push(rmesh);
            materials.push(mat);
            conduction_curves.push(curves);
            fluids.push(fluid);
            sources.push(source_number);
            volumetric.extend(source_terms);
            claimed.push(seen);
            all_patch_names.push(patch_names);
            mechanics.push(mech);
        }

        if kinds.iter().filter(|k| **k == RegionKind::Fluid).count() > 1 {
            return Err(Error::Config(
                "regions: more than one fluid region. Multiple fluid regions \
                 coupled through a solid are not implemented (SPEC-LIT 47.4); \
                 mesh them as one fluid region, or couple them through a solid \
                 whose two faces are separate interfaces"
                    .to_string(),
            ));
        }
        let has_fluid = kinds.iter().any(|k| *k == RegionKind::Fluid);

        // SPEC-LIT §163.8: an entry nothing names, and an `initialT` the
        // conjugate path would not read.
        if let Some((name, _)) = reaction_used.iter().find(|(_, used)| !**used) {
            return Err(Error::Config(format!(
                "reactions/{name}: no region names this entry in its `reaction` - a setting \
                 the solver would ignore (SPEC-LIT 13.4.1; SPEC-LIT 163.8)"
            )));
        }
        if has_fluid {
            if let Some(r) = self.regions.iter().find(|r| r.initial_t.is_some()) {
                return Err(Error::Config(format!(
                    "regions/{}/initialT: a per-region initial temperature on a case with a \
                     fluid region - the conjugate path is steady and starts every region at \
                     initial.T (SPEC-LIT 163.8)",
                    r.name
                )));
            }
        }

        // SPEC-LIT §98.7 rows 11-13: the enclosure, read BEFORE the patch
        // rules - an `s2sWall` that states no emissivity takes its dictionary's.
        let enclosure: Option<(String, crate::s2s::S2sConfig)> = match &self.radiation {
            None => None,
            Some(p) => {
                if !has_fluid {
                    return Err(Error::Config(format!(
                        "radiation = '{p}': an enclosure is the fluid volume of a conjugate \
                         case, and no region has `\"kind\": \"fluid\"` (SPEC-LIT 98.7)"
                    )));
                }
                if let Some(d) = case_dir {
                    let base = if d.as_os_str().is_empty() { Path::new(".") } else { d };
                    let joined = base.join(p);
                    if !joined.exists() {
                        return Err(Error::Config(format!(
                            "radiation: '{}' does not exist (case directory '{}'). It is the \
                             directory whose constant/radiationProperties the enclosure is \
                             read from (SPEC-LIT 98.7)",
                            joined.display(),
                            base.display()
                        )));
                    }
                }
                let dir = resolve_case_path("radiation", case_dir, p)?;
                let crate::radiation::RadiationConfig::S2s(cfg) =
                    crate::radiation::RadiationConfig::from_case(&dir)?;
                Some((p.clone(), cfg))
            }
        };
        let s2s_eps: Option<Scalar> = enclosure.as_ref().map(|(_, c)| c.emissivity);

        // R8: with a manifest, every region it lists must be IN the case -
        // the manifest carries no `material` and no `patches` rule, and a
        // region needs both, which is exactly why the case cannot silently
        // drop one of the layout's regions.
        if let Some(l) = &layout {
            for lr in &l.regions {
                if !index.contains_key(lr.name.as_str()) {
                    return Err(Error::Config(format!(
                        "the layout {} lists region '{}', which the case does \
                         not declare - a region needs a `material` and \
                         `patches`, which the manifest cannot carry (R8)",
                        self.mesh
                            .as_ref()
                            .map(|m| m.regions.as_str())
                            .unwrap_or_default(),
                        lr.name
                    )));
                }
            }
        }

        // ---- interfaces --------------------------------------------------
        let mut interfaces = Vec::new();
        let mut radiating_interfaces: Vec<(usize, Scalar)> = Vec::new();
        for (i, f) in self.interfaces.iter().enumerate() {
            let ra = *index.get(f.region_a.as_str()).ok_or_else(|| {
                Error::Config(format!(
                    "interfaces[{i}]: no region '{}'. The case declares: {}",
                    f.region_a,
                    region_names.join(", ")
                ))
            })?;
            let rb = *index.get(f.region_b.as_str()).ok_or_else(|| {
                Error::Config(format!(
                    "interfaces[{i}]: no region '{}'. The case declares: {}",
                    f.region_b,
                    region_names.join(", ")
                ))
            })?;

            for (r, patch) in [(ra, &f.patch_a), (rb, &f.patch_b)] {
                match claimed[r].get_mut(patch.as_str()) {
                    None => {
                        return Err(Error::Config(format!(
                            "interfaces[{i}]: region '{}' has no patch '{patch}'. It \
                             has: {}",
                            region_names[r],
                            all_patch_names[r].join(", ")
                        )))
                    }
                    Some(slot) if *slot != "unnamed" => {
                        return Err(Error::Config(format!(
                            "interfaces[{i}]: patch '{patch}' of region '{}' is already \
                             claimed by a {slot}. A patch carries ONE condition \
                             (SPEC-LIT 47.6), so an interface face cannot also have a \
                             `patches` rule",
                            region_names[r]
                        )))
                    }
                    Some(slot) => *slot = "interface",
                }
            }

            let r_c = match (&f.rc, &f.thickness_layers, &f.kappa_layers) {
                (Some(_), Some(_), _) | (Some(_), _, Some(_)) => {
                    return Err(Error::Config(format!(
                        "interfaces[{i}]: both `Rc` and `thicknessLayers`/`kappaLayers` \
                         were given. They are two spellings of the same number \
                         (SPEC-LIT S47.11) and this reader will not choose between them"
                    )))
                }
                (Some(v), None, None) => *v as Scalar,
                (None, Some(t), Some(k)) => crate::cht::layered_resistance(
                    &t.iter().map(|v| *v as Scalar).collect::<Vec<Scalar>>(),
                    &k.iter().map(|v| *v as Scalar).collect::<Vec<Scalar>>(),
                )?,
                (None, Some(_), None) | (None, None, Some(_)) => {
                    return Err(Error::Config(format!(
                        "interfaces[{i}]: `thicknessLayers` and `kappaLayers` name the \
                         same layers and must both be given"
                    )))
                }
                (None, None, None) => 0.0,
            };
            if !(r_c >= 0.0) {
                return Err(Error::Config(format!(
                    "interfaces[{i}]: Rc = {r_c} is negative; a contact resistance \
                     cannot create heat"
                )));
            }

            interfaces.push(InterfaceRequest::new(ra, &f.patch_a, rb, &f.patch_b, r_c));

            // SPEC-LIT §98.7 rows 15, 18 and 19: a radiating interface.
            if let Some(e) = f.emissivity {
                let at = format!("interfaces[{i}]/emissivity");
                if enclosure.is_none() {
                    return Err(Error::Config(format!(
                        "{at}: a radiating interface radiates in the enclosure the case's \
                         `radiation` names, and this case names none (SPEC-LIT 98.7)"
                    )));
                }
                if kinds[ra] != RegionKind::Fluid && kinds[rb] != RegionKind::Fluid {
                    return Err(Error::Config(format!(
                        "{at}: neither '{}' nor '{}' is the fluid region, and the enclosure is \
                         the fluid volume - there is no enclosure between two solids \
                         (SPEC-LIT 98.7)",
                        f.region_a, f.region_b
                    )));
                }
                if !(e > 0.0 && e <= 1.0) {
                    return Err(Error::Config(format!(
                        "{at} = {e}: a grey emissivity lies in (0, 1]; leave the entry out on an \
                         interface that does not radiate (SPEC-LIT 98.7)"
                    )));
                }
                radiating_interfaces.push((interfaces.len() - 1, e as Scalar));
            }
        }

        // ---- patch rules -------------------------------------------------
        let mut patch_bcs = Vec::new();
        #[allow(clippy::type_complexity)]
        let mut inlets: Vec<(String, String, Option<crate::Vec3>)> = Vec::new();
        let mut outlets: Vec<(String, String)> = Vec::new();
        for (r, region) in self.regions.iter().enumerate() {
            for rule in &region.patches {
                match claimed[r].get_mut(rule.match_.as_str()) {
                    None => {
                        return Err(Error::Config(format!(
                            "regions/{}/patches: no patch '{}'. The region has: {}",
                            region.name,
                            rule.match_,
                            all_patch_names[r].join(", ")
                        )))
                    }
                    Some(slot) if *slot != "unnamed" => {
                        return Err(Error::Config(format!(
                            "regions/{}/patches: patch '{}' is named twice (the second \
                             time after a {slot}). A patch carries ONE condition",
                            region.name, rule.match_
                        )))
                    }
                    Some(slot) => *slot = "patches rule",
                }
                let path = format!("regions/{}/patches/{}", region.name, rule.match_);
                let is_inlet = rule.kind == "inlet";
                let is_outlet = rule.kind == "outlet";

                // SPEC-LIT §79.2, in both directions. A `U` that no opening
                // reads and an inlet with no `U` are the same defect seen from
                // the two sides, and each is refused by name.
                if rule.u.is_some() && !is_inlet {
                    return Err(Error::Config(format!(
                        "{path}/U: a velocity on a `{}` patch is a setting the solver would ignore \
                         (SPEC-LIT 13.4.1) - only an `inlet` prescribes one. A wall is no-slip and \
                         an outlet's velocity is what the pressure equation computes",
                        rule.kind
                    )));
                }
                let opening_u = if is_inlet {
                    let u = rule.u.ok_or_else(|| {
                        Error::Config(format!(
                            "{path}: an `inlet` needs `U` - the velocity, m/s, uniform over the \
                             patch. SPEC-LIT 79.4's flux-establishment pass is built from its \
                             normal component and there is no default this reader is entitled to \
                             invent"
                        ))
                    })?;
                    let v = crate::Vec3::new(u[0] as Scalar, u[1] as Scalar, u[2] as Scalar);
                    if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
                        return Err(Error::Config(format!("{path}/U is not finite")));
                    }
                    if !(v.mag_sqr() > 0.0) {
                        return Err(Error::Config(format!(
                            "{path}/U is zero. An inlet through which nothing enters is a no-slip \
                             wall spelled at length; say `\"kind\": \"wall\"` and mean it (SPEC-LIT \
                             79.2)"
                        )));
                    }
                    Some(v)
                } else {
                    None
                };

                // SPEC-LIT §79.5 and §79.10: which `T` each patch kind may carry. Every
                // combination not listed is refused by name, because the ones
                // that are missing are the ones that would be read and then
                // mean nothing.
                match (&rule.t, is_inlet, is_outlet) {
                    (ChtScalarBc::Empty, false, false) => {}
                    (ChtScalarBc::Empty, _, _) => {
                        return Err(Error::Config(format!(
                            "{path}: an `empty` patch contributes to no surface integral at all, so \
                             it cannot also be an opening (SPEC-LIT 79.2)"
                        )))
                    }
                    (ChtScalarBc::S2sWall { .. }, i, o) if i || o => {
                        return Err(Error::Config(format!(
                            "{path}/T: `s2sWall` is a WALL of the enclosure (SPEC-LIT 98.7) and \
                             this patch is an `{}`. An `inlet` carries `fixedValue`; an `outlet` \
                             carries `inletOutlet` or `zeroGradient`",
                            rule.kind
                        )))
                    }
                    (bc, i, o) if bc.is_external() && (i || o) => {
                        return Err(Error::Config(format!(
                            "{path}/T: an external heat-loss condition is a WALL condition - \
                             the heat a wall loses to an ambient nobody meshed (SPEC-LIT \
                             98.1) - and this patch is an `{}`. An `inlet` carries \
                             `fixedValue`; an `outlet` carries `inletOutlet` or `zeroGradient`",
                            rule.kind
                        )))
                    }
                    (ChtScalarBc::InletOutlet { .. }, _, true) => {}
                    (ChtScalarBc::InletOutlet { .. }, _, false) => {
                        return Err(Error::Config(format!(
                            "{path}/T: `inletOutlet` switches on the SIGN of the face flux, and the \
                             flux through a wall or an inlet never changes sign - so on anything \
                             but an `outlet` it is `zeroGradient` (or `fixedValue`) wearing another \
                             name, which is the setting the solver ignores that SPEC-LIT 13.4.1 \
                             exists to stop"
                        )))
                    }
                    (ChtScalarBc::FixedValue { .. }, true, _) => {}
                    (_, true, _) => {
                        return Err(Error::Config(format!(
                            "{path}/T: an `inlet` carries `fixedValue` - the temperature of what \
                             enters. Any other condition leaves the entering enthalpy undetermined \
                             (SPEC-LIT 79.5)"
                        )))
                    }
                    (ChtScalarBc::ZeroGradient, _, true) => {}
                    (_, _, true) => {
                        return Err(Error::Config(format!(
                            "{path}/T: an `outlet` carries `inletOutlet` or `zeroGradient`. A held \
                             temperature at an outlet conducts heat back INTO a domain the flow is \
                             leaving, and a prescribed flux there is a wall condition on a face \
                             that is not a wall (SPEC-LIT 79.5)"
                        )))
                    }
                    _ => {}
                }

                // SPEC-LIT §98.7 row 16: the enclosure is the fluid volume.
                if matches!(rule.t, ChtScalarBc::S2sWall { .. }) && kinds[r] != RegionKind::Fluid {
                    return Err(Error::Config(format!(
                        "{path}/T: `s2sWall` on a solid region. The enclosure is the fluid volume \
                         and its walls are the fluid region's; a solid's surface radiates into it \
                         across an interface, with the interface's `emissivity` (SPEC-LIT 98.7)"
                    )));
                }

                if is_inlet {
                    inlets.push((region.name.clone(), rule.match_.clone(), opening_u));
                }
                if is_outlet {
                    outlets.push((region.name.clone(), rule.match_.clone()));
                }

                patch_bcs.push((r, rule.match_.clone(), lower_bc(&rule.t, &path, s2s_eps)?));
            }
        }

        // ---- R8: the manifest's interfaces -------------------------------
        //
        // The case's own `interfaces[]` entries went in first and keep their
        // `Rc`; a manifest interface is added only when no case entry already
        // names the same unordered patch pair, and REFUSED when a case entry
        // names one of its two patches with a different partner. The claim
        // runs after the `patches` rules have claimed theirs, so a patch a
        // rule already named is refused as claimed - the same refusal a case
        // interface meets (R8: the explicit form wins, but a patch cannot
        // have two partners).
        if let Some(l) = &layout {
            let manifest_named =
                self.mesh.as_ref().map(|m| m.regions.as_str()).unwrap_or_default();
            for mi in &l.interfaces {
                let (na, nb) =
                    (&l.manifest.regions[mi.region_a].name, &l.manifest.regions[mi.region_b].name);
                let ra = *index.get(na.as_str()).ok_or_else(|| {
                    Error::Config(format!(
                        "the layout {manifest_named} pairs region '{na}', which \
                         the case does not declare (R8)"
                    ))
                })?;
                let rb = *index.get(nb.as_str()).ok_or_else(|| {
                    Error::Config(format!(
                        "the layout {manifest_named} pairs region '{nb}', which \
                         the case does not declare (R8)"
                    ))
                })?;
                let (pa, pb) = (&mi.patch_a, &mi.patch_b);
                let same_pair = |q: &InterfaceRequest| {
                    (q.region_a == ra && q.patch_a == *pa && q.region_b == rb && q.patch_b == *pb)
                        || (q.region_a == rb && q.patch_a == *pb && q.region_b == ra && q.patch_b == *pa)
                };
                if interfaces.iter().any(same_pair) {
                    continue; // the case's own entry - and its `Rc` - already cover it
                }
                let clash = interfaces.iter().find(|q| {
                    let mine = [(ra, pa.as_str()), (rb, pb.as_str())];
                    let theirs = [
                        (q.region_a, q.patch_a.as_str()),
                        (q.region_b, q.patch_b.as_str()),
                    ];
                    mine.iter().any(|m| theirs.iter().any(|t| t.0 == m.0 && t.1 == m.1))
                        && !same_pair(q)
                });
                if let Some(q) = clash {
                    return Err(Error::Config(format!(
                        "interfaces: the case's pair ('{}' of '{}' <-> '{}' of \
                         '{}') collides with the manifest {manifest_named}'s \
                         pair ('{}' of '{}' <-> '{}' of '{}') - a patch cannot \
                         have two partners (R8: the explicit form wins, and \
                         this case entry names the manifest's patch, with a \
                         different partner)",
                        q.patch_a, region_names[q.region_a],
                        q.patch_b, region_names[q.region_b],
                        pa, na, pb, nb,
                    )));
                }
                for (ri, patch) in [(ra, pa.as_str()), (rb, pb.as_str())] {
                    match claimed[ri].get_mut(patch) {
                        None => {
                            return Err(Error::Config(format!(
                                "the manifest's interface: region '{}' has no patch \
                                 '{patch}'. It has: {}",
                                region_names[ri],
                                all_patch_names[ri].join(", ")
                            )));
                        }
                        Some(slot) if *slot != "unnamed" => {
                            return Err(Error::Config(format!(
                                "the manifest's interface: patch '{patch}' of region \
                                 '{}' is already claimed by a {slot}. A patch carries \
                                 ONE condition (SPEC-LIT 47.6), so an interface face \
                                 cannot also have a `patches` rule",
                                region_names[ri]
                            )));
                        }
                        Some(slot) => *slot = "interface",
                    }
                }
                // r_c = 0: perfect contact (SPEC-LIT 47.2) - the manifest
                // carries no resistance, and `Rc` is the case's own spelling.
                interfaces.push(InterfaceRequest::new(ra, pa, rb, pb, 0.0));
            }
        }

        // Every patch, named exactly once. An unnamed patch is an error and
        // not a default - see the module doc.
        let mut unnamed = Vec::new();
        for (r, region) in self.regions.iter().enumerate() {
            for (name, by) in &claimed[r] {
                if *by == "unnamed" {
                    unnamed.push(format!("{}:{name}", region.name));
                }
            }
        }
        if !unnamed.is_empty() {
            return Err(Error::Config(format!(
                "these patches carry no condition: {}. Every patch must be named \
                 exactly once, by a `patches` rule or by an `interfaces` entry - a \
                 silent adiabatic default is how a case comes to say something the \
                 solver ignores (SPEC-LIT 13.4)",
                unnamed.join(", ")
            )));
        }

        // ---- SPEC-LIT §79.2's openings -----------------------------------
        //
        // Exactly one of each, or neither. Two inlets would need a pressure
        // level each to decide how the inflow splits, and SPEC-LIT §79.4's
        // flux-establishment pass carries the single Dirichlet reference the
        // outlet supplies - so rather than pick a split silently, the pair is
        // required to be a pair.
        let openings = match (inlets.len(), outlets.len()) {
            (0, 0) => None,
            (1, 1) => {
                let (_, inlet_patch, u) = inlets.remove(0);
                let (_, outlet_patch) = outlets.remove(0);
                if inlet_patch == outlet_patch {
                    return Err(Error::Config(
                        "regions/patches: the inlet and the outlet are the same patch. A patch \
                         carries ONE condition"
                            .to_string(),
                    ));
                }
                Some(Openings {
                    inlet_patch,
                    inlet_velocity: u.unwrap_or_default(),
                    outlet_patch,
                })
            }
            (n_in, n_out) => {
                return Err(Error::Config(format!(
                    "regions/patches: {n_in} inlet(s) and {n_out} outlet(s). SPEC-LIT 79.2 takes \
                     exactly one of each, or neither (the closed cavity of SPEC-LIT 60.2). An inlet \
                     with no outlet drives mass into a domain with no path out of it; a second \
                     opening needs a pressure level of its own to decide how the flow splits, and \
                     SPEC-LIT 79.4's flux-establishment solve carries exactly one Dirichlet \
                     reference"
                )));
            }
        };
        if openings.is_some() && !has_fluid {
            return Err(Error::Config(
                "regions/patches: an opening was named but no region has `\"kind\": \"fluid\"`"
                    .to_string(),
            ));
        }

        // ---- the fluid-only blocks, and SPEC-LIT 60.3's refusals ---------
        //
        // Each of these is a setting the case could write and the solver would
        // ignore, which is the 13.4.1 defect six instances of have been found
        // in this project. Refused in BOTH directions: present without a fluid
        // region, and absent with one.
        //
        // SPEC-LIT §79.6 loosened exactly one row of this: `buoyancy` is
        // required by a CLOSED cavity, which has no other thing to drive it,
        // and OPTIONAL once the case names an inlet, because forced convection
        // is driven by the inlet and Qu & Mudawar's own assumption (6) is that
        // buoyancy is negligible. Absent, the fluid has CONSTANT density -
        // their assumption (4) - and no body force.
        let forced = openings.is_some();
        for (what, present) in [
            ("numerics/flow", self.numerics.flow.is_some()),
            ("run/iterations", self.run.iterations.is_some()),
        ] {
            if present && !has_fluid {
                return Err(Error::Config(format!(
                    "{what} was given but no region has `\"kind\": \"fluid\"`. \
                     Nothing in a stack of conducting solids reads it, and a \
                     setting the solver ignores is exactly what SPEC-LIT 13.4.1 \
                     exists to stop - delete it, or make a region fluid"
                )));
            }
            if !present && has_fluid {
                return Err(Error::Config(format!(
                    "a fluid region needs `{what}`. SPEC-LIT 60.2: a closed \
                     cavity is driven by SPEC-LIT 9's body force and solved by \
                     an outer SIMPLE loop, and neither has a default this \
                     reader is entitled to invent"
                )));
            }
        }

        if self.buoyancy.is_some() && !has_fluid {
            return Err(Error::Config(
                "buoyancy was given but no region has `\"kind\": \"fluid\"`. Nothing in a stack of \
                 conducting solids reads it, and a setting the solver ignores is exactly what \
                 SPEC-LIT 13.4.1 exists to stop - delete it, or make a region fluid"
                    .to_string(),
            ));
        }
        if self.buoyancy.is_none() && has_fluid && !forced {
            return Err(Error::Config(
                "a CLOSED fluid cavity needs `buoyancy`. SPEC-LIT 60.2: every non-`empty` patch of \
                 it is a no-slip wall, so SPEC-LIT 9's body force is the only thing that can drive \
                 any flow at all and there is no default this reader is entitled to invent. A case \
                 that meant conduction should say `kind: solid`; a case that meant FORCED \
                 convection should name an `inlet` and an `outlet` (SPEC-LIT 79.2), and may then \
                 omit `buoyancy` - which makes the fluid's density constant at `fluid.rho`"
                    .to_string(),
            ));
        }

        let buoyancy = match &self.buoyancy {
            Some(b) => {
                let b = Buoyancy {
                    g: crate::Vec3::new(b.g[0] as Scalar, b.g[1] as Scalar, b.g[2] as Scalar),
                    t_ref: b.t_ref as Scalar,
                    // SPEC-LIT 121.7: the same lowering table every other
                    // format goes through; an absent model is the density
                    // ratio, as every case written before it was.
                    form: BuoyancyForm::lower(
                        "buoyancy.model",
                        b.model.map(BuoyancyModel::name).unwrap_or("densityRatio"),
                        "buoyancy.beta",
                        b.beta,
                    )?,
                };
                b.validate()?;
                Some(b)
            }
            None => None,
        };

        let flow = match (&self.numerics.flow, self.run.iterations) {
            (Some(f), Some(n)) => {
                let c = FlowControls {
                    iterations: n as usize,
                    residual: f.residual as Scalar,
                    relax_u: f.relax_u as Scalar,
                    relax_p: f.relax_p as Scalar,
                    relax_t: f.relax_t as Scalar,
                    div_u: lower_div("numerics/flow/divSchemeU", &f.div_scheme_u)?,
                    div_t: crate::io::schemes::DivEntry {
                        scheme: lower_div("numerics/flow/divSchemeT", &f.div_scheme_t)?,
                        bounded: true,
                    },
                    u_solver: SolverControls {
                        solver: LinearSolverKind::PBiCGStab,
                        precon: Preconditioner::Dilu,
                        tolerance: f.u_tolerance as Scalar,
                        rel_tol: 0.01,
                        max_iter: f.u_max_iter as Label,
                        check_interval: 10,
                        ..SolverControls::default()
                    },
                    p_solver: SolverControls {
                        solver: LinearSolverKind::PCG,
                        precon: Preconditioner::Dic,
                        tolerance: f.p_tolerance as Scalar,
                        rel_tol: 0.001,
                        max_iter: f.p_max_iter as Label,
                        check_interval: 10,
                        ..SolverControls::default()
                    },
                    n_non_orth_correctors: self.numerics.n_non_orthogonal_correctors as usize,
                    simplec: f.simplec,
                };
                c.validate()?;
                Some(c)
            }
            _ => None,
        };

        // ---- run and numerics --------------------------------------------
        let (end_time, delta_t) = if self.run.steady {
            if self.run.end_time.is_some() || self.run.delta_t.is_some() {
                return Err(Error::Config(
                    "run: `steady` was set and so was `endTime`/`deltaT`. A steady \
                     solve has no time to end at (SPEC-LIT 46.1's quasi-steady \
                     solid); say one or the other"
                        .to_string(),
                ));
            }
            (0.0, 0.0)
        } else {
            let end = self.run.end_time.ok_or_else(|| {
                Error::Config("run: a transient case needs `endTime`".to_string())
            })?;
            let dt = self.run.delta_t.ok_or_else(|| {
                Error::Config("run: a transient case needs `deltaT`".to_string())
            })?;
            if !(dt > 0.0) || !(end > 0.0) {
                return Err(Error::Config(format!(
                    "run: endTime = {end} and deltaT = {dt} must both be positive"
                )));
            }
            (end as Scalar, dt as Scalar)
        };
        if has_fluid && !self.run.steady {
            return Err(Error::Config(
                "run: a case with a fluid region must be `steady`. SPEC-LIT \
                 59.6: the (rho c) ratio across a fluid/solid interface is \
                 O(1e3) and nothing in this tree gates the time accuracy of a \
                 conjugate FLUID transient - SPEC-LIT 47.12's Gate 3 gates the \
                 solid/solid one and stops there. It is refused rather than run \
                 and believed"
                    .to_string(),
            ));
        }

        let solver = SolverControls {
            solver: lower_solver(&self.numerics.solver)?,
            precon: lower_precon(&self.numerics.preconditioner)?,
            tolerance: self.numerics.tolerance as Scalar,
            rel_tol: 0.0,
            max_iter: self.numerics.max_iter as Label,
            ..SolverControls::default()
        };

        // ---- SPEC-LIT §96.3 rows 14-16, 18-19: the run mode --------------
        let stress = match self.run.mode.as_str() {
            "thermal" => false,
            "stress" => true,
            other => {
                crate::io::contract::unsupported(
                    "run/mode",
                    other,
                    &["thermal", "stress"],
                    "NOTHING - the mode is which physics runs, not a spelling, \
                     and this is refused under -permissive too",
                    (),
                )?;
                return Err(Error::Config(format!(
                    "run/mode: \"{other}\" is neither `thermal` nor `stress`, \
                     and cannot be substituted even under -permissive - there \
                     is no third mode to run instead"
                )));
            }
        };
        if stress && mechanics.iter().all(|m| m.is_none()) {
            return Err(Error::Config(
                "run/mode: \"stress\" names SPEC-LIT §95's displacement solve, \
                 but no region carries a `mechanics` block - nothing would read \
                 it. Add `mechanics` to a solid region, or drop the mode (the \
                 default `thermal` is what this format has always solved)"
                    .to_string(),
            ));
        }
        if !stress {
            for r in &self.regions {
                if r.mechanics.is_some() {
                    return Err(Error::Config(format!(
                        "regions/{}/mechanics: a `mechanics` block needs \
                         `run.mode` \"stress\" - with the default \"thermal\" \
                         nothing would read it, which is the setting the solver \
                         ignores that SPEC-LIT 13.4.1 exists to stop",
                        r.name
                    )));
                }
            }
        }
        if stress && has_fluid {
            return Err(Error::Config(
                "run/mode: \"stress\" on a case with a fluid region - the fluid \
                 side of a thermo-elastic run is docs/10's address 106 (WF-B), \
                 not this format's. Drop the mode, or the fluid region"
                    .to_string(),
            ));
        }
        if stress && !self.run.steady {
            return Err(Error::Config(
                "run/mode: \"stress\" on a transient case - the SPEC-LIT 93 \
                 verdict is a steady residual, and time in a stress run is \
                 docs/10's address 103. Set run.steady to true"
                    .to_string(),
            ));
        }
        if self.output.is_some() && has_fluid {
            return Err(Error::Config(
                "output: a case with a fluid region cannot carry an `output` \
                 block yet - the flow path's VTU is a follow-up, not in this \
                 unit. Delete the block, or make every region solid"
                    .to_string(),
            ));
        }

        if let Some(key) = self.output.as_ref().and_then(|o| o.monitor_key()) {
            return Err(Error::Refused(format!(
                "output.{key}: ofgpu-cht has no monitor and would ignore it; ofgpu-lowmach, ofgpu-buoyant, \
                 ofgpu-vof and ofgpu-compressible run it (SPEC-LIT §166.1)"
            )));
        }

        // ---- the output block, resolved last (SPEC-LIT §96.3 row 17) -----
        let output = match &self.output {
            Some(o) => {
                let mut plan = OutputPlan::from_json(o)?;
                // SPEC-LIT 117.3 / 117.12 (VIO-05b): a multi-region mesh is
                // not one lattice, so `output.visualisation` writes one
                // `.vdb`/`.nvdb` per region - the region's cells on a
                // uniform Cartesian region, else the lattice laid on that
                // region alone (117.3's default box is the region's). Only a
                // region on which no lattice can be laid is refused, by name.
                if let Some(v) = &plan.vis {
                    // SPEC-LIT 117.9's D6 (VIO-09): the Isaac scene is ONE
                    // stage over ONE lattice, and a multi-region case
                    // writes one volume file PER REGION.
                    if v.isaac.is_some() {
                        return Err(Error::Config(
                            "output.visualisation.isaac: the Isaac scene is one stage over one \
                             region's volume, and ofgpu-cht writes one .vdb per region - an \
                             isaac block is not built for a multi-region case. Drop the isaac \
                             block (SPEC-LIT 117.9)"
                                .to_string(),
                        ));
                    }
                    if let Some(f) = v.formats.iter().find(|f| !matches!(f, OutputFormat::Vdb | OutputFormat::Nvdb)) {
                        return Err(Error::Config(format!(
                            "output/visualisation/format: ofgpu-cht writes `vdb` and `nvdb`, \
                             one file per region; a `{}` scene (output.visualisation.usdScene) \
                             is not built for a multi-region case. Drop usdScene; the region \
                             VTU is output.exact's",
                            f.name()
                        )));
                    }
                    let mut menu = vec!["T"];
                    if stress {
                        menu.extend(["u", "sigma", "vonMises", "sigmaPrincipal", "magU"]);
                    }
                    plan.check_fields(&menu)?;
                }
                let no_lattice = plan.vis.as_ref().and_then(|v| {
                    (0..meshes.len()).find_map(|r| {
                        crate::pressure::cartesian::detect(&meshes[r]).err()?;
                        v.lattice_refusal(&raws[r], &meshes[r])
                            .map(|why| format!("region '{}': {why}", region_names[r]))
                    })
                });
                plan.refuse_visualisation_without_a_lattice(no_lattice.as_deref())?;
                plan.refuse_restart("ofgpu-cht", "run the case again")?;
                let foam = plan
                    .exact
                    .as_ref()
                    .is_some_and(|e| e.formats.contains(&OutputFormat::Foam));
                if foam {
                    return Err(Error::Config(
                        "output/exact/format: one polyMesh per region is \
                         docs/10's address 97 layout, S11 - this run writes \
                         `vtu` only. Say \"format\": \"vtu\""
                            .to_string(),
                    ));
                }
                let positive: Vec<&str> = [
                    ("output/exact/interval", plan.exact.as_ref().map_or(0.0, |e| e.interval)),
                    ("output/visualisation/interval", plan.vis.as_ref().map_or(0.0, |v| v.interval)),
                ]
                .into_iter()
                .filter(|(_, i)| *i > 0.0)
                .map(|(k, _)| k)
                .collect();
                if !positive.is_empty() {
                    if self.run.steady {
                        plan.refuse_interval_when_steady(
                            "ofgpu-cht",
                            "set run.steady to false and give endTime/deltaT; \
                             the thermal transient then writes its final state \
                             only, because ofgpu-cht's run_case returns one \
                             state (SPEC-LIT 47.14)",
                        )?;
                    } else {
                        return Err(Error::Config(format!(
                            "{}: a positive interval names a \
                             schedule this run has no clock for - ofgpu-cht's \
                             run_case returns one state, the final one. Drop the \
                             interval (SPEC-LIT 44.4)",
                            positive.join(", ")
                        )));
                    }
                }
                Some(plan)
            }
            None => None,
        };

        // SPEC-LIT §98.7 row 14: an enclosure nothing radiates in.
        let radiation = match enclosure {
            None => None,
            Some((dir, config)) => {
                let walls = patch_bcs
                    .iter()
                    .filter(|(_, _, bc)| matches!(bc, LoweredBc::S2sWall { .. }))
                    .count();
                if walls == 0 && radiating_interfaces.is_empty() {
                    return Err(Error::Config(format!(
                        "radiation = '{dir}': the enclosure names nothing that radiates - no \
                         `s2sWall` patch and no interface `emissivity`. An enclosure nothing \
                         radiates in is a setting the solver would ignore (SPEC-LIT 13.4.1; \
                         SPEC-LIT 98.7)"
                    )));
                }
                Some(LoweredRadiation { dir, config, interfaces: radiating_interfaces })
            }
        };

        let radiates = patch_bcs
            .iter()
            .any(|(_, _, bc)| matches!(bc, LoweredBc::External(l) if l.radiates()));
        let curved = conduction_curves.iter().any(Option::is_some);
        // SPEC-LIT §100.12: a source curve in T makes a conduction step nonlinear.
        let source_curve = volumetric.iter().any(|s| matches!(s.law, SourceLaw::Temperature(_)));
        let outer =
            lower_outer(self.numerics.outer.as_ref(), has_fluid, curved || radiates || source_curve)?;

        Ok(LoweredChtCase {
            name: self.name.clone(),
            region_names,
            kinds,
            meshes,
            raw: raws,
            mechanics,
            stress,
            output,
            materials,
            conduction_curves,
            fluids,
            buoyancy,
            flow,
            openings,
            sources,
            volumetric,
            viscosity,
            viscous_dissipation,
            notes,
            interfaces,
            patch_bcs,
            radiation,
            initial_t: self.initial.t as Scalar,
            region_initial_t,
            reactions,
            steady: self.run.steady,
            end_time,
            delta_t,
            solver,
            n_non_orthogonal_correctors: self.numerics.n_non_orthogonal_correctors as usize,
            outer,
            tolerances: PairingTolerances::default(),
        })
    }
}

/// SPEC-LIT §96.2: one region's `mechanics` block, lowered against the mesh
/// `build_region_mesh` just built - every patch name resolved, every zone's
/// cells found, and §96.3's rows 1-13 raised here.
fn lower_mechanics(
    i: usize,
    r: &ChtRegion,
    mesh: &HostMesh,
    empties: &[&str],
    patch_names: &[String],
) -> Result<Option<LoweredMechanics>> {
    let Some(mech) = &r.mechanics else {
        return Ok(None);
    };
    let path = format!("regions/{}/mechanics", r.name);

    // Row 8: a fluid region has no displacement to solve.
    if r.kind != "solid" {
        return Err(Error::Config(format!(
            "{path}: region '{}' is \"fluid\" - a fluid carries `fluid`, not \
             `material`, and has no §95 displacement to solve. `mechanics` \
             belongs on a solid region",
            r.name
        )));
    }

    // Row 9: exactly one spelling of the material.
    if mech.material.is_some() && mech.materials.is_some() {
        return Err(Error::Config(format!(
            "{path}: EXACTLY ONE of `material` and `materials` must be given - \
             both were. They are two spellings of one answer and this reader \
             will not choose between them (SPEC-LIT 96.3 row 9)"
        )));
    }
    if mech.material.is_none() && mech.materials.as_ref().map_or(true, Vec::is_empty)
    {
        return Err(Error::Config(format!(
            "{path}: neither `material` nor `materials` was given - an empty \
             `materials` list is neither (SPEC-LIT 96.3 row 9). Name one \
             `material`, or the zones of a bonded solid"
        )));
    }

    // The zones, validated under their own paths (§96.3 rows 1-5). A single
    // `material` is one zone named after the region.
    let mut zones = Vec::new();
    if let Some(m) = &mech.material {
        let (material, t_ref, curves) = lower_elastic(m, &format!("{path}/material"))?;
        zones.push(LoweredElasticZone {
            name: r.name.clone(),
            material,
            t_ref,
            curves,
        });
    } else if let Some(list) = &mech.materials {
        for z in list {
            let (material, t_ref, curves) =
                lower_elastic(&z.material, &format!("{path}/materials/{}", z.name))?;
            zones.push(LoweredElasticZone {
                name: z.name.clone(),
                material,
                t_ref,
                curves,
            });
        }
    }

    // The zone of every cell: the closed box test on the CENTROID, exactly
    // as §96.1 states it. A single material tiles by construction.
    let zone_of_cell = if mech.material.is_some() {
        vec![0usize; mesh.n_cells]
    } else {
        let list: &[ChtElasticZone] = mech.materials.as_deref().unwrap_or(&[]);
        let mut of = vec![usize::MAX; mesh.n_cells];
        for (zi, z) in list.iter().enumerate() {
            for (ci, ctr) in mesh.c.iter().enumerate() {
                let ctrs = [ctr.x, ctr.y, ctr.z];
                let in_box = (0..3).all(|a| {
                    z.bounds.min[a] as Scalar <= ctrs[a] && ctrs[a] <= z.bounds.max[a] as Scalar
                });
                if in_box {
                    if of[ci] != usize::MAX {
                        return Err(Error::Config(format!(
                            "{path}/materials: zones '{}' and '{}' both claim the \
                             cell at ({:.6}, {:.6}, {:.6}) m - a cell is in \
                             exactly one zone (SPEC-LIT 96.3 row 11)",
                            list[of[ci]].name,
                            z.name,
                            ctr.x,
                            ctr.y,
                            ctr.z
                        )));
                    }
                    of[ci] = zi;
                }
            }
        }
        let uncovered: Vec<usize> =
            (0..mesh.n_cells).filter(|ci| of[*ci] == usize::MAX).collect();
        if let Some(first) = uncovered.first() {
            let ctr = &mesh.c[*first];
            return Err(Error::Config(format!(
                "{path}/materials: {} cells are in no zone - the first is the \
                 cell whose centroid is ({:.6}, {:.6}, {:.6}) m. The zones' \
                 bounds must tile the region, closed boxes on the cell \
                 centroids (SPEC-LIT 96.3 row 10)",
                uncovered.len(),
                ctr.x,
                ctr.y,
                ctr.z
            )));
        }
        of
    };

    // Row 13: the bond treatment, only where there is a bond face.
    let bond = match &mech.bond {
        None => BondTreatment::Series,
        Some(word) => {
            if zones.len() < 2 {
                return Err(Error::Config(format!(
                    "{path}/bond: \"{word}\" was given but the region names one \
                     `material` - one material has no bond face. `bond` is only \
                     legal with `materials` (SPEC-LIT 96.3 row 13)"
                )));
            }
            match word.as_str() {
                "series" => BondTreatment::Series,
                "linear" => BondTreatment::Linear,
                other => {
                    crate::io::contract::unsupported(
                        &format!("{path}/bond"),
                        other,
                        &["series", "linear"],
                        "NOTHING - how two zones share a face is physics, not a \
                         spelling, and this is refused under -permissive too",
                        (),
                    )?;
                    return Err(Error::Config(format!(
                        "{path}/bond: \"{other}\" is neither `series` nor \
                         `linear`, and cannot be substituted even under \
                         -permissive"
                    )));
                }
            }
        }
    };

    // Row 12: every non-empty patch, exactly once - the module doc's rule
    // carried over to the displacement statement. The names are the BUILT
    // mesh's (§97.2): for an imported region they are the boundary file's.
    let mut named: Vec<&str> = Vec::new();
    let mut patch_bcs = Vec::new();
    for rule in &mech.patches {
        let name = rule.match_.as_str();
        let slot = patch_names.iter().position(|n| n == name).ok_or_else(|| {
            Error::Config(format!(
                "{path}/patches: no patch '{name}'. The region has: {}",
                patch_names.join(", ")
            ))
        })?;
        if empties.contains(&name) {
            return Err(Error::Config(format!(
                "{path}/patches: patch '{name}' is `empty` - it contributes to \
                 no surface integral at all and carries no mechanical condition. \
                 Name only the region's non-empty patches"
            )));
        }
        if named.contains(&name) {
            return Err(Error::Config(format!(
                "{path}/patches: patch '{name}' is named twice. A patch carries \
                 ONE condition"
            )));
        }
        named.push(name);
        let bc = match &rule.u {
            ChtMechanicalBc::FixedDisplacement { value } => LoweredMechanicalBc::Fixed([
                value[0].map(|v| v as Scalar),
                value[1].map(|v| v as Scalar),
                value[2].map(|v| v as Scalar),
            ]),
            ChtMechanicalBc::Traction { value } => LoweredMechanicalBc::Traction(Vec3::new(
                value[0] as Scalar,
                value[1] as Scalar,
                value[2] as Scalar,
            )),
            // The axis is the slot in `-x +x -y +y -z +z`, divided by two.
            ChtMechanicalBc::Symmetry => LoweredMechanicalBc::Symmetry { axis: slot / 2 },
            ChtMechanicalBc::Free => LoweredMechanicalBc::Free,
        };
        patch_bcs.push((rule.match_.clone(), bc));
    }
    let unnamed: Vec<&str> = patch_names
        .iter()
        .map(|n| n.as_str())
        .filter(|n| !empties.contains(n) && !named.contains(n))
        .collect();
    if !unnamed.is_empty() {
        return Err(Error::Config(format!(
            "{path}/patches: these patches carry no mechanical condition: {}. \
             Every non-empty patch of the region must be named exactly once - \
             the thermal `patches` and `interfaces` blocks do not reach the \
             displacement problem (SPEC-LIT 96.3 row 12)",
            unnamed.join(", ")
        )));
    }

    // Rows 6-7: the two `solver` entries that are not offered, present as
    // fields precisely so these refusals can say why.
    if mech.solver.ddt_scheme.is_some() {
        return Err(crate::solid::refuse(
            NotBuilt::Inertia,
            &format!("{path}/solver/ddtScheme"),
        ));
    }
    if mech.solver.relaxation.is_some() {
        return Err(Error::Config(format!(
            "{path}/solver/relaxation: a static relaxation factor is not \
             offered - the outer loop is Aitken delta-squared on the increment \
             and its first omega is 1 (SPEC-LIT §95). Delete `relaxation`"
        )));
    }
    // Row 22: the block operator of §109 carries one material per region.
    if mech.solver.coupled && mech.materials.is_some() {
        return Err(Error::Config(format!(
            "{path}/solver/coupled: `coupled: true` with `materials` is not offered - \
             the block-coupled operator of SPEC-LIT §109 carries one material per \
             region, and the bond face of §95.8 written as a 3x3 face block is not \
             built. Use one `material`, or `coupled: false` (SPEC-LIT 96.3 row 22)"
        )));
    }
    // Row 23 and the name check: `outer` names the iteration around the map.
    let outer = match mech.solver.outer.as_str() {
        "anderson" => crate::solid::outer::Relaxation::Anderson(crate::solid::outer::ANDERSON_DEPTH),
        "gmres" if mech.solver.coupled => {
            crate::solid::outer::Relaxation::Gmres(crate::solid::outer::GMRES_RESTART)
        }
        "gmres" => {
            return Err(Error::Config(format!(
                "{path}/solver/outer: \"gmres\" is built for the block-coupled map only - \
                 SPEC-LIT §142.2's GMRES(50) iterates the state of §109.6's block map. Set \
                 `coupled: true`, or `outer: \"anderson\"` (SPEC-LIT 96.3 row 23)"
            )));
        }
        other => {
            return Err(Error::Config(format!(
                "{path}/solver/outer: unknown outer iteration {other:?} - the names are \
                 \"anderson\" (the default, Anderson of depth five, SPEC-LIT §95.3) and \
                 \"gmres\" (GMRES(50) on the block-coupled map, SPEC-LIT §142.2)"
            )));
        }
    };
    let solver = SolidOuterControls {
        tolerance: mech.solver.tolerance as Scalar,
        max_outer: mech.solver.max_outer as usize,
        coupled: mech.solver.coupled,
        outer,
    };

    Ok(Some(LoweredMechanics {
        region: i,
        zones,
        zone_of_cell,
        bond,
        patch_bcs,
        solver,
    }))
}

/// SPEC-LIT §100.7: `numerics.outer`, resolved. Absent, §98.3's criterion
/// and cap; refused where nothing would read it.
fn lower_outer(o: Option<&ChtOuter>, has_fluid: bool, nonlinear: bool) -> Result<OuterControls> {
    let Some(o) = o else {
        return Ok(OuterControls::default());
    };
    if has_fluid {
        return Err(Error::Config(
            "numerics/outer: a case with a fluid region runs the SIMPLE loop, whose \
             outer iterations and stop are numerics.flow's (SPEC-LIT 100.7)"
                .to_string(),
        ));
    }
    if !nonlinear {
        return Err(Error::Config(
            "numerics/outer: nothing in this case is nonlinear - no curve in a solid's \
             kappa or c, no source curve in T and no radiating face - so the conduction \
             problem is solved in one pass and nothing would read the block \
             (SPEC-LIT 100.7). Remove it"
                .to_string(),
        ));
    }
    let d = OuterControls::default();
    let tolerance = match o.tolerance {
        None => d.tolerance,
        Some(t) if t > 0.0 && t < 1.0 => t as Scalar,
        Some(t) => {
            return Err(Error::Config(format!(
                "numerics/outer/tolerance = {t}: (S100.7)'s epsilon is relative and \
                 must lie in (0, 1) (SPEC-LIT 100.7)"
            )))
        }
    };
    let max_outer = match o.max_outer {
        None => d.max_outer,
        Some(0) => {
            return Err(Error::Config(
                "numerics/outer/maxOuter = 0: a step needs at least one pass \
                 (SPEC-LIT 100.7)"
                    .to_string(),
            ))
        }
        Some(n) => n as usize,
    };
    Ok(OuterControls { tolerance, max_outer, stated: true })
}

/// SPEC-LIT §100.11: a region's `source` and `sourceBoxes`, lowered on its
/// own mesh - the region's number, which `sources` carries exactly as
/// before, and one [`LoweredSource`] per curve, table or box.
fn lower_sources(
    r: &ChtRegion,
    region: usize,
    mesh: &HostMesh,
    t0: Scalar,
    steady: bool,
) -> Result<(Scalar, Vec<LoweredSource>)> {
    let base = format!("regions/{}", r.name);
    let mut out = Vec::new();
    let number = match &r.source {
        None => 0.0,
        Some(ChtSource::Number(q)) => *q as Scalar,
        Some(s) => {
            let path = format!("{base}/source");
            let law = lower_law(s, &path, t0, steady)?;
            out.push(LoweredSource { path, region, cells: None, law });
            0.0
        }
    };
    for (i, b) in r.source_boxes.iter().enumerate() {
        let v = |a: [f64; 3]| Vec3::new(a[0] as Scalar, a[1] as Scalar, a[2] as Scalar);
        let sel = CellSelector::Box { min: v(b.bounds.min), max: v(b.bounds.max) };
        let cells = sel.select(mesh);
        if cells.is_empty() {
            return Err(Error::Config(format!(
                "{base}/sourceBoxes/{i}/bounds: the {} holds the centroid of no cell of region \
                 '{}' - a source that heats nothing is a setting the solver would ignore \
                 (SPEC-LIT 13.4.1; SPEC-LIT 100.11)",
                sel.describe(),
                r.name
            )));
        }
        let path = format!("{base}/sourceBoxes/{i}/source");
        let law = lower_law(&b.source, &path, t0, steady)?;
        out.push(LoweredSource { path, region, cells: Some(cells), law });
    }
    Ok((number, out))
}

/// SPEC-LIT §100.11 rows 1-4: one source's law, validated under `path`.
fn lower_law(s: &ChtSource, path: &str, t0: Scalar, steady: bool) -> Result<SourceLaw> {
    match s {
        ChtSource::Number(q) => Ok(SourceLaw::Number(*q as Scalar)),
        ChtSource::Curve(c) => {
            let p = c.lower(path)?;
            if let Some((lo, hi)) = p.range() {
                if !(t0 >= lo && t0 <= hi) {
                    return Err(Error::Config(format!(
                        "{path}: the curve's range [{lo}, {hi}] K does not contain the case's \
                         initial temperature {t0} K (SPEC-LIT 100.11)"
                    )));
                }
            }
            for ts in p.samples() {
                let s_p = p.slope(path, ts)?;
                if s_p > 0.0 {
                    return Err(Error::Config(format!(
                        "{path}: at T = {ts} K the curve rises, S_P = dq/dT = {s_p:e} W/(m^3 K) \
                         > 0; Patankar's split needs S_P <= 0, and a rising source is refused, \
                         not lagged (SPEC-LIT 100.12)"
                    )));
                }
            }
            Ok(SourceLaw::Temperature(p))
        }
        ChtSource::Time(tt) => {
            if steady {
                return Err(Error::Config(format!(
                    "{path}: a table in t on a steady case - there is no time to read it at. The \
                     conduction path's transient reads it at the end of every step; the \
                     conjugate path, a case with a fluid region, is steady only (SPEC-LIT 100.11)"
                )));
            }
            let knots: Vec<(Scalar, Scalar)> =
                tt.time.iter().map(|k| (k[0] as Scalar, k[1] as Scalar)).collect();
            Ok(SourceLaw::Time(TimeTable::new(path, &knots)?))
        }
    }
}

/// SPEC-LIT §100.2: an entry whose consumer is still built from a constant.
/// The number exactly as before, or the curve lowered - so a malformed one
/// is refused for its own reason first - and then refused naming `consumer`.
fn number_only(v: &ChtScalarOrCurve, path: &str, consumer: &str) -> Result<Scalar> {
    match v {
        ChtScalarOrCurve::Number(x) => Ok(*x as Scalar),
        ChtScalarOrCurve::Curve(c) => Err(refused_curve(&c.lower(path)?, path, consumer)),
    }
}

/// §100.2's refusal of a valid curve that its consumer cannot read yet.
fn refused_curve(p: &Property, path: &str, consumer: &str) -> Error {
    Error::Config(format!(
        "{path}: a curve in T ({}) is read and valid, but {consumer} (SPEC-LIT 100.2); \
         write a number",
        p.describe()
    ))
}

/// One elastic material, validated under its JSON path - SPEC-LIT §96.3
/// rows 1-5. [`crate::solid::Material::validate`] refuses `E <= 0`, the `nu`
/// range and the measured 0.45 edge with its own messages; this wraps it
/// with the path and adds what the case format knows that the struct does
/// not: `alpha < 0`, the `TRef` pairing, and `rho`.
/// SPEC-LIT §100.3: a curve for E or alpha is lowered and validated at its samples.
fn lower_elastic(m: &ChtElastic, path: &str) -> Result<(Material, Scalar, ElasticCurves)> {
    if let Some(rho) = m.rho {
        return Err(Error::Config(format!(
            "{path}/rho = {rho}: nothing in SPEC-LIT 95's static solve reads a \
             density - no inertia, no self-weight; the dynamic solid is \
             docs/10's address 106b. Delete it (the thermal `material.rho` is \
             the region's density)"
        )));
    }
    // SPEC-LIT §100.3: a number is the constant it always was; a curve is
    // lowered, and the zone's constants are its values at the LOWER end of
    // its range - a placeholder `crate::solid::case::run_stress` replaces.
    let e_path = format!("{path}/E");
    let alpha_path = format!("{path}/alpha");
    let e = m.e.lower(&e_path)?;
    let alpha = m.alpha.lower(&alpha_path)?;
    let at_lo = |p: &Property, s: &str| p.value(s, p.range().map_or(0.0, |r| r.0));
    let mat = Material {
        e: at_lo(&e, &e_path)?,
        nu: m.nu as Scalar,
        alpha: at_lo(&alpha, &alpha_path)?,
    };
    mat.validate()
        .map_err(|e| Error::Config(format!("{path}: {e}")))?;
    if mat.alpha < 0.0 {
        return Err(Error::Config(format!(
            "{path}/alpha = {:e} is negative - a negative expansion coefficient \
             is a sign error, not a material",
            mat.alpha
        )));
    }
    // §100.3 (§100.5 row 7): every sample of a curve, with the zone's
    // other constants.
    for t in e.samples() {
        let at = Material { e: e.value(&e_path, t)?, ..mat };
        at.validate().map_err(|err| {
            Error::Config(format!("{e_path}: at T = {t} K the curve fails: {err} (SPEC-LIT 100.3)"))
        })?;
    }
    for t in alpha.samples() {
        let a = alpha.value(&alpha_path, t)?;
        if !(a >= 0.0) || !a.is_finite() {
            return Err(Error::Config(format!(
                "{alpha_path}: at T = {t} K the curve gives alpha = {a:e}, which is negative \
                 or not finite - a negative expansion coefficient is a sign error, not a \
                 material (SPEC-LIT 100.3)"
            )));
        }
    }
    let alpha_curve = !alpha.is_constant();
    let t_ref = match m.t_ref {
        Some(t) => {
            if mat.alpha == 0.0 && !alpha_curve {
                return Err(Error::Config(format!(
                    "{path}/TRef = {t} is given with alpha = 0 - a reference \
                     nothing reads, which is the setting the solver ignores \
                     (SPEC-LIT 13.4.1). Delete TRef, or give the alpha it scales"
                )));
            }
            t as Scalar
        }
        None => {
            if alpha_curve {
                return Err(Error::Config(format!(
                    "{path}/TRef: alpha is a curve in T but TRef is not given - the thermal \
                     strain is alpha(T) (T - TRef), alpha the secant coefficient from TRef \
                     (SPEC-LIT 100.3). Give TRef, the stress-free temperature"
                )));
            }
            if mat.alpha > 0.0 {
                return Err(Error::Config(format!(
                    "{path}/TRef: alpha = {} is given but TRef is not - the \
                     thermal strain is alpha (T - TRef); no TRef, no strain. \
                     Give TRef, the stress-free temperature",
                    mat.alpha
                )));
            }
            0.0
        }
    };
    let curves = ElasticCurves {
        e: (!e.is_constant()).then_some(e),
        alpha: alpha_curve.then_some(alpha),
        path: path.to_string(),
    };
    Ok((mat, t_ref, curves))
}

fn lower_bc(bc: &ChtScalarBc, path: &str, s2s_eps: Option<Scalar>) -> Result<LoweredBc> {
    use crate::cht::ambient::ExternalLoss;
    Ok(match bc {
        ChtScalarBc::FixedValue { value } => LoweredBc::FixedValue(*value as Scalar),
        ChtScalarBc::ZeroGradient => LoweredBc::ZeroGradient,
        ChtScalarBc::FixedFluxTemperature { q } => LoweredBc::FixedFlux(*q as Scalar),
        ChtScalarBc::InletOutlet { inlet_value } => {
            LoweredBc::InletOutlet(*inlet_value as Scalar)
        }
        // SPEC-LIT §98.7: a wall of the enclosure `radiation` names, at its
        // own emissivity or the dictionary's.
        ChtScalarBc::S2sWall { emissivity, q } => {
            let Some(default) = s2s_eps else {
                return Err(Error::Config(format!(
                    "{path}/T: `s2sWall` radiates in the enclosure the case's `radiation` \
                     names, and this case names none. Add `\"radiation\": \"<dir>\"`, the \
                     directory whose constant/radiationProperties says `radiationModel \
                     viewFactor` (SPEC-LIT 98.7)"
                )));
            };
            let eps = match emissivity {
                Some(e) => lower_emissivity(*e, path)?,
                None => default,
            };
            if !q.is_finite() {
                return Err(Error::Config(format!(
                    "{path}/T/q = {q}: the external flux delivered to the face, W/m^2, has to \
                     be finite (SPEC-LIT 98.7)"
                )));
            }
            LoweredBc::S2sWall { emissivity: eps, q: *q as Scalar }
        }
        // An `empty` patch contributes to no surface integral, so the triple
        // written on it is never read. `run_flow_case` skips those faces by
        // the mesh's own `PatchKind`, which is where the fact lives.
        ChtScalarBc::Empty => LoweredBc::ZeroGradient,
        // SPEC-LIT §98.1: `h = 0` on the word that only radiates and
        // `emissivity = 0` on the one that only convects.
        ChtScalarBc::ExternalConvection { h, t_inf } => LoweredBc::External(ExternalLoss {
            h: lower_film(h, path)?,
            t_inf: lower_absolute(*t_inf, &format!("{path}/T/TInf"), "the ambient temperature")?,
            emissivity: 0.0,
            t_env: 0.0,
        }),
        ChtScalarBc::ExternalRadiation { emissivity, t_env } => LoweredBc::External(ExternalLoss {
            h: 0.0,
            t_inf: 0.0,
            emissivity: lower_emissivity(*emissivity, path)?,
            t_env: lower_absolute(*t_env, &format!("{path}/T/TEnv"), "the surround's temperature")?,
        }),
        ChtScalarBc::ExternalConvectionRadiation { h, t_inf, emissivity, t_env } => {
            LoweredBc::External(ExternalLoss {
                h: lower_film(h, path)?,
                t_inf: lower_absolute(*t_inf, &format!("{path}/T/TInf"), "the ambient temperature")?,
                emissivity: lower_emissivity(*emissivity, path)?,
                t_env: lower_absolute(*t_env, &format!("{path}/T/TEnv"), "the surround's temperature")?,
            })
        }
    })
}

/// SPEC-LIT §98.5 rows 1 and 5-7: `h` as a number, or through (S98.6).
fn lower_film(h: &ChtFilmCoefficient, path: &str) -> Result<Scalar> {
    let at = format!("{path}/T/h");
    match h {
        ChtFilmCoefficient::Value(v) => {
            if !(*v > 0.0) || !v.is_finite() {
                return Err(Error::Config(format!(
                    "{at} = {v}: a film coefficient has to be finite and positive, W/(m^2 K); \
                     h = 0 is `zeroGradient` under another name (SPEC-LIT 98.5)"
                )));
            }
            Ok(*v as Scalar)
        }
        ChtFilmCoefficient::Correlation(c) => {
            if c.correlation != "churchillChu" {
                return Err(Error::Config(format!(
                    "{at}/correlation = \"{}\" is not implemented. Available: churchillChu \
                     (SPEC-LIT 98.4)",
                    c.correlation
                )));
            }
            crate::cht::ambient::churchill_chu_h(
                &at,
                c.ra as Scalar,
                c.pr as Scalar,
                c.kappa as Scalar,
                c.l as Scalar,
            )
        }
    }
}

/// SPEC-LIT §98.5 rows 2 and 4: an absolute temperature, K.
fn lower_absolute(t: f64, at: &str, what: &str) -> Result<Scalar> {
    if !(t > 0.0) || !t.is_finite() {
        return Err(Error::Config(format!(
            "{at} = {t}: {what} is absolute, K, and has to be finite and positive \
             (SPEC-LIT 98.5)"
        )));
    }
    Ok(t as Scalar)
}

/// SPEC-LIT §98.5 row 3.
fn lower_emissivity(e: f64, path: &str) -> Result<Scalar> {
    if !(e > 0.0 && e <= 1.0) {
        return Err(Error::Config(format!(
            "{path}/T/emissivity = {e}: a grey emissivity lies in [0, 1], and 0 radiates \
             nothing - `zeroGradient` under another name - so this condition takes (0, 1] \
             (SPEC-LIT 98.5)"
        )));
    }
    Ok(e as Scalar)
}

/// A `divSchemes` entry, through the same reader every other case uses -
/// SPEC-LIT §11.7, so the menu in the refusal is the crate's one menu.
fn lower_div(setting: &str, text: &str) -> Result<DivScheme> {
    crate::io::schemes::parse_div(setting, text).map(|e| e.scheme)
}

fn lower_solver(name: &str) -> Result<LinearSolverKind> {
    match name {
        "PCG" => Ok(LinearSolverKind::PCG),
        "PBiCGStab" => Ok(LinearSolverKind::PBiCGStab),
        other => crate::io::contract::unsupported(
            "numerics/solver",
            other,
            &["PCG", "PBiCGStab"],
            "PCG - a pure conduction matrix is symmetric, INCLUDING its coupled \
             interface entries (SPEC-LIT 47.2), and `solver::matrix_is_symmetric` \
             now checks both halves (SPEC-LIT 48.3)",
            LinearSolverKind::PCG,
        ),
    }
}

fn lower_precon(name: &str) -> Result<Preconditioner> {
    match name {
        "DIC" => Ok(Preconditioner::Dic),
        "DILU" => Ok(Preconditioner::Dilu),
        "diagonal" => Ok(Preconditioner::Diagonal),
        // `none` used to lower to Jacobi - a silent substitution (SPEC-LIT
        // 13.4). The crate has `Preconditioner::None` and `solver::solve`
        // runs it, so the case gets what it asked for.
        "none" => Ok(Preconditioner::None),
        other => crate::io::contract::unsupported(
            "numerics/preconditioner",
            other,
            &["DIC", "DILU", "diagonal", "none"],
            "DIC, the incomplete Cholesky factorisation (SPEC-LIT 21)",
            Preconditioner::Dic,
        ),
    }
}

/// Build or read one region's mesh - SPEC-LIT §97.1.
///
/// Block: through `blockgen` exactly as before (`raw_mesh` +
/// `build_host_mesh`). PolyMesh: `resolve_mesh_path` ->
/// `read_poly_mesh` (or `read_msh_with_volumes` when the path ends in
/// `.msh`, case-insensitively) -> `check_imported_patches` ->
/// `build_host_mesh`, the SAME constructor a block region reaches, which is
/// what makes Gate 97-A a bit-for-bit statement rather than a tolerance.
///
/// `empties` and `openings` name the patches that are the mesh's patch TYPE
/// rather than a condition written on afterwards (SPEC-LIT §60.2's 2-D front
/// and back, §79.2's inlet and outlet): an `empty` face contributes to no
/// surface integral at all, which is a property of the topology and not a
/// boundary condition. On the block form a solid region's other faces stay
/// plain `patch`, and a **fluid** region's become `wall` - no-slip walls in
/// the momentum sense (§60.2); on the IMPORTED form the mesh's own types
/// stand, and [`check_imported_patches`] refuses the combinations the case
/// and the mesh can disagree on.
fn build_region_mesh(
    r: &ChtRegion,
    kind: RegionKind,
    empties: &[&str],
    openings: &[&str],
    case_dir: Option<&Path>,
) -> Result<(HostMesh, PolyMeshRaw)> {
    // `lower_in` resolved R8's four (mesh, manifest) combinations before
    // calling; this function builds the case's OWN mesh, so `None` - legal
    // only through a manifest entry - is refused with the same message the
    // combination check would have raised.
    let Some(mesh_src) = r.mesh.as_ref() else {
        return Err(Error::Config(format!(
            "regions/{}/mesh: required when the case has no `mesh.regions` \
             manifest - a region the case composes from a layout still needs \
             its own `mesh`, unless the manifest names it (R8)",
            r.name
        )));
    };
    let b = match mesh_src {
        ChtRegionMesh::Block(b) => b,
        ChtRegionMesh::PolyMesh(pr) => {
            let path = resolve_mesh_path(&r.name, case_dir, &pr.poly_mesh)?;
            let is_msh = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("msh"));
            let raw = if is_msh {
                let (raw, n_vol) = crate::io::msh::read_msh_with_volumes(&path)?;
                if n_vol > 1 {
                    return Err(Error::Config(format!(
                        "regions/{}/mesh/polyMesh: '{}' is a `.msh` with {n_vol} \
                         volume entities. A `.msh` with {n_vol} volumes is several \
                         regions in one file, and this reader keeps one region per \
                         mesh - the volume tags are discarded by `io::msh`, so the \
                         faces the volumes share would come out internal with no \
                         interface patch between them. Write the region layout with \
                         `tools/mesh/regions_from_msh.py` and load it through \
                         `ofgpu-regions` (SPEC-LIT 97)",
                        r.name, pr.poly_mesh
                    )));
                }
                raw
            } else {
                read_poly_mesh(&path)?
            };
            check_imported_patches(&r.name, kind, &raw, empties, openings)?;
            let mesh = build_host_mesh(&raw)?;
            return Ok((mesh, raw));
        }
    };
    let bounds = &b.bounds;
    let axis = |i: usize| -> Result<GradedAxis> {
        let (lo, hi) = (bounds.min[i] as Scalar, bounds.max[i] as Scalar);
        if !(hi > lo) {
            return Err(Error::Config(format!(
                "regions/{}/mesh/bounds: axis {i} runs from {lo} to {hi}",
                r.name
            )));
        }
        if b.cells[i] == 0 {
            return Err(Error::Config(format!(
                "regions/{}/mesh/cells: axis {i} has no cells",
                r.name
            )));
        }
        let mut a = GradedAxis {
            lo,
            hi,
            n: b.cells[i] as usize,
            expansion: 1.0,
            two_sided: false,
        };
        let g = b.grading.as_ref().and_then(|g| match i {
            0 => g.x.as_ref(),
            1 => g.y.as_ref(),
            _ => g.z.as_ref(),
        });
        apply_grading(&r.name, i, &mut a, g)?;
        Ok(a)
    };

    let names = b.boundaries.names();
    let base = if r.kind == "fluid" { "wall" } else { "patch" };
    let n_empty = names.iter().filter(|n| empties.contains(n)).count();
    // `empty` faces come in OPPOSITE pairs, and blockgen's own check
    // ("an empty patch is only legal with a single cell in that direction")
    // catches the cell count. What it cannot catch is a case that made one of
    // a pair empty and left the other a wall, which would put a real wall on
    // one side of a one-cell-thick domain and nothing on the other.
    if n_empty != 0 && n_empty != 2 {
        return Err(Error::Config(format!(
            "regions/{}: {n_empty} patch(es) are `empty`. They come in opposite \
             pairs - both faces of the thin direction, or neither",
            r.name
        )));
    }
    if n_empty == 2 {
        let axis_of = |i: usize| i / 2;
        let mut axes: Vec<usize> = (0..6)
            .filter(|i| empties.contains(&names[*i]))
            .map(axis_of)
            .collect();
        axes.dedup();
        if axes.len() != 1 {
            return Err(Error::Config(format!(
                "regions/{}: the two `empty` patches are not the two faces of \
                 one axis. An empty pair is the front and back of a 2-D case",
                r.name
            )));
        }
    }
    let spec = BlockSpec {
        x: axis(0)?,
        y: axis(1)?,
        z: axis(2)?,
        patch_name: std::array::from_fn(|i| names[i].to_string()),
        patch_type: std::array::from_fn(|i| {
            if empties.contains(&names[i]) {
                "empty".to_string()
            } else if openings.contains(&names[i]) {
                // SPEC-LIT §79.2: an opening is `patch`, not `wall`. The
                // distinction is not cosmetic - `PatchKind::Wall` is what a
                // wall function targets, and an outlet is not a wall.
                "patch".to_string()
            } else {
                base.to_string()
            }
        }),
        windows: Vec::new(),
        cyclic: Vec::new(),
    };
    // `build_mesh` is `build_host_mesh(&raw_mesh(b)?)` by definition
    // (blockgen keeps the two in step under that exact identity); handing
    // the raw mesh back alongside costs nothing and is what the per-region
    // VTU writer and `attach_points` consume.
    let raw = blockgen::raw_mesh(&spec)?;
    let mesh = build_host_mesh(&raw)?;
    Ok((mesh, raw))
}

/// §97.2's path refusals, in this order, for ANY path a case names - a
/// region's own `polyMesh` and the `mesh.regions` manifest alike. `setting`
/// is the message prefix the refusals carry. On success the JOINED path is
/// returned - not the canonical one, so the reader's own error messages keep
/// printing the path as the case spelled it against the case directory.
fn resolve_case_path(setting: &str, case_dir: Option<&Path>, p: &str) -> Result<PathBuf> {
    let path = Path::new(p);
    // 1. No directory at all. `lower()` is this shape, and a polyMesh path
    //    is RELATIVE TO THE CASE FILE'S DIRECTORY - there is nothing to
    //    resolve it against.
    let Some(dir) = case_dir else {
        return Err(Error::Config(format!(
            "{setting}: '{p}' is relative to the case file's \
             directory, and this document was lowered without one. Call \
             `ChtCase::lower_in(Some(&case_dir))` - as `ofgpu-cht` does with \
             `case_path.parent()` - to import a polyMesh region"
        )));
    };
    // 0. `Path::new("case.cht.jsonc").parent()` is `Some("")`, which IS the
    //    current directory and says so.
    let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
    // 2. Absolute.
    if path.is_absolute() {
        return Err(Error::Config(format!(
            "{setting}: '{p}' is absolute. The path must be \
             RELATIVE to the case file's directory - a case that only opens from \
             one absolute location is a case that cannot be moved (SPEC-LIT 97.2)"
        )));
    }
    // 3. Missing.
    let joined = dir.join(path);
    if !joined.exists() {
        return Err(Error::Config(format!(
            "{setting}: '{}' does not exist (case directory \
             '{}'). A polyMesh directory, a case root or `constant` holding one, \
             or a single-volume `.msh` file",
            joined.display(),
            dir.display()
        )));
    }
    // 4. Outside.
    let inside = dir
        .canonicalize()
        .ok()
        .map(|root| joined.canonicalize().ok().is_some_and(|p| p.starts_with(root)))
        .unwrap_or(false);
    if !inside {
        return Err(Error::Config(format!(
            "{setting}: '{}' resolves outside the case \
             directory '{}'. A case is self-contained: its regions' meshes live \
             under the directory the case file is in (SPEC-LIT 97.2)",
            joined.display(),
            dir.display()
        )));
    }
    Ok(joined)
}

fn resolve_mesh_path(region: &str, case_dir: Option<&Path>, p: &str) -> Result<PathBuf> {
    resolve_case_path(&format!("regions/{region}/mesh/polyMesh"), case_dir, p)
}

/// §97.2's patch-TYPE refusals on an imported region. The patch list is the
/// mesh's own `boundary` file, and the case must agree with it where the two
/// can disagree: an `empty` is a patch type AND a rule, so it is checked in
/// both directions, and an opening is `patch`, not `wall`.
fn check_imported_patches(
    region: &str,
    kind: RegionKind,
    raw: &PolyMeshRaw,
    empties: &[&str],
    openings: &[&str],
) -> Result<()> {
    for p in &raw.patches {
        if matches!(p.kind, PatchKind::Cyclic | PatchKind::Processor) {
            return Err(Error::Config(format!(
                "regions/{region}/mesh/polyMesh: patch '{}' is of type '{}' - a \
                 periodic or decomposed conducting region is not gated; SPEC-LIT \
                 31's cyclic pair on a concatenated thermal mesh is unexercised",
                p.name, p.type_name
            )));
        }
        let is_empty = matches!(p.kind, PatchKind::Empty);
        if is_empty && !empties.contains(&p.name.as_str()) {
            return Err(Error::Config(format!(
                "regions/{region}: patch '{}' is of type `empty` in the mesh but \
                 carries no `empty` rule in the case. The mesh's patch types are \
                 the mesh's own - write {{ \"match\": \"{}\", \"T\": {{ \"type\": \
                 \"empty\" }} }} (SPEC-LIT 97.2)",
                p.name, p.name
            )));
        }
        if !is_empty && empties.contains(&p.name.as_str()) {
            return Err(Error::Config(format!(
                "regions/{region}: patch '{}' carries an `empty` rule but the mesh's \
                 boundary file types it '{}'. An `empty` patch contributes to no \
                 surface integral at all, and only the mesh can make one",
                p.name, p.type_name
            )));
        }
    }
    if kind == RegionKind::Fluid {
        for name in openings {
            let Some(p) = raw.patches.iter().find(|p| p.name == *name) else {
                continue; // named in the mesh or not, the unnamed-patch rule reports it
            };
            if matches!(p.kind, PatchKind::Wall) {
                return Err(Error::Config(format!(
                    "regions/{region}/mesh/polyMesh: patch '{}' is of type `wall`, \
                     and the case names it an opening. An opening is `patch`, not \
                     `wall` - SPEC-LIT 79.2, the same distinction the block build \
                     writes: `PatchKind::Wall` is what a wall function targets, and \
                     an outlet is not a wall",
                    p.name
                )));
            }
        }
    }
    Ok(())
}

fn apply_grading(
    region: &str,
    axis: usize,
    a: &mut GradedAxis,
    g: Option<&JsonGradingAxis>,
) -> Result<()> {
    let Some(g) = g else { return Ok(()) };
    if !(g.expansion > 0.0) {
        return Err(Error::Config(format!(
            "regions/{region}/mesh/grading: axis {axis} has expansion {}, which is \
             not a cell-size ratio",
            g.expansion
        )));
    }
    a.expansion = g.expansion as Scalar;
    a.two_sided = g.two_sided;
    Ok(())
}

/// The JSON Schema for [`ChtCase`], generated from these same types by
/// `schemars` - the same discipline `crate::io::case_json::emit_schema` runs
/// under: the schema cannot disagree with the reader, because it IS the
/// reader's own types, printed (SPEC-LIT §96.1).
pub fn emit_cht_schema() -> String {
    serde_json::to_string_pretty(&schemars::schema_for!(ChtCase)).unwrap_or_default()
}

#[cfg(test)]
mod tests;
