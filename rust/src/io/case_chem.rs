// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The `species`, `chemistry` and `combustion` case blocks - JSONC and the
//! three dictionaries `constant/thermophysicalProperties`,
//! `constant/chemistryProperties` and `constant/combustionProperties` -
//! lowered onto one [`LoweredChem`] (docs/17 CHR-12a, SPEC-LIT §137.2 and
//! §137.7).
//!
//! Both routes fill the same three `Json*` blocks: the dictionary route turns
//! each dictionary into the JSON object the JSONC route reads and hands it to
//! the same `deny_unknown_fields` deserialiser, so an unknown key is refused
//! by name on both, and [`lower_blocks`] is the one lowering. What needs the
//! mechanism and thermo files themselves (a name outside the thermo set, the
//! set against the mechanism, EDM's global-mechanism rule, and §129's own
//! refusals naming the line) is [`LoweredChem::load`], which reads them.
//!
//! Only `ofgpu-lowmach` runs a chemistry case (CHR-12b, SPEC-LIT §133.11),
//! and only from a JSONC case: every other driver, and every driver on the
//! dictionary route, refuses one by name ([`refuse_chemistry_case`]), the
//! CHR-25 parcels seam's shape.
//!
//! A JSONC `species` block with no `chemistry` and no `combustion` block is
//! the non-reacting mixture route (T20-SPC-01, SPEC-LIT §133.13):
//! [`lower_species_route`] lowers it onto a [`LoweredMixture`] (each member's
//! molar mass through `species.W` or `species.thermo`, each solved member's
//! `D` or `Sc`), which only `ofgpu-lowmach` runs. `species.compositionBuoyancy`
//! (both routes) and `species.cp` (the mixture route) are SPEC-LIT §133.14's;
//! `species.sources`, `species.regions` and a `uniformFixedValue` mass-fraction
//! condition (the mixture route, refused beside chemistry) are §133.15's.
//! `species.transport.model: "mixtureAveraged"` with `lennardJones` for every
//! member (the mixture route; refused beside `D`, `Sc`, `species.cp` and a
//! chemistry block) is SPEC-LIT §133.18's.
//!
//! Written from:
//!   ofgpu SPEC-LIT.md §137.2 - the three tables and their refusals
//!   ofgpu SPEC-LIT.md §137.7 - the as-built rules of this file
//!   ofgpu SPEC-LIT.md §133.13 - the non-reacting mixture route
//!   ofgpu SPEC-LIT.md §133.14 - composition buoyancy and per-member cp
//!   ofgpu SPEC-LIT.md §133.15 - volume sources, initial regions, timed inlets
//!   ofgpu SPEC-LIT.md §133.18 - mixture-averaged diffusion's keys (R37-R44)
//!   ofgpu SPEC-LIT.md §134.1-§134.4 - the closures' keys and the
//!     combinations refused against `MixingRate` (`src/models/coupled.rs`)
//!   ofgpu SPEC-LIT.md §128, §129, §132.8, §133.4, §19 - the thermo set, the
//!     CHEMKIN reader, the reactor's defaults, the Lewis route, `Sc_t`
//!
//! Provenance: ORIGINAL. No external source. No GPL-licensed source was
//! consulted.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::chem::mechanism::Mechanism;
use crate::chem::reactor::ReactorOptions;
use crate::chem::rosenbrock::Method;
use crate::chem::thermo::{ElementTable, ThermoSet, P_ATM};
use crate::chem::transport::LennardJones;
use crate::error::{Error, Result};
use crate::io::case_json::{
    check_fixed_profile_scalar, patch_class, resolve_patch_rule, scalar_fixed_profile_spec,
    JsonPatchRule, LoweredScalarField, PatchPresetKind, TurbulenceKind,
};
use crate::io::dict::FoamDict;
use crate::io::fields::PatchFieldSpec;
use crate::io::regex::Regex;
use crate::models::coupled::MixingRate;
use crate::models::registry::RasModel;
use crate::types::GeomPoint;
use crate::Scalar;

/// The dictionary route's files inside a case directory.
pub const SPECIES_FILE: &str = "constant/thermophysicalProperties";
pub const CHEMISTRY_FILE: &str = "constant/chemistryProperties";
pub const COMBUSTION_FILE: &str = "constant/combustionProperties";
/// The foam-format reaction list, which this reader does not read: the
/// mechanism is a CHEMKIN file (§129), named by `chemistry.mechanism`.
pub const REACTIONS_FILE: &str = "constant/reactions";

const TAG: &str = "(SPEC-LIT §137.2, §137.7)";

// ==========================================================================
//  The JSON blocks
// ==========================================================================

/// The `species` block (SPEC-LIT §137.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct JsonSpecies {
    /// Every species, the inert one included.
    pub names: Vec<String>,
    /// The species closed by `1 - sum` (SPEC-LIT §19). No default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inert: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transport: Option<JsonSpeciesTransport>,
    /// name -> the uniform initial mass fraction of every solved species.
    /// The inert one's is `1 - sum` and is not stated.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub initial: BTreeMap<String, f64>,
    /// Ordered, first-match-wins, as `patches[]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patches: Vec<JsonSpeciesPatch>,
    /// name -> molar mass in kg/mol, for a non-reacting case (SPEC-LIT
    /// §133.13): every member, the inert one included, unless species.thermo
    /// carries it. Refused beside a chemistry block, whose thermo carries
    /// every member's.
    #[serde(rename = "W", default, skip_serializing_if = "BTreeMap::is_empty")]
    pub w: BTreeMap<String, f64>,
    /// A CHEMKIN thermo file, relative to the case, read only for the molar
    /// mass of the members species.W does not state (a non-reacting case,
    /// SPEC-LIT §133.13). Refused beside a chemistry block, which names its
    /// own.
    #[serde(rename = "thermo", default, skip_serializing_if = "Option::is_none")]
    pub thermo: Option<String>,
    /// Whether the body force and the turbulent buoyancy production read the
    /// mixture density through its virtual temperature (SPEC-LIT §133.14):
    /// default true without a chemistry block, false with one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composition_buoyancy: Option<bool>,
    /// name -> constant heat capacity in J/(kg K), every member (the inert one
    /// included) or none, for a non-reacting case (SPEC-LIT §133.14). Refused
    /// beside a chemistry block, whose thermo gives each member's cp(T).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cp: BTreeMap<String, f64>,
    /// Volume sources of a solved member in kg/s over a box of cell centres, for a non-reacting case (SPEC-LIT §133.15).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<JsonSpeciesSource>,
    /// Initial composition boxes, later entries winning, for a non-reacting case (SPEC-LIT §133.15).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<JsonSpeciesRegion>,
}

/// `species.transport`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonSpeciesTransport {
    /// `lewis` (the default) | `mixtureAveraged`. A reacting case reads
    /// `lewis` and refuses `mixtureAveraged` (§133.18). A non-reacting case:
    /// absent means a constant D or Sc per member (§133.13), and
    /// `mixtureAveraged` is the one recognised value (Hirschfelder-Curtiss
    /// with the mass correction, §133.17-§133.18).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// name -> Lewis number; 1 for every species not named.
    #[serde(rename = "Le", default, skip_serializing_if = "BTreeMap::is_empty")]
    pub le: BTreeMap<String, f64>,
    /// The turbulent Schmidt number; SPEC-LIT §19's 0.7 when absent.
    #[serde(rename = "Sct", default, skip_serializing_if = "Option::is_none")]
    pub sct: Option<f64>,
    /// name -> molecular diffusivity in m2/s of a solved member, for a
    /// non-reacting case (SPEC-LIT §133.13). Each solved member states D or
    /// Sc, exactly one; the inert one states neither.
    #[serde(rename = "D", default, skip_serializing_if = "BTreeMap::is_empty")]
    pub d: BTreeMap<String, f64>,
    /// name -> Schmidt number of a solved member, for a non-reacting case:
    /// D = nu/Sc with physics.fluid.nu (SPEC-LIT §133.13).
    #[serde(rename = "Sc", default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sc: BTreeMap<String, f64>,
    /// name -> Lennard-Jones 12-6 constants of EVERY member (inert included), for
    /// `model: "mixtureAveraged"` on a non-reacting case (SPEC-LIT §133.18).
    #[serde(rename = "lennardJones", default, skip_serializing_if = "BTreeMap::is_empty")]
    pub lennard_jones: BTreeMap<String, JsonLennardJones>,
}

/// One member's Lennard-Jones 12-6 constants (SPEC-LIT §133.17, §133.18).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonLennardJones {
    /// Collision diameter, Å (e.g. Svehla 1962, NASA TR R-132, Table I).
    pub sigma: f64,
    /// Well depth over Boltzmann's constant, K.
    #[serde(rename = "epsilonOverK")]
    pub epsilon_over_k: f64,
}

/// One `species.patches[]` rule: the mass-fraction condition of each named
/// species on every boundary patch `match` matches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonSpeciesPatch {
    #[serde(rename = "match")]
    pub pattern: String,
    #[serde(rename = "Y", default)]
    pub y: BTreeMap<String, SpeciesBc>,
}

/// A mass-fraction condition (SPEC-LIT §137.7, §133.15).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "camelCase", deny_unknown_fields)]
pub enum SpeciesBc {
    FixedValue {
        value: f64,
    },
    InletOutlet {
        #[serde(rename = "inletValue")]
        inlet_value: f64,
    },
    ZeroGradient {},
    /// SPEC-LIT §120.1's profile of one face coordinate, exactly as on `T`.
    FixedProfile {
        direction: [f64; 3],
        #[serde(default)]
        origin: f64,
        profile: Vec<[f64; 2]>,
    },
    /// SPEC-LIT §120.1's time-varying value, on the non-reacting route only
    /// (SPEC-LIT §133.15).
    UniformFixedValue {
        #[serde(rename = "uniformValue")]
        uniform_value: JsonFunction1,
    },
}

/// A Function1 of time for a mass fraction (SPEC-LIT §120.1, §133.15).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "camelCase", deny_unknown_fields)]
pub enum JsonFunction1 {
    Constant {
        value: f64,
    },
    /// [[t, v], ...] with t strictly increasing, in seconds.
    Table {
        values: Vec<[f64; 2]>,
        /// Past the table's ends; clamp when absent.
        #[serde(rename = "outOfBounds", default, skip_serializing_if = "Option::is_none")]
        out_of_bounds: Option<JsonOutOfBounds>,
        /// Between two points; linear when absent.
        #[serde(rename = "interpolationScheme", default, skip_serializing_if = "Option::is_none")]
        interpolation_scheme: Option<JsonInterpolation>,
    },
}

/// A table's rule past its ends (SPEC-LIT §120.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum JsonOutOfBounds {
    Clamp,
    Warn,
    Error,
    Repeat,
}

/// A table's rule between two points (SPEC-LIT §120.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum JsonInterpolation {
    Linear,
    Step,
}

/// One `species.sources[]` entry (SPEC-LIT §133.15).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonSpeciesSource {
    /// The solved member the mass is made of.
    pub species: String,
    /// The cell-centre box, absolute coordinates, closed on both ends (as initial.regions, SPEC-LIT 125.8.1).
    #[serde(rename = "box")]
    pub bounds: crate::io::case_json::JsonBounds,
    /// kg/s, finite and positive, spread uniformly per volume over the box's cells.
    #[serde(rename = "massFlow")]
    pub mass_flow: f64,
}

/// One `species.regions[]` entry (SPEC-LIT §133.15).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonSpeciesRegion {
    /// The cell-centre box, absolute coordinates, closed on both ends.
    #[serde(rename = "box")]
    pub bounds: crate::io::case_json::JsonBounds,
    /// name -> mass fraction of a solved member in the box; a solved member not named takes 0, the inert one the remainder.
    #[serde(rename = "Y", default)]
    pub y: BTreeMap<String, f64>,
}

/// The `chemistry` block (SPEC-LIT §137.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct JsonChemistry {
    /// The CHEMKIN mechanism, relative to the case.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mechanism: Option<String>,
    /// The CHEMKIN thermo file, relative to the case.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermo: Option<String>,
    /// A TRAN file. Refused: the Lewis route reads none (§137.2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transport: Option<String>,
    /// `rodas3` (the default) | `ros3`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integrator: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rtol: Option<f64>,
    /// The absolute tolerance of every mass fraction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atol: Option<f64>,
    /// `lie` (the default) | `strang`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub splitting: Option<String>,
}

/// A word the case may write as a string or as a number (`variant 1989`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Word {
    Text(String),
    Number(f64),
}

impl Word {
    fn text(&self) -> String {
        match self {
            Word::Text(s) => s.clone(),
            Word::Number(x) => format!("{x}"),
        }
    }
}

/// The `combustion` block (SPEC-LIT §137.2; the closures are §134).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonCombustion {
    /// `laminar` (the default) | `EDM` | `EDC` | `PaSR` | `FSC` | `TFC`.
    /// `FSC` and `TFC` are the dust model's closures (§154); they lower in
    /// `crate::io::case_dust` and are refused here, as is every one of the
    /// four keys below under any of the four species-closure names.
    #[serde(alias = "combustionModel", default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// EDM's `A` (§134.2). No default.
    #[serde(rename = "A", default, skip_serializing_if = "Option::is_none")]
    pub a: Option<f64>,
    /// EDM's `B`; absent removes the product-limiting argument.
    #[serde(rename = "B", default, skip_serializing_if = "Option::is_none")]
    pub b: Option<f64>,
    /// EDC's `1989` (alias `1996`) | `2005` (§134.3). No default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<Word>,
    #[serde(rename = "CD1", default, skip_serializing_if = "Option::is_none")]
    pub cd1: Option<f64>,
    #[serde(rename = "CD2", default, skip_serializing_if = "Option::is_none")]
    pub cd2: Option<f64>,
    #[serde(rename = "gammaMax", default, skip_serializing_if = "Option::is_none")]
    pub gamma_max: Option<f64>,
    #[serde(rename = "psrSpan", default, skip_serializing_if = "Option::is_none")]
    pub psr_span: Option<f64>,
    /// PaSR's mixing time by name (§134.4). No default.
    #[serde(rename = "tauMix", default, skip_serializing_if = "Option::is_none")]
    pub tau_mix: Option<String>,
    /// PaSR's chemical time by name (§134.4). No default.
    #[serde(rename = "tauChem", default, skip_serializing_if = "Option::is_none")]
    pub tau_chem: Option<String>,
    /// `C_mix` of `tauMix integral`. No default.
    #[serde(rename = "Cmix", default, skip_serializing_if = "Option::is_none")]
    pub c_mix: Option<f64>,
    /// FSC/TFC's Pr_t (§151.5: each case its own - Leeds 0.4, REMBE 0.28).
    /// REQUIRED with `model` FSC or TFC; there is no default.
    #[serde(rename = "PrT", default, skip_serializing_if = "Option::is_none")]
    pub pr_t: Option<f64>,
    /// The extended FSC's t_flacc (§154.7). FSC only - TFC has no clock
    /// (§154.6).
    #[serde(rename = "tFlacc", default, skip_serializing_if = "Option::is_none")]
    pub t_flacc: Option<f64>,
    /// `global` (the default, the papers' clock of (154.2)) or `local` (the
    /// transported flame age of SPEC-LIT §160.5); FSC only - refused with
    /// TFC, which has no clock.
    #[serde(rename = "flameAge", default, skip_serializing_if = "Option::is_none")]
    pub flame_age: Option<String>,
    /// The flame-Courant limit Co_f,max of (155.9); the default is
    /// `ofgpu::dust::courant::CO_F_MAX` = 0.5.
    #[serde(rename = "maxFlameCourant", default, skip_serializing_if = "Option::is_none")]
    pub max_flame_courant: Option<f64>,
    /// The ignition source of (155.4); absent is no ignition source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ignition: Option<JsonIgnition>,
    /// Gate DST-VES's prescribed `U_t` (SPEC-LIT §157.6): the TFC operator
    /// runs at `U_t = S0 (T_u/T_u0)^alpha (p/p0)^beta` instead of the
    /// closures'. TFC only - refused beside `model` FSC and beside any
    /// turbulence model, and lowered in `crate::io::case_dust`.
    #[serde(rename = "prescribedUt", default, skip_serializing_if = "Option::is_none")]
    pub prescribed_ut: Option<JsonPrescribedUt>,
    /// Gate DST-VES's density the propagation reads (SPEC-LIT §157.6):
    /// `"compressed"` (the default, the (155.10) gas) or `"initial"` - the
    /// negative control of INSIGHTS (g). Lowered in `crate::io::case_dust`.
    #[serde(rename = "unburnedDensity", default, skip_serializing_if = "Option::is_none")]
    pub unburned_density: Option<String>,
}

/// `combustion.prescribedUt`, the prescribed burning law of Gate DST-VES
/// (SPEC-LIT §157.6 (i)): `U_t = S0 (T_u(p)/T_u0)^alpha (p/p0)^beta` with
/// `T_u(p)/T_u0 = (p/p0)^((g-1)/g)` - a test input, not a correlation
/// claim. `alpha` and `beta` omitted are 0, the constant law.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonPrescribedUt {
    /// m/s, the burning velocity at the initial state. Required, finite
    /// and above zero.
    #[serde(rename = "S0")]
    pub s0: f64,
    /// The exponent of the unburned-temperature ratio; omitted is 0.
    #[serde(default)]
    pub alpha: f64,
    /// The exponent of the pressure ratio; omitted is 0.
    #[serde(default)]
    pub beta: f64,
}

/// `combustion.ignition`, the source of (155.4) (SPEC-LIT §155.3). `sigmaT`
/// omitted is t0 (§151.7 item 8).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonIgnition {
    /// The ignition point in world coordinates, m. Required.
    pub point: [f64; 3],
    /// sigma_r, m (H20 §3.3's 0.25 mm). Required, finite and above zero.
    #[serde(rename = "sigmaR")]
    pub sigma_r: f64,
    /// W_0, 1/s (H20 §3.3's 1e13). Required, finite and above zero.
    #[serde(rename = "W0")]
    pub w0: f64,
    /// t_0, s - the end of the ramp and the origin of t_fd. Required, finite
    /// and at or above zero.
    #[serde(rename = "t0")]
    pub t0: f64,
    /// sigma_t, s; omitted is t0 (§151.7 item 8).
    #[serde(rename = "sigmaT", default, skip_serializing_if = "Option::is_none")]
    pub sigma_t: Option<f64>,
}

// ==========================================================================
//  The lowered config
// ==========================================================================

/// The species set, lowered.
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredSpecies {
    /// Every species, the inert one included, in the case's order.
    pub names: Vec<String>,
    pub inert: String,
    /// Lewis number per entry of [`Self::names`] (the Lewis route, §133.4).
    pub le: Vec<f64>,
    /// The turbulent Schmidt number.
    pub sct: f64,
    /// One field per SOLVED species, in [`Self::names`] order without the
    /// inert one. Empty on the dictionary route, whose fields are the case's
    /// `0/` files.
    pub fields: Vec<LoweredScalarField>,
    /// species.compositionBuoyancy on the reacting route: false unless stated
    /// true (SPEC-LIT §133.14).
    pub composition_buoyancy: bool,
}

/// `chemistry.splitting`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Splitting {
    Lie,
    Strang,
}

/// The chemistry, lowered. The two paths are as the case wrote them;
/// [`LoweredChem::load`] resolves them against the case's directory.
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredChemistry {
    pub mechanism: PathBuf,
    pub thermo: PathBuf,
    /// The reactor's controls: `integrator`, `rtol` and `atol` (as `atol_y`)
    /// over [`ReactorOptions::default`] (§132.8).
    pub reactor: ReactorOptions,
    pub splitting: Splitting,
}

/// EDC's two variants (§134.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdcVariant {
    V1989,
    V2005,
}

/// PaSR's mixing times (§134.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TauMix {
    Integral,
    Kolmogorov,
    Geometric,
    Strain,
}

/// PaSR's chemical times (§134.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TauChem {
    Sfr,
    Ffr,
    Gfr,
}

/// The combustion closure, lowered (§134). CHR-14 and CHR-15 build the
/// three closures; until then the driver seam refuses every one.
#[derive(Debug, Clone, PartialEq)]
pub enum LoweredCombustion {
    Laminar,
    Edm { a: f64, b: Option<f64> },
    Edc { variant: EdcVariant, cd1: f64, cd2: f64, gamma_max: f64, psr_span: f64 },
    Pasr { tau_mix: TauMix, tau_chem: TauChem, c_mix: Option<f64> },
}

/// Everything [`lower_blocks`] produces.
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredChem {
    pub species: LoweredSpecies,
    pub chemistry: LoweredChemistry,
    pub combustion: LoweredCombustion,
}

/// A solved member's molecular diffusivity as the case stated it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MemberDiffusivity {
    /// `species.transport.D`, m2/s.
    D(f64),
    /// `species.transport.Sc`: `D = nu/Sc`.
    Sc(f64),
    /// `species.transport.model: "mixtureAveraged"`: (133.44)-(133.47), the
    /// per-cell `D_km` of the Lennard-Jones route (SPEC-LIT §133.18).
    MixtureAveraged,
}

impl MemberDiffusivity {
    /// D in m2/s: the stated D, or nu/Sc (one division, `nu / sc`); 0 for
    /// `MixtureAveraged`, whose laminar half the per-cell field replaces
    /// (`Species` then carries `Pr = Scalar::MAX`).
    pub fn d(self, nu: f64) -> f64 {
        match self {
            Self::D(d) => d,
            Self::Sc(sc) => nu / sc,
            Self::MixtureAveraged => 0.0,
        }
    }
}

/// SPEC-LIT §133.13: a non-reacting species case, lowered.
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredMixture {
    /// Every member, the inert one included, in the case's order.
    pub names: Vec<String>,
    pub inert: String,
    /// `species.W` as stated (validated), kg/mol.
    pub w: BTreeMap<String, f64>,
    /// `species.thermo`, relative to the case.
    pub thermo: Option<String>,
    /// One per SOLVED member, in [`Self::names`] order without the inert.
    pub diffusivity: Vec<MemberDiffusivity>,
    /// `transport.Sct`, else §19's default.
    pub sct: f64,
    /// One field per solved member, built exactly as [`LoweredSpecies::fields`].
    pub fields: Vec<LoweredScalarField>,
    /// species.compositionBuoyancy: true unless stated false (SPEC-LIT §133.14).
    pub composition_buoyancy: bool,
    /// species.cp as stated (validated, every member), J/(kg K); empty when not stated.
    pub cp: BTreeMap<String, f64>,
    /// species.sources, validated, in file order (SPEC-LIT §133.15).
    pub sources: Vec<LoweredSpeciesSource>,
    /// species.regions, validated, in file order (SPEC-LIT §133.15).
    pub regions: Vec<LoweredSpeciesRegion>,
    /// Some species patch is a uniformFixedValue `table` (SPEC-LIT §133.15, D7).
    pub timed: bool,
    /// `transport.lennardJones` in [`Self::names`] order, every member; `None`
    /// is the constant D/Sc route (SPEC-LIT §133.18).
    pub mixture_averaged: Option<Vec<(String, LennardJones)>>,
}

/// One `species.sources[]` entry, lowered (SPEC-LIT §133.15).
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredSpeciesSource {
    /// Position in species.sources (names the key in refusals).
    pub entry: usize,
    pub species: String,
    /// In the solved order (names without the inert, case order).
    pub index: usize,
    pub min: [f64; 3],
    pub max: [f64; 3],
    /// kg/s.
    pub mass_flow: f64,
}

/// (133.33) on one mesh: the selected cells, `V_box` and `mdot'''`.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceRates {
    pub cells: Vec<usize>,
    /// m3, `Σ V_c` in f64.
    pub volume: f64,
    /// kg/(m3 s), `mass_flow / volume`.
    pub rate: f64,
}

impl LoweredSpeciesSource {
    /// (133.33): the cells by [`cells_in_box`], `V_box` summed in f64 from
    /// `f64::from(hm.v[c])`, the rate in f64. Refused (key
    /// `species.sources[<entry>].box`, SPEC-LIT §133.15): no cell selected.
    pub fn rates(&self, hm: &crate::mesh::HostMesh) -> Result<SourceRates> {
        let cells = cells_in_box(hm, &self.min, &self.max);
        if cells.is_empty() {
            return Err(refused(
                &format!("species.sources[{}].box", self.entry),
                &format!(
                    "{:?} to {:?} selects no cell centre of this mesh, so the {} kg/s would go \
                     nowhere (SPEC-LIT §133.15)",
                    self.min, self.max, self.mass_flow
                ),
            ));
        }
        let volume: f64 = cells.iter().map(|&c| f64::from(hm.v[c])).sum();
        Ok(SourceRates { rate: self.mass_flow / volume, volume, cells })
    }
}

/// One `species.regions[]` entry, lowered (SPEC-LIT §133.15).
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredSpeciesRegion {
    pub entry: usize,
    pub min: [f64; 3],
    pub max: [f64; 3],
    /// Solved order; an unstated member 0.0.
    pub y: Vec<f64>,
}

/// SPEC-LIT §125.8.1's selection, shared by sources and regions: the cells
/// whose absolute centre `hm.origin + hm.c[c]` (f64) lies in `[min, max]`,
/// closed on both ends, ascending.
pub fn cells_in_box(hm: &crate::mesh::HostMesh, min: &[f64; 3], max: &[f64; 3]) -> Vec<usize> {
    (0..hm.n_cells)
        .filter(|&c| {
            let x = hm.origin + hm.c[c].to_dvec3();
            let xr = [x.x, x.y, x.z];
            (0..3).all(|k| min[k] <= xr[k] && xr[k] <= max[k])
        })
        .collect()
}

/// Every member's W in kg/mol, in the shape `GasMixture::new` takes.
#[derive(Debug, Clone, PartialEq)]
pub struct MemberMasses {
    pub solved: Vec<(String, f64)>,
    pub inert: (String, f64),
}

/// Every member's constant cp in J/(kg K), in [`MemberMasses`]'s shape
/// (SPEC-LIT §133.14).
#[derive(Debug, Clone, PartialEq)]
pub struct MemberCp {
    pub solved: Vec<(String, f64)>,
    pub inert: (String, f64),
}

/// What a JSONC case's three blocks lower to (SPEC-LIT §133.13).
#[derive(Debug, Clone, PartialEq)]
pub enum SpeciesRoute {
    None,
    Reacting(LoweredChem),
    Mixture(LoweredMixture),
}

/// [`MixingRate`]'s four arms, by name: what the case's turbulence model
/// gives a closure (§134.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixingKind {
    None,
    Epsilon,
    Omega,
    Strain,
}

impl MixingKind {
    /// The arm a running model returns.
    pub fn of(rate: &MixingRate<'_>) -> Self {
        match rate {
            MixingRate::Epsilon { .. } => Self::Epsilon,
            MixingRate::Omega { .. } => Self::Omega,
            MixingRate::Strain(_) => Self::Strain,
            MixingRate::None => Self::None,
        }
    }

    /// The arm a case's turbulence selection will give, by the model's name
    /// and [`RasModel::dissipation_field`]. `None` when the name is not a
    /// model this crate builds (the model's own constructor refuses it).
    pub fn of_model(kind: Option<TurbulenceKind>, model: Option<&str>) -> Option<Self> {
        if kind == Some(TurbulenceKind::Les) {
            return Some(Self::Strain);
        }
        let Some(name) = model else { return Some(Self::None) };
        const MODELS: [RasModel; 13] = [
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
        ];
        let m = MODELS.iter().find(|m| m.name() == name)?;
        Some(match m.dissipation_field() {
            Some("epsilon") => Self::Epsilon,
            Some(_) => Self::Omega,
            None => Self::None,
        })
    }
}

// ==========================================================================
//  Refusals
// ==========================================================================

/// The refusal a driver gives a case that states species, chemistry or
/// combustion when it does not run them (SPEC-LIT §137.7, §133.11). `source`
/// names where.
#[must_use]
pub fn refuse_chemistry_case(source: &str) -> Error {
    Error::Refused(format!(
        "{source}: this case states species, chemistry or combustion, which this driver does \
         not run; ofgpu-lowmach runs a JSONC case's species, reacting with a chemistry block \
         (CHR-12b, SPEC-LIT §133.11) or non-reacting without one (T20-SPC-01, SPEC-LIT §133.13), \
         and no driver runs one from a case directory yet, so it is refused rather than run \
         without its species {TAG}"
    ))
}

/// A refusal of `key`: a message that cites its own SPEC-LIT section keeps
/// that one; any other takes [`TAG`] (one tag per message, docs/17 A159).
fn refused(key: &str, msg: &str) -> Error {
    if msg.contains("SPEC-LIT §") {
        Error::Refused(format!("{key}: {msg}"))
    } else {
        Error::Refused(format!("{key}: {msg} {TAG}"))
    }
}

fn keyed(key: &str, e: Error) -> Error {
    match e {
        Error::Refused(m) => Error::Refused(format!("{key}: {m}")),
        Error::Config(m) => Error::Config(format!("{key}: {m}")),
        other => other,
    }
}

/// A finite number above zero, or the refusal naming `key`.
fn positive(key: &str, v: f64) -> Result<f64> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(refused(key, &format!("{v} is not a finite number above zero")))
    }
}

/// A mass fraction: finite and in `[0, 1]`.
fn fraction(key: &str, v: f64) -> Result<f64> {
    if v.is_finite() && (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(refused(key, &format!("{v} is not a mass fraction in [0, 1]")))
    }
}

// ==========================================================================
//  The one lowering
// ==========================================================================

/// The three blocks as a case states them; each `None` when absent.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChemBlocks<'a> {
    pub species: Option<&'a JsonSpecies>,
    pub chemistry: Option<&'a JsonChemistry>,
    pub combustion: Option<&'a JsonCombustion>,
}

/// The one lowering of both routes (SPEC-LIT §137.2, §137.7). `Ok(None)`
/// when the case states none of the three blocks.
///
/// `mixing` is [`MixingKind::of_model`]'s answer for the case's turbulence
/// (`None`: a model name this crate does not build). `compressible` is
/// whether the case states `physics.compressible`. `boundary` is the JSONC
/// route's patch names and `patches[]` rules, from which each solved
/// species' field is built; `None` on the dictionary route, whose fields are
/// the case's `0/` files.
pub fn lower_blocks(
    blocks: ChemBlocks<'_>,
    mixing: Option<MixingKind>,
    compressible: bool,
    boundary: Option<(&[String], &[JsonPatchRule])>,
) -> Result<Option<LoweredChem>> {
    let ChemBlocks { species, chemistry, combustion } = blocks;
    let Some(sp) = species else {
        if chemistry.is_some() {
            return Err(refused("chemistry", "stated without a species block; the mechanism reacts the case's species"));
        }
        if combustion.is_some() {
            return Err(refused("combustion", "stated without a species block; a closure acts on the case's species"));
        }
        return Ok(None);
    };
    if compressible {
        return Err(refused(
            "species",
            "stated with physics.compressible; compressible reacting flow is out of scope \
             (docs/17 section 2), and ofgpu-lowmach carries the reacting case",
        ));
    }
    // SPEC-LIT §133.15 (R24-R26): before any species field is built.
    if chemistry.is_some() {
        refuse_mixture_only_keys(sp)?;
    }
    let species = lower_species(sp, boundary)?;
    let Some(ch) = chemistry else {
        return Err(refused(
            "chemistry",
            "absent; a species block needs chemistry.mechanism and chemistry.thermo",
        ));
    };
    refuse_mixture_keys(sp)?;
    let chemistry = lower_chemistry(ch)?;
    let combustion = match combustion {
        Some(c) => lower_combustion(c, mixing)?,
        None => LoweredCombustion::Laminar,
    };
    Ok(Some(LoweredChem { species, chemistry, combustion }))
}

/// SPEC-LIT §133.13 (R1-R4): the mixture route's keys beside a chemistry
/// block, where they would be read and ignored.
fn refuse_mixture_keys(sp: &JsonSpecies) -> Result<()> {
    if !sp.w.is_empty() {
        return Err(refused(
            "species.W",
            "stated beside a chemistry block; a reacting case takes every member's molar mass \
             from chemistry.thermo (SPEC-LIT §133.11), so this would be read and ignored; W \
             belongs to a non-reacting case (SPEC-LIT §133.13)",
        ));
    }
    if sp.thermo.is_some() {
        return Err(refused(
            "species.thermo",
            "stated beside a chemistry block, which names its own thermo file in \
             chemistry.thermo; species.thermo belongs to a non-reacting case (SPEC-LIT §133.13)",
        ));
    }
    if let Some(t) = &sp.transport {
        for (key, set) in [("species.transport.D", !t.d.is_empty()), ("species.transport.Sc", !t.sc.is_empty())] {
            if set {
                return Err(refused(
                    key,
                    "stated beside a chemistry block; a reacting case's diffusivity is the Lewis \
                     route D = nu/(Pr Le) (SPEC-LIT §133.4, §133.11): state species.transport.Le \
                     instead (SPEC-LIT §133.13)",
                ));
            }
        }
        // R44 (SPEC-LIT §133.18).
        if !t.lennard_jones.is_empty() {
            return Err(refused(
                "species.transport.lennardJones",
                "stated beside a chemistry block; mixture-averaged diffusion is built on the \
                 non-reacting route only, and a reacting case's diffusivity is the Lewis route \
                 (SPEC-LIT §133.4, §133.18)",
            ));
        }
    }
    // R19 (SPEC-LIT §133.14).
    if !sp.cp.is_empty() {
        return Err(refused(
            "species.cp",
            "stated beside a chemistry block; a reacting case's member cp is the NASA polynomial \
             of chemistry.thermo at the cell's T (SPEC-LIT §133.9), so this would be read and \
             ignored; species.cp belongs to a non-reacting case (SPEC-LIT §133.14)",
        ));
    }
    Ok(())
}

/// SPEC-LIT §133.14 (R20-R23): `species.cp` on the mixture route - every
/// member or none, each a finite number in `[100, 50000)` J/(kg K).
fn member_cp_map(sp: &JsonSpecies) -> Result<BTreeMap<String, f64>> {
    let names = &sp.names;
    if sp.cp.is_empty() {
        return Ok(BTreeMap::new());
    }
    for (n, &v) in &sp.cp {
        let key = format!("species.cp.{n}");
        if !names.contains(n) {
            return Err(refused(
                "species.cp",
                &format!("\"{n}\" is not one of species.names {names:?} (SPEC-LIT §133.14)"),
            ));
        }
        if !(v.is_finite() && v > 0.0) {
            return Err(refused(&key, &format!("{v} is not a finite number above zero (SPEC-LIT §133.14)")));
        }
        if !(100.0..50_000.0).contains(&v) {
            return Err(refused(
                &key,
                &format!(
                    "{v} is outside [100, 50000) J/(kg K); a heat capacity is stated in J/(kg K), \
                     not kJ/(kg K) (air is 1006) (SPEC-LIT §133.14)"
                ),
            ));
        }
    }
    if let Some(n) = names.iter().find(|n| !sp.cp.contains_key(*n)) {
        return Err(refused(
            "species.cp",
            &format!(
                "\"{n}\" has no cp; species.cp states every member, the inert one included, or none \
                 (SPEC-LIT §133.14)"
            ),
        ));
    }
    Ok(sp.cp.clone())
}

/// SPEC-LIT §137.7 / §133.13: the JSONC entry point. A `species` block
/// without `chemistry` and `combustion` lowers to the non-reacting mixture;
/// every other input takes [`lower_blocks`] unchanged.
pub fn lower_species_route(
    blocks: ChemBlocks<'_>,
    mixing: Option<MixingKind>,
    compressible: bool,
    boundary: Option<(&[String], &[JsonPatchRule])>,
) -> Result<SpeciesRoute> {
    if let ChemBlocks { species: Some(sp), chemistry: None, combustion } = blocks {
        if combustion.is_some() {
            return Err(refused(
                "combustion",
                "stated without a chemistry block: a closure reacts a reacting case's species \
                 (SPEC-LIT §133.11); a non-reacting species case states neither block (SPEC-LIT \
                 §133.13)",
            ));
        }
        if compressible {
            return Err(refused(
                "species",
                "stated with physics.compressible; ofgpu-compressible transports no species, and \
                 ofgpu-lowmach carries a species case, reacting or not (SPEC-LIT §133.11, §133.13)",
            ));
        }
        return lower_mixture(sp, boundary).map(SpeciesRoute::Mixture);
    }
    Ok(match lower_blocks(blocks, mixing, compressible, boundary)? {
        Some(c) => SpeciesRoute::Reacting(c),
        None => SpeciesRoute::None,
    })
}

/// SPEC-LIT §133.13: a `species` block without chemistry. The names, inert,
/// initial values and patches take the reacting route's checks; the molar
/// masses and the diffusivities are this route's own.
fn lower_mixture(sp: &JsonSpecies, boundary: Option<(&[String], &[JsonPatchRule])>) -> Result<LoweredMixture> {
    let inert = species_inert(sp)?;
    let names = &sp.names;
    for (n, &v) in &sp.w {
        let key = format!("species.W.{n}");
        if !names.contains(n) {
            return Err(refused(
                "species.W",
                &format!("\"{n}\" is not one of species.names {names:?} (SPEC-LIT §133.13)"),
            ));
        }
        if !(v.is_finite() && v > 0.0) {
            return Err(refused(&key, &format!("{v} is not a finite number above zero (SPEC-LIT §133.13)")));
        }
        if !(1e-3..1.0).contains(&v) {
            return Err(refused(
                &key,
                &format!(
                    "{v} is outside [0.001, 1) kg/mol; a molar mass is stated in kg/mol, not g/mol \
                     (ammonia is 0.017031) (SPEC-LIT §133.13)"
                ),
            ));
        }
    }
    if sp.thermo.is_none() {
        if let Some(n) = names.iter().find(|n| !sp.w.contains_key(*n)) {
            return Err(refused(
                "species.W",
                &format!(
                    "\"{n}\" has no molar mass; state it in species.W or name a species.thermo file \
                     carrying it (SPEC-LIT §133.13)"
                ),
            ));
        }
    }
    let empty = JsonSpeciesTransport {
        model: None,
        le: BTreeMap::new(),
        sct: None,
        d: BTreeMap::new(),
        sc: BTreeMap::new(),
        lennard_jones: BTreeMap::new(),
    };
    let t = sp.transport.as_ref().unwrap_or(&empty);
    if !t.le.is_empty() {
        return Err(refused(
            "species.transport.Le",
            "the Lewis route belongs to a reacting case; a non-reacting case states each solved \
             member's Sc (Sc = Pr Le gives the same D = nu/(Pr Le)) or D (SPEC-LIT §133.13)",
        ));
    }
    // SPEC-LIT §133.18 (R37, R38): no model is today's constant D/Sc route.
    let mixture_averaged = match t.model.as_deref() {
        None if t.lennard_jones.is_empty() => None,
        None => {
            return Err(refused(
                "species.transport.lennardJones",
                "stated without species.transport.model \"mixtureAveraged\", so it would be read \
                 and ignored; the constant D/Sc route reads no Lennard-Jones constants (SPEC-LIT \
                 §133.18)",
            ))
        }
        Some("mixtureAveraged") => Some(mixture_averaged_constants(sp, t)?),
        Some("lewis") => {
            return Err(refused(
                "species.transport.model",
                "\"lewis\" belongs to a reacting case; a non-reacting case states each solved \
                 member's D or Sc (SPEC-LIT §133.13) or \"mixtureAveraged\" (SPEC-LIT §133.18)",
            ))
        }
        Some(other) => {
            return Err(refused(
                "species.transport.model",
                &format!(
                    "\"{other}\": the one recognised model of a non-reacting case is \
                     \"mixtureAveraged\" (SPEC-LIT §133.18); without a model each solved member \
                     states D or Sc (SPEC-LIT §133.13)"
                ),
            ))
        }
    };
    for (key, map) in [("species.transport.D", &t.d), ("species.transport.Sc", &t.sc)] {
        for (n, &v) in map {
            if !names.contains(n) {
                return Err(refused(
                    key,
                    &format!("\"{n}\" is not one of species.names {names:?} (SPEC-LIT §133.13)"),
                ));
            }
            if *n == inert {
                return Err(refused(
                    key,
                    &format!(
                        "\"{n}\" is the inert member, closed by 1 - sum, so it has no equation to \
                         diffuse in (SPEC-LIT §133.13)"
                    ),
                ));
            }
            if !(v.is_finite() && v > 0.0) {
                return Err(refused(
                    &format!("{key}.{n}"),
                    &format!("{v} is not a finite number above zero (SPEC-LIT §133.13)"),
                ));
            }
        }
    }
    let mut diffusivity = Vec::with_capacity(names.len() - 1);
    for n in names.iter().filter(|n| **n != inert) {
        if mixture_averaged.is_some() {
            diffusivity.push(MemberDiffusivity::MixtureAveraged);
            continue;
        }
        diffusivity.push(match (t.d.get(n), t.sc.get(n)) {
            (Some(&d), None) => MemberDiffusivity::D(d),
            (None, Some(&sc)) => MemberDiffusivity::Sc(sc),
            (Some(_), Some(_)) => {
                return Err(refused(
                    "species.transport.D",
                    &format!(
                        "\"{n}\" is in both species.transport.D and species.transport.Sc; state \
                         one (SPEC-LIT §133.13)"
                    ),
                ))
            }
            (None, None) => {
                return Err(refused(
                    "species.transport",
                    &format!(
                        "the solved member \"{n}\" states neither D nor Sc; a non-reacting case \
                         states one of them for every solved member (SPEC-LIT §133.13)"
                    ),
                ))
            }
        });
    }
    let sct = match t.sct {
        Some(v) => positive("species.transport.Sct", v)?,
        // §19's default, the reacting route's own value in both builds.
        None => f64::from(crate::species::SpeciesCoeffs::default().sc_t),
    };
    let cp = member_cp_map(sp)?;
    let fields = species_fields(sp, &inert, boundary)?;
    let sources = lower_sources(sp, &inert)?;
    let regions = lower_regions(sp, &inert)?;
    let timed = sp.patches.iter().any(|r| {
        r.y.values().any(|bc| {
            matches!(bc, SpeciesBc::UniformFixedValue { uniform_value: JsonFunction1::Table { .. } })
        })
    });
    Ok(LoweredMixture {
        names: names.clone(),
        inert,
        w: sp.w.clone(),
        thermo: sp.thermo.clone(),
        diffusivity,
        sct,
        fields,
        composition_buoyancy: sp.composition_buoyancy.unwrap_or(true),
        cp,
        sources,
        regions,
        timed,
        mixture_averaged,
    })
}

/// SPEC-LIT §133.18 (R39-R43): `model: "mixtureAveraged"` on the mixture
/// route - no `D`, `Sc` or `species.cp` beside it, and `lennardJones` for
/// every member, the inert one included, each finite and above zero; the
/// constants in `names` order.
fn mixture_averaged_constants(sp: &JsonSpecies, t: &JsonSpeciesTransport) -> Result<Vec<(String, LennardJones)>> {
    let names = &sp.names;
    for (key, set) in [("species.transport.D", !t.d.is_empty()), ("species.transport.Sc", !t.sc.is_empty())] {
        if set {
            return Err(refused(
                key,
                "stated beside species.transport.model \"mixtureAveraged\": two diffusion models; \
                 the mixture-averaged D_km comes from species.transport.lennardJones (SPEC-LIT \
                 §133.18)",
            ));
        }
    }
    if !sp.cp.is_empty() {
        return Err(refused(
            "species.cp",
            "stated beside species.transport.model \"mixtureAveraged\": (133.17)'s enthalpy \
             diffusion reads each member's constant D, not the mixture-averaged fluxes (SPEC-LIT \
             §133.18); state D or Sc, or drop species.cp",
        ));
    }
    for (n, lj) in &t.lennard_jones {
        let key = format!("species.transport.lennardJones.{n}");
        if !names.contains(n) {
            return Err(refused(&key, &format!("\"{n}\" is not one of species.names {names:?} (SPEC-LIT §133.18)")));
        }
        for (k, v) in [("sigma", lj.sigma), ("epsilonOverK", lj.epsilon_over_k)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(refused(&format!("{key}.{k}"), &format!("{v} is not a finite number above zero (SPEC-LIT §133.18)")));
            }
        }
    }
    let mut v = Vec::with_capacity(names.len());
    for n in names {
        let Some(lj) = t.lennard_jones.get(n) else {
            return Err(refused(
                "species.transport.lennardJones",
                &format!(
                    "\"{n}\" has no constants; mixtureAveraged needs sigma (Å) and epsilonOverK (K) \
                     for every member, the inert one included - Svehla 1962, NASA TR R-132, Table I \
                     is a public source (SPEC-LIT §133.18)"
                ),
            ));
        };
        v.push((n.clone(), LennardJones { sigma_angstrom: lj.sigma, epsilon_over_k: lj.epsilon_over_k }));
    }
    Ok(v)
}

/// R30/R35: every bound finite and `min <= max` per axis.
fn check_box(key: &str, b: &crate::io::case_json::JsonBounds) -> Result<()> {
    let finite = b.min.iter().chain(&b.max).all(|v| v.is_finite());
    if !finite || (0..3).any(|k| b.min[k] > b.max[k]) {
        return Err(refused(
            key,
            &format!(
                "min {:?} max {:?} is not a box: every bound finite and min <= max on each axis \
                 (SPEC-LIT §133.15)",
                b.min, b.max
            ),
        ));
    }
    Ok(())
}

/// SPEC-LIT §133.15 (R27-R30): `species.sources`, in file order.
fn lower_sources(sp: &JsonSpecies, inert: &str) -> Result<Vec<LoweredSpeciesSource>> {
    let solved: Vec<&String> = sp.names.iter().filter(|n| *n != inert).collect();
    let mut out = Vec::with_capacity(sp.sources.len());
    for (i, s) in sp.sources.iter().enumerate() {
        let key = format!("species.sources[{i}].species");
        if !sp.names.contains(&s.species) {
            return Err(refused(
                &key,
                &format!("\"{}\" is not one of species.names {:?} (SPEC-LIT §133.15)", s.species, sp.names),
            ));
        }
        if s.species == inert {
            return Err(refused(
                &key,
                &format!(
                    "\"{}\" is the inert member, closed by 1 - sum; a source adds a solved member \
                     (SPEC-LIT §133.15)",
                    s.species
                ),
            ));
        }
        if !(s.mass_flow.is_finite() && s.mass_flow > 0.0) {
            return Err(refused(
                &format!("species.sources[{i}].massFlow"),
                &format!(
                    "{} is not a finite number above zero; a source adds kg/s of a pure member, \
                     and a sink would also remove the other members' mass (SPEC-LIT §133.15)",
                    s.mass_flow
                ),
            ));
        }
        check_box(&format!("species.sources[{i}].box"), &s.bounds)?;
        let index = solved.iter().position(|n| **n == s.species).expect("a solved member");
        out.push(LoweredSpeciesSource {
            entry: i,
            species: s.species.clone(),
            index,
            min: s.bounds.min,
            max: s.bounds.max,
            mass_flow: s.mass_flow,
        });
    }
    Ok(out)
}

/// SPEC-LIT §133.15 (R31-R35): `species.regions`, in file order.
fn lower_regions(sp: &JsonSpecies, inert: &str) -> Result<Vec<LoweredSpeciesRegion>> {
    let solved: Vec<&String> = sp.names.iter().filter(|n| *n != inert).collect();
    let mut out = Vec::with_capacity(sp.regions.len());
    for (i, r) in sp.regions.iter().enumerate() {
        let mut sum = 0.0f64;
        for (n, &v) in &r.y {
            let key = format!("species.regions[{i}].Y.{n}");
            if !sp.names.contains(n) {
                return Err(refused(
                    &key,
                    &format!("\"{n}\" is not one of species.names {:?} (SPEC-LIT §133.15)", sp.names),
                ));
            }
            if n == inert {
                return Err(refused(
                    &key,
                    &format!(
                        "\"{n}\" is the inert member; a region states the solved members and the \
                         inert takes the remainder (SPEC-LIT §133.15)"
                    ),
                ));
            }
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                return Err(refused(&key, &format!("{v} is not a mass fraction in [0, 1] (SPEC-LIT §133.15)")));
            }
            sum += v;
        }
        if sum > 1.0 {
            return Err(refused(
                &format!("species.regions[{i}].Y"),
                &format!(
                    "the stated members sum to {sum}, so the inert \"{inert}\" would be negative \
                     (SPEC-LIT §133.15)"
                ),
            ));
        }
        check_box(&format!("species.regions[{i}].box"), &r.bounds)?;
        out.push(LoweredSpeciesRegion {
            entry: i,
            min: r.bounds.min,
            max: r.bounds.max,
            y: solved.iter().map(|n| r.y.get(*n).copied().unwrap_or(0.0)).collect(),
        });
    }
    Ok(out)
}

/// SPEC-LIT §133.15 (R24-R26): the mixture route's sources, regions and
/// time-varying inlets beside a chemistry block, before any field is built.
fn refuse_mixture_only_keys(sp: &JsonSpecies) -> Result<()> {
    const WHY: &str = "belongs to the non-reacting route (no chemistry block); the reacting \
                       route's split step owns its own time and reactor state, so it is refused \
                       here rather than read and ignored (SPEC-LIT §133.15)";
    if !sp.sources.is_empty() {
        return Err(refused("species.sources", &format!("stated beside a chemistry block: a volume source {WHY}")));
    }
    if !sp.regions.is_empty() {
        return Err(refused("species.regions", &format!("stated beside a chemistry block: an initial region {WHY}")));
    }
    for (r, rule) in sp.patches.iter().enumerate() {
        for (n, bc) in &rule.y {
            if matches!(bc, SpeciesBc::UniformFixedValue { .. }) {
                return Err(refused(
                    &format!("species.patches[{r}].Y.{n}"),
                    &format!("uniformFixedValue beside a chemistry block: a time-varying inlet {WHY}"),
                ));
            }
        }
    }
    Ok(())
}

impl LoweredMixture {
    /// Every region in file order onto `raws` (solved order, per-cell
    /// internal of length `n_cells`): each selected cell's internal is
    /// `y[m] as Scalar` for every solved `m`. Returns each region's cell
    /// count. Refused (SPEC-LIT §133.15): a region that selects no cell
    /// (`species.regions[<entry>].box`); `raws` not one per solved member
    /// (`species.regions`).
    pub fn apply_regions(
        &self,
        hm: &crate::mesh::HostMesh,
        raws: &mut [crate::io::fields::RawScalarField],
    ) -> Result<Vec<usize>> {
        let ns = self.names.len() - 1;
        if raws.len() != ns || raws.iter().any(|r| r.internal.len() != hm.n_cells) {
            return Err(refused(
                "species.regions",
                &format!(
                    "{} per-cell fields for {ns} solved members on {} cells (SPEC-LIT §133.15)",
                    raws.len(),
                    hm.n_cells
                ),
            ));
        }
        let mut counts = Vec::with_capacity(self.regions.len());
        for r in &self.regions {
            let cells = cells_in_box(hm, &r.min, &r.max);
            if cells.is_empty() {
                return Err(refused(
                    &format!("species.regions[{}].box", r.entry),
                    &format!(
                        "{:?} to {:?} selects no cell centre of this mesh, a composition the run \
                         would never see (SPEC-LIT §125.8.1, §133.15)",
                        r.min, r.max
                    ),
                ));
            }
            for (raw, &y) in raws.iter_mut().zip(&r.y) {
                for &c in &cells {
                    raw.internal[c] = y as Scalar;
                }
            }
            counts.push(cells.len());
        }
        Ok(counts)
    }

    /// `None` without species.cp; else the solved members in [`Self::names`]
    /// order without the inert, and the inert (SPEC-LIT §133.14).
    pub fn member_cp(&self) -> Option<MemberCp> {
        if self.cp.is_empty() {
            return None;
        }
        let mut solved = Vec::with_capacity(self.names.len() - 1);
        let mut inert = None;
        for n in &self.names {
            let v = *self.cp.get(n)?;
            if *n == self.inert {
                inert = Some((n.clone(), v));
            } else {
                solved.push((n.clone(), v));
            }
        }
        Some(MemberCp { solved, inert: inert? })
    }

    /// Every member's molar mass in kg/mol, from `species.W` or, for the
    /// members it does not state, from the `species.thermo` file (relative to
    /// `base`, read as [`LoweredChem::load`] reads `chemistry.thermo`). A
    /// member in both, or in neither, is refused (SPEC-LIT §133.13).
    pub fn molar_masses(&self, base: &Path) -> Result<MemberMasses> {
        let set = match &self.thermo {
            Some(f) => {
                let tp = base.join(f);
                let set = ThermoSet::read_chemkin(
                    &read_text("species.thermo", &tp)?,
                    &tp.display().to_string(),
                    P_ATM,
                    &ElementTable::standard(),
                )
                .map_err(|e| keyed("species.thermo", e))?;
                Some((set, tp))
            }
            None => None,
        };
        let mut solved = Vec::with_capacity(self.names.len() - 1);
        let mut inert = None;
        for n in &self.names {
            let rec = set.as_ref().and_then(|(s, tp)| s.index_of(n).map(|i| (s.species()[i].molar_mass, tp)));
            let w = match (self.w.get(n), rec) {
                (Some(_), Some((_, tp))) => {
                    return Err(refused(
                        "species.W",
                        &format!(
                            "\"{n}\" is stated in species.W and carried by the thermo file {}; one \
                             source per member (SPEC-LIT §133.13)",
                            tp.display()
                        ),
                    ))
                }
                (Some(&w), None) => w,
                (None, Some((w, _))) => w,
                (None, None) => {
                    return Err(refused(
                        "species.W",
                        &format!(
                            "\"{n}\" has no molar mass; state it in species.W or name a \
                             species.thermo file carrying it (SPEC-LIT §133.13)"
                        ),
                    ))
                }
            };
            if *n == self.inert {
                inert = Some((n.clone(), w));
            } else {
                solved.push((n.clone(), w));
            }
        }
        let inert = inert.ok_or_else(|| Error::Config("molar_masses: no inert member".into()))?;
        Ok(MemberMasses { solved, inert })
    }
}

fn lower_species(sp: &JsonSpecies, boundary: Option<(&[String], &[JsonPatchRule])>) -> Result<LoweredSpecies> {
    let inert = species_inert(sp)?;
    let (le, sct) = lewis_transport(sp)?;
    let fields = species_fields(sp, &inert, boundary)?;
    Ok(LoweredSpecies {
        names: sp.names.clone(),
        inert,
        le,
        sct,
        fields,
        composition_buoyancy: sp.composition_buoyancy.unwrap_or(false),
    })
}

/// `"n"` is one of `names`, or the refusal naming `key`.
fn named(names: &[String], key: &str, n: &str) -> Result<()> {
    if names.iter().any(|m| m == n) {
        Ok(())
    } else {
        Err(refused(key, &format!("\"{n}\" is not one of species.names {names:?}")))
    }
}

/// `species.names` and `species.inert`, both routes (§137.7): the inert name.
fn species_inert(sp: &JsonSpecies) -> Result<String> {
    let names = &sp.names;
    if names.len() < 2 {
        return Err(refused(
            "species.names",
            &format!("{} named; with fewer than two the mass fractions are not a transported set (SPEC-LIT §19)", names.len()),
        ));
    }
    for (i, n) in names.iter().enumerate() {
        if n.is_empty() {
            return Err(refused("species.names", "an empty name"));
        }
        if names[..i].contains(n) {
            return Err(refused("species.names", &format!("\"{n}\" is named twice")));
        }
    }
    let Some(inert) = sp.inert.clone() else {
        return Err(refused(
            "species.inert",
            "absent; the case names the species closed by 1 - sum (there is no default)",
        ));
    };
    if !names.contains(&inert) {
        return Err(refused("species.inert", &format!("\"{inert}\" is not one of species.names {names:?}")));
    }
    Ok(inert)
}

/// The reacting route's transport: the Lewis route (§133.4), `Le` per entry
/// of `species.names` and `Sct`.
fn lewis_transport(sp: &JsonSpecies) -> Result<(Vec<f64>, f64)> {
    let names = &sp.names;
    let named = |key: &str, n: &str| named(names, key, n);
    let mut le = vec![1.0f64; names.len()];
    let mut sct = f64::from(crate::species::SpeciesCoeffs::default().sc_t);
    if let Some(t) = &sp.transport {
        match t.model.as_deref() {
            None | Some("lewis") => {}
            Some("mixtureAveraged") => {
                return Err(refused(
                    "species.transport.model",
                    "\"mixtureAveraged\" is built on the non-reacting route only (SPEC-LIT §133.18): \
                     a reacting case's TM-4513 records carry no Lennard-Jones constants (SPEC-LIT \
                     §133.18) and its species equation is not wired to the mixture-averaged \
                     fluxes; the recognised model is \"lewis\"",
                ))
            }
            Some(other) => {
                return Err(refused(
                    "species.transport.model",
                    &format!("\"{other}\": the recognised models are \"lewis, mixtureAveraged\""),
                ))
            }
        }
        for (n, v) in &t.le {
            let key = format!("species.transport.Le.{n}");
            named(&key, n)?;
            let i = names.iter().position(|m| m == n).unwrap_or(0);
            le[i] = positive(&key, *v)?;
        }
        if let Some(v) = t.sct {
            sct = positive("species.transport.Sct", v)?;
        }
    }
    Ok((le, sct))
}

/// Each solved species' field, both routes' rules: the JSONC route builds
/// one per solved member from `initial` and `patches`; the dictionary route
/// (`boundary` `None`) builds none, its fields being the case's `0/` files.
fn species_fields(
    sp: &JsonSpecies,
    inert: &str,
    boundary: Option<(&[String], &[JsonPatchRule])>,
) -> Result<Vec<LoweredScalarField>> {
    let names = &sp.names;
    let named = |key: &str, n: &str| named(names, key, n);
    let mut fields = Vec::new();
    if let Some((patch_names, rules)) = boundary {
        for (n, v) in &sp.initial {
            let key = format!("species.initial.{n}");
            named(&key, n)?;
            if *n == inert {
                return Err(refused(
                    &key,
                    "the inert species' initial value is 1 - sum of the others, so a stated one \
                     would be read and ignored",
                ));
            }
            fraction(&key, *v)?;
        }
        let mut sum = 0.0f64;
        for n in names.iter().filter(|n| **n != inert) {
            match sp.initial.get(n) {
                Some(v) => sum += v,
                None => {
                    return Err(refused(
                        "species.initial",
                        &format!("\"{n}\" has no initial value"),
                    ))
                }
            }
        }
        if sum > 1.0 {
            return Err(refused(
                "species.initial",
                &format!("the solved species sum to {sum}, so the inert \"{inert}\" would be negative"),
            ));
        }
        let mut compiled = Vec::with_capacity(sp.patches.len());
        for (r, rule) in sp.patches.iter().enumerate() {
            for (n, bc) in &rule.y {
                let key = format!("species.patches[{r}].Y.{n}");
                named(&key, n)?;
                if *n == inert {
                    return Err(refused(
                        &key,
                        "the inert species is closed by 1 - sum on every face, so a stated \
                         condition would be read and ignored",
                    ));
                }
                match bc {
                    SpeciesBc::FixedValue { value } => {
                        fraction(&key, *value)?;
                    }
                    SpeciesBc::InletOutlet { inlet_value } => {
                        fraction(&key, *inlet_value)?;
                    }
                    SpeciesBc::ZeroGradient {} => {}
                    // SPEC-LIT §120.1's `fixedProfile`: the dictionary route's
                    // shape check, then this route's `fraction` on every value -
                    // a profile's values are mass fractions on the faces.
                    SpeciesBc::FixedProfile { direction, profile, .. } => {
                        check_fixed_profile_scalar(&key, direction, profile)?;
                        for &[_, v] in profile {
                            fraction(&key, v)?;
                        }
                    }
                    // SPEC-LIT §133.15 (R36); the reacting route refused it
                    // above (R26).
                    SpeciesBc::UniformFixedValue { uniform_value } => {
                        check_function1(&format!("{key}.uniformValue"), uniform_value)?;
                    }
                }
            }
            let re = Regex::new(&rule.pattern)
                .map_err(|e| Error::Config(format!("species.patches[{r}].match: {e}")))?;
            compiled.push(re);
        }
        for n in names.iter().filter(|n| **n != inert) {
            let y0 = sp.initial[n];
            let mut boundary = BTreeMap::new();
            for pname in patch_names {
                let own = sp
                    .patches
                    .iter()
                    .zip(&compiled)
                    .find(|(_, re)| re.is_match(pname))
                    .and_then(|(rule, _)| rule.y.get(n));
                let kind = resolve_patch_rule(rules, pname)?.kind;
                boundary.insert(pname.clone(), species_spec(own, kind, y0, n, pname)?);
            }
            fields.push(LoweredScalarField {
                name: n.clone(),
                dimensions: "[0 0 0 0 0 0 0]".to_string(),
                internal_uniform: y0 as Scalar,
                boundary,
            });
        }
    } else if !sp.initial.is_empty() || !sp.patches.is_empty() {
        // Unreachable from the dictionary route's reader, which fills neither.
        return Err(refused(
            "species.initial",
            "the dictionary route's fields are the case's 0/ files",
        ));
    }
    Ok(fields)
}

/// One solved species' condition on one patch: the first matching
/// `species.patches` rule's, else the patch kind's default.
fn species_spec(
    own: Option<&SpeciesBc>,
    kind: PatchPresetKind,
    y0: f64,
    name: &str,
    patch: &str,
) -> Result<PatchFieldSpec> {
    let spec = |t: &str| PatchFieldSpec { type_name: t.to_string(), ..PatchFieldSpec::default() };
    if let Some(bc) = own {
        return Ok(match bc {
            SpeciesBc::FixedValue { value } => {
                let mut s = spec("fixedValue");
                s.value = vec![*value as Scalar];
                s
            }
            SpeciesBc::InletOutlet { inlet_value } => {
                let mut s = spec("inletOutlet");
                s.inlet_value = vec![*inlet_value as Scalar];
                s.value = vec![*inlet_value as Scalar];
                s
            }
            // SPEC-LIT §120.1: the same `PatchFieldSpec` `T` lowers to - the
            // catch-all's `zeroGradient` must not swallow it.
            SpeciesBc::FixedProfile { direction, origin, profile } => {
                scalar_fixed_profile_spec(direction, *origin, profile)
            }
            SpeciesBc::ZeroGradient {} => spec("zeroGradient"),
            // SPEC-LIT §133.15 decision 4.7: §120.1's own entry forms.
            SpeciesBc::UniformFixedValue { uniform_value } => {
                let mut s = spec("uniformFixedValue");
                function1_entry(uniform_value, &mut s);
                s
            }
        });
    }
    match kind {
        PatchPresetKind::Wall => Ok(spec("zeroGradient")),
        PatchPresetKind::Open => {
            let mut s = spec("inletOutlet");
            s.inlet_value = vec![y0 as Scalar];
            s.value = vec![y0 as Scalar];
            Ok(s)
        }
        PatchPresetKind::Inlet => Err(refused(
            "species.patches",
            &format!("patch \"{patch}\" is an inlet and no rule states \"{name}\" on it"),
        )),
        PatchPresetKind::Empty | PatchPresetKind::Symmetry | PatchPresetKind::Wedge => {
            Ok(spec(patch_class(kind)))
        }
        PatchPresetKind::Farfield | PatchPresetKind::SupersonicInlet => Err(refused(
            "species.patches",
            &format!("patch \"{patch}\" is a compressible preset, and a species case is not compressible"),
        )),
    }
}

/// SPEC-LIT §133.15 (R36): a mass fraction's Function1 - a `constant` or
/// every table value a fraction; a table with at least one point, finite
/// times strictly increasing; `repeat` with at least two points.
fn check_function1(key: &str, f: &JsonFunction1) -> Result<()> {
    let bad = |msg: String| Err(refused(key, &format!("{msg} (SPEC-LIT §120.1, §133.15)")));
    match f {
        JsonFunction1::Constant { value } => {
            if !(value.is_finite() && (0.0..=1.0).contains(value)) {
                return bad(format!("constant {value} is not a mass fraction in [0, 1]"));
            }
        }
        JsonFunction1::Table { values, out_of_bounds, .. } => {
            if values.is_empty() {
                return bad("a table with no point".to_string());
            }
            for (j, &[t, v]) in values.iter().enumerate() {
                if !t.is_finite() {
                    return bad(format!("point {j}: the time {t} is not finite"));
                }
                if j > 0 && t <= values[j - 1][0] {
                    return bad(format!("point {j}: the time {t} is not above the previous {}", values[j - 1][0]));
                }
                if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                    return bad(format!("point {j}: {v} is not a mass fraction in [0, 1]"));
                }
            }
            if *out_of_bounds == Some(JsonOutOfBounds::Repeat) && values.len() < 2 {
                return bad("outOfBounds repeat needs at least two points (a period)".to_string());
            }
        }
    }
    Ok(())
}

/// SPEC-LIT §133.15 decision 4.7: a [`JsonFunction1`] as §120.1's own entry
/// on `s` - `constant v` (form 2) or `table ((t v) ...)` (form 3) in
/// `extra["uniformValue"]` for a constant or a linear/clamp table, else the
/// form-5 sub-dictionary in `dicts["uniformValue"]`. Every number with `{}`.
fn function1_entry(f: &JsonFunction1, s: &mut PatchFieldSpec) {
    match f {
        JsonFunction1::Constant { value } => {
            s.extra.insert("uniformValue".to_string(), format!("constant {value}"));
        }
        JsonFunction1::Table { values, out_of_bounds, interpolation_scheme } => {
            let pts: Vec<String> = values.iter().map(|[t, v]| format!("({t} {v})")).collect();
            let list = format!("({})", pts.join(" "));
            let oob = out_of_bounds.unwrap_or(JsonOutOfBounds::Clamp);
            let interp = interpolation_scheme.unwrap_or(JsonInterpolation::Linear);
            if oob == JsonOutOfBounds::Clamp && interp == JsonInterpolation::Linear {
                s.extra.insert("uniformValue".to_string(), format!("table {list}"));
            } else {
                let o = match oob {
                    JsonOutOfBounds::Clamp => "clamp",
                    JsonOutOfBounds::Warn => "warn",
                    JsonOutOfBounds::Error => "error",
                    JsonOutOfBounds::Repeat => "repeat",
                };
                let i = match interp {
                    JsonInterpolation::Linear => "linear",
                    JsonInterpolation::Step => "step",
                };
                s.dicts.insert(
                    "uniformValue".to_string(),
                    format!("type table; values {list}; outOfBounds {o}; interpolationScheme {i};"),
                );
            }
        }
    }
}

fn lower_chemistry(ch: &JsonChemistry) -> Result<LoweredChemistry> {
    let Some(mechanism) = &ch.mechanism else {
        return Err(refused("chemistry.mechanism", "absent; it is required with a species block"));
    };
    let Some(thermo) = &ch.thermo else {
        return Err(refused("chemistry.thermo", "absent; it is required with a species block"));
    };
    if ch.transport.is_some() {
        return Err(refused(
            "chemistry.transport",
            "a TRAN file with species.transport.model lewis (the one model built) would be \
             read and ignored",
        ));
    }
    let d = ReactorOptions::default();
    let method = match &ch.integrator {
        Some(n) => Method::from_name(n).map_err(|e| keyed("chemistry.integrator", e))?,
        None => d.method,
    };
    let rtol = ch.rtol.map(|v| positive("chemistry.rtol", v)).transpose()?.unwrap_or(d.rtol);
    let atol_y = ch.atol.map(|v| positive("chemistry.atol", v)).transpose()?.unwrap_or(d.atol_y);
    let splitting = match ch.splitting.as_deref() {
        None | Some("lie") => Splitting::Lie,
        Some("strang") => Splitting::Strang,
        Some(other) => {
            return Err(refused(
                "chemistry.splitting",
                &format!("\"{other}\": the recognised splittings are \"lie, strang\""),
            ))
        }
    };
    Ok(LoweredChemistry {
        mechanism: PathBuf::from(mechanism),
        thermo: PathBuf::from(thermo),
        reactor: ReactorOptions { method, rtol, atol_y, ..d },
        splitting,
    })
}

fn lower_combustion(c: &JsonCombustion, mixing: Option<MixingKind>) -> Result<LoweredCombustion> {
    let model = c.model.as_deref().unwrap_or("laminar");
    // §13.4.1: a key of a closure the case did not select is refused. The
    // FSC/TFC keys lower in `crate::io::case_dust`; under laminar/EDM/EDC/
    // PaSR they are refused here by the same table.
    let keys: [(&str, bool, &str); 17] = [
        ("A", c.a.is_some(), "EDM"),
        ("B", c.b.is_some(), "EDM"),
        ("variant", c.variant.is_some(), "EDC"),
        ("CD1", c.cd1.is_some(), "EDC"),
        ("CD2", c.cd2.is_some(), "EDC"),
        ("gammaMax", c.gamma_max.is_some(), "EDC"),
        ("psrSpan", c.psr_span.is_some(), "EDC"),
        ("tauMix", c.tau_mix.is_some(), "PaSR"),
        ("tauChem", c.tau_chem.is_some(), "PaSR"),
        ("Cmix", c.c_mix.is_some(), "PaSR"),
        ("PrT", c.pr_t.is_some(), "FSC/TFC"),
        ("tFlacc", c.t_flacc.is_some(), "FSC/TFC"),
        ("flameAge", c.flame_age.is_some(), "FSC/TFC"),
        ("maxFlameCourant", c.max_flame_courant.is_some(), "FSC/TFC"),
        ("ignition", c.ignition.is_some(), "FSC/TFC"),
        ("prescribedUt", c.prescribed_ut.is_some(), "FSC/TFC"),
        ("unburnedDensity", c.unburned_density.is_some(), "FSC/TFC"),
    ];
    if !["laminar", "EDM", "EDC", "PaSR"].contains(&model) {
        return Err(refused(
            "combustion.model",
            &format!("\"{model}\": the recognised models are \"laminar, EDM, EDC, PaSR\""),
        ));
    }
    for (key, set, owner) in keys {
        if set && owner != model {
            return Err(refused(
                &format!("combustion.{key}"),
                &format!("a setting of {owner}, and combustion.model is {model}, so it would be read and ignored"),
            ));
        }
    }
    if model == "laminar" {
        return Ok(LoweredCombustion::Laminar);
    }
    let combination = |what: &str| refused("combustion.model", &format!("{model} with {what} (SPEC-LIT §134.1)"));
    match mixing {
        None => {
            return Err(combination(
                "a turbulence model this crate does not build, whose mixing rate is unknown",
            ))
        }
        Some(MixingKind::None) => {
            return Err(combination(
                "a turbulence model that gives no mixing time scale (laminar, Spalart-Allmaras: \
                 MixingRate::None)",
            ))
        }
        Some(MixingKind::Strain) if model != "PaSR" => {
            return Err(combination(
                "LES (MixingRate::Strain): EDM and EDC are RANS closures in every read source, \
                 and LES-EDC is named and not built",
            ))
        }
        Some(_) => {}
    }
    Ok(match model {
        "EDM" => {
            let Some(a) = c.a else {
                return Err(refused(
                    "combustion.A",
                    "absent; EDM's A has no default, because Magnussen & Hjertager (1977), \
                     which states it, was not read (SPEC-LIT §134.2)",
                ));
            };
            LoweredCombustion::Edm {
                a: positive("combustion.A", a)?,
                b: c.b.map(|b| positive("combustion.B", b)).transpose()?,
            }
        }
        "EDC" => {
            let variant = match c.variant.as_ref().map(Word::text).as_deref() {
                None => {
                    return Err(refused(
                        "combustion.variant",
                        "absent; EDC's variant (1989, alias 1996, or 2005) has no default (SPEC-LIT §134.3)",
                    ))
                }
                Some("1989") | Some("1996") => EdcVariant::V1989,
                Some("2005") => EdcVariant::V2005,
                Some("batch") => {
                    return Err(refused(
                        "combustion.variant",
                        "\"batch\": integrating the fine structures as a batch reactor is not \
                         (134.9)'s PSR, so it is refused (SPEC-LIT §134.3)",
                    ))
                }
                Some(other) => {
                    return Err(refused(
                        "combustion.variant",
                        &format!("\"{other}\": the recognised variants are \"1989, 1996, 2005\""),
                    ))
                }
            };
            let gamma_max = c.gamma_max.unwrap_or(0.95);
            if !(gamma_max > 0.0 && gamma_max < 1.0) {
                return Err(refused("combustion.gammaMax", &format!("{gamma_max} is outside (0, 1)")));
            }
            LoweredCombustion::Edc {
                variant,
                cd1: positive("combustion.CD1", c.cd1.unwrap_or(0.135))?,
                cd2: positive("combustion.CD2", c.cd2.unwrap_or(0.50))?,
                gamma_max,
                psr_span: positive("combustion.psrSpan", c.psr_span.unwrap_or(20.0))?,
            }
        }
        _ => {
            let tau_mix = match c.tau_mix.as_deref() {
                None => {
                    return Err(refused(
                        "combustion.tauMix",
                        "absent; PaSR's mixing time has no default (SPEC-LIT §134.4)",
                    ))
                }
                Some("integral") => TauMix::Integral,
                Some("kolmogorov") => TauMix::Kolmogorov,
                Some("geometric") => TauMix::Geometric,
                Some("strain") => TauMix::Strain,
                Some(other) => {
                    return Err(refused(
                        "combustion.tauMix",
                        &format!("\"{other}\": the recognised mixing times are \"integral, kolmogorov, geometric, strain\""),
                    ))
                }
            };
            let tau_chem = match c.tau_chem.as_deref() {
                None => {
                    return Err(refused(
                        "combustion.tauChem",
                        "absent; PaSR's chemical time has no default (SPEC-LIT §134.4)",
                    ))
                }
                Some("sfr") => TauChem::Sfr,
                Some("ffr") => TauChem::Ffr,
                Some("gfr") => TauChem::Gfr,
                Some(other) => {
                    return Err(refused(
                        "combustion.tauChem",
                        &format!("\"{other}\": the recognised chemical times are \"sfr, ffr, gfr\""),
                    ))
                }
            };
            let strain = mixing == Some(MixingKind::Strain);
            if (tau_mix == TauMix::Strain) != strain {
                return Err(refused(
                    "combustion.tauMix",
                    if strain {
                        "an epsilon-based mixing time under LES, which transports no epsilon; \
                         LES takes \"strain\" (SPEC-LIT §134.4)"
                    } else {
                        "\"strain\" reads LES's |S| (MixingRate::Strain), and this case's \
                         turbulence model is RANS (SPEC-LIT §134.4)"
                    },
                ));
            }
            let c_mix = match (tau_mix, c.c_mix) {
                (TauMix::Integral, None) => {
                    return Err(refused(
                        "combustion.Cmix",
                        "absent with tauMix integral; C_mix has no default, because the source \
                         says it must be tuned (SPEC-LIT §134.4)",
                    ))
                }
                (TauMix::Integral, Some(v)) => Some(positive("combustion.Cmix", v)?),
                (_, Some(_)) => {
                    return Err(refused(
                        "combustion.Cmix",
                        "only tauMix integral reads C_mix, so it would be read and ignored",
                    ))
                }
                (_, None) => None,
            };
            LoweredCombustion::Pasr { tau_mix, tau_chem, c_mix }
        }
    })
}

// ==========================================================================
//  The file-dependent refusals
// ==========================================================================

fn read_text(key: &str, p: &Path) -> Result<String> {
    std::fs::read_to_string(p)
        .map_err(|e| Error::Config(format!("{key}: cannot read {}: {e} {TAG}", p.display())))
}

impl LoweredChem {
    /// Read the mechanism and the thermo set (paths relative to `base`, the
    /// case's directory) and apply the refusals that need them: §129's,
    /// naming the line; a species name outside the thermo set (§128); a
    /// mechanism species outside `species.names` and a name outside the
    /// mechanism; EDM with a mechanism that is not one or two global
    /// reactions (§134.1).
    pub fn load(&self, base: &Path) -> Result<Mechanism> {
        let tp = base.join(&self.chemistry.thermo);
        let thermo = ThermoSet::read_chemkin(
            &read_text("chemistry.thermo", &tp)?,
            &tp.display().to_string(),
            P_ATM,
            &ElementTable::standard(),
        )
        .map_err(|e| keyed("chemistry.thermo", e))?;
        let mp = base.join(&self.chemistry.mechanism);
        let mech = Mechanism::read_chemkin(
            &read_text("chemistry.mechanism", &mp)?,
            &mp.display().to_string(),
            Some(&thermo),
        )
        .map_err(|e| keyed("chemistry.mechanism", e))?;
        for n in &self.species.names {
            if thermo.index_of(n).is_none() && mech.thermo().index_of(n).is_none() {
                return Err(refused(
                    "species.names",
                    &format!("\"{n}\" is not in the thermo set of {} (SPEC-LIT §128)", tp.display()),
                ));
            }
        }
        for n in mech.species() {
            if !self.species.names.contains(n) {
                return Err(refused(
                    "species.names",
                    &format!("the mechanism's species \"{n}\" is not one of species.names"),
                ));
            }
        }
        for n in &self.species.names {
            if mech.species_index(n).is_none() {
                return Err(refused(
                    "species.names",
                    &format!("\"{n}\" is not a species of the mechanism {}", mp.display()),
                ));
            }
        }
        if let LoweredCombustion::Edm { .. } = self.combustion {
            let r = mech.reactions();
            if r.len() > 2 {
                return Err(refused(
                    "combustion.model",
                    &format!(
                        "EDM with a mechanism of {} reactions; EDM takes one or two global \
                         reactions (SPEC-LIT §134.1, §134.2)",
                        r.len()
                    ),
                ));
            }
            if let Some(x) = r.iter().find(|x| {
                x.reversible || x.reverse.is_some() || x.third_body.is_some() || x.falloff.is_some()
            }) {
                return Err(refused(
                    "combustion.model",
                    &format!(
                        "EDM with the reaction \"{}\" (line {}), which is not global (a reverse \
                         reaction, a third body or a fall-off) (SPEC-LIT §134.1)",
                        x.equation, x.line
                    ),
                ));
            }
        }
        Ok(mech)
    }
}

// ==========================================================================
//  The dictionary route
// ==========================================================================

/// One dictionary entry as the JSON value the JSONC route would hold: `(a b
/// c)` a list (of numbers when every item is one, else of words), a number a
/// number, and anything else a word.
fn dict_value(raw: &str) -> serde_json::Value {
    use serde_json::Value;
    let t = raw.trim().trim_matches('"');
    if let Some(inner) = t.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
        let items: Vec<&str> = inner.split_whitespace().collect();
        let nums: Option<Vec<f64>> = items.iter().map(|s| s.parse::<f64>().ok()).collect();
        return match nums {
            Some(v) if !v.is_empty() => Value::Array(v.into_iter().map(|x| serde_json::json!(x)).collect()),
            _ => Value::Array(items.into_iter().map(|s| Value::String(s.trim_matches('"').to_string())).collect()),
        };
    }
    if let Ok(i) = t.parse::<i64>() {
        return serde_json::json!(i);
    }
    match t.parse::<f64>() {
        Ok(x) => serde_json::json!(x),
        Err(_) => Value::String(t.to_string()),
    }
}

/// The entries under `prefix` (`""` for the whole file, the header skipped)
/// as a nested JSON object.
fn dict_object(d: &FoamDict, prefix: &str, what: &str) -> Result<serde_json::Map<String, serde_json::Value>> {
    use serde_json::{Map, Value};
    let mut root = Map::new();
    for (key, raw) in &d.entries {
        let Some(rest) = key.strip_prefix(prefix) else { continue };
        if rest.is_empty() || rest == "FoamFile" || rest.starts_with("FoamFile/") {
            continue;
        }
        let parts: Vec<&str> = rest.split('/').filter(|s| !s.is_empty()).collect();
        let Some((leaf, dirs)) = parts.split_last() else { continue };
        let mut node = &mut root;
        for dir in dirs {
            let slot = node.entry((*dir).to_string()).or_insert_with(|| Value::Object(Map::new()));
            node = match slot {
                Value::Object(m) => m,
                _ => return Err(Error::Config(format!("{what}: {dir} is both an entry and a sub-dictionary {TAG}"))),
            };
        }
        if rest.ends_with('/') {
            node.entry((*leaf).to_string()).or_insert_with(|| Value::Object(Map::new()));
            continue;
        }
        node.insert((*leaf).to_string(), dict_value(raw));
    }
    Ok(root)
}

fn from_object<T: serde::de::DeserializeOwned>(m: serde_json::Map<String, serde_json::Value>, what: &str) -> Result<T> {
    serde_json::from_value(serde_json::Value::Object(m)).map_err(|e| Error::Refused(format!("{what}: {e} {TAG}")))
}

/// `constant/thermophysicalProperties`'s species entries as the `species`
/// block: `species` -> `names`, `inertSpecie` -> `inert`, and the
/// sub-dictionary `speciesTransport` -> `transport`. The file's other
/// entries belong to other readers and are not looked at. `None` when the
/// file names no `species`.
pub fn species_from_dict(d: &FoamDict, what: &str) -> Result<Option<JsonSpecies>> {
    use serde_json::{Map, Value};
    let Some(list) = d.get("species") else {
        for key in ["inertSpecie", "speciesTransport"] {
            if d.has(key) || d.entries.keys().any(|k| k.starts_with(&format!("{key}/"))) {
                return Err(refused(&format!("{what}: {key}"), "stated with no species list, so it would be read and ignored"));
            }
        }
        return Ok(None);
    };
    let mut m = Map::new();
    let names = match dict_value(list) {
        Value::Array(v) => v.into_iter().map(|x| Value::String(x.as_str().map_or_else(|| x.to_string(), str::to_string))).collect(),
        _ => return Err(refused(&format!("{what}: species"), "is not a list of names")),
    };
    m.insert("names".into(), Value::Array(names));
    if let Some(inert) = d.get("inertSpecie") {
        m.insert("inert".into(), Value::String(inert.trim().trim_matches('"').to_string()));
    }
    let tr = dict_object(d, "speciesTransport/", what)?;
    if !tr.is_empty() || d.has("speciesTransport/") {
        m.insert("transport".into(), Value::Object(tr));
    }
    from_object(m, what).map(Some)
}

/// A whole dictionary (the header skipped) as one block.
pub fn block_from_dict<T: serde::de::DeserializeOwned>(d: &FoamDict, what: &str) -> Result<T> {
    from_object(dict_object(d, "", what)?, what)
}

/// The dictionary route (SPEC-LIT §137.7): the three files of `case_dir`,
/// through [`lower_blocks`] with no `boundary` (the fields are the case's
/// `0/` files, and a solved species with no `0/<name>` is refused). A
/// `constant/reactions` file is refused, naming the CHEMKIN route.
pub fn read_case_chem(case_dir: &Path, mixing: Option<MixingKind>) -> Result<Option<LoweredChem>> {
    if case_dir.join(REACTIONS_FILE).exists() {
        return Err(refused(
            REACTIONS_FILE,
            "a foam-format reaction list, which this reader does not read; name a CHEMKIN \
             mechanism and thermo file in constant/chemistryProperties (mechanism, thermo)",
        ));
    }
    let read = |f: &str| -> Result<Option<FoamDict>> {
        let p = case_dir.join(f);
        if p.exists() {
            FoamDict::read(&p).map(Some)
        } else {
            Ok(None)
        }
    };
    let species = match read(SPECIES_FILE)? {
        Some(d) => species_from_dict(&d, SPECIES_FILE)?,
        None => None,
    };
    let chemistry: Option<JsonChemistry> =
        read(CHEMISTRY_FILE)?.map(|d| block_from_dict(&d, CHEMISTRY_FILE)).transpose()?;
    let combustion: Option<JsonCombustion> =
        read(COMBUSTION_FILE)?.map(|d| block_from_dict(&d, COMBUSTION_FILE)).transpose()?;
    let blocks = ChemBlocks {
        species: species.as_ref(),
        chemistry: chemistry.as_ref(),
        combustion: combustion.as_ref(),
    };
    let lowered = lower_blocks(blocks, mixing, false, None)?;
    if let Some(l) = &lowered {
        for n in l.species.names.iter().filter(|n| **n != l.species.inert) {
            if !case_dir.join("0").join(n).exists() {
                return Err(refused(
                    "species",
                    &format!("\"{n}\" has no initial value: 0/{n} is missing"),
                ));
            }
        }
    }
    Ok(lowered)
}

/// Whether a case directory states chemistry on the dictionary route: the
/// file that does, for [`refuse_chemistry_case`]'s message.
pub fn dict_route_states_chemistry(case_dir: &Path) -> Result<Option<&'static str>> {
    for f in [CHEMISTRY_FILE, COMBUSTION_FILE, REACTIONS_FILE] {
        if case_dir.join(f).exists() {
            return Ok(Some(f));
        }
    }
    // A thermophysicalProperties that does not parse is left to the readers
    // that use it (§122.6, §37.4): a driver that never read it must not
    // start failing on it here.
    let p = case_dir.join(SPECIES_FILE);
    if p.exists() && FoamDict::read(&p).is_ok_and(|d| d.has("species")) {
        return Ok(Some(SPECIES_FILE));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::case_json::{read_case_jsonc_str, JsonCase, LoweredCase};

    /// One CHEMKIN THERMO record with `a1 = 3.5` and every other
    /// coefficient 0 in both ranges: a format-valid record, read as data.
    fn record(name: &str, els: &[(&str, u32)]) -> String {
        let mut c1 = format!("{name:<18}TEST  ");
        for (s, n) in els {
            c1.push_str(&format!("{s:<2}{n:>3}"));
        }
        while c1.len() < 44 {
            c1.push(' ');
        }
        c1.push_str(&format!("G{:>10.3}{:>10.3}{:>8.2}      1", 200.0, 6000.0, 1000.0));
        let a = |x: f64| format!("{x:>15.8E}");
        let z = a(0.0);
        let c2 = format!("{}{z}{z}{z}{z}    2", a(3.5));
        let c3 = format!("{z}{z}{}{z}{z}    3", a(3.5));
        let c4 = format!("{z}{z}{z}{z}                   4");
        format!("{c1}\n{c2}\n{c3}\n{c4}\n")
    }

    fn thermo_text(with_h2o: bool, with_ar: bool) -> String {
        let mut t = String::from("THERMO ALL\n   200.000  1000.000  6000.000\n");
        t.push_str(&record("N2", &[("N", 2)]));
        t.push_str(&record("O2", &[("O", 2)]));
        t.push_str(&record("H2", &[("H", 2)]));
        if with_h2o {
            t.push_str(&record("H2O", &[("H", 2), ("O", 1)]));
        }
        if with_ar {
            t.push_str(&record("AR", &[("AR", 1)]));
        }
        t.push_str("END\n");
        t
    }

    const GLOBAL: &str = "ELEMENTS H O N END\nSPECIES H2 O2 H2O N2 END\nREACTIONS\n\
        2H2 + O2 => 2H2O   1.0E+10 0.0 10000.0\nEND\n";
    const REVERSIBLE: &str = "ELEMENTS H O N END\nSPECIES H2 O2 H2O N2 END\nREACTIONS\n\
        2H2 + O2 <=> 2H2O   1.0E+10 0.0 10000.0\nEND\n";

    /// A temp case directory holding `files`.
    fn temp_case(tag: &str, files: &[(&str, &str)]) -> PathBuf {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("case_chem_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        for (f, text) in files {
            let p = d.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        }
        d
    }

    /// Every key of the three blocks set to a value that is not its default.
    const EVERY: &str = r#"
        "species": {
            "names": ["H2", "O2", "H2O", "N2"], "inert": "N2",
            "transport": { "model": "lewis", "Le": { "H2": 0.3, "H2O": 0.8 }, "Sct": 0.9 },
            "initial": { "H2": 0.02, "O2": 0.22, "H2O": 0.01 },
            "patches": [
                { "match": "inlet", "Y": { "H2": { "type": "fixedValue", "value": 0.03 },
                    "O2": { "type": "fixedValue", "value": 0.23 },
                    "H2O": { "type": "zeroGradient" } } },
                { "match": "outlet", "Y": { "H2": { "type": "inletOutlet", "inletValue": 0.0 } } }
            ]
        },
        "chemistry": { "mechanism": "mech.inp", "thermo": "therm.dat", "integrator": "ros3",
            "rtol": 1e-6, "atol": 1e-12, "splitting": "strang" },
        "combustion": { "model": "laminar" }"#;

    fn case_text(blocks: &str) -> String {
        format!(
            r#"{{
                "name": "chemTest",
                "mesh": {{
                    "kind": "cartesian",
                    "bounds": {{ "min": [0,0,0], "max": [1,1,1] }},
                    "cells": [4, 2, 2],
                    "boundaries": {{
                        "xmin": "inlet", "xmax": "outlet", "ymin": "ya",
                        "ymax": "yb", "zmin": "za", "zmax": "zb"
                    }}
                }},
                "physics": {{
                    "gravity": [0,0,0],
                    "fluid": {{ "nu": 1e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
                    "buoyancy": "densityRatio"
                }},
                "patches": [
                    {{ "match": "inlet", "kind": "inlet", "U": {{ "type": "fixedValue", "value": [1,0,0] }} }},
                    {{ "match": "outlet", "kind": "open" }},
                    {{ "match": ".*", "kind": "wall" }}
                ],
                "initial": {{ "U": [0,0,0], "p": 0.0 }},
                "numerics": {{
                    "algorithm": {{ "kind": "SIMPLE" }},
                    "ddt": "steadyState",
                    "div": {{ "default": "Gauss upwind" }},
                    "grad": "Gauss linear",
                    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
                    "solvers": []
                }},
                "run": {{ "endTime": 1.0, "deltaT": 1.0 }}{blocks}
            }}"#
        )
    }

    fn lower(blocks: &str) -> Result<LoweredCase> {
        read_case_jsonc_str(&case_text(blocks), "chemTest").and_then(|c| c.lower())
    }

    fn refuses<T: std::fmt::Debug>(r: Result<T>, key: &str) {
        match r {
            Err(Error::Refused(m)) => assert!(m.contains(key), "the refusal does not name {key}: {m}"),
            other => panic!("{key}: expected a refusal, got {other:?}"),
        }
    }

    /// The three blocks from JSON text (`co` may be empty), lowered with the
    /// JSONC route's boundary `inlet` (inlet), `outlet` (open), `w` (wall).
    fn lb(sp: &str, ch: &str, co: &str, mixing: Option<MixingKind>) -> Result<Option<LoweredChem>> {
        let sp: Option<JsonSpecies> = (!sp.is_empty()).then(|| serde_json::from_str(sp).unwrap());
        let ch: Option<JsonChemistry> = (!ch.is_empty()).then(|| serde_json::from_str(ch).unwrap());
        let co: Option<JsonCombustion> = (!co.is_empty()).then(|| serde_json::from_str(co).unwrap());
        let rules: Vec<JsonPatchRule> = serde_json::from_str(
            r#"[ { "match": "inlet", "kind": "inlet", "U": { "type": "fixedValue", "value": [1,0,0] } },
                 { "match": "outlet", "kind": "open" }, { "match": ".*", "kind": "wall" } ]"#,
        )
        .unwrap();
        let names: Vec<String> = ["inlet", "outlet", "w"].iter().map(|s| s.to_string()).collect();
        let blocks = ChemBlocks { species: sp.as_ref(), chemistry: ch.as_ref(), combustion: co.as_ref() };
        lower_blocks(blocks, mixing, false, Some((&names, &rules)))
    }

    const SP: &str = r#"{ "names": ["H2", "O2", "H2O", "N2"], "inert": "N2",
        "initial": { "H2": 0.02, "O2": 0.22, "H2O": 0.0 },
        "patches": [ { "match": "inlet", "Y": { "H2": { "type": "fixedValue", "value": 0.03 },
            "O2": { "type": "fixedValue", "value": 0.23 }, "H2O": { "type": "zeroGradient" } } } ] }"#;
    const CH: &str = r#"{ "mechanism": "mech.inp", "thermo": "therm.dat" }"#;

    /// SPEC-LIT §137.7 `case_chem_lowers`: every key of the three blocks
    /// set to a non-default value is read back; the dictionary route equals
    /// the JSONC route; a case with the blocks survives a serde round trip;
    /// a case without them lowers to no chemistry; `load` reads the files.
    #[test]
    fn case_chem_lowers() {
        let l = lower(&format!(",{EVERY}")).expect("the chemistry case lowers");
        l.refuse_chemistry().expect_err("every driver refuses a chemistry case before CHR-12b");
        let c = l.chem.clone().expect("the blocks lower");
        let s = &c.species;
        assert_eq!(s.names, ["H2", "O2", "H2O", "N2"]);
        assert_eq!(s.inert, "N2");
        assert_eq!(s.le, [0.3, 1.0, 0.8, 1.0]);
        assert_eq!(s.sct, 0.9);
        let names: Vec<&str> = s.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["H2", "O2", "H2O"], "one field per solved species, in order");
        let h2 = &s.fields[0];
        assert_eq!(h2.internal_uniform, 0.02 as Scalar);
        assert_eq!(h2.boundary["inlet"].type_name, "fixedValue");
        assert_eq!(h2.boundary["inlet"].value, vec![0.03 as Scalar]);
        assert_eq!(h2.boundary["outlet"].type_name, "inletOutlet");
        assert_eq!(h2.boundary["outlet"].inlet_value, vec![0.0 as Scalar]);
        let o2 = &s.fields[1];
        assert_eq!(o2.boundary["outlet"].type_name, "inletOutlet", "the open default");
        assert_eq!(o2.boundary["outlet"].inlet_value, vec![0.22 as Scalar]);
        for w in ["ya", "yb", "za", "zb"] {
            assert_eq!(o2.boundary[w].type_name, "zeroGradient", "the wall default");
        }
        assert_eq!(s.fields[2].boundary["inlet"].type_name, "zeroGradient");
        let ch = &c.chemistry;
        assert_eq!(ch.mechanism, PathBuf::from("mech.inp"));
        assert_eq!(ch.thermo, PathBuf::from("therm.dat"));
        let d = ReactorOptions::default();
        assert_eq!(ch.reactor, ReactorOptions { method: Method::Ros3, rtol: 1e-6, atol_y: 1e-12, ..d });
        assert_eq!(ch.splitting, Splitting::Strang);
        assert_eq!(c.combustion, LoweredCombustion::Laminar);

        // The parcels' vapour may now name a species.
        let parcels = r#", "parcels": { "capacity": 64, "physics": "evaporating",
            "coupling": { "mass": "evaporation", "vapour": "H2O" },
            "injectors": [ { "position": [0.5, 0.5, 0.5], "massFlow": 1e-6 } ] }"#;
        let lp = lower(&format!(",{EVERY}{parcels}")).expect("a vapour in species.names lowers");
        assert_eq!(lp.parcels.expect("parcels").vapour.as_deref(), Some("H2O"));

        // Defaults, and the closures' keys.
        let m = lb(SP, CH, "", Some(MixingKind::None)).unwrap().unwrap();
        assert_eq!(m.species.le, [1.0; 4]);
        assert_eq!(m.species.sct, f64::from(crate::species::SpeciesCoeffs::default().sc_t));
        assert_eq!(m.chemistry.reactor, d);
        assert_eq!(m.chemistry.splitting, Splitting::Lie);
        let e = lb(SP, CH, r#"{ "model": "EDM", "A": 4.0, "B": 0.5 }"#, Some(MixingKind::Epsilon));
        assert_eq!(e.unwrap().unwrap().combustion, LoweredCombustion::Edm { a: 4.0, b: Some(0.5) });
        let e = lb(SP, CH, r#"{ "model": "EDC", "variant": 2005, "CD1": 0.134, "CD2": 0.4,
            "gammaMax": 0.9, "psrSpan": 10 }"#, Some(MixingKind::Omega));
        assert_eq!(
            e.unwrap().unwrap().combustion,
            LoweredCombustion::Edc { variant: EdcVariant::V2005, cd1: 0.134, cd2: 0.4, gamma_max: 0.9, psr_span: 10.0 }
        );
        let e = lb(SP, CH, r#"{ "model": "EDC", "variant": "1996" }"#, Some(MixingKind::Epsilon));
        assert_eq!(
            e.unwrap().unwrap().combustion,
            LoweredCombustion::Edc { variant: EdcVariant::V1989, cd1: 0.135, cd2: 0.50, gamma_max: 0.95, psr_span: 20.0 }
        );
        let e = lb(SP, CH, r#"{ "model": "PaSR", "tauMix": "integral", "tauChem": "gfr", "Cmix": 0.3 }"#, Some(MixingKind::Omega));
        assert_eq!(
            e.unwrap().unwrap().combustion,
            LoweredCombustion::Pasr { tau_mix: TauMix::Integral, tau_chem: TauChem::Gfr, c_mix: Some(0.3) }
        );
        let e = lb(SP, CH, r#"{ "model": "PaSR", "tauMix": "strain", "tauChem": "sfr" }"#, Some(MixingKind::Strain));
        assert_eq!(
            e.unwrap().unwrap().combustion,
            LoweredCombustion::Pasr { tau_mix: TauMix::Strain, tau_chem: TauChem::Sfr, c_mix: None }
        );

        // MixingKind by the turbulence model's name.
        let k = |kind, m| MixingKind::of_model(kind, m);
        assert_eq!(k(None, None), Some(MixingKind::None));
        assert_eq!(k(Some(TurbulenceKind::Ras), Some("kEpsilon")), Some(MixingKind::Epsilon));
        assert_eq!(k(Some(TurbulenceKind::Ras), Some("realizableKE")), Some(MixingKind::Epsilon));
        assert_eq!(k(Some(TurbulenceKind::Ras), Some("kOmegaSST")), Some(MixingKind::Omega));
        assert_eq!(k(Some(TurbulenceKind::Ras), Some("SpalartAllmaras")), Some(MixingKind::None));
        assert_eq!(k(Some(TurbulenceKind::Ras), Some("laminar")), Some(MixingKind::None));
        assert_eq!(k(Some(TurbulenceKind::Les), Some("Smagorinsky")), Some(MixingKind::Strain));
        assert_eq!(k(Some(TurbulenceKind::Ras), Some("v2f")), None);

        // The dictionary route equals the JSONC route (its fields are 0/).
        let dir = temp_case(
            "dict",
            &[
                (SPECIES_FILE, "thermoType { type heRhoThermo; }\nspecies (H2 O2 H2O N2);\ninertSpecie N2;\n\
                    speciesTransport { model lewis; Le { H2 0.3; H2O 0.8; } Sct 0.9; }\n"),
                (CHEMISTRY_FILE, "mechanism \"mech.inp\"; thermo \"therm.dat\"; integrator ros3;\n\
                    rtol 1e-6; atol 1e-12; splitting strang;\n"),
                (COMBUSTION_FILE, "combustionModel laminar;\n"),
                ("0/H2", ""),
                ("0/O2", ""),
                ("0/H2O", ""),
            ],
        );
        let dict = read_case_chem(&dir, Some(MixingKind::None)).unwrap().expect("the dictionaries state chemistry");
        let mut jsonc = c.clone();
        jsonc.species.fields.clear();
        assert_eq!(dict, jsonc, "the dictionary route equals the JSONC route");
        assert_eq!(dict_route_states_chemistry(&dir).unwrap(), Some(CHEMISTRY_FILE));
        std::fs::remove_file(dir.join("0/H2O")).unwrap();
        refuses(read_case_chem(&dir, Some(MixingKind::None)), "0/H2O is missing");
        let _ = std::fs::remove_dir_all(&dir);

        // Serde round trip of the case with all three blocks.
        let case = read_case_jsonc_str(&case_text(&format!(",{EVERY}")), "chemTest").unwrap();
        let back: JsonCase = serde_json::from_str(&serde_json::to_string(&case).unwrap()).unwrap();
        assert_eq!(back, case, "the blocks survive a serde round trip");

        // Absent blocks: no chemistry, and nothing serialised.
        let bare = lower("").expect("a case without the blocks lowers");
        assert!(bare.chem.is_none());
        bare.refuse_chemistry().expect("a case without the blocks is not refused");
        let text = serde_json::to_string(&read_case_jsonc_str(&case_text(""), "chemTest").unwrap()).unwrap();
        for key in ["species", "chemistry", "combustion"] {
            assert!(!text.contains(key), "an absent {key} block is not serialised");
        }

        // load(): the files are read, and the set matches the mechanism.
        let dir = temp_case("load", &[("therm.dat", &thermo_text(true, false)), ("mech.inp", GLOBAL)]);
        let mech = c.load(&dir).expect("the mechanism and thermo load");
        assert_eq!(mech.species().len(), 4);
        assert_eq!(mech.reactions().len(), 1);
        let edm = lb(SP, CH, r#"{ "model": "EDM", "A": 4.0 }"#, Some(MixingKind::Epsilon)).unwrap().unwrap();
        edm.load(&dir).expect("EDM takes one global reaction");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// SPEC-LIT §137.7 `case_chem_refusals`: every refusal of §137.2 and
    /// §134.1 this lowering owns, each naming its key.
    #[test]
    fn case_chem_refusals() {
        let mix = Some(MixingKind::Epsilon);
        let sp = |patch: &str| SP.replace(r#""inert": "N2","#, patch);
        // species
        refuses(lb("", CH, "", mix), "chemistry");
        refuses(lb("", "", r#"{ "model": "laminar" }"#, mix), "combustion");
        refuses(lb(r#"{ "names": ["N2"], "inert": "N2" }"#, CH, "", mix), "species.names");
        refuses(lb(r#"{ "names": ["N2", "N2"], "inert": "N2" }"#, CH, "", mix), "species.names");
        refuses(lb(&sp(""), CH, "", mix), "species.inert");
        refuses(lb(&sp(r#""inert": "AR","#), CH, "", mix), "species.inert");
        refuses(lb(&sp(r#""inert": "N2", "transport": { "model": "mixtureAveraged" },"#), CH, "", mix), "species.transport.model");
        refuses(lb(&sp(r#""inert": "N2", "transport": { "model": "mixtureAveraged" },"#), CH, "", mix), "no Lennard-Jones constants (SPEC-LIT §133.18)");
        refuses(lb(&sp(r#""inert": "N2", "transport": { "model": "fickian" },"#), CH, "", mix), "species.transport.model");
        refuses(lb(&sp(r#""inert": "N2", "transport": { "Le": { "AR": 1.0 } },"#), CH, "", mix), "species.transport.Le.AR");
        refuses(lb(&sp(r#""inert": "N2", "transport": { "Le": { "H2": 0.0 } },"#), CH, "", mix), "species.transport.Le.H2");
        refuses(lb(&sp(r#""inert": "N2", "transport": { "Sct": -1.0 },"#), CH, "", mix), "species.transport.Sct");
        let init = |i: &str| SP.replace(r#""initial": { "H2": 0.02, "O2": 0.22, "H2O": 0.0 }"#, i);
        refuses(lb(&init(r#""initial": { "H2": 0.02, "O2": 0.22 }"#), CH, "", mix), "species.initial");
        refuses(lb(&init(r#""initial": { "H2": 0.02, "O2": 0.22, "H2O": 0.0, "N2": 0.76 }"#), CH, "", mix), "species.initial.N2");
        refuses(lb(&init(r#""initial": { "H2": 0.02, "O2": 1.5, "H2O": 0.0 }"#), CH, "", mix), "species.initial.O2");
        refuses(lb(&init(r#""initial": { "H2": 0.6, "O2": 0.5, "H2O": 0.0 }"#), CH, "", mix), "species.initial");
        refuses(lb(&init(r#""initial": { "H2": 0.02, "O2": 0.22, "H2O": 0.0, "AR": 0.0 }"#), CH, "", mix), "species.initial.AR");
        let pat = |y: &str| SP.replace(r#""H2O": { "type": "zeroGradient" }"#, y);
        refuses(lb(&pat(r#""H2O": { "type": "zeroGradient" }, "AR": { "type": "zeroGradient" }"#), CH, "", mix), "species.patches[0].Y.AR");
        refuses(lb(&pat(r#""H2O": { "type": "zeroGradient" }, "N2": { "type": "zeroGradient" }"#), CH, "", mix), "species.patches[0].Y.N2");
        {
            // SPEC-LIT §133.15 decision 4.7: a temperature condition is not a
            // SpeciesBc, so the reader refuses it, naming the accepted types.
            let e = serde_json::from_str::<JsonSpecies>(&pat(r#""H2O": { "type": "fixedFluxTemperature", "q": 1.0 }"#))
                .expect_err("a temperature condition on Y is a parse error")
                .to_string();
            assert!(e.contains("fixedFluxTemperature") && e.contains("uniformFixedValue"), "{e}");
        }
        refuses(lb(&pat(r#""H2O": { "type": "fixedValue", "value": -0.1 }"#), CH, "", mix), "species.patches[0].Y.H2O");
        refuses(lb(&pat(r#""X": { "type": "zeroGradient" }"#), CH, "", mix), "species.patches[0].Y.X");
        refuses(lb(&SP.replace(r#", "H2O": { "type": "zeroGradient" }"#, ""), CH, "", mix), "\"H2O\" on it");
        {
            let spj: JsonSpecies = serde_json::from_str(SP).unwrap();
            let chj: JsonChemistry = serde_json::from_str(CH).unwrap();
            let b = ChemBlocks { species: Some(&spj), chemistry: Some(&chj), combustion: None };
            refuses(lower_blocks(b, mix, true, None), "physics.compressible");
        }
        refuses(lower(&format!(",{}", EVERY.replace("\"inert\": \"N2\",", ""))).map(|_| ()), "species.inert");
        // chemistry
        refuses(lb(SP, "", "", mix), "chemistry");
        refuses(lb(SP, r#"{ "thermo": "t" }"#, "", mix), "chemistry.mechanism");
        refuses(lb(SP, r#"{ "mechanism": "m" }"#, "", mix), "chemistry.thermo");
        refuses(lb(SP, r#"{ "mechanism": "m", "thermo": "t", "transport": "tran.dat" }"#, "", mix), "chemistry.transport");
        refuses(lb(SP, r#"{ "mechanism": "m", "thermo": "t", "integrator": "ros4" }"#, "", mix), "chemistry.integrator");
        refuses(lb(SP, r#"{ "mechanism": "m", "thermo": "t", "integrator": "euler" }"#, "", mix), "chemistry.integrator");
        refuses(lb(SP, r#"{ "mechanism": "m", "thermo": "t", "rtol": 0 }"#, "", mix), "chemistry.rtol");
        {
            // A message with no section of its own takes the tag (docs/17 A159).
            let Err(Error::Refused(msg)) = lb(SP, r#"{ "mechanism": "m", "thermo": "t", "rtol": 0 }"#, "", mix)
            else {
                panic!("chemistry.rtol: expected a refusal")
            };
            assert!(msg.ends_with("(SPEC-LIT §137.2, §137.7)"), "{msg}");
        }
        refuses(lb(SP, r#"{ "mechanism": "m", "thermo": "t", "atol": -1e-9 }"#, "", mix), "chemistry.atol");
        refuses(lb(SP, r#"{ "mechanism": "m", "thermo": "t", "splitting": "godunov" }"#, "", mix), "chemistry.splitting");
        // combustion against MixingRate (§134.1)
        refuses(lb(SP, CH, r#"{ "model": "flamelet" }"#, mix), "combustion.model");
        for co in [r#"{ "model": "EDM", "A": 4 }"#, r#"{ "model": "EDC", "variant": 1989 }"#,
                   r#"{ "model": "PaSR", "tauMix": "kolmogorov", "tauChem": "sfr" }"#] {
            refuses(lb(SP, CH, co, Some(MixingKind::None)), "MixingRate::None");
            refuses(lb(SP, CH, co, None), "combustion.model");
        }
        refuses(lb(SP, CH, r#"{ "model": "EDM", "A": 4 }"#, Some(MixingKind::Strain)), "MixingRate::Strain");
        refuses(lb(SP, CH, r#"{ "model": "EDC", "variant": 1989 }"#, Some(MixingKind::Strain)), "MixingRate::Strain");
        // the closures' own keys
        refuses(lb(SP, CH, r#"{ "model": "EDM" }"#, mix), "combustion.A");
        refuses(lb(SP, CH, r#"{ "model": "EDM", "A": 0 }"#, mix), "combustion.A");
        refuses(lb(SP, CH, r#"{ "model": "EDM", "A": 4, "B": -1 }"#, mix), "combustion.B");
        refuses(lb(SP, CH, r#"{ "model": "laminar", "A": 4 }"#, mix), "combustion.A");
        refuses(lb(SP, CH, r#"{ "model": "EDM", "A": 4, "variant": 1989 }"#, mix), "combustion.variant");
        refuses(lb(SP, CH, r#"{ "model": "EDC" }"#, mix), "combustion.variant");
        refuses(lb(SP, CH, r#"{ "model": "EDC", "variant": "batch" }"#, mix), "combustion.variant");
        refuses(lb(SP, CH, r#"{ "model": "EDC", "variant": "2010" }"#, mix), "combustion.variant");
        refuses(lb(SP, CH, r#"{ "model": "EDC", "variant": 1989, "CD1": 0 }"#, mix), "combustion.CD1");
        refuses(lb(SP, CH, r#"{ "model": "EDC", "variant": 1989, "CD2": -1 }"#, mix), "combustion.CD2");
        refuses(lb(SP, CH, r#"{ "model": "EDC", "variant": 1989, "gammaMax": 1.0 }"#, mix), "combustion.gammaMax");
        refuses(lb(SP, CH, r#"{ "model": "EDC", "variant": 1989, "psrSpan": 0 }"#, mix), "combustion.psrSpan");
        refuses(lb(SP, CH, r#"{ "model": "EDC", "variant": 1989, "Cmix": 1 }"#, mix), "combustion.Cmix");
        refuses(lb(SP, CH, r#"{ "model": "PaSR", "tauChem": "sfr" }"#, mix), "combustion.tauMix");
        refuses(lb(SP, CH, r#"{ "model": "PaSR", "tauMix": "batchelor", "tauChem": "sfr" }"#, mix), "combustion.tauMix");
        refuses(lb(SP, CH, r#"{ "model": "PaSR", "tauMix": "kolmogorov" }"#, mix), "combustion.tauChem");
        refuses(lb(SP, CH, r#"{ "model": "PaSR", "tauMix": "kolmogorov", "tauChem": "batchelor" }"#, mix), "combustion.tauChem");
        refuses(lb(SP, CH, r#"{ "model": "PaSR", "tauMix": "integral", "tauChem": "sfr" }"#, mix), "combustion.Cmix");
        refuses(lb(SP, CH, r#"{ "model": "PaSR", "tauMix": "geometric", "tauChem": "sfr", "Cmix": 1 }"#, mix), "combustion.Cmix");
        refuses(lb(SP, CH, r#"{ "model": "PaSR", "tauMix": "strain", "tauChem": "sfr" }"#, mix), "combustion.tauMix");
        refuses(lb(SP, CH, r#"{ "model": "PaSR", "tauMix": "kolmogorov", "tauChem": "sfr" }"#, Some(MixingKind::Strain)), "combustion.tauMix");
        // an unknown key, on both routes
        assert!(serde_json::from_str::<JsonCombustion>(r#"{ "model": "EDM", "C": 1 }"#).is_err());
        let dir = temp_case("unknown", &[(CHEMISTRY_FILE, "chemistry on;\n")]);
        refuses(read_case_chem(&dir, mix), "chemistry");
        let _ = std::fs::remove_dir_all(&dir);
        let dir = temp_case("reactions", &[(REACTIONS_FILE, "reactions {}\n")]);
        refuses(read_case_chem(&dir, mix), REACTIONS_FILE);
        let _ = std::fs::remove_dir_all(&dir);
        let dir = temp_case("inertonly", &[(SPECIES_FILE, "inertSpecie N2;\n")]);
        refuses(read_case_chem(&dir, mix), "inertSpecie");
        let _ = std::fs::remove_dir_all(&dir);
        // the driver seam of the dictionary route
        for f in [CHEMISTRY_FILE, COMBUSTION_FILE, REACTIONS_FILE] {
            let dir = temp_case("seam", &[("constant/polyMesh/owner", ""), (f, "model laminar;\n")]);
            refuses(crate::io::case::read_case_controls(&dir).map(|_| ()), f);
            let _ = std::fs::remove_dir_all(&dir);
        }
        let dir = temp_case("seam", &[("constant/polyMesh/owner", ""), (SPECIES_FILE, "species (H2 N2);\n")]);
        refuses(crate::io::case::read_case_controls(&dir).map(|_| ()), "CHR-12b");
        let _ = std::fs::remove_dir_all(&dir);

        // the file-dependent refusals of load()
        let ok = lb(SP, CH, "", mix).unwrap().unwrap();
        let dir = temp_case("nothermo", &[("therm.dat", &thermo_text(false, false)), ("mech.inp", GLOBAL)]);
        // §129's own refusal, naming the mechanism file and the line.
        match ok.load(&dir) {
            Err(Error::Parse { path, msg }) => {
                assert!(path.ends_with("mech.inp") && msg.contains("line 2") && msg.contains("H2O"), "{path}: {msg}")
            }
            other => panic!("a mechanism species missing in thermo: expected §129's refusal, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
        let dir = temp_case("ar", &[("therm.dat", &thermo_text(true, true)), ("mech.inp", GLOBAL)]);
        // The dictionary route's lowering (no fields), so a set can differ.
        let with = |names: &str| {
            let spj: JsonSpecies =
                serde_json::from_str(&format!(r#"{{ "names": {names}, "inert": "N2" }}"#)).unwrap();
            let chj: JsonChemistry = serde_json::from_str(CH).unwrap();
            let b = ChemBlocks { species: Some(&spj), chemistry: Some(&chj), combustion: None };
            lower_blocks(b, mix, false, None).unwrap().unwrap()
        };
        refuses(with(r#"["H2", "O2", "H2O", "N2", "XE"]"#).load(&dir), "\"XE\" is not in the thermo set");
        refuses(with(r#"["H2", "O2", "H2O", "N2", "AR"]"#).load(&dir), "\"AR\" is not a species of the mechanism");
        refuses(with(r#"["H2", "O2", "N2"]"#).load(&dir), "the mechanism's species \"H2O\"");
        let _ = std::fs::remove_dir_all(&dir);
        let dir = temp_case("rev", &[("therm.dat", &thermo_text(true, false)), ("mech.inp", REVERSIBLE)]);
        let edm = lb(SP, CH, r#"{ "model": "EDM", "A": 4 }"#, mix).unwrap().unwrap();
        refuses(edm.load(&dir), "EDM with the reaction");
        ok.load(&dir).expect("laminar takes a reversible mechanism");
        let _ = std::fs::remove_dir_all(&dir);
        let dir = temp_case("missing", &[]);
        assert!(matches!(ok.load(&dir), Err(Error::Config(m)) if m.contains("chemistry.thermo")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// SPEC-LIT §133.13's fixture: a non-reacting three-member set on
    /// [`case_text`]'s boundary (`inlet` is an inlet, so both solved
    /// members state a condition there).
    const MIX: &str = r#""species": { "names": ["NH3", "H2O", "AIR"], "inert": "AIR",
        "W": { "NH3": 0.017031, "H2O": 0.018015, "AIR": 0.0289647 },
        "transport": { "D": { "NH3": 2.0e-5 }, "Sc": { "H2O": 0.6 }, "Sct": 0.9 },
        "initial": { "NH3": 0.1, "H2O": 0.0 },
        "patches": [ { "match": "inlet", "Y": { "NH3": { "type": "fixedValue", "value": 1.0 },
            "H2O": { "type": "zeroGradient" } } } ] }"#;

    /// [`MIX`] with one edit, lowered through the JSONC route.
    fn mixed(from: &str, to: &str) -> Result<LoweredCase> {
        assert!(MIX.contains(from), "the fixture holds {from}");
        lower(&format!(",{}", MIX.replace(from, to)))
    }

    /// A refusal naming `key` and §133.13.
    fn refuses13<T>(r: Result<T>, key: &str) {
        match r {
            Err(Error::Refused(m)) => {
                assert!(m.contains(key) && m.contains("133.13"), "the refusal does not name {key} and 133.13: {m}")
            }
            Err(e) => panic!("{key}: expected a refusal, got {e:?}"),
            Ok(_) => panic!("{key}: expected a refusal, got Ok"),
        }
    }

    /// A thermo file holding NH3 and H2O, for `species.thermo`.
    fn mix_thermo() -> String {
        format!(
            "THERMO ALL\n   200.000  1000.000  6000.000\n{}{}END\n",
            record("NH3", &[("N", 1), ("H", 3)]),
            record("H2O", &[("H", 2), ("O", 1)])
        )
    }

    /// SPEC-LIT §133.13 `case_chem_mixture_lowers`: a species block without
    /// chemistry lowers to the mixture; every key is read back bit for bit;
    /// `W` resolves from the case or from `species.thermo`.
    #[test]
    fn case_chem_mixture_lowers() {
        let l = lower(&format!(",{MIX}")).expect("the mixture case lowers");
        assert!(l.chem.is_none(), "no chemistry block, no reacting case");
        let x = l.mixture.clone().expect("the mixture lowers");
        assert_eq!(x.names, ["NH3", "H2O", "AIR"]);
        assert_eq!(x.inert, "AIR");
        let w: Vec<(&str, u64)> = x.w.iter().map(|(n, v)| (n.as_str(), v.to_bits())).collect();
        assert_eq!(
            w,
            [("AIR", 0.0289647f64.to_bits()), ("H2O", 0.018015f64.to_bits()), ("NH3", 0.017031f64.to_bits())]
        );
        assert_eq!(x.thermo, None);
        assert_eq!(x.diffusivity, [MemberDiffusivity::D(2.0e-5), MemberDiffusivity::Sc(0.6)]);
        assert_eq!(x.sct, 0.9);
        let names: Vec<&str> = x.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["NH3", "H2O"], "one field per solved member, in order");
        assert_eq!(x.fields[0].internal_uniform, 0.1 as Scalar);
        assert_eq!(x.fields[0].boundary["inlet"].type_name, "fixedValue");
        assert_eq!(x.fields[0].boundary["inlet"].value, vec![1.0 as Scalar]);
        assert_eq!(x.fields[1].boundary["inlet"].type_name, "zeroGradient");
        assert_eq!(x.fields[0].boundary["outlet"].type_name, "inletOutlet", "the open default");
        assert_eq!(MemberDiffusivity::Sc(0.6).d(1.5e-5).to_bits(), (1.5e-5f64 / 0.6).to_bits());
        assert_eq!(MemberDiffusivity::D(2.0e-5).d(1.5e-5).to_bits(), 2.0e-5f64.to_bits());
        let mm = x.molar_masses(&std::env::temp_dir()).expect("every member has W");
        let bits = |v: &[(String, f64)]| -> Vec<(String, u64)> { v.iter().map(|(n, w)| (n.clone(), w.to_bits())).collect() };
        assert_eq!(
            bits(&mm.solved),
            bits(&[("NH3".to_string(), 0.017031), ("H2O".to_string(), 0.018015)])
        );
        assert_eq!((mm.inert.0.as_str(), mm.inert.1.to_bits()), ("AIR", 0.0289647f64.to_bits()));
        match l.refuse_chemistry() {
            Err(Error::Refused(m)) => assert!(m.contains("species") && m.contains("133.13"), "{m}"),
            other => panic!("every other driver refuses a mixture case: {other:?}"),
        }
        // Sct absent: §19's default.
        let d = mixed(r#", "Sct": 0.9"#, "").unwrap().mixture.unwrap();
        assert_eq!(d.sct, f64::from(crate::species::SpeciesCoeffs::default().sc_t));

        // species.thermo carries the members species.W does not state.
        let dir = temp_case("mixthermo", &[("therm.dat", &mix_thermo())]);
        let t = mixed(
            r#""W": { "NH3": 0.017031, "H2O": 0.018015, "AIR": 0.0289647 },"#,
            r#""W": { "AIR": 0.0289647 }, "thermo": "therm.dat","#,
        )
        .unwrap()
        .mixture
        .unwrap();
        assert_eq!(t.thermo.as_deref(), Some("therm.dat"));
        let tm = t.molar_masses(&dir).expect("the thermo file carries NH3 and H2O");
        let tp = dir.join("therm.dat");
        let set = ThermoSet::read_chemkin(&mix_thermo(), &tp.display().to_string(), P_ATM, &ElementTable::standard()).unwrap();
        let w_of = |n: &str| set.species()[set.index_of(n).unwrap()].molar_mass;
        assert_eq!(tm.solved[0].0, "NH3");
        assert_eq!(tm.solved[0].1.to_bits(), w_of("NH3").to_bits());
        assert_eq!(tm.solved[1].1.to_bits(), w_of("H2O").to_bits());
        assert_eq!(tm.inert.1.to_bits(), 0.0289647f64.to_bits());
        println!("  [133.13] thermo W: NH3 {} H2O {} kg/mol", w_of("NH3"), w_of("H2O"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// SPEC-LIT §133.13 `case_chem_mixture_refusals`: R1-R18, each naming its
    /// key and §133.13.
    #[test]
    fn case_chem_mixture_refusals() {
        let mix = Some(MixingKind::Epsilon);
        // R1-R4: the mixture keys beside a chemistry block, through `lb` and
        // through the JSONC route.
        let inert = r#""inert": "N2","#;
        let sct = r#""Sct": 0.9 }"#;
        for (key, sp_edit, every_edit) in [
            ("species.W", r#""inert": "N2", "W": { "N2": 0.028 },"#, (inert, r#""inert": "N2", "W": { "N2": 0.028 },"#)),
            ("species.thermo", r#""inert": "N2", "thermo": "t.dat","#, (inert, r#""inert": "N2", "thermo": "t.dat","#)),
            ("species.transport.D", r#""inert": "N2", "transport": { "D": { "H2": 1e-5 } },"#, (sct, r#""Sct": 0.9, "D": { "H2": 1e-5 } }"#)),
            ("species.transport.Sc", r#""inert": "N2", "transport": { "Sc": { "H2": 0.7 } },"#, (sct, r#""Sct": 0.9, "Sc": { "H2": 0.7 } }"#)),
        ] {
            refuses13(lb(&SP.replace(inert, sp_edit), CH, "", mix), key);
            refuses13(lower(&format!(",{}", EVERY.replace(every_edit.0, every_edit.1))), key);
        }
        // R5, R6: the route table.
        refuses13(lower(&format!(r#",{MIX}, "combustion": {{ "model": "laminar" }}"#)), "combustion");
        {
            let spj: JsonSpecies = serde_json::from_str(&MIX["\"species\": ".len()..]).unwrap();
            let b = ChemBlocks { species: Some(&spj), chemistry: None, combustion: None };
            refuses13(lower_species_route(b, mix, true, None), "physics.compressible");
        }
        let w = r#""AIR": 0.0289647 }"#;
        // R7-R9: species.W's entries.
        refuses13(mixed(w, r#""AIR": 0.0289647, "XE": 0.02 }"#), "species.W");
        {
            // One SPEC-LIT tag per message (docs/17 A159).
            let Err(Error::Refused(msg)) = mixed(w, r#""AIR": 0.0289647, "XE": 0.02 }"#) else {
                panic!("R7: expected a refusal")
            };
            assert_eq!(msg.matches("SPEC-LIT").count(), 1, "{msg}");
        }
        refuses13(mixed(r#""NH3": 0.017031,"#, r#""NH3": 0.0,"#), "species.W");
        refuses13(mixed(r#""NH3": 0.017031,"#, r#""NH3": -1.0,"#), "species.W");
        refuses13(mixed(r#""NH3": 0.017031,"#, r#""NH3": 17.031,"#), "kg/mol");
        refuses13(mixed(r#""NH3": 0.017031,"#, r#""NH3": 5e-4,"#), "species.W");
        // R10, R11: the reacting route's transport keys.
        refuses13(mixed(sct, r#""Sct": 0.9, "Le": { "NH3": 1.0 } }"#), "species.transport.Le");
        refuses13(mixed(sct, r#""Sct": 0.9, "Le": { "NH3": 1.0 } }"#), "Sc");
        refuses13(mixed(sct, r#""Sct": 0.9, "model": "lewis" }"#), "species.transport.model");
        // R12, R13: one source of W per member.
        refuses13(mixed(r#""NH3": 0.017031,"#, ""), "species.W");
        let dir = temp_case("mixboth", &[("therm.dat", &mix_thermo())]);
        let both = mixed(
            r#""W": { "NH3": 0.017031, "H2O": 0.018015, "AIR": 0.0289647 },"#,
            r#""W": { "NH3": 0.017031, "AIR": 0.0289647 }, "thermo": "therm.dat","#,
        )
        .unwrap()
        .mixture
        .unwrap();
        refuses13(both.molar_masses(&dir), "species.W");
        let _ = std::fs::remove_dir_all(&dir);
        // R14-R17: D or Sc, exactly one per solved member.
        refuses13(mixed(r#""D": { "NH3": 2.0e-5 }, "#, ""), "species.transport");
        refuses13(mixed(r#""transport": { "D": { "NH3": 2.0e-5 }, "Sc": { "H2O": 0.6 }, "Sct": 0.9 },"#, ""), "species.transport");
        refuses13(mixed(r#""Sc": { "H2O": 0.6 }"#, r#""Sc": { "H2O": 0.6, "NH3": 0.7 }"#), "species.transport.D");
        refuses13(mixed(r#""D": { "NH3": 2.0e-5 }"#, r#""D": { "NH3": 2.0e-5, "AIR": 2.0e-5 }"#), "species.transport.D");
        refuses13(mixed(r#""Sc": { "H2O": 0.6 }"#, r#""Sc": { "H2O": 0.6, "AIR": 0.7 }"#), "species.transport.Sc");
        refuses13(mixed(r#""D": { "NH3": 2.0e-5 }"#, r#""D": { "NH3": 0.0 }"#), "species.transport.D");
        refuses13(mixed(r#""Sc": { "H2O": 0.6 }"#, r#""Sc": { "H2O": -1.0 }"#), "species.transport.Sc");
        // R18: parcels beside a mixture.
        let parcels = r#", "parcels": { "capacity": 64,
            "injectors": [ { "position": [0.5, 0.5, 0.5], "massFlow": 1e-6 } ] }"#;
        refuses13(lower(&format!(",{MIX}{parcels}")), "parcels");
    }

    /// [`MIX`]'s transport entry, which the SPEC-LIT §133.18 fixtures replace.
    const MIX_TRANSPORT: &str = r#""transport": { "D": { "NH3": 2.0e-5 }, "Sc": { "H2O": 0.6 }, "Sct": 0.9 },"#;
    /// `mixtureAveraged` with every member's constants: NH3's and AIR's are
    /// Svehla 1962 (NASA TR R-132, Table I(a)); H2O's are this test's inputs.
    const MA: &str = r#""transport": { "model": "mixtureAveraged", "Sct": 0.9,
            "lennardJones": { "NH3": { "sigma": 2.9, "epsilonOverK": 558.3 },
                              "H2O": { "sigma": 2.641, "epsilonOverK": 809.1 },
                              "AIR": { "sigma": 3.711, "epsilonOverK": 78.6 } } },"#;

    /// [`MIX`] with [`MA`] in place of its transport, with one edit of `MA`.
    fn mixed_ma(from: &str, to: &str) -> Result<LoweredCase> {
        assert!(MA.contains(from), "the fixture holds {from}");
        mixed(MIX_TRANSPORT, &MA.replace(from, to))
    }

    /// A refusal naming `key` and §133.18.
    fn refuses18<T>(r: Result<T>, key: &str) {
        match r {
            Err(Error::Refused(m)) => {
                assert!(m.contains(key) && m.contains("133.18"), "the refusal does not name {key} and 133.18: {m}")
            }
            Err(e) => panic!("{key}: expected a refusal, got {e:?}"),
            Ok(_) => panic!("{key}: expected a refusal, got Ok"),
        }
    }

    /// **L4 (SPEC-LIT §133.18).** `mixtureAveraged` lowers every member's
    /// constants in `names` order bit for bit and every solved member to
    /// `MixtureAveraged` with `d(nu) == 0`; the block survives a serde round
    /// trip; the case without the keys lowers as before (no constants, and
    /// nothing new serialised).
    #[test]
    fn case_chem_mixture_averaged_lowers() {
        let x = mixed(MIX_TRANSPORT, MA).expect("the mixture-averaged case lowers").mixture.expect("the mixture");
        let ma = x.mixture_averaged.clone().expect("mixtureAveraged lowers its constants");
        let got: Vec<(String, u64, u64)> =
            ma.iter().map(|(n, lj)| (n.clone(), lj.sigma_angstrom.to_bits(), lj.epsilon_over_k.to_bits())).collect();
        let want: Vec<(String, u64, u64)> = [("NH3", 2.9f64, 558.3f64), ("H2O", 2.641, 809.1), ("AIR", 3.711, 78.6)]
            .iter()
            .map(|(n, s, e)| (n.to_string(), s.to_bits(), e.to_bits()))
            .collect();
        assert_eq!(got, want, "every member, in names order");
        assert_eq!(x.diffusivity, [MemberDiffusivity::MixtureAveraged; 2]);
        assert_eq!(MemberDiffusivity::MixtureAveraged.d(1.5e-5).to_bits(), 0.0f64.to_bits());
        assert_eq!(x.sct, 0.9);
        let body = MIX.replace(MIX_TRANSPORT, MA);
        let sp: JsonSpecies = serde_json::from_str(&body["\"species\": ".len()..]).expect("parses");
        assert_eq!(sp.transport.as_ref().expect("transport").lennard_jones.len(), 3);
        let back: JsonSpecies = serde_json::from_str(&serde_json::to_string(&sp).unwrap()).unwrap();
        assert_eq!(back, sp, "a serde round trip");
        // Without the keys: no constants, and the block serialises without them.
        let plain = lower(&format!(",{MIX}")).unwrap().mixture.unwrap();
        assert_eq!(plain.mixture_averaged, None);
        let spj: JsonSpecies = serde_json::from_str(&MIX["\"species\": ".len()..]).unwrap();
        assert!(!serde_json::to_string(&spj).unwrap().contains("lennardJones"));
    }

    /// **L5 (SPEC-LIT §133.18).** R37-R44, each naming its key and §133.18.
    #[test]
    fn case_chem_mixture_averaged_refusals() {
        let m = r#""model": "mixtureAveraged", "#;
        // R37: another model on the mixture route.
        refuses18(mixed_ma(m, r#""model": "lewis", "#), "species.transport.model");
        refuses18(mixed_ma(m, r#""model": "fickian", "#), "\"mixtureAveraged\"");
        // R38: lennardJones without mixtureAveraged.
        refuses18(mixed_ma(m, r#""D": { "NH3": 2.0e-5 }, "Sc": { "H2O": 0.6 }, "#), "species.transport.lennardJones");
        // R39: a member without constants, the inert one included.
        let h2o = r#""H2O": { "sigma": 2.641, "epsilonOverK": 809.1 },"#;
        refuses18(mixed_ma(h2o, ""), "\"H2O\"");
        refuses18(mixed_ma(h2o, ""), "R-132");
        let air = r#",
                              "AIR": { "sigma": 3.711, "epsilonOverK": 78.6 }"#;
        refuses18(mixed_ma(air, ""), "\"AIR\"");
        // R40: not a member.
        refuses18(mixed_ma(h2o, &format!(r#"{h2o} "XE": {{ "sigma": 4.0, "epsilonOverK": 200.0 }},"#)), "species.transport.lennardJones.XE");
        // R41: sigma and epsilonOverK finite and above zero.
        refuses18(mixed_ma(r#""sigma": 2.9,"#, r#""sigma": 0.0,"#), "species.transport.lennardJones.NH3.sigma");
        refuses18(mixed_ma(r#""epsilonOverK": 78.6"#, r#""epsilonOverK": -1.0"#), "species.transport.lennardJones.AIR.epsilonOverK");
        // R42: two diffusion models.
        refuses18(mixed_ma(m, &format!(r#"{m}"D": {{ "NH3": 2.0e-5 }}, "#)), "species.transport.D");
        refuses18(mixed_ma(m, &format!(r#"{m}"Sc": {{ "H2O": 0.6 }}, "#)), "species.transport.Sc");
        // R43: species.cp beside mixtureAveraged.
        let cp = r#""transport": { "model": "mixtureAveraged","#;
        refuses18(
            mixed_ma(cp, &format!(r#""cp": {{ "NH3": 2175.0, "H2O": 1864.0, "AIR": 1006.0 }}, {cp}"#)),
            "species.cp",
        );
        // R44: lennardJones beside a chemistry block.
        let lj = r#""inert": "N2", "transport": { "lennardJones": { "N2": { "sigma": 3.798, "epsilonOverK": 71.4 } } },"#;
        refuses18(lb(&SP.replace(r#""inert": "N2","#, lj), CH, "", Some(MixingKind::Epsilon)), "species.transport.lennardJones");
    }

    /// SPEC-LIT §133.14's two-member fixture: NH3 solved, AIR inert.
    const MIX2: &str = r#""species": { "names": ["NH3", "AIR"], "inert": "AIR",
        "W": { "NH3": 0.017031, "AIR": 0.0289647 },
        "transport": { "D": { "NH3": 2.0e-5 } },
        "initial": { "NH3": 0.0 },
        "patches": [ { "match": "inlet", "Y": { "NH3": { "type": "fixedValue", "value": 1.0 } } } ] }"#;

    /// [`MIX2`] with one edit, lowered through the JSONC route.
    fn mixed2(from: &str, to: &str) -> Result<LoweredCase> {
        assert!(MIX2.contains(from), "the fixture holds {from}");
        lower(&format!(",{}", MIX2.replace(from, to)))
    }

    /// A refusal naming `key` and §133.14.
    fn refuses14<T>(r: Result<T>, key: &str) {
        match r {
            Err(Error::Refused(m)) => {
                assert!(m.contains(key) && m.contains("133.14"), "the refusal does not name {key} and 133.14: {m}")
            }
            Err(e) => panic!("{key}: expected a refusal, got {e:?}"),
            Ok(_) => panic!("{key}: expected a refusal, got Ok"),
        }
    }

    /// SPEC-LIT §133.14 `case_chem_buoyancy_and_cp_keys`: (a) the mixture
    /// route's compositionBuoyancy default and cp read back bit for bit;
    /// (b) the reacting route's key, default false, the rest of the lowering
    /// unchanged; (c) R19-R23, each naming its key and §133.14.
    #[test]
    fn case_chem_buoyancy_and_cp_keys() {
        // (a) the mixture route.
        let inert = r#""inert": "AIR","#;
        let x = mixed2(inert, inert).unwrap().mixture.unwrap();
        assert!(x.composition_buoyancy, "on by default without chemistry");
        assert!(x.cp.is_empty());
        assert_eq!(x.member_cp(), None);
        let off = mixed2(inert, r#""inert": "AIR", "compositionBuoyancy": false,"#).unwrap().mixture.unwrap();
        assert!(!off.composition_buoyancy);
        let cp = r#""inert": "AIR", "cp": { "NH3": 2093.4, "AIR": 1006 },"#;
        let c = mixed2(inert, cp).unwrap().mixture.unwrap();
        let bits: Vec<(&str, u64)> = c.cp.iter().map(|(n, v)| (n.as_str(), v.to_bits())).collect();
        assert_eq!(bits, [("AIR", 1006.0f64.to_bits()), ("NH3", 2093.4f64.to_bits())]);
        assert_eq!(
            c.member_cp(),
            Some(MemberCp { solved: vec![("NH3".to_string(), 2093.4)], inert: ("AIR".to_string(), 1006.0) })
        );
        assert!(c.composition_buoyancy);

        // (b) the reacting route, through lower_species_route.
        let absent = lower(&format!(",{EVERY}")).unwrap().chem.unwrap();
        assert!(!absent.species.composition_buoyancy, "off by default with chemistry");
        let on = lower(&format!(",{}", EVERY.replace(r#""inert": "N2","#, r#""inert": "N2", "compositionBuoyancy": true,"#)))
            .unwrap()
            .chem
            .unwrap();
        assert!(on.species.composition_buoyancy);
        let mut rest = on.clone();
        rest.species.composition_buoyancy = false;
        assert_eq!(rest, absent, "the key changes nothing else");

        // (c) R19-R23.
        refuses14(
            lower(&format!(",{}", EVERY.replace(r#""inert": "N2","#, r#""inert": "N2", "cp": { "N2": 1040 },"#))),
            "species.cp",
        );
        refuses14(mixed2(inert, r#""inert": "AIR", "cp": { "NH3": 2093.4, "AIR": 1006, "XE": 158 },"#), "species.cp");
        {
            // One SPEC-LIT tag per message (docs/17 A159).
            let Err(Error::Refused(msg)) =
                mixed2(inert, r#""inert": "AIR", "cp": { "NH3": 2093.4, "AIR": 1006, "XE": 158 },"#)
            else {
                panic!("R20: expected a refusal")
            };
            assert_eq!(msg.matches("SPEC-LIT").count(), 1, "{msg}");
        }
        refuses14(mixed2(inert, r#""inert": "AIR", "cp": { "NH3": 2093.4 },"#), "species.cp");
        refuses14(mixed2(inert, r#""inert": "AIR", "cp": { "NH3": 0, "AIR": 1006 },"#), "species.cp.NH3");
        refuses14(mixed2(inert, r#""inert": "AIR", "cp": { "NH3": -1.0, "AIR": 1006 },"#), "species.cp.NH3");
        refuses14(mixed2(inert, r#""inert": "AIR", "cp": { "NH3": 2.0934, "AIR": 1006 },"#), "kJ");
        refuses14(mixed2(inert, r#""inert": "AIR", "cp": { "NH3": 2093.4, "AIR": 50000 },"#), "species.cp.AIR");
    }

    // ======================================================================
    //  SPEC-LIT §133.15: sources, regions and time-varying inlets
    // ======================================================================

    /// [`MIX`]'s `initial` entry, after which §133.15's keys are spliced.
    const MIX_INITIAL: &str = r#""initial": { "NH3": 0.1, "H2O": 0.0 },"#;

    /// [`MIX`] with `extra` spliced after its `initial` and its `patches`
    /// replaced by `patches`, lowered through the JSONC route.
    fn mixed15(extra: &str, patches: Option<&str>) -> Result<LoweredCase> {
        let mut text = MIX.replace(MIX_INITIAL, &format!("{MIX_INITIAL} {extra}"));
        if let Some(p) = patches {
            let at = text.find(r#""patches""#).expect("MIX has patches");
            text = format!("{}\"patches\": {p} }}", &text[..at]);
        }
        lower(&format!(",{text}"))
    }

    /// A refusal naming `key` and §133.15.
    fn refuses15<T>(r: Result<T>, key: &str) {
        match r {
            Err(Error::Refused(m)) => {
                assert!(m.contains(key) && m.contains("133.15"), "the refusal does not name {key} and 133.15: {m}")
            }
            Err(e) => panic!("{key}: expected a refusal, got {e:?}"),
            Ok(_) => panic!("{key}: expected a refusal, got Ok"),
        }
    }

    const SOURCES15: &str = r#""sources": [
            { "species": "NH3", "box": { "min": [0.0, 0.0, 0.0], "max": [0.5, 1.0, 1.0] }, "massFlow": 1.0e-3 },
            { "species": "NH3", "box": { "min": [0.25, 0.0, 0.0], "max": [0.75, 0.5, 1.0] }, "massFlow": 2.5e-4 } ],
        "regions": [
            { "box": { "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0] }, "Y": { "NH3": 0.25, "H2O": 0.125 } },
            { "box": { "min": [0.5, 0.0, 0.0], "max": [1.0, 0.5, 0.5] }, "Y": { "H2O": 0.5 } } ],"#;

    const TIMED15: &str = r#"[ { "match": "inlet", "Y": {
            "NH3": { "type": "uniformFixedValue", "uniformValue": { "type": "constant", "value": 0.25 } },
            "H2O": { "type": "uniformFixedValue", "uniformValue": { "type": "table", "values": [[0, 0], [1, 0.5], [2, 0.25]] } } } },
          { "match": "outlet", "Y": {
            "NH3": { "type": "uniformFixedValue", "uniformValue": { "type": "table", "values": [[0, 0], [1, 0.5], [2, 0.25]],
                     "outOfBounds": "repeat", "interpolationScheme": "step" } } } } ]"#;

    /// SPEC-LIT §133.15 L1 `case_chem_sources_regions_and_timed_inlets_lower`:
    /// every lowered field bit for bit, the three `PatchFieldSpec`s exactly,
    /// and §120.1's own reader evaluating each bitwise at eight times.
    #[test]
    fn case_chem_sources_regions_and_timed_inlets_lower() {
        let x = mixed15(SOURCES15, Some(TIMED15)).expect("the §133.15 mixture lowers").mixture.expect("a mixture");
        assert_eq!(
            x.sources,
            vec![
                LoweredSpeciesSource { entry: 0, species: "NH3".into(), index: 0, min: [0.0; 3], max: [0.5, 1.0, 1.0], mass_flow: 1.0e-3 },
                LoweredSpeciesSource { entry: 1, species: "NH3".into(), index: 0, min: [0.25, 0.0, 0.0], max: [0.75, 0.5, 1.0], mass_flow: 2.5e-4 },
            ]
        );
        assert_eq!(x.sources[1].mass_flow.to_bits(), 2.5e-4f64.to_bits());
        assert_eq!(
            x.regions,
            vec![
                LoweredSpeciesRegion { entry: 0, min: [0.0; 3], max: [1.0; 3], y: vec![0.25, 0.125] },
                LoweredSpeciesRegion { entry: 1, min: [0.5, 0.0, 0.0], max: [1.0, 0.5, 0.5], y: vec![0.0, 0.5] },
            ]
        );
        assert!(x.timed, "a table inlet makes the case timed");
        let constant_only = r#"[ { "match": "inlet", "Y": {
            "NH3": { "type": "uniformFixedValue", "uniformValue": { "type": "constant", "value": 0.25 } },
            "H2O": { "type": "zeroGradient" } } } ]"#;
        assert!(!mixed15("", Some(constant_only)).unwrap().mixture.unwrap().timed, "a constant is not timed");
        let (nh3, h2o) = (&x.fields[0].boundary, &x.fields[1].boundary);
        let c = &nh3["inlet"];
        assert_eq!(c.type_name, "uniformFixedValue");
        assert_eq!(c.extra["uniformValue"], "constant 0.25");
        let lin = &h2o["inlet"];
        assert_eq!(lin.extra["uniformValue"], "table ((0 0) (1 0.5) (2 0.25))");
        assert!(lin.dicts.is_empty());
        let rep = &nh3["outlet"];
        assert_eq!(
            rep.dicts["uniformValue"],
            "type table; values ((0 0) (1 0.5) (2 0.25)); outOfBounds repeat; interpolationScheme step;"
        );
        assert!(!rep.extra.contains_key("uniformValue"));
        let f1 = |s: &PatchFieldSpec| {
            crate::function1::F1::parse(&crate::function1::patch_entries(s, "s").unwrap(), "uniformValue", 1, "s", None)
                .unwrap()
                .expect("an entry")
        };
        let ts = [-0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.75];
        let lin_want: [f64; 8] = [0.0, 0.0, 0.125, 0.25, 0.5, 0.375, 0.25, 0.25];
        let rep_want: [f64; 8] = [0.5, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0];
        let (fc, fl, fr) = (f1(c), f1(lin), f1(rep));
        for (i, &t) in ts.iter().enumerate() {
            assert_eq!(fc.eval(t)[0].to_bits(), 0.25f64.to_bits(), "constant at {t}");
            assert_eq!(fl.eval(t)[0].to_bits(), lin_want[i].to_bits(), "linear/clamp at {t}: {}", fl.eval(t)[0]);
            assert_eq!(fr.eval(t)[0].to_bits(), rep_want[i].to_bits(), "step/repeat at {t}: {}", fr.eval(t)[0]);
        }
        // The reacting route lowers the same species block without the keys
        // as before: the new keys serialise away when empty.
        let spj: JsonSpecies = serde_json::from_str(SP).unwrap();
        let text = serde_json::to_string(&spj).unwrap();
        assert!(!text.contains("sources") && !text.contains("regions"), "{text}");
        let r = lb(SP, CH, "", Some(MixingKind::Epsilon)).unwrap().unwrap();
        assert_eq!(r.species.fields[0].boundary["inlet"].type_name, "fixedValue");
        assert_eq!(r.species.fields[2].boundary["inlet"].type_name, "zeroGradient");
        assert_eq!(r, lb(&text, CH, "", Some(MixingKind::Epsilon)).unwrap().unwrap(), "a serde round trip lowers equal");
    }

    /// SPEC-LIT §133.15 L2 `case_chem_sources_regions_and_timed_inlets_refusals`:
    /// R24-R36, each naming its key and §133.15.
    #[test]
    fn case_chem_sources_regions_and_timed_inlets_refusals() {
        let mix = Some(MixingKind::Epsilon);
        let inert = r#""inert": "N2","#;
        let src = r#""sources": [ { "species": "H2", "box": { "min": [0,0,0], "max": [1,1,1] }, "massFlow": 1e-3 } ],"#;
        let reg = r#""regions": [ { "box": { "min": [0,0,0], "max": [1,1,1] }, "Y": { "H2": 0.1 } } ],"#;
        // R24-R26 beside a chemistry block.
        refuses15(lb(&SP.replace(inert, &format!("{inert} {src}")), CH, "", mix), "species.sources");
        refuses15(lb(&SP.replace(inert, &format!("{inert} {reg}")), CH, "", mix), "species.regions");
        let ufv = r#""H2O": { "type": "uniformFixedValue", "uniformValue": { "type": "constant", "value": 0.1 } }"#;
        refuses15(lb(&SP.replace(r#""H2O": { "type": "zeroGradient" }"#, ufv), CH, "", mix), "species.patches[0].Y.H2O");
        // R27-R30: species.sources.
        let s = |sp: &str, b: &str, m: &str| {
            format!(r#""sources": [ {{ "species": "{sp}", "box": {b}, "massFlow": {m} }} ],"#)
        };
        let b = r#"{ "min": [0,0,0], "max": [1,1,1] }"#;
        refuses15(mixed15(&s("XE", b, "1e-3"), None), "species.sources[0].species");
        refuses15(mixed15(&s("AIR", b, "1e-3"), None), "species.sources[0].species");
        refuses15(mixed15(&s("NH3", b, "0"), None), "species.sources[0].massFlow");
        refuses15(mixed15(&s("NH3", b, "-1e-3"), None), "species.sources[0].massFlow");
        refuses15(mixed15(&s("NH3", r#"{ "min": [0.5,0,0], "max": [0.4,1,1] }"#, "1e-3"), None), "species.sources[0].box");
        // JSON carries no non-finite number; the check itself, directly.
        let nan = crate::io::case_json::JsonBounds { min: [0.0, f64::NAN, 0.0], max: [1.0; 3] };
        refuses15(check_box("species.sources[0].box", &nan), "species.sources[0].box");
        // R31-R35: species.regions.
        let r = |y: &str, b: &str| format!(r#""regions": [ {{ "box": {b}, "Y": {y} }} ],"#);
        refuses15(mixed15(&r(r#"{ "XE": 0.1 }"#, b), None), "species.regions[0].Y.XE");
        refuses15(mixed15(&r(r#"{ "AIR": 0.1 }"#, b), None), "species.regions[0].Y.AIR");
        refuses15(mixed15(&r(r#"{ "NH3": 1.5 }"#, b), None), "species.regions[0].Y.NH3");
        refuses15(mixed15(&r(r#"{ "NH3": 0.6, "H2O": 0.5 }"#, b), None), "species.regions[0].Y");
        refuses15(mixed15(&r(r#"{ "NH3": 0.1 }"#, r#"{ "min": [0,0,0], "max": [1,-1,1] }"#), None), "species.regions[0].box");
        // R36: the Function1.
        let p = |f: &str| {
            format!(
                r#"[ {{ "match": "inlet", "Y": {{ "NH3": {{ "type": "uniformFixedValue", "uniformValue": {f} }},
                   "H2O": {{ "type": "zeroGradient" }} }} }} ]"#
            )
        };
        let key = "species.patches[0].Y.NH3.uniformValue";
        for f in [
            r#"{ "type": "constant", "value": 1.5 }"#,
            r#"{ "type": "table", "values": [] }"#,
            r#"{ "type": "table", "values": [[0, 0.1], [0, 0.2]] }"#,
            r#"{ "type": "table", "values": [[0, 0.1], [1, -0.2]] }"#,
            r#"{ "type": "table", "values": [[0, 0.1]], "outOfBounds": "repeat" }"#,
        ] {
            refuses15(mixed15("", Some(&p(f))), key);
        }
        let inf = JsonFunction1::Table { values: vec![[0.0, 0.1], [f64::INFINITY, 0.2]], out_of_bounds: None, interpolation_scheme: None };
        refuses15(check_function1(key, &inf), key);
        mixed15("", Some(&p(r#"{ "type": "table", "values": [[0, 0.1]] }"#))).expect("one point is a constant table");
    }

    /// SPEC-LIT §133.15 L3 `species_boxes_select_by_cell_centre`: §125.8.1's
    /// selection on a 10 x 1 x 1 mesh, (133.33)'s rate, and the regions.
    #[test]
    fn species_boxes_select_by_cell_centre() {
        let text = case_text(&format!(",{MIX}"))
            .replace(r#""max": [1,1,1]"#, r#""max": [1, 0.01, 0.01]"#)
            .replace(r#""cells": [4, 2, 2]"#, r#""cells": [10, 1, 1]"#);
        let l = read_case_jsonc_str(&text, "boxTest").and_then(|c| c.lower()).expect("the box case lowers");
        let hm = l.build_host_mesh().expect("the duct meshes");
        assert_eq!(hm.n_cells, 10);
        let yz = ([-1.0, -1.0], [1.0, 1.0]);
        let bx = |x0: f64, x1: f64| ([x0, yz.0[0], yz.0[1]], [x1, yz.1[0], yz.1[1]]);
        let (a, b) = bx(0.2, 0.4);
        assert_eq!(cells_in_box(&hm, &a, &b), vec![2, 3]);
        // Closed on both ends: a box from cell 2's centre to cell 3's, as
        // `cells_in_box` forms them (the stored centre, in f64), selects both
        // (in the single build the centre 0.35 is an f32 number, not 0.35).
        let centre = |c: usize| (hm.origin + hm.c[c].to_dvec3()).x;
        let (a2, b2) = bx(centre(2), centre(3));
        assert_eq!(cells_in_box(&hm, &a2, &b2), vec![2, 3], "closed on both ends");
        let s = LoweredSpeciesSource { entry: 0, species: "NH3".into(), index: 0, min: a, max: b, mass_flow: 1e-3 };
        let r = s.rates(&hm).expect("two cells");
        let v: f64 = [2usize, 3].iter().map(|&c| f64::from(hm.v[c])).sum();
        assert_eq!(r.cells, vec![2, 3]);
        assert_eq!(r.volume.to_bits(), v.to_bits());
        // The nominal values to the storage's precision (cell volumes are
        // `Scalar`).
        let rel = if cfg!(feature = "single") { 1e-6 } else { 1e-12 };
        assert!((r.volume - 2e-5).abs() <= rel * 2e-5, "V_box {}", r.volume);
        assert!((r.rate - 50.0).abs() <= rel * 50.0, "rate {}", r.rate);
        let total: f64 = r.cells.iter().map(|&c| r.rate * f64::from(hm.v[c])).sum();
        assert!((total - 1e-3).abs() <= 1e-15 * 1e-3, "Σ rate V = {total}");
        let (a3, b3) = bx(1.5, 2.0);
        let far = LoweredSpeciesSource { min: a3, max: b3, ..s.clone() };
        refuses15(far.rates(&hm), "species.sources[0].box");

        let mut x = l.mixture.clone().expect("a mixture");
        let (r0a, r0b) = bx(0.1, 0.5);
        let (r1a, r1b) = bx(0.3, 0.5);
        x.regions = vec![
            LoweredSpeciesRegion { entry: 0, min: r0a, max: r0b, y: vec![0.4, 0.1] },
            LoweredSpeciesRegion { entry: 1, min: r1a, max: r1b, y: vec![0.2, 0.0] },
        ];
        let mut raws: Vec<_> = x.fields.iter().map(|f| f.to_raw(hm.n_cells)).collect();
        let counts = x.apply_regions(&hm, &mut raws).expect("both regions select");
        assert_eq!(counts, vec![4, 2]);
        let want_nh3: Vec<Scalar> = [0.1f64, 0.4, 0.4, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1].iter().map(|&v| v as Scalar).collect();
        let want_h2o: Vec<Scalar> = [0.0f64, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0].iter().map(|&v| v as Scalar).collect();
        assert_eq!(raws[0].internal, want_nh3, "cells 1-2 (0.4, 0.1), 3-4 (0.2, 0.0), the rest untouched");
        assert_eq!(raws[1].internal, want_h2o);
        let (ea, eb) = bx(2.0, 3.0);
        x.regions = vec![LoweredSpeciesRegion { entry: 0, min: ea, max: eb, y: vec![0.1, 0.0] }];
        refuses15(x.apply_regions(&hm, &mut raws), "species.regions[0].box");
    }

    /// SPEC-LIT 143.4 (T20-TRB-03b, D10): kOmega2006 is an omega-family
    /// model, so a mixing-limited species case reads `beta* omega` from it.
    #[test]
    fn the_mixing_kind_of_k_omega_2006_is_omega() {
        assert_eq!(
            MixingKind::of_model(Some(TurbulenceKind::Ras), Some("kOmega2006")),
            Some(MixingKind::Omega)
        );
    }
}
